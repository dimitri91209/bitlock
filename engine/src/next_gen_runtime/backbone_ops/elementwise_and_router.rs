// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` elementwise activation / fusion dispatchers (`SwiGLU`, `SiLU`,
//! `GELU`, residual/scale add, mean pool, `CLS` + pos embed, depthwise `Conv1d`) and
//! `MoE` top-k router dispatchers (`engine/src/next_gen_runtime/backbone_ops/elementwise_and_router.rs`).
//!
//! Used by: `crate::next_gen_runtime::backbone_ops` (re-exported flat).
//! Calls: `crate::next_gen_runtime::vulkan_context`, `super::{BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16, elem_residual_and_fusion_dtypes_packed}`.

use super::{elem_residual_and_fusion_dtypes_packed, BACKBONE_DTYPE_BF16, BACKBONE_DTYPE_F16};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct ElemGeluPush {
    total_elems: u32,
    dtypes_packed: u32,
    tanh_approx: u32,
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
    record_swiglu_mul_typed_with_flags(
        ctx,
        rec,
        gate_buf,
        up_buf,
        out_buf,
        n,
        d,
        0,
        BACKBONE_DTYPE_BF16,
    )
}

/// Record `elem_swiglu_mul` with explicit `bb_dtype`.
#[allow(clippy::too_many_arguments)]
pub fn record_swiglu_mul_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_buf: BufferBinding,
    up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    record_swiglu_mul_typed_with_flags(ctx, rec, gate_buf, up_buf, out_buf, n, d, 0, bb_dtype)
}

/// Record `elem_swiglu_mul` reading packed `[N, 2*D]` (`gate|up` per token row, `flags = 8`)
/// and writing `silu(gate) * up -> out_buf` (`[N, D]`, explicit `bb_dtype`).
pub fn record_swiglu_mul_packed_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    record_swiglu_mul_typed_with_flags(
        ctx,
        rec,
        gate_up_buf,
        gate_up_buf,
        out_buf,
        n,
        d,
        8,
        bb_dtype,
    )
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
    record_swiglu_mul_packed_typed(ctx, rec, gate_up_buf, out_buf, n, d, BACKBONE_DTYPE_BF16)
}

#[allow(clippy::too_many_arguments)]
fn record_swiglu_mul_typed_with_flags(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    gate_buf: BufferBinding,
    up_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    flags: u32,
    bb_dtype: u32,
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
        dtypes_packed: bb_dtype | (bb_dtype << 8) | (bb_dtype << 16),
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

/// Record `elem_swiglu_mul` with `flags = 2` (`silu(x)` only, no `* up`, used by VLM projector).
pub fn record_elem_silu_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    bb_dtype: u32,
) -> Result<(), String> {
    if n == 0 || d == 0 {
        return Ok(());
    }
    record_swiglu_mul_typed_with_flags(ctx, rec, x_buf, x_buf, out_buf, n, d, 2, bb_dtype)
}

/// Record `elem_swiglu_mul` with `flags = 4` (`mul_sigmoid_only`:
/// `out[row, col] = input[row, col] * sigmoid(shared_gate[row])`, used for `shared_expert_gate`).
#[allow(clippy::too_many_arguments)]
pub fn record_mul_sigmoid_gate_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    input_buf: BufferBinding,
    shared_gate_buf: BufferBinding,
    out_buf: BufferBinding,
    n: u32,
    d: u32,
    bb_dtype: u32,
    shared_gate_dtype: u32,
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
        dtypes_packed: bb_dtype | (bb_dtype << 8) | (shared_gate_dtype << 16),
        flags: 4,
    };
    let lx = ctx.profile.default_local_size_x.max(64);
    rec.dispatch_raw_pc(
        &pipe,
        &[input_buf, input_buf, shared_gate_buf, out_buf],
        bytemuck::bytes_of(&pc),
        total_elems.div_ceil(lx),
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// MoE router scoring function selector matching `elementwise_and_router.comp` mode 3 flags.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MoeRouterScoringMode {
    /// Standard softmax over all experts before top-k (`OLMoE`, `Mixtral`, `Qwen2/3/3.8`, `DeepSeek-V2`).
    Softmax,
    /// Per-expert sigmoid before top-k (`DeepSeek-V3`, `noaux_tc`).
    Sigmoid,
    /// Top-k selection on raw logits followed by sigmoid on selected experts (`Llama-4`).
    SigmoidAfterTopK,
}

/// Extended routing parameters for `record_moe_topk_router_f32_ext`.
#[derive(Clone, Copy, Debug)]
pub struct MoeRouterExtParams {
    pub scoring_mode: MoeRouterScoringMode,
    pub norm_topk_prob: bool,
    pub routed_scaling_factor_bits: u32,
    pub n_group: u32,
    pub topk_group: u32,
    pub group_sum_top2: bool,
    pub bias_offset_elems: u32,
}

impl Default for MoeRouterExtParams {
    fn default() -> Self {
        Self {
            scoring_mode: MoeRouterScoringMode::Softmax,
            norm_topk_prob: false,
            routed_scaling_factor_bits: 1.0f32.to_bits(),
            n_group: 0,
            topk_group: 0,
            group_sum_top2: false,
            bias_offset_elems: 0,
        }
    }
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
    routed_scaling_factor_bits: u32,
    group_params: u32,
    bias_offset_elems: u32,
    experts_per_group: u32,
}

/// Record exact `StickyAccI64` MoE Top-K router (`moe_topk_router_and_argmax`, `op_kind = 0`)
/// supporting `softmax`/`sigmoid`/`sigmoid_after_topk`, optional `e_score_correction_bias`,
/// optional `n_group`/`topk_group` (`greedy` or `sum-top2`), `norm_topk_prob`,
/// `routed_scaling_factor`, and unbounded `num_experts` (`<= 1024` LDS + `> 1024` streaming).
///
/// Inactive group configurations (`n_group <= 1`, `topk_group == 0`, or `topk_group >= n_group`)
/// bypass the `s_group_mask[32]` path and are accepted for any `n_group`.
/// Active grouped routing with `n_group > 1024` returns an explicit error because
/// `gpu_vulkan/backbone/elementwise_and_router.comp` sizes `s_group_mask[32]` for 1024 groups.
fn compute_moe_router_group_params(num_experts: u32, n_group: u32, topk_group: u32) -> Result<(u32, u32), String> {
    let grouping_active = n_group > 1 && topk_group > 0 && topk_group < n_group;
    if !grouping_active {
        return Ok((0, 0));
    }
    if n_group > 1024 {
        return Err(format!(
            "MoE router active grouping n_group={n_group} (topk_group={topk_group}) exceeds \
             s_group_mask[32] capacity (1024) in gpu_vulkan/backbone/elementwise_and_router.comp"
        ));
    }
    let experts_per_group = num_experts.div_ceil(n_group);
    let group_params = (n_group & 0xFFFF) | ((topk_group & 0xFFFF) << 16);
    Ok((experts_per_group, group_params))
}

#[allow(clippy::too_many_arguments)]
pub fn record_moe_topk_router_f32_ext(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    logits_f32: BufferBinding,
    out_ids: BufferBinding,
    out_vals_f32: BufferBinding,
    bias_f32: Option<BufferBinding>,
    n: u32,
    num_experts: u32,
    top_k: u32,
    params: MoeRouterExtParams,
) -> Result<(), String> {
    let _ = record_moe_topk_router_f32_ext_with_optional_pack(
        ctx,
        rec,
        logits_f32,
        out_ids,
        out_vals_f32,
        bias_f32,
        None,
        n,
        num_experts,
        top_k,
        params,
    )?;
    Ok(())
}

/// Record exact `StickyAccI64` MoE Top-K router (`moe_topk_router_and_argmax`, `op_kind = 0`) with
/// optional fused packed-route emission into `packed_routes_out` (`{aux_gate_up, aux_down,
/// router_weights_{bf16,fp16}}`) when `bias_f32.is_none()`, `top_k <= 32`, `top_k <= num_experts`,
/// and `((top_k & 1) == 0 || n == 1)`. Returns `true` when packed routes were written inline
/// (eliminating the separate `moe_{bf16,fp16}_pack_routes_core13` dispatch and pipeline barrier).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_topk_router_f32_ext_with_optional_pack(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    logits_f32: BufferBinding,
    out_ids: BufferBinding,
    out_vals_f32: BufferBinding,
    bias_f32: Option<BufferBinding>,
    packed_routes_out: Option<(BufferBinding, crate::next_gen_runtime::abi::NextGenDtype)>,
    n: u32,
    num_experts: u32,
    top_k: u32,
    params: MoeRouterExtParams,
) -> Result<bool, String> {
    let (experts_per_group, group_params) =
        compute_moe_router_group_params(num_experts, params.n_group, params.topk_group)?;
    let wg_override = if num_experts <= 128 {
        Some(ctx.base_spec.subgroup_size)
    } else {
        None
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "moe_topk_router_and_argmax",
        4,
        core::mem::size_of::<MoeRouterArgmaxPush>() as u32,
        wg_override,
    )?;
    let mut flags = u32::from(params.norm_topk_prob);
    match params.scoring_mode {
        MoeRouterScoringMode::Softmax => {}
        MoeRouterScoringMode::Sigmoid => flags |= 16,
        MoeRouterScoringMode::SigmoidAfterTopK => flags |= 128,
    }
    if bias_f32.is_some() {
        flags |= 32;
    }
    if params.group_sum_top2 {
        flags |= 64;
    }
    let can_fuse_pack = bias_f32.is_none()
        && packed_routes_out.is_some()
        && top_k > 0
        && top_k <= 32
        && top_k <= num_experts
        && ((top_k & 1) == 0 || n <= 1);
    let state_bind = if can_fuse_pack {
        let (packed_buf, act_dtype) = packed_routes_out.expect("checked is_some");
        flags |= if act_dtype == crate::next_gen_runtime::abi::NextGenDtype::Fp16 {
            512
        } else {
            256
        };
        packed_buf
    } else {
        bias_f32.unwrap_or_else(|| ctx.dummy_binding())
    };
    let pc = MoeRouterArgmaxPush {
        op_kind: 0,
        n,
        dim: num_experts,
        top_k,
        dtypes_packed: 5, // BITLOCK_GPU_DTYPE_F32 = 5
        flags,
        logits_offset_elems: 0,
        max_gen_tokens: 0,
        routed_scaling_factor_bits: params.routed_scaling_factor_bits,
        group_params,
        bias_offset_elems: if bias_f32.is_some() {
            params.bias_offset_elems
        } else {
            0
        },
        experts_per_group,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[logits_f32, out_ids, out_vals_f32, state_bind],
        bytemuck::bytes_of(&pc),
        n,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(can_fuse_pack)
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
    record_moe_topk_router_f32_ext(
        ctx,
        rec,
        logits_f32,
        out_ids,
        out_vals_f32,
        None,
        n,
        num_experts,
        top_k,
        MoeRouterExtParams {
            norm_topk_prob,
            ..Default::default()
        },
    )
}


/// Record exact `elem_gelu` (`gelu(x) -> out`, `BF16` or `FP16`).
#[allow(clippy::too_many_arguments)]
pub fn record_elem_gelu(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    out_buf: BufferBinding,
    total_elems: u32,
    tanh_approx: bool,
    backbone_dtype: u32,
) -> Result<(), String> {
    if total_elems == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline(
        "elem_gelu",
        2,
        core::mem::size_of::<ElemGeluPush>() as u32,
    )?;
    let pc = ElemGeluPush {
        total_elems,
        dtypes_packed: backbone_dtype | (backbone_dtype << 8),
        tanh_approx: u32::from(tanh_approx),
    };
    let lx = ctx.profile.default_local_size_x.max(64);
    rec.dispatch_raw_pc(
        &pipe,
        &[x_buf, out_buf],
        bytemuck::bytes_of(&pc),
        total_elems.div_ceil(lx),
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Internal shared dispatcher for `elem_residual_and_fusion` (`op_kind = 0..=5`).
#[allow(clippy::too_many_arguments)]
fn record_elem_fusion_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    a_buf: BufferBinding,
    b_buf: Option<BufferBinding>,
    c_buf: Option<BufferBinding>,
    out_buf: BufferBinding,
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
) -> Result<(), String> {
    if count == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline(
        "elem_residual_and_fusion",
        4,
        core::mem::size_of::<ElemFusionPush>() as u32,
    )?;
    let pc = ElemFusionPush {
        op_kind,
        count,
        dim0,
        dim1,
        dim2,
        dtypes_packed,
        flags,
        param0,
        param1,
        alpha_bits,
        beta_bits,
    };
    let lx = ctx.profile.default_local_size_x.max(64);
    let dummy = ctx.dummy_binding();
    rec.dispatch_raw_pc(
        &pipe,
        &[a_buf, b_buf.unwrap_or(dummy), c_buf.unwrap_or(dummy), out_buf],
        bytemuck::bytes_of(&pc),
        count.div_ceil(lx),
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record exact `StickyAccI32`/`StickyAccI64` elementwise `add2` (`a + b -> out`) with explicit
/// `(a_dt, b_dt, out_dt)` backbone dtype codes (`op_kind = 0`).
#[allow(clippy::too_many_arguments)]
pub fn record_elem_add2_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    a_buf: BufferBinding,
    b_buf: BufferBinding,
    out_buf: BufferBinding,
    total_elems: u32,
    a_dt: u32,
    b_dt: u32,
    out_dt: u32,
) -> Result<(), String> {
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(a_dt, b_dt, out_dt, out_dt);
    record_elem_fusion_typed(
        ctx,
        rec,
        a_buf,
        Some(b_buf),
        None,
        out_buf,
        0,
        total_elems,
        0,
        0,
        0,
        dtypes_packed,
        0,
        0,
        0,
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    )
}

/// Record exact `StickyAccI64` `scale_add` (`alpha * a + beta * b -> out`, `op_kind = 2`).
/// When `broadcast_b` is true, `b` is broadcast across rows with stride `dim1`.
#[allow(clippy::too_many_arguments)]
pub fn record_elem_scale_add_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    a_buf: BufferBinding,
    b_buf: BufferBinding,
    out_buf: BufferBinding,
    count: u32,
    dim0: u32,
    dim1: u32,
    a_dt: u32,
    b_dt: u32,
    out_dt: u32,
    broadcast_b: bool,
    alpha_bits: u32,
    beta_bits: u32,
) -> Result<(), String> {
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(a_dt, b_dt, out_dt, out_dt);
    record_elem_fusion_typed(
        ctx,
        rec,
        a_buf,
        Some(b_buf),
        None,
        out_buf,
        2,
        count,
        dim0,
        dim1,
        0,
        dtypes_packed,
        u32::from(broadcast_b),
        0,
        0,
        alpha_bits,
        beta_bits,
    )
}

/// Record exact `StickyAccI64` sequence mean pool (`[B, S, D] -> [B, D]`, `op_kind = 3`).
/// Power-of-two `seq_len` executes via exact `exp2` shift (`0` division, `0` double-rounding).
#[allow(clippy::too_many_arguments)]
pub fn record_elem_mean_pool_seq_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    a_buf: BufferBinding,
    out_buf: BufferBinding,
    batch_dim_elems: u32,
    seq_len: u32,
    dim: u32,
    a_dt: u32,
    out_dt: u32,
) -> Result<(), String> {
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(a_dt, a_dt, a_dt, out_dt);
    record_elem_fusion_typed(
        ctx,
        rec,
        a_buf,
        None,
        None,
        out_buf,
        3,
        batch_dim_elems,
        seq_len,
        dim,
        0,
        dtypes_packed,
        0,
        0,
        0,
        1.0f32.to_bits(),
        0,
    )
}

/// Record exact `StickyAccI32`/`StickyAccI64` `cls_pos_embed` (`op_kind = 4`): prepends `cls_token`
/// (unless `omit_cls`) to `patch_seq` `[n_patches, dim]` and adds `pos_embed`.
#[allow(clippy::too_many_arguments)]
pub fn record_elem_cls_pos_embed_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    patch_seq_buf: BufferBinding,
    pos_embed_buf: BufferBinding,
    cls_token_buf: BufferBinding,
    out_buf: BufferBinding,
    total_elems: u32,
    n_patches: u32,
    dim: u32,
    patch_dt: u32,
    pos_dt: u32,
    cls_dt: u32,
    out_dt: u32,
    omit_cls: bool,
) -> Result<(), String> {
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(patch_dt, pos_dt, cls_dt, out_dt);
    record_elem_fusion_typed(
        ctx,
        rec,
        patch_seq_buf,
        Some(pos_embed_buf),
        Some(cls_token_buf),
        out_buf,
        4,
        total_elems,
        n_patches,
        dim,
        0,
        dtypes_packed,
        u32::from(omit_cls),
        0,
        0,
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    )
}

/// Record exact `StickyAccI64` `depthwise_conv1d` (`[C, L_in] * [C, K_sz] -> [C, L_out]`, `op_kind = 5`).
#[allow(clippy::too_many_arguments)]
pub fn record_elem_depthwise_conv1d_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    x_buf: BufferBinding,
    w_buf: BufferBinding,
    bias_buf: Option<BufferBinding>,
    out_buf: BufferBinding,
    channels: u32,
    l_in: u32,
    k_sz: u32,
    l_out: u32,
    stride: u32,
    pad: u32,
    x_dt: u32,
    w_dt: u32,
    bias_dt: u32,
    out_dt: u32,
) -> Result<(), String> {
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(x_dt, w_dt, bias_dt, out_dt);
    let flags = u32::from(bias_buf.is_some());
    let param1 = (stride & 0xFFFF) | ((pad & 0xFFFF) << 16);
    record_elem_fusion_typed(
        ctx,
        rec,
        x_buf,
        Some(w_buf),
        bias_buf,
        out_buf,
        5,
        channels.saturating_mul(l_out),
        channels,
        l_in,
        k_sz,
        dtypes_packed,
        flags,
        l_out,
        param1,
        1.0f32.to_bits(),
        0,
    )
}

/// Record exact `StickyAccI32`/`StickyAccI64` residual `add2` (`a + b -> out`) or parallel-residual
/// `add3` (`a + b + c -> out`, `op_kind = 1`), routing `BACKBONE_DTYPE_F16` to the pure-integer
/// `< 9 KB` `elem_residual_add_fp16` shader and all other dtypes to `elem_residual_and_fusion`.
#[allow(clippy::too_many_arguments)]
pub fn record_elem_residual_add(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    a_buf: BufferBinding,
    b_buf: BufferBinding,
    c_buf: Option<BufferBinding>,
    out_buf: BufferBinding,
    total_elems: u32,
    backbone_dtype: u32,
) -> Result<(), String> {
    let op_kind = u32::from(c_buf.is_some());
    let dtypes_packed = elem_residual_and_fusion_dtypes_packed(
        backbone_dtype,
        backbone_dtype,
        backbone_dtype,
        backbone_dtype,
    );
    if backbone_dtype == BACKBONE_DTYPE_F16 && total_elems > 0 {
        let pipe = ctx.load_backbone_pipeline(
            "elem_residual_add_fp16",
            4,
            core::mem::size_of::<ElemFusionPush>() as u32,
        )?;
        let push_consts = ElemFusionPush {
            op_kind,
            count: total_elems,
            dim0: 0,
            dim1: 0,
            dim2: 0,
            dtypes_packed,
            flags: 0,
            param0: 0,
            param1: 0,
            alpha_bits: 1.0f32.to_bits(),
            beta_bits: 1.0f32.to_bits(),
        };
        let local_size_x = ctx.profile.default_local_size_x.max(64);
        let grid_x = if (total_elems & 1) == 0 {
            (total_elems / 2).div_ceil(local_size_x)
        } else {
            total_elems.div_ceil(local_size_x)
        };
        let dummy = ctx.dummy_binding();
        rec.dispatch_raw_pc(
            &pipe,
            &[a_buf, b_buf, c_buf.unwrap_or(dummy), out_buf],
            bytemuck::bytes_of(&push_consts),
            grid_x,
            1,
            1,
        )?;
        rec.compute_barrier();
        return Ok(());
    }
    record_elem_fusion_typed(
        ctx,
        rec,
        a_buf,
        Some(b_buf),
        c_buf,
        out_buf,
        op_kind,
        total_elems,
        0,
        0,
        0,
        dtypes_packed,
        0,
        0,
        0,
        1.0f32.to_bits(),
        1.0f32.to_bits(),
    )
}

#[cfg(test)]
mod tests {
    use super::compute_moe_router_group_params;

    #[test]
    fn test_moe_router_group_params_inactive_and_active_caps() {
        // Inactive grouping bypasses s_group_mask[32] even when n_group > 1024.
        assert_eq!(compute_moe_router_group_params(2048, 2048, 0).unwrap(), (0, 0));
        assert_eq!(compute_moe_router_group_params(2048, 2048, 2048).unwrap(), (0, 0));
        assert_eq!(compute_moe_router_group_params(2048, 1, 1).unwrap(), (0, 0));
        // Active grouping at boundary (n_group = 1024) succeeds with exact ceil(E / n_group).
        assert_eq!(
            compute_moe_router_group_params(2048, 1024, 4).unwrap(),
            (2, 1024 | (4 << 16))
        );
        // Active grouping past s_group_mask[32] returns clear scoped error.
        let err = compute_moe_router_group_params(2048, 1025, 4).unwrap_err();
        assert!(err.contains("s_group_mask[32]"), "unexpected err: {err}");
    }
}
