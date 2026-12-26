// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `3D [E, M, K]` MoE dispatcher for `FormatId::GptqInt4SplitThreeBitCore = 13`
//! (`engine/src/next_gen_runtime/gptq_int4_split_three_bit_core/moe_dispatch.rs`).
//!
//! - Supports BOTH `BF16` (`14`-oct) and `FP16` (`8`-oct, `olmoe_gptq_int4`) activations.
//! - **`Tier A` (`CoopMat`, `n_assignments > 4`):** `moe_group_routes_bf16` (`cap4`) +
//!   `moe_gemm_3d_gptq_int4_coop` (`SpecId 0..5`, all `5` `INT8_PRIORITY` shapes, `SG in {16,32,64}`).
//! - **`Tier B` (`OpSDot`) & `Tier C` (`Core-1.3` SWAR):** `moe_gemm_3d_gptq_int4_{sdot,swar}`
//!   direct-route over `aux_routing_buf` (`SG in {8,16,32,64}`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, buffer_arena}`.
//! Calls: `super::{lookup_gptq_headers, GptqInt4PushConstants}`, `crate::next_gen_runtime::{dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::loader::VkBuffer;
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    GptqMoe3dSubheader, GPTQ_BUF1_FLAG_IS_MOE_3D, GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE,
    GPTQ_BUF1_FLAG_UNIFORM_QZEROS,
};
use crate::next_gen_runtime::abi::{
    FormatId, NextGenDtype, NextGenLayoutKind, NEXTGEN_STORAGE_FLAG_COOP_MAT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, record_moe_group_routes_bf16_cap4, required_moe_route_words,
    MatrixDispatchScratch,
};
use crate::next_gen_runtime::gptq_int4_split_three_bit_core::{
    lookup_gptq_headers, GptqInt4PushConstants, GPTQ_DRAFT_ACT_BLK_STRIDE_U32,
    GPTQ_PC_FLAG_IS_DRAFT_MODE, GPTQ_PC_FLAG_IS_MOE_3D, GPTQ_PC_FLAG_QZEROS_PLUS_ONE,
    GPTQ_PC_FLAG_UNIFORM_QZEROS, GPTQ_VERIFY_ACT_BLK_STRIDE_U32,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::collections::HashMap;
use std::sync::{OnceLock, RwLock};

static GPTQ_MOE_SUBHEADER_REGISTRY: OnceLock<RwLock<HashMap<u64, GptqMoe3dSubheader>>> =
    OnceLock::new();

/// Register a parsed `GptqMoe3dSubheader` keyed by `weight_buf1`'s `VkBuffer` handle.
pub fn register_gptq_moe_subheader(buf1_handle: VkBuffer, subhdr: GptqMoe3dSubheader) {
    let map = GPTQ_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(buf1_handle as u64, subhdr);
    }
}

/// Look up the registered `GptqMoe3dSubheader` for a `3D` GPTQ INT4 MoE slab.
pub fn lookup_gptq_moe_subheader(weight: &LoadedNextGenWeight) -> Result<GptqMoe3dSubheader, String> {
    let map = GPTQ_MOE_SUBHEADER_REGISTRY.get_or_init(|| RwLock::new(HashMap::new()));
    let guard = map
        .read()
        .map_err(|_| "GPTQ MoE subheader registry poisoned".to_string())?;
    guard
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .copied()
        .ok_or_else(|| format!("missing GptqMoe3dSubheader for {}", weight.logical_name))
}

/// True when `weight_slab` is a `FormatId::GptqInt4SplitThreeBitCore` `3D [E, M, K]` MoE slab.
#[inline]
pub fn can_use_gptq_int4_moe_3d(
    weight_slab: &LoadedNextGenWeight,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    if weight_slab.format_id != FormatId::GptqInt4SplitThreeBitCore
        || n_input_tokens == 0
        || n_assignments == 0
    {
        return false;
    }
    lookup_gptq_headers(weight_slab)
        .map(|(h1, _)| (h1.flags & GPTQ_BUF1_FLAG_IS_MOE_3D) != 0)
        .unwrap_or(false)
}

pub(super) fn build_gptq_moe_pc(
    weight: &LoadedNextGenWeight,
    num_tokens_or_assign: u32,
    num_experts_or_groups: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    in_row_stride_u32: u32,
    out_row_stride_u32: u32,
    aux_word_offset: u32,
) -> Result<GptqInt4PushConstants, String> {
    let (h1, h2) = lookup_gptq_headers(weight)?;
    let subhdr = lookup_gptq_moe_subheader(weight)?;
    let mut flags =
        (out_dtype.as_u32() & 0xF) | ((act_dtype.as_u32() & 0xF) << 4) | GPTQ_PC_FLAG_IS_MOE_3D;
    if (h1.flags & GPTQ_BUF1_FLAG_UNIFORM_QZEROS) != 0 {
        flags |= GPTQ_PC_FLAG_UNIFORM_QZEROS;
    }
    if (h1.flags & GPTQ_BUF1_FLAG_QZEROS_PLUS_ONE) != 0 {
        flags |= GPTQ_PC_FLAG_QZEROS_PLUS_ONE;
    }
    Ok(GptqInt4PushConstants {
        num_rows: h1.num_rows,
        num_tokens: num_tokens_or_assign,
        num_cols: h1.num_cols,
        num_blk64: h1.num_blk64,
        flags,
        group_size: h1.group_size,
        num_groups: h1.num_groups,
        num_m_tiles: h1.num_m_tiles,
        uniform_zero_point: h1.effective_uniform_zero_point(),
        core3_tiles_word_off: h1.core3_tiles_word_off,
        scales_fp16_word_off: h1.scales_fp16_word_off,
        qzeros_word_off: h1.qzeros_word_off,
        col_perm_word_off: 0,
        bias_fp16_word_off: 0,
        tile_esc_dir_word_off: h2.tile_esc_dir_word_off,
        esc_stream_word_off: h2.esc_stream_word_off,
        split_k_slices: 1,
        split_k_tiles_per_slice: h1.num_blk64,
        in_row_stride_u32,
        out_row_stride_u32,
        token_offset: 0,
        act_block_stride_u32: GPTQ_VERIFY_ACT_BLK_STRIDE_U32,
        num_experts_or_groups,
        tiles_per_expert: subhdr.tiles_per_expert,
        scales_per_expert_u32: subhdr.scales_per_expert_u32,
        qzeros_per_expert_u32: subhdr.qzeros_per_expert_u32,
        esc_dir_per_expert_u32: subhdr.tiles_per_expert,
        aux_word_offset,
    })
}

fn dispatch_gptq_moe_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    n_input_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let pc = build_gptq_moe_pc(
        weight_slab,
        n_input_tokens,
        1,
        act_dtype,
        out_dtype,
        in_stride,
        h1.num_rows.div_ceil(2),
        0,
    )?;
    let pipe = ctx.load_pipeline(
        "act_preslice_gptq_int4_bf16_verify",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[
            input_act,
            BufferBinding::whole(&weight_slab.weight_buf1),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
        ],
        bytemuck::bytes_of(&pc),
        h1.num_blk64,
        n_input_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}
fn dispatch_gptq_moe_gemm_only(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    pre_grouped_max_groups: Option<u32>,
) -> Result<(), String> {
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let subhdr = lookup_gptq_moe_subheader(weight_slab)?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "GPTQ 3D MoE '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let w2_binding = weight_slab
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let out_stride = match out_dtype {
        NextGenDtype::Fp32 => h1.num_rows,
        _ => h1.num_rows.div_ceil(2),
    };
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);

    let routes_fit_coop = pre_grouped_max_groups.is_some()
        || required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4)
            <= scratch.moe_grouped_routes_buf.byte_len;
    if n_assignments > 4 && has_coop && routes_fit_coop {
        let max_groups = match pre_grouped_max_groups {
            Some(mg) => mg,
            None => record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                subhdr.num_experts,
                n_assignments,
            )?,
        };
        let lx = 64u32
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let active_sg = (lx / ctx.base_spec.subgroup_size).min(2).max(1);
        let gx = h1.num_m_tiles.div_ceil(active_sg);
        let pc = build_gptq_moe_pc(
            weight_slab,
            n_assignments,
            max_groups,
            act_dtype,
            out_dtype,
            in_stride,
            out_stride,
            0,
        )?;
        let pipe = ctx.load_pipeline(
            "moe_gemm_3d_gptq_int4_coop",
            NextGenLayoutKind::LayoutB,
            Some(lx),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                ctx.dummy_binding(),
                out_buf,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
            ],
            bytemuck::bytes_of(&pc),
            gx,
            1,
            max_groups,
        )?;
    } else {
        let shader = if n_assignments == 1 && ctx_has_int_dot(ctx) {
            "moe_gemv_3d_gptq_int4_exact_n1"
        } else if ctx_has_int_dot(ctx) {
            "moe_gemm_3d_gptq_int4_sdot"
        } else {
            "moe_gemm_3d_gptq_int4_swar"
        };
        let target_lx = if h1.num_m_tiles >= 256 { 64u32 } else { 128u32 };
        let lx = target_lx
            .min(ctx.caps.max_compute_work_group_invocations)
            .max(ctx.base_spec.subgroup_size);
        let pc = build_gptq_moe_pc(
            weight_slab,
            n_assignments,
            subhdr.num_experts,
            act_dtype,
            out_dtype,
            in_stride,
            out_stride,
            aux_word_offset,
        )?;
        let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(lx))?;
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                ctx.dummy_binding(),
                out_buf,
                aux_routing_buf,
            ],
            bytemuck::bytes_of(&pc),
            h1.num_m_tiles,
            1,
            n_assignments,
        )?;
    }
    Ok(())
}

/// Record one standalone `3D [E, M, K]` `GPTQ INT4` MoE projection.
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    dispatch_gptq_moe_stage_a(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_act,
        n_input_tokens,
        act_dtype,
        out_dtype,
    )?;
    dispatch_gptq_moe_gemm_only(
        ctx,
        rec,
        scratch,
        weight_slab,
        aux_routing_buf,
        aux_word_offset,
        out_buf,
        n_assignments,
        act_dtype,
        out_dtype,
        None,
    )?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record `{gate_slab, up_slab}` `3D [E, M, K]` `GPTQ INT4` MoE siblings sharing a single Stage A
/// and a single `moe_group_routes_bf16` (`cap4`) dispatch when using `Tier A` `CoopMat`.
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out: BufferBinding,
    up_out: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    dispatch_gptq_moe_stage_a(
        ctx,
        rec,
        scratch,
        gate_slab,
        input_act,
        n_input_tokens,
        act_dtype,
        out_dtype,
    )?;
    let has_coop = (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let pre_grouped = if n_assignments > 4 && has_coop {
        let subhdr = lookup_gptq_moe_subheader(gate_slab)?;
        let req_bytes =
            required_moe_route_words(subhdr.num_experts, n_assignments, 2).saturating_mul(4);
        if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
            Some(record_moe_group_routes_bf16_cap4(
                ctx,
                rec,
                scratch,
                aux_routing_buf,
                aux_word_offset,
                subhdr.num_experts,
                n_assignments,
            )?)
        } else {
            None
        }
    } else {
        None
    };
    dispatch_gptq_moe_gemm_only(
        ctx,
        rec,
        scratch,
        gate_slab,
        aux_routing_buf,
        aux_word_offset,
        gate_out,
        n_assignments,
        act_dtype,
        out_dtype,
        pre_grouped,
    )?;
    dispatch_gptq_moe_gemm_only(
        ctx,
        rec,
        scratch,
        up_slab,
        aux_routing_buf,
        aux_word_offset,
        up_out,
        n_assignments,
        act_dtype,
        out_dtype,
        pre_grouped,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record one `3D [E, M, K]` `GPTQ INT4` MoE Draft projection (`Buffer 1` ONLY, `3.125 bpw`).
/// Falls back cleanly to exact `Tier C` SWAR (`moe_gemm_3d_gptq_int4_swar`) when the device
/// lacks integer dot-product support (`Core Rule 16`).
#[allow(clippy::too_many_arguments)]
pub fn record_gptq_int4_moe_3d_draft(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    if !ctx_has_int_dot(ctx) {
        return record_gptq_int4_moe_3d(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_act,
            aux_routing_buf,
            aux_word_offset,
            out_buf,
            n_input_tokens,
            n_assignments,
            act_dtype,
            out_dtype,
            emit_trailing_barrier,
        );
    }
    let (h1, _) = lookup_gptq_headers(weight_slab)?;
    let subhdr = lookup_gptq_moe_subheader(weight_slab)?;
    if subhdr.num_experts == 0 {
        return Err(format!(
            "GPTQ 3D MoE draft '{}' requires num_experts >= 1 (got 0)",
            weight_slab.logical_name
        ));
    }
    let in_stride = match act_dtype {
        NextGenDtype::Fp32 => h1.num_cols,
        _ => h1.num_cols.div_ceil(2),
    };
    let out_stride = match out_dtype {
        NextGenDtype::Fp32 => h1.num_rows,
        _ => h1.num_rows.div_ceil(2),
    };
    let mut stage_a_pc = build_gptq_moe_pc(
        weight_slab,
        n_input_tokens,
        1,
        act_dtype,
        out_dtype,
        in_stride,
        out_stride,
        0,
    )?;
    stage_a_pc.flags |= GPTQ_PC_FLAG_IS_DRAFT_MODE;
    stage_a_pc.act_block_stride_u32 = GPTQ_DRAFT_ACT_BLK_STRIDE_U32;
    let stage_a_pipe = ctx.load_pipeline(
        "act_preslice_gptq_int4_bf16_draft",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    rec.dispatch_raw_pc(
        &stage_a_pipe,
        &[
            input_act,
            BufferBinding::whole(&weight_slab.weight_buf1),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
        ],
        bytemuck::bytes_of(&stage_a_pc),
        h1.num_blk64,
        n_input_tokens,
        1,
    )?;
    rec.compute_barrier();

    let mut gemv_pc = build_gptq_moe_pc(
        weight_slab,
        n_assignments,
        subhdr.num_experts,
        act_dtype,
        out_dtype,
        in_stride,
        out_stride,
        aux_word_offset,
    )?;
    gemv_pc.flags |= GPTQ_PC_FLAG_IS_DRAFT_MODE;
    gemv_pc.act_block_stride_u32 = GPTQ_DRAFT_ACT_BLK_STRIDE_U32;
    let target_lx = if h1.num_m_tiles >= 128 { 64u32 } else { 128u32 };
    let lx = target_lx
        .min(ctx.caps.max_compute_work_group_invocations)
        .max(ctx.base_spec.subgroup_size);
    let pipe = ctx.load_pipeline(
        "moe_gemv_3d_gptq_int4_draft_n1",
        NextGenLayoutKind::LayoutB,
        Some(lx),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight_slab.weight_buf1),
            ctx.dummy_binding(),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            out_buf,
            aux_routing_buf,
        ],
        bytemuck::bytes_of(&gemv_pc),
        h1.num_m_tiles,
        1,
        n_assignments,
    )?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}
