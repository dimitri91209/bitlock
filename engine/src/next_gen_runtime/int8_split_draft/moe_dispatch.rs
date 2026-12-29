// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `3D [E, M, K]` MoE runtime dispatcher for
//! `FormatId::Int8Centered7BitSwarTile = 7` (Split-Draft `W8A8 INT8`,
//! `engine/src/next_gen_runtime/int8_split_draft/moe_dispatch.rs`).
//!
//! Reuses shared `moe_bf16_group_routes_core13` (`cap4`) and BF16 Stage A
//! (`stage_a_bf16_activation_preslice_subtractive_seven_octave_core13` with `ACT_LAYOUT_MODE_MOE_PER_TOKEN`),
//! dispatching `Tier A` (`moe_int8_gemm_3d_split_draft_dual_window_coop`), `Tier B/C`
//! (`moe_int8_gemm_3d_split_draft_{sdot,core13}`), or universal 1-dispatch exact `N = 1`
//! (`moe_int8_gemv_3d_exact_n1_sdot`, `SG in {8, 16, 32, 64}`).
//!
//! Backed formally by `BitLock.NextGenInt8SplitDraftSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, int8_split_draft}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, int8_split_draft, subtractive_seven_octave, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    Buffer1Header, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_MOE_PER_TOKEN, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_ROW_SCALE,
    PC_FLAG_IS_MOE_3D, PC_FLAG_KULISCH_SLOT_1,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, record_batched_kulisch_indirects,
    record_moe_group_routes_bf16_cap4, required_moe_route_words, KulischLaneLease,
    MatrixDispatchScratch, STAGE_A_BLK_STRIDE_WORDS,
};
use crate::next_gen_runtime::int8_split_draft::build_int8_push_constants;
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, record_subtractive_seven_octave_stage_a_slice_pass,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// True when `weight_slab` is a Format-7 `W8A8 INT8` `3D [E, M, K]` MoE slab eligible for
/// the universal Vulkan `1.3+` `INT8` MoE path.
#[inline]
pub(crate) fn can_use_int8_split_draft_moe(
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    weight_slab.format_id == FormatId::Int8Centered7BitSwarTile
        && n_input_tokens >= 1
        && n_assignments >= 1
        && b1.num_experts >= 1
}

fn ensure_int8_moe_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    n_input_tokens: u32,
    orig_k: u32,
) -> Result<(), String> {
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let req_bytes = (n_input_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS as usize)
        .saturating_mul(4);
    if req_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "INT8 3D MoE Stage A requires {req_bytes} B for N_in={n_input_tokens} K={orig_k}, exceeding sliced_act_buf capacity {} B",
            scratch.sliced_act_buf.byte_len
        ));
    }
    let base_words = n_input_tokens
        .saturating_mul(num_blk64)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
    record_subtractive_seven_octave_stage_a_slice_pass(
        ctx,
        rec,
        input_bf16,
        None,
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        n_input_tokens,
        orig_k,
        base_words,
        base_words,
        1,
        ACT_LAYOUT_MODE_MOE_PER_TOKEN,
        true,
        NextGenDtype::Bf16,
    )?;
    scratch.clear_stage_a_cache();
    Ok(())
}

struct PendingInt8MoeCold<'a> {
    weight_slab: &'a LoadedNextGenWeight,
    weight_buf2: &'a VulkanDeviceBuffer,
    input_bf16: BufferBinding,
    scale_binding: BufferBinding,
    out_bf16: BufferBinding,
    route_binding: BufferBinding,
    cold_push_constants: MatrixPushConstants,
    kulisch_lane: KulischLaneLease,
}

/// Dispatch one or more `epilogue_int8_kulisch_cold_moe_split_draft_core13` (`LayoutE`, `WG=64`)
/// indirect failovers sharing a single `compute_to_indirect` and `compute_and_indirect_read_to_compute`
/// barrier pair.
fn record_int8_moe_cold_indirects(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[PendingInt8MoeCold<'_>],
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_int8_kulisch_cold_moe_split_draft_core13",
        NextGenLayoutKind::LayoutE,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    record_batched_kulisch_indirects(rec, pending_items, true, |rec, item| {
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                BufferBinding::whole(&item.weight_slab.weight_buf1),
                BufferBinding::whole(item.weight_buf2),
                item.input_bf16,
                item.scale_binding,
                item.out_bf16,
                item.route_binding,
                item.kulisch_lane.worklist_binding,
            ],
            &item.cold_push_constants,
            item.kulisch_lane.indirect_buffer,
            item.kulisch_lane.indirect_offset,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn dispatch_int8_moe_slab<'a>(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight_slab: &'a LoadedNextGenWeight,
    input_bf16: BufferBinding,
    route_binding: BufferBinding,
    route_word_offset: u32,
    out_bf16: BufferBinding,
    n_assignments: u32,
    max_groups_opt: Option<u32>,
    use_exact_n1: bool,
    out_dtype: NextGenDtype,
    kulisch_lane: KulischLaneLease,
) -> Result<PendingInt8MoeCold<'a>, String> {
    let hdr1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer1Header", weight_slab.logical_name))?;
    let hdr2 = weight_slab
        .buf2_header
        .as_ref()
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer2Header", weight_slab.logical_name))?;
    let buf2 = weight_slab
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer2", weight_slab.logical_name))?;

    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16).max(1);
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => orig_m,
        _ => orig_m.div_ceil(2),
    };
    let has_row_scale = weight_slab.column_shift_buf.is_some();
    let scale_bind = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());

    let mut flags = (out_dtype as u32)
        | ((NextGenDtype::Bf16 as u32) << 4)
        | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
        | PC_FLAG_IS_MOE_3D
        | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT)
        | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
    if has_row_scale {
        flags |= PC_FLAG_HAS_ROW_SCALE;
    }

    if use_exact_n1 {
        let mut pc = build_int8_push_constants(
            orig_m,
            n_assignments,
            orig_k,
            num_blk64,
            flags,
            1,
            num_blk64,
            hdr1.tiles_data_word_off,
            hdr2.tile_off_word_off,
            hdr2.tail_csr_rowptr_word_off,
            hdr2.tiles_data_word_off,
            0,
            out_row_stride_u32,
            0,
            0,
            num_m_tiles,
            0,
            1,
        );
        pc.num_experts_or_survivors = hdr1.num_experts;
        pc.aux_word_offset = route_word_offset;
        let num_cus = ctx.estimated_compute_units().max(1);
        let desired_wg = if num_m_tiles <= num_cus { 256u32 } else { 128u32 };
        let wg_x = clamp_subtractive_wg_size(ctx, desired_wg);
        let pipe = ctx.load_pipeline(
            "moe_int8_gemv_3d_exact_n1_sdot",
            NextGenLayoutKind::LayoutE,
            Some(wg_x),
        )?;
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                BufferBinding::whole(buf2),
                input_bf16,
                scale_bind,
                out_bf16,
                route_binding,
                kulisch_lane.producer_binding,
            ],
            &pc,
            num_m_tiles,
            n_assignments,
            1,
        )?;
        return Ok(PendingInt8MoeCold {
            weight_slab,
            weight_buf2: buf2,
            input_bf16,
            scale_binding: scale_bind,
            out_bf16,
            route_binding,
            cold_push_constants: pc,
            kulisch_lane,
        });
    }

    if let Some(max_groups) = max_groups_opt {
        let mut pc = build_int8_push_constants(
            orig_m,
            n_assignments,
            orig_k,
            num_blk64,
            flags,
            1,
            num_blk64,
            hdr1.tiles_data_word_off,
            hdr2.tile_off_word_off,
            hdr2.tail_csr_rowptr_word_off,
            hdr2.tiles_data_word_off,
            0,
            out_row_stride_u32,
            0,
            0,
            num_m_tiles,
            0,
            1,
        );
        pc.num_experts_or_survivors = max_groups;
        pc.aux_word_offset = 0;

        let wg_x_coop = subtractive_coop_wg_size(ctx);
        let rows_per_wg = subtractive_coop_rows_per_wg(ctx, wg_x_coop);
        let _active_sg = subtractive_coop_active_subgroups(ctx, wg_x_coop);
        let grid_x = orig_m.div_ceil(rows_per_wg).max(1);
        let pipe = ctx.load_pipeline(
            "moe_int8_gemm_3d_split_draft_dual_window_coop",
            NextGenLayoutKind::LayoutE,
            Some(wg_x_coop),
        )?;
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                BufferBinding::whole(buf2),
                BufferBinding::whole(&scratch.sliced_act_buf),
                scale_bind,
                out_bf16,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                kulisch_lane.producer_binding,
            ],
            &pc,
            grid_x,
            1,
            max_groups,
        )?;
        // Cold Kulisch MoE shader reads the original direct-route buffer (`route_binding`)
        // indexed by `out_assign` rather than `moe_grouped_routes_buf`.
        let mut cold_push_constants = pc;
        cold_push_constants.num_experts_or_survivors = hdr1.num_experts;
        cold_push_constants.aux_word_offset = route_word_offset;
        return Ok(PendingInt8MoeCold {
            weight_slab,
            weight_buf2: buf2,
            input_bf16,
            scale_binding: scale_bind,
            out_bf16,
            route_binding,
            cold_push_constants,
            kulisch_lane,
        });
    }

    let mut pc = build_int8_push_constants(
        orig_m,
        n_assignments,
        orig_k,
        num_blk64,
        flags,
        1,
        num_blk64,
        hdr1.tiles_data_word_off,
        hdr2.tile_off_word_off,
        hdr2.tail_csr_rowptr_word_off,
        hdr2.tiles_data_word_off,
        0,
        out_row_stride_u32,
        0,
        0,
        num_m_tiles,
        0,
        1,
    );
    pc.num_experts_or_survivors = hdr1.num_experts;
    pc.aux_word_offset = route_word_offset;

    let shader_name = if ctx_has_int_dot(ctx) {
        "moe_int8_gemm_3d_split_draft_sdot"
    } else {
        "moe_int8_gemm_3d_split_draft_core13"
    };
    let wg_bc = clamp_subtractive_wg_size(ctx, 128);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutE, Some(wg_bc))?;
    rec.dispatch(
        &pipe,
        &[
            BufferBinding::whole(&weight_slab.weight_buf1),
            BufferBinding::whole(buf2),
            BufferBinding::whole(&scratch.sliced_act_buf),
            scale_bind,
            out_bf16,
            route_binding,
            kulisch_lane.producer_binding,
        ],
        &pc,
        num_m_tiles,
        n_assignments,
        1,
    )?;
    Ok(PendingInt8MoeCold {
        weight_slab,
        weight_buf2: buf2,
        input_bf16,
        scale_binding: scale_bind,
        out_bf16,
        route_binding,
        cold_push_constants: pc,
        kulisch_lane,
    })
}

/// Record a single Format-7 `W8A8 INT8` `3D [E, M, K]` MoE projection (`gate`, `up`, or `down`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_int8_split_draft_moe_3d(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1 = weight_slab
        .buf1_header
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer1Header", weight_slab.logical_name))?;
    let use_exact_n1 = ctx_has_int_dot(ctx)
        && (hdr1.orig_k & 1) == 0
        && n_assignments <= 16;

    let max_groups_opt = if use_exact_n1 {
        None
    } else {
        ensure_int8_moe_stage_a(ctx, rec, scratch, input_bf16, n_input_tokens, hdr1.orig_k)?;
        let use_coop = ctx_has_coop_mat(ctx)
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
            && n_input_tokens > 1
            && n_assignments >= 2;
        let grouped = if use_coop {
            let req_bytes =
                required_moe_route_words(hdr1.num_experts, n_assignments, 2).saturating_mul(4);
            if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
                Some(record_moe_group_routes_bf16_cap4(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    aux_word_offset,
                    hdr1.num_experts,
                    n_assignments,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        rec.compute_barrier();
        grouped
    };

    let kulisch_lane = scratch.lease_kulisch_lane(0);
    let pending_cold = dispatch_int8_moe_slab(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_assignments,
        max_groups_opt,
        use_exact_n1,
        out_dtype,
        kulisch_lane,
    )?;
    record_int8_moe_cold_indirects(ctx, rec, &[pending_cold])?;
    Ok(())
}

/// Record paired Format-7 `W8A8 INT8` `3D` MoE `{gate, up}` projections sharing ONE Stage-A
/// pre-slice and ONE `moe_group_routes_bf16_cap4` dispatch with a single trailing barrier!
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_int8_split_draft_moe_3d_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out_bf16: BufferBinding,
    up_out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1_g = gate_slab
        .buf1_header
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer1Header", gate_slab.logical_name))?;
    let use_exact_n1 = ctx_has_int_dot(ctx)
        && (hdr1_g.orig_k & 1) == 0
        && n_assignments <= 16;

    let max_groups_opt = if use_exact_n1 {
        None
    } else {
        ensure_int8_moe_stage_a(ctx, rec, scratch, input_bf16, n_input_tokens, hdr1_g.orig_k)?;
        let use_coop = ctx_has_coop_mat(ctx)
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
            && n_input_tokens > 1
            && n_assignments >= 2;
        let grouped = if use_coop {
            let req_bytes =
                required_moe_route_words(hdr1_g.num_experts, n_assignments, 2).saturating_mul(4);
            if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
                Some(record_moe_group_routes_bf16_cap4(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    aux_word_offset,
                    hdr1_g.num_experts,
                    n_assignments,
                )?)
            } else {
                None
            }
        } else {
            None
        };
        rec.compute_barrier();
        grouped
    };

    let gate_lane = scratch.lease_kulisch_lane(0);
    let up_lane = scratch.lease_kulisch_lane(1);
    let pending_gate = dispatch_int8_moe_slab(
        ctx,
        rec,
        scratch,
        gate_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        n_assignments,
        max_groups_opt,
        use_exact_n1,
        out_dtype,
        gate_lane,
    )?;
    let pending_up = dispatch_int8_moe_slab(
        ctx,
        rec,
        scratch,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        up_out_bf16,
        n_assignments,
        max_groups_opt,
        use_exact_n1,
        out_dtype,
        up_lane,
    )?;
    record_int8_moe_cold_indirects(ctx, rec, &[pending_gate, pending_up])?;
    Ok(())
}

/// Record a single-dispatch Format-7 `W8A8 INT8` `3D [E, M, K]` **Draft** MoE projection
/// (`moe_int8_gemv_3d_draft_n1_sdot`, Buffer 1 only, inline raw BF16 slicing) on Wave32 `OpSDot`
/// hardware, falling back cleanly to universal `Tier B/C` (`moe_gemm_3d_int8_split_draft_{sdot,swar}`)
/// on non-Wave32 / non-`OpSDot` Vulkan `1.3+` GPUs (`Core Rule 16`).
#[allow(dead_code, clippy::too_many_arguments)]
pub(crate) fn record_int8_split_draft_moe_3d_draft_n1(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1 = weight_slab
        .buf1_header
        .ok_or_else(|| format!("{}: missing INT8 MoE Buffer1Header", weight_slab.logical_name))?;
    let use_draft_n1 = ctx_has_int_dot(ctx);
    if !use_draft_n1 {
        return record_int8_split_draft_moe_3d(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }

    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16).max(1);
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => orig_m,
        _ => orig_m.div_ceil(2),
    };
    let has_row_scale = weight_slab.column_shift_buf.is_some();
    let scale_bind = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let buf2_bind = weight_slab
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());

    let mut flags = (out_dtype as u32)
        | ((NextGenDtype::Bf16 as u32) << 4)
        | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
        | PC_FLAG_IS_MOE_3D
        | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
    if has_row_scale {
        flags |= PC_FLAG_HAS_ROW_SCALE;
    }

    let mut pc = build_int8_push_constants(
        orig_m,
        n_assignments,
        orig_k,
        num_blk64,
        flags,
        1,
        num_blk64,
        hdr1.tiles_data_word_off,
        0,
        0,
        0,
        0,
        out_row_stride_u32,
        0,
        0,
        num_m_tiles,
        0,
        1,
    );
    pc.num_experts_or_survivors = hdr1.num_experts;
    pc.aux_word_offset = aux_word_offset;

    let num_cus = ctx.estimated_compute_units().max(1);
    let desired_wg = if num_m_tiles >= num_cus.saturating_mul(2) {
        64u32
    } else {
        128u32
    };
    let wg_x = clamp_subtractive_wg_size(ctx, desired_wg);
    let pipe = ctx.load_pipeline(
        "moe_int8_gemv_3d_draft_n1_sdot",
        NextGenLayoutKind::LayoutB,
        Some(wg_x),
    )?;
    rec.dispatch(
        &pipe,
        &[
            BufferBinding::whole(&weight_slab.weight_buf1),
            buf2_bind,
            input_bf16,
            scale_bind,
            out_bf16,
            aux_routing_buf,
        ],
        &pc,
        num_m_tiles,
        n_assignments,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_3d_tensor;
    use crate::next_gen_runtime::abi::{MatrixPushConstants, PC_FLAG_HAS_BIAS};
    use std::sync::Arc;

    fn u32_to_le_bytes(words: &[u32]) -> Vec<u8> {
        let mut out = Vec::with_capacity(words.len() * 4);
        for &w in words {
            out.extend_from_slice(&w.to_le_bytes());
        }
        out
    }

    fn u16_to_le_bytes(vals: &[u16]) -> Vec<u8> {
        let mut out = Vec::with_capacity(vals.len() * 2);
        for &v in vals {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out
    }

    fn le_bytes_to_u16(bytes: &[u8]) -> Vec<u16> {
        bytes
            .chunks_exact(2)
            .map(|c| u16::from_le_bytes([c[0], c[1]]))
            .collect()
    }

    fn le_bytes_to_u32(bytes: &[u8]) -> Vec<u32> {
        bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect()
    }

    /// Encode signed integer mantissa (`i64`) at `2^exp2` to BF16 bits via single exact RNE cast.
    fn exact_i128_dyadic_to_bf16_rne(val: i128, exp2: i32) -> u16 {
        if val == 0 {
            return 0;
        }
        let sign = if val < 0 { 0x8000u16 } else { 0u16 };
        let mag = val.unsigned_abs();
        let msb = 127 - (mag.leading_zeros() as i32);
        let unb_exp = msb + exp2;
        if unb_exp > 127 {
            return sign | 0x7F80;
        }
        let (target_lsb_shift, biased_exp) = if unb_exp < -126 {
            (-133 - exp2, 0u16)
        } else {
            (msb - 7, (unb_exp + 127) as u16)
        };
        let shifted = if target_lsb_shift <= 0 {
            mag << ((-target_lsb_shift) as u32)
        } else {
            let sh = target_lsb_shift as u32;
            let q = if sh >= 128 { 0 } else { mag >> sh };
            let rem_mask = if sh >= 128 {
                u128::MAX
            } else {
                (1u128 << sh) - 1
            };
            let rem = mag & rem_mask;
            let half = if sh > 128 { 0 } else { 1u128 << (sh - 1) };
            if sh > 128 {
                0
            } else if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            }
        };
        if biased_exp == 0 {
            if shifted >= 0x80 {
                return sign | 0x0080;
            }
            return sign | (shifted as u16);
        }
        if shifted >= 0x100 {
            let next_e = biased_exp + 1;
            if next_e >= 255 {
                return sign | 0x7F80;
            }
            return sign | (next_e << 7);
        }
        sign | (biased_exp << 7) | ((shifted & 0x7F) as u16)
    }

    fn bf16_normal_pattern(idx: usize) -> u16 {
        let sign = ((idx & 3) == 1) as u16;
        let exp = 123u16 + ((idx * 7) % 10) as u16; // exponents [-4..+5]
        let mant = ((idx * 37 + 13) & 0x7F) as u16;
        (sign << 15) | (exp << 7) | mant
    }

    fn parse_b1_hdr(words: &[u32]) -> Buffer1Header {
        Buffer1Header {
            magic_u32: words[0],
            format_id: words[1],
            flags: words[2],
            orig_m: words[3],
            orig_k: words[4],
            num_experts: words[5],
            tile_off_word_off: words[6],
            tiles_data_word_off: words[7],
            csr_rowptr_word_off: words[8],
            csr_entries_word_off: words[9],
            expert_desc_word_off: words[10],
            funnel_norms_word_off: words[11],
            csr_chunk_count: words[12],
            n_csr_entries: words[13],
            total_tiles: words[14],
            reserved_zero: words[15],
        }
    }

    fn exact_i8_bf16_dot_bf16(
        w_row: &[i8],
        x_row: &[u16],
        scale_bf16: Option<u16>,
        bias_bf16: Option<u16>,
    ) -> u16 {
        let mut terms: Vec<(i128, i32)> = Vec::new();
        for (&w, &xb) in w_row.iter().zip(x_row.iter()) {
            let e = (xb >> 7) & 0xFF;
            let m = xb & 0x7F;
            let s = (xb >> 15) & 1;
            if e == 0xFF {
                if m != 0 || w == 0 {
                    return 0x7FC0;
                }
                return if (s ^ ((w < 0) as u16)) != 0 {
                    0xFF80
                } else {
                    0x7F80
                };
            }
            if w == 0 || (e | m) == 0 {
                continue;
            }
            let x_exp = if e == 0 { -133 } else { (e as i32) - 134 };
            let x_sig = if e == 0 { m as i128 } else { (0x80 | m) as i128 };
            let p = (w as i128) * x_sig * (if s != 0 { -1 } else { 1 });
            terms.push((p, x_exp));
        }
        let max_e = terms.iter().map(|t| t.1).max().unwrap_or(0);
        // Align at max_e - 64 using exact sticky-LSB collapse for any tiny subnormal tail (`> 64` octaves below max_e).
        let base_e = max_e - 64;
        let mut sum: i128 = 0;
        let mut sticky_pos = false;
        let mut sticky_neg = false;
        for (p, e) in terms {
            let delta = e - base_e;
            if delta >= 0 {
                sum += p << (delta as u32);
            } else {
                let rsh = (-delta) as u32;
                if rsh >= 128 {
                    if p > 0 { sticky_pos = true; } else if p < 0 { sticky_neg = true; }
                } else {
                    let abs_p = p.unsigned_abs();
                    let q = abs_p >> rsh;
                    let rem = abs_p & ((1u128 << rsh) - 1);
                    let signed_q = if p < 0 { -(q as i128) } else { q as i128 };
                    sum += signed_q;
                    if rem != 0 {
                        if p > 0 { sticky_pos = true; } else { sticky_neg = true; }
                    }
                }
            }
        }
        // Only one net sub-ULP sign matters when far outside the 64-bit window above max_e - 64.
        let mut cur_e = base_e;
        if sticky_pos != sticky_neg {
            sum = (sum << 1) + if sticky_pos { 1 } else { -1 };
            cur_e -= 1;
        }
        if let Some(sb) = scale_bf16 {
            let e = (sb >> 7) & 0xFF;
            let m = sb & 0x7F;
            let s = (sb >> 15) & 1;
            let s_exp = if e == 0 { -133 } else { (e as i32) - 134 };
            let s_sig = if e == 0 { m as i128 } else { (0x80 | m) as i128 };
            sum = sum * s_sig * (if s != 0 { -1 } else { 1 });
            cur_e += s_exp;
        }
        if let Some(bb) = bias_bf16 {
            let e = (bb >> 7) & 0xFF;
            let m = bb & 0x7F;
            let s = (bb >> 15) & 1;
            if (e | m) != 0 {
                let b_exp = if e == 0 { -133 } else { (e as i32) - 134 };
                let b_sig = if e == 0 { m as i128 } else { (0x80 | m) as i128 }
                    * (if s != 0 { -1 } else { 1 });
                if b_exp >= cur_e {
                    sum += b_sig << ((b_exp - cur_e) as u32);
                } else {
                    sum = (sum << ((cur_e - b_exp) as u32)) + b_sig;
                    cur_e = b_exp;
                }
            }
        }
        exact_i128_dyadic_to_bf16_rne(sum, cur_e)
    }

    #[test]
    fn test_gpu_gemm_int8_passthrough_coop_exact() {
        let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
        if !ctx_has_coop_mat(&ctx) || !matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64) {
            return;
        }
        for &(m, n, k, use_scale, use_bias, out_dtype) in &[
            (19usize, 17usize, 133usize, false, false, NextGenDtype::Bf16),
            (19, 17, 133, true, true, NextGenDtype::Bf16),
            (32, 16, 128, true, true, NextGenDtype::Fp32),
        ] {
            let mut weights_i8 = Vec::with_capacity(m * k);
            for i in 0..(m * k) {
                let v = match i % 31 {
                    0 => -128i8,
                    1 => 127i8,
                    2 => 0i8,
                    _ => (((i * 37 + 11) % 255) as i32 - 127) as i8,
                };
                weights_i8.push(v);
            }
            let w_bytes: Vec<u8> = weights_i8.iter().map(|&v| v as u8).collect();
            let mut x_bf16 = Vec::with_capacity(n * k);
            for i in 0..(n * k) {
                let v = if i == 3 {
                    0x0001u16 // subnormal
                } else if i == 7 {
                    0x8000u16 // -0.0
                } else if i == 11 {
                    0x3080u16 // deep small octave
                } else {
                    bf16_normal_pattern(i + 5)
                };
                x_bf16.push(v);
            }
            // Keep token 15 with an Inf/NaN check inside BF16 test when scale/bias off
            let scale_bf16: Vec<u16> = (0..m)
                .map(|r| 0x3E80u16 + ((r * 9) & 0x7F) as u16)
                .collect();
            let bias_words: Vec<u32> = if out_dtype == NextGenDtype::Fp32 {
                (0..m)
                    .map(|r| (bf16_normal_pattern(r + 19) as u32) << 16)
                    .collect()
            } else {
                let b16: Vec<u16> = (0..m).map(|r| bf16_normal_pattern(r + 19)).collect();
                let mut words = vec![0u32; m.div_ceil(2)];
                for r in 0..m {
                    words[r >> 1] |= (b16[r] as u32) << ((r & 1) << 4);
                }
                words
            };

            let w_buf = ctx.alloc_and_upload_device(&w_bytes).unwrap();
            let s_buf = ctx.alloc_and_upload_device(&u16_to_le_bytes(&scale_bf16)).unwrap();
            let x_buf = ctx.alloc_and_upload_device(&u16_to_le_bytes(&x_bf16)).unwrap();
            let b_buf = ctx.alloc_and_upload_device(&u32_to_le_bytes(&bias_words)).unwrap();
            let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                m as u32
            } else {
                (m as u32).div_ceil(2)
            };
            let out_bytes = n * (out_stride_u32 as usize) * 4;
            let out_ref = ctx.alloc_and_upload_device(&vec![0u8; out_bytes]).unwrap();
            let out_coop = ctx.alloc_and_upload_device(&vec![0u8; out_bytes]).unwrap();

            let mut pc = MatrixPushConstants::default();
            pc.m = m as u32;
            pc.n = n as u32;
            pc.k = k as u32;
            pc.num_blk64 = (k as u32).div_ceil(64);
            pc.num_m_tiles = (m as u32).div_ceil(16);
            pc.out_row_stride_u32 = out_stride_u32;
            pc.flags = out_dtype.as_u32()
                | (NextGenDtype::Bf16.as_u32() << 4)
                | if use_scale { PC_FLAG_HAS_ROW_SCALE } else { 0 }
                | if use_bias { PC_FLAG_HAS_BIAS } else { 0 };

            let pipe_ref = ctx
                .load_pipeline("gemv_int8_passthrough_core13", NextGenLayoutKind::LayoutB, Some(256))
                .unwrap();
            let pipe_coop = ctx
                .load_pipeline(
                    "gemm_int8_passthrough_coop",
                    NextGenLayoutKind::LayoutB,
                    Some(256),
                )
                .unwrap();

            let mut rec = ctx.begin_recording(true).unwrap();
            rec.dispatch(
                &pipe_ref,
                &[
                    BufferBinding::whole(&w_buf),
                    BufferBinding::whole(&s_buf),
                    BufferBinding::whole(&x_buf),
                    BufferBinding::whole(&b_buf),
                    BufferBinding::whole(&out_ref),
                    ctx.dummy_binding(),
                ],
                &pc,
                pc.num_m_tiles,
                1,
                n as u32,
            )
            .unwrap();
            rec.dispatch(
                &pipe_coop,
                &[
                    BufferBinding::whole(&w_buf),
                    BufferBinding::whole(&s_buf),
                    BufferBinding::whole(&x_buf),
                    BufferBinding::whole(&b_buf),
                    BufferBinding::whole(&out_coop),
                    ctx.dummy_binding(),
                ],
                &pc,
                pc.num_m_tiles,
                (n as u32).div_ceil(16),
                1,
            )
            .unwrap();
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap();

            let ref_bytes = ctx.download_from_device(&out_ref, 0, out_bytes).unwrap();
            let coop_bytes = ctx.download_from_device(&out_coop, 0, out_bytes).unwrap();

            if out_dtype == NextGenDtype::Fp32 {
                let r32 = le_bytes_to_u32(&ref_bytes);
                let c32 = le_bytes_to_u32(&coop_bytes);
                assert_eq!(c32, r32, "gemm_int8_passthrough_coop FP32 mismatch M={m} N={n} K={k}");
            } else {
                let r16 = le_bytes_to_u16(&ref_bytes);
                let c16 = le_bytes_to_u16(&coop_bytes);
                assert_eq!(c16, r16, "gemm_int8_passthrough_coop BF16 mismatch M={m} N={n} K={k}");
                // Spot-check pure-integer Rust oracle on token 0, rows 0..3.
                if !use_scale && !use_bias {
                    for r in 0..3 {
                        let exp = exact_i8_bf16_dot_bf16(
                            &weights_i8[r * k..(r + 1) * k],
                            &x_bf16[0..k],
                            None,
                            None,
                        );
                        assert_eq!(c16[r], exp, "oracle mismatch at tok=0 row={r}");
                    }
                }
            }
        }
    }

    #[test]
    fn test_gpu_moe_gemv_3d_int8_draft_n1_exact() {
        let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
        if !ctx_has_int_dot(&ctx) {
            return;
        }
        let (e_cnt, m, k, n_tok) = (4usize, 19usize, 130usize, 3usize);
        let mut weights_3d = Vec::with_capacity(e_cnt * m * k);
        for i in 0..(e_cnt * m * k) {
            let v = (((i * 29 + 7) % 255) as i32 - 127) as i8;
            weights_3d.push(v);
        }
        let enc_3d = encode_int8_split_draft_3d_tensor(&weights_3d, e_cnt, m, k, 1).unwrap();
        let hdr_3d = parse_b1_hdr(&enc_3d.buf1_words);
        let w_buf1_3d = Arc::new(
            ctx.alloc_and_upload_device(&u32_to_le_bytes(&enc_3d.buf1_words))
                .unwrap(),
        );
        let w_buf2_3d = Arc::new(
            ctx.alloc_and_upload_device(&u32_to_le_bytes(&enc_3d.buf2_words))
                .unwrap(),
        );
        let scales_bf16: Vec<u16> = (0..(e_cnt * m))
            .map(|i| 0x3E80u16 + ((i * 11) & 0x7F) as u16)
            .collect();
        let scale_buf_3d = Arc::new(
            ctx.alloc_and_upload_device(&u16_to_le_bytes(&scales_bf16))
                .unwrap(),
        );

        let x_bf16: Vec<u16> = (0..(n_tok * k)).map(|i| bf16_normal_pattern(i + 3)).collect();
        let x_buf = ctx.alloc_and_upload_device(&u16_to_le_bytes(&x_bf16)).unwrap();

        let routes: Vec<[u32; 2]> = vec![[0, 2], [1, 0], [2, 3], [0, 1], [2, 2], [1, 3]];
        let route_words: Vec<u32> = routes.iter().flat_map(|p| [p[0], p[1]]).collect();
        let route_buf = ctx.alloc_and_upload_device(&u32_to_le_bytes(&route_words)).unwrap();

        for &(use_scale, out_dtype) in &[
            (false, NextGenDtype::Bf16),
            (true, NextGenDtype::Bf16),
            (true, NextGenDtype::Fp32),
        ] {
            let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                m as u32
            } else {
                (m as u32).div_ceil(2)
            };
            let out_bytes = routes.len() * (out_stride_u32 as usize) * 4;
            let out_moe = ctx.alloc_and_upload_device(&vec![0u8; out_bytes]).unwrap();

            let mut flags = (out_dtype as u32)
                | ((NextGenDtype::Bf16 as u32) << 4)
                | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
                | PC_FLAG_IS_MOE_3D
                | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
            if use_scale {
                flags |= PC_FLAG_HAS_ROW_SCALE;
            }
            let num_m_tiles = (m as u32).div_ceil(16);
            let num_blk64 = (k as u32).div_ceil(64);
            let mut pc = build_int8_push_constants(
                m as u32,
                routes.len() as u32,
                k as u32,
                num_blk64,
                flags,
                1,
                num_blk64,
                hdr_3d.tiles_data_word_off,
                0,
                0,
                0,
                0,
                out_stride_u32,
                0,
                0,
                num_m_tiles,
                0,
                1,
            );
            pc.num_experts_or_survivors = e_cnt as u32;
            pc.aux_word_offset = 0;

            let pipe_moe = ctx
                .load_pipeline(
                    "moe_int8_gemv_3d_draft_n1_sdot",
                    NextGenLayoutKind::LayoutB,
                    Some(clamp_subtractive_wg_size(&ctx, 128)),
                )
                .unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            rec.dispatch(
                &pipe_moe,
                &[
                    BufferBinding::whole(&w_buf1_3d),
                    BufferBinding::whole(&w_buf2_3d),
                    BufferBinding::whole(&x_buf),
                    if use_scale {
                        BufferBinding::whole(&scale_buf_3d)
                    } else {
                        ctx.dummy_binding()
                    },
                    BufferBinding::whole(&out_moe),
                    BufferBinding::whole(&route_buf),
                ],
                &pc,
                num_m_tiles,
                routes.len() as u32,
                1,
            )
            .unwrap();
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap();

            let moe_bytes = ctx.download_from_device(&out_moe, 0, out_bytes).unwrap();

            // Verify every routed assignment bit-for-bit against 2D `gemv_int8_split_draft_n1_sdot` (Wave32 path via SpecId 3).
            if ctx.base_spec.subgroup_size != 32 {
                continue;
            }
            let pipe_2d = ctx
                .load_pipeline(
                    "gemv_int8_split_draft_n1_sdot",
                    NextGenLayoutKind::LayoutB,
                    Some(clamp_subtractive_wg_size(&ctx, 128)),
                )
                .unwrap();
            let single_out_bytes = (out_stride_u32 as usize) * 4;
            for (a_idx, &[tok, ex]) in routes.iter().enumerate() {
                let ex_u = ex as usize;
                let tok_u = tok as usize;
                let ex_slice = &weights_3d[ex_u * m * k..(ex_u + 1) * m * k];
                let enc_2d = encode_int8_split_draft_3d_tensor(ex_slice, 1, m, k, 1).unwrap();
                let hdr_2d = parse_b1_hdr(&enc_2d.buf1_words);
                let b1_2d = ctx
                    .alloc_and_upload_device(&u32_to_le_bytes(&enc_2d.buf1_words))
                    .unwrap();
                let b2_2d = ctx
                    .alloc_and_upload_device(&u32_to_le_bytes(&enc_2d.buf2_words))
                    .unwrap();
                let sc_2d = ctx
                    .alloc_and_upload_device(&u16_to_le_bytes(
                        &scales_bf16[ex_u * m..(ex_u + 1) * m],
                    ))
                    .unwrap();
                let out_2d = ctx
                    .alloc_and_upload_device(&vec![0u8; single_out_bytes])
                    .unwrap();

                let x_tok_buf = ctx
                    .alloc_and_upload_device(&u16_to_le_bytes(&x_bf16[tok_u * k..(tok_u + 1) * k]))
                    .unwrap();
                let mut f2d = (out_dtype as u32)
                    | ((NextGenDtype::Bf16 as u32) << 4)
                    | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
                    | (crate::next_gen_runtime::abi::ACT_LAYOUT_MODE_RAW_FP16_DRAFT
                        << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
                if use_scale {
                    f2d |= PC_FLAG_HAS_ROW_SCALE;
                }
                let pc_2d = build_int8_push_constants(
                    m as u32,
                    1,
                    k as u32,
                    num_blk64,
                    f2d,
                    1,
                    num_blk64,
                    hdr_2d.tiles_data_word_off,
                    0,
                    0,
                    0,
                    0,
                    out_stride_u32,
                    0,
                    0,
                    num_m_tiles,
                    0,
                    1,
                );
                let mut rec2 = ctx.begin_recording(true).unwrap();
                rec2.dispatch(
                    &pipe_2d,
                    &[
                        BufferBinding::whole(&b1_2d),
                        BufferBinding::whole(&b2_2d),
                        BufferBinding::whole(&x_tok_buf),
                        ctx.dummy_binding(),
                        BufferBinding::whole(&out_2d),
                        if use_scale {
                            BufferBinding::whole(&sc_2d)
                        } else {
                            ctx.dummy_binding()
                        },
                    ],
                    &pc_2d,
                    num_m_tiles,
                    1,
                    1,
                )
                .unwrap();
                let g2 = rec2.finish().unwrap();
                ctx.submit_and_wait(&g2).unwrap();

                let ref_slice = ctx
                    .download_from_device(&out_2d, 0, single_out_bytes)
                    .unwrap();
                let got_slice = &moe_bytes[a_idx * single_out_bytes..(a_idx + 1) * single_out_bytes];
                assert_eq!(
                    got_slice,
                    &ref_slice[..],
                    "moe_int8_gemv_3d_draft_n1_sdot mismatch at a_idx={a_idx} tok={tok} ex={ex} scale={use_scale} out={out_dtype:?}"
                );
            }
        }
    }
}
