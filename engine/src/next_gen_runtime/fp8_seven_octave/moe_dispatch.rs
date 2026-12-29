// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `3D [E, M, K]` MoE runtime dispatcher for
//! `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`
//! (`engine/src/next_gen_runtime/fp8_seven_octave/moe_dispatch.rs`).
//!
//! Reuses shared `moe_bf16_group_routes_core13` (`cap16`) and `stage_a_fp8_activation_preslice_bf16_verify_core13` Stage A,
//! dispatching `Tier A` (`moe_fp8_gemm_3d_seven_octave_coop`), `Tier B/C`
//! (`moe_fp8_gemm_3d_seven_octave_{sdot,core13}`), or Universal Mode-A `N = 1` Draft
//! (`moe_fp8_gemv_3d_draft_n1_sdot`) / Exact `N = 1` (`moe_fp8_gemv_3d_exact_n1_sdot`).
//!
//! Backed formally by `BitLock.NextGenFp8SevenOctaveSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, fp8_seven_octave}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, fp8_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    Buffer1Header, FormatId, NextGenDtype, NextGenLayoutKind, PC_FLAG_IS_MODE_A_DRAFT,
    PC_FLAG_IS_MOE_3D, PC_FLAG_KULISCH_SLOT_1,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, record_batched_kulisch_indirects,
    record_moe_group_routes_bf16, required_moe_route_words, KulischLaneLease,
    MatrixDispatchScratch,
};
use crate::next_gen_runtime::fp8_seven_octave::{pack_fp8_flags, Fp8SevenOctavePushConstants};
use crate::next_gen_runtime::subtractive_seven_octave::clamp_subtractive_wg_size;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

const FP8_ACT_BLK_STRIDE_WORDS: u32 = 52;
const FP8_ACT_BLK_STRIDE_BYTES: usize = (FP8_ACT_BLK_STRIDE_WORDS as usize) * 4;
const FP8_EXPERT_DESC_ABSENT_U32: u32 = 0xFFFF_FFFF;

/// True when `weight_slab` is a Format-14 `3D [E, M, K]` MoE slab eligible for the dedicated
/// universal Vulkan `1.3+` `FP8` MoE path (`Tier A` CoopMat, `Tier B/C` OpSDot/SWAR, or Draft).
#[inline]
pub(crate) fn can_use_fp8_seven_octave_moe(
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    weight_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
        && n_input_tokens >= 1
        && n_assignments >= 1
        && b1.num_experts >= 1
}

#[inline]
fn resolve_fp8_expert_scale_word_off(hdr1: &Buffer1Header) -> u32 {
    if hdr1.num_experts > 1 && hdr1.expert_desc_word_off != FP8_EXPERT_DESC_ABSENT_U32 {
        hdr1.expert_desc_word_off
    } else {
        FP8_EXPERT_DESC_ABSENT_U32
    }
}

#[inline]
fn resolve_fp8_scalar_scale_bf16(hdr1: &Buffer1Header) -> u32 {
    let bits = hdr1.csr_rowptr_word_off & 0xFFFF;
    if bits != 0 && bits != 0xFFFF {
        bits
    } else {
        0x3F80
    }
}

fn record_fp8_moe_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    hdr1: &Buffer1Header,
    hdr2: Option<&crate::next_gen_runtime::abi::Buffer2Header>,
    input_bf16: BufferBinding,
    n_input_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let orig_k = hdr1.orig_k;
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let needed_bytes = (n_input_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(FP8_ACT_BLK_STRIDE_BYTES);
    if needed_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "FP8 3D MoE Stage A requires {needed_bytes} B for N_in={n_input_tokens} K={orig_k}, exceeding sliced_act_buf capacity {} B",
            scratch.sliced_act_buf.byte_len
        ));
    }
    let stage_a_pipe = ctx.load_pipeline(
        "stage_a_fp8_activation_preslice_bf16_verify_core13",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    let stage_a_pc = Fp8SevenOctavePushConstants {
        m: hdr1.orig_m,
        n: n_input_tokens,
        k: orig_k,
        num_blk64,
        flags: pack_fp8_flags(
            out_dtype,
            NextGenDtype::Bf16,
            FormatId::Fp8E4M3SevenOctaveSplitDraft,
        ) | PC_FLAG_IS_MOE_3D,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: hdr1.num_experts,
        buf1_tiles_data_u32: hdr1.tiles_data_word_off,
        buf2_tile_off_u32: hdr2.map_or(0, |h| h.tile_off_word_off),
        buf2_tiles_data_u32: hdr2.map_or(0, |h| h.tiles_data_word_off),
        weight_scale_bf16_u32: resolve_fp8_scalar_scale_bf16(hdr1),
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32: hdr1.orig_m.div_ceil(2),
        bias_word_offset: 0,
        num_m_tiles: hdr1.orig_m.div_ceil(16),
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset: 0,
        aux_word_offset: 0,
        moe_expert_desc_u32: resolve_fp8_expert_scale_word_off(hdr1),
        split_k_output_stride_u32: 0,
        extra_control_flags: 0,
        raw_act_token_stride_u32: orig_k.div_ceil(2),
        sliced_act_token_stride_u32: num_blk64 * FP8_ACT_BLK_STRIDE_WORDS,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };
    let dummy_binding = BufferBinding::whole(&scratch.act_subblock_norms_buf);
    rec.dispatch_raw_pc(
        &stage_a_pipe,
        &[
            input_bf16,
            dummy_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            dummy_binding,
        ],
        bytemuck::bytes_of(&stage_a_pc),
        num_blk64,
        n_input_tokens,
        1,
    )?;
    Ok(())
}

struct PendingFp8MoeCold<'a> {
    weight_slab: &'a LoadedNextGenWeight,
    weight_buf2_binding: BufferBinding,
    input_bf16: BufferBinding,
    out_bf16: BufferBinding,
    route_binding: BufferBinding,
    cold_push_constants: Fp8SevenOctavePushConstants,
    kulisch_lane: KulischLaneLease,
}

/// Dispatch one or more `epilogue_fp8_kulisch_cold_seven_octave_moe_core13` (`LayoutE`, `WG=64`)
/// indirect failovers sharing a single `compute_to_indirect` and `compute_and_indirect_read_to_compute`
/// barrier pair.
fn record_fp8_moe_cold_indirects(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[PendingFp8MoeCold<'_>],
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_fp8_kulisch_cold_seven_octave_moe_core13",
        NextGenLayoutKind::LayoutE,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    record_batched_kulisch_indirects(rec, pending_items, true, |rec, item| {
        rec.dispatch_indirect_raw_pc(
            &cold_pipe,
            &[
                BufferBinding::whole(&item.weight_slab.weight_buf1),
                item.weight_buf2_binding,
                item.input_bf16,
                ctx.dummy_binding(),
                item.out_bf16,
                item.route_binding,
                item.kulisch_lane.worklist_binding,
            ],
            bytemuck::bytes_of(&item.cold_push_constants),
            item.kulisch_lane.indirect_buffer,
            item.kulisch_lane.indirect_offset,
        )
    })
}

#[allow(clippy::too_many_arguments)]
fn dispatch_fp8_moe_slab<'a>(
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
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
    kulisch_lane_opt: Option<KulischLaneLease>,
) -> Result<Option<PendingFp8MoeCold<'a>>, String> {
    let hdr1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("{}: missing FP8 MoE Buffer1Header", weight_slab.logical_name))?;
    let buf2_bind = weight_slab
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let hdr2_tile_off = weight_slab
        .buf2_header
        .as_ref()
        .map_or(0, |h| h.tile_off_word_off);
    let hdr2_tiles_data = weight_slab
        .buf2_header
        .as_ref()
        .map_or(0, |h| h.tiles_data_word_off);

    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16).max(1);
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => orig_m,
        _ => orig_m.div_ceil(2),
    };
    let raw_act_token_stride_u32 = orig_k.div_ceil(2);
    let expert_scale_word_off = resolve_fp8_expert_scale_word_off(hdr1);
    let scalar_scale_bf16 = resolve_fp8_scalar_scale_bf16(hdr1);

    let use_draft_n1 = is_mode_a_draft && ctx_has_int_dot(ctx);
    let use_exact_n1 = !use_draft_n1
        && max_groups_opt.is_none()
        && ctx_has_int_dot(ctx)
        && (orig_k & 1) == 0
        && n_assignments <= 16;

    let mut flags = pack_fp8_flags(
        out_dtype,
        NextGenDtype::Bf16,
        FormatId::Fp8E4M3SevenOctaveSplitDraft,
    ) | PC_FLAG_IS_MOE_3D;

    if use_draft_n1 {
        flags |= PC_FLAG_IS_MODE_A_DRAFT;
        let wg_x = 128u32.min(ctx.profile.default_local_size_x.max(64));
        let pipe = ctx.load_pipeline(
            "moe_fp8_gemv_3d_draft_n1_sdot",
            NextGenLayoutKind::LayoutB,
            Some(wg_x),
        )?;
        let pc = Fp8SevenOctavePushConstants {
            m: orig_m,
            n: n_assignments,
            k: orig_k,
            num_blk64,
            flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: hdr1.num_experts,
            buf1_tiles_data_u32: hdr1.tiles_data_word_off,
            buf2_tile_off_u32: hdr2_tile_off,
            buf2_tiles_data_u32: hdr2_tiles_data,
            weight_scale_bf16_u32: scalar_scale_bf16,
            act_sliced_base_u32: 0,
            act_raw_bf16_base_u32: 0,
            out_row_stride_u32,
            bias_word_offset: 0,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            token_offset: 0,
            aux_word_offset: route_word_offset,
            moe_expert_desc_u32: expert_scale_word_off,
            split_k_output_stride_u32: 0,
            extra_control_flags: 0,
            raw_act_token_stride_u32,
            sliced_act_token_stride_u32: 0,
            layer_debug_tag: 0,
            unused_zero_guard: 0,
        };
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                buf2_bind,
                input_bf16,
                ctx.dummy_binding(),
                out_bf16,
                route_binding,
            ],
            bytemuck::bytes_of(&pc),
            num_m_tiles,
            n_assignments,
            1,
        )?;
        return Ok(None);
    }

    let kulisch_lane = kulisch_lane_opt.ok_or_else(|| {
        format!(
            "{}: exact FP8 MoE dispatch requires a leased Kulisch lane",
            weight_slab.logical_name
        )
    })?;
    flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);

    if use_exact_n1 {
        let num_cus = ctx.estimated_compute_units().max(1);
        let desired_wg = if num_m_tiles <= num_cus { 256u32 } else { 128u32 };
        let wg_x = desired_wg.min(ctx.profile.default_local_size_x.max(64));
        let pipe = ctx.load_pipeline(
            "moe_fp8_gemv_3d_exact_n1_sdot",
            NextGenLayoutKind::LayoutE,
            Some(wg_x),
        )?;
        let pc = Fp8SevenOctavePushConstants {
            m: orig_m,
            n: n_assignments,
            k: orig_k,
            num_blk64,
            flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: hdr1.num_experts,
            buf1_tiles_data_u32: hdr1.tiles_data_word_off,
            buf2_tile_off_u32: hdr2_tile_off,
            buf2_tiles_data_u32: hdr2_tiles_data,
            weight_scale_bf16_u32: scalar_scale_bf16,
            act_sliced_base_u32: 0,
            act_raw_bf16_base_u32: 0,
            out_row_stride_u32,
            bias_word_offset: 0,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            token_offset: 0,
            aux_word_offset: route_word_offset,
            moe_expert_desc_u32: expert_scale_word_off,
            split_k_output_stride_u32: 0,
            extra_control_flags: 0,
            raw_act_token_stride_u32,
            sliced_act_token_stride_u32: 0,
            layer_debug_tag: 0,
            unused_zero_guard: 0,
        };
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                buf2_bind,
                input_bf16,
                ctx.dummy_binding(),
                out_bf16,
                route_binding,
                kulisch_lane.producer_binding,
            ],
            bytemuck::bytes_of(&pc),
            num_m_tiles,
            n_assignments,
            1,
        )?;
        return Ok(Some(PendingFp8MoeCold {
            weight_slab,
            weight_buf2_binding: buf2_bind,
            input_bf16,
            out_bf16,
            route_binding,
            cold_push_constants: pc,
            kulisch_lane,
        }));
    }

    if let Some(max_groups) = max_groups_opt {
        let desired_wg_x = if ctx.base_spec.subgroup_size == 32 {
            128u32
        } else {
            256u32
        };
        let wg_x = desired_wg_x.min(ctx.profile.default_local_size_x.max(64));
        let active_sg = (wg_x / ctx.base_spec.subgroup_size.max(1)).clamp(1, 8);
        let grid_x = num_m_tiles.div_ceil(active_sg).max(1);
        let pipe = ctx.load_pipeline(
            "moe_fp8_gemm_3d_seven_octave_coop",
            NextGenLayoutKind::LayoutE,
            Some(wg_x),
        )?;
        let pc = Fp8SevenOctavePushConstants {
            m: orig_m,
            n: n_assignments,
            k: orig_k,
            num_blk64,
            flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: max_groups,
            buf1_tiles_data_u32: hdr1.tiles_data_word_off,
            buf2_tile_off_u32: hdr2_tile_off,
            buf2_tiles_data_u32: hdr2_tiles_data,
            weight_scale_bf16_u32: scalar_scale_bf16,
            act_sliced_base_u32: 0,
            act_raw_bf16_base_u32: 0,
            out_row_stride_u32,
            bias_word_offset: 0,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            token_offset: 0,
            aux_word_offset: 0,
            moe_expert_desc_u32: expert_scale_word_off,
            split_k_output_stride_u32: 0,
            extra_control_flags: 0,
            raw_act_token_stride_u32,
            sliced_act_token_stride_u32: num_blk64 * FP8_ACT_BLK_STRIDE_WORDS,
            layer_debug_tag: 0,
            unused_zero_guard: 0,
        };
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight_slab.weight_buf1),
                buf2_bind,
                BufferBinding::whole(&scratch.sliced_act_buf),
                input_bf16,
                out_bf16,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                kulisch_lane.producer_binding,
            ],
            bytemuck::bytes_of(&pc),
            grid_x,
            1,
            max_groups,
        )?;
        // Cold Kulisch MoE shader reads the original direct-route buffer (`route_binding`)
        // indexed by `out_assign` rather than `moe_grouped_routes_buf`.
        let mut cold_push_constants = pc;
        cold_push_constants.num_experts_or_survivors = hdr1.num_experts;
        cold_push_constants.aux_word_offset = route_word_offset;
        return Ok(Some(PendingFp8MoeCold {
            weight_slab,
            weight_buf2_binding: buf2_bind,
            input_bf16,
            out_bf16,
            route_binding,
            cold_push_constants,
            kulisch_lane,
        }));
    }

    let shader_name = if ctx_has_int_dot(ctx) {
        "moe_fp8_gemm_3d_seven_octave_sdot"
    } else {
        "moe_fp8_gemm_3d_seven_octave_core13"
    };
    let wg_x = 128u32.min(ctx.profile.default_local_size_x.max(64));
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutE, Some(wg_x))?;
    let pc = Fp8SevenOctavePushConstants {
        m: orig_m,
        n: n_assignments,
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: hdr1.num_experts,
        buf1_tiles_data_u32: hdr1.tiles_data_word_off,
        buf2_tile_off_u32: hdr2_tile_off,
        buf2_tiles_data_u32: hdr2_tiles_data,
        weight_scale_bf16_u32: scalar_scale_bf16,
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32,
        bias_word_offset: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset: 0,
        aux_word_offset: route_word_offset,
        moe_expert_desc_u32: expert_scale_word_off,
        split_k_output_stride_u32: 0,
        extra_control_flags: 0,
        raw_act_token_stride_u32,
        sliced_act_token_stride_u32: num_blk64 * FP8_ACT_BLK_STRIDE_WORDS,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };
    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight_slab.weight_buf1),
            buf2_bind,
            BufferBinding::whole(&scratch.sliced_act_buf),
            input_bf16,
            out_bf16,
            route_binding,
            kulisch_lane.producer_binding,
        ],
        bytemuck::bytes_of(&pc),
        num_m_tiles,
        n_assignments,
        1,
    )?;
    Ok(Some(PendingFp8MoeCold {
        weight_slab,
        weight_buf2_binding: buf2_bind,
        input_bf16,
        out_bf16,
        route_binding,
        cold_push_constants: pc,
        kulisch_lane,
    }))
}

/// Record a single Format-14 `FP8` `3D [E, M, K]` MoE projection (`gate`, `up`, or `down`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_fp8_seven_octave_moe_3d(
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
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1 = weight_slab
        .buf1_header
        .ok_or_else(|| format!("{}: missing FP8 MoE Buffer1Header", weight_slab.logical_name))?;
    let use_draft_n1 = is_mode_a_draft && ctx_has_int_dot(ctx);
    let use_exact_n1 = !use_draft_n1
        && ctx_has_int_dot(ctx)
        && (hdr1.orig_k & 1) == 0
        && n_assignments <= 16;

    let max_groups_opt = if use_draft_n1 || use_exact_n1 {
        None
    } else {
        record_fp8_moe_stage_a(
            ctx,
            rec,
            scratch,
            &hdr1,
            weight_slab.buf2_header.as_ref(),
            input_bf16,
            n_input_tokens,
            out_dtype,
        )?;
        let use_coop = ctx_has_coop_mat(ctx)
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
            && n_assignments >= 2
            && n_input_tokens > 1;
        let grouped = if use_coop {
            let req_bytes =
                required_moe_route_words(hdr1.num_experts, n_assignments, 4).saturating_mul(4);
            if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
                Some(record_moe_group_routes_bf16(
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
        scratch.clear_stage_a_cache();
        grouped
    };

    let kulisch_lane_opt = if use_draft_n1 {
        None
    } else {
        Some(scratch.lease_kulisch_lane(0))
    };
    if let Some(pending_cold) = dispatch_fp8_moe_slab(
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
        is_mode_a_draft,
        out_dtype,
        kulisch_lane_opt,
    )? {
        record_fp8_moe_cold_indirects(ctx, rec, &[pending_cold])?;
    } else {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record paired Format-14 `FP8` `3D` MoE `{gate, up}` projections sharing ONE Stage-A pre-slice
/// and ONE `moe_bf16_group_routes_core13` (`cap16`) dispatch with a single trailing barrier!
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_fp8_seven_octave_moe_3d_pair(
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
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1_g = gate_slab
        .buf1_header
        .ok_or_else(|| format!("{}: missing FP8 MoE Buffer1Header", gate_slab.logical_name))?;
    let use_draft_n1 = is_mode_a_draft && ctx_has_int_dot(ctx);
    let use_exact_n1 = !use_draft_n1
        && ctx_has_int_dot(ctx)
        && (hdr1_g.orig_k & 1) == 0
        && n_assignments <= 16;

    let max_groups_opt = if use_draft_n1 || use_exact_n1 {
        None
    } else {
        record_fp8_moe_stage_a(
            ctx,
            rec,
            scratch,
            &hdr1_g,
            gate_slab.buf2_header.as_ref(),
            input_bf16,
            n_input_tokens,
            out_dtype,
        )?;
        let use_coop = ctx_has_coop_mat(ctx)
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
            && n_assignments >= 2
            && n_input_tokens > 1;
        let grouped = if use_coop {
            let req_bytes =
                required_moe_route_words(hdr1_g.num_experts, n_assignments, 4).saturating_mul(4);
            if req_bytes <= scratch.moe_grouped_routes_buf.byte_len {
                Some(record_moe_group_routes_bf16(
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
        scratch.clear_stage_a_cache();
        grouped
    };

    let (gate_lane_opt, up_lane_opt) = if use_draft_n1 {
        (None, None)
    } else {
        (
            Some(scratch.lease_kulisch_lane(0)),
            Some(scratch.lease_kulisch_lane(1)),
        )
    };
    let pending_gate = dispatch_fp8_moe_slab(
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
        is_mode_a_draft,
        out_dtype,
        gate_lane_opt,
    )?;
    let pending_up = dispatch_fp8_moe_slab(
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
        is_mode_a_draft,
        out_dtype,
        up_lane_opt,
    )?;
    match (pending_gate, pending_up) {
        (Some(gate_cold), Some(up_cold)) => {
            record_fp8_moe_cold_indirects(ctx, rec, &[gate_cold, up_cold])?;
        }
        _ => {
            rec.compute_barrier();
        }
    }
    Ok(())
}
