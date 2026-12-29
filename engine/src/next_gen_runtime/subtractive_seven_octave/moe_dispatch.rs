// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Strict `3`-pass Grouped-Route `3D` MoE Cooperative-Matrix dispatcher for
//! `FormatId::Bf16SubtractiveSevenOctave`
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/moe_dispatch.rs`).
//!
//! Runs `Stage A` (`stage_a_bf16_activation_preslice_subtractive_seven_octave_core13` with `ACT_LAYOUT_MODE_MOE_PER_TOKEN`)
//! once across `n_input_tokens`, packs `{act_tok, eid}` routes into `<= 4`-token expert groups via
//! `moe_bf16_group_routes_core13` (`cap4`), dispatches `Pass 1A`
//! (`moe_bf16_gemm_3d_subtractive_seven_octave_dual_window_coop` or
//! `moe_bf16_gemm_3d_subtractive_seven_octave_multimode_ragged_coop`) and optional `Pass 1B`
//! (`moe_bf16_gemm_3d_subtractive_seven_octave_deep_bands_core13`) concurrently in one single wave, and
//! finalizes via `Pass 2` (`epilogue_bf16_subtractive_splitk_rne_core13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, subtractive_seven_octave}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, splitk_planner, subtractive_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    Buffer1Header, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, ACT_LAYOUT_MODE_MOE_PER_TOKEN,
    PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_FORMAT_ID_SHIFT, PC_FLAG_IS_MOE_3D,
    PC_FLAG_IS_SPLIT_K_PASS1, PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES,
    PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, max_moe_assignments_for_routes_buf, record_moe_group_routes_bf16_cap4,
    resolve_effective_group_k_blocks, MatrixDispatchScratch, StageACacheKey, VerifyStageFilter,
    STAGE_A_BLK_STRIDE_WORDS,
};
use crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES;
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_coop_eligible,
    is_subtractive_seven_octave_verify_eligible, record_subtractive_seven_octave_epilogue,
    record_subtractive_seven_octave_stage_a, record_subtractive_seven_octave_stage_a_slice_pass,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
    validate_subtractive_seven_octave_capabilities,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// True when a `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE slab qualifies for the
/// dedicated `3D` MoE path (`Tier A` grouped-route `CoopMat` or universal `Tier B/C` direct-route
/// `OpSDot` / `Core-1.3` SWAR) across all `n_input_tokens >= 1 && n_assignments >= 1`
/// (`0` fallback to retired legacy BF16 shaders).
#[inline]
pub(crate) fn can_use_subtractive_seven_octave_moe_coop(
    ctx: &NextGenVulkanContext,
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    n_input_tokens >= 1
        && n_assignments >= 1
        && b1.num_experts >= 1
        && is_subtractive_seven_octave_verify_eligible(ctx, weight_slab)
}

#[inline]
fn max_moe_assignments_for_partials_budget(
    orig_m: u32,
    has_deep_bands: bool,
    budget_bytes: usize,
) -> u32 {
    let min_slices = 1usize + usize::from(has_deep_bands);
    let per_assign_bytes = (orig_m as usize)
        .saturating_mul(16)
        .saturating_mul(min_slices);
    if per_assign_bytes == 0 {
        return 0;
    }
    let aligned_budget = budget_bytes & !255;
    (aligned_budget / per_assign_bytes).min(u32::MAX as usize) as u32
}

/// Plan `(primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_partials_bytes)` for
/// a `FormatId::Bf16SubtractiveSevenOctave` `3D` MoE chunk using `max_groups` as `grid_z`,
/// computing `primary_slices` first (`target = 4 * CUs`), sizing power-of-two
/// `deep_slices in {0, 1, 2, 4, 8}` (`target_deep = 8 * CUs`) within remaining
/// `max_partials_bytes`, and enforcing `tiles_per_slice % effective_group_k == 0`.
#[allow(clippy::too_many_arguments)]
fn plan_subtractive_seven_octave_moe_split_k(
    original_rows: u32,
    original_cols: u32,
    chunk_assignments: u32,
    max_groups: u32,
    subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    has_deep_bands: bool,
    max_partials_bytes: usize,
) -> Option<(u32, u32, u32, u32, usize)> {
    let one_slice_bytes = (chunk_assignments as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let min_deep_slices = usize::from(has_deep_bands);
    let min_bytes = (one_slice_bytes.saturating_mul(1 + min_deep_slices) + 255) & !255;
    if min_bytes > max_partials_bytes {
        return None;
    }

    let rows_per_wg = 16u32.saturating_mul(subgroups_per_workgroup.clamp(1, 8));
    let workgroups_x = original_rows.div_ceil(rows_per_wg).max(1);
    let num_blk64 = original_cols.div_ceil(64).max(1);
    let effective_group_k = if num_blk64 >= group_k_blocks.max(1) {
        group_k_blocks.max(1)
    } else {
        1
    };
    let num_groups = num_blk64.div_ceil(effective_group_k).max(1);
    let target_wgs = num_compute_units.max(1).saturating_mul(4);
    let base_wgs = concurrent_workgroups_x
        .max(workgroups_x)
        .saturating_mul(max_groups.max(1))
        .max(1);

    // Compute `primary_slices` first, reserving 1 partial slice for `Pass 1B` when `has_deep_bands`.
    let aligned_cap = max_partials_bytes & !255;
    let max_primary_bytes =
        aligned_cap.saturating_sub(min_deep_slices.saturating_mul(one_slice_bytes));
    let max_slices_by_cap = (max_primary_bytes / one_slice_bytes)
        .clamp(1, SPLITK_MAX_SLICES as usize) as u32;
    let max_slices_by_k = (num_blk64 / 4).clamp(1, SPLITK_MAX_SLICES);
    let desired_primary = if base_wgs.saturating_mul(4) >= target_wgs.saturating_mul(3) {
        1
    } else {
        (target_wgs / base_wgs)
            .min(max_slices_by_k)
            .min(num_groups)
            .min(max_slices_by_cap)
            .max(1)
    };
    let groups_per_slice = num_groups.div_ceil(desired_primary).max(1);
    let primary_slices = num_groups.div_ceil(groups_per_slice).max(1);
    let tiles_per_slice = groups_per_slice.saturating_mul(effective_group_k);

    // Size concurrent-aware power-of-two `deep_slices in {0, 1, 2, 4}` (`target_deep = 8 * CUs`,
    // matching `verify_dispatch.rs`: capped to `1` when `base_wgs >= 6 * CUs`, `2` when
    // `>= 2 * CUs`, `4` otherwise; preserving `384`/`128` at `64` CUs) within remaining
    // `max_partials_bytes` so `Pass 1B` avoids excess serial `skip_iter` header walks and
    // `Pass 2` partial-slice bandwidth without reducing `primary_slices`.
    let effective_cus = num_compute_units.max(1);
    let max_deep_slices: u32 = if base_wgs >= effective_cus.saturating_mul(6) {
        1
    } else if base_wgs >= effective_cus.saturating_mul(2) {
        2
    } else {
        4
    };
    let target_deep_wgs = effective_cus.saturating_mul(8);
    let mut deep_slices: u32 = if !has_deep_bands {
        0
    } else {
        let desired_deep = (target_deep_wgs / base_wgs)
            .clamp(1, max_deep_slices)
            .min(num_groups)
            .max(1);
        (1u32 << (31u32 - desired_deep.leading_zeros())).min(max_deep_slices)
    };
    while deep_slices > 1 {
        let needed_bytes = (chunk_assignments as usize)
            .saturating_mul(original_rows as usize)
            .saturating_mul(primary_slices.saturating_add(deep_slices) as usize)
            .saturating_mul(16)
            .max(256);
        let needed_aligned = (needed_bytes + 255) & !255;
        if needed_aligned <= max_partials_bytes {
            break;
        }
        deep_slices >>= 1;
    }

    let total_slices = primary_slices.saturating_add(deep_slices);
    let total_bytes = (chunk_assignments as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(total_slices as usize)
        .saturating_mul(16)
        .max(256);
    let aligned_bytes = (total_bytes + 255) & !255;
    if aligned_bytes <= max_partials_bytes {
        return Some((
            primary_slices,
            deep_slices,
            total_slices,
            tiles_per_slice,
            aligned_bytes,
        ));
    }

    let aligned_single_tiles = num_groups.saturating_mul(effective_group_k);
    let fallback_deep = u32::from(has_deep_bands);
    let fallback_total = 1u32.saturating_add(fallback_deep);
    let fallback_bytes = ((chunk_assignments as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(fallback_total as usize)
        .saturating_mul(16)
        .max(256)
        + 255)
        & !255;
    (fallback_bytes <= max_partials_bytes).then_some((
        1,
        fallback_deep,
        fallback_total,
        aligned_single_tiles,
        fallback_bytes,
    ))
}

#[allow(clippy::too_many_arguments)]
fn ensure_subtractive_moe_stage_a(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    shift_binding: Option<BufferBinding>,
    n_input_tokens: u32,
    orig_k: u32,
    effective_group_k: u32,
    emit_trailing_barrier: bool,
    act_dtype: NextGenDtype,
) -> Result<(), String> {
    let num_blk64 = orig_k.div_ceil(64).max(1);
    let req_bytes = (n_input_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS as usize)
        .saturating_mul(4);
    if req_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "Subtractive 3D MoE Stage A ({:?}) requires {} bytes for N_in={} K={}, exceeding sliced_act_buf capacity {} bytes",
            act_dtype, req_bytes, n_input_tokens, orig_k, scratch.sliced_act_buf.byte_len
        ));
    }
    let shift_handle = shift_binding.map_or(ctx.dummy_ssbo.raw_buffer(), |b| b.buffer);
    let key = StageACacheKey {
        input_buf: input_bf16.buffer,
        input_offset: input_bf16.offset,
        shift_buf: shift_handle,
        n: n_input_tokens,
        k: orig_k,
        with_funnel_norms: false,
        is_karatsuba: true,
        is_subtractive_seven_octave: true,
        act_layout_mode: ACT_LAYOUT_MODE_MOE_PER_TOKEN,
        group_k_blocks: effective_group_k,
        is_moe_3d: true,
        act_dtype,
    };
    if scratch.stage_a_done.contains_key(&key) {
        return Ok(());
    }
    if emit_trailing_barrier {
        let _ = record_subtractive_seven_octave_stage_a(
            ctx,
            rec,
            scratch,
            key,
            input_bf16,
            shift_binding,
            n_input_tokens,
            orig_k,
            num_blk64,
            effective_group_k,
            ACT_LAYOUT_MODE_MOE_PER_TOKEN,
            true,
            act_dtype,
        )?;
        return Ok(());
    }
    // Caller immediately follows with independent `moe_bf16_group_routes_core13` (which emits a single
    // shared `compute_barrier()` covering both `sliced_act_buf` and `moe_grouped_routes_buf`).
    let base_words = n_input_tokens
        .saturating_mul(num_blk64)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
    let offsets = (base_words, base_words);
    if !matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
            | VerifyStageFilter::Pass1BDeepOnly
            | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        record_subtractive_seven_octave_stage_a_slice_pass(
            ctx,
            rec,
            input_bf16,
            shift_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            n_input_tokens,
            orig_k,
            base_words,
            base_words,
            effective_group_k,
            ACT_LAYOUT_MODE_MOE_PER_TOKEN,
            true,
            act_dtype,
        )?;
    }
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_subtractive_moe_pass1_job(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    partials_binding: BufferBinding,
    route_binding: BufferBinding,
    route_word_offset: u32,
    chunk_assignments: u32,
    grid_z: u32,
    primary_slices: u32,
    deep_slices: u32,
    total_slices: u32,
    tiles_per_slice: u32,
    effective_group_k: u32,
    wg_size: u32,
    grid_x: u32,
    use_coop: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let run_primary = matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::All
            | VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
    );
    let run_deep = matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::All
            | VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1BDeepOnly
    );
    if !run_primary && !run_deep {
        return Ok(());
    }

    let b2_hdr = weight_slab.buf2_header.as_ref();
    let weight_buf2_binding = weight_slab
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        weight_buf2_binding,
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        partials_binding,
        route_binding,
    ];

        let is_fp16 = weight_slab.format_id == FormatId::Fp16SubtractiveFourOctave
            || b1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32();
        let act_dtype = if is_fp16 {
            NextGenDtype::Fp16
        } else {
            NextGenDtype::Bf16
        };
        let mut base_pc = SubtractiveSevenOctavePushConstants::from_headers(
            b1,
            b2_hdr,
            chunk_assignments,
            act_dtype,
            out_dtype,
        );
    base_pc.num_experts_or_survivors = grid_z;
    base_pc.flags |=
        PC_FLAG_IS_MOE_3D | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);

    if !use_coop {
        if run_primary {
            let shader = match (is_fp16, ctx_has_int_dot(ctx)) {
                (true, true) => "moe_fp16_gemm_3d_subtractive_four_octave_sdot",
                (true, false) => "moe_fp16_gemm_3d_subtractive_four_octave_core13",
                (false, true) => "moe_bf16_gemm_3d_subtractive_seven_octave_sdot",
                (false, false) => "moe_bf16_gemm_3d_subtractive_seven_octave_core13",
            };
            let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(wg_size))?;
            let mut tier_bc_pc = base_pc;
            if total_slices > 1 {
                tier_bc_pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
            }
            tier_bc_pc.configure_primary_pass(
                total_slices,
                tiles_per_slice,
                effective_group_k,
                0,
                route_word_offset,
            );
            rec.dispatch_raw_pc(
                &pipe,
                &bindings,
                tier_bc_pc.as_bytes(),
                grid_x,
                primary_slices,
                grid_z,
            )?;
        }
        return Ok(());
    }

    if run_primary {
        let use_multimode_ragged = b1.has_non_primary_modes()
            || b1.has_ragged_zero_pad()
            || (base_pc.flags
                & (PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES | PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD))
                != 0
            || (b1.orig_m % 16 != 0)
            || (b1.orig_k % 64 != 0);
        let primary_shader = match (is_fp16, use_multimode_ragged) {
            (true, true) => "moe_fp16_gemm_3d_subtractive_four_octave_multimode_ragged_coop",
            (true, false) => "moe_fp16_gemm_3d_subtractive_four_octave_dual_window_coop",
            (false, true) => "moe_bf16_gemm_3d_subtractive_seven_octave_multimode_ragged_coop",
            (false, false) => "moe_bf16_gemm_3d_subtractive_seven_octave_dual_window_coop",
        };
        let primary_pipe =
            ctx.load_pipeline(primary_shader, NextGenLayoutKind::LayoutB, Some(wg_size))?;
        let mut primary_pc = base_pc;
        if total_slices > 1 {
            primary_pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }
        primary_pc.configure_primary_pass(
            total_slices,
            tiles_per_slice,
            effective_group_k,
            0,
            route_word_offset,
        );
        rec.dispatch_raw_pc(
            &primary_pipe,
            &bindings,
            primary_pc.as_bytes(),
            grid_x,
            primary_slices,
            grid_z,
        )?;
    }

    if run_deep && deep_slices > 0 {
        let deep_shader = if is_fp16 {
            "moe_fp16_gemm_3d_subtractive_four_octave_deep_bands_core13"
        } else {
            "moe_bf16_gemm_3d_subtractive_seven_octave_deep_bands_core13"
        };
        let deep_pipe = ctx.load_pipeline(deep_shader, NextGenLayoutKind::LayoutB, Some(wg_size))?;
        let mut deep_pc = base_pc;
        deep_pc.aux_word_offset = route_word_offset;
        deep_pc.configure_deep_bands_pass(
            total_slices,
            primary_slices,
            effective_group_k,
            0,
            base_pc.deep_bands_dir_word_off,
        );
        rec.dispatch_raw_pc(
            &deep_pipe,
            &bindings,
            deep_pc.as_bytes(),
            grid_x,
            deep_slices,
            grid_z,
        )?;
    }

    Ok(())
}

/// Deferred cold-Kulisch indirect dispatch descriptor for a `3D` MoE `SubtractiveSevenOctave` /
/// `Fp16SubtractiveFourOctave` epilogue pass.
struct PendingSubtractiveMoeCold {
    cold_shader: &'static str,
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    out_binding: BufferBinding,
    aux_routing_buf: BufferBinding,
    push_constants: MatrixPushConstants,
    lease: crate::next_gen_runtime::dispatch_matrix::KulischLaneLease,
}

/// Record the `Pass 2` epilogue producer for a `3D` MoE slab on `lane_index`, returning a deferred
/// cold-Kulisch descriptor when the slab requires cold failover.
#[allow(clippy::too_many_arguments)]
fn record_subtractive_moe_pass2_epilogue_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    orig_m: u32,
    orig_k: u32,
    effective_group_k: u32,
    aux_routing_buf: BufferBinding,
    route_word_offset: u32,
    chunk_assignments: u32,
    chunk_assign_offset: u32,
    total_slices: u32,
    partials_binding: BufferBinding,
    out_binding: BufferBinding,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    lane_index: usize,
) -> Result<Option<PendingSubtractiveMoeCold>, String> {
    if !matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        return Ok(None);
    }
    let fmt_id = if act_dtype == NextGenDtype::Fp16 {
        FormatId::Fp16SubtractiveFourOctave
    } else {
        FormatId::Bf16SubtractiveSevenOctave
    };
    let b1 = weight_slab.buf1_header.as_ref();
    let b2 = weight_slab.buf2_header.as_ref();
    let mut base_mpc = MatrixPushConstants::default();
    base_mpc.m = orig_m;
    base_mpc.n = chunk_assignments;
    base_mpc.k = orig_k;
    base_mpc.num_blk64 = orig_k.div_ceil(64);
    base_mpc.num_m_tiles = orig_m.div_ceil(16);
    base_mpc.split_k_slices = total_slices;
    base_mpc.token_offset = chunk_assign_offset;
    base_mpc.out_row_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
        orig_m
    } else {
        orig_m.div_ceil(2)
    };
    base_mpc.flags = out_dtype.as_u32()
        | (act_dtype.as_u32() << 4)
        | (fmt_id.as_u32() << PC_FLAG_FORMAT_ID_SHIFT)
        | PC_FLAG_IS_MOE_3D
        | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
    base_mpc.set_group_k_blocks(effective_group_k);

    let build_header_backed_epilogue_pc =
        |b1_hdr: &Buffer1Header, lease: &crate::next_gen_runtime::dispatch_matrix::KulischLaneLease| -> MatrixPushConstants {
            let mut epilogue_pc = SubtractiveSevenOctavePushConstants::from_headers(
                b1_hdr,
                b2,
                chunk_assignments,
                act_dtype,
                out_dtype,
            );
            epilogue_pc.m = orig_m;
            epilogue_pc.k = orig_k;
            epilogue_pc.num_blk64 = orig_k.div_ceil(64);
            epilogue_pc.num_m_tiles = orig_m.div_ceil(16);
            epilogue_pc.split_k_slices = total_slices;
            epilogue_pc.token_offset = chunk_assign_offset;
            epilogue_pc.out_row_stride_u32 = base_mpc.out_row_stride_u32;
            epilogue_pc.aux_word_offset = route_word_offset;
            epilogue_pc.group_k_blocks = effective_group_k.max(1);
            epilogue_pc.flags |= PC_FLAG_IS_MOE_3D
                | ((ACT_LAYOUT_MODE_MOE_PER_TOKEN & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
            epilogue_pc.flags &= !crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1;
            epilogue_pc.flags |=
                lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1);
            bytemuck::cast(epilogue_pc)
        };

    if fmt_id == FormatId::Bf16SubtractiveSevenOctave {
        if let Some(b1_hdr) = b1 {
            let lease = scratch.lease_kulisch_lane(lane_index);
            let k_mpc = build_header_backed_epilogue_pc(b1_hdr, &lease);
            let epilogue_wg = clamp_subtractive_wg_size(ctx, 128);
            let ep_shader = if out_dtype == NextGenDtype::Fp16 {
                "epilogue_fp16_splitk_rne_core13"
            } else {
                "epilogue_bf16_subtractive_splitk_kulisch_rne_core13"
            };
            let ep_pipe = ctx.load_pipeline(ep_shader, NextGenLayoutKind::LayoutA, Some(epilogue_wg))?;
            let ep_bindings = [
                partials_binding,
                ctx.dummy_binding(),
                out_binding,
                lease.producer_binding,
            ];
            if out_dtype == NextGenDtype::Fp16 {
                let items = k_mpc.m.div_ceil(2);
                rec.dispatch(
                    &ep_pipe,
                    &ep_bindings,
                    &k_mpc,
                    items.div_ceil(epilogue_wg).max(1),
                    chunk_assignments,
                    1,
                )?;
            } else {
                let token_tile_shift: u32 = if chunk_assignments <= 1 {
                    0
                } else if chunk_assignments <= 2 {
                    1
                } else if chunk_assignments <= 4 {
                    2
                } else if chunk_assignments <= 8 {
                    3
                } else {
                    4
                };
                let token_tile_size = 1u32 << token_tile_shift;
                let rows_per_workgroup = (epilogue_wg >> token_tile_shift).max(1);
                rec.dispatch(
                    &ep_pipe,
                    &ep_bindings,
                    &k_mpc,
                    k_mpc.m.div_ceil(rows_per_workgroup).max(1),
                    chunk_assignments.div_ceil(token_tile_size).max(1),
                    1,
                )?;
            }
            let w2_binding = weight_slab
                .weight_buf2
                .as_deref()
                .map(BufferBinding::whole)
                .unwrap_or_else(|| ctx.dummy_binding());
            return Ok(Some(PendingSubtractiveMoeCold {
                cold_shader: "epilogue_bf16_kulisch_cold_subtractive_moe_core13",
                weight_buf1: BufferBinding::whole(&weight_slab.weight_buf1),
                weight_buf2: w2_binding,
                out_binding,
                aux_routing_buf,
                push_constants: k_mpc,
                lease,
            }));
        }
    }
    if fmt_id == FormatId::Fp16SubtractiveFourOctave {
        let epilogue_wg = clamp_subtractive_wg_size(ctx, 128);
        let ep_pipe = ctx.load_pipeline(
            "epilogue_fp16_splitk_rne_core13",
            NextGenLayoutKind::LayoutA,
            Some(epilogue_wg),
        )?;
        let lease = scratch.lease_kulisch_lane(lane_index);
        let k_mpc = if let Some(b1_hdr) = b1 {
            build_header_backed_epilogue_pc(b1_hdr, &lease)
        } else {
            let mut fallback_pc = base_mpc;
            fallback_pc.aux_word_offset = route_word_offset;
            fallback_pc.flags &= !crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1;
            fallback_pc.flags |=
                lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1);
            fallback_pc
        };
        let ep_bindings = [
            partials_binding,
            ctx.dummy_binding(),
            out_binding,
            lease.producer_binding,
        ];
        let items = k_mpc.m.div_ceil(2);
        rec.dispatch(
            &ep_pipe,
            &ep_bindings,
            &k_mpc,
            items.div_ceil(epilogue_wg).max(1),
            chunk_assignments,
            1,
        )?;
        if b1.is_some() {
            let w2_binding = weight_slab
                .weight_buf2
                .as_deref()
                .map(BufferBinding::whole)
                .unwrap_or_else(|| ctx.dummy_binding());
            return Ok(Some(PendingSubtractiveMoeCold {
                cold_shader: "epilogue_fp16_kulisch_cold_subtractive_moe_core13",
                weight_buf1: BufferBinding::whole(&weight_slab.weight_buf1),
                weight_buf2: w2_binding,
                out_binding,
                aux_routing_buf,
                push_constants: k_mpc,
                lease,
            }));
        }
        return Ok(None);
    }
    record_subtractive_seven_octave_epilogue(
        ctx,
        rec,
        None,
        out_binding,
        partials_binding,
        &base_mpc,
        chunk_assignments,
        out_dtype,
    )?;
    Ok(None)
}

/// Record one deferred cold-Kulisch indirect dispatch for a `3D` MoE slab.
fn record_subtractive_moe_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    pending: &PendingSubtractiveMoeCold,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        pending.cold_shader,
        NextGenLayoutKind::LayoutE,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    let cold_bindings = [
        pending.weight_buf1,
        pending.weight_buf2,
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        pending.out_binding,
        pending.aux_routing_buf,
        pending.lease.worklist_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pending.push_constants,
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_subtractive_moe_pass2_epilogue(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    orig_m: u32,
    orig_k: u32,
    effective_group_k: u32,
    aux_routing_buf: BufferBinding,
    route_word_offset: u32,
    chunk_assignments: u32,
    chunk_assign_offset: u32,
    total_slices: u32,
    partials_binding: BufferBinding,
    out_binding: BufferBinding,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    if let Some(pending_cold) = record_subtractive_moe_pass2_epilogue_producer(
        ctx,
        rec,
        scratch,
        weight_slab,
        orig_m,
        orig_k,
        effective_group_k,
        aux_routing_buf,
        route_word_offset,
        chunk_assignments,
        chunk_assign_offset,
        total_slices,
        partials_binding,
        out_binding,
        act_dtype,
        out_dtype,
        0,
    )? {
        crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
            rec,
            &[pending_cold],
            emit_trailing_barrier,
            |rec, pending| record_subtractive_moe_cold_indirect(ctx, rec, scratch, pending),
        )?;
    } else if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record a standalone `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE projection via
/// `stage_a_bf16_activation_preslice_subtractive_seven_octave_core13` (`ACT_LAYOUT_MODE_MOE_PER_TOKEN`) +
/// `moe_bf16_group_routes_core13` (`cap4`) + `moe_gemm_3d_subtractive_seven_octave_{dual_window,multimode_ragged}_coop` +
/// optional `moe_bf16_gemm_3d_subtractive_seven_octave_deep_bands_core13` + `epilogue_bf16_subtractive_splitk_rne_core13`,
/// chunking assignments automatically whenever `n_assignments` exceeds scratch capacity.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d(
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
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    validate_subtractive_seven_octave_capabilities(ctx, weight_slab, false)?;
    let b1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", weight_slab.logical_name))?;
    if b1.num_experts == 0 {
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave 3D MoE slab '{}' requires num_experts >= 1, got 0",
            weight_slab.logical_name
        ));
    }
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }
    if !can_use_subtractive_seven_octave_moe_coop(
        ctx,
        weight_slab,
        b1,
        n_input_tokens,
        n_assignments,
    ) {
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave 3D MoE slab '{}' is not CoopMat-eligible",
            weight_slab.logical_name
        ));
    }

    let group_cap_shift = 2u32;
    let max_routes_for_coop = max_moe_assignments_for_routes_buf(
        b1.num_experts,
        scratch.moe_grouped_routes_buf.byte_len,
        group_cap_shift,
    );
    let use_coop =
        is_subtractive_seven_octave_coop_eligible(ctx, weight_slab) && max_routes_for_coop > 0;
    let num_blk64 = b1.orig_k.div_ceil(64).max(1);
    let effective_group_k = resolve_effective_group_k_blocks(b1.group_k_blocks(), num_blk64);
    let has_deep_bands = use_coop
        && b1.has_deep_bands()
        && weight_slab
            .buf2_header
            .as_ref()
            .is_some_and(|h| h.has_deep_bands());
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);

    let act_dtype = if weight_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || b1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32()
    {
        NextGenDtype::Fp16
    } else {
        NextGenDtype::Bf16
    };
    let run_group_routes =
        use_coop && !matches!(scratch.verify_stage_filter, VerifyStageFilter::Pass2EpilogueOnly);
    ensure_subtractive_moe_stage_a(
        ctx,
        rec,
        scratch,
        input_bf16,
        shift_binding,
        n_input_tokens,
        b1.orig_k,
        effective_group_k,
        !run_group_routes,
        act_dtype,
    )?;

    let max_by_routes = if use_coop {
        max_routes_for_coop
    } else {
        n_assignments
    };
    let max_by_partials = max_moe_assignments_for_partials_budget(
        b1.orig_m,
        has_deep_bands,
        scratch.splitk_partials_buf.byte_len,
    );
    let chunk_cap = n_assignments.min(max_by_routes).min(max_by_partials);
    if chunk_cap == 0 {
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave 3D MoE slab '{}' (M={}, E={}, deep={}) exceeds scratch capacity (routes={} B, partials={} B)",
            weight_slab.logical_name,
            b1.orig_m,
            b1.num_experts,
            has_deep_bands,
            scratch.moe_grouped_routes_buf.byte_len,
            scratch.splitk_partials_buf.byte_len
        ));
    }

    let wg_size = if use_coop {
        subtractive_coop_wg_size(ctx)
    } else {
        clamp_subtractive_wg_size(ctx, 256)
    };
    let subgroups_per_wg = if use_coop {
        subtractive_coop_active_subgroups(ctx, wg_size)
    } else {
        1
    };
    let rows_per_wg = if use_coop {
        subtractive_coop_rows_per_wg(ctx, wg_size)
    } else {
        16
    };
    let grid_x = b1.orig_m.div_ceil(rows_per_wg).max(1);
    let num_cu = ctx.estimated_compute_units().max(1);

    let mut chunk_offset = 0u32;
    while chunk_offset < n_assignments {
        let chunk_n = (n_assignments - chunk_offset).min(chunk_cap);
        let chunk_aux_off = aux_word_offset.saturating_add(chunk_offset.saturating_mul(2));
        let (grid_z, route_binding, route_word_offset) = if use_coop {
            let max_groups = if run_group_routes {
                record_moe_group_routes_bf16_cap4(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    chunk_aux_off,
                    b1.num_experts,
                    chunk_n,
                )?
            } else {
                chunk_n
                    .min(b1.num_experts.saturating_add(chunk_n >> group_cap_shift))
                    .max(1)
            };
            (
                max_groups,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                0u32,
            )
        } else {
            (chunk_n, aux_routing_buf, chunk_aux_off)
        };
        let (primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_bytes) =
            plan_subtractive_seven_octave_moe_split_k(
                b1.orig_m,
                b1.orig_k,
                chunk_n,
                grid_z,
                subgroups_per_wg,
                num_cu,
                grid_x,
                effective_group_k,
                has_deep_bands,
                scratch.splitk_partials_buf.byte_len,
            )
            .ok_or_else(|| {
                format!(
                    "FormatId::Bf16SubtractiveSevenOctave 3D MoE Split-K planning failed for '{}' (M={}, K={}, chunk_n={})",
                    weight_slab.logical_name, b1.orig_m, b1.orig_k, chunk_n
                )
            })?;
        let partials_binding =
            BufferBinding::slice(&scratch.splitk_partials_buf, 0, aligned_bytes as u64);

        record_subtractive_moe_pass1_job(
            ctx,
            rec,
            scratch,
            weight_slab,
            b1,
            partials_binding,
            route_binding,
            route_word_offset,
            chunk_n,
            grid_z,
            primary_slices,
            deep_slices,
            total_slices,
            tiles_per_slice,
            effective_group_k,
            wg_size,
            grid_x,
            use_coop,
            out_dtype,
        )?;
        rec.compute_barrier();

        let next_chunk_offset = chunk_offset + chunk_n;
        record_subtractive_moe_pass2_epilogue(
            ctx,
            rec,
            scratch,
            weight_slab,
            b1.orig_m,
            b1.orig_k,
            effective_group_k,
            aux_routing_buf,
            chunk_aux_off,
            chunk_n,
            chunk_offset,
            total_slices,
            partials_binding,
            out_bf16,
            act_dtype,
            out_dtype,
            next_chunk_offset < n_assignments || emit_trailing_barrier,
        )?;

        chunk_offset = next_chunk_offset;
    }

    Ok(())
}

/// Record `{gate_slab, up_slab}` `FormatId::Bf16SubtractiveSevenOctave` `3D` MoE sibling
/// projections with a single shared `Stage A` (`ACT_LAYOUT_MODE_MOE_PER_TOKEN`) and single shared
/// `moe_bf16_group_routes_core13` dispatch per chunk, binding strictly disjoint `splitk_partials_buf`
/// slices so `gate` and `up` overlap `Pass 1A/1B` and `Pass 2` concurrently with zero data races
/// (falling back to barrier-serialized `gate` -> `up` if scratch cannot hold both slices at once).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d_pair(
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
    validate_subtractive_seven_octave_capabilities(ctx, gate_slab, false)?;
    validate_subtractive_seven_octave_capabilities(ctx, up_slab, false)?;
    let gate_b1 = gate_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", gate_slab.logical_name))?;
    let up_b1 = up_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", up_slab.logical_name))?;
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }

    let same_shift = gate_slab
        .column_shift_buf
        .as_deref()
        .map(|b| BufferBinding::whole(b).buffer)
        == up_slab
            .column_shift_buf
            .as_deref()
            .map(|b| BufferBinding::whole(b).buffer);
    let num_blk64 = gate_b1.orig_k.div_ceil(64).max(1);
    let gate_group_k = resolve_effective_group_k_blocks(gate_b1.group_k_blocks(), num_blk64);
    let up_group_k =
        resolve_effective_group_k_blocks(up_b1.group_k_blocks(), up_b1.orig_k.div_ceil(64).max(1));

    let gate_is_fp16 = gate_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || gate_b1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32();
    let up_is_fp16 = up_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || up_b1.format_id == FormatId::Fp16SubtractiveFourOctave.as_u32();
    let act_dtype = if gate_is_fp16 {
        NextGenDtype::Fp16
    } else {
        NextGenDtype::Bf16
    };
    let can_share = same_shift
        && gate_is_fp16 == up_is_fp16
        && gate_b1.orig_k == up_b1.orig_k
        && gate_b1.num_experts == up_b1.num_experts
        && gate_group_k == up_group_k
        && can_use_subtractive_seven_octave_moe_coop(
            ctx,
            gate_slab,
            gate_b1,
            n_input_tokens,
            n_assignments,
        )
        && can_use_subtractive_seven_octave_moe_coop(
            ctx,
            up_slab,
            up_b1,
            n_input_tokens,
            n_assignments,
        );

    if !can_share {
        record_subtractive_seven_octave_moe_3d(
            ctx,
            rec,
            scratch,
            gate_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
            true,
        )?;
        return record_subtractive_seven_octave_moe_3d(
            ctx,
            rec,
            scratch,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
            true,
        );
    }

    let group_cap_shift = 2u32;
    let max_routes_for_coop = max_moe_assignments_for_routes_buf(
        gate_b1.num_experts,
        scratch.moe_grouped_routes_buf.byte_len,
        group_cap_shift,
    );
    let use_coop = is_subtractive_seven_octave_coop_eligible(ctx, gate_slab)
        && is_subtractive_seven_octave_coop_eligible(ctx, up_slab)
        && max_routes_for_coop > 0;
    let run_group_routes =
        use_coop && !matches!(scratch.verify_stage_filter, VerifyStageFilter::Pass2EpilogueOnly);
    let shift_binding = gate_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);
    ensure_subtractive_moe_stage_a(
        ctx,
        rec,
        scratch,
        input_bf16,
        shift_binding,
        n_input_tokens,
        gate_b1.orig_k,
        gate_group_k,
        !run_group_routes,
        act_dtype,
    )?;
    let gate_has_deep = use_coop
        && gate_b1.has_deep_bands()
        && gate_slab
            .buf2_header
            .as_ref()
            .is_some_and(|h| h.has_deep_bands());
    let up_has_deep = use_coop
        && up_b1.has_deep_bands()
        && up_slab
            .buf2_header
            .as_ref()
            .is_some_and(|h| h.has_deep_bands());

    let total_partials_cap = scratch.splitk_partials_buf.byte_len;
    let max_by_routes = if use_coop {
        max_routes_for_coop
    } else {
        n_assignments
    };
    let max_by_single_partials = max_moe_assignments_for_partials_budget(
        gate_b1.orig_m,
        gate_has_deep,
        total_partials_cap,
    )
    .min(max_moe_assignments_for_partials_budget(
        up_b1.orig_m,
        up_has_deep,
        total_partials_cap,
    ));
    let chunk_cap = n_assignments.min(max_by_routes).min(max_by_single_partials);
    if chunk_cap == 0 {
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave 3D MoE pair ('{}', '{}') exceeds scratch capacity",
            gate_slab.logical_name, up_slab.logical_name
        ));
    }

    let wg_size = if use_coop {
        subtractive_coop_wg_size(ctx)
    } else {
        clamp_subtractive_wg_size(ctx, 256)
    };
    let subgroups_per_wg = if use_coop {
        subtractive_coop_active_subgroups(ctx, wg_size)
    } else {
        1
    };
    let rows_per_wg = if use_coop {
        subtractive_coop_rows_per_wg(ctx, wg_size)
    } else {
        16
    };
    let gate_grid_x = gate_b1.orig_m.div_ceil(rows_per_wg).max(1);
    let up_grid_x = up_b1.orig_m.div_ceil(rows_per_wg).max(1);
    let combined_grid_x = gate_grid_x.saturating_add(up_grid_x);
    let num_cu = ctx.estimated_compute_units().max(1);

    let mut chunk_offset = 0u32;
    while chunk_offset < n_assignments {
        let chunk_n = (n_assignments - chunk_offset).min(chunk_cap);
        let chunk_aux_off = aux_word_offset.saturating_add(chunk_offset.saturating_mul(2));
        let (grid_z, route_binding, route_word_offset) = if use_coop {
            let max_groups = if run_group_routes {
                record_moe_group_routes_bf16_cap4(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    chunk_aux_off,
                    gate_b1.num_experts,
                    chunk_n,
                )?
            } else {
                chunk_n
                    .min(gate_b1.num_experts.saturating_add(chunk_n >> group_cap_shift))
                    .max(1)
            };
            (
                max_groups,
                BufferBinding::whole(&scratch.moe_grouped_routes_buf),
                0u32,
            )
        } else {
            (chunk_n, aux_routing_buf, chunk_aux_off)
        };

        // Try concurrent disjoint-slice Split-K for `{gate, up}` (`1` barrier after Pass 1, `1` after Pass 2).
        let half_budget = (total_partials_cap / 2) & !255;
        let concurrent_plans = plan_subtractive_seven_octave_moe_split_k(
            gate_b1.orig_m,
            gate_b1.orig_k,
            chunk_n,
            grid_z,
            subgroups_per_wg,
            num_cu,
            combined_grid_x,
            gate_group_k,
            gate_has_deep,
            half_budget,
        )
        .and_then(|gate_plan| {
            let rem_budget = total_partials_cap.saturating_sub(gate_plan.4);
            let up_plan = plan_subtractive_seven_octave_moe_split_k(
                up_b1.orig_m,
                up_b1.orig_k,
                chunk_n,
                grid_z,
                subgroups_per_wg,
                num_cu,
                combined_grid_x,
                up_group_k,
                up_has_deep,
                rem_budget,
            )?;
            (gate_plan.4.saturating_add(up_plan.4) <= total_partials_cap)
                .then_some((gate_plan, up_plan))
        });

        if let Some((gate_plan, up_plan)) = concurrent_plans {
            let gate_partials =
                BufferBinding::slice(&scratch.splitk_partials_buf, 0, gate_plan.4 as u64);
            let up_partials = BufferBinding::slice(
                &scratch.splitk_partials_buf,
                gate_plan.4 as u64,
                up_plan.4 as u64,
            );
            record_subtractive_moe_pass1_job(
                ctx,
                rec,
                scratch,
                gate_slab,
                gate_b1,
                gate_partials,
                route_binding,
                route_word_offset,
                chunk_n,
                grid_z,
                gate_plan.0,
                gate_plan.1,
                gate_plan.2,
                gate_plan.3,
                gate_group_k,
                wg_size,
                gate_grid_x,
                use_coop,
                out_dtype,
            )?;
            record_subtractive_moe_pass1_job(
                ctx,
                rec,
                scratch,
                up_slab,
                up_b1,
                up_partials,
                route_binding,
                route_word_offset,
                chunk_n,
                grid_z,
                up_plan.0,
                up_plan.1,
                up_plan.2,
                up_plan.3,
                up_group_k,
                wg_size,
                up_grid_x,
                use_coop,
                out_dtype,
            )?;
            rec.compute_barrier();

            let mut pending_cold = Vec::with_capacity(2);
            if let Some(pending) = record_subtractive_moe_pass2_epilogue_producer(
                ctx,
                rec,
                scratch,
                gate_slab,
                gate_b1.orig_m,
                gate_b1.orig_k,
                gate_group_k,
                aux_routing_buf,
                chunk_aux_off,
                chunk_n,
                chunk_offset,
                gate_plan.2,
                gate_partials,
                gate_out_bf16,
                act_dtype,
                out_dtype,
                0,
            )? {
                pending_cold.push(pending);
            }
            if let Some(pending) = record_subtractive_moe_pass2_epilogue_producer(
                ctx,
                rec,
                scratch,
                up_slab,
                up_b1.orig_m,
                up_b1.orig_k,
                up_group_k,
                aux_routing_buf,
                chunk_aux_off,
                chunk_n,
                chunk_offset,
                up_plan.2,
                up_partials,
                up_out_bf16,
                act_dtype,
                out_dtype,
                1,
            )? {
                pending_cold.push(pending);
            }
            if pending_cold.is_empty() {
                rec.compute_barrier();
            } else {
                crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                    rec,
                    &pending_cold,
                    true,
                    |rec, pending| record_subtractive_moe_cold_indirect(ctx, rec, scratch, pending),
                )?;
            }
        } else {
            // Safe serialized fallback sharing the already-computed Stage A and routing buffer.
            for (slab, b1, group_k, has_deep, grid_x, out_binding) in [
                (gate_slab, gate_b1, gate_group_k, gate_has_deep, gate_grid_x, gate_out_bf16),
                (up_slab, up_b1, up_group_k, up_has_deep, up_grid_x, up_out_bf16),
            ] {
                let (primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_bytes) =
                    plan_subtractive_seven_octave_moe_split_k(
                        b1.orig_m,
                        b1.orig_k,
                        chunk_n,
                        grid_z,
                        subgroups_per_wg,
                        num_cu,
                        grid_x,
                        group_k,
                        has_deep,
                        total_partials_cap,
                    )
                    .ok_or_else(|| {
                        format!(
                            "FormatId::Bf16SubtractiveSevenOctave 3D MoE serialized pair planning failed for '{}'",
                            slab.logical_name
                        )
                    })?;
                let partials_binding =
                    BufferBinding::slice(&scratch.splitk_partials_buf, 0, aligned_bytes as u64);
                record_subtractive_moe_pass1_job(
                    ctx,
                    rec,
                    scratch,
                    slab,
                    b1,
                    partials_binding,
                    route_binding,
                    route_word_offset,
                    chunk_n,
                    grid_z,
                    primary_slices,
                    deep_slices,
                    total_slices,
                    tiles_per_slice,
                    group_k,
                    wg_size,
                    grid_x,
                    use_coop,
                    out_dtype,
                )?;
                rec.compute_barrier();
                record_subtractive_moe_pass2_epilogue(
                    ctx,
                    rec,
                    scratch,
                    slab,
                    b1.orig_m,
                    b1.orig_k,
                    group_k,
                    aux_routing_buf,
                    chunk_aux_off,
                    chunk_n,
                    chunk_offset,
                    total_slices,
                    partials_binding,
                    out_binding,
                    act_dtype,
                    out_dtype,
                    true,
                )?;
            }
        }

        chunk_offset += chunk_n;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
    use crate::next_gen_codec::binary_format::{
        bf16_pack, pack_column_shifts_i8, FormatId as CodecFormatId,
    };
    use crate::next_gen_codec::column_shift::clamp_column_shifts_for_unbiased_anchor;
    use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header};
    use crate::next_gen_runtime::dispatch_matrix::{record_moe_3d_bf16, record_moe_3d_bf16_pair};
    use crate::next_gen_runtime::oracle_tests::exact_bf16_dot_rne;
    use std::sync::Arc;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn test_subtractive_moe_3d_pair_concurrent_chunked_and_fp32_exact() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let mut rng = 0x5A3D_C00B_100F_0042u64;

        let (num_experts, rows, cols) = (4usize, 35usize, 130usize);
        let mut gate_w = vec![0u16; num_experts * rows * cols];
        let mut up_w = vec![0u16; num_experts * rows * cols];
        let mut shifts: Vec<i8> = (0..cols).map(|c| ((c % 5) as i8) - 2).collect();

        for e in 0..num_experts {
            for r in 0..rows {
                for c in 0..cols {
                    let hg = splitmix64(&mut rng);
                    let hu = splitmix64(&mut rng);
                    let sg = ((hg >> 63) & 1) as u16;
                    let su = ((hu >> 63) & 1) as u16;
                    // Gate: finite within 4 octaves (0 deep bands); Up: Mode 3 sparse tile + deep-band outliers!
                    gate_w[(e * rows + r) * cols + c] =
                        bf16_pack(sg, 124 + ((hg & 3) as u16), ((hg >> 8) & 0x7F) as u16);
                    up_w[(e * rows + r) * cols + c] = if e == 1 && r < 16 && c < 128 {
                        0x0000
                    } else if (e + r + c) % 23 == 0 {
                        bf16_pack(su, 108, ((hu >> 8) & 0x7F) as u16)
                    } else {
                        bf16_pack(su, 123 + ((hu & 3) as u16), ((hu >> 8) & 0x7F) as u16)
                    };
                }
            }
        }
        clamp_column_shifts_for_unbiased_anchor(
            &[(&gate_w, num_experts * rows), (&up_w, num_experts * rows)],
            cols,
            &mut shifts,
        );

        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: true,
        };
        let k_pad = cols.div_ceil(64) * 64;
        let shift_buf = Arc::new(
            ctx.alloc_and_upload_device(bytemuck::cast_slice(&pack_column_shifts_i8(
                &shifts, k_pad,
            )))
            .unwrap(),
        );
        let upload_slab = |name: &str, w: &[u16]| {
            let enc = encode_bf16_subtractive_seven_octave_tensor(
                w,
                num_experts,
                rows,
                cols,
                &shifts,
                opts,
            )
            .unwrap();
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
            let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
            LoadedNextGenWeight {
                logical_name: name.to_string(),
                format_id: FormatId::Bf16SubtractiveSevenOctave,
                orig_dtype: "BF16".to_string(),
                orig_shape: vec![num_experts, rows, cols],
                buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
                weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
                column_shift_buf: Some(Arc::clone(&shift_buf)),
                paired_perm_group: None,
            }
        };
        let gate_slab = upload_slab("test.moe_pair.gate", &gate_w);
        let up_slab = upload_slab("test.moe_pair.up", &up_w);

        // 18 tokens routed to expert 0 (forces 16-token full group + 2-token tail group!) + mixed experts.
        let n_in = 18usize;
        let mut routes: Vec<(u32, u32)> = Vec::with_capacity(36);
        for tok in 0..n_in as u32 {
            routes.push((tok, 0));
            routes.push((tok, (tok % (num_experts as u32 - 1)) + 1));
        }
        let n_assign = routes.len();
        let x_stride_u16 = cols.div_ceil(2) * 2;
        let out_stride_u16 = rows.div_ceil(2) * 2;
        let mut x_padded = vec![0u16; n_in * x_stride_u16];
        for tok in 0..n_in {
            for c in 0..cols {
                let h = splitmix64(&mut rng);
                let sign = ((h >> 63) & 1) as u16;
                x_padded[tok * x_stride_u16 + c] = if (tok + c) % 29 == 0 {
                    bf16_pack(sign, 0, (((h >> 8) & 0x7E) as u16) | 1) // 260-octave subnormal
                } else {
                    bf16_pack(sign, 121 + ((h % 12) as u16), ((h >> 8) & 0x7F) as u16)
                };
            }
        }
        let aux_words: Vec<u32> = routes.iter().flat_map(|&(t, e)| [t, e]).collect();
        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_padded))
            .unwrap();
        let aux_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
            .unwrap();
        let out_bf16_bytes = n_assign * out_stride_u16 * 2;
        let gate_out_dev = ctx
            .allocator
            .alloc_device_buffer(out_bf16_bytes.max(256))
            .unwrap();
        let up_out_dev = ctx
            .allocator
            .alloc_device_buffer(out_bf16_bytes.max(256))
            .unwrap();

        // 1. Concurrent disjoint-partials pair path AND 2. Tight-scratch chunked serialized fallback.
        for tight_scratch in [false, true] {
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                    .unwrap();
            if tight_scratch {
                // Force assignment chunking (`chunk_cap < n_assign`) + serialized fallback!
                let tiny_partials = ((10usize * rows * 16 * 2) + 255) & !255;
                scratch.splitk_partials_buf =
                    ctx.allocator.alloc_device_buffer(tiny_partials).unwrap();
            }
            let mut rec = ctx.begin_recording(true).unwrap();
            record_moe_3d_bf16_pair(
                &ctx,
                &mut rec,
                &mut scratch,
                &gate_slab,
                &up_slab,
                BufferBinding::whole(&x_dev),
                BufferBinding::whole(&aux_dev),
                0,
                BufferBinding::whole(&gate_out_dev),
                BufferBinding::whole(&up_out_dev),
                n_in as u32,
                n_assign as u32,
                NextGenDtype::Bf16,
            )
            .expect("record_moe_3d_bf16_pair FormatId 10");
            ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();

            let gate_raw = ctx
                .download_from_device(&gate_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let up_raw = ctx
                .download_from_device(&up_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let gate_u16: &[u16] = bytemuck::cast_slice(&gate_raw);
            let up_u16: &[u16] = bytemuck::cast_slice(&up_raw);
            for (a_idx, &(tok, eid)) in routes.iter().enumerate() {
                let x_row = &x_padded
                    [(tok as usize) * x_stride_u16..(tok as usize) * x_stride_u16 + cols];
                for r in 0..rows {
                    let w_off = ((eid as usize) * rows + r) * cols;
                    assert_eq!(
                        gate_u16[a_idx * out_stride_u16 + r],
                        exact_bf16_dot_rne(x_row, &gate_w[w_off..w_off + cols], None),
                        "pair gate tight={tight_scratch} assign={a_idx} row={r}"
                    );
                    assert_eq!(
                        up_u16[a_idx * out_stride_u16 + r],
                        exact_bf16_dot_rne(x_row, &up_w[w_off..w_off + cols], None),
                        "pair up tight={tight_scratch} assign={a_idx} row={r}"
                    );
                }
            }
        }

        // 3. Standalone 3D MoE with NextGenDtype::Fp32 output verified bit-exact vs pure-integer Passthrough.
        let out_fp32_bytes = n_assign * rows * 4;
        let out_fp32_dev = ctx
            .allocator
            .alloc_device_buffer(out_fp32_bytes.max(256))
            .unwrap();
        let ref_fp32_dev = ctx
            .allocator
            .alloc_device_buffer(out_fp32_bytes.max(256))
            .unwrap();
        let up_passthrough = LoadedNextGenWeight {
            logical_name: "test.moe_pair.up_passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![num_experts, rows, cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&up_w))
                    .unwrap(),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch =
            MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                .unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_moe_3d_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &up_slab,
            BufferBinding::whole(&x_dev),
            BufferBinding::whole(&aux_dev),
            0,
            BufferBinding::whole(&out_fp32_dev),
            n_in as u32,
            n_assign as u32,
            NextGenDtype::Fp32,
        )
        .expect("record_moe_3d_bf16 FP32 FormatId 10");
        record_moe_3d_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &up_passthrough,
            BufferBinding::whole(&x_dev),
            BufferBinding::whole(&aux_dev),
            0,
            BufferBinding::whole(&ref_fp32_dev),
            n_in as u32,
            n_assign as u32,
            NextGenDtype::Fp32,
        )
        .expect("record_moe_3d_bf16 FP32 Passthrough");
        ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();
        let fp32_raw = ctx
            .download_from_device(&out_fp32_dev, 0, out_fp32_bytes)
            .unwrap();
        let ref_raw = ctx
            .download_from_device(&ref_fp32_dev, 0, out_fp32_bytes)
            .unwrap();
        let fp32_u32: &[u32] = bytemuck::cast_slice(&fp32_raw);
        let ref_u32: &[u32] = bytemuck::cast_slice(&ref_raw);
        assert_eq!(fp32_u32, ref_u32, "3D MoE FP32 output drifted vs pure-integer Passthrough");
    }

    #[test]
    fn test_subtractive_moe_3d_above_512_experts_zero_dropped_routes() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        let (num_experts, rows, cols) = (600usize, 16usize, 64usize);
        let mut weights = vec![0u16; num_experts * rows * cols];
        let shifts = vec![0i8; cols];
        for e in 0..num_experts {
            for r in 0..rows {
                for c in 0..cols {
                    let h = splitmix64(&mut rng);
                    let sign = ((h >> 63) & 1) as u16;
                    weights[(e * rows + r) * cols + c] =
                        bf16_pack(sign, 124 + ((h & 3) as u16), ((h >> 8) & 0x7F) as u16);
                }
            }
        }
        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        let enc = encode_bf16_subtractive_seven_octave_tensor(
            &weights,
            num_experts,
            rows,
            cols,
            &shifts,
            opts,
        )
        .expect("encode 600-expert slab");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
        let slab = LoadedNextGenWeight {
            logical_name: "test.moe600.up".to_string(),
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![num_experts, rows, cols],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
            buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
            column_shift_buf: None,
            paired_perm_group: None,
        };

        // Cover experts below, at, and above 512 (incl. > 4 hits on 512 and 599 for cap4 splitting).
        let route_eids: [u32; 16] = [
            0, 255, 511, 512, 512, 512, 512, 512, 513, 550, 599, 599, 599, 599, 599, 599,
        ];
        let n_in = 8usize;
        let routes: Vec<(u32, u32)> = route_eids
            .iter()
            .enumerate()
            .map(|(i, &e)| ((i % n_in) as u32, e))
            .collect();
        let n_assign = routes.len();
        let mut x_bf16 = vec![0u16; n_in * cols];
        for v in &mut x_bf16 {
            let h = splitmix64(&mut rng);
            let sign = ((h >> 63) & 1) as u16;
            *v = bf16_pack(sign, 123 + ((h & 3) as u16), ((h >> 8) & 0x7F) as u16);
        }
        let aux_words: Vec<u32> = routes.iter().flat_map(|&(t, e)| [t, e]).collect();
        let x_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .unwrap();
        let aux_dev = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
            .unwrap();
        let out_bytes = n_assign * rows * 2;
        let out_dev = ctx.allocator.alloc_device_buffer(out_bytes.max(256)).unwrap();

        // Test BOTH (a) normal 256 KiB routes buf (Tier A global-memory fallback)
        // and (b) tiny 1024 B routes buf (clean fallback to Tier B/C direct-route).
        for force_direct_fallback in [false, true] {
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                    .unwrap();
            if force_direct_fallback {
                scratch.moe_grouped_routes_buf = ctx.allocator.alloc_device_buffer(1024).unwrap();
            }
            ctx.upload_into_device(&out_dev, 0, &vec![0u8; out_bytes.max(256)])
                .unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_moe_3d_bf16(
                &ctx,
                &mut rec,
                &mut scratch,
                &slab,
                BufferBinding::whole(&x_dev),
                BufferBinding::whole(&aux_dev),
                0,
                BufferBinding::whole(&out_dev),
                n_in as u32,
                n_assign as u32,
                NextGenDtype::Bf16,
            )
            .expect("record_moe_3d_bf16 E=600");
            ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();

            let raw = ctx.download_from_device(&out_dev, 0, out_bytes).unwrap();
            let got: &[u16] = bytemuck::cast_slice(&raw);
            for (a_idx, &(tok, eid)) in routes.iter().enumerate() {
                let x_row = &x_bf16[(tok as usize) * cols..(tok as usize + 1) * cols];
                for r in 0..rows {
                    let w_off = ((eid as usize) * rows + r) * cols;
                    assert_eq!(
                        got[a_idx * rows + r],
                        exact_bf16_dot_rne(x_row, &weights[w_off..w_off + cols], None),
                        "E=600 direct={force_direct_fallback} assign={a_idx} eid={eid} row={r}"
                    );
                }
            }
        }
    }
}
