// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Mode-A Draft GEMV dispatcher for `FormatId::Bf16SubtractiveSevenOctave`
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/draft_dispatch.rs`).
//!
//! Consolidates workgroup sizing and `Layout B` Draft GEMV pipeline selection across:
//! - Tier B (`has_int_dot`, universal `SG in {8, 16, 32, 64}` via `SpecId 3`):
//!   `gemv_bf16_draft_subtractive_seven_octave_mode0_aligned_sdot` (Mode-0 aligned) and
//!   `gemv_bf16_draft_subtractive_seven_octave_multimode_ragged_sdot` (multimode/ragged).
//! - Tier C (`!has_int_dot`, universal `SG in {8, 16, 32, 64}`):
//!   `gemv_bf16_draft_subtractive_seven_octave_core13` (Core-1.3 ALU).
//! Shared by standalone projections and concurrent sibling groups (`Core Rules 2 & 16`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, subtractive_seven_octave}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, subtractive_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    Buffer1Header, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, ACT_LAYOUT_MODE_RAW_FP16_DRAFT,
    PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS, PC_FLAG_HAS_COL_SHIFT,
    PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_MOE_3D, PC_FLAG_IS_SPLIT_K_PASS1,
    PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES, PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, record_stage_a_bf16, resolve_effective_group_k_blocks, MatrixDispatchScratch,
    StageACacheKey, VerifyStageFilter, STAGE_A_B0_STRIDE_WORDS, STAGE_A_B1_STRIDE_WORDS,
    STAGE_A_TRANSPOSED_XT_STRIDE_WORDS, STAGE_A_XT_RAW_STRIDE_WORDS,
};

/// Compact BF16 Draft Stage-A (`stage_a_bf16_activation_preslice_draft_core13.comp`) `B0_HI` stride (`16 u32 = 64 B`,
/// 100% cache-line aligned for `s_buffer_load_b512`; `block_max_exp` sits at `pc.act_b1_or_rem_u32`).
const SUBTRACTIVE_DRAFT_B0_HI_STRIDE_WORDS: u32 = 16;
/// Distinct `StageACacheKey.act_layout_mode` tag for `stage_a_bf16_activation_preslice_draft_core13` so cached Draft
/// slices never alias legacy `stage_a_bf16_funnel_activation_preslice_core13` (`0`) or Verify `stage_a_bf16_activation_preslice_subtractive_seven_octave_core13` (`1..2`).
const ACT_LAYOUT_MODE_COMPACT_BF16_DRAFT: u32 = 4;
use crate::next_gen_runtime::splitk_planner::{SplitKPlan, SPLITK_TILE_STREAM_R_WG};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_tier_bc_eligible,
    validate_subtractive_seven_octave_capabilities,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Select the canonical `SubtractiveSevenOctave` Mode-A Draft GEMV shader across `Wave32 + OpSDot`
/// fast paths (`Mode 0` aligned vs `_multimode_ragged`) and universal `Tier B/C` (`_sdot`/`_swar`).
#[inline]
fn select_subtractive_draft_shader(
    ctx: &NextGenVulkanContext,
    buf1_header: &Buffer1Header,
    sub_pc: &SubtractiveSevenOctavePushConstants,
) -> &'static str {
    let has_int_dot = ctx_has_int_dot(ctx);
    if buf1_header.is_fp16_subtractive_four_octave() {
        return if has_int_dot {
            "gemv_fp16_draft_subtractive_four_octave_sdot"
        } else {
            "gemv_fp16_draft_subtractive_four_octave_core13"
        };
    }
    if has_int_dot {
        let is_split_k = (sub_pc.flags & PC_FLAG_IS_SPLIT_K_PASS1) != 0;
        let use_multimode_ragged = buf1_header.has_non_primary_modes()
            || buf1_header.has_ragged_zero_pad()
            || (sub_pc.flags
                & (PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES | PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD))
                != 0
            || (sub_pc.m % 16 != 0)
            || (sub_pc.k % 64 != 0)
            || sub_pc.group_k_blocks != 2
            || (sub_pc.num_blk64 & 1) != 0
            || (is_split_k && (sub_pc.split_k_tiles_per_slice & 1) != 0);
        if use_multimode_ragged {
            "gemv_bf16_draft_subtractive_seven_octave_multimode_ragged_sdot"
        } else {
            "gemv_bf16_draft_subtractive_seven_octave_mode0_aligned_sdot"
        }
    } else {
        "gemv_bf16_draft_subtractive_seven_octave_core13"
    }
}

/// Return true when `weight` and `ctx` qualify for `SubtractiveSevenOctave` Mode-A Draft GEMV
/// (either `Wave32 + OpSDot` fast path or universal `Tier B/C` `SG in {8, 16, 32, 64}`).
#[inline]
pub(crate) fn is_subtractive_seven_octave_draft_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    is_mode_a_draft: bool,
) -> bool {
    is_mode_a_draft && is_subtractive_seven_octave_tier_bc_eligible(ctx, weight)
}

/// Pure-integer workgroup size selector (`128` or `256`) for `SubtractiveSevenOctave` Draft GEMV
/// parameterized by `num_compute_units` (`grid_m <= num_compute_units * 4`, preserving `<= 256` at `64` CUs).
///
/// Used by: `select_subtractive_draft_wg` and unit tests.
/// Calls: Pure integer arithmetic only.
#[inline]
pub(crate) fn select_subtractive_draft_wg_for_cus(
    orig_m: u32,
    orig_k: u32,
    tiles_per_slice: u32,
    num_compute_units: u32,
) -> u32 {
    // Use `lx = 128` (`4` waves/WG, `1` WG barrier) for large-M projections (`grid_m > 4 * CUs`)
    // and for short-K projections (`orig_k < 4096`, e.g. `K = 2048` = 16 superblocks) once
    // `grid_m >= 2 * CUs` already provides >= 8 waves/CU (giving 4 superblocks/wave instead of 2).
    // Use `lx = 256` (`8` waves/WG) for small-M or deep-K (`orig_k >= 4096`) projections.
    let grid_m = orig_m.div_ceil(16);
    let cu_count = num_compute_units.max(1);
    let wg_threshold = cu_count.saturating_mul(4);
    let enough_wgs_for_128 = grid_m >= cu_count.saturating_mul(2);
    if grid_m <= wg_threshold
        && tiles_per_slice >= 16
        && (orig_k >= 4096 || orig_m <= 512 || (tiles_per_slice >= 32 && !enough_wgs_for_128))
    {
        256
    } else {
        128
    }
}

/// Select workgroup size (`64`, `128`, or `256`, clamped to device capabilities and
/// `ctx.base_spec.local_size_x`) for `SubtractiveSevenOctave` Draft GEMV.
#[inline]
pub(crate) fn select_subtractive_draft_wg(
    ctx: &NextGenVulkanContext,
    orig_m: u32,
    orig_k: u32,
    tiles_per_slice: u32,
) -> u32 {
    let requested = select_subtractive_draft_wg_for_cus(
        orig_m,
        orig_k,
        tiles_per_slice,
        ctx.estimated_compute_units(),
    );
    clamp_subtractive_wg_size(ctx, requested)
}

/// Dispatch `Layout B` Mode-A Draft GEMV using dedicated `SubtractiveSevenOctavePushConstants`
/// (`Buffer 1` only; `Buffer 2` bound as dummy; `1` workgroup = `1` row-tile across `num_subgroups`
/// waves splitting `K`):
/// - `Wave32 + has_int_dot`: `gemv_bf16_draft_subtractive_seven_octave_mode0_aligned_sdot[_multimode_ragged]`.
/// - Otherwise (`SG in {8, 16, 64}` or `!has_int_dot`): `gemv_bf16_draft_subtractive_seven_octave_{sdot,swar}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_draft_gemv(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    buf1_header: &Buffer1Header,
    act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_or_partials: BufferBinding,
    push_constants: &MatrixPushConstants,
    grid_x: u32,
    token_count: u32,
) -> Result<(), String> {
    // On `FP16` (`FormatId 11`) Draft (`Pre-Sched VGPRs ~40`, `2` KB LDS):
    // - For huge-M projections (`total_wgs >= 8 * CUs`, e.g. `lm_head` `[50304, 1024]` at `3,144`
    //   WGs), `wg = 64` (`2` waves/WG) already saturates every CU while quadrupling per-wave loop
    //   length (`8` tiles/wave) and minimizing LDS reduction overhead.
    // - For trunk projections (`total_wgs < 8 * CUs`, e.g. `qkv`, `up`, `o_proj`, `down_proj`) with
    //   `split_k_tiles_per_slice >= 16`, `wg = 256` (`8` waves/WG) maximizes CU occupancy (`Core Rule 16`).
    // - For shorter Split-K slices (`8 <= tiles < 16` with `total_wgs >= 3 * CUs`), `wg = 64`
    //   (`2` waves/WG) preserves `>= 4` tiles/wave.
    let num_cus = ctx.estimated_compute_units().max(1);
    let total_wgs = grid_x.saturating_mul(push_constants.split_k_slices.max(1));
    let wg_size = if buf1_header.is_fp16_subtractive_four_octave()
        && total_wgs < num_cus.saturating_mul(8)
        && push_constants.split_k_tiles_per_slice >= 16
    {
        clamp_subtractive_wg_size(ctx, 256)
    } else if buf1_header.is_fp16_subtractive_four_octave()
        && total_wgs >= num_cus.saturating_mul(3)
        && push_constants.split_k_tiles_per_slice >= 8
    {
        clamp_subtractive_wg_size(ctx, 64)
    } else {
        select_subtractive_draft_wg(
            ctx,
            buf1_header.orig_m,
            buf1_header.orig_k,
            push_constants.split_k_tiles_per_slice,
        )
    };
    let sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
        push_constants,
        buf1_header,
        weight.buf2_header.as_ref(),
    );
    let shader_name = select_subtractive_draft_shader(ctx, buf1_header, &sub_pc);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_size))?;
    let bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        ctx.dummy_binding(),
        act_binding,
        bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
        out_or_partials,
        ctx.dummy_binding(),
    ];
    recorder.dispatch_raw_pc(
        &pipe,
        &bindings,
        sub_pc.as_bytes(),
        grid_x,
        push_constants.split_k_slices,
        token_count,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    act_binding: BufferBinding,
    act_exp_offset_u32: u32,
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let num_blk64 = b1.orig_k.div_ceil(64).max(1);
    let grid_x = b1.orig_m.div_ceil(16).max(1);
    let num_cus = ctx.estimated_compute_units().max(1);
    let total_wgs = grid_x.saturating_mul(n_assignments);
    // Higher waves/WG (`lx = 256` when `num_blk64 >= 16` and `total_wgs <= 16 * CUs`) maximizes
    // per-WG K-parallelism and L1 activation-line reuse (`lx = 64` regresses OLMoE by -6.7 tok/s).
    let requested_wg = if total_wgs <= num_cus.saturating_mul(16) && num_blk64 >= 16 {
        256
    } else {
        128
    };
    let wg_size = clamp_subtractive_wg_size(ctx, requested_wg);

    let mut sub_pc = SubtractiveSevenOctavePushConstants::from_headers(
        b1,
        weight_slab.buf2_header.as_ref(),
        n_assignments,
        NextGenDtype::Bf16,
        out_dtype,
    );
    sub_pc.flags |= PC_FLAG_IS_MODE_A_DRAFT | PC_FLAG_IS_MOE_3D;
    sub_pc.act_b1_or_rem_u32 = act_exp_offset_u32;
    sub_pc.split_k_slices = 1;
    sub_pc.split_k_tiles_per_slice = num_blk64;
    sub_pc.aux_word_offset = aux_word_offset;
    sub_pc.token_offset = 0;
    sub_pc.group_k_blocks = resolve_effective_group_k_blocks(b1.group_k_blocks(), num_blk64);

    let shader_name = select_subtractive_draft_shader(ctx, b1, &sub_pc);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_size))?;
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        ctx.dummy_binding(),
        act_binding,
        ctx.dummy_binding(),
        out_bf16,
        aux_routing_buf,
    ];
    rec.dispatch_raw_pc(&pipe, &bindings, sub_pc.as_bytes(), grid_x, 1, n_assignments)
}

/// Record a standalone `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE Mode-A Draft
/// projection (`Buffer 1`-only, compact `stage_a_bf16_activation_preslice_draft_core13` Stage A cached across router
/// prefetch, direct-route over `aux_routing_buf`, `0` `moe_bf16_group_routes_core13`, `0` `Pass 1B`, `0` `Pass 2`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d_draft(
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
    validate_subtractive_seven_octave_capabilities(ctx, weight_slab, true)?;
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }
    let b1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", weight_slab.logical_name))?;
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);
    let (act_exp_off, _) = if b1.is_subtractive_seven_octave() {
        record_bf16_draft_stage_a_cached(
            ctx,
            rec,
            scratch,
            input_bf16,
            shift_binding,
            n_input_tokens,
            b1.orig_k,
            true,
        )?
    } else {
        record_stage_a_bf16(
            ctx,
            rec,
            scratch,
            input_bf16,
            shift_binding,
            n_input_tokens,
            b1.orig_k,
            false,
            false,
        )?
    };
    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
        ctx,
        rec,
        BufferBinding::whole(&scratch.sliced_act_buf),
        act_exp_off,
        weight_slab,
        b1,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_assignments,
        out_dtype,
    )?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record `{gate_slab, up_slab}` `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE
/// Mode-A Draft sibling projections concurrently sharing 1 compact `stage_a_bf16_activation_preslice_draft_core13`
/// pass (reusing router-overlapped prefetch whenever `column_shift` matches) + 1 trailing barrier.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d_draft_pair(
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
    validate_subtractive_seven_octave_capabilities(ctx, gate_slab, true)?;
    validate_subtractive_seven_octave_capabilities(ctx, up_slab, true)?;
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }
    let gate_b1 = gate_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", gate_slab.logical_name))?;
    let up_b1 = up_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", up_slab.logical_name))?;
    let same_shift = gate_slab
        .column_shift_buf
        .as_deref()
        .map(|b| BufferBinding::whole(b).buffer)
        == up_slab
            .column_shift_buf
            .as_deref()
            .map(|b| BufferBinding::whole(b).buffer);
    if same_shift && gate_b1.orig_k == up_b1.orig_k {
        let shift_binding = gate_slab
            .column_shift_buf
            .as_deref()
            .map(BufferBinding::whole);
        let (act_exp_off, _) = if gate_b1.is_subtractive_seven_octave() {
            record_bf16_draft_stage_a_cached(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n_input_tokens,
                gate_b1.orig_k,
                true,
            )?
        } else {
            record_stage_a_bf16(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n_input_tokens,
                gate_b1.orig_k,
                false,
                false,
            )?
        };
        if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
            return Ok(());
        }
        let sliced = BufferBinding::whole(&scratch.sliced_act_buf);
        dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
            ctx,
            rec,
            sliced,
            act_exp_off,
            gate_slab,
            gate_b1,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            n_assignments,
            out_dtype,
        )?;
        dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
            ctx,
            rec,
            sliced,
            act_exp_off,
            up_slab,
            up_b1,
            aux_routing_buf,
            aux_word_offset,
            up_out_bf16,
            n_assignments,
            out_dtype,
        )?;
        rec.compute_barrier();
        Ok(())
    } else {
        record_subtractive_seven_octave_moe_3d_draft(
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
        record_subtractive_seven_octave_moe_3d_draft(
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
        )
    }
}

/// Return true when `weight` and `ctx` use the dedicated compact `stage_a_bf16_activation_preslice_draft_core13`
/// Stage-A layout (`16 u32` 64B-aligned Even/Odd `B0_HI` + `1 u32` `block_max_exp` at
/// `pc.act_b1_or_rem_u32`) across all `FormatId 10` Draft GEMV tiers (`Wave32`, `multimode_ragged`,
/// `Tier B` `_sdot`, `Tier C` `_swar`; `Core Rules 2 & 16`).
#[inline]
pub(crate) fn use_compact_bf16_draft_stage_a(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    act_dtype: NextGenDtype,
) -> bool {
    act_dtype == NextGenDtype::Bf16
        && weight.format_id == FormatId::Bf16SubtractiveSevenOctave
        && weight
            .buf1_header
            .as_ref()
            .is_some_and(Buffer1Header::is_subtractive_seven_octave)
        && is_subtractive_seven_octave_draft_eligible(ctx, weight, true)
}

/// Dispatch `stage_a_bf16_activation_preslice_draft_core13` (0-barrier on `SG >= 32`, 68 B/blk64) into `sliced_act_out`
/// without a trailing barrier, returning `exp_offset_u32` (`pc.act_b1_or_rem_u32`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn dispatch_bf16_draft_stage_a_no_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    sliced_act_out: BufferBinding,
    n: u32,
    k: u32,
) -> Result<u32, String> {
    let wg_size = clamp_subtractive_wg_size(ctx, 64);
    let pipe = ctx.load_pipeline(
        "stage_a_bf16_activation_preslice_draft_core13",
        NextGenLayoutKind::LayoutA,
        Some(wg_size),
    )?;
    let num_blk64 = k.div_ceil(64).max(1);
    let exp_offset_u32 = n
        .saturating_mul(num_blk64)
        .saturating_mul(SUBTRACTIVE_DRAFT_B0_HI_STRIDE_WORDS);
    let num_vgroups = (wg_size >> 5).max(1);
    let mut pc = MatrixPushConstants::default();
    pc.n = n;
    pc.k = k;
    pc.num_blk64 = num_blk64;
    pc.out_row_stride_u32 = k.div_ceil(2);
    pc.flags = (NextGenDtype::Bf16.as_u32() << 4)
        | if column_shift.is_some() {
            PC_FLAG_HAS_COL_SHIFT
        } else {
            0
        };
    pc.act_b1_or_rem_u32 = exp_offset_u32;
    let bindings = [
        input_bf16,
        column_shift.unwrap_or_else(|| ctx.dummy_binding()),
        sliced_act_out,
        ctx.dummy_binding(),
    ];
    rec.dispatch(&pipe, &bindings, &pc, num_blk64.div_ceil(num_vgroups), n, 1)?;
    Ok(exp_offset_u32)
}

/// Cached Stage-A `stage_a_bf16_activation_preslice_draft_core13` dispatch into `scratch.sliced_act_buf`, deduplicating
/// across shared-input siblings and router-overlapped 3D MoE prefetch (`0` redundant dispatches).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_bf16_draft_stage_a_cached(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    emit_barrier: bool,
) -> Result<(u32, u32), String> {
    let shift_handle = column_shift.map_or(ctx.dummy_ssbo.raw_buffer(), |b| b.buffer);
    let key = StageACacheKey {
        input_buf: input_bf16.buffer,
        input_offset: input_bf16.offset,
        shift_buf: shift_handle,
        n,
        k,
        with_funnel_norms: false,
        is_karatsuba: false,
        is_subtractive_seven_octave: true,
        act_layout_mode: ACT_LAYOUT_MODE_COMPACT_BF16_DRAFT,
        group_k_blocks: 1,
        is_moe_3d: false,
        act_dtype: NextGenDtype::Bf16,
    };
    if let Some(&offsets) = scratch.stage_a_done.get(&key) {
        return Ok(offsets);
    }
    let num_blk64 = k.div_ceil(64).max(1);
    let exp_offset_u32 = n
        .saturating_mul(num_blk64)
        .saturating_mul(SUBTRACTIVE_DRAFT_B0_HI_STRIDE_WORDS);
    let offsets = (exp_offset_u32, 0u32);
    if !matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
            | VerifyStageFilter::Pass1BDeepOnly
            | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        dispatch_bf16_draft_stage_a_no_barrier(
            ctx,
            rec,
            input_bf16,
            column_shift,
            BufferBinding::whole(&scratch.sliced_act_buf),
            n,
            k,
        )?;
        if emit_barrier {
            rec.compute_barrier();
        }
    }
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(offsets)
}

/// Return true when `weight` and `ctx` can consume raw packed `FP16` activations directly inside
/// `gemv_fp16_draft_subtractive_four_octave_sdot.comp` (`SPEC_SG_SIZE == 32u` fast path,
/// `ACT_LAYOUT_MODE_RAW_FP16_DRAFT = 3`, eliminating the separate
/// `stage_a_fp16_activation_preslice_draft_core13` dispatch + barrier completely).
#[inline]
pub(crate) fn can_use_inline_raw_fp16_draft(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    act_dtype: NextGenDtype,
) -> bool {
    act_dtype == NextGenDtype::Fp16
        && ctx_has_int_dot(ctx)
        && weight.column_shift_buf.is_none()
        && weight
            .buf1_header
            .as_ref()
            .is_some_and(Buffer1Header::is_fp16_subtractive_four_octave)
}

/// Compute 256B-aligned Stage-A scratch slice byte length for an `N == 1` Mode-A Draft input.
#[inline]
pub(crate) fn draft_stage_a_slice_bytes(k: u32, min_align: usize) -> usize {
    let k_blk64 = k.div_ceil(64).max(1) as usize;
    let words_per_blk = (STAGE_A_B0_STRIDE_WORDS
        + STAGE_A_B1_STRIDE_WORDS
        + STAGE_A_XT_RAW_STRIDE_WORDS
        + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS) as usize;
    let raw = k_blk64.saturating_mul(words_per_blk).saturating_mul(4).max(256);
    let align = min_align.max(256);
    (raw + align - 1) & !(align - 1)
}

/// Dispatch `stage_a_fp16_activation_preslice_draft_core13` / `stage_a_bf16_activation_preslice_draft_core13` for `N == 1` into a caller-supplied
/// slice of `scratch.sliced_act_buf` with `0` trailing barrier, returning `(b1_off, xt_off)`.
#[allow(clippy::too_many_arguments)]
fn dispatch_draft_stage_a_slice_no_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    input_act: BufferBinding,
    column_shift: Option<BufferBinding>,
    sliced_act_out: BufferBinding,
    k: u32,
    effective_group_k: u32,
    act_dtype: NextGenDtype,
) -> Result<(u32, u32), String> {
    if act_dtype == NextGenDtype::Bf16 {
        let exp_off = dispatch_bf16_draft_stage_a_no_barrier(
            ctx,
            rec,
            input_act,
            column_shift,
            sliced_act_out,
            1,
            k,
        )?;
        return Ok((exp_off, 0u32));
    }
    let pipe = ctx.load_pipeline("stage_a_fp16_activation_preslice_draft_core13", NextGenLayoutKind::LayoutA, Some(64))?;
    let num_blk64 = k.div_ceil(64).max(1);
    let b1_off = num_blk64.saturating_mul(STAGE_A_B0_STRIDE_WORDS);
    let xt_off = num_blk64.saturating_mul(STAGE_A_B0_STRIDE_WORDS + STAGE_A_B1_STRIDE_WORDS);
    let mut pc = MatrixPushConstants::default();
    pc.n = 1;
    pc.k = k;
    pc.num_blk64 = num_blk64;
    pc.out_row_stride_u32 = k.div_ceil(2);
    pc.set_group_k_blocks(effective_group_k);
    pc.flags = (act_dtype.as_u32() << 4)
        | if column_shift.is_some() {
            PC_FLAG_HAS_COL_SHIFT
        } else {
            0
        };
    pc.act_b1_or_rem_u32 = b1_off;
    pc.act_xt_u32 = xt_off;
    let bindings = [
        input_act,
        column_shift.unwrap_or_else(|| ctx.dummy_binding()),
        sliced_act_out,
        ctx.dummy_binding(),
    ];
    rec.dispatch(&pipe, &bindings, &pc, num_blk64.div_ceil(effective_group_k), 1, 1)?;
    Ok((b1_off, xt_off))
}

/// Check whether two independent `N == 1` Mode-A Draft projections (e.g. `GPTNeoX` parallel-residual
/// `qkv_proj` + `up_proj`) can run their Stage-A preslices concurrently into disjoint slices of
/// `scratch.sliced_act_buf` followed by concurrent single-pass (`slices == 1`) Draft GEMVs.
#[inline]
pub(crate) fn can_overlap_independent_draft_pair(
    ctx: &NextGenVulkanContext,
    scratch: &MatrixDispatchScratch,
    w0: &LoadedNextGenWeight,
    w1: &LoadedNextGenWeight,
) -> bool {
    if !is_subtractive_seven_octave_draft_eligible(ctx, w0, true)
        || !is_subtractive_seven_octave_draft_eligible(ctx, w1, true)
    {
        return false;
    }
    let (Some(b0), Some(b1)) = (w0.buf1_header.as_ref(), w1.buf1_header.as_ref()) else {
        return false;
    };
    if b0.orig_m < 1024 || b0.orig_k.div_ceil(64) > 32 || b1.orig_m < 1024 || b1.orig_k.div_ceil(64) > 32 {
        return false;
    }
    let align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
    let need = draft_stage_a_slice_bytes(b0.orig_k, align)
        .saturating_add(draft_stage_a_slice_bytes(b1.orig_k, align));
    need <= scratch.sliced_act_buf.byte_len()
}

/// Record two independent `N == 1` Mode-A Draft projections (`w0(in0) -> out0` and
/// `w1(in1) -> out1`) with overlapped Stage-A (1 barrier) and overlapped Draft GEMV (1 barrier),
/// halving pipeline barriers from 4 to 2 (`0` extra VRAM).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_draft_independent_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    w0: &LoadedNextGenWeight,
    in0: BufferBinding,
    bias0: Option<BufferBinding>,
    out0: BufferBinding,
    w1: &LoadedNextGenWeight,
    in1: BufferBinding,
    bias1: Option<BufferBinding>,
    out1: BufferBinding,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let b0 = w0.buf1_header.as_ref().ok_or("missing buf1_header for w0")?;
    let b1 = w1.buf1_header.as_ref().ok_or("missing buf1_header for w1")?;
    let k_blk0 = b0.orig_k.div_ceil(64).max(1);
    let k_blk1 = b1.orig_k.div_ceil(64).max(1);
    let gk0 = resolve_effective_group_k_blocks(b0.group_k_blocks(), k_blk0);
    let gk1 = resolve_effective_group_k_blocks(b1.group_k_blocks(), k_blk1);

    let use_raw_fp16 =
        can_use_inline_raw_fp16_draft(ctx, w0, act_dtype) && can_use_inline_raw_fp16_draft(ctx, w1, act_dtype);
    let (act_bind0, b1_off0, xt_off0, act_bind1, b1_off1, xt_off1) = if use_raw_fp16 {
        (in0, 0u32, 0u32, in1, 0u32, 0u32)
    } else {
        let align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
        let bytes0 = draft_stage_a_slice_bytes(b0.orig_k, align);
        let bytes1 = draft_stage_a_slice_bytes(b1.orig_k, align);
        let slice0 = BufferBinding::slice(&scratch.sliced_act_buf, 0, bytes0 as u64);
        let slice1 = BufferBinding::slice(&scratch.sliced_act_buf, bytes0 as u64, bytes1 as u64);
        scratch.clear_stage_a_cache();
        let (bo0, xo0) = dispatch_draft_stage_a_slice_no_barrier(
            ctx,
            rec,
            in0,
            w0.column_shift_buf.as_deref().map(BufferBinding::whole),
            slice0,
            b0.orig_k,
            gk0,
            act_dtype,
        )?;
        let (bo1, xo1) = dispatch_draft_stage_a_slice_no_barrier(
            ctx,
            rec,
            in1,
            w1.column_shift_buf.as_deref().map(BufferBinding::whole),
            slice1,
            b1.orig_k,
            gk1,
            act_dtype,
        )?;
        rec.compute_barrier();
        (slice0, bo0, xo0, slice1, bo1, xo1)
    };

    let mut pc0 = MatrixPushConstants::from_headers(b0, w0.buf2_header.as_ref(), 1, act_dtype, out_dtype);
    pc0.act_b1_or_rem_u32 = b1_off0;
    pc0.act_xt_u32 = xt_off0;
    pc0.set_group_k_blocks(gk0);
    pc0.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    if use_raw_fp16 {
        pc0.flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
    }
    if bias0.is_some() {
        pc0.flags |= PC_FLAG_HAS_BIAS;
        pc0.bias_word_offset = 0;
    }
    pc0.split_k_slices = 1;
    pc0.split_k_tiles_per_slice = k_blk0;

    let mut pc1 = MatrixPushConstants::from_headers(b1, w1.buf2_header.as_ref(), 1, act_dtype, out_dtype);
    pc1.act_b1_or_rem_u32 = b1_off1;
    pc1.act_xt_u32 = xt_off1;
    pc1.set_group_k_blocks(gk1);
    pc1.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    if use_raw_fp16 {
        pc1.flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
    }
    if bias1.is_some() {
        pc1.flags |= PC_FLAG_HAS_BIAS;
        pc1.bias_word_offset = 0;
    }
    pc1.split_k_slices = 1;
    pc1.split_k_tiles_per_slice = k_blk1;

    record_subtractive_seven_octave_draft_gemv(
        ctx,
        rec,
        w0,
        b0,
        act_bind0,
        bias0,
        out0,
        &pc0,
        b0.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1),
        1,
    )?;
    record_subtractive_seven_octave_draft_gemv(
        ctx,
        rec,
        w1,
        b1,
        act_bind1,
        bias1,
        out1,
        &pc1,
        b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1),
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record overlapped `down_proj` (whose input `down_in` is already ready) + `o_proj` (whose input
/// `o_in` is produced by a preceding no-barrier `gqa_causal_attention_no_barrier` call) for `N == 1`
/// `GPTNeoX` parallel-residual Mode-A Draft:
///   1. `down_proj` Stage-A (concurrent with caller's GQA) -> Barrier
///   2. `down_proj` Draft GEMV (+ Split-K) + `o_proj` Stage-A -> Barrier
///   3. `down_proj` `epilogue_bf16_splitk_reduce_sticky_i64_core13` (if Split-K active) + `o_proj` Draft GEMV -> Barrier
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_draft_down_and_o_overlap(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    down_w: &LoadedNextGenWeight,
    down_in: BufferBinding,
    down_bias: Option<BufferBinding>,
    down_out: BufferBinding,
    o_w: &LoadedNextGenWeight,
    o_in: BufferBinding,
    o_bias: Option<BufferBinding>,
    o_out: BufferBinding,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let b_down = down_w.buf1_header.as_ref().ok_or("missing buf1_header for down_proj")?;
    let b_o = o_w.buf1_header.as_ref().ok_or("missing buf1_header for o_proj")?;
    let k_blk_down = b_down.orig_k.div_ceil(64).max(1);
    let k_blk_o = b_o.orig_k.div_ceil(64).max(1);
    let gk_down = resolve_effective_group_k_blocks(b_down.group_k_blocks(), k_blk_down);
    let gk_o = resolve_effective_group_k_blocks(b_o.group_k_blocks(), k_blk_o);

    // Plan Split-K for `down_proj`. On `FP16` (`FormatId 11`), whenever `grid_m >= num_cus`
    // (e.g. Pythia `down_proj` `[1024, 4096]`, `grid_m = 64 >= 64` CUs), `slices = 1` with
    // `wg = 256` (`8` waves/CU, `8` tiles/wave) eliminates Split-K partial writes, the
    // `epilogue_bf16_splitk_reduce_sticky_i64_core13` dispatch, and contention with `o_proj`.
    let down_grid_m = b_down.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1);
    let num_cus = ctx.estimated_compute_units().max(1);
    let splitk_down = if (b_down.orig_m >= 1024 && k_blk_down <= 32)
        || (b_down.is_fp16_subtractive_four_octave() && down_grid_m >= num_cus)
    {
        SplitKPlan {
            slices: 1,
            tiles_per_slice: k_blk_down,
            grid_m: down_grid_m,
            scratch_bytes: 0,
        }
    } else {
        let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
        let splitk_cus = if k_blk_down >= 64 && b_down.orig_m >= 4096 {
            if k_blk_down <= 64 {
                ctx.estimated_compute_units().saturating_mul(2)
            } else {
                ctx.estimated_compute_units().saturating_mul(4)
            }
        } else if k_blk_down >= 64 && b_down.orig_m <= 1024 {
            ctx.estimated_compute_units().saturating_mul(2)
        } else {
            ctx.estimated_compute_units()
        };
        let cand = SplitKPlan::plan(
            b_down.orig_m,
            1,
            b_down.orig_k,
            SPLITK_TILE_STREAM_R_WG,
            splitk_cus,
            false,
        );
        if cand.scratch_bytes <= max_splitk_bytes {
            cand
        } else {
            SplitKPlan::plan(
                b_down.orig_m,
                1,
                b_down.orig_k,
                SPLITK_TILE_STREAM_R_WG,
                ctx.estimated_compute_units(),
                false,
            )
        }
    };

    let down_out_or_partials = if splitk_down.is_active() {
        BufferBinding::whole(&scratch.splitk_partials_buf)
    } else {
        down_out
    };

    // Fast 2-barrier inline raw-activation path (FP16 FormatId 11):
    //   1. `down_proj` Draft GEMV runs 100% concurrently with caller's `gqa_causal_attention_no_barrier` -> Barrier
    //   2. `down_proj` `epilogue_bf16_splitk_reduce_sticky_i64_core13` (if active) + `o_proj` Draft GEMV -> Barrier
    let use_inline_fp16_pair = can_use_inline_raw_fp16_draft(ctx, down_w, act_dtype)
        && can_use_inline_raw_fp16_draft(ctx, o_w, act_dtype);
    if use_inline_fp16_pair {
        let mut pc_down = MatrixPushConstants::from_headers(
            b_down,
            down_w.buf2_header.as_ref(),
            1,
            act_dtype,
            out_dtype,
        );
        pc_down.set_group_k_blocks(gk_down);
        pc_down.flags |= PC_FLAG_IS_MODE_A_DRAFT;
        if use_inline_fp16_pair {
            pc_down.flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
        }
        if down_bias.is_some() {
            pc_down.flags |= PC_FLAG_HAS_BIAS;
            pc_down.bias_word_offset = 0;
        }
        pc_down.split_k_slices = splitk_down.slices;
        pc_down.split_k_tiles_per_slice = splitk_down.tiles_per_slice;
        if splitk_down.is_active() {
            pc_down.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }

        record_subtractive_seven_octave_draft_gemv(
            ctx,
            rec,
            down_w,
            b_down,
            down_in,
            down_bias,
            down_out_or_partials,
            &pc_down,
            splitk_down.grid_m,
            1,
        )?;
        rec.compute_barrier();

        if splitk_down.is_active() {
            let red_pipe =
                ctx.load_pipeline("epilogue_bf16_splitk_reduce_sticky_i64_core13", NextGenLayoutKind::LayoutC, None)?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                down_bias.unwrap_or_else(|| ctx.dummy_binding()),
                down_out,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b_down.orig_m
            } else {
                b_down.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &pc_down, items.div_ceil(lx), 1, 1)?;
        }

        let mut pc_o =
            MatrixPushConstants::from_headers(b_o, o_w.buf2_header.as_ref(), 1, act_dtype, out_dtype);
        pc_o.set_group_k_blocks(gk_o);
        pc_o.flags |= PC_FLAG_IS_MODE_A_DRAFT;
        if use_inline_fp16_pair {
            pc_o.flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
        }
        if o_bias.is_some() {
            pc_o.flags |= PC_FLAG_HAS_BIAS;
            pc_o.bias_word_offset = 0;
        }
        pc_o.split_k_slices = 1;
        pc_o.split_k_tiles_per_slice = k_blk_o;
        record_subtractive_seven_octave_draft_gemv(
            ctx,
            rec,
            o_w,
            b_o,
            o_in,
            o_bias,
            o_out,
            &pc_o,
            b_o.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1),
            1,
        )?;
        rec.compute_barrier();
        return Ok(());
    }

    let align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
    let bytes_down = draft_stage_a_slice_bytes(b_down.orig_k, align);
    let bytes_o = draft_stage_a_slice_bytes(b_o.orig_k, align);
    let slice_down = BufferBinding::slice(&scratch.sliced_act_buf, 0, bytes_down as u64);
    let slice_o = BufferBinding::slice(&scratch.sliced_act_buf, bytes_down as u64, bytes_o as u64);

    scratch.clear_stage_a_cache();
    // Phase 1: `down_proj` Stage-A overlaps with caller's `gqa_causal_attention_no_barrier`.
    let (b1_off_down, xt_off_down) = dispatch_draft_stage_a_slice_no_barrier(
        ctx,
        rec,
        down_in,
        down_w.column_shift_buf.as_deref().map(BufferBinding::whole),
        slice_down,
        b_down.orig_k,
        gk_down,
        act_dtype,
    )?;
    rec.compute_barrier();

    let mut pc_down =
        MatrixPushConstants::from_headers(b_down, down_w.buf2_header.as_ref(), 1, act_dtype, out_dtype);
    pc_down.act_b1_or_rem_u32 = b1_off_down;
    pc_down.act_xt_u32 = xt_off_down;
    pc_down.set_group_k_blocks(gk_down);
    pc_down.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    if down_bias.is_some() {
        pc_down.flags |= PC_FLAG_HAS_BIAS;
        pc_down.bias_word_offset = 0;
    }
    pc_down.split_k_slices = splitk_down.slices;
    pc_down.split_k_tiles_per_slice = splitk_down.tiles_per_slice;
    if splitk_down.is_active() {
        pc_down.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
    }

    // Phase 2: `down_proj` Draft GEMV overlaps with `o_proj` Stage-A.
    record_subtractive_seven_octave_draft_gemv(
        ctx,
        rec,
        down_w,
        b_down,
        slice_down,
        down_bias,
        down_out_or_partials,
        &pc_down,
        splitk_down.grid_m,
        1,
    )?;
    let (b1_off_o, xt_off_o) = dispatch_draft_stage_a_slice_no_barrier(
        ctx,
        rec,
        o_in,
        o_w.column_shift_buf.as_deref().map(BufferBinding::whole),
        slice_o,
        b_o.orig_k,
        gk_o,
        act_dtype,
    )?;
    rec.compute_barrier();

    // Phase 3: `down_proj` Split-K reduction (if active) overlaps with `o_proj` Draft GEMV.
    if splitk_down.is_active() {
        let red_pipe =
            ctx.load_pipeline("epilogue_bf16_splitk_reduce_sticky_i64_core13", NextGenLayoutKind::LayoutC, None)?;
        let red_bindings = [
            BufferBinding::whole(&scratch.splitk_partials_buf),
            down_bias.unwrap_or_else(|| ctx.dummy_binding()),
            down_out,
        ];
        let lx = ctx.base_spec.local_size_x.max(64);
        let items = if out_dtype == NextGenDtype::Fp32 {
            b_down.orig_m
        } else {
            b_down.orig_m.div_ceil(2)
        };
        rec.dispatch(&red_pipe, &red_bindings, &pc_down, items.div_ceil(lx), 1, 1)?;
    }

    let mut pc_o =
        MatrixPushConstants::from_headers(b_o, o_w.buf2_header.as_ref(), 1, act_dtype, out_dtype);
    pc_o.act_b1_or_rem_u32 = b1_off_o;
    pc_o.act_xt_u32 = xt_off_o;
    pc_o.set_group_k_blocks(gk_o);
    pc_o.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    if o_bias.is_some() {
        pc_o.flags |= PC_FLAG_HAS_BIAS;
        pc_o.bias_word_offset = 0;
    }
    pc_o.split_k_slices = 1;
    pc_o.split_k_tiles_per_slice = k_blk_o;
    record_subtractive_seven_octave_draft_gemv(
        ctx,
        rec,
        o_w,
        b_o,
        slice_o,
        o_bias,
        o_out,
        &pc_o,
        b_o.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1),
        1,
    )?;
    rec.compute_barrier();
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
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId};
    use crate::next_gen_runtime::dispatch_matrix::record_linear_bf16;
    use std::sync::Arc;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn test_subtractive_moe_3d_draft_matches_2d_draft_aligned_ragged_and_tier_bc() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let mut rng = 0xD4AF_73D0_100F_0099u64;

        for (case_name, num_experts, rows, cols, force_multimode) in [
            ("mode0_aligned", 4usize, 32usize, 128usize, false),
            ("multimode_ragged", 4usize, 35usize, 130usize, true),
        ] {
            let mut gate_w = vec![0u16; num_experts * rows * cols];
            let mut up_w = vec![0u16; num_experts * rows * cols];
            let mut shifts: Vec<i8> = (0..cols).map(|c| ((c % 5) as i8) - 2).collect();

            for e in 0..num_experts {
                for r in 0..rows {
                    for c in 0..cols {
                        let hash_gate = splitmix64(&mut rng);
                        let hash_up = splitmix64(&mut rng);
                        let sign_gate = ((hash_gate >> 63) & 1) as u16;
                        let sign_up = ((hash_up >> 63) & 1) as u16;
                        gate_w[(e * rows + r) * cols + c] = bf16_pack(
                            sign_gate,
                            124 + ((hash_gate & 3) as u16),
                            ((hash_gate >> 8) & 0x7F) as u16,
                        );
                        up_w[(e * rows + r) * cols + c] =
                            if force_multimode && e == 1 && r < 16 && c < 128 {
                                0x0000
                            } else if force_multimode && (e + r + c) % 23 == 0 {
                                bf16_pack(sign_up, 108, ((hash_up >> 8) & 0x7F) as u16)
                            } else {
                                bf16_pack(
                                    sign_up,
                                    123 + ((hash_up & 3) as u16),
                                    ((hash_up >> 8) & 0x7F) as u16,
                                )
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
            let upload_3d = |name: &str, w: &[u16]| {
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
            let gate_slab = upload_3d(&format!("test.moe_draft.{case_name}.gate"), &gate_w);
            let up_slab = upload_3d(&format!("test.moe_draft.{case_name}.up"), &up_w);

            let n_in = 2usize;
            let routes: Vec<(u32, u32)> = vec![(0, 0), (0, 2), (0, 1), (1, 3), (1, 1), (1, 0)];
            let n_assign = routes.len();
            let x_stride_u16 = cols.div_ceil(2) * 2;
            let out_stride_u16 = rows.div_ceil(2) * 2;
            let mut x_padded = vec![0u16; n_in * x_stride_u16];
            for tok in 0..n_in {
                for c in 0..cols {
                    let h = splitmix64(&mut rng);
                    let sign = ((h >> 63) & 1) as u16;
                    x_padded[tok * x_stride_u16 + c] =
                        bf16_pack(sign, 122 + ((h % 8) as u16), ((h >> 8) & 0x7F) as u16);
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

            // 1. Run 3D MoE Draft Pair (`gate` + `up` concurrent).
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                    .unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_subtractive_seven_octave_moe_3d_draft_pair(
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
            .expect("3D MoE Draft pair");
            ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();

            let gate_raw = ctx
                .download_from_device(&gate_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let up_raw = ctx
                .download_from_device(&up_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let gate_u16: &[u16] = bytemuck::cast_slice(&gate_raw);
            let up_u16: &[u16] = bytemuck::cast_slice(&up_raw);

            // 2. Compare bit-for-bit against 2D dense Mode-A Draft on each `(act_tok, expert_id)`.
            for (slab_label, w_all, got_u16) in [
                ("gate", &gate_w, gate_u16),
                ("up", &up_w, up_u16),
            ] {
                for (a_idx, &(tok, eid)) in routes.iter().enumerate() {
                    let e_off = (eid as usize) * rows * cols;
                    let enc_2d = encode_bf16_subtractive_seven_octave_tensor(
                        &w_all[e_off..e_off + rows * cols],
                        1,
                        rows,
                        cols,
                        &shifts,
                        opts,
                    )
                    .unwrap();
                    let b1_2d: &[u8] = bytemuck::cast_slice(&enc_2d.buf1_u32);
                    let b2_2d: &[u8] = bytemuck::cast_slice(enc_2d.buf2_u32.as_ref().unwrap());
                    let w_2d = LoadedNextGenWeight {
                        logical_name: format!("test.2d_ref.{case_name}.{slab_label}.e{eid}"),
                        format_id: FormatId::Bf16SubtractiveSevenOctave,
                        orig_dtype: "BF16".to_string(),
                        orig_shape: vec![rows, cols],
                        buf1_header: Some(Buffer1Header::parse_bytes(b1_2d).unwrap()),
                        buf2_header: Some(Buffer2Header::parse_bytes(b2_2d).unwrap()),
                        weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_2d).unwrap()),
                        weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_2d).unwrap())),
                        column_shift_buf: Some(Arc::clone(&shift_buf)),
                        paired_perm_group: None,
                    };
                    let x_tok_off = (tok as usize) * x_stride_u16;
                    let x_tok_dev = ctx
                        .alloc_and_upload_device(bytemuck::cast_slice(
                            &x_padded[x_tok_off..x_tok_off + x_stride_u16],
                        ))
                        .unwrap();
                    let ref_out_dev = ctx
                        .allocator
                        .alloc_device_buffer((out_stride_u16 * 2).max(256))
                        .unwrap();
                    let mut ref_scratch =
                        MatrixDispatchScratch::allocate(&ctx, 1, cols as u32, rows as u32).unwrap();
                    let mut ref_rec = ctx.begin_recording(true).unwrap();
                    record_linear_bf16(
                        &ctx,
                        &mut ref_rec,
                        &mut ref_scratch,
                        &w_2d,
                        BufferBinding::whole(&x_tok_dev),
                        None,
                        BufferBinding::whole(&ref_out_dev),
                        1,
                        true,
                        NextGenDtype::Bf16,
                    )
                    .expect("2D dense Draft ref");
                    ctx.submit_and_wait(&ref_rec.finish().unwrap()).unwrap();
                    let ref_raw = ctx
                        .download_from_device(&ref_out_dev, 0, out_stride_u16 * 2)
                        .unwrap();
                    let ref_u16: &[u16] = bytemuck::cast_slice(&ref_raw);
                    for r in 0..rows {
                        assert_eq!(
                            got_u16[a_idx * out_stride_u16 + r],
                            ref_u16[r],
                            "3D MoE Draft mismatch vs 2D Draft: case={case_name} slab={slab_label} assign={a_idx} tok={tok} eid={eid} row={r}"
                        );
                    }
                }
            }

            // 3. Verify Wave32 fast/multimode at `lx = 64` AND Tier B (`_sdot`) / Tier C (`_swar`)
            //    at `lx = 64` & `128` all match bit-exact using the compact `stage_a_bf16_activation_preslice_draft_core13` slice.
            let up_b1 = up_slab.buf1_header.as_ref().unwrap();
            let num_blk64 = up_b1.orig_k.div_ceil(64).max(1);
            let grid_x = up_b1.orig_m.div_ceil(16).max(1);
            let mut sa_rec = ctx.begin_recording(true).unwrap();
            let act_exp_off = dispatch_bf16_draft_stage_a_no_barrier(
                &ctx,
                &mut sa_rec,
                BufferBinding::whole(&x_dev),
                Some(BufferBinding::whole(&shift_buf)),
                BufferBinding::whole(&scratch.sliced_act_buf),
                n_in as u32,
                up_b1.orig_k,
            )
            .unwrap();
            sa_rec.compute_barrier();
            ctx.submit_and_wait(&sa_rec.finish().unwrap()).unwrap();

            let mut sub_pc = SubtractiveSevenOctavePushConstants::from_headers(
                up_b1,
                up_slab.buf2_header.as_ref(),
                n_assign as u32,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            );
            sub_pc.flags |= PC_FLAG_IS_MODE_A_DRAFT | PC_FLAG_IS_MOE_3D;
            sub_pc.act_b1_or_rem_u32 = act_exp_off;
            sub_pc.split_k_slices = 1;
            sub_pc.split_k_tiles_per_slice = num_blk64;
            sub_pc.aux_word_offset = 0;
            sub_pc.token_offset = 0;
            sub_pc.group_k_blocks = resolve_effective_group_k_blocks(up_b1.group_k_blocks(), num_blk64);

            let primary_shader = select_subtractive_draft_shader(&ctx, up_b1, &sub_pc);
            for (tier_shader, req_wg) in [
                (primary_shader, 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_sdot", 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_sdot", 128u32),
                ("gemv_bf16_draft_subtractive_seven_octave_core13", 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_core13", 128u32),
            ] {
                let tier_out_dev = ctx
                    .allocator
                    .alloc_device_buffer(out_bf16_bytes.max(256))
                    .unwrap();
                let mut tier_rec = ctx.begin_recording(true).unwrap();
                let wg_size = clamp_subtractive_wg_size(&ctx, req_wg);
                let pipe = ctx
                    .load_pipeline(tier_shader, NextGenLayoutKind::LayoutB, Some(wg_size))
                    .unwrap();
                let bindings = [
                    BufferBinding::whole(&up_slab.weight_buf1),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&tier_out_dev),
                    BufferBinding::whole(&aux_dev),
                ];
                tier_rec
                    .dispatch_raw_pc(&pipe, &bindings, sub_pc.as_bytes(), grid_x, 1, n_assign as u32)
                    .unwrap();
                tier_rec.compute_barrier();
                ctx.submit_and_wait(&tier_rec.finish().unwrap()).unwrap();
                let tier_raw = ctx
                    .download_from_device(&tier_out_dev, 0, out_bf16_bytes)
                    .unwrap();
                let tier_u16: &[u16] = bytemuck::cast_slice(&tier_raw);
                for a_idx in 0..n_assign {
                    for r in 0..rows {
                        assert_eq!(
                            tier_u16[a_idx * out_stride_u16 + r],
                            up_u16[a_idx * out_stride_u16 + r],
                            "3D MoE Draft {tier_shader} (wg={wg_size}) drifted vs Wave32 fast path: case={case_name} assign={a_idx} row={r}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_select_subtractive_draft_wg_scales_with_compute_units() {
        // M = 2048 -> grid_m = 128, K = 4096, tiles_per_slice = 64:
        // - 16 CUs: threshold = 64 (grid_m 128 > 64 -> lx = 128)
        // - 64 CUs: threshold = 256 (grid_m 128 <= 256 -> lx = 256)
        // - 128 CUs: threshold = 512 (grid_m 128 <= 512 -> lx = 256)
        assert_eq!(select_subtractive_draft_wg_for_cus(2048, 4096, 64, 16), 128);
        assert_eq!(select_subtractive_draft_wg_for_cus(2048, 4096, 64, 64), 256);
        assert_eq!(select_subtractive_draft_wg_for_cus(2048, 4096, 64, 128), 256);

        // M = 6144 -> grid_m = 384, K = 4096, tiles_per_slice = 64:
        // - 64 CUs: threshold = 256 (grid_m 384 > 256 -> lx = 128)
        // - 128 CUs: threshold = 512 (grid_m 384 <= 512 -> lx = 256)
        assert_eq!(select_subtractive_draft_wg_for_cus(6144, 4096, 64, 64), 128);
        assert_eq!(select_subtractive_draft_wg_for_cus(6144, 4096, 64, 128), 256);

        // Short-K (K = 2048, tiles_per_slice = 32, M = 2048 -> grid_m = 128):
        // - 64 CUs: grid_m 128 >= 2 * 64 -> lx = 128 (4 superblocks/wave, 1 WG barrier)
        // - 128 CUs: grid_m 128 < 2 * 128 -> lx = 256 (higher CU saturation)
        assert_eq!(select_subtractive_draft_wg_for_cus(2048, 2048, 32, 64), 128);
        assert_eq!(select_subtractive_draft_wg_for_cus(2048, 2048, 32, 128), 256);
    }
}
