// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `3D [E, M, K]` MoE routing pack/group, paired slab dispatch, and sticky-integer combine
//! (`engine/src/next_gen_runtime/dispatch_matrix/moe_dispatch.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix` (re-exported flat),
//! `crate::next_gen_runtime::transformer_runner`.
//! Calls: `super::{can_use_batched_moe_coop, record_moe_3d_bf16_impl, planning, stage_a}`,
//! `crate::next_gen_runtime::{abi, buffer_arena, fp8_seven_octave, gptq_int4_split_three_bit_core,
//!        int8_split_draft, nvfp4_e2m1_delta4_scales, subtractive_seven_octave, vulkan_context}`.

use super::stage_a::{record_stage_a_bf16, MatrixDispatchScratch};
use super::{can_use_batched_moe_coop, record_moe_3d_bf16_impl};
use crate::next_gen_runtime::abi::{
    compute_umul_hi_recip, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    PC_FLAG_HAS_BIAS,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::{
    record_subtractive_seven_octave_moe_3d_draft_pair, record_subtractive_seven_octave_moe_3d_pair,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Dedicated `24 B` (`6 x u32`) push-constant block for `moe_{bf16,fp16}_pack_routes_core13.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct MoePackRoutesPushConstants {
    batch_tokens: u32,
    top_k: u32,
    topk_ids_word_offset: u32,
    topk_vals_word_offset: u32,
    top_k_recip_mul: u32,
    top_k_recip_shift: u32,
}

/// Record `moe_{bf16,fp16}_pack_routes_core13.comp` (`Layout B`, `24 B` PC, `local_size_x = 64`):
/// reads `topk_ids [N * top_k]` (`b0`) and `topk_vals_f32 [N * top_k]` (`b1`),
/// writes packed `[0..2A) aux_gate_up | [2A..4A) aux_down | [4A..4A+ceil(A/2)) router_weights`
/// into `packed_routes_out` (`b4`), where `A = n_tokens * top_k` (`0` host syncs, `0` floats).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_pack_routes_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    topk_ids: BufferBinding,
    topk_vals_f32: BufferBinding,
    packed_routes_out: BufferBinding,
    n_tokens: u32,
    top_k: u32,
    act_dtype: NextGenDtype,
) -> Result<(), String> {
    let shader = if act_dtype == NextGenDtype::Fp16 {
        "moe_fp16_pack_routes_core13"
    } else {
        "moe_bf16_pack_routes_core13"
    };
    let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, Some(64))?;
    let (top_k_recip_mul, top_k_recip_shift) = if top_k >= 2 {
        compute_umul_hi_recip(top_k)
    } else {
        (0, 0)
    };
    let pc = MoePackRoutesPushConstants {
        batch_tokens: n_tokens,
        top_k,
        topk_ids_word_offset: 0,
        topk_vals_word_offset: 0,
        top_k_recip_mul,
        top_k_recip_shift,
    };
    let bindings = [
        topk_ids,
        topk_vals_f32,
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        packed_routes_out,
        ctx.dummy_binding(),
    ];
    let assignments = n_tokens.saturating_mul(top_k).max(1);
    rec.dispatch_raw_pc(&pipe, &bindings, bytemuck::bytes_of(&pc), assignments.div_ceil(64), 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `moe_bf16_pack_routes_core13.comp` (`Layout B`, `local_size_x = 64`).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_pack_routes_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    topk_ids: BufferBinding,
    topk_vals_f32: BufferBinding,
    packed_routes_out: BufferBinding,
    n_tokens: u32,
    top_k: u32,
) -> Result<(), String> {
    record_moe_pack_routes_typed(
        ctx,
        rec,
        topk_ids,
        topk_vals_f32,
        packed_routes_out,
        n_tokens,
        top_k,
        NextGenDtype::Bf16,
    )
}

/// Record `moe_bf16_group_routes_core13.comp` (`Layout B`, single `WG = 64`) to pack `{act_tok, eid}`
/// routed assignments into expert-grouped `<= 16`-token `CoopMat` tile descriptors in
/// `scratch.moe_grouped_routes_buf` (`0` host syncs!). Returns `max_groups`.
pub(crate) fn record_moe_group_routes_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
) -> Result<u32, String> {
    record_moe_group_routes_bf16_with_cap_shift(
        ctx,
        rec,
        scratch,
        aux_routing_buf,
        aux_word_offset,
        num_experts,
        n_assignments,
        4,
    )
}

/// Record `moe_bf16_group_routes_core13.comp` with `<= 4`-token expert groups (`pc.flags = 2`),
/// guaranteeing `valid_token_count <= 4` across both `gate/up` and `down` projections for all `N`
/// (`dual_window_coop` `SLOT_CAP=2` + `deep_bands_mad` `Pre=26`).
pub(crate) fn record_moe_group_routes_bf16_cap4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
) -> Result<u32, String> {
    record_moe_group_routes_bf16_with_cap_shift(
        ctx,
        rec,
        scratch,
        aux_routing_buf,
        aux_word_offset,
        num_experts,
        n_assignments,
        2,
    )
}

/// Maximum expert count handled by `moe_bf16_group_routes_core13.comp`'s fast LDS histogram path.
/// For `E > 512`, `moe_bf16_group_routes_core13.comp` automatically switches to its global-memory
/// tail-scratch fallback requiring `+ E` extra `u32` words in `scratch.moe_grouped_routes_buf`
/// (`0` dropped routes, `0` silent truncation).
pub(crate) const MOE_GROUP_ROUTES_LDS_EXPERTS: u32 = 512;

/// Compute exact `u32` words required in `scratch.moe_grouped_routes_buf` for
/// `moe_bf16_group_routes_core13.comp` across both the `E <= 512` LDS path and the `E > 512`
/// global-memory tail-scratch fallback.
#[inline]
pub(crate) fn required_moe_route_words(
    num_experts: u32,
    chunk_assignments: u32,
    group_cap_shift: u32,
) -> usize {
    let shift = group_cap_shift.clamp(2, 4);
    let max_groups = chunk_assignments
        .min(num_experts.saturating_add(chunk_assignments >> shift))
        .max(1);
    let global_scratch_words = if num_experts > MOE_GROUP_ROUTES_LDS_EXPERTS {
        num_experts as usize
    } else {
        0
    };
    (3usize)
        .saturating_mul(max_groups as usize)
        .saturating_add((2usize).saturating_mul(chunk_assignments as usize))
        .saturating_add(global_scratch_words)
}

/// Largest assignment chunk (`0` if even `chunk_assignments = 1` exceeds `routes_buf_bytes`)
/// that fits inside `scratch.moe_grouped_routes_buf` for `moe_bf16_group_routes_core13.comp`.
#[inline]
pub(crate) fn max_moe_assignments_for_routes_buf(
    num_experts: u32,
    routes_buf_bytes: usize,
    group_cap_shift: u32,
) -> u32 {
    let cap_words = routes_buf_bytes / 4;
    if cap_words < 5 {
        return 0;
    }
    let mut lo = 1u32;
    let mut hi = (cap_words / 2).min(u32::MAX as usize) as u32;
    let mut best = 0u32;
    while lo <= hi {
        let mid = lo + ((hi - lo) >> 1);
        if required_moe_route_words(num_experts, mid, group_cap_shift) <= cap_words {
            best = mid;
            if mid == u32::MAX {
                break;
            }
            lo = mid + 1;
        } else if mid == 0 {
            break;
        } else {
            hi = mid - 1;
        }
    }
    best
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_moe_group_routes_bf16_with_cap_shift(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
    group_cap_shift: u32,
) -> Result<u32, String> {
    if num_experts == 0 || n_assignments == 0 {
        return Err(format!(
            "moe_bf16_group_routes_core13 requires num_experts >= 1 and n_assignments >= 1 (got E={num_experts}, n_assignments={n_assignments})"
        ));
    }
    let shift = group_cap_shift.clamp(2, 4);
    let req_bytes = required_moe_route_words(num_experts, n_assignments, shift).saturating_mul(4);
    if req_bytes > scratch.moe_grouped_routes_buf.byte_len {
        return Err(format!(
            "moe_bf16_group_routes_core13 requires {req_bytes} B for E={num_experts} n_assignments={n_assignments} shift={shift}, exceeding moe_grouped_routes_buf capacity {} B",
            scratch.moe_grouped_routes_buf.byte_len
        ));
    }
    let max_groups = n_assignments
        .min(num_experts.saturating_add(n_assignments >> shift))
        .max(1);
    let pipe = ctx.load_pipeline("moe_bf16_group_routes_core13", NextGenLayoutKind::LayoutB, Some(64))?;
    let mut pc = MatrixPushConstants::default();
    pc.m = max_groups;
    pc.n = n_assignments;
    pc.num_experts_or_survivors = num_experts;
    pc.aux_word_offset = aux_word_offset;
    pc.flags = match shift {
        2 => 2,
        3 => 1,
        _ => 0,
    };
    let bindings = [
        aux_routing_buf,
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        BufferBinding::whole(&scratch.moe_grouped_routes_buf),
        ctx.dummy_binding(),
    ];
    rec.dispatch(&pipe, &bindings, &pc, 1, 1, 1)?;
    rec.compute_barrier();
    Ok(max_groups)
}

/// Record a `3D [E, M, K]` MoE projection (active format-specific MoE shaders,
/// `Layout B`) using pre-routed `{act_tok, expert_id}` pairs in `aux_routing_buf`.
///
/// `n_input_tokens` is the number of distinct input rows in `input_bf16` (e.g. `N` for `gate`/`up`,
/// `N * top_k` for `down`), while `n_assignments` is `N * top_k`.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16(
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
    record_moe_3d_bf16_mode(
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
        false,
        out_dtype,
    )
}

/// Record a single `3D` MoE slab projection with explicit `is_mode_a_draft` selection.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_mode(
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
    record_moe_3d_bf16_impl(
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
        is_mode_a_draft,
        out_dtype,
        None,
        true,
    )
}

/// Record `{gate_slab, up_slab}` 3D MoE sibling projections concurrently with a single shared
/// Stage-A barrier (and single shared `moe_bf16_group_routes_core13` when batched on `CoopMat`)
/// plus a single trailing compute barrier when both slabs share shift/mode.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_pair(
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
    record_moe_3d_bf16_pair_mode(
        ctx,
        rec,
        scratch,
        gate_slab,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        up_out_bf16,
        n_input_tokens,
        n_assignments,
        false,
        out_dtype,
    )
}

/// Record `{gate_slab, up_slab}` 3D MoE sibling projections concurrently with explicit
/// `is_mode_a_draft` selection (`Buffer 1`-only Draft vs exact full Verify/Direct).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_pair_mode(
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
    if gate_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
        && up_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
    {
        return crate::next_gen_runtime::fp8_seven_octave::record_fp8_seven_octave_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            is_mode_a_draft,
            out_dtype,
        );
    }
    if gate_slab.format_id == FormatId::Int8Centered7BitSwarTile
        && up_slab.format_id == FormatId::Int8Centered7BitSwarTile
    {
        return crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }
    if gate_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
        && up_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
    {
        return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }
    if gate_slab.format_id == FormatId::GptqInt4SplitThreeBitCore
        && up_slab.format_id == FormatId::GptqInt4SplitThreeBitCore
    {
        return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
            out_dtype,
        );
    }
    let gate_is_subtractive = gate_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || gate_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    let up_is_subtractive = up_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || up_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    let gate_is_fp16_sub = gate_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || gate_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_fp16_subtractive_four_octave());
    let up_is_fp16_sub = up_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || up_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_fp16_subtractive_four_octave());
    if gate_is_fp16_sub && up_is_fp16_sub {
        return record_subtractive_seven_octave_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }
    if gate_is_subtractive && up_is_subtractive {
        if is_mode_a_draft {
            return record_subtractive_seven_octave_moe_3d_draft_pair(
                ctx,
                rec,
                scratch,
                gate_slab,
                up_slab,
                input_bf16,
                aux_routing_buf,
                aux_word_offset,
                gate_out_bf16,
                up_out_bf16,
                n_input_tokens,
                n_assignments,
                out_dtype,
            );
        }
        return record_subtractive_seven_octave_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }

    let same_shift = gate_slab.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer)
        == up_slab.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer);
    let both_pass = gate_slab.format_id == FormatId::Passthrough
        && up_slab.format_id == FormatId::Passthrough;
    let both_quant = !gate_is_subtractive
        && !up_is_subtractive
        && gate_slab.format_id != FormatId::Passthrough
        && up_slab.format_id != FormatId::Passthrough
        && same_shift
        && gate_slab.buf1_header.as_ref().map(|h| h.orig_k)
            == up_slab.buf1_header.as_ref().map(|h| h.orig_k);

    if both_pass {
        let mut pending_cold = Vec::with_capacity(2);
        if let Some(gate_cold) = super::record_moe_3d_passthrough_producer(
            ctx,
            rec,
            scratch,
            gate_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            n_assignments,
            out_dtype,
            0,
        )? {
            pending_cold.push(gate_cold);
        }
        if let Some(up_cold) = super::record_moe_3d_passthrough_producer(
            ctx,
            rec,
            scratch,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            up_out_bf16,
            n_assignments,
            out_dtype,
            1,
        )? {
            pending_cold.push(up_cold);
        }
        if pending_cold.is_empty() {
            rec.compute_barrier();
        } else {
            super::record_batched_kulisch_indirects(rec, &pending_cold, true, |rec, pending| {
                super::record_moe_3d_passthrough_cold_indirect(ctx, rec, pending)
            })?;
        }
        return Ok(());
    }

    if both_quant {
        let mut shared_max_groups = None;
        if both_quant {
            let b1 = gate_slab
                .buf1_header
                .as_ref()
                .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", gate_slab.logical_name))?;
            let shift_binding = gate_slab
                .column_shift_buf
                .as_deref()
                .map(BufferBinding::whole);
            let _ = record_stage_a_bf16(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n_input_tokens,
                b1.orig_k,
                false,
                false,
            )?;
            let up_b1 = up_slab
                .buf1_header
                .as_ref()
                .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", up_slab.logical_name))?;
            if can_use_batched_moe_coop(ctx, scratch, gate_slab, b1, n_input_tokens, n_assignments)
                && can_use_batched_moe_coop(ctx, scratch, up_slab, up_b1, n_input_tokens, n_assignments)
                && b1.num_experts == up_b1.num_experts
            {
                shared_max_groups = Some(record_moe_group_routes_bf16(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    aux_word_offset,
                    b1.num_experts,
                    n_assignments,
                )?);
            }
        }
        record_moe_3d_bf16_impl(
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
            is_mode_a_draft,
            out_dtype,
            shared_max_groups,
            false,
        )?;
        record_moe_3d_bf16_impl(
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
            is_mode_a_draft,
            out_dtype,
            shared_max_groups,
            false,
        )?;
        rec.compute_barrier();
        return Ok(());
    }

    record_moe_3d_bf16_mode(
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
        is_mode_a_draft,
        out_dtype,
    )?;
    record_moe_3d_bf16_mode(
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
        is_mode_a_draft,
        out_dtype,
    )
}


/// Record `moe_bf16_combine_sticky_i64_core13` (with zero-D2H cold Kulisch failover on `BF16`) or
/// `moe_fp16_combine_fixed128_core13` (`Fixed128`, unconditionally exact on `FP16`).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_combine_sticky_i64_with_cold(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    expert_outputs: BufferBinding,
    shared_expert: Option<BufferBinding>,
    router_weights: BufferBinding,
    out_buf: BufferBinding,
    n_tokens: u32,
    hidden_size: u32,
    top_k: u32,
    act_dtype: NextGenDtype,
) -> Result<(), String> {
    let is_fp16 = act_dtype == NextGenDtype::Fp16;
    let combine_shader = if is_fp16 {
        "moe_fp16_combine_fixed128_core13"
    } else {
        "moe_bf16_combine_sticky_i64_core13"
    };
    let lease = if is_fp16 {
        None
    } else {
        Some(scratch.lease_kulisch_lane(0))
    };
    let pipe = ctx.load_pipeline(combine_shader, NextGenLayoutKind::LayoutB, None)?;
    let mut pc = MatrixPushConstants::default();
    pc.m = hidden_size;
    pc.n = n_tokens;
    pc.num_experts_or_survivors = top_k;
    pc.out_row_stride_u32 = hidden_size.div_ceil(2);
    if shared_expert.is_some() {
        pc.flags |= PC_FLAG_HAS_BIAS;
    }
    if let Some(lease) = lease {
        pc.flags |= lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
    }
    let sh_bind = shared_expert.unwrap_or_else(|| ctx.dummy_binding());
    let kulisch_binding = lease.map_or_else(|| ctx.dummy_binding(), |l| l.producer_binding);
    let bindings = [
        expert_outputs,
        sh_bind,
        router_weights,
        kulisch_binding,
        out_buf,
        ctx.dummy_binding(),
    ];
    let lx = ctx.base_spec.local_size_x.max(64);
    rec.dispatch(
        &pipe,
        &bindings,
        &pc,
        pc.out_row_stride_u32.div_ceil(lx),
        n_tokens,
        1,
    )?;
    if let Some(lease) = lease {
        rec.compute_to_indirect_barrier();
        let cold_pipe = ctx.load_pipeline(
            "epilogue_bf16_kulisch_cold_moe_combine_core13",
            NextGenLayoutKind::LayoutD,
            Some(super::clamp_wg_override(ctx, 64)),
        )?;
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                expert_outputs,
                sh_bind,
                router_weights,
                out_buf,
                lease.worklist_binding,
            ],
            &pc,
            lease.indirect_buffer,
            lease.indirect_offset,
        )?;
        rec.compute_and_indirect_read_to_compute_barrier();
    } else {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record `moe_bf16_combine_sticky_i64_core13` / `moe_bf16_combine_sticky_i32_core13` / `moe_fp16_combine_fixed128_core13`
/// (`Layout B`) combining `top_k` routed expert outputs (plus optional `shared_expert` output)
/// via single-step exact sticky-integer RNE.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_combine_sticky_i64_typed(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    expert_outputs: BufferBinding,
    shared_expert: Option<BufferBinding>,
    router_weights: BufferBinding,
    out_buf: BufferBinding,
    n_tokens: u32,
    hidden_size: u32,
    top_k: u32,
    act_dtype: NextGenDtype,
) -> Result<(), String> {
    // Core Rule 14 (ACCUMULATOR_WIDTH_REFERENCE.md §3.1): BF16 bounded top_k <= 8 uses StickyAccI32
    // (0 i64 over-promotion) when no shared expert is present; larger top_k / shared expert / FP16
    // uses StickyAccI64 (two 11-bit FP16 products >= 8 octaves apart exceed StickyAccI32's 29-bit window).
    let combine_shader = if act_dtype == NextGenDtype::Fp16 {
        "moe_fp16_combine_fixed128_core13"
    } else if top_k <= 8 && shared_expert.is_none() {
        "moe_bf16_combine_sticky_i32_core13"
    } else {
        "moe_bf16_combine_sticky_i64_core13"
    };
    let pipe = ctx.load_pipeline(combine_shader, NextGenLayoutKind::LayoutB, None)?;
    let mut pc = MatrixPushConstants::default();
    pc.m = hidden_size;
    pc.n = n_tokens;
    pc.num_experts_or_survivors = top_k;
    pc.out_row_stride_u32 = hidden_size.div_ceil(2);
    // Bug 4A-2: disable cold-Kulisch worklist append & partner-slot clear when binding `dummy_ssbo`.
    pc.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
    if shared_expert.is_some() {
        pc.flags |= PC_FLAG_HAS_BIAS;
    }
    let bindings = [
        expert_outputs,
        shared_expert.unwrap_or_else(|| ctx.dummy_binding()),
        router_weights,
        ctx.dummy_binding(),
        out_buf,
        ctx.dummy_binding(),
    ];
    let lx = ctx.base_spec.local_size_x.max(64);
    rec.dispatch(
        &pipe,
        &bindings,
        &pc,
        pc.out_row_stride_u32.div_ceil(lx),
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `moe_bf16_combine_sticky_i64_core13.comp` / `moe_bf16_combine_sticky_i32_core13.comp` (`BF16`).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_combine_sticky_i64(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    expert_outputs_bf16: BufferBinding,
    shared_expert_bf16: Option<BufferBinding>,
    router_weights_bf16: BufferBinding,
    out_bf16: BufferBinding,
    n_tokens: u32,
    hidden_size: u32,
    top_k: u32,
) -> Result<(), String> {
    record_moe_combine_sticky_i64_typed(
        ctx,
        rec,
        expert_outputs_bf16,
        shared_expert_bf16,
        router_weights_bf16,
        out_bf16,
        n_tokens,
        hidden_size,
        top_k,
        NextGenDtype::Bf16,
    )
}
