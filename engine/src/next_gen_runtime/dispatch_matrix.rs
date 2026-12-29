// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Stage A->D matrix, `Split-K`, and `3D` MoE compute dispatcher
//! (`engine/src/next_gen_runtime/dispatch_matrix.rs` + `dispatch_matrix/`).
//!
//! Organized into single-purpose submodules (`Core Rules 2 & 4`) while keeping
//! `dispatch_matrix.rs` as the Rust 2018 module root (preserving direct file-path checks in
//! locked `gpu_vulkan/next_gen/` L0 audits):
//! - `stage_a`: Stage-A activation pre-slicing, deduplication cache, and `MatrixDispatchScratch`.
//! - `planning`: hardware capability predicates, `Split-K`/`CoopMat` planners, Mode-A SWAR epilogue.
//! - `concurrent_coop_siblings`: concurrent `CoopMat` sibling projection dispatcher.
//! - `linear_siblings`: batched sibling linear dispatchers (`Q/K/V`, `Gate/Up`).
//! - `linear_single`: single-matrix linear dispatchers across all quantized formats and Passthrough.
//! - `moe_dispatch`: `3D [E, M, K]` MoE routing pack/group, paired slab dispatch, sticky combine.
//! - Root (`dispatch_matrix.rs`): `can_use_batched_moe_coop`, `record_moe_3d_bf16_impl`, and flat
//!   public / crate-visible re-exports.
//!
//! Used by: `crate::next_gen_runtime::{speculative_burst, transformer_runner, qwen4_layer_dispatch, qwen4_hybrid_moe, attention, model_families, multimodal_vlm, multimodal_audio}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, splitk_planner, subtractive_seven_octave, vulkan_context}`.

mod concurrent_coop_siblings;
mod linear_siblings;
mod linear_single;
mod moe_dispatch;
mod planning;
mod stage_a;

#[cfg(test)]
mod tests;

pub use linear_siblings::{record_linear_bf16_siblings, record_linear_with_dtype_siblings};
pub use linear_single::{record_linear_bf16, record_linear_with_dtype};
pub use moe_dispatch::{
    record_moe_3d_bf16, record_moe_3d_bf16_mode, record_moe_3d_bf16_pair,
    record_moe_3d_bf16_pair_mode, record_moe_combine_sticky_i64,
    record_moe_combine_sticky_i64_typed, record_moe_combine_sticky_i64_with_cold,
    record_moe_pack_routes_bf16,
    record_moe_pack_routes_typed,
};
pub(crate) use moe_dispatch::{
    max_moe_assignments_for_routes_buf, record_moe_group_routes_bf16,
    record_moe_group_routes_bf16_cap4, required_moe_route_words,
};
pub(crate) use planning::{
    clamp_wg_override, ctx_has_coop_mat, ctx_has_int_dot, plan_mode_a_swar_coop_split_k,
};
pub(crate) use stage_a::resolve_effective_group_k_blocks;
pub use stage_a::{
    record_batched_kulisch_indirects, record_moe_3d_stage_a_prefetch_no_barrier,
    record_stage_a_bf16, KulischLaneLease, MatrixDispatchScratch, StageACacheKey,
    VerifyStageFilter, BF16_KARATSUBA_CROSSOVER_N, KULISCH_COLD_LANES, STAGE_A_B0_STRIDE_WORDS,
    STAGE_A_B1_STRIDE_WORDS, STAGE_A_BLK_STRIDE_BYTES, STAGE_A_BLK_STRIDE_WORDS,
    STAGE_A_COLPACK_BTILE_STRIDE_BYTES, STAGE_A_COLPACK_BTILE_STRIDE_WORDS,
    STAGE_A_KARATSUBA_TOTAL_STRIDE_BYTES, STAGE_A_TRANSPOSED_XT_STRIDE_WORDS,
    STAGE_A_XT_RAW_STRIDE_WORDS,
};

use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind, PC_FLAG_HAS_ROW_SCALE,
    PC_FLAG_IS_MOE_3D,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::{
    can_use_subtractive_seven_octave_moe_coop, record_subtractive_seven_octave_moe_3d,
    record_subtractive_seven_octave_moe_3d_draft,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// True when a `3D [E, M, K]` MoE slab should execute on batched `N > 1` `CoopMat`
/// (`moe_bf16_group_routes_core13` + active format-specific MoE CoopMat) per `§4.3.1 L154`.
fn can_use_batched_moe_coop(
    ctx: &NextGenVulkanContext,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    b1: &crate::next_gen_runtime::abi::Buffer1Header,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    if weight_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || b1.is_fp16_subtractive_four_octave()
        || weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || b1.is_subtractive_seven_octave()
    {
        return can_use_subtractive_seven_octave_moe_coop(
            ctx,
            weight_slab,
            b1,
            n_input_tokens,
            n_assignments,
        );
    }
    if weight_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft {
        return crate::next_gen_runtime::fp8_seven_octave::can_use_fp8_seven_octave_moe(
            weight_slab,
            b1,
            n_input_tokens,
            n_assignments,
        );
    }
    if weight_slab.format_id == FormatId::Int8Centered7BitSwarTile {
        return crate::next_gen_runtime::int8_split_draft::can_use_int8_split_draft_moe(
            weight_slab,
            b1,
            n_input_tokens,
            n_assignments,
        );
    }
    if weight_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales {
        return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::can_use_nvfp4_moe_3d(
            weight_slab,
            n_input_tokens,
            n_assignments,
        );
    }
    if weight_slab.format_id == FormatId::GptqInt4SplitThreeBitCore {
        return crate::next_gen_runtime::gptq_int4_split_three_bit_core::can_use_gptq_int4_moe_3d(
            weight_slab,
            n_input_tokens,
            n_assignments,
        );
    }
    // Active 3D MoE formats are handled above; legacy Format 2/4 3D MoE CoopMat is retired.
    let _ = (ctx, scratch, weight_slab, b1, n_input_tokens, n_assignments);
    false
}


#[allow(clippy::too_many_arguments)]
fn record_moe_3d_bf16_impl(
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
    pre_grouped_max_groups: Option<u32>,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    if weight_slab.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft {
        return crate::next_gen_runtime::fp8_seven_octave::record_fp8_seven_octave_moe_3d(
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
        );
    }
    if weight_slab.format_id == FormatId::Int8Centered7BitSwarTile {
        return crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_moe_3d(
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
    if weight_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales {
        return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_moe_3d(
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
            emit_trailing_barrier,
        );
    }
    if weight_slab.format_id == FormatId::GptqInt4SplitThreeBitCore {
        return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_moe_3d(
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
            out_dtype,
            emit_trailing_barrier,
        );
    }
    if weight_slab.format_id == FormatId::Passthrough {
        if weight_slab.orig_dtype == "GPTQ_I4" {
            return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_moe_3d_passthrough(
                ctx,
                rec,
                scratch,
                weight_slab,
                input_bf16,
                aux_routing_buf,
                aux_word_offset,
                out_bf16,
                n_assignments,
                out_dtype,
                out_dtype,
                emit_trailing_barrier,
            );
        }
        if weight_slab.orig_dtype == "NVFP4" {
            return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_moe_3d_passthrough(
                ctx,
                rec,
                scratch,
                weight_slab,
                input_bf16,
                aux_routing_buf,
                aux_word_offset,
                out_bf16,
                n_assignments,
                out_dtype,
                out_dtype,
                emit_trailing_barrier,
            );
        }
        if let Some(pending_cold) = record_moe_3d_passthrough_producer(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            out_bf16,
            n_assignments,
            out_dtype,
            0,
        )? {
            record_batched_kulisch_indirects(
                rec,
                &[pending_cold],
                emit_trailing_barrier,
                |rec, pending| record_moe_3d_passthrough_cold_indirect(ctx, rec, pending),
            )?;
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
        return Ok(());
    }

    if weight_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || weight_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_fp16_subtractive_four_octave())
    {
        return record_subtractive_seven_octave_moe_3d(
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
            emit_trailing_barrier,
        );
    }

    if weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || weight_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave())
    {
        if is_mode_a_draft {
            return record_subtractive_seven_octave_moe_3d_draft(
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
                emit_trailing_barrier,
            );
        }
        return record_subtractive_seven_octave_moe_3d(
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
            emit_trailing_barrier,
        );
    }

    let b1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", weight_slab.logical_name))?;
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);

    let (act_b1_off, act_xt_off) = record_stage_a_bf16(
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

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        None,
        n_assignments,
        NextGenDtype::Bf16,
        out_dtype,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    pc.aux_word_offset = aux_word_offset;
    pc.flags |= PC_FLAG_IS_MOE_3D;

    let _ = (
        ctx,
        rec,
        scratch,
        aux_routing_buf,
        out_bf16,
        n_input_tokens,
        n_assignments,
        pre_grouped_max_groups,
        emit_trailing_barrier,
        pc,
    );
    Err(format!(
        "record_moe_3d_bf16_impl: unsupported legacy MoE format {:?}",
        weight_slab.format_id
    ))
}

/// Deferred cold-Kulisch indirect dispatch descriptor for a `Passthrough` 3D MoE slab.
pub(super) struct PendingPassthroughMoeCold {
    cold_shader: &'static str,
    layout_kind: NextGenLayoutKind,
    use_layout_e: bool,
    weight_binding: BufferBinding,
    scale_binding: BufferBinding,
    input_binding: BufferBinding,
    out_binding: BufferBinding,
    aux_routing_binding: BufferBinding,
    push_constants: MatrixPushConstants,
    lease: KulischLaneLease,
}

/// Record the producer pass for a `Passthrough` 3D MoE slab on `lane_index`, returning a
/// deferred cold-Kulisch descriptor when the slab dtype requires cold failover (`BF16`, `FP8`, `INT8`).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_moe_3d_passthrough_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_binding: BufferBinding,
    aux_routing_binding: BufferBinding,
    aux_word_offset: u32,
    out_binding: BufferBinding,
    n_assignments: u32,
    out_dtype: NextGenDtype,
    lane_index: usize,
) -> Result<Option<PendingPassthroughMoeCold>, String> {
    let orig_m = weight_slab
        .orig_shape
        .get(1)
        .copied()
        .ok_or_else(|| {
            format!(
                "passthrough 3D MoE slab {} must have shape [E, M, K], got {:?}",
                weight_slab.logical_name, weight_slab.orig_shape
            )
        })? as u32;
    let orig_k = weight_slab
        .orig_shape
        .get(2)
        .copied()
        .ok_or_else(|| {
            format!(
                "passthrough 3D MoE slab {} must have shape [E, M, K], got {:?}",
                weight_slab.logical_name, weight_slab.orig_shape
            )
        })? as u32;
    let is_fp32_out = out_dtype == NextGenDtype::Fp32;
    let (moe_pass_shader, pass_act_dtype, scale_opt, cold_shader_opt, use_layout_e) =
        match weight_slab.orig_dtype.as_str() {
            "F8_E4M3" => (
                "moe_fp8_gemm_3d_passthrough_core13",
                NextGenDtype::Bf16,
                weight_slab.column_shift_buf.as_deref().map(BufferBinding::whole),
                Some("epilogue_fp8_kulisch_cold_moe_passthrough_core13"),
                true,
            ),
            "I8" => (
                "moe_int8_gemm_3d_passthrough_core13",
                NextGenDtype::Bf16,
                weight_slab.column_shift_buf.as_deref().map(BufferBinding::whole),
                Some("epilogue_int8_kulisch_cold_moe_passthrough_core13"),
                true,
            ),
            "F16" => (
                "moe_fp16_gemm_3d_passthrough_core13",
                NextGenDtype::Fp16,
                None,
                None,
                false,
            ),
            _ => (
                "moe_bf16_gemm_3d_passthrough_core13",
                NextGenDtype::Bf16,
                None,
                Some("epilogue_bf16_kulisch_cold_moe_passthrough_core13"),
                false,
            ),
        };
    let lease_opt = cold_shader_opt.map(|_| scratch.lease_kulisch_lane(lane_index));
    let layout_kind = if use_layout_e {
        NextGenLayoutKind::LayoutE
    } else {
        NextGenLayoutKind::LayoutB
    };
    let pipe = ctx.load_pipeline(
        moe_pass_shader,
        layout_kind,
        Some(clamp_wg_override(ctx, 256)),
    )?;
    let mut push_constants = MatrixPushConstants::default();
    push_constants.m = orig_m;
    push_constants.n = n_assignments;
    push_constants.k = orig_k;
    push_constants.num_blk64 = orig_k.div_ceil(64);
    push_constants.num_m_tiles = orig_m.div_ceil(16);
    push_constants.aux_word_offset = aux_word_offset;
    push_constants.out_row_stride_u32 = if is_fp32_out { orig_m } else { orig_m.div_ceil(2) };
    push_constants.flags = out_dtype.as_u32()
        | (pass_act_dtype.as_u32() << 4)
        | if scale_opt.is_some() {
            PC_FLAG_HAS_ROW_SCALE
        } else {
            0
        }
        | PC_FLAG_IS_MOE_3D
        | lease_opt.map_or(0, |lease| {
            lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1)
        });
    let weight_binding = BufferBinding::whole(&weight_slab.weight_buf1);
    let scale_binding = scale_opt.unwrap_or_else(|| ctx.dummy_binding());
    if use_layout_e {
        let kulisch_binding =
            lease_opt.map_or_else(|| ctx.dummy_binding(), |lease| lease.producer_binding);
        let bindings = [
            weight_binding,
            scale_binding,
            input_binding,
            ctx.dummy_binding(),
            out_binding,
            aux_routing_binding,
            kulisch_binding,
        ];
        rec.dispatch(
            &pipe,
            &bindings,
            &push_constants,
            push_constants.num_m_tiles,
            1,
            n_assignments,
        )?;
    } else {
        let binding_slot_1 =
            lease_opt.map_or(scale_binding, |lease| lease.producer_binding);
        let bindings = [
            weight_binding,
            binding_slot_1,
            input_binding,
            ctx.dummy_binding(),
            out_binding,
            aux_routing_binding,
        ];
        rec.dispatch(
            &pipe,
            &bindings,
            &push_constants,
            push_constants.num_m_tiles,
            1,
            n_assignments,
        )?;
    }
    Ok(match (cold_shader_opt, lease_opt) {
        (Some(cold_shader), Some(lease)) => Some(PendingPassthroughMoeCold {
            cold_shader,
            layout_kind,
            use_layout_e,
            weight_binding,
            scale_binding,
            input_binding,
            out_binding,
            aux_routing_binding,
            push_constants,
            lease,
        }),
        _ => None,
    })
}

/// Record one deferred cold-Kulisch indirect dispatch for a `Passthrough` 3D MoE slab.
pub(super) fn record_moe_3d_passthrough_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending: &PendingPassthroughMoeCold,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        pending.cold_shader,
        pending.layout_kind,
        Some(clamp_wg_override(ctx, 64)),
    )?;
    if pending.use_layout_e {
        let cold_bindings = [
            pending.weight_binding,
            pending.scale_binding,
            pending.input_binding,
            ctx.dummy_binding(),
            pending.out_binding,
            pending.aux_routing_binding,
            pending.lease.worklist_binding,
        ];
        rec.dispatch_indirect(
            &cold_pipe,
            &cold_bindings,
            &pending.push_constants,
            pending.lease.indirect_buffer,
            pending.lease.indirect_offset,
        )
    } else {
        let cold_bindings = [
            pending.weight_binding,
            pending.lease.worklist_binding,
            pending.input_binding,
            ctx.dummy_binding(),
            pending.out_binding,
            pending.aux_routing_binding,
        ];
        rec.dispatch_indirect(
            &cold_pipe,
            &cold_bindings,
            &pending.push_constants,
            pending.lease.indirect_buffer,
            pending.lease.indirect_offset,
        )
    }
}
