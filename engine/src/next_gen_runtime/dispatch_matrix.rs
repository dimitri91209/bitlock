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
    record_moe_combine_sticky_i64_typed, record_moe_pack_routes_bf16,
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
    record_moe_3d_stage_a_prefetch_no_barrier, record_stage_a_bf16, MatrixDispatchScratch,
    StageACacheKey, VerifyStageFilter, BF16_KARATSUBA_CROSSOVER_N, STAGE_A_B0_STRIDE_WORDS,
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
/// (`moe_group_routes_bf16` + `moe_gemm_3d_bf16_coop`) per `§4.3.1 L154`.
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
    // Only batch when multiple tokens share experts (`gate`/`up`: `n_input_tokens > 1 && n_input_tokens < n_assignments`,
    // `down`: `n_assignments >= 16` so `N = 1` `top_k = 8` stays on fast `moe_gemm_3d_bf16` GEMV!).
    let is_batched = n_input_tokens > 1 && (n_input_tokens < n_assignments || n_assignments >= 16);
    if !is_batched
        || !ctx_has_coop_mat(ctx)
        || !ctx_has_int_dot(ctx)
        || ctx.base_spec.cm_m != 16
        || ctx.base_spec.cm_n != 16
        || ctx.base_spec.cm_k < 16
    {
        return false;
    }
    if b1.num_experts == 0 {
        return false;
    }
    let is_supported_fmt = weight_slab.format_id == FormatId::Bf16Swar4Lane12OctDirect
        || (weight_slab.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0);
    if !is_supported_fmt {
        return false;
    }
    let req_bytes = required_moe_route_words(b1.num_experts, n_assignments, 4).saturating_mul(4);
    req_bytes <= scratch.moe_grouped_routes_buf.byte_len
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
        let m = weight_slab
            .orig_shape
            .get(1)
            .copied()
            .ok_or_else(|| {
                format!(
                    "passthrough 3D MoE slab {} must have shape [E, M, K], got {:?}",
                    weight_slab.logical_name, weight_slab.orig_shape
                )
            })? as u32;
        let k = weight_slab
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
        let (moe_pass_shader, pass_act_dtype, scale_binding) =
            match weight_slab.orig_dtype.as_str() {
                "F8_E4M3" => (
                    "moe_gemm_3d_fp8_passthrough",
                    NextGenDtype::Bf16,
                    weight_slab.column_shift_buf.as_deref().map(BufferBinding::whole),
                ),
                "I8" => (
                    "moe_gemm_3d_int8_passthrough",
                    NextGenDtype::Bf16,
                    weight_slab.column_shift_buf.as_deref().map(BufferBinding::whole),
                ),
                "F16" => ("moe_gemm_3d_fp16_passthrough", NextGenDtype::Fp16, None),
                _ => ("moe_gemm_3d_bf16_passthrough", NextGenDtype::Bf16, None),
            };
        let pipe = ctx.load_pipeline(
            moe_pass_shader,
            NextGenLayoutKind::LayoutB,
            Some(clamp_wg_override(ctx, 256)),
        )?;
        let mut pc = MatrixPushConstants::default();
        pc.m = m;
        pc.n = n_assignments;
        pc.k = k;
        pc.num_blk64 = k.div_ceil(64);
        pc.num_m_tiles = m.div_ceil(16);
        pc.aux_word_offset = aux_word_offset;
        pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
        pc.flags = out_dtype.as_u32()
            | (pass_act_dtype.as_u32() << 4)
            | if scale_binding.is_some() { PC_FLAG_HAS_ROW_SCALE } else { 0 }
            | PC_FLAG_IS_MOE_3D;
        let bindings = [
            BufferBinding::whole(&weight_slab.weight_buf1),
            scale_binding.unwrap_or_else(|| ctx.dummy_binding()),
            input_bf16,
            ctx.dummy_binding(),
            out_bf16,
            aux_routing_buf,
        ];
        rec.dispatch(&pipe, &bindings, &pc, pc.num_m_tiles, 1, n_assignments)?;
        if emit_trailing_barrier {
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

    // Batched `N > 1` 3D MoE `CoopMat` (`§4.3.1 L154`): expert-group tokens via `moe_group_routes_bf16`
    // and dispatch `moe_gemm_3d_bf16_coop` (`1x` expert weight read per <= 16 tokens!).
    let coop_max_groups = if let Some(mg) = pre_grouped_max_groups {
        Some(mg)
    } else if can_use_batched_moe_coop(ctx, scratch, weight_slab, b1, n_input_tokens, n_assignments) {
        Some(record_moe_group_routes_bf16(
            ctx,
            rec,
            scratch,
            aux_routing_buf,
            aux_word_offset,
            b1.num_experts,
            n_assignments,
        )?)
    } else {
        None
    };
    if let Some(max_groups) = coop_max_groups {
        pc.num_experts_or_survivors = max_groups;
        pc.aux_word_offset = 0;
        let pipe = ctx.load_pipeline("moe_gemm_3d_bf16_coop", NextGenLayoutKind::LayoutB, Some(128))?;
        let bindings = [
            BufferBinding::whole(&weight_slab.weight_buf1),
            ctx.dummy_binding(),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            out_bf16,
            BufferBinding::whole(&scratch.moe_grouped_routes_buf),
        ];
        let gx = b1.orig_m.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, gx, 1, max_groups)?;
        if emit_trailing_barrier {
            rec.compute_barrier();
        }
        return Ok(());
    }

    // Single-token `N = 1` 3D MoE dispatch: Format 4 (`gemv_bf16_format4_swar`),
    // Format 2 (`moe_gemm_3d_bf16`) on Wave32 (`WG=256` when `num_blk64 >= 8`), or subgroup-agnostic fallback.
    let moe_wg = clamp_wg_override(ctx, if b1.orig_k.div_ceil(64) >= 16 { 256 } else { 128 });
    let has_int_dot = ctx_has_int_dot(ctx);
    let use_fast_moe_fmt4 = has_int_dot
        && ctx.base_spec.subgroup_size == 32
        && weight_slab.format_id == FormatId::Bf16Swar4Lane12OctDirect;
    let use_fast_moe_6p4 = has_int_dot
        && ctx.base_spec.subgroup_size == 32
        && weight_slab.format_id == FormatId::Bf16ChainedPopcount12OctDirect
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0;
    let (shader, wg_override) = if use_fast_moe_fmt4 {
        ("gemv_bf16_format4_swar", Some(moe_wg))
    } else if use_fast_moe_6p4 {
        ("moe_gemm_3d_bf16", Some(moe_wg))
    } else {
        ("gemv_bf16_full", None)
    };
    let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_override)?;
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        ctx.dummy_binding(),
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        out_bf16,
        aux_routing_buf,
    ];
    // Grid: (num_m_tiles, split_k_slices=1, num_assignments).
    let gx = b1.orig_m.div_ceil(16);
    rec.dispatch(&pipe, &bindings, &pc, gx, 1, n_assignments)?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}
