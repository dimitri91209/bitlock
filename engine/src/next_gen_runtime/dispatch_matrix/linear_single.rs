// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single-matrix linear projection dispatchers (`record_linear_with_dtype`,
//! `record_linear_bf16`, `record_linear_bf16_impl`) covering all quantized formats and
//! pure-integer Passthrough (`0 OpTypeFloat`)
//! (`engine/src/next_gen_runtime/dispatch_matrix/linear_single.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix` (re-exported flat) and `linear_siblings`.
//! Calls: `super::{planning, stage_a}`, `crate::next_gen_runtime::{abi, buffer_arena,
//!        fp8_seven_octave, gptq_int4_split_three_bit_core, int8_split_draft,
//!        nvfp4_e2m1_delta4_scales, seven_octave_split_draft_fp32, splitk_planner,
//!        subtractive_seven_octave, vulkan_context}`.

use super::planning::{
    clamp_wg_override, ctx_has_coop_mat, ctx_has_int_dot, sibling_uses_bfp16_coop,
};
use super::stage_a::{
    record_stage_a_bf16_with_options_and_barrier, resolve_effective_group_k_blocks,
    MatrixDispatchScratch, VerifyStageFilter,
};
use crate::backends::vulkan::loader::VK_WHOLE_SIZE;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, ACT_LAYOUT_MODE_STANDARD_A0_A1,
    PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS, PC_FLAG_HAS_ROW_SCALE,
    PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_SPLIT_K_PASS1, WORD_OFFSET_ABSENT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::splitk_planner::{SplitKPlan, SPLITK_TILE_STREAM_R_WG};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_coop_eligible,
    is_subtractive_seven_octave_draft_eligible, is_subtractive_seven_octave_verify_eligible,
    plan_subtractive_seven_octave_split_k, plan_subtractive_seven_octave_tier_bc_split_k,
    record_subtractive_seven_octave_draft_gemv,
    record_subtractive_seven_octave_epilogue_with_cold,
    record_subtractive_seven_octave_nonfinite_fixup,
    record_subtractive_seven_octave_verify_jobs, select_subtractive_verify_act_layout_mode,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
    validate_subtractive_seven_octave_capabilities, SubtractiveVerifyJob,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Select the pure-integer BF16 passthrough GEMV shader for the active hardware tier:
/// Tier B (`OpSDot`) when `VK_KHR_shader_integer_dot_product` is enabled, otherwise
/// Tier C (`Core-1.3` SWAR integer ALU).
///
/// Used by: `record_linear_bf16_impl` and `record_passthrough_linear_producer`.
fn select_bf16_passthrough_gemv_shader(ctx: &NextGenVulkanContext) -> &'static str {
    if ctx_has_int_dot(ctx) {
        "gemv_bf16_passthrough_sdot"
    } else {
        "gemv_bf16_passthrough_core13"
    }
}

/// Record a `BF16` or `FP16` matrix multiply (`Y = X @ W^T + bias`) covering Passthrough,
/// Mode-A Draft, Mode-B Direct GEMV, and `CoopMat` (`Bf16SubtractiveSevenOctave` /
/// `Fp16SubtractiveFourOctave` / legacy formats).
#[allow(clippy::too_many_arguments)]
pub fn record_linear_with_dtype(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<BufferBinding>,
    out_buf: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if weight.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft {
        if act_dtype != NextGenDtype::Bf16 {
            return Err(format!(
                "FormatId::Fp8E4M3SevenOctaveSplitDraft requires BF16 activations (got {:?})",
                act_dtype
            ));
        }
        let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
            weight.orig_shape[0] as u32
        } else {
            weight.orig_shape[0].div_ceil(2) as u32
        };
        let bias_arg = bias.map(|b| (b, 0u32));
        return if is_mode_a_draft {
            crate::next_gen_runtime::fp8_seven_octave::record_fp8_seven_octave_draft_n1(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias_arg,
                out_buf,
                n,
                0,
                out_stride_u32,
                out_dtype,
            )
        } else {
            crate::next_gen_runtime::fp8_seven_octave::record_fp8_seven_octave_verify(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias_arg,
                out_buf,
                n,
                0,
                out_stride_u32,
                out_dtype,
            )
        };
    }
    if weight.format_id == FormatId::Nvfp4E2M1Delta4Scales {
        if act_dtype != NextGenDtype::Bf16 {
            return Err(format!(
                "FormatId::Nvfp4E2M1Delta4Scales requires BF16 activations (got {:?})",
                act_dtype
            ));
        }
        let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
            weight.orig_shape[0] as u32
        } else {
            weight.orig_shape[0].div_ceil(2) as u32
        };
        let bias_arg = bias.map(|b| (b, 0u32));
        return if is_mode_a_draft {
            crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_draft_n1(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias_arg,
                out_buf,
                n,
                0,
                out_stride_u32,
                out_dtype,
            )
        } else {
            crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_verify(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias_arg,
                out_buf,
                n,
                0,
                out_stride_u32,
                out_dtype,
                VerifyStageFilter::All,
            )
        };
    }
    if weight.format_id == FormatId::GptqInt4SplitThreeBitCore {
        return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_linear(
            ctx,
            rec,
            weight,
            input_act,
            out_buf,
            scratch,
            n,
            act_dtype,
            out_dtype,
            0,
            is_mode_a_draft,
        );
    }
    record_linear_bf16_impl(
        ctx,
        rec,
        scratch,
        weight,
        input_act,
        bias,
        out_buf,
        n,
        is_mode_a_draft,
        act_dtype,
        out_dtype,
        false,
        true,
        true,
    )
}

/// Record a `BF16` matrix multiply (`Y = X @ W^T + bias`) covering Passthrough, Mode-A Draft,
/// Mode-B Direct GEMV (`Split-K` when `N <= 4`), and `CoopMat` (`4`-pass BFP16 vs `3`-pass Karatsuba).
#[allow(clippy::too_many_arguments)]
pub fn record_linear_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    bias_bf16: Option<BufferBinding>,
    out_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_linear_with_dtype(
        ctx,
        rec,
        scratch,
        weight,
        input_bf16,
        bias_bf16,
        out_bf16,
        n,
        is_mode_a_draft,
        NextGenDtype::Bf16,
        out_dtype,
    )
}


#[allow(clippy::too_many_arguments)]
pub(super) fn record_linear_bf16_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    bias_bf16: Option<BufferBinding>,
    out_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    force_no_splitk: bool,
    emit_trailing_barrier: bool,
    reset_nonfinite_indirect: bool,
) -> Result<(), String> {
    validate_subtractive_seven_octave_capabilities(ctx, weight, is_mode_a_draft)?;
    if crate::next_gen_runtime::seven_octave_split_draft_fp32::is_fp32_seven_octave_weight(weight) {
        return if is_mode_a_draft {
            crate::next_gen_runtime::seven_octave_split_draft_fp32::record_fp32_seven_octave_draft(
                ctx,
                rec,
                weight,
                input_bf16,
                bias_bf16,
                out_bf16,
                n,
                out_dtype,
            )
        } else {
            crate::next_gen_runtime::seven_octave_split_draft_fp32::record_fp32_seven_octave_verify(
                ctx,
                rec,
                weight,
                input_bf16,
                bias_bf16,
                out_bf16,
                n,
                out_dtype,
            )
        };
    }
    if crate::next_gen_runtime::seven_octave_split_draft_fp32::is_fp32_passthrough_weight(weight) {
        return crate::next_gen_runtime::seven_octave_split_draft_fp32::record_fp32_passthrough(
            ctx,
            rec,
            scratch,
            weight,
            input_bf16,
            bias_bf16,
            out_bf16,
            n,
            out_dtype,
        );
    }
    if crate::next_gen_runtime::int8_split_draft::is_int8_split_draft_weight(weight) {
        let orig_m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
        let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
            orig_m
        } else {
            orig_m.div_ceil(2)
        };
        let bias_opt = bias_bf16.map(|b| (b, 0u32));
        return if is_mode_a_draft {
            crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_n1(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                bias_opt,
                out_bf16,
                n,
                0,
                out_stride_u32,
                out_dtype,
            )
        } else {
            crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_verify(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                bias_opt,
                out_bf16,
                n,
                0,
                out_stride_u32,
                out_dtype,
                VerifyStageFilter::All,
            )
        };
    }
    let eff_act_dtype = if weight.format_id == FormatId::Fp16SubtractiveFourOctave
        || weight.orig_dtype == "F16"
    {
        NextGenDtype::Fp16
    } else {
        act_dtype
    };
    if weight.format_id == FormatId::Passthrough {
        if crate::next_gen_runtime::gptq_int4_split_three_bit_core::is_gptq_passthrough_weight(weight) {
            return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_passthrough(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                out_bf16,
                n,
                eff_act_dtype,
                out_dtype,
            );
        }
        if crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::is_nvfp4_passthrough_weight(weight) {
            return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_passthrough(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                bias_bf16,
                out_bf16,
                n,
                eff_act_dtype,
                out_dtype,
            );
        }
        let m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
        let k: u32 = if weight.orig_shape.len() >= 2 {
            weight.orig_shape[1..].iter().product::<usize>() as u32
        } else {
            0
        };
        let num_blk64 = k.div_ceil(64);
        let num_m_tiles = m.div_ceil(16);
        let is_fp32_out = out_dtype == NextGenDtype::Fp32;
        let allow_passthrough_splitk = !force_no_splitk
            && !matches!(weight.orig_dtype.as_str(), "F8_E4M3" | "F8_E5M2" | "I8" | "U8")
            && (n <= 4
                || (n <= 16
                    && num_m_tiles.saturating_mul(n)
                        < ctx.estimated_compute_units().saturating_mul(2)
                    && (m as usize)
                        .saturating_mul(n as usize)
                        .saturating_mul(16)
                        .saturating_mul(16)
                        <= scratch.splitk_partials_buf.byte_len));
        if !allow_passthrough_splitk {
            if let Some(pending_cold) = record_passthrough_linear_producer(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                bias_bf16,
                out_bf16,
                n,
                eff_act_dtype,
                out_dtype,
                0,
            )? {
                super::record_batched_kulisch_indirects(
                    rec,
                    &[pending_cold],
                    emit_trailing_barrier,
                    |rec, pending| record_passthrough_linear_cold_indirect(ctx, rec, pending),
                )?;
            } else if emit_trailing_barrier {
                rec.compute_barrier();
            }
            return Ok(());
        }
        let is_fp16_pass = eff_act_dtype == NextGenDtype::Fp16;
        if allow_passthrough_splitk || !ctx_has_coop_mat(ctx) {
            let splitk = SplitKPlan::plan(
                m,
                n,
                k,
                SPLITK_TILE_STREAM_R_WG,
                ctx.estimated_compute_units(),
                false,
            );
            let pass_gemv_shader = if is_fp16_pass {
                "gemv_fp16_passthrough_core13"
            } else {
                select_bf16_passthrough_gemv_shader(ctx)
            };
            let pipe = ctx.load_pipeline(
                pass_gemv_shader,
                NextGenLayoutKind::LayoutB,
                Some(clamp_wg_override(ctx, 256)),
            )?;
            let use_kulisch_cold = !is_fp16_pass && !splitk.is_active();
            // Speculative draft_n1 (`is_mode_a_draft == true`, e.g. OLMoE router [64, 2048]) is
            // strictly verified by exact `N > 1` Verify (`is_mode_a_draft == false`); skipping the
            // Split-K cold indirect wave during draft eliminates 112 CP pipeline drains per burst.
            let use_splitk_kulisch_cold =
                !is_fp16_pass && splitk.is_active() && !is_mode_a_draft;
            let lease = if use_kulisch_cold || use_splitk_kulisch_cold {
                Some(scratch.lease_kulisch_lane(0))
            } else {
                None
            };
            let mut pc = MatrixPushConstants::default();
            pc.m = m;
            pc.n = n;
            pc.k = k;
            pc.num_blk64 = num_blk64;
            pc.num_m_tiles = num_m_tiles;
            pc.split_k_slices = splitk.slices;
            pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
            pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
            pc.flags = out_dtype.as_u32()
                | (eff_act_dtype.as_u32() << 4)
                | if bias_bf16.is_some() { PC_FLAG_HAS_BIAS } else { 0 }
                | if splitk.is_active() { PC_FLAG_IS_SPLIT_K_PASS1 } else { 0 }
                | lease.map_or(0, |l| {
                    l.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1)
                });
            let out_or_partials = if splitk.is_active() {
                BufferBinding::whole(&scratch.splitk_partials_buf)
            } else {
                out_bf16
            };
            let kulisch_binding = lease.map_or_else(|| ctx.dummy_binding(), |l| l.producer_binding);
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                ctx.dummy_binding(),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_or_partials,
                kulisch_binding,
            ];
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, splitk.slices, n)?;
            if use_kulisch_cold {
                let lease = lease.expect("BF16 non-splitk passthrough must lease lane 0");
                rec.compute_to_indirect_barrier();
                let cold_pipe = ctx.load_pipeline(
                    "epilogue_bf16_kulisch_cold_passthrough_core13",
                    NextGenLayoutKind::LayoutB,
                    Some(clamp_wg_override(ctx, 64)),
                )?;
                let cold_bindings = [
                    BufferBinding::whole(&weight.weight_buf1),
                    lease.worklist_binding,
                    input_bf16,
                    bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                    out_bf16,
                    ctx.dummy_binding(),
                ];
                rec.dispatch_indirect(
                    &cold_pipe,
                    &cold_bindings,
                    &pc,
                    lease.indirect_buffer,
                    lease.indirect_offset,
                )?;
                if emit_trailing_barrier {
                    rec.compute_and_indirect_read_to_compute_barrier();
                }
            } else if splitk.is_active() {
                rec.compute_barrier();
                let lx = ctx.base_spec.local_size_x.max(64);
                let items = if is_fp32_out { m } else { m.div_ceil(2) };
                if is_fp16_pass {
                    let red_pipe = ctx.load_pipeline(
                        "epilogue_fp16_fixed128_splitk_rne_core13",
                        NextGenLayoutKind::LayoutC,
                        None,
                    )?;
                    let red_bindings = [
                        BufferBinding::whole(&scratch.splitk_partials_buf),
                        bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                        out_bf16,
                    ];
                    rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
                    if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                } else if !use_splitk_kulisch_cold {
                    let red_pipe = ctx.load_pipeline(
                        "epilogue_bf16_splitk_reduce_sticky_i64_core13",
                        NextGenLayoutKind::LayoutC,
                        None,
                    )?;
                    let red_bindings = [
                        BufferBinding::whole(&scratch.splitk_partials_buf),
                        bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                        out_bf16,
                    ];
                    rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
                    if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                } else {
                    let lease = lease.expect("BF16 splitk passthrough must lease lane 0");
                    let red_pipe = ctx.load_pipeline(
                        "epilogue_bf16_splitk_reduce_sticky_i64_kulisch_core13",
                        NextGenLayoutKind::LayoutA,
                        None,
                    )?;
                    let red_bindings = [
                        BufferBinding::whole(&scratch.splitk_partials_buf),
                        bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                        out_bf16,
                        lease.producer_binding,
                    ];
                    rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
                    rec.compute_to_indirect_barrier();
                    let cold_pipe = ctx.load_pipeline(
                        "epilogue_bf16_kulisch_cold_passthrough_core13",
                        NextGenLayoutKind::LayoutB,
                        Some(clamp_wg_override(ctx, 64)),
                    )?;
                    let cold_bindings = [
                        BufferBinding::whole(&weight.weight_buf1),
                        lease.worklist_binding,
                        input_bf16,
                        bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                        out_bf16,
                        ctx.dummy_binding(),
                    ];
                    rec.dispatch_indirect(
                        &cold_pipe,
                        &cold_bindings,
                        &pc,
                        lease.indirect_buffer,
                        lease.indirect_offset,
                    )?;
                    if emit_trailing_barrier {
                        rec.compute_and_indirect_read_to_compute_barrier();
                    }
                }
            } else if emit_trailing_barrier {
                rec.compute_barrier();
            }
        }
        return Ok(());
    }

    let b1 = weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for {}", weight.logical_name))?;
    let shift_binding = weight.column_shift_buf.as_deref().map(BufferBinding::whole);

    // Batched Verify (`N >= 2`) runs on CoopMat when `NEXTGEN_STORAGE_FLAG_COOP_MAT != 0`, and falls
    // back cleanly to multi-token GEMV (`gl_WorkGroupID.z = 0..N`) on Core-1.3 devices without CoopMat.
    let use_bfp16_coop = sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft);
    let use_subtractive_verify =
        use_bfp16_coop && is_subtractive_seven_octave_verify_eligible(ctx, weight);
    let use_subtractive_coop =
        use_subtractive_verify && is_subtractive_seven_octave_coop_eligible(ctx, weight);
    let standalone_group_k_blocks = if use_subtractive_verify {
        resolve_effective_group_k_blocks(b1.group_k_blocks(), b1.orig_k.div_ceil(64).max(1))
    } else {
        1
    };
    let stage_a_karatsuba = use_subtractive_verify;
    let stage_a_act_layout_mode = if use_subtractive_verify {
        select_subtractive_verify_act_layout_mode(ctx, weight, n)
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    };

    // 1. Stage A (skipped when inline raw-FP16 Draft mode is active; FormatId 10 BF16 Draft uses
    //    dedicated 0-barrier 68 B/blk64 `stage_a_bf16_activation_preslice_draft_core13`).
    let is_draft_gemv_path = is_mode_a_draft
        && !use_bfp16_coop
        && is_subtractive_seven_octave_draft_eligible(ctx, weight, is_mode_a_draft);
    let use_inline_raw_fp16_draft = is_draft_gemv_path
        && n == 1
        && crate::next_gen_runtime::subtractive_seven_octave::draft_dispatch::can_use_inline_raw_fp16_draft(
            ctx,
            weight,
            eff_act_dtype,
        );
    let use_compact_bf16_draft = is_draft_gemv_path
        && crate::next_gen_runtime::subtractive_seven_octave::draft_dispatch::use_compact_bf16_draft_stage_a(
            ctx,
            weight,
            eff_act_dtype,
        );
    let (act_b1_off, act_xt_off) = if use_inline_raw_fp16_draft {
        (0u32, 0u32)
    } else if use_compact_bf16_draft {
        crate::next_gen_runtime::subtractive_seven_octave::draft_dispatch::record_bf16_draft_stage_a_cached(
            ctx,
            rec,
            scratch,
            input_bf16,
            shift_binding,
            n,
            b1.orig_k,
            true,
        )?
    } else {
        record_stage_a_bf16_with_options_and_barrier(
            ctx,
            rec,
            scratch,
            input_bf16,
            shift_binding,
            n,
            b1.orig_k,
            false,
            stage_a_karatsuba,
            use_subtractive_verify,
            stage_a_act_layout_mode,
            standalone_group_k_blocks,
            true,
            eff_act_dtype,
        )?
    };
    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        weight.buf2_header.as_ref(),
        n,
        eff_act_dtype,
        out_dtype,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    if bias_bf16.is_some() {
        pc.flags |= PC_FLAG_HAS_BIAS;
        pc.bias_word_offset = 0;
    }
    if is_mode_a_draft {
        pc.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    }

    let w2_binding = if is_mode_a_draft {
        ctx.dummy_binding()
    } else {
        weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding())
    };

    // 2. Dispatch GEMV (+ optional Split-K) for N == 1, Mode-A Draft, or non-CoopMat fallback;
    //    else SubtractiveSevenOctave / SubtractiveFourOctave Verify.
    if !use_bfp16_coop {
        let splitk = if force_no_splitk || n > 4 {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        } else {
            // On RDNA 4 (64 CUs × 2 SIMDs × 16 Wave32s = 2,048 max waves = 256 WGs @ WG=256),
            // `FormatId 10` Mode-A Draft with `grid_m >= 4 * num_cus` (e.g. Qwen3-8B `o_proj`/`down_proj`
            // `M = 4096`, `grid_m = 256`) or short-K large-M (`M >= 1024, K <= 2048`) already saturates
            // all CUs in 1 direct pass (`slices = 1`, `0` Split-K partials/reduce/barrier!).
            let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
            let k_blk64 = b1.orig_k.div_ceil(64);
            let grid_m = b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1);
            let num_cus = ctx.estimated_compute_units();
            if is_subtractive_seven_octave_draft_eligible(ctx, weight, is_mode_a_draft)
                && n == 1
                && ((b1.orig_m >= 1024 && k_blk64 <= 32)
                    || (b1.orig_m <= 256 && k_blk64 <= 32)
                    || grid_m >= num_cus.saturating_mul(2))
            {
                SplitKPlan {
                    slices: 1,
                    tiles_per_slice: k_blk64.max(1),
                    grid_m,
                    scratch_bytes: 0,
                }
            } else {
                let splitk_cus = if n == 1 && k_blk64 >= 64 && b1.orig_m >= 4096 {
                    if k_blk64 <= 64 {
                        ctx.estimated_compute_units().saturating_mul(2)
                    } else {
                        ctx.estimated_compute_units().saturating_mul(4)
                    }
                } else if n == 1 && k_blk64 >= 64 && b1.orig_m <= 1024 {
                    ctx.estimated_compute_units().saturating_mul(2)
                } else {
                    ctx.estimated_compute_units()
                };
                let cand = SplitKPlan::plan(
                    b1.orig_m,
                    n,
                    b1.orig_k,
                    SPLITK_TILE_STREAM_R_WG,
                    splitk_cus,
                    false,
                );
                if cand.scratch_bytes <= max_splitk_bytes {
                    cand
                } else {
                    SplitKPlan::plan(
                        b1.orig_m,
                        n,
                        b1.orig_k,
                        SPLITK_TILE_STREAM_R_WG,
                        ctx.estimated_compute_units(),
                        false,
                    )
                }
            }
        };
        pc.split_k_slices = splitk.slices;
        pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
        if splitk.is_active() {
            pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }

        let out_or_partials = if splitk.is_active() {
            BufferBinding::whole(&scratch.splitk_partials_buf)
        } else {
            out_bf16
        };
        if is_subtractive_seven_octave_draft_eligible(ctx, weight, is_mode_a_draft) {
            let draft_act_binding = if use_inline_raw_fp16_draft {
                pc.flags |= crate::next_gen_runtime::abi::ACT_LAYOUT_MODE_RAW_FP16_DRAFT
                    << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                input_bf16
            } else {
                BufferBinding::whole(&scratch.sliced_act_buf)
            };
            record_subtractive_seven_octave_draft_gemv(
                ctx,
                rec,
                weight,
                b1,
                draft_act_binding,
                bias_bf16,
                out_or_partials,
                &pc,
                splitk.grid_m,
                n,
            )?;
        } else {
            let has_int_dot = ctx_has_int_dot(ctx);
            let use_fast_8p2_o1 = has_int_dot
                && is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0;
            let wg_8sg = clamp_wg_override(ctx, if splitk.tiles_per_slice >= 16 { 256 } else { 128 });
            let (shader, wg_override) = if is_mode_a_draft {
                if use_fast_8p2_o1 {
                    ("lmhead_bf16_funnel_pass1_draft_sdot", Some(wg_8sg))
                } else {
                    ("lmhead_bf16_funnel_pass1_draft_core13", None)
                }
            } else {
                return Err(format!(
                    "record_linear_bf16_impl: unsupported non-draft GEMV format {:?}",
                    weight.format_id
                ));
            };
            let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_override)?;
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_or_partials,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, splitk.grid_m, splitk.slices, n)?;
        }
        if splitk.is_active() {
            rec.compute_barrier();
            let lease = scratch.lease_kulisch_lane(0);
            let mut red_pc = pc;
            red_pc.flags &= !crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1;
            red_pc.flags |= lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
            let red_pipe = ctx.load_pipeline(
                "epilogue_bf16_splitk_reduce_sticky_i64_kulisch_core13",
                NextGenLayoutKind::LayoutA,
                None,
            )?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
                lease.producer_binding,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &red_pc, items.div_ceil(lx), n, 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
    } else {
        let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
        if use_subtractive_verify {
            let subtractive_coop_wg = subtractive_coop_wg_size(ctx);
            let subtractive_subgroups_per_wg =
                subtractive_coop_active_subgroups(ctx, subtractive_coop_wg);
            let subtractive_deep_wg = if b1.is_fp16_subtractive_four_octave() {
                subtractive_coop_wg
            } else {
                clamp_subtractive_wg_size(ctx, 128).min(subtractive_coop_wg)
            };
            let subtractive_deep_subgroups_per_wg =
                subtractive_coop_active_subgroups(ctx, subtractive_deep_wg);
            let deep_wg_rows = 16u32.saturating_mul(subtractive_deep_subgroups_per_wg);
            let wg_rows = if use_subtractive_coop {
                subtractive_coop_rows_per_wg(ctx, subtractive_coop_wg)
            } else {
                16
            };
            let standalone_workgroups_x = b1.orig_m.div_ceil(wg_rows).max(1);
            let standalone_deep_workgroups_x = b1.orig_m.div_ceil(deep_wg_rows).max(1);
            let weight_has_deep_bands = b1.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let needs_separate_deep_pass = use_subtractive_coop && weight_has_deep_bands;
            let partials_binding = BufferBinding::whole(&scratch.splitk_partials_buf);
            let act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
            let splitk_plan = if use_subtractive_coop {
                plan_subtractive_seven_octave_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subtractive_subgroups_per_wg,
                    subtractive_deep_subgroups_per_wg,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_deep_workgroups_x,
                    standalone_group_k_blocks,
                    needs_separate_deep_pass,
                    max_splitk_bytes,
                )
            } else {
                plan_subtractive_seven_octave_tier_bc_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            };
            if let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, _)) =
                splitk_plan
            {
                pc.split_k_slices = total_slices;
                pc.split_k_tiles_per_slice = tiles_per_slice;
                let mut sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                    &pc,
                    b1,
                    weight.buf2_header.as_ref(),
                );
                sub_pc.group_k_blocks = standalone_group_k_blocks;
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All
                        | VerifyStageFilter::Pass1GemmOnly
                        | VerifyStageFilter::Pass1APrimaryOnly
                        | VerifyStageFilter::Pass1BDeepOnly
                ) {
                    let job = SubtractiveVerifyJob {
                        weight,
                        act_binding,
                        act_meta_binding: scratch.nonfinite_indirect_slot_binding(0),
                        partials_binding,
                        base_push_constants: sub_pc,
                        primary_slices,
                        deep_slices,
                        total_slices,
                        tiles_per_slice,
                        group_k_blocks: standalone_group_k_blocks,
                        act_layout_mode: stage_a_act_layout_mode,
                        grid_x: standalone_workgroups_x,
                        use_coop: use_subtractive_coop,
                    };
                    record_subtractive_seven_octave_verify_jobs(
                        ctx,
                        rec,
                        scratch,
                        &[job],
                        n,
                        subtractive_coop_wg,
                    )?;
                    rec.compute_barrier();
                }
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    let mut epi_sub_pc = sub_pc;
                    epi_sub_pc.flags |=
                        (stage_a_act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                    if scratch.verify_stage_filter == VerifyStageFilter::All {
                        let pending_cold = crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_epilogue_producer(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            act_binding,
                            bias_bf16,
                            out_bf16,
                            partials_binding,
                            &epi_sub_pc,
                            n,
                            out_dtype,
                            0,
                        )?;
                        let weight_is_finite = !b1.has_nonfinite_exceptions();
                        rec.compute_to_indirect_barrier();
                        if let Some(ref pending) = pending_cold {
                            crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_cold_indirect(
                                ctx, rec, pending,
                            )?;
                            if !weight_is_finite {
                                rec.compute_and_indirect_read_to_compute_barrier();
                            }
                        }
                        record_subtractive_seven_octave_nonfinite_fixup(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            input_bf16,
                            act_binding,
                            out_bf16,
                            &sub_pc,
                            0,
                            u32::from(reset_nonfinite_indirect),
                        )?;
                        if reset_nonfinite_indirect {
                            scratch.clear_stage_a_cache();
                        }
                        if emit_trailing_barrier {
                            rec.compute_and_indirect_read_to_compute_barrier();
                        }
                    } else {
                        record_subtractive_seven_octave_epilogue_with_cold(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            act_binding,
                            bias_bf16,
                            out_bf16,
                            partials_binding,
                            &epi_sub_pc,
                            n,
                            out_dtype,
                        )?;
                        if emit_trailing_barrier {
                            rec.compute_barrier();
                        }
                    }
                }
                return Ok(());
            }

            // 256-row-aligned (`16` row-tiles) output-row-tile chunking fallback when an extreme
            // `M x N` prefill batch exceeds `splitk_partials_buf` (`Stage A` already ran once!).
            let min_slices = 1usize + usize::from(needs_separate_deep_pass);
            let bytes_per_row = min_slices
                .saturating_mul(n as usize)
                .saturating_mul(16)
                .max(1);
            let max_chunk_rows_usize = (max_splitk_bytes / bytes_per_row) & !255usize;
            if max_chunk_rows_usize < 256 {
                return Err(format!(
                    "SubtractiveSevenOctave Verify row-chunked partials ({} rows x {} tokens, min_slices={}) exceed splitk_partials_buf capacity ({} bytes) even for 256 rows",
                    b1.orig_m, n, min_slices, max_splitk_bytes
                ));
            }
            let max_chunk_rows = max_chunk_rows_usize.min(u32::MAX as usize) as u32;
            let num_blk64 = b1.orig_k.div_ceil(64).max(1);
            let num_groups_per_row = num_blk64.div_ceil(standalone_group_k_blocks).max(1);
            let has_non_primary_modes = b1.has_non_primary_modes();
            let mut row_start: u32 = 0;
            while row_start < b1.orig_m {
                let chunk_rows = (b1.orig_m - row_start).min(max_chunk_rows);
                let m_tile_base = row_start / 16;
                let chunk_workgroups_x = chunk_rows.div_ceil(wg_rows).max(1);
                let chunk_deep_workgroups_x = chunk_rows.div_ceil(deep_wg_rows).max(1);
                let chunk_plan = if use_subtractive_coop {
                    plan_subtractive_seven_octave_split_k(
                        chunk_rows,
                        b1.orig_k,
                        n,
                        subtractive_subgroups_per_wg,
                        subtractive_deep_subgroups_per_wg,
                        ctx.estimated_compute_units().max(1),
                        chunk_workgroups_x,
                        chunk_deep_workgroups_x,
                        standalone_group_k_blocks,
                        needs_separate_deep_pass,
                        max_splitk_bytes,
                    )
                } else {
                    plan_subtractive_seven_octave_tier_bc_split_k(
                        chunk_rows,
                        b1.orig_k,
                        n,
                        ctx.estimated_compute_units().max(1),
                        chunk_workgroups_x,
                        standalone_group_k_blocks,
                        max_splitk_bytes,
                    )
                };
                let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, _)) =
                    chunk_plan
                else {
                    return Err(format!(
                        "SubtractiveSevenOctave Verify row-chunk ({}..{} of {} rows x {} tokens) exceeds splitk_partials_buf capacity ({} bytes)",
                        row_start,
                        row_start + chunk_rows,
                        b1.orig_m,
                        n,
                        max_splitk_bytes
                    ));
                };
                let mut chunk_epilogue_pc = pc;
                chunk_epilogue_pc.m = chunk_rows;
                chunk_epilogue_pc.num_m_tiles = chunk_rows.div_ceil(16);
                chunk_epilogue_pc.split_k_slices = total_slices;
                chunk_epilogue_pc.split_k_tiles_per_slice = tiles_per_slice;
                let row_word_offset = if out_dtype == NextGenDtype::Fp32 {
                    row_start
                } else {
                    row_start / 2
                };
                if bias_bf16.is_some() {
                    chunk_epilogue_pc.bias_word_offset = chunk_epilogue_pc
                        .bias_word_offset
                        .saturating_add(row_word_offset);
                }
                let mut chunk_sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                    &chunk_epilogue_pc,
                    b1,
                    weight.buf2_header.as_ref(),
                );
                chunk_sub_pc.group_k_blocks = standalone_group_k_blocks;
                chunk_sub_pc.buf1_tile_off_u32 = chunk_sub_pc
                    .buf1_tile_off_u32
                    .saturating_add(m_tile_base.saturating_mul(num_blk64));
                if chunk_sub_pc.buf2_tile_off_u32 != WORD_OFFSET_ABSENT {
                    chunk_sub_pc.buf2_tile_off_u32 = chunk_sub_pc
                        .buf2_tile_off_u32
                        .saturating_add(m_tile_base.saturating_mul(num_blk64));
                }
                if has_non_primary_modes {
                    debug_assert_eq!(m_tile_base.saturating_mul(num_groups_per_row) % 16, 0);
                    chunk_sub_pc.aux_word_offset = chunk_sub_pc
                        .aux_word_offset
                        .saturating_add(m_tile_base.saturating_mul(num_groups_per_row) / 16);
                }
                if weight_has_deep_bands && chunk_sub_pc.deep_bands_dir_word_off != WORD_OFFSET_ABSENT {
                    chunk_sub_pc.deep_bands_dir_word_off = chunk_sub_pc
                        .deep_bands_dir_word_off
                        .saturating_add(m_tile_base.saturating_mul(2));
                }
                let row_byte_offset = (row_word_offset as u64) * 4;
                let chunk_out_binding = BufferBinding {
                    buffer: out_bf16.buffer,
                    offset: out_bf16.offset.saturating_add(row_byte_offset),
                    range: if out_bf16.range == VK_WHOLE_SIZE {
                        VK_WHOLE_SIZE
                    } else {
                        out_bf16.range.saturating_sub(row_byte_offset)
                    },
                };
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All
                        | VerifyStageFilter::Pass1GemmOnly
                        | VerifyStageFilter::Pass1APrimaryOnly
                        | VerifyStageFilter::Pass1BDeepOnly
                ) {
                    let job = SubtractiveVerifyJob {
                        weight,
                        act_binding,
                        act_meta_binding: scratch.nonfinite_indirect_slot_binding(0),
                        partials_binding,
                        base_push_constants: chunk_sub_pc,
                        primary_slices,
                        deep_slices,
                        total_slices,
                        tiles_per_slice,
                        group_k_blocks: standalone_group_k_blocks,
                        act_layout_mode: stage_a_act_layout_mode,
                        grid_x: chunk_workgroups_x,
                        use_coop: use_subtractive_coop,
                    };
                    record_subtractive_seven_octave_verify_jobs(
                        ctx,
                        rec,
                        scratch,
                        &[job],
                        n,
                        subtractive_coop_wg,
                    )?;
                    rec.compute_barrier();
                }
                let next_row_start = row_start.saturating_add(chunk_rows);
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    let mut chunk_epi_sub_pc = chunk_sub_pc;
                    chunk_epi_sub_pc.flags |=
                        (stage_a_act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                    if next_row_start < b1.orig_m {
                        record_subtractive_seven_octave_epilogue_with_cold(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            act_binding,
                            bias_bf16,
                            chunk_out_binding,
                            partials_binding,
                            &chunk_epi_sub_pc,
                            n,
                            out_dtype,
                        )?;
                    } else if scratch.verify_stage_filter == VerifyStageFilter::All {
                        let pending_cold = crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_epilogue_producer(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            act_binding,
                            bias_bf16,
                            chunk_out_binding,
                            partials_binding,
                            &chunk_epi_sub_pc,
                            n,
                            out_dtype,
                            0,
                        )?;
                        let weight_is_finite = !b1.has_nonfinite_exceptions();
                        rec.compute_to_indirect_barrier();
                        if let Some(ref pending) = pending_cold {
                            crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_cold_indirect(
                                ctx, rec, pending,
                            )?;
                            if !weight_is_finite {
                                rec.compute_and_indirect_read_to_compute_barrier();
                            }
                        }
                        let mut full_sub_pc =
                            SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                                &pc,
                                b1,
                                weight.buf2_header.as_ref(),
                            );
                        full_sub_pc.group_k_blocks = standalone_group_k_blocks;
                        record_subtractive_seven_octave_nonfinite_fixup(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            input_bf16,
                            act_binding,
                            out_bf16,
                            &full_sub_pc,
                            0,
                            u32::from(reset_nonfinite_indirect),
                        )?;
                        if reset_nonfinite_indirect {
                            scratch.clear_stage_a_cache();
                        }
                        if emit_trailing_barrier {
                            rec.compute_and_indirect_read_to_compute_barrier();
                        }
                    } else {
                        record_subtractive_seven_octave_epilogue_with_cold(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            act_binding,
                            bias_bf16,
                            chunk_out_binding,
                            partials_binding,
                            &chunk_epi_sub_pc,
                            n,
                            out_dtype,
                        )?;
                    }
                }
                row_start = next_row_start;
            }
            return Ok(());
        }
        return Err(format!(
            "record_linear_bf16_impl: unsupported non-subtractive CoopMat format {:?}",
            weight.format_id
        ));
    }

    Ok(())
}

/// Deferred cold-Kulisch indirect dispatch descriptor for a non-Split-K `Passthrough` linear op.
pub(super) struct PendingPassthroughLinearCold {
    cold_shader: &'static str,
    weight_binding: BufferBinding,
    input_binding: BufferBinding,
    bias_binding: BufferBinding,
    out_binding: BufferBinding,
    scale_binding: BufferBinding,
    push_constants: MatrixPushConstants,
    lease: super::KulischLaneLease,
}

/// Record the producer pass for a non-Split-K `Passthrough` linear op (`FP8`, `INT8`, `U8`, `BF16`,
/// or `FP16`) on `lane_index`, returning a deferred cold-Kulisch descriptor when failover is needed.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_passthrough_linear_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_binding: BufferBinding,
    bias_opt: Option<BufferBinding>,
    out_binding: BufferBinding,
    token_count: u32,
    eff_act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    lane_index: usize,
) -> Result<Option<PendingPassthroughLinearCold>, String> {
    let orig_m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
    let orig_k: u32 = if weight.orig_shape.len() >= 2 {
        weight.orig_shape[1..].iter().product::<usize>() as u32
    } else {
        0
    };
    let num_blk64 = orig_k.div_ceil(64);
    let num_m_tiles = orig_m.div_ceil(16);
    let is_fp32_out = out_dtype == NextGenDtype::Fp32;
    let weight_binding = BufferBinding::whole(&weight.weight_buf1);
    let bias_binding = bias_opt.unwrap_or_else(|| ctx.dummy_binding());

    if matches!(
        weight.orig_dtype.as_str(),
        "F8_E4M3" | "F8_E5M2" | "I8" | "U8"
    ) {
        let use_coop = token_count > 4
            && ctx_has_coop_mat(ctx)
            && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
            && matches!(weight.orig_dtype.as_str(), "F8_E4M3" | "I8");
        let (pass_shader, cold_shader) = match (weight.orig_dtype.as_str(), use_coop) {
            ("F8_E4M3", true) => (
                "gemm_fp8_passthrough_coop",
                "epilogue_fp8_kulisch_cold_passthrough_core13",
            ),
            ("F8_E4M3", false) => (
                "gemv_fp8_passthrough_core13",
                "epilogue_fp8_kulisch_cold_passthrough_core13",
            ),
            ("F8_E5M2", _) => (
                "gemv_fp8_e5m2_passthrough_core13",
                "epilogue_fp8_kulisch_cold_e5m2_passthrough_core13",
            ),
            ("I8", true) => (
                "gemm_int8_passthrough_coop",
                "epilogue_int8_kulisch_cold_passthrough_core13",
            ),
            ("I8", false) => (
                "gemv_int8_passthrough_core13",
                "epilogue_int8_kulisch_cold_passthrough_core13",
            ),
            _ => (
                "gemv_u8_passthrough_core13",
                "epilogue_u8_kulisch_cold_passthrough_core13",
            ),
        };
        let pipe = ctx.load_pipeline(
            pass_shader,
            NextGenLayoutKind::LayoutB,
            Some(clamp_wg_override(ctx, 256)),
        )?;
        let scale_opt = weight.column_shift_buf.as_deref().map(BufferBinding::whole);
        let scale_binding = scale_opt.unwrap_or_else(|| ctx.dummy_binding());
        let lease = scratch.lease_kulisch_lane(lane_index);
        let mut push_constants = MatrixPushConstants::default();
        push_constants.m = orig_m;
        push_constants.n = token_count;
        push_constants.k = orig_k;
        push_constants.num_blk64 = num_blk64;
        push_constants.num_m_tiles = num_m_tiles;
        push_constants.out_row_stride_u32 = if is_fp32_out { orig_m } else { orig_m.div_ceil(2) };
        push_constants.flags = out_dtype.as_u32()
            | (NextGenDtype::Bf16.as_u32() << 4)
            | if scale_opt.is_some() {
                PC_FLAG_HAS_ROW_SCALE
            } else {
                0
            }
            | if bias_opt.is_some() { PC_FLAG_HAS_BIAS } else { 0 }
            | lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
        let bindings = [
            weight_binding,
            scale_binding,
            input_binding,
            bias_binding,
            out_binding,
            lease.producer_binding,
        ];
        let (grid_y, grid_z) = if use_coop {
            (token_count.div_ceil(16), 1)
        } else {
            (1, token_count)
        };
        rec.dispatch(&pipe, &bindings, &push_constants, num_m_tiles, grid_y, grid_z)?;
        return Ok(Some(PendingPassthroughLinearCold {
            cold_shader,
            weight_binding,
            input_binding,
            bias_binding,
            out_binding,
            scale_binding,
            push_constants,
            lease,
        }));
    }

    let is_fp16_pass = eff_act_dtype == NextGenDtype::Fp16;
    let use_coop = token_count > 4 && ctx_has_coop_mat(ctx);
    let pass_shader = match (is_fp16_pass, use_coop) {
        (true, true) => "gemm_fp16_passthrough_coop",
        (true, false) => "gemv_fp16_passthrough_core13",
        (false, true) => "gemm_bf16_passthrough_coop",
        (false, false) => select_bf16_passthrough_gemv_shader(ctx),
    };
    let wg_override = if use_coop {
        Some(128)
    } else {
        Some(clamp_wg_override(ctx, 256))
    };
    let pipe = ctx.load_pipeline(pass_shader, NextGenLayoutKind::LayoutB, wg_override)?;
    let lease_opt = (!is_fp16_pass).then(|| scratch.lease_kulisch_lane(lane_index));
    let mut push_constants = MatrixPushConstants::default();
    push_constants.m = orig_m;
    push_constants.n = token_count;
    push_constants.k = orig_k;
    push_constants.num_blk64 = num_blk64;
    push_constants.num_m_tiles = num_m_tiles;
    push_constants.split_k_slices = 1;
    push_constants.split_k_tiles_per_slice = num_blk64;
    push_constants.out_row_stride_u32 = if is_fp32_out { orig_m } else { orig_m.div_ceil(2) };
    push_constants.flags = out_dtype.as_u32()
        | (eff_act_dtype.as_u32() << 4)
        | if bias_opt.is_some() { PC_FLAG_HAS_BIAS } else { 0 }
        | lease_opt.map_or(0, |lease| {
            lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1)
        });
    let kulisch_binding =
        lease_opt.map_or_else(|| ctx.dummy_binding(), |lease| lease.producer_binding);
    let bindings = [
        weight_binding,
        ctx.dummy_binding(),
        input_binding,
        bias_binding,
        out_binding,
        kulisch_binding,
    ];
    let (grid_y, grid_z) = if use_coop {
        (token_count.div_ceil(16), 1)
    } else {
        (1, token_count)
    };
    rec.dispatch(&pipe, &bindings, &push_constants, num_m_tiles, grid_y, grid_z)?;
    Ok(lease_opt.map(|lease| PendingPassthroughLinearCold {
        cold_shader: "epilogue_bf16_kulisch_cold_passthrough_core13",
        weight_binding,
        input_binding,
        bias_binding,
        out_binding,
        scale_binding: ctx.dummy_binding(),
        push_constants,
        lease,
    }))
}

/// Record one deferred cold-Kulisch indirect dispatch for a `Passthrough` linear op.
pub(super) fn record_passthrough_linear_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending: &PendingPassthroughLinearCold,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        pending.cold_shader,
        NextGenLayoutKind::LayoutB,
        Some(clamp_wg_override(ctx, 64)),
    )?;
    let cold_bindings = [
        pending.weight_binding,
        pending.lease.worklist_binding,
        pending.input_binding,
        pending.bias_binding,
        pending.out_binding,
        pending.scale_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pending.push_constants,
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

#[cfg(test)]
mod kulisch_cold_tests {
    use super::*;
    use std::sync::Arc;

    /// End-to-End GPU Adversarial Test: `StickyAccI64` (`gemv_bf16_passthrough_core13`) ->
    /// `0`-D2H ping-pong `vkCmdDispatchIndirect` -> `epilogue_bf16_kulisch_cold_passthrough_core13` (`640`-bit LDS)
    /// -> atomic halfword overwrite -> Op-2 normal `StickyAccI64` round-trip.
    #[test]
    fn test_gpu_bf16_kulisch_cold_failover_roundtrip() {
        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemv_bf16_passthrough_core13.spv").is_file()
            || !spv_dir.join("epilogue_bf16_kulisch_cold_passthrough_core13.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 4;
        let k: usize = 128; // K=128 stays single-pass (no Split-K), triggers cold indirect failover
        let mut x_bf16 = vec![0x3F80u16; k]; // 1.0
        x_bf16[1] = 0x7F00; // 2^127 for row 2 worst-case product +2^254
        x_bf16[2] = 0x0001; // 2^-133 for row 2 worst-case product 2^-266
        x_bf16[127] = 0x7F00; // 2^127 for row 2 cancelling -2^254

        let mut w_bf16 = vec![0u16; m * k];
        // Row 0 (even): +2^63 + 7.0 - 2^63 = 7.0 (0x40E0)
        w_bf16[0 * k + 0] = 0x5F00;
        w_bf16[0 * k + 3] = 0x40E0;
        w_bf16[0 * k + 126] = 0xDF00;
        // Row 1 (odd, same u32 word as row 0!): +2^63 - 13.0 - 2^63 = -13.0 (0xC150)
        w_bf16[1 * k + 0] = 0x5F00;
        w_bf16[1 * k + 3] = 0xC150;
        w_bf16[1 * k + 126] = 0xDF00;
        // Row 2: +2^254 + 2^-266 - 2^254 = 0.0 (0x0000) -- 520-bit span!
        w_bf16[2 * k + 1] = 0x7F00;
        w_bf16[2 * k + 2] = 0x0001;
        w_bf16[2 * k + 127] = 0xFF00;
        // Row 3: 1.0 + 0x0001 (DIRTY=1, NO cancellation -> must skip cold pass!)
        w_bf16[3 * k + 0] = 0x3F80;
        w_bf16[3 * k + 2] = 0x3F80;

        // Op-2 weight: [1.0, 1.0, 1.0, 1.0] summing corrected output [7, -13, 0, 1] -> -5.0 (0xC0A0)
        let mut w2_bf16 = vec![0u16; m * 64];
        for col in 0..m {
            w2_bf16[0 * 64 + col] = 0x3F80;
        }

        let w_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_bf16)).unwrap());
        let w2_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w2_bf16)).unwrap());
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).unwrap();
        let out1_dev = ctx.allocator.alloc_device_buffer(m.div_ceil(2) * 4).unwrap();
        let out1_padded = ctx.allocator.alloc_device_buffer(64 * 2).unwrap();
        let out2_dev = ctx.allocator.alloc_device_buffer(m.div_ceil(2) * 4).unwrap();

        let weight1 = LoadedNextGenWeight {
            logical_name: "test.kulisch_op1".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let weight2 = LoadedNextGenWeight {
            logical_name: "test.kulisch_op2".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, 64],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w2_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, k as u32, m as u32).unwrap();
        ctx.upload_into_device(&out1_padded, 0, &vec![0u8; 64 * 2]).unwrap();

        // Single command buffer: Op-1 (StickyAccI64 -> 0-D2H cold Kulisch) -> Op-2 (normal StickyAccI64)
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight1,
            BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out1_dev),
            1, true, NextGenDtype::Bf16,
        ).unwrap();
        rec.copy_buffer(
            out1_dev.raw_buffer(),
            out1_padded.raw_buffer(),
            0,
            0,
            (m.div_ceil(2) * 4) as u64,
        );
        rec.compute_barrier();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight2,
            BufferBinding::whole(&out1_padded), None, BufferBinding::whole(&out2_dev),
            1, true, NextGenDtype::Bf16,
        ).unwrap();
        let graph = rec.finish().unwrap();
        ctx.submit_and_wait(&graph).unwrap();

        let raw1 = ctx.download_from_device(&out1_dev, 0, m.div_ceil(2) * 4).unwrap();
        let out1: &[u16] = bytemuck::cast_slice(&raw1);
        assert_eq!(out1[0], 0x40E0, "row 0 (+2^63+7-2^63) got 0x{:04X}", out1[0]);
        assert_eq!(out1[1], 0xC150, "row 1 (+2^63-13-2^63) got 0x{:04X}", out1[1]);
        assert_eq!(out1[2], 0x0000, "row 2 (+2^254+2^-266-2^254) got 0x{:04X}", out1[2]);
        assert_eq!(out1[3], 0x3F80, "row 3 (1.0+0x0001) got 0x{:04X}", out1[3]);

        // Verify Op-2 auto-cleared slot 0 to 0 with 0 extra launches, and slot 1 stayed 0 (clean Op-2)!
        let ind0 = ctx.download_from_device(&scratch.kulisch_cold_buf, 0, 4).unwrap();
        let ind1 = ctx.download_from_device(&scratch.kulisch_cold_buf, 256, 4).unwrap();
        let cnt0 = u32::from_le_bytes([ind0[0], ind0[1], ind0[2], ind0[3]]);
        let cnt1 = u32::from_le_bytes([ind1[0], ind1[1], ind1[2], ind1[3]]);
        assert_eq!(cnt0, 0, "expected Op-2 to auto-clear slot 0 indirect count to 0, got {cnt0}");
        assert_eq!(cnt1, 0, "expected Op-2 slot 1 indirect count == 0, got {cnt1}");

        // Verify Op-2 read Kulisch-corrected output back into normal StickyAccI64 -> 7 - 13 + 0 + 1 = -5.0
        let raw2 = ctx.download_from_device(&out2_dev, 0, m.div_ceil(2) * 4).unwrap();
        let out2: &[u16] = bytemuck::cast_slice(&raw2);
        assert_eq!(out2[0], 0xC0A0, "Op-2 round-trip sum got 0x{:04X}, expected 0xC0A0 (-5.0)", out2[0]);
    }

    /// End-to-End GPU Adversarial Test: `gemm_bf16_passthrough_coop` (`N = 16`) ->
    /// `0`-D2H ping-pong `vkCmdDispatchIndirect` -> `epilogue_bf16_kulisch_cold_passthrough_core13` (`640`-bit LDS).
    #[test]
    fn test_gpu_bf16_gemm_coop_kulisch_cold_failover() {
        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("gemm_bf16_passthrough_coop.spv").is_file()
            || !spv_dir.join("epilogue_bf16_kulisch_cold_passthrough_core13.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        if !ctx_has_coop_mat(&ctx) {
            return;
        }
        let m: usize = 16;
        let n: usize = 16;
        let k: usize = 128;
        let mut x_bf16 = vec![0x3F80u16; n * k]; // 1.0
        // Adversarial token 7: +2^254 + 2^-266 - 2^254 and +2^63 + 7/-13 - 2^63
        x_bf16[7 * k + 1] = 0x7F00;
        x_bf16[7 * k + 2] = 0x0001;
        x_bf16[7 * k + 127] = 0x7F00;

        let mut w_bf16 = vec![0u16; m * k];
        // Row 0: +2^63 + 7.0 - 2^63 = 7.0 (0x40E0)
        w_bf16[0 * k + 0] = 0x5F00;
        w_bf16[0 * k + 3] = 0x40E0;
        w_bf16[0 * k + 126] = 0xDF00;
        // Row 1 (odd halfword sharing u32 with row 0): +2^63 - 13.0 - 2^63 = -13.0 (0xC150)
        w_bf16[1 * k + 0] = 0x5F00;
        w_bf16[1 * k + 3] = 0xC150;
        w_bf16[1 * k + 126] = 0xDF00;
        // Row 2: +2^254 + 2^-266 - 2^254 = 0.0 on tok 7 (520-bit cancellation!)
        w_bf16[2 * k + 1] = 0x7F00;
        w_bf16[2 * k + 2] = 0x0001;
        w_bf16[2 * k + 127] = 0xFF00;
        // Row 3: 1.0 + 0x0001 (DIRTY=1, clean interval -> skip cold pass)
        w_bf16[3 * k + 0] = 0x3F80;
        w_bf16[3 * k + 2] = 0x3F80;

        let w_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_bf16)).unwrap());
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).unwrap();
        let out_dev = ctx.allocator.alloc_device_buffer(n * m.div_ceil(2) * 4).unwrap();
        let weight = LoadedNextGenWeight {
            logical_name: "test.bf16_gemm_kulisch".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight,
            BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out_dev),
            n as u32, true, NextGenDtype::Bf16,
        ).unwrap();
        let graph = rec.finish().unwrap();
        ctx.submit_and_wait(&graph).unwrap();

        let raw = ctx.download_from_device(&out_dev, 0, n * m.div_ceil(2) * 4).unwrap();
        let out: &[u16] = bytemuck::cast_slice(&raw);
        let tok7 = &out[7 * m..8 * m];
        assert_eq!(tok7[0], 0x40E0, "tok7 row 0 got 0x{:04X}", tok7[0]);
        assert_eq!(tok7[1], 0xC150, "tok7 row 1 got 0x{:04X}", tok7[1]);
        assert_eq!(tok7[2], 0x0000, "tok7 row 2 got 0x{:04X}", tok7[2]);
        assert_eq!(tok7[3], 0x3F80, "tok7 row 3 got 0x{:04X}", tok7[3]);
        // Ordinary token 0 has x=1.0: row 0 = 7.0, row 1 = -13.0,
        // row 2 = 2^127*1 + 2^-133*1 - 2^127*1 = 2^-133 (0x0001!), row 3 = 1.0 + 1.0 = 2.0 (0x4000).
        let tok0 = &out[0..m];
        assert_eq!(tok0[0], 0x40E0, "tok0 row 0 got 0x{:04X}", tok0[0]);
        assert_eq!(tok0[1], 0xC150, "tok0 row 1 got 0x{:04X}", tok0[1]);
        assert_eq!(tok0[2], 0x0001, "tok0 row 2 (2^127+2^-133-2^127 = 2^-133) got 0x{:04X}", tok0[2]);
        assert_eq!(tok0[3], 0x4000, "tok0 row 3 (1.0 + 1.0 = 2.0) got 0x{:04X}", tok0[3]);
    }

    /// End-to-End GPU Adversarial Test: `gemv_fp16_passthrough_core13` + `epilogue_fp16_fixed128_splitk_rne_core13`
    /// (`N = 1`, `K = 4,096` Split-K active!) proving exact `65504^2 + 2^-48 - 65504^2 = 2^-48`
    /// across separate Split-K slices merged in `Fixed128` (`uvec4` `16 B` partials).
    #[test]
    fn test_gpu_fp16_gemv_and_splitk_fixed128_exact() {
        if !crate::backends::vulkan::shader_manifest::ShaderManifest::global().is_ok_and(|m| {
            m.has_shader("gemv_fp16_passthrough_core13")
                && m.has_shader("epilogue_fp16_fixed128_splitk_rne_core13")
        }) {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 4;
        let k: usize = 4096;
        let mut x_fp16 = vec![0x3C00u16; k]; // 1.0
        x_fp16[0] = 0x7BFF; // 65504.0
        x_fp16[1] = 0x0001; // 2^-24
        x_fp16[k - 1] = 0x7BFF; // 65504.0 in last Split-K slice!

        let mut w_fp16 = vec![0u16; m * k];
        // Row 0: +65504^2 (slice 0) + 2^-48 (slice 0) - 65504^2 (last slice) = 2^-48 (FP32 0x2780_0000)
        w_fp16[0 * k + 0] = 0x7BFF;
        w_fp16[0 * k + 1] = 0x0001;
        w_fp16[0 * k + (k - 1)] = 0xFBFF;
        // Row 1: +65504^2 + 2^-24 - 65504^2 = 2^-24 (FP16 0x0001, FP32 0x3380_0000)
        w_fp16[1 * k + 0] = 0x7BFF;
        w_fp16[1 * k + 1] = 0x3C00;
        w_fp16[1 * k + (k - 1)] = 0xFBFF;
        // Row 2: 2.0 + 3.0 = 5.0
        w_fp16[2 * k + 2] = 0x4000;
        w_fp16[2 * k + 3] = 0x4200;
        // Row 3: 0.0 -> bias 2^-100 (FP32) or 1.0 (FP16)

        let w_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_fp16)).unwrap());
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_fp16)).unwrap();
        let out_f16 = ctx.allocator.alloc_device_buffer(m.div_ceil(2) * 4).unwrap();
        let out_f32 = ctx.allocator.alloc_device_buffer(m * 4).unwrap();
        let mut bias_f32 = vec![0u32; m];
        bias_f32[3] = 0x0D80_0000; // 2^-100
        let bias_f32_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&bias_f32)).unwrap();

        let weight = LoadedNextGenWeight {
            logical_name: "test.fp16_gemv_splitk_f128".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "F16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, k as u32, m as u32).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight,
            BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out_f16),
            1, true, NextGenDtype::Fp16,
        ).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight,
            BufferBinding::whole(&x_dev), Some(BufferBinding::whole(&bias_f32_dev)),
            BufferBinding::whole(&out_f32),
            1, true, NextGenDtype::Fp32,
        ).unwrap();
        let graph = rec.finish().unwrap();
        ctx.submit_and_wait(&graph).unwrap();

        let raw16 = ctx.download_from_device(&out_f16, 0, m.div_ceil(2) * 4).unwrap();
        let o16: &[u16] = bytemuck::cast_slice(&raw16);
        assert_eq!(o16[0], 0x0000, "FP16 Split-K row 0 (2^-48 -> 0) got 0x{:04X}", o16[0]);
        assert_eq!(o16[1], 0x0001, "FP16 Split-K row 1 (2^-24 exact) got 0x{:04X}", o16[1]);
        assert_eq!(o16[2], 0x4500, "FP16 Split-K row 2 (5.0) got 0x{:04X}", o16[2]);

        let raw32 = ctx.download_from_device(&out_f32, 0, m * 4).unwrap();
        let o32: &[u32] = bytemuck::cast_slice(&raw32);
        assert_eq!(o32[0], 0x2780_0000, "FP32 Split-K row 0 (2^-48 exact!) got 0x{:08X}", o32[0]);
        assert_eq!(o32[1], 0x3380_0000, "FP32 Split-K row 1 (2^-24 exact!) got 0x{:08X}", o32[1]);
        assert_eq!(o32[3], 0x0D80_0000, "FP32 Split-K row 3 (low bias 2^-100) got 0x{:08X}", o32[3]);
    }

    /// End-to-End GPU Adversarial Test: `gemm_fp16_passthrough_coop` (`Fixed128`, `N = 16`)
    /// proving unconditional Kulisch-exactness with 0 cold pass, including max*max cancellation,
    /// subnormal products (`2^-48`), `FP16` bias, and `FP32` low/mid/high bias paths.
    #[test]
    fn test_gpu_fp16_gemm_coop_fixed128_exact() {
        if !crate::backends::vulkan::shader_manifest::ShaderManifest::global()
            .is_ok_and(|m| m.has_shader("gemm_fp16_passthrough_coop"))
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        if !ctx_has_coop_mat(&ctx) {
            return;
        }
        let m: usize = 16;
        let n: usize = 16;
        let k: usize = 64;
        let mut x_fp16 = vec![0x3C00u16; n * k]; // 1.0 in FP16
        // For tok 5: set cols 0, 2 to 65504.0 (0x7BFF) and col 1 to 2^-24 (0x0001)
        x_fp16[5 * k + 0] = 0x7BFF;
        x_fp16[5 * k + 1] = 0x0001;
        x_fp16[5 * k + 2] = 0x7BFF;

        let mut w_fp16 = vec![0u16; m * k];
        // Row 0: on tok 5, +65504^2 + 2^-48 - 65504^2 = 2^-48 (rounds to 0 in FP16, exact 2^-48 in FP32!)
        w_fp16[0 * k + 0] = 0x7BFF;
        w_fp16[0 * k + 1] = 0x0001;
        w_fp16[0 * k + 2] = 0xFBFF; // -65504
        // Row 1: on tok 5, +65504^2 + 2^-24*1.0 - 65504^2 = 2^-24 (0x0001 in FP16!)
        w_fp16[1 * k + 0] = 0x7BFF;
        w_fp16[1 * k + 1] = 0x3C00; // 1.0
        w_fp16[1 * k + 2] = 0xFBFF;
        // Row 2: 2.0 + 3.0 = 5.0 (0x4500 in FP16)
        w_fp16[2 * k + 3] = 0x4000;
        w_fp16[2 * k + 4] = 0x4200;
        // Row 3: 0.0 (to test FP32 low/high bias)
        // Row 4: 1.0 (to test FP32 high bias 2^90 + 1.0 = 2^90)
        w_fp16[4 * k + 3] = 0x3C00;

        let w_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_fp16)).unwrap());
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_fp16)).unwrap();
        let out_f16 = ctx.allocator.alloc_device_buffer(n * m.div_ceil(2) * 4).unwrap();
        let out_f32 = ctx.allocator.alloc_device_buffer(n * m * 4).unwrap();
        let mut bias_f32 = vec![0u32; m];
        bias_f32[3] = 0x0D800000; // 2^-100 (below -48!)
        bias_f32[4] = 0x6C800000; // 2^90 (above +79!)
        let bias_f32_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&bias_f32)).unwrap();

        let weight = LoadedNextGenWeight {
            logical_name: "test.fp16_fixed128".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "F16".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: w_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight,
            BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out_f16),
            n as u32, true, NextGenDtype::Fp16,
        ).unwrap();
        record_linear_bf16(
            &ctx, &mut rec, &mut scratch, &weight,
            BufferBinding::whole(&x_dev), Some(BufferBinding::whole(&bias_f32_dev)),
            BufferBinding::whole(&out_f32),
            n as u32, true, NextGenDtype::Fp32,
        ).unwrap();
        let graph = rec.finish().unwrap();
        ctx.submit_and_wait(&graph).unwrap();

        let raw16 = ctx.download_from_device(&out_f16, 0, n * m.div_ceil(2) * 4).unwrap();
        let o16: &[u16] = bytemuck::cast_slice(&raw16);
        assert_eq!(o16[5 * m + 0], 0x0000, "FP16 row 0 (2^-48 -> 0) got 0x{:04X}", o16[5 * m + 0]);
        assert_eq!(o16[5 * m + 1], 0x0001, "FP16 row 1 (65504^2+2^-24-65504^2) got 0x{:04X}", o16[5 * m + 1]);
        assert_eq!(o16[5 * m + 2], 0x4500, "FP16 row 2 (5.0) got 0x{:04X}", o16[5 * m + 2]);

        let raw32 = ctx.download_from_device(&out_f32, 0, n * m * 4).unwrap();
        let o32: &[u32] = bytemuck::cast_slice(&raw32);
        assert_eq!(o32[5 * m + 0], 0x2780_0000, "FP32 row 0 (2^-48 exact!) got 0x{:08X}", o32[5 * m + 0]);
        assert_eq!(o32[5 * m + 1], 0x3380_0000, "FP32 row 1 (2^-24 exact!) got 0x{:08X}", o32[5 * m + 1]);
        assert_eq!(o32[5 * m + 3], 0x0D80_0000, "FP32 row 3 (low bias 2^-100) got 0x{:08X}", o32[5 * m + 3]);
        assert_eq!(o32[5 * m + 4], 0x6C80_0000, "FP32 row 4 (high bias 2^90) got 0x{:08X}", o32[5 * m + 4]);
    }

    /// End-to-End GPU Adversarial Test: `FP8` (`E4M3` gemv + gemm_coop, `E5M2`) and `INT8`/`U8`
    /// (`I8` gemv + gemm_coop, `U8`) passthrough -> `0`-D2H ping-pong `vkCmdDispatchIndirect`
    /// -> `cold_kulisch_*_passthrough` (`640`-bit LDS) with non-`1.0` `BF16` scale!
    #[test]
    fn test_gpu_fp8_and_int8_passthrough_kulisch_cold_failover() {
        if !crate::backends::vulkan::shader_manifest::ShaderManifest::global().is_ok_and(|m| {
            m.has_shader("epilogue_fp8_kulisch_cold_passthrough_core13")
                && m.has_shader("epilogue_int8_kulisch_cold_passthrough_core13")
                && m.has_shader("epilogue_fp8_kulisch_cold_e5m2_passthrough_core13")
                && m.has_shader("epilogue_u8_kulisch_cold_passthrough_core13")
        }) {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let m: usize = 16;
        let k: usize = 64;

        // Activation: x[0]=+2^63 (0x5F00), x[1]=1.0 (0x3F80), x[2]=-2^63 (0xDF00), rest 0.
        let mut x_bf16 = vec![0u16; 16 * k];
        for tok in 0..16 {
            x_bf16[tok * k + 0] = 0x5F00; // +2^63
            x_bf16[tok * k + 1] = 0x3F80; // 1.0
            x_bf16[tok * k + 2] = 0xDF00; // -2^63
        }
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).unwrap();

        // Test (dtype, scale_bf16, w0, w1, w2, expected_bf16_bits):
        // All cancel +w0*2^63 - w2*2^63 == 0, leaving w1 * 1.0 * scale_bf16!
        //   F8_E4M3: 0x38 = 1.0, 0x48 = 4.0, scale = 0x4000 (2.0) -> 4.0 * 2.0 = 8.0 (0x4100)
        //   F8_E5M2: 0x3C = 1.0, 0x44 = 4.0, scale = 0x4000 (2.0) -> 4.0 * 2.0 = 8.0 (0x4100)
        //   I8:      1, 7, 1, row scale = 0x4040 (3.0) -> 7 * 3.0 = 21.0 (0x41A8)
        //   U8:      1, 5, 1, row scale = 0x4040 (3.0) -> 5 * 3.0 = 15.0 (0x4170)
        let cases: &[(&str, u8, u8, u8, u16, u16, bool)] = &[
            ("F8_E4M3", 0x38, 0x48, 0x38, 0x4000, 0x4100, false),
            ("F8_E4M3", 0x38, 0x48, 0x38, 0x4000, 0x4100, true),
            ("F8_E5M2", 0x3C, 0x44, 0x3C, 0x4000, 0x4100, false),
            ("I8",      1,    7,    1,    0x4040, 0x41A8, false),
            ("I8",      1,    7,    1,    0x4040, 0x41A8, true),
            ("U8",      1,    5,    1,    0x4040, 0x4170, false),
        ];

        for &(dtype, w0, w1, w2, scale_b16, exp_b16, use_n16) in cases {
            if use_n16 && !ctx_has_coop_mat(&ctx) {
                continue;
            }
            let n = if use_n16 { 16usize } else { 1usize };
            let mut w_bytes = vec![0u8; m * k];
            for row in 0..m {
                w_bytes[row * k + 0] = w0;
                w_bytes[row * k + 1] = w1;
                w_bytes[row * k + 2] = w2;
            }
            let scales = vec![scale_b16; m.max(2)];
            let w_dev = Arc::new(ctx.alloc_and_upload_device(&w_bytes).unwrap());
            let s_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&scales)).unwrap());
            let out_dev = ctx.allocator.alloc_device_buffer(n * m.div_ceil(2) * 4).unwrap();
            let weight = LoadedNextGenWeight {
                logical_name: format!("test.{dtype}.kulisch_{n}"),
                format_id: FormatId::Passthrough,
                orig_dtype: dtype.to_string(),
                orig_shape: vec![m, k],
                buf1_header: None,
                buf2_header: None,
                weight_buf1: w_dev,
                weight_buf2: None,
                column_shift_buf: Some(s_dev),
                paired_perm_group: None,
            };
            let mut scratch = MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32).unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_linear_bf16(
                &ctx, &mut rec, &mut scratch, &weight,
                BufferBinding::whole(&x_dev), None, BufferBinding::whole(&out_dev),
                n as u32, true, NextGenDtype::Bf16,
            ).unwrap();
            let graph = rec.finish().unwrap();
            ctx.submit_and_wait(&graph).unwrap();

            let raw = ctx.download_from_device(&out_dev, 0, n * m.div_ceil(2) * 4).unwrap();
            let out: &[u16] = bytemuck::cast_slice(&raw);
            for tok in 0..n {
                for row in 0..m {
                    assert_eq!(
                        out[tok * m + row],
                        exp_b16,
                        "{dtype} n={n} tok={tok} row={row}: got 0x{:04X}, exp 0x{exp_b16:04X}",
                        out[tok * m + row]
                    );
                }
            }
        }
    }

    /// End-to-End GPU Adversarial Test for Bug S1 (half-ULP bit-window midpoint crossing for both
    /// `half_ulp = 0` and `half_ulp = 1`) and Bug S7 (dirty-zero merge preserving `DIRTY` + `err_enc`),
    /// verifying exact BF16 outputs and exact slot-0 cold Kulisch worklist count (`cnt0 == 3`).
    #[test]
    fn test_gpu_bf16_bug_s1_half_ulp_and_dirty_zero_failover() {
        if !crate::backends::vulkan::shader_manifest::ShaderManifest::global().is_ok_and(|manifest| {
            manifest.has_shader("gemv_bf16_passthrough_core13")
                && manifest.has_shader("epilogue_bf16_kulisch_cold_passthrough_core13")
        }) {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("Vulkan context init");
        let num_rows: usize = 4;
        let num_cols: usize = 256;
        let x_bf16 = vec![0x3F80u16; num_cols]; // all 1.0
        let mut w_bf16 = vec![0u16; num_rows * num_cols];

        // Row 0 (Bug S1 half_ulp=0): +2^21 + 1.0 + 2^-8 + 2^-38 - 3*2^-40 - 2^21 -> 0x3F81
        w_bf16[0 * num_cols + 0] = 0x4A00;
        w_bf16[0 * num_cols + 1] = 0x3F80;
        w_bf16[0 * num_cols + 2] = 0x3B80;
        w_bf16[0 * num_cols + 3] = 0x2C80;
        for col in 128..131 {
            w_bf16[0 * num_cols + col] = 0xAB80;
        }
        w_bf16[0 * num_cols + 248] = 0xCA00;

        // Row 1 (Bug S1 half_ulp=1): +2^21 + 1.0 + 2^-8 - 2^-38 + 3*2^-40 - 2^21 -> 0x3F80
        w_bf16[1 * num_cols + 0] = 0x4A00;
        w_bf16[1 * num_cols + 1] = 0x3F80;
        w_bf16[1 * num_cols + 2] = 0x3B80;
        w_bf16[1 * num_cols + 3] = 0xAC80;
        for col in 128..131 {
            w_bf16[1 * num_cols + col] = 0x2B80;
        }
        w_bf16[1 * num_cols + 248] = 0xCA00;

        // Row 2 (Bug S7 dirty-zero merge): +2^63 + 2^-10 - 8.0 + 1.0 - 2^63 -> -7.0 (0xC0E0)
        w_bf16[2 * num_cols + 0] = 0x5F00;
        w_bf16[2 * num_cols + 128] = 0x3A80;
        w_bf16[2 * num_cols + 136] = 0xC100;
        w_bf16[2 * num_cols + 144] = 0x3F80;
        w_bf16[2 * num_cols + 248] = 0xDF00;

        // Row 3 (Safe-margin dirty control): +1.0 + 2^-133 -> 0x3F80 (must skip cold pass!)
        w_bf16[3 * num_cols + 0] = 0x3F80;
        w_bf16[3 * num_cols + 1] = 0x0001;

        let weight_dev = Arc::new(ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_bf16)).unwrap());
        let act_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).unwrap();
        let out_dev = ctx.allocator.alloc_device_buffer(num_rows.div_ceil(2) * 4).unwrap();
        let weight = LoadedNextGenWeight {
            logical_name: "test.bf16_bug_s1_s7_failover".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![num_rows, num_cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: weight_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 1, num_cols as u32, num_rows as u32).unwrap();
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &weight,
            BufferBinding::whole(&act_dev),
            None,
            BufferBinding::whole(&out_dev),
            1,
            true,
            NextGenDtype::Bf16,
        )
        .unwrap();
        let graph = rec.finish().unwrap();
        ctx.submit_and_wait(&graph).unwrap();

        let raw_out = ctx.download_from_device(&out_dev, 0, num_rows.div_ceil(2) * 4).unwrap();
        let out_bf16: &[u16] = bytemuck::cast_slice(&raw_out);
        assert_eq!(
            &out_bf16[..num_rows],
            &[0x3F81, 0x3F80, 0xC0E0, 0x3F80],
            "Bug S1/S7 outputs mismatch: got {:04X?}",
            &out_bf16[..num_rows]
        );

        // Read slot-0 worklist count before any second op clears it: rows 0, 1, 2 must trigger cold
        // failover while row 3 stays on the fast path -> cnt0 == 3.
        let slot0_bytes = ctx.download_from_device(&scratch.kulisch_cold_buf, 0, 4).unwrap();
        let slot0_count = u32::from_le_bytes([slot0_bytes[0], slot0_bytes[1], slot0_bytes[2], slot0_bytes[3]]);
        assert_eq!(
            slot0_count, 3,
            "expected exactly 3 cold Kulisch worklist items (rows 0, 1, 2; row 3 fast-path), got {slot0_count}"
        );
    }
}

