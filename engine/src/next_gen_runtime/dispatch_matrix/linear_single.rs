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
    bfp16_coop_wg, clamp_wg_override, ctx_has_coop_mat, ctx_has_int_dot,
    is_bitnest1r_coop_eligible, is_mode_a_swar_coop_eligible, plan_bitnest1r_coop_split_k,
    plan_mode_a_swar_coop_split_k, record_mode_a_swar_coop_epilogue,
    select_bitnest1r_act_layout_mode, select_bitnest1r_verify_shader, sibling_uses_bfp16_coop,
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
    is_subtractive_seven_octave_coop_eligible, is_subtractive_seven_octave_draft_eligible,
    is_subtractive_seven_octave_verify_eligible, plan_subtractive_seven_octave_split_k,
    plan_subtractive_seven_octave_tier_bc_split_k, record_subtractive_seven_octave_draft_gemv,
    record_subtractive_seven_octave_epilogue, record_subtractive_seven_octave_nonfinite_fixup,
    record_subtractive_seven_octave_verify_jobs, select_subtractive_verify_act_layout_mode,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
    validate_subtractive_seven_octave_capabilities, SubtractiveVerifyJob,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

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
        if matches!(weight.orig_dtype.as_str(), "F8_E4M3" | "F8_E5M2" | "I8" | "U8") {
            let use_coop = n > 4
                && ctx_has_coop_mat(ctx)
                && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
                && matches!(weight.orig_dtype.as_str(), "F8_E4M3" | "I8");
            let pass_shader = match (weight.orig_dtype.as_str(), use_coop) {
                ("F8_E4M3", true) => "gemm_fp8_passthrough_coop",
                ("F8_E4M3", false) => "gemv_fp8_passthrough",
                ("F8_E5M2", _) => "gemv_fp8_e5m2_passthrough",
                ("I8", true) => "gemm_int8_passthrough_coop",
                ("I8", false) => "gemv_int8_passthrough",
                _ => "gemv_u8_passthrough",
            };
            let pipe = ctx.load_pipeline(
                pass_shader,
                NextGenLayoutKind::LayoutB,
                Some(clamp_wg_override(ctx, 256)),
            )?;
            let scale_binding = weight.column_shift_buf.as_deref().map(BufferBinding::whole);
            let mut pc = MatrixPushConstants::default();
            pc.m = m;
            pc.n = n;
            pc.k = k;
            pc.num_blk64 = num_blk64;
            pc.num_m_tiles = num_m_tiles;
            pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
            pc.flags = out_dtype.as_u32()
                | (NextGenDtype::Bf16.as_u32() << 4)
                | if scale_binding.is_some() { PC_FLAG_HAS_ROW_SCALE } else { 0 }
                | if bias_bf16.is_some() { PC_FLAG_HAS_BIAS } else { 0 };
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                scale_binding.unwrap_or_else(|| ctx.dummy_binding()),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
                ctx.dummy_binding(),
            ];
            let (grid_y, grid_z) = if use_coop { (n.div_ceil(16), 1) } else { (1, n) };
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, grid_y, grid_z)?;
            rec.compute_barrier();
            return Ok(());
        }
        let is_fp16_pass = eff_act_dtype == NextGenDtype::Fp16;
        if n <= 4 || !ctx_has_coop_mat(ctx) {
            let splitk = if force_no_splitk || n > 4 {
                SplitKPlan {
                    grid_m: num_m_tiles,
                    slices: 1,
                    tiles_per_slice: num_blk64,
                    scratch_bytes: 0,
                }
            } else {
                SplitKPlan::plan(
                    m,
                    n,
                    k,
                    SPLITK_TILE_STREAM_R_WG,
                    ctx.estimated_compute_units(),
                    false,
                )
            };
            let pass_gemv_shader = if is_fp16_pass {
                "gemv_fp16_passthrough"
            } else {
                "gemv_bf16_passthrough"
            };
            let pipe = ctx.load_pipeline(
                pass_gemv_shader,
                NextGenLayoutKind::LayoutB,
                Some(clamp_wg_override(ctx, 256)),
            )?;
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
                | if splitk.is_active() { PC_FLAG_IS_SPLIT_K_PASS1 } else { 0 };
            let out_or_partials = if splitk.is_active() {
                BufferBinding::whole(&scratch.splitk_partials_buf)
            } else {
                out_bf16
            };
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                ctx.dummy_binding(),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_or_partials,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, splitk.slices, n)?;
            if splitk.is_active() {
                rec.compute_barrier();
                let red_pipe = ctx.load_pipeline(
                    "splitk_reduce_sticky_i64",
                    NextGenLayoutKind::LayoutC,
                    None,
                )?;
                let red_bindings = [
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                    out_bf16,
                ];
                let lx = ctx.base_spec.local_size_x.max(64);
                let items = if is_fp32_out { m } else { m.div_ceil(2) };
                rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
                if emit_trailing_barrier {
                    rec.compute_barrier();
                }
            } else if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else {
            let pass_gemm_shader = if is_fp16_pass {
                "gemm_fp16_passthrough_coop"
            } else {
                "gemm_bf16_passthrough_coop"
            };
            let pipe = ctx.load_pipeline(
                pass_gemm_shader,
                NextGenLayoutKind::LayoutB,
                Some(128),
            )?;
            let mut pc = MatrixPushConstants::default();
            pc.m = m;
            pc.n = n;
            pc.k = k;
            pc.num_blk64 = num_blk64;
            pc.num_m_tiles = num_m_tiles;
            pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
            pc.flags = out_dtype.as_u32()
                | (eff_act_dtype.as_u32() << 4)
                | if bias_bf16.is_some() { PC_FLAG_HAS_BIAS } else { 0 };
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                ctx.dummy_binding(),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, n.div_ceil(16), 1)?;
            if emit_trailing_barrier {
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

    // Decide GEMV vs Verify-CoopMat vs Karatsuba-CoopMat BEFORE Stage A so `is_karatsuba` is set
    // strictly for `gemm_bf16_karatsuba_coop` (`N >= 178` or Format 3 / O(1) / 8+2 GEMM).
    // Batched Verify (`N >= 2`) runs on CoopMat when `NEXTGEN_STORAGE_FLAG_COOP_MAT != 0`, and falls
    // back cleanly to multi-token GEMV (`gl_WorkGroupID.z = 0..N`) on Core-1.3 devices without CoopMat.
    let use_bfp16_coop = sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft);
    let use_subtractive_verify =
        use_bfp16_coop && is_subtractive_seven_octave_verify_eligible(ctx, weight);
    let use_subtractive_coop =
        use_subtractive_verify && is_subtractive_seven_octave_coop_eligible(ctx, weight);
    let use_bitnest1r_coop =
        !use_subtractive_verify && use_bfp16_coop && is_bitnest1r_coop_eligible(ctx, weight);
    let use_karatsuba_coop =
        ctx_has_coop_mat(ctx) && !(n == 1 || is_mode_a_draft) && !use_bfp16_coop;
    let standalone_group_k_blocks = if use_subtractive_verify
        || use_bitnest1r_coop
        || (use_bfp16_coop && !use_karatsuba_coop && is_mode_a_swar_coop_eligible(ctx, weight))
    {
        resolve_effective_group_k_blocks(b1.group_k_blocks(), b1.orig_k.div_ceil(64).max(1))
    } else {
        1
    };
    let stage_a_karatsuba = use_karatsuba_coop || use_bitnest1r_coop || use_subtractive_verify;
    let stage_a_act_layout_mode = if use_subtractive_verify {
        select_subtractive_verify_act_layout_mode(ctx, weight, n)
    } else if use_bitnest1r_coop {
        select_bitnest1r_act_layout_mode(n)
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    };

    // 1. Stage A (skipped when inline raw-FP16 Draft mode is active; FormatId 10 BF16 Draft uses
    //    dedicated 0-barrier 68 B/blk64 `act_preslice_bf16_draft`).
    let is_draft_gemv_path = is_mode_a_draft
        && !use_bfp16_coop
        && !use_karatsuba_coop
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
            use_bitnest1r_coop,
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

    // 2. Dispatch GEMV (+ optional Split-K) for N == 1, Mode-A Draft, or Core-1.3 non-CoopMat fallback;
    //    else 1x-weight-read 4-pass BFP16 CoopMat (`gemm_bf16_bfp16_coop`) for N in 2..177 (incl. Verify N<=16!);
    //    else 3-pass Karatsuba CoopMat (`gemm_bf16_karatsuba_coop`) for N >= 178 or O(1)/8+2/20-oct GEMM.
    if !use_bfp16_coop && !use_karatsuba_coop {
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
            let use_fast_fmt4 = has_int_dot
                && !is_mode_a_draft
                && weight.format_id == FormatId::Bf16Swar4Lane12OctDirect
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_6p4 = has_int_dot
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_8p2_o1 = has_int_dot
                && is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_mode_b_6p4 = has_int_dot
                && !is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                && ctx.base_spec.subgroup_size == 32;
            let use_bitnest1r_draft = has_int_dot
                && is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                && b1.is_bitnest_1r()
                && ctx.base_spec.subgroup_size == 32;
            if use_bitnest1r_draft {
                pc.reserved_pad = b1.group_k_blocks();
            }
            let wg_8sg = clamp_wg_override(ctx, if splitk.tiles_per_slice >= 16 { 256 } else { 128 });
            let (shader, wg_override) = if use_bitnest1r_draft {
                let draft_shader = if n == 2 {
                    "gemv_bitnest1r_twin_n2_draft"
                } else {
                    "gemv_bf16_draft_bitnest1r"
                };
                (draft_shader, Some(wg_8sg))
            } else if use_fast_fmt4 {
                ("gemv_bf16_format4_swar", Some(wg_8sg))
            } else {
                match (
                    is_mode_a_draft,
                    use_fast_6p4,
                    use_fast_8p2_o1,
                    use_fast_mode_b_6p4,
                ) {
                    (true, true, _, _) => ("gemv_bf16_draft_mode_a_6p4", Some(wg_8sg)),
                    (false, true, _, _) => ("gemv_bf16_full_mode_a_6p4", Some(wg_8sg)),
                    (true, false, true, _) => ("funnel_pass1_draft_8p2_o1", Some(wg_8sg)),
                    (false, false, _, true) => ("moe_gemm_3d_bf16", Some(wg_8sg)),
                    (true, false, false, _) => ("gemv_bf16_draft", None),
                    (false, false, _, false) => ("gemv_bf16_full", None),
                }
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
            let red_pipe =
                ctx.load_pipeline("splitk_reduce_sticky_i64", NextGenLayoutKind::LayoutC, None)?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
    } else if use_bfp16_coop {
        // 1x-weight-read 4-pass BFP16 SINT8 CoopMat:
        //   - Wave32 16x16x16 Mode-A Format-1 SWAR: two-pass `gemm_bf16_mode_a_swar_coop` +
        //     `epilogue_mode_a_swar_cold_csr_rne` (gated strictly on `partials_buf` capacity).
        //   - Fallback (non-SWAR, non-Wave32, non-16x16x16, or large prefill exceeding `partials_buf`):
        //     single-pass `gemm_bf16_bfp16_coop` (+ optional Split-K + `splitk_reduce_sticky_i64`).
        let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
        let coop_workgroup_size = bfp16_coop_wg(ctx, n);
        let subgroups_per_workgroup = (coop_workgroup_size / 32).clamp(1, 8);
        let rows_per_workgroup = 16u32.saturating_mul(subgroups_per_workgroup);
        let grid_z = n.div_ceil(16);
        if use_subtractive_verify {
            let subtractive_coop_wg = subtractive_coop_wg_size(ctx);
            let subtractive_subgroups_per_wg =
                subtractive_coop_active_subgroups(ctx, subtractive_coop_wg);
            let wg_rows = if use_subtractive_coop {
                subtractive_coop_rows_per_wg(ctx, subtractive_coop_wg)
            } else {
                16
            };
            let standalone_workgroups_x = b1.orig_m.div_ceil(wg_rows).max(1);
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
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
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
                    record_subtractive_seven_octave_epilogue(
                        ctx,
                        rec,
                        bias_bf16,
                        out_bf16,
                        partials_binding,
                        &pc,
                        n,
                        out_dtype,
                    )?;
                    if scratch.verify_stage_filter == VerifyStageFilter::All {
                        rec.compute_to_indirect_barrier();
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
                    } else if emit_trailing_barrier {
                        rec.compute_barrier();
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
                let chunk_plan = if use_subtractive_coop {
                    plan_subtractive_seven_octave_split_k(
                        chunk_rows,
                        b1.orig_k,
                        n,
                        subtractive_subgroups_per_wg,
                        ctx.estimated_compute_units().max(1),
                        chunk_workgroups_x,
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
                    record_subtractive_seven_octave_epilogue(
                        ctx,
                        rec,
                        bias_bf16,
                        chunk_out_binding,
                        partials_binding,
                        &chunk_epilogue_pc,
                        n,
                        out_dtype,
                    )?;
                    if next_row_start < b1.orig_m {
                        rec.compute_barrier();
                    } else if scratch.verify_stage_filter == VerifyStageFilter::All {
                        rec.compute_to_indirect_barrier();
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
                    } else if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                }
                row_start = next_row_start;
            }
            return Ok(());
        }
        if use_bitnest1r_coop || is_mode_a_swar_coop_eligible(ctx, weight) {
            let standalone_workgroups_x = b1.orig_m.div_ceil(rows_per_workgroup).max(1);
            let splitk_plan_opt = if use_bitnest1r_coop {
                plan_bitnest1r_coop_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subgroups_per_workgroup,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            } else {
                plan_mode_a_swar_coop_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subgroups_per_workgroup,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            };
            if let Some((split_k_slices, tiles_per_slice, _)) = splitk_plan_opt {
                pc.split_k_slices = split_k_slices;
                pc.split_k_tiles_per_slice = tiles_per_slice;
                pc.reserved_pad = standalone_group_k_blocks;
                if split_k_slices > 1 {
                    pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                }
                let pass1_shader_name = if use_bitnest1r_coop {
                    pc.flags |=
                        (stage_a_act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                    select_bitnest1r_verify_shader(stage_a_act_layout_mode)
                } else {
                    "gemm_bf16_mode_a_swar_coop"
                };
                let pass1_pipe = ctx.load_pipeline(
                    pass1_shader_name,
                    NextGenLayoutKind::LayoutB,
                    Some(coop_workgroup_size),
                )?;
                let partials_binding = BufferBinding::whole(&scratch.splitk_partials_buf);
                let act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
                let pass1_bindings = [
                    BufferBinding::whole(&weight.weight_buf1),
                    w2_binding,
                    act_binding,
                    bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                    partials_binding,
                    ctx.dummy_binding(),
                ];
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass1GemmOnly
                ) {
                    rec.dispatch(
                        &pass1_pipe,
                        &pass1_bindings,
                        &pc,
                        standalone_workgroups_x,
                        split_k_slices,
                        grid_z,
                    )?;
                    rec.compute_barrier();
                }
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    record_mode_a_swar_coop_epilogue(
                        ctx,
                        rec,
                        weight,
                        act_binding,
                        bias_bf16,
                        out_bf16,
                        partials_binding,
                        &pc,
                        n,
                    )?;
                    if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                }
                return Ok(());
            } else if use_bitnest1r_coop {
                return Err(format!(
                    "BitNest-1R Verify partials ({} rows x {} tokens) exceed splitk_partials_buf capacity ({} bytes)",
                    b1.orig_m, n, max_splitk_bytes
                ));
            }
        }
        let raw_splitk = if n <= 16 && !force_no_splitk {
            SplitKPlan::plan(
                b1.orig_m,
                n.min(4),
                b1.orig_k,
                SPLITK_TILE_STREAM_R_WG,
                ctx.estimated_compute_units(),
                false,
            )
        } else {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(16),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        };
        let needed_bytes = (n as usize)
            .saturating_mul(b1.orig_m as usize)
            .saturating_mul(raw_splitk.slices as usize)
            .saturating_mul(16);
        let splitk = if raw_splitk.is_active() && needed_bytes <= max_splitk_bytes {
            raw_splitk
        } else {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(16),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        };
        pc.split_k_slices = splitk.slices;
        pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
        if splitk.is_active() {
            pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }
        let pipe = ctx.load_pipeline(
            "gemm_bf16_bfp16_coop",
            NextGenLayoutKind::LayoutB,
            Some(coop_workgroup_size),
        )?;
        let out_or_partials = if splitk.is_active() {
            BufferBinding::whole(&scratch.splitk_partials_buf)
        } else {
            out_bf16
        };
        let bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            w2_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
            out_or_partials,
            ctx.dummy_binding(),
        ];
        let grid_x = b1.orig_m.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, grid_x, splitk.slices, grid_z)?;
        if splitk.is_active() {
            rec.compute_barrier();
            let red_pipe =
                ctx.load_pipeline("splitk_reduce_sticky_i64", NextGenLayoutKind::LayoutC, None)?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
    } else {
        // Unified 3-pass SINT8 Karatsuba CoopMat handles Verify (N in {3,5,7}) & Prefill (N >= 8):
        // unpacks Tier-2 ONCE into LDS and runs hardware v_wmma_i32_16x16x16_iu8 across all N tokens
        // in parallel for A0/A1/A2 (WG=128, N_TILE=16, 16 Wave32s/SIMD).
        let pipe = ctx.load_pipeline(
            "gemm_bf16_karatsuba_coop",
            NextGenLayoutKind::LayoutB,
            Some(128),
        )?;
        let bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            w2_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
            out_bf16,
            ctx.dummy_binding(),
        ];
        let gx = b1.orig_m.div_ceil(16);
        let gy = n.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, gx, gy, 1)?;
        if emit_trailing_barrier {
            rec.compute_barrier();
        }
    }

    Ok(())
}

