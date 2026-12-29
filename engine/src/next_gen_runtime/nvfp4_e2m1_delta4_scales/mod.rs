// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime Draft (`N = 1`), Exact Direct (`N = 1`), and Verify (`N >= 1` `CoopMat` / `Tier B/C`)
//! dispatchers for `FormatId::Nvfp4E2M1Delta4Scales = 9` (`engine/src/next_gen_runtime/nvfp4_e2m1_delta4_scales/mod.rs`).
//!
//! Backed formally by `BitLock.NextGenNvfp4E2M1Delta4ScalesSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, subtractive_seven_octave, vulkan_context}`.

pub mod moe_dispatch;
pub use moe_dispatch::{
    can_use_nvfp4_moe_3d, lookup_nvfp4_moe_subheader, register_nvfp4_moe_subheader,
    record_nvfp4_moe_3d, record_nvfp4_moe_3d_pair,
};

use crate::next_gen_runtime::abi::{
    Buffer1Header, Buffer2Header, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS,
    PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_SPLIT_K_PASS1, PC_FLAG_KULISCH_SLOT_1,
    PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT, PC_FLAG_RESET_NONFINITE_INDIRECT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, plan_mode_a_swar_coop_split_k,
    record_batched_kulisch_indirects, record_stage_a_bf16, KulischLaneLease, MatrixDispatchScratch,
    VerifyStageFilter, KULISCH_COLD_LANES, STAGE_A_BLK_STRIDE_BYTES,
};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, record_subtractive_seven_octave_stage_a_slice_pass,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

/// Dedicated `112 B` (`28 x u32 <= 128 B`) push constants matching `Nvfp4Delta4PushConstants`
/// in `gpu_vulkan/next_gen/nvfp4/include/nvfp4_e2m1_delta4_scales_abi.glsl` word-for-word.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct Nvfp4Delta4PushConstants {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub num_blk64: u32,

    pub flags: u32,
    pub split_k_slices: u32,
    pub split_k_tiles_per_slice: u32,
    pub num_experts_or_survivors: u32,

    pub buf1_tiles_data_u32: u32,
    pub wide_scale_bitmap_u32: u32,
    pub wide_scale_table_u32: u32,
    pub wide_scale_exception_count: u32,

    pub buf2_tiles_data_u32: u32,
    pub weight_global_scale_inv_f32_bits: u32,
    pub act_b1_or_rem_u32: u32,
    pub act_x_t_u32: u32,

    pub out_row_stride_u32: u32,
    pub bias_word_offset: u32,
    pub activation_pair_index: u32,
    pub moe_expert_desc_u32: u32,

    pub num_m_tiles: u32,
    pub recip_num_blk64_mul: u32,
    pub recip_num_blk64_shift: u32,
    pub nvfp4_header_flags: u32,

    pub funnel_norms_word_off: u32,
    pub aux_word_offset: u32,
    pub token_offset: u32,
    pub group_k_blocks: u32,
}

/// Exact zero-idle-wave (`S=32,64`) and zero-skipped-row (`S=16,32,64`) WG/SG selector
/// matching `const uint MAX_SG = 2u;` in NVFP4 Tier-A CoopMat shaders.
#[inline]
pub(crate) fn nvfp4_coop_wg_and_subgroups(ctx: &NextGenVulkanContext) -> (u32, u32, u32) {
    let cap = ctx.caps.max_compute_work_group_invocations.max(64);
    let wg = ctx.base_spec.subgroup_size.saturating_mul(2).max(64).min(cap);
    let active_sgs = (wg / ctx.base_spec.subgroup_size.max(1)).clamp(1, 2);
    let rows_per_wg = active_sgs * 16;
    (wg, active_sgs, rows_per_wg)
}

/// Return `true` when `weight` uses `FormatId::Nvfp4E2M1Delta4Scales = 9`.
#[inline]
pub fn is_nvfp4_delta4_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Nvfp4E2M1Delta4Scales
}

/// Pack `(out_dtype, act_dtype, format_id)` into push-constant `flags[11:0]`.
#[inline]
const fn pack_nvfp4_flags(out_dtype: NextGenDtype) -> u32 {
    (out_dtype.as_u32() & 0xF)
        | ((NextGenDtype::Bf16.as_u32() & 0xF) << 4)
        | ((FormatId::Nvfp4E2M1Delta4Scales.as_u32() & 0xF) << 8)
}

/// Extract NVFP4 header fields directly from the `16 x u32` `Buffer1Header` & `6 x u32` `Buffer2Header` words.
#[inline]
fn extract_nvfp4_header_fields(
    weight: &LoadedNextGenWeight,
) -> Result<(u32, u32, u32, u32, u32, u32, u32, u32, u32, u32), String> {
    let h1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing Nvfp4Delta4 Buffer1Header", weight.logical_name))?;
    let h2 = weight
        .buf2_header
        .ok_or_else(|| format!("{}: missing Nvfp4Delta4 Buffer2Header", weight.logical_name))?;
    let w1: [u32; 16] = bytemuck::cast::<Buffer1Header, [u32; 16]>(h1);
    let w2: [u32; 6] = bytemuck::cast::<Buffer2Header, [u32; 6]>(h2);
    Ok((
        w1[2],  // m_rows
        w1[3],  // k_cols
        w1[4],  // num_blk64
        w1[5],  // flags
        w1[6],  // tiles_data_word_off
        w1[7],  // wide_scale_bitmap_word_off
        w1[8],  // wide_scale_table_word_off
        w1[9],  // wide_scale_exception_count
        w1[11], // weight_global_scale_inv_f32_bits
        w2[4],  // buf2 tiles_data_word_off
    ))
}

/// Record Mode-A `N = 1` Draft GEMV for `FormatId::Nvfp4E2M1Delta4Scales` (Buffer 1 only, 3-bit Draft).
/// When `emit_barrier == false`, caller emits one shared trailing barrier across concurrent siblings.
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_draft_n1_ex(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
    emit_barrier: bool,
) -> Result<(), String> {
    let (
        orig_m,
        orig_k,
        num_blk64,
        nvfp4_flags,
        b1_tiles_off,
        bmp_off,
        tbl_off,
        exc_cnt,
        inv_s2_bits,
        _b2_tiles_off,
    ) = extract_nvfp4_header_fields(weight)?;
    let num_m_tiles = orig_m.div_ceil(16);

    let use_sdot_inline = ctx_has_int_dot(ctx);
    let (act_binding, b1_act_off, xt_act_off) = if use_sdot_inline {
        // Inline raw BF16 Draft shader: 0 Stage-A dispatch, 0 Stage-A barrier!
        (input_act, 0u32, 0u32)
    } else {
        let (b1_off, xt_off) =
            record_stage_a_bf16(ctx, rec, scratch, input_act, None, n_tokens, orig_k, false, false)?;
        (BufferBinding::whole(&scratch.sliced_act_buf), b1_off, xt_off)
    };

    let (bias_bind, bias_word_off) = bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
    let mut flags = pack_nvfp4_flags(out_dtype) | PC_FLAG_IS_MODE_A_DRAFT;
    if bias.is_some() {
        flags |= PC_FLAG_HAS_BIAS;
    }

    let shader_name = if use_sdot_inline {
        "gemv_nvfp4_draft_inline_bf16_e2m1_delta4_sdot"
    } else {
        "gemv_nvfp4_draft_e2m1_delta4_core13"
    };
    let wg_x = clamp_subtractive_wg_size(ctx, 64);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_x))?;

    let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: b1_tiles_off,
        wide_scale_bitmap_u32: bmp_off,
        wide_scale_table_u32: tbl_off,
        wide_scale_exception_count: exc_cnt,
        buf2_tiles_data_u32: 6,
        weight_global_scale_inv_f32_bits: inv_s2_bits,
        act_b1_or_rem_u32: b1_act_off,
        act_x_t_u32: xt_act_off,
        out_row_stride_u32,
        bias_word_offset: bias_word_off,
        activation_pair_index: 0,
        moe_expert_desc_u32: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        nvfp4_header_flags: nvfp4_flags,
        funnel_norms_word_off: 0,
        aux_word_offset: 0,
        token_offset,
        group_k_blocks: 1,
    });

    rec.dispatch(
        &pipe,
        &[
            BufferBinding::whole(&weight.weight_buf1),
            ctx.dummy_binding(),
            act_binding,
            bias_bind,
            output,
            ctx.dummy_binding(),
        ],
        &pc,
        num_m_tiles,
        1,
        1,
    )?;
    if emit_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record Mode-A `N = 1` Draft GEMV for `FormatId::Nvfp4E2M1Delta4Scales` (Buffer 1 only, 3-bit Draft).
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_draft_n1(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_nvfp4_draft_n1_ex(
        ctx,
        rec,
        scratch,
        weight,
        input_act,
        bias,
        output,
        n_tokens,
        token_offset,
        out_row_stride_u32,
        out_dtype,
        true,
    )
}

/// Record Exact `N = 1` Direct GEMV or `N >= 2` Verify GEMM (`CoopMat` Tier A + `OpSDot`/`SWAR` Tier B/C)
/// for `FormatId::Nvfp4E2M1Delta4Scales = 9`.
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_verify(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
    stage_filter: VerifyStageFilter,
) -> Result<(), String> {
    record_nvfp4_verify_ex(
        ctx,
        rec,
        scratch,
        weight,
        input_act,
        bias,
        output,
        n_tokens,
        token_offset,
        out_row_stride_u32,
        out_dtype,
        stage_filter,
        true,
    )
}

struct PendingNvfp4DenseCold {
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    input_act: BufferBinding,
    bias_binding: BufferBinding,
    output_buf: BufferBinding,
    push_constants: MatrixPushConstants,
    kulisch_lane: KulischLaneLease,
}

/// Dispatch one or more `epilogue_nvfp4_kulisch_cold_e2m1_delta4_core13` (`LayoutB`, `WG=64`)
/// indirect failovers sharing a single `compute_to_indirect` and optional
/// `compute_and_indirect_read_to_compute` barrier pair.
fn record_nvfp4_dense_cold_indirects(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[PendingNvfp4DenseCold],
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_nvfp4_kulisch_cold_e2m1_delta4_core13",
        NextGenLayoutKind::LayoutB,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    record_batched_kulisch_indirects(rec, pending_items, emit_trailing_barrier, |rec, item| {
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                item.weight_buf1,
                item.weight_buf2,
                item.input_act,
                item.bias_binding,
                item.output_buf,
                item.kulisch_lane.worklist_binding,
            ],
            &item.push_constants,
            item.kulisch_lane.indirect_buffer,
            item.kulisch_lane.indirect_offset,
        )
    })
}

/// Dispatch one `LayoutE` NVFP4 direct producer (`gemv_nvfp4_direct_e2m1_delta4_{sdot,core13}`
/// at `N == 1`, or `gemm_nvfp4_verify_e2m1_delta4_sdot` at `2 <= N <= 16` with `OpSDot`) bound
/// to `kulisch_lane` and return its pending cold-Kulisch indirect descriptor.
#[allow(clippy::too_many_arguments)]
fn dispatch_nvfp4_direct_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
    kulisch_lane: KulischLaneLease,
) -> Result<PendingNvfp4DenseCold, String> {
    let (
        orig_m,
        orig_k,
        num_blk64,
        nvfp4_flags,
        b1_tiles_off,
        bmp_off,
        tbl_off,
        exc_cnt,
        inv_s2_bits,
        buf2_tiles_off,
    ) = extract_nvfp4_header_fields(weight)?;
    let buf2 = weight
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", weight.logical_name))?;
    let num_m_tiles = orig_m.div_ceil(16);
    let (bias_bind, bias_word_off) = bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
    let mut flags = pack_nvfp4_flags(out_dtype) | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
    if bias.is_some() {
        flags |= PC_FLAG_HAS_BIAS;
    }

    let (shader_name, act_binding, b1_act_off, xt_act_off, grid_z) = if n_tokens == 1 {
        if ctx_has_int_dot(ctx) {
            (
                "gemv_nvfp4_direct_e2m1_delta4_sdot",
                input_act,
                0u32,
                0u32,
                1u32,
            )
        } else {
            let (b1_off, xt_off) =
                record_stage_a_bf16(ctx, rec, scratch, input_act, None, 1, orig_k, false, false)?;
            (
                "gemv_nvfp4_direct_e2m1_delta4_core13",
                BufferBinding::whole(&scratch.sliced_act_buf),
                b1_off,
                xt_off,
                1u32,
            )
        }
    } else {
        let (b1_off, xt_off) = record_stage_a_bf16(
            ctx, rec, scratch, input_act, None, n_tokens, orig_k, false, false,
        )?;
        (
            "gemm_nvfp4_verify_e2m1_delta4_sdot",
            BufferBinding::whole(&scratch.sliced_act_buf),
            b1_off,
            xt_off,
            n_tokens.div_ceil(4).max(1),
        )
    };

    let wg_x = clamp_subtractive_wg_size(ctx, 128);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutE, Some(wg_x))?;
    let push_constants: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: b1_tiles_off,
        wide_scale_bitmap_u32: bmp_off,
        wide_scale_table_u32: tbl_off,
        wide_scale_exception_count: exc_cnt,
        buf2_tiles_data_u32: buf2_tiles_off,
        weight_global_scale_inv_f32_bits: inv_s2_bits,
        act_b1_or_rem_u32: b1_act_off,
        act_x_t_u32: xt_act_off,
        out_row_stride_u32,
        bias_word_offset: bias_word_off,
        activation_pair_index: 0,
        moe_expert_desc_u32: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        nvfp4_header_flags: nvfp4_flags,
        funnel_norms_word_off: 0,
        aux_word_offset: 0,
        token_offset,
        group_k_blocks: 1,
    });
    let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
    let weight_buf2 = BufferBinding::whole(buf2);
    rec.dispatch(
        &pipe,
        &[
            weight_buf1,
            weight_buf2,
            act_binding,
            bias_bind,
            output,
            ctx.dummy_binding(),
            kulisch_lane.producer_binding,
        ],
        &push_constants,
        num_m_tiles,
        1,
        grid_z,
    )?;
    Ok(PendingNvfp4DenseCold {
        weight_buf1,
        weight_buf2,
        input_act,
        bias_binding: bias_bind,
        output_buf: output,
        push_constants,
        kulisch_lane,
    })
}

/// Record concurrent NVFP4 sibling projections (`q/k/v` or `gate/up`) sharing `input_act` with
/// batched 4-lane cold-Kulisch indirect failovers (`chunks(KULISCH_COLD_LANES)`).
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_act: BufferBinding,
    n_tokens: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if siblings.is_empty() {
        return Ok(());
    }
    if is_mode_a_draft {
        for &(weight, bias_opt, output) in siblings {
            let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                weight.orig_shape[0] as u32
            } else {
                weight.orig_shape[0].div_ceil(2) as u32
            };
            record_nvfp4_draft_n1_ex(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias_opt.map(|binding| (binding, 0u32)),
                output,
                n_tokens,
                0,
                out_stride_u32,
                out_dtype,
                false,
            )?;
        }
        rec.compute_barrier();
        return Ok(());
    }

    let can_batch_direct = n_tokens == 1 || (n_tokens <= 16 && ctx_has_int_dot(ctx));
    if can_batch_direct {
        let needs_stage_a =
            (n_tokens == 1 && !ctx_has_int_dot(ctx)) || (n_tokens >= 2 && ctx_has_int_dot(ctx));
        if needs_stage_a {
            let first_k = siblings[0].0.orig_shape[1] as u32;
            let _ = record_stage_a_bf16(
                ctx, rec, scratch, input_act, None, n_tokens, first_k, false, false,
            )?;
        }
        for chunk in siblings.chunks(KULISCH_COLD_LANES) {
            let mut pending_cold = Vec::with_capacity(chunk.len());
            for (lane_index, &(weight, bias_opt, output)) in chunk.iter().enumerate() {
                let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                    weight.orig_shape[0] as u32
                } else {
                    weight.orig_shape[0].div_ceil(2) as u32
                };
                let kulisch_lane = scratch.lease_kulisch_lane(lane_index);
                let pending = dispatch_nvfp4_direct_producer(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    input_act,
                    bias_opt.map(|binding| (binding, 0u32)),
                    output,
                    n_tokens,
                    0,
                    out_stride_u32,
                    out_dtype,
                    kulisch_lane,
                )?;
                pending_cold.push(pending);
            }
            record_nvfp4_dense_cold_indirects(ctx, rec, &pending_cold, true)?;
        }
        return Ok(());
    }

    let can_coop = n_tokens > 16
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
        && matches!(
            (ctx.base_spec.cm_m, ctx.base_spec.cm_n, ctx.base_spec.cm_k),
            (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
        );
    let first_k = siblings[0].0.orig_shape[1] as u32;
    let shared_k_and_valid = siblings.len() > 1
        && siblings.iter().all(|(w, _, _)| {
            w.orig_shape[1] as u32 == first_k
                && w.buf1_header.is_some()
                && w.buf2_header.is_some()
                && w.weight_buf2.is_some()
        });

    if can_coop && shared_k_and_valid {
        let (coop_wg, active_sgs, rows_per_wg) = nvfp4_coop_wg_and_subgroups(ctx);
        let num_token_tiles = n_tokens.div_ceil(16).max(1);
        let partials_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
        let partials_cap = scratch.splitk_partials_buf.byte_len;
        let coop_pipe = ctx.load_pipeline(
            "gemm_nvfp4_verify_e2m1_delta4_coop",
            NextGenLayoutKind::LayoutB,
            Some(coop_wg),
        )?;
        let fixup_wg = clamp_subtractive_wg_size(ctx, 64);
        let fixup_pipe = ctx.load_pipeline(
            "epilogue_nvfp4_nonfinite_ieee754_core13",
            NextGenLayoutKind::LayoutB,
            Some(fixup_wg),
        )?;
        let ep_wg = clamp_subtractive_wg_size(ctx, 64);
        let ep_pipe = ctx.load_pipeline(
            "epilogue_nvfp4_splitk_scale_rne_core13",
            NextGenLayoutKind::LayoutB,
            Some(ep_wg),
        )?;

        struct PreparedNvfp4CoopSibling {
            weight_buf1: BufferBinding,
            weight_buf2: BufferBinding,
            bias_bind: BufferBinding,
            output: BufferBinding,
            partials_slice: BufferBinding,
            orig_m: u32,
            orig_k: u32,
            num_blk64: u32,
            nvfp4_flags: u32,
            b1_tiles_off: u32,
            bmp_off: u32,
            tbl_off: u32,
            exc_cnt: u32,
            inv_s2_bits: u32,
            buf2_tiles_off: u32,
            num_m_tiles: u32,
            out_row_stride_u32: u32,
            bias_word_off: u32,
            base_flags: u32,
            sk_slices: u32,
            sk_tiles_per_slice: u32,
            aligned_bytes: usize,
            pass1_pc: MatrixPushConstants,
        }

        for chunk in siblings.chunks(KULISCH_COLD_LANES) {
            if chunk.len() == 1 {
                let (weight, bias_opt, output) = chunk[0];
                let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                    weight.orig_shape[0] as u32
                } else {
                    weight.orig_shape[0].div_ceil(2) as u32
                };
                record_nvfp4_verify_ex(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    input_act,
                    bias_opt.map(|binding| (binding, 0u32)),
                    output,
                    n_tokens,
                    0,
                    out_stride_u32,
                    out_dtype,
                    VerifyStageFilter::All,
                    true,
                )?;
                continue;
            }

            let chunk_sum_wg_x: u32 = chunk
                .iter()
                .map(|(w, _, _)| (w.orig_shape[0] as u32).div_ceil(rows_per_wg).max(1))
                .sum();
            let per_sib_budget = partials_cap / chunk.len();
            let mut prepared: Vec<PreparedNvfp4CoopSibling> = Vec::with_capacity(chunk.len());
            let mut total_partials_bytes = 0usize;
            for &(weight, bias_opt, output) in chunk {
                let (
                    orig_m,
                    orig_k,
                    num_blk64,
                    nvfp4_flags,
                    b1_tiles_off,
                    bmp_off,
                    tbl_off,
                    exc_cnt,
                    inv_s2_bits,
                    buf2_tiles_off,
                ) = extract_nvfp4_header_fields(weight)?;
                let buf2 = weight
                    .weight_buf2
                    .as_ref()
                    .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", weight.logical_name))?;
                let out_row_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                    orig_m
                } else {
                    orig_m.div_ceil(2)
                };
                let (sk_slices, sk_tiles_per_slice) = plan_mode_a_swar_coop_split_k(
                    orig_m,
                    orig_k,
                    n_tokens,
                    active_sgs,
                    ctx.estimated_compute_units(),
                    chunk_sum_wg_x,
                    1,
                    per_sib_budget,
                )
                .map(|(slices, tiles_per, _)| (slices, tiles_per))
                .unwrap_or((1u32, num_blk64));
                let aligned_bytes = (sk_slices.max(1) as usize)
                    .saturating_mul(orig_m as usize)
                    .saturating_mul(n_tokens as usize)
                    .saturating_mul(16)
                    .max(partials_align)
                    .div_ceil(partials_align)
                    .saturating_mul(partials_align);
                total_partials_bytes = total_partials_bytes.saturating_add(aligned_bytes);
                let (bias_bind, bias_word_off) = bias_opt
                    .map(|binding| (binding, 0u32))
                    .unwrap_or_else(|| (ctx.dummy_binding(), 0));
                let mut base_flags = pack_nvfp4_flags(out_dtype);
                if bias_opt.is_some() {
                    base_flags |= PC_FLAG_HAS_BIAS;
                }
                prepared.push(PreparedNvfp4CoopSibling {
                    weight_buf1: BufferBinding::whole(&weight.weight_buf1),
                    weight_buf2: BufferBinding::whole(buf2),
                    bias_bind,
                    output,
                    partials_slice: ctx.dummy_binding(),
                    orig_m,
                    orig_k,
                    num_blk64,
                    nvfp4_flags,
                    b1_tiles_off,
                    bmp_off,
                    tbl_off,
                    exc_cnt,
                    inv_s2_bits,
                    buf2_tiles_off,
                    num_m_tiles: orig_m.div_ceil(16),
                    out_row_stride_u32,
                    bias_word_off,
                    base_flags,
                    sk_slices,
                    sk_tiles_per_slice,
                    aligned_bytes,
                    pass1_pc: MatrixPushConstants::default(),
                });
            }

            if total_partials_bytes > partials_cap {
                total_partials_bytes = 0;
                for item in &mut prepared {
                    item.sk_slices = 1;
                    item.sk_tiles_per_slice = item.num_blk64;
                    item.aligned_bytes = (item.orig_m as usize)
                        .saturating_mul(n_tokens as usize)
                        .saturating_mul(16)
                        .max(partials_align)
                        .div_ceil(partials_align)
                        .saturating_mul(partials_align);
                    total_partials_bytes = total_partials_bytes.saturating_add(item.aligned_bytes);
                }
            }

            if total_partials_bytes > partials_cap {
                for &(weight, bias_opt, output) in chunk {
                    let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
                        weight.orig_shape[0] as u32
                    } else {
                        weight.orig_shape[0].div_ceil(2) as u32
                    };
                    record_nvfp4_verify_ex(
                        ctx,
                        rec,
                        scratch,
                        weight,
                        input_act,
                        bias_opt.map(|binding| (binding, 0u32)),
                        output,
                        n_tokens,
                        0,
                        out_stride_u32,
                        out_dtype,
                        VerifyStageFilter::All,
                        true,
                    )?;
                }
                continue;
            }

            let first_num_blk64 = prepared[0].num_blk64;
            let act_records_bytes = (n_tokens as usize)
                .saturating_mul(first_num_blk64 as usize)
                .saturating_mul(STAGE_A_BLK_STRIDE_BYTES);
            let act_btile_base_u32 = (((act_records_bytes + 255) & !255) / 4) as u32;

            scratch.stage_a_done.clear();
            record_subtractive_seven_octave_stage_a_slice_pass(
                ctx,
                rec,
                input_act,
                None,
                BufferBinding::whole(&scratch.sliced_act_buf),
                BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                n_tokens,
                first_k,
                act_btile_base_u32,
                0,
                1,
                ACT_LAYOUT_MODE_STANDARD_A0_A1,
                false,
                NextGenDtype::Bf16,
            )?;
            rec.compute_barrier();

            let sliced_act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
            let nonfinite_indirect_binding =
                BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf);
            let dummy_binding = ctx.dummy_binding();
            let mut partials_offset = 0usize;
            for item in &mut prepared {
                item.partials_slice = BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    partials_offset as u64,
                    item.aligned_bytes as u64,
                );
                partials_offset = partials_offset.saturating_add(item.aligned_bytes);
                let mut pass1_flags = item.base_flags;
                if item.sk_slices > 1 {
                    pass1_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                }
                item.pass1_pc = bytemuck::cast(Nvfp4Delta4PushConstants {
                    m: item.orig_m,
                    n: n_tokens,
                    k: item.orig_k,
                    num_blk64: item.num_blk64,
                    flags: pass1_flags
                        | (ACT_LAYOUT_MODE_STANDARD_A0_A1 << PC_FLAG_ACT_LAYOUT_MODE_SHIFT),
                    split_k_slices: item.sk_slices,
                    split_k_tiles_per_slice: item.sk_tiles_per_slice,
                    num_experts_or_survivors: 1,
                    buf1_tiles_data_u32: item.b1_tiles_off,
                    wide_scale_bitmap_u32: item.bmp_off,
                    wide_scale_table_u32: item.tbl_off,
                    wide_scale_exception_count: item.exc_cnt,
                    buf2_tiles_data_u32: item.buf2_tiles_off,
                    weight_global_scale_inv_f32_bits: item.inv_s2_bits,
                    act_b1_or_rem_u32: act_btile_base_u32,
                    act_x_t_u32: 0,
                    out_row_stride_u32: item.out_row_stride_u32,
                    bias_word_offset: item.bias_word_off,
                    activation_pair_index: 0,
                    moe_expert_desc_u32: 0,
                    num_m_tiles: item.num_m_tiles,
                    recip_num_blk64_mul: 0,
                    recip_num_blk64_shift: 0,
                    nvfp4_header_flags: item.nvfp4_flags,
                    funnel_norms_word_off: 0,
                    aux_word_offset: 0,
                    token_offset: 0,
                    group_k_blocks: 1,
                });
                let wg_x_groups = item.orig_m.div_ceil(rows_per_wg);
                rec.dispatch(
                    &coop_pipe,
                    &[
                        item.weight_buf1,
                        item.weight_buf2,
                        sliced_act_binding,
                        nonfinite_indirect_binding,
                        item.partials_slice,
                        dummy_binding,
                    ],
                    &item.pass1_pc,
                    wg_x_groups,
                    item.sk_slices,
                    num_token_tiles,
                )?;
            }
            rec.compute_to_indirect_barrier();

            let nf_slot_binding = scratch.nonfinite_indirect_slot_binding(0);
            let nf_indirect_buf = scratch.subtractive_nonfinite_indirect_buf.raw_buffer();
            let nf_indirect_off = scratch.nonfinite_indirect_slot_offset(0);
            let chunk_consumers = chunk.len() as u32;
            for item in &prepared {
                let mut fixup_pc = item.pass1_pc;
                fixup_pc.flags |= PC_FLAG_RESET_NONFINITE_INDIRECT
                    | (chunk_consumers << PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT);
                rec.dispatch_indirect_raw_pc(
                    &fixup_pipe,
                    &[
                        item.weight_buf1,
                        item.weight_buf2,
                        input_act,
                        sliced_act_binding,
                        item.partials_slice,
                        nf_slot_binding,
                    ],
                    bytemuck::bytes_of(&fixup_pc),
                    nf_indirect_buf,
                    nf_indirect_off,
                )?;
            }
            rec.compute_and_indirect_read_to_compute_barrier();

            let mut pending_cold = Vec::with_capacity(prepared.len());
            for (lane_index, item) in prepared.iter().enumerate() {
                let kulisch_lane = scratch.lease_kulisch_lane(lane_index);
                let ep_flags = item.base_flags | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                let ep_pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                    m: item.orig_m,
                    n: n_tokens,
                    k: item.orig_k,
                    num_blk64: item.num_blk64,
                    flags: ep_flags,
                    split_k_slices: item.sk_slices,
                    split_k_tiles_per_slice: item.sk_tiles_per_slice,
                    num_experts_or_survivors: 1,
                    buf1_tiles_data_u32: item.b1_tiles_off,
                    wide_scale_bitmap_u32: item.bmp_off,
                    wide_scale_table_u32: item.tbl_off,
                    wide_scale_exception_count: item.exc_cnt,
                    buf2_tiles_data_u32: item.buf2_tiles_off,
                    weight_global_scale_inv_f32_bits: item.inv_s2_bits,
                    act_b1_or_rem_u32: 0,
                    act_x_t_u32: 0,
                    out_row_stride_u32: item.out_row_stride_u32,
                    bias_word_offset: item.bias_word_off,
                    activation_pair_index: 0,
                    moe_expert_desc_u32: 0,
                    num_m_tiles: item.num_m_tiles,
                    recip_num_blk64_mul: 0,
                    recip_num_blk64_shift: 0,
                    nvfp4_header_flags: item.nvfp4_flags,
                    funnel_norms_word_off: 0,
                    aux_word_offset: 0,
                    token_offset: 0,
                    group_k_blocks: 1,
                });
                let wg_x = item.orig_m.div_ceil(2).div_ceil(ep_wg);
                rec.dispatch(
                    &ep_pipe,
                    &[
                        item.partials_slice,
                        dummy_binding,
                        kulisch_lane.producer_binding,
                        item.bias_bind,
                        item.output,
                        dummy_binding,
                    ],
                    &ep_pc,
                    wg_x,
                    n_tokens,
                    1,
                )?;
                pending_cold.push(PendingNvfp4DenseCold {
                    weight_buf1: item.weight_buf1,
                    weight_buf2: item.weight_buf2,
                    input_act,
                    bias_binding: item.bias_bind,
                    output_buf: item.output,
                    push_constants: ep_pc,
                    kulisch_lane,
                });
            }
            record_nvfp4_dense_cold_indirects(ctx, rec, &pending_cold, true)?;
        }
        return Ok(());
    }

    for &(weight, bias_opt, output) in siblings {
        let out_stride_u32 = if out_dtype == NextGenDtype::Fp32 {
            weight.orig_shape[0] as u32
        } else {
            weight.orig_shape[0].div_ceil(2) as u32
        };
        record_nvfp4_verify_ex(
            ctx,
            rec,
            scratch,
            weight,
            input_act,
            bias_opt.map(|binding| (binding, 0u32)),
            output,
            n_tokens,
            0,
            out_stride_u32,
            out_dtype,
            VerifyStageFilter::All,
            true,
        )?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_nvfp4_verify_ex(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
    stage_filter: VerifyStageFilter,
    emit_barrier: bool,
) -> Result<(), String> {
    let (
        orig_m,
        orig_k,
        num_blk64,
        nvfp4_flags,
        b1_tiles_off,
        bmp_off,
        tbl_off,
        exc_cnt,
        inv_s2_bits,
        buf2_tiles_off,
    ) = extract_nvfp4_header_fields(weight)?;
    let buf2 = weight
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing NVFP4 weight_buf2", weight.logical_name))?;
    let num_m_tiles = orig_m.div_ceil(16);

    let (bias_bind, bias_word_off) = bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
    let mut base_flags = pack_nvfp4_flags(out_dtype);
    if bias.is_some() {
        base_flags |= PC_FLAG_HAS_BIAS;
    }

    let run_stage_a = matches!(
        stage_filter,
        VerifyStageFilter::All | VerifyStageFilter::StageAOnly
    );
    let run_pass1 = matches!(
        stage_filter,
        VerifyStageFilter::All
            | VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
    );
    let run_pass2 = matches!(
        stage_filter,
        VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
    );

    // Fast single-dispatch Exact N = 1 Direct GEMV (inline raw BF16 on OpSDot: 0 Stage-A dispatch/barrier!)
    // paired with zero-D2H cold Kulisch indirect failover (`LayoutE`).
    if n_tokens == 1 {
        if run_pass1 {
            let kulisch_lane = scratch.lease_kulisch_lane(0);
            let pending = dispatch_nvfp4_direct_producer(
                ctx,
                rec,
                scratch,
                weight,
                input_act,
                bias,
                output,
                1,
                token_offset,
                out_row_stride_u32,
                out_dtype,
                kulisch_lane,
            )?;
            record_nvfp4_dense_cold_indirects(ctx, rec, &[pending], emit_barrier)?;
        }
        return Ok(());
    }

    // N >= 2 Verify path:
    //   - For N <= 16 (speculative burst Verify & short prefill), NVFP4 is strictly memory-bandwidth
    //     bound (`560 B/tile`). Single-pass `B0+B1+cold` `OpSDot` (`gemm_nvfp4_verify_e2m1_delta4_sdot`,
    //     `2,048 B` LDS, `Pre=55` VGPRs, `Stage A` cached across QKV/GateUp) writes BF16 directly
    //     with `0` partials and `0` epilogue pass.
    //   - For N > 16 (long prefill / compute-bound batches), dispatch `Tier A` `CoopMat`
    //     (`gemm_nvfp4_verify_e2m1_delta4_coop`) with dynamic `SpecId 0..5` multi-shape tiling.
    let can_coop = n_tokens > 16
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64)
        && matches!(
            (ctx.base_spec.cm_m, ctx.base_spec.cm_n, ctx.base_spec.cm_k),
            (16, 16, 32) | (16, 16, 16) | (8, 16, 32) | (8, 8, 32) | (8, 16, 16)
        );
    let num_token_tiles = n_tokens.div_ceil(16).max(1);
    let (coop_wg, active_sgs, rows_per_wg) = nvfp4_coop_wg_and_subgroups(ctx);
    let (sk_slices, sk_tiles_per_slice) = if can_coop {
        if let Some((slices, tiles_per, _)) = plan_mode_a_swar_coop_split_k(
            orig_m,
            orig_k,
            n_tokens,
            active_sgs,
            ctx.estimated_compute_units(),
            1,
            1,
            scratch.splitk_partials_buf.padded_bytes(),
        ) {
            (slices, tiles_per)
        } else {
            (1u32, num_blk64)
        }
    } else {
        (1u32, num_blk64)
    };

    let mut pass1_flags = base_flags;
    if sk_slices > 1 {
        pass1_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
    }

    let act_records_bytes = (n_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_BYTES);
    let act_btile_base_u32 = (((act_records_bytes + 255) & !255) / 4) as u32;

    if run_stage_a {
        if can_coop {
            scratch.stage_a_done.clear();
            record_subtractive_seven_octave_stage_a_slice_pass(
                ctx,
                rec,
                input_act,
                None,
                BufferBinding::whole(&scratch.sliced_act_buf),
                BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                n_tokens,
                orig_k,
                act_btile_base_u32,
                0,
                1,
                ACT_LAYOUT_MODE_STANDARD_A0_A1,
                false,
                NextGenDtype::Bf16,
            )?;
            rec.compute_barrier();
        } else {
            let _ =
                record_stage_a_bf16(ctx, rec, scratch, input_act, None, n_tokens, orig_k, false, false)?;
        }
    }

    if run_pass1 {
        if can_coop {
            let wg_x_groups = orig_m.div_ceil(rows_per_wg);
            let pipe = ctx.load_pipeline(
                "gemm_nvfp4_verify_e2m1_delta4_coop",
                NextGenLayoutKind::LayoutB,
                Some(coop_wg),
            )?;
            let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                m: orig_m,
                n: n_tokens,
                k: orig_k,
                num_blk64,
                flags: pass1_flags | (ACT_LAYOUT_MODE_STANDARD_A0_A1 << PC_FLAG_ACT_LAYOUT_MODE_SHIFT),
                split_k_slices: sk_slices,
                split_k_tiles_per_slice: sk_tiles_per_slice,
                num_experts_or_survivors: 1,
                buf1_tiles_data_u32: b1_tiles_off,
                wide_scale_bitmap_u32: bmp_off,
                wide_scale_table_u32: tbl_off,
                wide_scale_exception_count: exc_cnt,
                buf2_tiles_data_u32: buf2_tiles_off,
                weight_global_scale_inv_f32_bits: inv_s2_bits,
                act_b1_or_rem_u32: act_btile_base_u32,
                act_x_t_u32: 0,
                out_row_stride_u32,
                bias_word_offset: bias_word_off,
                activation_pair_index: 0,
                moe_expert_desc_u32: 0,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                nvfp4_header_flags: nvfp4_flags,
                funnel_norms_word_off: 0,
                aux_word_offset: 0,
                token_offset,
                group_k_blocks: 1,
            });
            rec.dispatch(
                &pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    BufferBinding::whole(buf2),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    ctx.dummy_binding(),
                ],
                &pc,
                wg_x_groups,
                sk_slices,
                num_token_tiles,
            )?;
            rec.compute_barrier();

            // Zero-cost indirect IEEE-754 non-finite (±Inf / NaN) fixup into Split-K slice 0
            // (0 waves launched on finite activations; self-resets indirect slot 0).
            let fixup_wg = clamp_subtractive_wg_size(ctx, 64);
            let fixup_pipe = ctx.load_pipeline(
                "epilogue_nvfp4_nonfinite_ieee754_core13",
                NextGenLayoutKind::LayoutB,
                Some(fixup_wg),
            )?;
            let mut fixup_pc = pc;
            fixup_pc.flags |= PC_FLAG_RESET_NONFINITE_INDIRECT
                | (1u32 << PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT);
            rec.dispatch_indirect_raw_pc(
                &fixup_pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    BufferBinding::whole(buf2),
                    input_act,
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    scratch.nonfinite_indirect_slot_binding(0),
                ],
                bytemuck::bytes_of(&fixup_pc),
                scratch.subtractive_nonfinite_indirect_buf.raw_buffer(),
                scratch.nonfinite_indirect_slot_offset(0),
            )?;
        } else {
            let use_sdot = ctx_has_int_dot(ctx);
            if use_sdot {
                // Fused 1-pass 16x-K-parallel 4-token-tile OpSDot Verify (`LayoutE` + cold Kulisch;
                // writes BF16 directly to output with 0 Split-K partials and 0 epilogue pass!).
                let kulisch_lane = scratch.lease_kulisch_lane(0);
                let pending = dispatch_nvfp4_direct_producer(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    input_act,
                    bias,
                    output,
                    n_tokens,
                    token_offset,
                    out_row_stride_u32,
                    out_dtype,
                    kulisch_lane,
                )?;
                record_nvfp4_dense_cold_indirects(ctx, rec, &[pending], emit_barrier)?;
                return Ok(());
            } else {
                let (b1_act_off, xt_act_off) = record_stage_a_bf16(
                    ctx, rec, scratch, input_act, None, n_tokens, orig_k, false, false,
                )?;
                let target_wg = if n_tokens <= 4 {
                    64
                } else if n_tokens <= 8 {
                    128
                } else {
                    256
                };
                let wg_x = clamp_subtractive_wg_size(ctx, target_wg);
                let pipe = ctx.load_pipeline(
                    "gemm_nvfp4_verify_e2m1_delta4_core13",
                    NextGenLayoutKind::LayoutB,
                    Some(wg_x),
                )?;
                let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
                    m: orig_m,
                    n: n_tokens,
                    k: orig_k,
                    num_blk64,
                    flags: pass1_flags,
                    split_k_slices: sk_slices,
                    split_k_tiles_per_slice: sk_tiles_per_slice,
                    num_experts_or_survivors: 1,
                    buf1_tiles_data_u32: b1_tiles_off,
                    wide_scale_bitmap_u32: bmp_off,
                    wide_scale_table_u32: tbl_off,
                    wide_scale_exception_count: exc_cnt,
                    buf2_tiles_data_u32: buf2_tiles_off,
                    weight_global_scale_inv_f32_bits: inv_s2_bits,
                    act_b1_or_rem_u32: b1_act_off,
                    act_x_t_u32: xt_act_off,
                    out_row_stride_u32,
                    bias_word_offset: bias_word_off,
                    activation_pair_index: 0,
                    moe_expert_desc_u32: 0,
                    num_m_tiles,
                    recip_num_blk64_mul: 0,
                    recip_num_blk64_shift: 0,
                    nvfp4_header_flags: nvfp4_flags,
                    funnel_norms_word_off: 0,
                    aux_word_offset: 0,
                    token_offset,
                    group_k_blocks: 1,
                });
                rec.dispatch(
                    &pipe,
                    &[
                        BufferBinding::whole(&weight.weight_buf1),
                        BufferBinding::whole(buf2),
                        BufferBinding::whole(&scratch.sliced_act_buf),
                        ctx.dummy_binding(),
                        BufferBinding::whole(&scratch.splitk_partials_buf),
                        ctx.dummy_binding(),
                    ],
                    &pc,
                    num_m_tiles,
                    sk_slices,
                    num_token_tiles,
                )?;
            }
        }
        rec.compute_barrier();
    }

    if run_pass2 {
        let ep_wg = clamp_subtractive_wg_size(ctx, 64);
        let pipe = ctx.load_pipeline(
            "epilogue_nvfp4_splitk_scale_rne_core13",
            NextGenLayoutKind::LayoutB,
            Some(ep_wg),
        )?;
        let num_pairs = orig_m.div_ceil(2);
        let wg_x = num_pairs.div_ceil(ep_wg);
        let kulisch_lane = scratch.lease_kulisch_lane(0);
        let ep_flags = base_flags | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
        let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
            m: orig_m,
            n: n_tokens,
            k: orig_k,
            num_blk64,
            flags: ep_flags,
            split_k_slices: sk_slices,
            split_k_tiles_per_slice: sk_tiles_per_slice,
            num_experts_or_survivors: 1,
            buf1_tiles_data_u32: b1_tiles_off,
            wide_scale_bitmap_u32: bmp_off,
            wide_scale_table_u32: tbl_off,
            wide_scale_exception_count: exc_cnt,
            buf2_tiles_data_u32: buf2_tiles_off,
            weight_global_scale_inv_f32_bits: inv_s2_bits,
            act_b1_or_rem_u32: 0,
            act_x_t_u32: 0,
            out_row_stride_u32,
            bias_word_offset: bias_word_off,
            activation_pair_index: 0,
            moe_expert_desc_u32: 0,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            nvfp4_header_flags: nvfp4_flags,
            funnel_norms_word_off: 0,
            aux_word_offset: 0,
            token_offset,
            group_k_blocks: 1,
        });
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&scratch.splitk_partials_buf),
                ctx.dummy_binding(),
                kulisch_lane.producer_binding,
                bias_bind,
                output,
                ctx.dummy_binding(),
            ],
            &pc,
            wg_x,
            n_tokens,
            1,
        )?;
        let pending = PendingNvfp4DenseCold {
            weight_buf1: BufferBinding::whole(&weight.weight_buf1),
            weight_buf2: BufferBinding::whole(buf2),
            input_act,
            bias_binding: bias_bind,
            output_buf: output,
            push_constants: pc,
            kulisch_lane,
        };
        record_nvfp4_dense_cold_indirects(ctx, rec, &[pending], true)?;
    }

    Ok(())
}

/// Companion VRAM buffers for an unmodified base `.safetensors` NVFP4 linear layer.
#[derive(Clone)]
pub struct Nvfp4PassthroughMeta {
    pub weight_scale: std::sync::Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>,
    pub effective_global_scale_f32_bits: u32,
    pub has_global_scale: bool,
    /// For 3D MoE passthrough: `[E]` u32 effective direct F32 global scale bits per expert.
    pub expert_global_scales: Option<std::sync::Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>>,
}

static NVFP4_PASSTHROUGH_REGISTRY: std::sync::OnceLock<
    std::sync::RwLock<std::collections::HashMap<u64, Nvfp4PassthroughMeta>>,
> = std::sync::OnceLock::new();

/// Register raw NVFP4 `.safetensors` companion buffers (`weight_scale` + global scale) for
/// pure-integer `FormatId::Passthrough` execution (`gemv_nvfp4_passthrough_core13.comp`).
pub fn register_nvfp4_passthrough(
    weight_handle: crate::backends::vulkan::loader::VkBuffer,
    meta: Nvfp4PassthroughMeta,
) {
    let map = NVFP4_PASSTHROUGH_REGISTRY
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    if let Ok(mut guard) = map.write() {
        guard.insert(weight_handle as u64, meta);
    }
}

/// Return `true` when `weight` is a base `.safetensors` NVFP4 `Passthrough` weight.
#[inline]
pub fn is_nvfp4_passthrough_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Passthrough && weight.orig_dtype == "NVFP4"
}

/// Record pure-integer base `.safetensors` NVFP4 `Passthrough` GEMV/GEMM (`0 OpTypeFloat`).
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_passthrough(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias_opt: Option<BufferBinding>,
    out_buf: BufferBinding,
    num_tokens: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let map = NVFP4_PASSTHROUGH_REGISTRY
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    let meta = map
        .read()
        .map_err(|_| "NVFP4 passthrough registry poisoned".to_string())?
        .get(&(weight.weight_buf1.raw_buffer() as u64))
        .cloned()
        .ok_or_else(|| {
            format!(
                "missing NVFP4 passthrough metadata for {}",
                weight.logical_name
            )
        })?;

    let m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
    let k = weight.orig_shape.get(1).copied().unwrap_or(0) as u32;
    let num_m_tiles = m.div_ceil(16);
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => m,
        _ => m.div_ceil(2),
    };
    let kulisch_lane = scratch.lease_kulisch_lane(0);
    let mut flags = (out_dtype.as_u32() & 0xF)
        | ((act_dtype.as_u32() & 0xF) << 4)
        | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
    if bias_opt.is_some() {
        flags |= PC_FLAG_HAS_BIAS;
    }
    let nvfp4_header_flags = if meta.has_global_scale { 1u32 << 1 } else { 0u32 };

    let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
        m,
        n: num_tokens,
        k,
        num_blk64: k.div_ceil(64),
        flags,
        weight_global_scale_inv_f32_bits: meta.effective_global_scale_f32_bits,
        out_row_stride_u32,
        num_m_tiles,
        nvfp4_header_flags,
        ..Default::default()
    });
    let wg_x = clamp_subtractive_wg_size(ctx, 128);
    let pipe = ctx.load_pipeline(
        "gemv_nvfp4_passthrough_core13",
        NextGenLayoutKind::LayoutB,
        Some(wg_x),
    )?;
    let bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        BufferBinding::whole(&meta.weight_scale),
        input_act,
        bias_opt.unwrap_or_else(|| ctx.dummy_binding()),
        out_buf,
        kulisch_lane.producer_binding,
    ];
    rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, 1, num_tokens)?;
    rec.compute_to_indirect_barrier();
    let cold_pipe = ctx.load_pipeline(
        "epilogue_nvfp4_kulisch_cold_passthrough_core13",
        NextGenLayoutKind::LayoutB,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    let cold_bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        BufferBinding::whole(&meta.weight_scale),
        input_act,
        bias_opt.unwrap_or_else(|| ctx.dummy_binding()),
        out_buf,
        kulisch_lane.worklist_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pc,
        kulisch_lane.indirect_buffer,
        kulisch_lane.indirect_offset,
    )?;
    rec.compute_and_indirect_read_to_compute_barrier();
    Ok(())
}

/// Record pure-integer base `.safetensors` 3D MoE NVFP4 `Passthrough` GEMM (`0 OpTypeFloat`).
#[allow(clippy::too_many_arguments)]
pub fn record_nvfp4_moe_3d_passthrough(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_act: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_buf: BufferBinding,
    n_assignments: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    let map = NVFP4_PASSTHROUGH_REGISTRY
        .get_or_init(|| std::sync::RwLock::new(std::collections::HashMap::new()));
    let meta = map
        .read()
        .map_err(|_| "NVFP4 passthrough registry poisoned".to_string())?
        .get(&(weight_slab.weight_buf1.raw_buffer() as u64))
        .cloned()
        .ok_or_else(|| {
            format!(
                "missing NVFP4 3D MoE passthrough metadata for {}",
                weight_slab.logical_name
            )
        })?;

    let num_rows = weight_slab.orig_shape.get(1).copied().unwrap_or(0) as u32;
    let num_cols = weight_slab.orig_shape.get(2).copied().unwrap_or(0) as u32;
    let num_m_tiles = num_rows.div_ceil(16);
    let out_row_stride_u32 = match out_dtype {
        NextGenDtype::Fp32 => num_rows,
        _ => num_rows.div_ceil(2),
    };
    let kulisch_lane = scratch.lease_kulisch_lane(0);
    let flags = (out_dtype.as_u32() & 0xF)
        | ((act_dtype.as_u32() & 0xF) << 4)
        | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
    let nvfp4_header_flags = if meta.has_global_scale && meta.expert_global_scales.is_some() {
        1u32 << 1
    } else {
        0u32
    };

    let pc: MatrixPushConstants = bytemuck::cast(Nvfp4Delta4PushConstants {
        m: num_rows,
        n: n_assignments,
        k: num_cols,
        num_blk64: num_cols.div_ceil(64),
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_cols.div_ceil(64),
        num_experts_or_survivors: weight_slab.orig_shape.first().copied().unwrap_or(1) as u32,
        buf1_tiles_data_u32: 0,
        wide_scale_bitmap_u32: 0,
        wide_scale_table_u32: 0,
        wide_scale_exception_count: 0,
        buf2_tiles_data_u32: 0,
        weight_global_scale_inv_f32_bits: meta.effective_global_scale_f32_bits,
        act_b1_or_rem_u32: 0,
        act_x_t_u32: 0,
        out_row_stride_u32,
        bias_word_offset: 0,
        activation_pair_index: 0,
        moe_expert_desc_u32: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        nvfp4_header_flags,
        funnel_norms_word_off: 0,
        aux_word_offset,
        token_offset: 0,
        group_k_blocks: 1,
    });
    let wg_x = clamp_subtractive_wg_size(ctx, 128);
    let pipe = ctx.load_pipeline(
        "moe_nvfp4_gemm_3d_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(wg_x),
    )?;
    let gscale_bind = meta
        .expert_global_scales
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        BufferBinding::whole(&meta.weight_scale),
        input_act,
        gscale_bind,
        out_buf,
        aux_routing_buf,
        kulisch_lane.producer_binding,
    ];
    rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, 1, n_assignments)?;
    rec.compute_to_indirect_barrier();
    let cold_pipe = ctx.load_pipeline(
        "epilogue_nvfp4_kulisch_cold_moe_passthrough_core13",
        NextGenLayoutKind::LayoutE,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    let cold_bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        BufferBinding::whole(&meta.weight_scale),
        input_act,
        gscale_bind,
        out_buf,
        aux_routing_buf,
        kulisch_lane.worklist_binding,
    ];
    rec.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pc,
        kulisch_lane.indirect_buffer,
        kulisch_lane.indirect_offset,
    )?;
    if emit_trailing_barrier {
        rec.compute_and_indirect_read_to_compute_barrier();
    }
    Ok(())
}

#[cfg(test)]
mod passthrough_tests {
    use super::*;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::encode_nvfp4_e2m1_delta4_tensor;
    use std::sync::Arc;

    #[test]
    fn test_gpu_gemv_nvfp4_passthrough_matches_quantized_exact() {
        let ctx = NextGenVulkanContext::new().expect("vulkan ctx");
        let m = 32usize;
        let k = 256usize;
        let mut rng = 0x5151_A2A2u64;
        let mut next = || -> u64 {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            rng
        };

        let mut raw_packed = vec![0u8; m * (k / 2)];
        for b in &mut raw_packed {
            *b = (next() >> 24) as u8;
        }
        // Valid finite F8_E4M3 scales (avoid NaN 0x7F / 0xFF).
        let mut raw_scales = vec![0u8; m * (k / 16)];
        for s in &mut raw_scales {
            let mut v = ((next() >> 32) as u8) & 0x7F;
            if v == 0x7F {
                v = 0x38;
            }
            *s = v;
        }
        let global_scale_direct = 0.25f32;
        let global_scale_inv = 1.0f32 / global_scale_direct;

        // 1. Base unmodified NVFP4 Passthrough weight
        let w_raw_gpu = ctx.alloc_and_upload_device(&raw_packed).expect("raw w");
        let sc_raw_gpu = ctx.alloc_and_upload_device(&raw_scales).expect("raw sc");
        register_nvfp4_passthrough(
            w_raw_gpu.raw_buffer(),
            Nvfp4PassthroughMeta {
                weight_scale: Arc::new(sc_raw_gpu),
                effective_global_scale_f32_bits: global_scale_direct.to_bits(),
                has_global_scale: true,
                expert_global_scales: None,
            },
        );
        let pass_weight = LoadedNextGenWeight {
            logical_name: "test_nvfp4_passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![m, k],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(w_raw_gpu),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        // 2. Quantized u32 NVFP4 weight encoded from the EXACT same raw tensors
        let enc = encode_nvfp4_e2m1_delta4_tensor(
            &raw_packed,
            &raw_scales,
            m,
            k,
            Some(global_scale_inv.to_bits()),
        )
        .expect("encode nvfp4");
        let b1_gpu = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&enc.weight_buf1_u32))
            .expect("b1 gpu");
        let b2_gpu = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&enc.weight_buf2_u32))
            .expect("b2 gpu");
        let h1: Buffer1Header =
            *bytemuck::from_bytes(bytemuck::cast_slice(&enc.weight_buf1_u32[..16]));
        let h2: Buffer2Header =
            *bytemuck::from_bytes(bytemuck::cast_slice(&enc.weight_buf2_u32[..6]));
        let quant_weight = LoadedNextGenWeight {
            logical_name: "test_nvfp4_quant".to_string(),
            format_id: FormatId::Nvfp4E2M1Delta4Scales,
            orig_dtype: "NVFP4".to_string(),
            orig_shape: vec![m, k],
            buf1_header: Some(h1),
            buf2_header: Some(h2),
            weight_buf1: Arc::new(b1_gpu),
            weight_buf2: Some(Arc::new(b2_gpu)),
            column_shift_buf: None,
            paired_perm_group: None,
        };

        // 3. Random BF16 input vector
        let mut x_bf16 = Vec::with_capacity(k);
        for _ in 0..k {
            let v = (((next() & 0xFF) as f32) - 128.0) / 64.0;
            x_bf16.push((v.to_bits() >> 16) as u16);
        }
        let x_gpu = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
            .expect("x gpu");
        let out_pass = ctx.allocator.alloc_device_buffer(256).expect("out pass");
        let out_quant = ctx.allocator.alloc_device_buffer(256).expect("out quant");
        let mut scratch =
            MatrixDispatchScratch::allocate(&ctx, 4, k as u32, m as u32).expect("scratch");

        let mut rec = ctx.begin_recording(true).expect("rec");
        record_nvfp4_passthrough(
            &ctx,
            &mut rec,
            &mut scratch,
            &pass_weight,
            BufferBinding::whole(&x_gpu),
            None,
            BufferBinding::whole(&out_pass),
            1,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )
        .expect("record nvfp4 passthrough");
        record_nvfp4_verify(
            &ctx,
            &mut rec,
            &mut scratch,
            &quant_weight,
            BufferBinding::whole(&x_gpu),
            None,
            BufferBinding::whole(&out_quant),
            1,
            0,
            (m as u32).div_ceil(2),
            NextGenDtype::Bf16,
            VerifyStageFilter::All,
        )
        .expect("record nvfp4 quant");
        ctx.submit_and_wait(&rec.finish().expect("finish"))
            .expect("submit");

        let pass_bytes = ctx.download_from_device(&out_pass, 0, m * 2).expect("dl pass");
        let quant_bytes = ctx.download_from_device(&out_quant, 0, m * 2).expect("dl quant");
        let pass_u16: &[u16] = bytemuck::cast_slice(&pass_bytes);
        let quant_u16: &[u16] = bytemuck::cast_slice(&quant_bytes);
        assert_eq!(
            pass_u16, quant_u16,
            "NVFP4 pure-integer passthrough must match quantized u32 NVFP4 bit-for-bit"
        );
    }

    #[test]
    fn test_gpu_nonfinite_ieee754_nvfp4_int8_gptq_verify() {
        use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
            encode_gptq_int4_split_core, GptqInt4RawInput,
        };
        use crate::next_gen_codec::int8_split_draft::encode_int8_split_draft_tensor;
        use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::encode_nvfp4_e2m1_delta4_tensor;
        use crate::next_gen_runtime::gptq_int4_split_three_bit_core::{
            record_gptq_int4_linear, register_gptq_headers,
        };
        use crate::next_gen_runtime::int8_split_draft::record_int8_split_draft_verify;
        use std::sync::Arc;

        let ctx = match NextGenVulkanContext::new() {
            Ok(c) => c,
            Err(_) => return,
        };
        let is_bf16_nan = |b: u16| (b & 0x7FFF) > 0x7F80;
        let bf16_of = |v: f32| (v.to_bits() >> 16) as u16;
        const POS_INF: u16 = 0x7F80;
        const NEG_INF: u16 = 0xFF80;
        const QNAN: u16 = 0x7FC0;

        let m = 16usize;
        let k = 64usize;

        // --- 1. NVFP4 Tier-A CoopMat Verify (N = 18 > 16) + self-reset finite re-check ---
        {
            let mut raw_packed = vec![0u8; m * (k / 2)];
            let mut raw_scales = vec![0x38u8; m * (k / 16)]; // F8_E4M3 1.0
            let set_nib = |buf: &mut [u8], r: usize, c: usize, nib: u8| {
                let idx = r * (k / 2) + (c / 2);
                if (c & 1) == 0 {
                    buf[idx] = (buf[idx] & 0xF0) | (nib & 0x0F);
                } else {
                    buf[idx] = (buf[idx] & 0x0F) | ((nib & 0x0F) << 4);
                }
            };
            // Row 0: col0=+1.0 (nib=2), col1=0.0
            set_nib(&mut raw_packed, 0, 0, 2);
            // Row 1: col0=-1.0 (nib=10), col1=+1.0 (nib=2)
            set_nib(&mut raw_packed, 1, 0, 10);
            set_nib(&mut raw_packed, 1, 1, 2);
            // Row 2: col0=0.0, col1=+1.0 (nib=2)
            set_nib(&mut raw_packed, 2, 1, 2);
            // Row 3: col0=+1.0, col1=-1.0
            set_nib(&mut raw_packed, 3, 0, 2);
            set_nib(&mut raw_packed, 3, 1, 10);
            // Row 4: col0=+1.0 with zero scale on group 0 -> 0 * +Inf = NaN
            set_nib(&mut raw_packed, 4, 0, 2);
            raw_scales[4 * (k / 16)] = 0x00;
            // Row 5: col0=+1.0, col1=+1.0 -> +Inf + +Inf = +Inf on tok2
            set_nib(&mut raw_packed, 5, 0, 2);
            set_nib(&mut raw_packed, 5, 1, 2);
            for r in 6..m {
                set_nib(&mut raw_packed, r, 0, 2);
            }
            let enc = encode_nvfp4_e2m1_delta4_tensor(
                &raw_packed,
                &raw_scales,
                m,
                k,
                Some(1.0f32.to_bits()),
            )
            .expect("encode nvfp4");
            let b1 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.weight_buf1_u32))
                .expect("nvfp4 b1");
            let b2 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.weight_buf2_u32))
                .expect("nvfp4 b2");
            let h1: Buffer1Header =
                *bytemuck::from_bytes(bytemuck::cast_slice(&enc.weight_buf1_u32[..16]));
            let h2: Buffer2Header =
                *bytemuck::from_bytes(bytemuck::cast_slice(&enc.weight_buf2_u32[..6]));
            let weight = LoadedNextGenWeight {
                logical_name: "nvfp4_nf_test".to_string(),
                format_id: FormatId::Nvfp4E2M1Delta4Scales,
                orig_dtype: "NVFP4".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(h1),
                buf2_header: Some(h2),
                weight_buf1: Arc::new(b1),
                weight_buf2: Some(Arc::new(b2)),
                column_shift_buf: None,
                paired_perm_group: None,
            };

            let n = 18usize;
            let mut x_bf16 = vec![0u16; n * k];
            // Tok 0: finite
            x_bf16[0 * k + 0] = bf16_of(2.0);
            x_bf16[0 * k + 1] = bf16_of(3.0);
            // Tok 1: col0 = +Inf
            x_bf16[1 * k + 0] = POS_INF;
            // Tok 2: col0 = +Inf, col1 = +Inf
            x_bf16[2 * k + 0] = POS_INF;
            x_bf16[2 * k + 1] = POS_INF;
            // Tok 3: col0 = qNaN
            x_bf16[3 * k + 0] = QNAN;
            // Tok 4..17: finite col0 = 1.0
            for t in 4..n {
                x_bf16[t * k + 0] = bf16_of(1.0);
            }
            let x_gpu = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .expect("x gpu");
            let out_gpu = ctx
                .allocator
                .alloc_device_buffer(n * m * 2 + 256)
                .expect("out gpu");
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32)
                    .expect("scratch");

            let mut rec = ctx.begin_recording(true).expect("rec");
            record_nvfp4_verify(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_gpu),
                None,
                BufferBinding::whole(&out_gpu),
                n as u32,
                0,
                (m as u32).div_ceil(2),
                NextGenDtype::Bf16,
                VerifyStageFilter::All,
            )
            .expect("nvfp4 nf verify");
            ctx.submit_and_wait(&rec.finish().expect("finish"))
                .expect("submit");
            let out_bytes = ctx.download_from_device(&out_gpu, 0, n * m * 2).expect("dl");
            let out: &[u16] = bytemuck::cast_slice(&out_bytes);
            // Tok 0 finite
            assert_eq!(out[0 * m + 0], bf16_of(2.0), "nvfp4 tok0 row0");
            assert_eq!(out[0 * m + 1], bf16_of(1.0), "nvfp4 tok0 row1");
            assert_eq!(out[0 * m + 2], bf16_of(3.0), "nvfp4 tok0 row2");
            assert_eq!(out[0 * m + 3], bf16_of(-1.0), "nvfp4 tok0 row3");
            // Tok 1: +Inf on col0
            assert_eq!(out[1 * m + 0], POS_INF, "nvfp4 tok1 row0 +Inf");
            assert_eq!(out[1 * m + 1], NEG_INF, "nvfp4 tok1 row1 -Inf");
            assert!(is_bf16_nan(out[1 * m + 2]), "nvfp4 tok1 row2 0*Inf->NaN");
            assert!(is_bf16_nan(out[1 * m + 4]), "nvfp4 tok1 row4 0scale*Inf->NaN");
            // Tok 2: +Inf on col0 and col1 -> row0 has 0*Inf=NaN, rows 1&3 have +Inf-Inf=NaN, row5 has +Inf++Inf=+Inf
            assert!(is_bf16_nan(out[2 * m + 0]), "nvfp4 tok2 row0 +Inf+0*Inf->NaN");
            assert!(is_bf16_nan(out[2 * m + 1]), "nvfp4 tok2 row1 -Inf+Inf->NaN");
            assert!(is_bf16_nan(out[2 * m + 3]), "nvfp4 tok2 row3 +Inf-Inf->NaN");
            assert_eq!(out[2 * m + 5], POS_INF, "nvfp4 tok2 row5 +Inf++Inf=+Inf");
            // Tok 3: NaN
            for r in 0..m {
                assert!(is_bf16_nan(out[3 * m + r]), "nvfp4 tok3 row{r} NaN");
            }
            // Tok 4 finite untouched
            assert_eq!(out[4 * m + 0], bf16_of(1.0), "nvfp4 tok4 row0");
            assert_eq!(out[4 * m + 1], bf16_of(-1.0), "nvfp4 tok4 row1");

            // Re-run all-finite on same scratch to confirm indirect slot self-reset
            let mut x_fin = vec![0u16; n * k];
            for t in 0..n {
                x_fin[t * k + 0] = bf16_of(2.0);
            }
            let x_fin_gpu = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_fin))
                .expect("x fin");
            let mut rec2 = ctx.begin_recording(true).expect("rec2");
            record_nvfp4_verify(
                &ctx,
                &mut rec2,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_fin_gpu),
                None,
                BufferBinding::whole(&out_gpu),
                n as u32,
                0,
                (m as u32).div_ceil(2),
                NextGenDtype::Bf16,
                VerifyStageFilter::All,
            )
            .expect("nvfp4 fin verify");
            ctx.submit_and_wait(&rec2.finish().expect("finish2"))
                .expect("submit2");
            let out_bytes2 = ctx.download_from_device(&out_gpu, 0, n * m * 2).expect("dl2");
            let out2: &[u16] = bytemuck::cast_slice(&out_bytes2);
            assert_eq!(out2[1 * m + 0], bf16_of(2.0), "nvfp4 reset tok1 row0");
            assert_eq!(out2[1 * m + 1], bf16_of(-2.0), "nvfp4 reset tok1 row1");
            assert_eq!(out2[1 * m + 2], bf16_of(0.0), "nvfp4 reset tok1 row2");
        }

        // --- 2. INT8 Split-Draft Verify (N = 2) ---
        {
            let mut w_i8 = vec![0i8; m * k];
            w_i8[0 * k + 0] = 5; // (+5, +2) * +1.0
            w_i8[0 * k + 1] = 2;
            w_i8[1 * k + 0] = -5; // (-5, -2) * -1.0 -> (+5, +2)
            w_i8[1 * k + 1] = -2;
            w_i8[2 * k + 0] = 0; // 0 * +Inf -> NaN
            w_i8[3 * k + 0] = 2; // +2 and -3 -> +Inf + (-Inf) -> NaN
            w_i8[3 * k + 1] = -3;
            w_i8[4 * k + 0] = 3; // +3 * 0.0 row_scale -> +Inf * 0.0 -> NaN
            let mut row_scales_bf16 = vec![bf16_of(1.0); m];
            row_scales_bf16[1] = bf16_of(-1.0);
            row_scales_bf16[4] = bf16_of(0.0);

            let enc = encode_int8_split_draft_tensor(&w_i8, m, k, 1).expect("encode int8");
            let b1 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.buf1_words))
                .expect("i8 b1");
            let b2 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.buf2_words))
                .expect("i8 b2");
            let sc_buf = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&row_scales_bf16))
                .expect("i8 sc");
            let h1: Buffer1Header =
                *bytemuck::from_bytes(bytemuck::cast_slice(&enc.buf1_words[..16]));
            let h2: Buffer2Header =
                *bytemuck::from_bytes(bytemuck::cast_slice(&enc.buf2_words[..6]));
            let weight = LoadedNextGenWeight {
                logical_name: "int8_nf_test".to_string(),
                format_id: FormatId::Int8Centered7BitSwarTile,
                orig_dtype: "I8".to_string(),
                orig_shape: vec![m, k],
                buf1_header: Some(h1),
                buf2_header: Some(h2),
                weight_buf1: Arc::new(b1),
                weight_buf2: Some(Arc::new(b2)),
                column_shift_buf: Some(Arc::new(sc_buf)),
                paired_perm_group: None,
            };

            let n = 2usize;
            let mut x_bf16 = vec![0u16; n * k];
            x_bf16[0 * k + 0] = bf16_of(2.0);
            x_bf16[0 * k + 1] = bf16_of(1.0);
            x_bf16[1 * k + 0] = POS_INF;
            x_bf16[1 * k + 1] = POS_INF;
            let x_gpu = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                .expect("i8 x");
            let out_gpu = ctx
                .allocator
                .alloc_device_buffer(n * m * 2 + 256)
                .expect("i8 out");
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, 4, k as u32, m as u32).expect("scratch");
            let mut rec = ctx.begin_recording(true).expect("rec");
            record_int8_split_draft_verify(
                &ctx,
                &mut rec,
                &mut scratch,
                &weight,
                BufferBinding::whole(&x_gpu),
                None,
                BufferBinding::whole(&out_gpu),
                n as u32,
                0,
                (m as u32).div_ceil(2),
                NextGenDtype::Bf16,
                VerifyStageFilter::All,
            )
            .expect("i8 verify");
            ctx.submit_and_wait(&rec.finish().expect("fin")).expect("sub");
            let out_bytes = ctx.download_from_device(&out_gpu, 0, n * m * 2).expect("dl");
            let out: &[u16] = bytemuck::cast_slice(&out_bytes);
            assert_eq!(out[0 * m + 0], bf16_of(12.0), "int8 tok0 row0");
            assert_eq!(out[0 * m + 1], bf16_of(12.0), "int8 tok0 row1");
            assert_eq!(out[0 * m + 2], bf16_of(0.0), "int8 tok0 row2");
            assert_eq!(out[0 * m + 3], bf16_of(1.0), "int8 tok0 row3");
            assert_eq!(out[1 * m + 0], POS_INF, "int8 tok1 row0 +Inf");
            assert_eq!(out[1 * m + 1], POS_INF, "int8 tok1 row1 (-w)*(-s)*+Inf=+Inf");
            assert!(is_bf16_nan(out[1 * m + 2]), "int8 tok1 row2 0*Inf->NaN");
            assert!(is_bf16_nan(out[1 * m + 3]), "int8 tok1 row3 +Inf-Inf->NaN");
            assert!(is_bf16_nan(out[1 * m + 4]), "int8 tok1 row4 Inf*0scale->NaN");
        }

        // --- 3. GPTQ INT4 Exact (N = 1), Verify Tier-B (N = 2), Verify Tier-A Coop (N = 18) ---
        {
            let group_size = 64usize;
            let num_groups = k / group_size;
            let mut qweight = vec![0x8888_8888u32; (k / 8) * m]; // all q = 8 == zp -> w = 0
            let set_q = |qw: &mut [u32], r: usize, c: usize, q: u32| {
                let idx = (c / 8) * m + r;
                let sh = (c % 8) * 4;
                qw[idx] = (qw[idx] & !(0xFu32 << sh)) | ((q & 0xF) << sh);
            };
            // Row 0: col0 q=10 (w=+2), col1 q=10 (w=+2)
            set_q(&mut qweight, 0, 0, 10);
            set_q(&mut qweight, 0, 1, 10);
            // Row 1: col0 q=6 (w=-2), col1 q=6 (w=-2)
            set_q(&mut qweight, 1, 0, 6);
            set_q(&mut qweight, 1, 1, 6);
            // Row 2: col0 q=8 (w=0) -> 0 * +Inf = NaN
            // Row 3: col0 q=10 (w=+2), scale=0.0 -> 0scale * +Inf = NaN
            set_q(&mut qweight, 3, 0, 10);
            // Row 4: col0 q=10 (w=+2), col1 q=6 (w=-2) -> +Inf + (-Inf) = NaN
            set_q(&mut qweight, 4, 0, 10);
            set_q(&mut qweight, 4, 1, 6);

            let mut scales_fp16 = vec![0x3C00u16; num_groups * m]; // FP16 1.0
            scales_fp16[3] = 0x0000; // row 3 scale = 0.0
            let qzeros = vec![0x8888_8888u32; num_groups * (m / 8)]; // zp = 8 (qzeros_plus_one = false)
            let g_idx = vec![0i32; k];
            let enc = encode_gptq_int4_split_core(&GptqInt4RawInput {
                num_rows: m,
                num_cols: k,
                group_size,
                qweight_u32: &qweight,
                scales_fp16: &scales_fp16,
                qzeros_u32: &qzeros,
                g_idx_i32: &g_idx,
                bias_fp16: None,
                qzeros_plus_one: false,
                omit_inline_col_perm: false,
            })
            .expect("encode gptq");
            let b1 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.buf1_u32))
                .expect("gptq b1");
            let b2 = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&enc.buf2_u32))
                .expect("gptq b2");
            register_gptq_headers(b1.raw_buffer(), enc.buf1_header, enc.buf2_header);
            let weight = LoadedNextGenWeight {
                logical_name: "gptq_nf_test".to_string(),
                format_id: FormatId::GptqInt4SplitThreeBitCore,
                orig_dtype: "GPTQ_INT4".to_string(),
                orig_shape: vec![m, k],
                buf1_header: None,
                buf2_header: None,
                weight_buf1: Arc::new(b1),
                weight_buf2: Some(Arc::new(b2)),
                column_shift_buf: None,
                paired_perm_group: None,
            };

            for &n in &[1usize, 2usize, 18usize] {
                let mut x_bf16 = vec![0u16; n * k];
                // Tok 0: col0 = +Inf, col1 = +Inf
                x_bf16[0 * k + 0] = POS_INF;
                x_bf16[0 * k + 1] = POS_INF;
                if n >= 2 {
                    // Tok 1: finite col0 = 2.0, col1 = 1.0
                    x_bf16[1 * k + 0] = bf16_of(2.0);
                    x_bf16[1 * k + 1] = bf16_of(1.0);
                }
                let x_gpu = ctx
                    .alloc_and_upload_device(bytemuck::cast_slice(&x_bf16))
                    .expect("gptq x");
                let out_gpu = ctx
                    .allocator
                    .alloc_device_buffer(n * m * 2 + 256)
                    .expect("gptq out");
                let mut scratch =
                    MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, m as u32)
                        .expect("scratch");
                let mut rec = ctx.begin_recording(true).expect("rec");
                record_gptq_int4_linear(
                    &ctx,
                    &mut rec,
                    &weight,
                    BufferBinding::whole(&x_gpu),
                    BufferBinding::whole(&out_gpu),
                    &mut scratch,
                    n as u32,
                    NextGenDtype::Bf16,
                    NextGenDtype::Bf16,
                    0,
                    false,
                )
                .expect("gptq verify");
                ctx.submit_and_wait(&rec.finish().expect("fin")).expect("sub");
                let out_bytes = ctx.download_from_device(&out_gpu, 0, n * m * 2).expect("dl");
                let out: &[u16] = bytemuck::cast_slice(&out_bytes);
                assert_eq!(out[0 * m + 0], POS_INF, "gptq N={n} tok0 row0 +Inf");
                assert_eq!(out[0 * m + 1], NEG_INF, "gptq N={n} tok0 row1 -Inf");
                assert!(is_bf16_nan(out[0 * m + 2]), "gptq N={n} tok0 row2 0*Inf->NaN");
                assert!(is_bf16_nan(out[0 * m + 3]), "gptq N={n} tok0 row3 0scale*Inf->NaN");
                assert!(is_bf16_nan(out[0 * m + 4]), "gptq N={n} tok0 row4 +Inf-Inf->NaN");
                if n >= 2 {
                    assert_eq!(out[1 * m + 0], bf16_of(6.0), "gptq N={n} tok1 row0");
                    assert_eq!(out[1 * m + 1], bf16_of(-6.0), "gptq N={n} tok1 row1");
                    assert_eq!(out[1 * m + 2], bf16_of(0.0), "gptq N={n} tok1 row2");
                    assert_eq!(out[1 * m + 3], bf16_of(0.0), "gptq N={n} tok1 row3");
                    assert_eq!(out[1 * m + 4], bf16_of(2.0), "gptq N={n} tok1 row4");
                }
            }
        }
    }
}
