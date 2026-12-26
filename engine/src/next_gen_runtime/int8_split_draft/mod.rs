// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime Draft (`N = 1`) and Verify (`N >= 1` `CoopMat` / `Tier B/C`) dispatchers for
//! `FormatId::Int8Centered7BitSwarTile = 7` (Split-Draft `W8A8 INT8`,
//! `engine/src/next_gen_runtime/int8_split_draft/mod.rs`).
//!
//! Backed formally by `BitLock.NextGenInt8SplitDraftSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, subtractive_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1, ACT_LAYOUT_MODE_RAW_FP16_DRAFT,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS,
    PC_FLAG_HAS_ROW_SCALE, PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_SPLIT_K_PASS1,
    PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT, PC_FLAG_RESET_NONFINITE_INDIRECT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, plan_mode_a_swar_coop_split_k, record_stage_a_bf16,
    resolve_effective_group_k_blocks, MatrixDispatchScratch, VerifyStageFilter,
    STAGE_A_BLK_STRIDE_BYTES,
};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, record_subtractive_seven_octave_stage_a_slice_pass,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

pub mod moe_dispatch;
pub(crate) use moe_dispatch::{
    can_use_int8_split_draft_moe, record_int8_split_draft_moe_3d,
    record_int8_split_draft_moe_3d_pair,
};

/// Return `true` when `weight` uses `FormatId::Int8Centered7BitSwarTile` (`FormatId = 7`).
#[inline]
pub fn is_int8_split_draft_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Int8Centered7BitSwarTile
}

/// Pack `Int8SplitDraftPushConstants` into the slot-compatible `112 B` `MatrixPushConstants`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn build_int8_push_constants(
    orig_m: u32,
    n_tokens: u32,
    orig_k: u32,
    num_blk64: u32,
    flags: u32,
    split_k_slices: u32,
    split_k_tiles_per_slice: u32,
    buf1_tiles_data_u32: u32,
    buf2_esc_tile_off_u32: u32,
    buf2_esc_data_u32: u32,
    buf2_low3_data_u32: u32,
    act_btile_base_u32: u32,
    out_row_stride_u32: u32,
    bias_word_offset: u32,
    row_scale_word_offset: u32,
    num_m_tiles: u32,
    token_offset: u32,
    group_k_blocks: u32,
) -> MatrixPushConstants {
    MatrixPushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices,
        split_k_tiles_per_slice,
        num_experts_or_survivors: 1,
        buf1_tile_off_u32: 0xFFFF_FFFF,
        buf1_tiles_data_u32,
        buf1_csr_rowptr_u32: buf2_esc_tile_off_u32,
        buf1_csr_entries_u32: buf2_esc_data_u32,
        buf2_tile_off_u32: buf2_esc_tile_off_u32,
        buf2_tiles_data_u32: buf2_low3_data_u32,
        act_b1_or_rem_u32: act_btile_base_u32,
        act_xt_u32: 0,
        out_row_stride_u32,
        bias_word_offset,
        scale_word_offset: row_scale_word_offset,
        moe_expert_desc_u32: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        tensor_scale_exp_bias: 0,
        funnel_norms_word_off: 0,
        aux_word_offset: 0,
        token_offset,
        reserved_pad: group_k_blocks.max(1),
    }
}

/// Record Mode-A `N = 1` Draft GEMV for `FormatId::Int8Centered7BitSwarTile` (`4.0 bpw` Buffer 1 only).
#[allow(clippy::too_many_arguments)]
pub fn record_int8_split_draft_n1(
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
    let hdr1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing Int8SplitDraft Buffer1Header", weight.logical_name))?;
    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16);
    let num_blk64 = orig_k.div_ceil(64);

    let has_int_dot = ctx_has_int_dot(ctx);
    let use_wave32_inline = ctx.base_spec.subgroup_size == 32 && has_int_dot && (orig_k & 1) == 0;
    let has_row_scale = weight.column_shift_buf.is_some();
    let has_bias = bias.is_some();

    let mut flags = (out_dtype as u32)
        | ((NextGenDtype::Bf16 as u32) << 4)
        | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
        | PC_FLAG_IS_MODE_A_DRAFT;
    if has_row_scale {
        flags |= PC_FLAG_HAS_ROW_SCALE;
    }
    if has_bias {
        flags |= PC_FLAG_HAS_BIAS;
    }

    let act_binding = if use_wave32_inline {
        flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
        input_act
    } else {
        record_stage_a_bf16(
            ctx,
            rec,
            scratch,
            input_act,
            None,
            n_tokens,
            orig_k,
            false,
            false,
        )?;
        BufferBinding::whole(&scratch.sliced_act_buf)
    };

    let (bias_bind, bias_word_off) =
        bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
    let scale_bind = weight
        .column_shift_buf
        .as_ref()
        .map(|b| BufferBinding::whole(b))
        .unwrap_or_else(|| ctx.dummy_binding());
    let buf2_bind = weight
        .weight_buf2
        .as_ref()
        .map(|b| BufferBinding::whole(b))
        .unwrap_or_else(|| ctx.dummy_binding());

    let pc = build_int8_push_constants(
        orig_m,
        n_tokens,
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
        bias_word_off,
        0,
        num_m_tiles,
        token_offset,
        1,
    );

    let (shader_name, wg_x) = if use_wave32_inline {
        let desired_wg = if num_m_tiles >= 128 { 64u32 } else { 128u32 };
        (
            "gemv_int8_split_draft_n1",
            clamp_subtractive_wg_size(ctx, desired_wg),
        )
    } else if has_int_dot {
        (
            "gemv_int8_split_draft_n1_sdot",
            clamp_subtractive_wg_size(ctx, 128),
        )
    } else {
        (
            "gemv_int8_split_draft_n1_swar",
            clamp_subtractive_wg_size(ctx, 128),
        )
    };

    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_x))?;
    rec.dispatch(
        &pipe,
        &[
            BufferBinding::whole(&weight.weight_buf1),
            buf2_bind,
            act_binding,
            bias_bind,
            output,
            scale_bind,
        ],
        &pc,
        num_m_tiles,
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record exact pure-integer Verify (`N >= 1`) for `FormatId::Int8Centered7BitSwarTile`.
#[allow(clippy::too_many_arguments)]
pub fn record_int8_split_draft_verify(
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
    let hdr1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing Int8SplitDraft Buffer1Header", weight.logical_name))?;
    let hdr2 = weight
        .buf2_header
        .ok_or_else(|| format!("{}: missing Int8SplitDraft Buffer2Header", weight.logical_name))?;
    let buf2 = weight
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing Int8SplitDraft Buffer2", weight.logical_name))?;

    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16);
    let num_blk64 = orig_k.div_ceil(64);
    let group_k_blocks = resolve_effective_group_k_blocks(hdr1.group_k_blocks(), num_blk64);

    // Fast 1-dispatch exact pure-integer N=1 GEMV (0 Stage-A, 0 Split-K epilogue!)
    if n_tokens == 1
        && ctx.base_spec.subgroup_size == 32
        && ctx_has_int_dot(ctx)
        && (orig_k & 1) == 0
        && matches!(stage_filter, VerifyStageFilter::All)
    {
        let has_row_scale = weight.column_shift_buf.is_some();
        let has_bias = bias.is_some();
        let (bias_bind, bias_word_off) = bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
        let scale_bind = weight
            .column_shift_buf
            .as_ref()
            .map(|b| BufferBinding::whole(b))
            .unwrap_or_else(|| ctx.dummy_binding());
        let mut flags = (out_dtype as u32)
            | ((NextGenDtype::Bf16 as u32) << 4)
            | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8);
        if has_row_scale {
            flags |= PC_FLAG_HAS_ROW_SCALE;
        }
        if has_bias {
            flags |= PC_FLAG_HAS_BIAS;
        }
        let exact_pc = build_int8_push_constants(
            orig_m,
            n_tokens,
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
            bias_word_off,
            0,
            num_m_tiles,
            token_offset,
            1,
        );
        let desired_wg = if num_m_tiles <= 64 { 256u32 } else { 128u32 };
        let wg_x = clamp_subtractive_wg_size(ctx, desired_wg);
        let pipe = ctx.load_pipeline(
            "gemv_int8_split_exact_n1",
            NextGenLayoutKind::LayoutB,
            Some(wg_x),
        )?;
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&weight.weight_buf1),
                BufferBinding::whole(buf2),
                input_act,
                bias_bind,
                output,
                scale_bind,
            ],
            &exact_pc,
            num_m_tiles,
            n_tokens,
            1,
        )?;
        rec.compute_barrier();
        return Ok(());
    }

    let can_coop = ctx.profile.coop_int8_shape.is_some()
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let act_layout_mode = if can_coop && n_tokens > 8 {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    } else {
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1
    };
    let is_n16_mode = act_layout_mode == ACT_LAYOUT_MODE_STANDARD_A0_A1;
    let num_token_tiles = if is_n16_mode {
        n_tokens.div_ceil(16).max(1)
    } else {
        n_tokens.div_ceil(8).max(1)
    };

    let act_records_bytes = (n_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_BYTES);
    let act_btile_byte_off = (act_records_bytes + 255) & !255;
    let act_btile_base_u32 = (act_btile_byte_off / 4) as u32;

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

    if run_stage_a {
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
            group_k_blocks,
            act_layout_mode,
            false,
            NextGenDtype::Bf16,
        )?;
        rec.compute_barrier();
    }

    let wg_x_coop = subtractive_coop_wg_size(ctx);
    let active_sgs = subtractive_coop_active_subgroups(ctx, wg_x_coop);
    let (split_k_slices, split_k_tiles_per_slice) = if can_coop {
        let rows_per_wg = subtractive_coop_rows_per_wg(ctx, wg_x_coop);
        let concurrent_wgs_x = orig_m.div_ceil(rows_per_wg).max(1);
        if let Some((slices, tiles_per, _)) = plan_mode_a_swar_coop_split_k(
            orig_m,
            orig_k,
            n_tokens,
            active_sgs,
            ctx.estimated_compute_units(),
            concurrent_wgs_x,
            group_k_blocks,
            scratch.splitk_partials_buf.byte_len,
        ) {
            (slices, tiles_per)
        } else {
            (1u32, num_blk64)
        }
    } else {
        (1u32, num_blk64)
    };

    let has_row_scale = weight.column_shift_buf.is_some();
    let has_bias = bias.is_some();
    let (bias_bind, bias_word_off) =
        bias.unwrap_or_else(|| (ctx.dummy_binding(), 0));
    let scale_bind = weight
        .column_shift_buf
        .as_ref()
        .map(|b| BufferBinding::whole(b))
        .unwrap_or_else(|| ctx.dummy_binding());

    let esc_tile_off_u32 = hdr2.tile_off_word_off;
    let low3_data_u32 = hdr2.tiles_data_word_off;
    let esc_data_u32 = hdr2.tail_csr_rowptr_word_off;

    let mut pass1_flags = (out_dtype as u32)
        | ((NextGenDtype::Bf16 as u32) << 4)
        | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
        | (act_layout_mode << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
    if split_k_slices > 1 {
        pass1_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
    }
    if has_row_scale {
        pass1_flags |= PC_FLAG_HAS_ROW_SCALE;
    }
    if has_bias {
        pass1_flags |= PC_FLAG_HAS_BIAS;
    }

    let pass1_pc = build_int8_push_constants(
        orig_m,
        n_tokens,
        orig_k,
        num_blk64,
        pass1_flags,
        split_k_slices,
        split_k_tiles_per_slice,
        hdr1.tiles_data_word_off,
        esc_tile_off_u32,
        esc_data_u32,
        low3_data_u32,
        act_btile_base_u32,
        out_row_stride_u32,
        bias_word_off,
        0,
        num_m_tiles,
        token_offset,
        group_k_blocks,
    );

    if run_pass1 {
        if can_coop {
            let shader_name = if is_n16_mode {
                "gemm_int8_split_draft_n16_verify_coop"
            } else {
                "gemm_int8_split_draft_dual_window_verify_coop"
            };
            let rows_per_wg = subtractive_coop_rows_per_wg(ctx, wg_x_coop);
            let grid_x = orig_m.div_ceil(rows_per_wg).max(1);
            let pipe = ctx.load_pipeline(
                shader_name,
                NextGenLayoutKind::LayoutB,
                Some(wg_x_coop),
            )?;
            rec.dispatch(
                &pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    BufferBinding::whole(buf2),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    scale_bind,
                ],
                &pass1_pc,
                grid_x,
                split_k_slices,
                num_token_tiles,
            )?;
        } else {
            let shader_name = if ctx_has_int_dot(ctx) {
                "gemm_int8_split_draft_verify_sdot"
            } else {
                "gemm_int8_split_draft_verify_swar"
            };
            let wg_bc = clamp_subtractive_wg_size(ctx, 128);
            let pipe =
                ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_bc))?;
            rec.dispatch(
                &pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    BufferBinding::whole(buf2),
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    scale_bind,
                ],
                &pass1_pc,
                num_m_tiles,
                split_k_slices,
                num_token_tiles,
            )?;
        }
        rec.compute_barrier();

        // Zero-cost indirect IEEE-754 non-finite (±Inf / NaN) fixup into Split-K slice 0
        // (0 waves launched when Stage A saw only finite activations; self-resets indirect slot 0).
        let fixup_wg = clamp_subtractive_wg_size(ctx, 64);
        let fixup_pipe = ctx.load_pipeline(
            "epilogue_int8_nonfinite_ieee754",
            NextGenLayoutKind::LayoutB,
            Some(fixup_wg),
        )?;
        let mut fixup_pc = pass1_pc;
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
        rec.compute_barrier();
    }

    if run_pass2 {
        let ep_wg = clamp_subtractive_wg_size(ctx, 64);
        let items_per_tok = if out_dtype == NextGenDtype::Fp32 {
            orig_m
        } else {
            orig_m.div_ceil(2)
        };
        let ep_grid_x = items_per_tok.div_ceil(ep_wg).max(1);
        let pipe = ctx.load_pipeline(
            "epilogue_int8_splitk_scale_rne",
            NextGenLayoutKind::LayoutB,
            Some(ep_wg),
        )?;
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&scratch.splitk_partials_buf),
                ctx.dummy_binding(),
                ctx.dummy_binding(),
                bias_bind,
                output,
                scale_bind,
            ],
            &pass1_pc,
            ep_grid_x,
            n_tokens,
            1,
        )?;
        rec.compute_barrier();
    }

    Ok(())
}
