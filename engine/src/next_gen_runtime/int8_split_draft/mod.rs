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

use crate::backends::vulkan::loader::VK_WHOLE_SIZE;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1, ACT_LAYOUT_MODE_RAW_FP16_DRAFT,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS,
    PC_FLAG_HAS_ROW_SCALE, PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_SPLIT_K_PASS1,
    PC_FLAG_KULISCH_SLOT_1, PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT,
    PC_FLAG_RESET_NONFINITE_INDIRECT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, plan_mode_a_swar_coop_split_k, record_batched_kulisch_indirects,
    record_stage_a_bf16, resolve_effective_group_k_blocks, KulischLaneLease,
    MatrixDispatchScratch, VerifyStageFilter, KULISCH_COLD_LANES, STAGE_A_BLK_STRIDE_BYTES,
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

/// Pure CU-scaled Wave32 inline Draft WG size selector (`64`, `128`, or `256`).
#[inline]
pub(crate) fn select_int8_draft_wg_for_cus(
    cus: u32,
    num_m_tiles: u32,
    concurrent_m_tiles: u32,
    num_blk64: u32,
) -> u32 {
    let cus = cus.max(1);
    let eff_m_tiles = concurrent_m_tiles.max(num_m_tiles);
    if eff_m_tiles <= cus.saturating_mul(3) && num_blk64 >= 16 {
        256u32
    } else if num_m_tiles < cus.saturating_mul(6) && num_blk64 >= 8 {
        128u32
    } else {
        64u32
    }
}

/// Choose Wave32 inline Draft WG size (`64`, `128`, or `256`) scaled to GPU CU count and K depth.
#[inline]
pub(crate) fn select_int8_draft_wg(
    ctx: &NextGenVulkanContext,
    num_m_tiles: u32,
    concurrent_m_tiles: u32,
    num_blk64: u32,
) -> u32 {
    let desired = select_int8_draft_wg_for_cus(
        ctx.estimated_compute_units(),
        num_m_tiles,
        concurrent_m_tiles,
        num_blk64,
    );
    clamp_subtractive_wg_size(ctx, desired)
}

/// Pure CU-scaled exact `N = 1` GEMV WG size selector (`128` or `256`).
#[inline]
pub(crate) fn select_int8_exact_n1_wg_for_cus(
    cus: u32,
    num_m_tiles: u32,
    num_blk64: u32,
) -> u32 {
    let cus = cus.max(1);
    if num_m_tiles <= cus || (num_m_tiles <= cus.saturating_mul(2) && num_blk64 >= 16) {
        256u32
    } else {
        128u32
    }
}

/// Choose exact `N = 1` GEMV WG size (`128` or `256`) so `down_proj`/`q`/`o` (`<= 2*CUs`,
/// `num_blk64 >= 16`) split deep K across 8 Wave32 subgroups instead of 4.
#[inline]
pub(crate) fn select_int8_exact_n1_wg(
    ctx: &NextGenVulkanContext,
    num_m_tiles: u32,
    num_blk64: u32,
) -> u32 {
    let desired = select_int8_exact_n1_wg_for_cus(
        ctx.estimated_compute_units(),
        num_m_tiles,
        num_blk64,
    );
    clamp_subtractive_wg_size(ctx, desired)
}

#[inline]
fn buffer_ranges_overlap(off_a: u64, range_a: u64, off_b: u64, range_b: u64) -> bool {
    if range_a == VK_WHOLE_SIZE || range_b == VK_WHOLE_SIZE {
        return true;
    }
    let end_a = off_a.saturating_add(range_a);
    let end_b = off_b.saturating_add(range_b);
    off_a < end_b && off_b < end_a
}

/// Return `true` iff every pair of sibling output `BufferBinding`s is provably non-overlapping.
#[inline]
fn outputs_are_pairwise_disjoint(
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
) -> bool {
    for i in 0..siblings.len() {
        let a = siblings[i].2;
        for j in (i + 1)..siblings.len() {
            let b = siblings[j].2;
            if a.buffer == b.buffer && buffer_ranges_overlap(a.offset, a.range, b.offset, b.range) {
                return false;
            }
        }
    }
    true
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
        group_k_blocks: group_k_blocks.max(1),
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
    let use_inline_draft = has_int_dot && (orig_k & 1) == 0;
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

    let act_binding = if use_inline_draft {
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

    let (shader_name, wg_x) = if use_inline_draft {
        (
            "gemv_int8_split_draft_n1_sdot",
            select_int8_draft_wg(ctx, num_m_tiles, num_m_tiles, num_blk64),
        )
    } else if has_int_dot {
        (
            "gemv_int8_split_draft_n1_sdot",
            clamp_subtractive_wg_size(ctx, 128),
        )
    } else {
        (
            "gemv_int8_split_draft_n1_core13",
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
        let kulisch_lane = scratch.lease_kulisch_lane(0);
        flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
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
        let wg_x = select_int8_exact_n1_wg(ctx, num_m_tiles, num_blk64);
        let pipe = ctx.load_pipeline(
            "gemv_int8_split_exact_n1_sdot",
            NextGenLayoutKind::LayoutE,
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
                kulisch_lane.producer_binding,
            ],
            &exact_pc,
            num_m_tiles,
            n_tokens,
            1,
        )?;
        rec.compute_to_indirect_barrier();
        let cold_pipe = ctx.load_pipeline(
            "epilogue_int8_kulisch_cold_split_draft_core13",
            NextGenLayoutKind::LayoutE,
            Some(clamp_subtractive_wg_size(ctx, 64)),
        )?;
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                BufferBinding::whole(&weight.weight_buf1),
                BufferBinding::whole(buf2),
                input_act,
                scale_bind,
                output,
                bias_bind,
                kulisch_lane.worklist_binding,
            ],
            &exact_pc,
            kulisch_lane.indirect_buffer,
            kulisch_lane.indirect_offset,
        )?;
        rec.compute_and_indirect_read_to_compute_barrier();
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
                "gemm_int8_split_draft_verify_core13"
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
            "epilogue_int8_nonfinite_ieee754_core13",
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
        let kulisch_lane = scratch.lease_kulisch_lane(0);
        let mut ep_pc = pass1_pc;
        ep_pc.flags &= !PC_FLAG_KULISCH_SLOT_1;
        ep_pc.flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
        let pipe = ctx.load_pipeline(
            "epilogue_int8_splitk_scale_rne_core13",
            NextGenLayoutKind::LayoutB,
            Some(ep_wg),
        )?;
        rec.dispatch(
            &pipe,
            &[
                BufferBinding::whole(&scratch.splitk_partials_buf),
                kulisch_lane.producer_binding,
                ctx.dummy_binding(),
                bias_bind,
                output,
                scale_bind,
            ],
            &ep_pc,
            ep_grid_x,
            n_tokens,
            1,
        )?;
        rec.compute_to_indirect_barrier();
        let cold_pipe = ctx.load_pipeline(
            "epilogue_int8_kulisch_cold_split_draft_core13",
            NextGenLayoutKind::LayoutE,
            Some(ep_wg),
        )?;
        rec.dispatch_indirect(
            &cold_pipe,
            &[
                BufferBinding::whole(&weight.weight_buf1),
                BufferBinding::whole(buf2),
                input_act,
                scale_bind,
                output,
                bias_bind,
                kulisch_lane.worklist_binding,
            ],
            &ep_pc,
            kulisch_lane.indirect_buffer,
            kulisch_lane.indirect_offset,
        )?;
        rec.compute_and_indirect_read_to_compute_barrier();
    }

    Ok(())
}

/// Concurrent sibling dispatcher for `FormatId::Int8Centered7BitSwarTile` (`{Q, K, V}` and
/// `{gate, up}` sharing one `input_act` and pairwise-disjoint output buffers):
/// - Draft `N = 1`: dispatches all siblings concurrently with `1` trailing barrier.
/// - Direct Exact `N = 1`: batches siblings in chunks of `KULISCH_COLD_LANES` with batched
///   cold-Kulisch indirects (`0` Stage-A launches, `2` barriers per chunk).
/// - Verify (`N >= 2`): shares `1x` Stage-A pre-slice, sizes Split-K across `sum_grid_x`,
///   and pipelines Pass 1 -> Pass 1.5 non-finite indirect (`consumer_count = total_siblings`) ->
///   Pass 2 scale+bias+RNE -> batched cold-Kulisch indirects over `max(align, 256)`-aligned
///   disjoint `splitk_partials_buf` slices.
#[allow(clippy::too_many_arguments)]
pub fn record_int8_split_draft_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_act: BufferBinding,
    n_tokens: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if siblings.is_empty() || n_tokens == 0 {
        return Ok(());
    }

    let record_serial = |rec: &mut NextGenCommandRecorder<'_>,
                         scratch: &mut MatrixDispatchScratch|
     -> Result<(), String> {
        for &(weight, bias_opt, output) in siblings {
            let orig_m = weight
                .buf1_header
                .map(|h| h.orig_m)
                .unwrap_or_else(|| weight.orig_shape.first().copied().unwrap_or(0) as u32);
            let out_row_stride_u32 = match out_dtype {
                NextGenDtype::Fp32 => orig_m,
                _ => orig_m.div_ceil(2),
            };
            let bias = bias_opt.map(|b| (b, 0u32));
            if is_mode_a_draft && n_tokens == 1 {
                record_int8_split_draft_n1(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    input_act,
                    bias,
                    output,
                    n_tokens,
                    0,
                    out_row_stride_u32,
                    out_dtype,
                )?;
            } else {
                let stage_filter = scratch.verify_stage_filter;
                record_int8_split_draft_verify(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    input_act,
                    bias,
                    output,
                    n_tokens,
                    0,
                    out_row_stride_u32,
                    out_dtype,
                    stage_filter,
                )?;
            }
        }
        Ok(())
    };

    if siblings.len() < 2
        || siblings.len() > 15
        || !outputs_are_pairwise_disjoint(siblings)
        || (!is_mode_a_draft && !matches!(scratch.verify_stage_filter, VerifyStageFilter::All))
    {
        return record_serial(rec, scratch);
    }

    let Some(first_hdr1) = siblings[0].0.buf1_header else {
        return record_serial(rec, scratch);
    };
    let shared_k = first_hdr1.orig_k;
    let shared_num_blk64 = shared_k.div_ceil(64);
    let shared_group_k_blocks =
        resolve_effective_group_k_blocks(first_hdr1.group_k_blocks(), shared_num_blk64);

    let compatible = siblings.iter().all(|&(w, _, _)| {
        let Some(h1) = w.buf1_header else {
            return false;
        };
        if h1.orig_k != shared_k {
            return false;
        }
        if !is_mode_a_draft {
            if w.buf2_header.is_none() || w.weight_buf2.is_none() {
                return false;
            }
            let eff_g = resolve_effective_group_k_blocks(h1.group_k_blocks(), shared_num_blk64);
            if eff_g != shared_group_k_blocks {
                return false;
            }
        }
        true
    });
    if !compatible {
        return record_serial(rec, scratch);
    }

    // Mode 1: Draft N = 1 — dispatch all siblings concurrently with 1 trailing barrier.
    if is_mode_a_draft && n_tokens == 1 {
        let has_int_dot = ctx_has_int_dot(ctx);
        let use_inline_draft = has_int_dot && (shared_k & 1) == 0;
        let act_binding = if use_inline_draft {
            input_act
        } else {
            record_stage_a_bf16(
                ctx,
                rec,
                scratch,
                input_act,
                None,
                n_tokens,
                shared_k,
                false,
                false,
            )?;
            BufferBinding::whole(&scratch.sliced_act_buf)
        };
        let sum_m_tiles: u32 = siblings
            .iter()
            .map(|&(w, _, _)| w.buf1_header.unwrap().orig_m.div_ceil(16))
            .fold(0u32, u32::saturating_add);
        let shader_name = if has_int_dot {
            "gemv_int8_split_draft_n1_sdot"
        } else {
            "gemv_int8_split_draft_n1_core13"
        };
        for &(weight, bias_opt, output) in siblings {
            let hdr1 = weight.buf1_header.unwrap();
            let orig_m = hdr1.orig_m;
            let num_m_tiles = orig_m.div_ceil(16);
            let out_row_stride_u32 = match out_dtype {
                NextGenDtype::Fp32 => orig_m,
                _ => orig_m.div_ceil(2),
            };
            let mut flags = (out_dtype as u32)
                | ((NextGenDtype::Bf16 as u32) << 4)
                | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
                | PC_FLAG_IS_MODE_A_DRAFT;
            if use_inline_draft {
                flags |= ACT_LAYOUT_MODE_RAW_FP16_DRAFT << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
            }
            if weight.column_shift_buf.is_some() {
                flags |= PC_FLAG_HAS_ROW_SCALE;
            }
            let bias_bind = match bias_opt {
                Some(b) => {
                    flags |= PC_FLAG_HAS_BIAS;
                    b
                }
                None => ctx.dummy_binding(),
            };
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
                shared_k,
                shared_num_blk64,
                flags,
                1,
                shared_num_blk64,
                hdr1.tiles_data_word_off,
                0,
                0,
                0,
                0,
                out_row_stride_u32,
                0,
                0,
                num_m_tiles,
                0,
                1,
            );
            let wg_x = if use_inline_draft {
                select_int8_draft_wg(ctx, num_m_tiles, sum_m_tiles, shared_num_blk64)
            } else {
                clamp_subtractive_wg_size(ctx, 128)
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
        }
        rec.compute_barrier();
        return Ok(());
    }

    // Mode 2: Direct Exact N = 1 (OpSDot) — batch siblings in chunks of `KULISCH_COLD_LANES`
    // with batched cold-Kulisch indirects (`0` Stage-A launches, `2` barriers per chunk).
    if !is_mode_a_draft && n_tokens == 1 && ctx_has_int_dot(ctx) && (shared_k & 1) == 0 {
        struct PendingInt8Cold {
            weight_buf1: BufferBinding,
            weight_buf2: BufferBinding,
            scale_binding: BufferBinding,
            output_buf: BufferBinding,
            bias_binding: BufferBinding,
            push_constants: MatrixPushConstants,
            kulisch_lane: KulischLaneLease,
        }

        let cold_pipe = ctx.load_pipeline(
            "epilogue_int8_kulisch_cold_split_draft_core13",
            NextGenLayoutKind::LayoutE,
            Some(clamp_subtractive_wg_size(ctx, 64)),
        )?;

        for chunk in siblings.chunks(KULISCH_COLD_LANES) {
            let mut pending_cold = Vec::with_capacity(chunk.len());
            for (lane_idx, &(weight, bias_opt, output)) in chunk.iter().enumerate() {
                let hdr1 = weight.buf1_header.unwrap();
                let hdr2 = weight.buf2_header.unwrap();
                let buf2 = weight.weight_buf2.as_ref().unwrap();
                let orig_m = hdr1.orig_m;
                let num_m_tiles = orig_m.div_ceil(16);
                let out_row_stride_u32 = match out_dtype {
                    NextGenDtype::Fp32 => orig_m,
                    _ => orig_m.div_ceil(2),
                };
                let kulisch_lane = scratch.lease_kulisch_lane(lane_idx);
                let mut flags = (out_dtype as u32)
                    | ((NextGenDtype::Bf16 as u32) << 4)
                    | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
                    | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                if weight.column_shift_buf.is_some() {
                    flags |= PC_FLAG_HAS_ROW_SCALE;
                }
                let bias_bind = match bias_opt {
                    Some(b) => {
                        flags |= PC_FLAG_HAS_BIAS;
                        b
                    }
                    None => ctx.dummy_binding(),
                };
                let scale_bind = weight
                    .column_shift_buf
                    .as_ref()
                    .map(|b| BufferBinding::whole(b))
                    .unwrap_or_else(|| ctx.dummy_binding());
                let exact_pc = build_int8_push_constants(
                    orig_m,
                    n_tokens,
                    shared_k,
                    shared_num_blk64,
                    flags,
                    1,
                    shared_num_blk64,
                    hdr1.tiles_data_word_off,
                    hdr2.tile_off_word_off,
                    hdr2.tail_csr_rowptr_word_off,
                    hdr2.tiles_data_word_off,
                    0,
                    out_row_stride_u32,
                    0,
                    0,
                    num_m_tiles,
                    0,
                    1,
                );
                let wg_x = select_int8_exact_n1_wg(ctx, num_m_tiles, shared_num_blk64);
                let pipe = ctx.load_pipeline(
                    "gemv_int8_split_exact_n1_sdot",
                    NextGenLayoutKind::LayoutE,
                    Some(wg_x),
                )?;
                let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
                let weight_buf2 = BufferBinding::whole(buf2);
                rec.dispatch(
                    &pipe,
                    &[
                        weight_buf1,
                        weight_buf2,
                        input_act,
                        bias_bind,
                        output,
                        scale_bind,
                        kulisch_lane.producer_binding,
                    ],
                    &exact_pc,
                    num_m_tiles,
                    n_tokens,
                    1,
                )?;
                pending_cold.push(PendingInt8Cold {
                    weight_buf1,
                    weight_buf2,
                    scale_binding: scale_bind,
                    output_buf: output,
                    bias_binding: bias_bind,
                    push_constants: exact_pc,
                    kulisch_lane,
                });
            }
            record_batched_kulisch_indirects(rec, &pending_cold, true, |rec, item| {
                // Note: `epilogue_int8_kulisch_cold_split_draft_core13` binds
                // `binding 3 = row_scale_buf` and `binding 5 = bias_buf` (swapped vs producer).
                rec.dispatch_indirect(
                    &cold_pipe,
                    &[
                        item.weight_buf1,
                        item.weight_buf2,
                        input_act,
                        item.scale_binding,
                        item.output_buf,
                        item.bias_binding,
                        item.kulisch_lane.worklist_binding,
                    ],
                    &item.push_constants,
                    item.kulisch_lane.indirect_buffer,
                    item.kulisch_lane.indirect_offset,
                )
            })?;
        }
        return Ok(());
    }

    // Mode 3: Verify (`N >= 2`, or Tier B/C / odd-K fallback) — share 1x Stage-A pre-slice and
    // run sibling Pass 1 / Pass 1.5 / Pass 2 / Cold batches on disjoint aligned partials slices.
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
        .saturating_mul(shared_num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_BYTES);
    let act_btile_byte_off = (act_records_bytes + 255) & !255;
    let act_btile_base_u32 = (act_btile_byte_off / 4) as u32;

    record_subtractive_seven_octave_stage_a_slice_pass(
        ctx,
        rec,
        input_act,
        None,
        BufferBinding::whole(&scratch.sliced_act_buf),
        BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
        n_tokens,
        shared_k,
        act_btile_base_u32,
        0,
        shared_group_k_blocks,
        act_layout_mode,
        false,
        NextGenDtype::Bf16,
    )?;
    scratch.clear_stage_a_cache();
    rec.compute_barrier();

    let wg_x_coop = subtractive_coop_wg_size(ctx);
    let active_sgs = subtractive_coop_active_subgroups(ctx, wg_x_coop);
    let rows_per_wg = subtractive_coop_rows_per_wg(ctx, wg_x_coop);
    let sum_grid_x: u32 = siblings
        .iter()
        .map(|&(w, _, _)| w.buf1_header.unwrap().orig_m.div_ceil(rows_per_wg).max(1))
        .fold(0u32, u32::saturating_add)
        .max(1);

    let pass1_pipe = if can_coop {
        let shader_name = if is_n16_mode {
            "gemm_int8_split_draft_n16_verify_coop"
        } else {
            "gemm_int8_split_draft_dual_window_verify_coop"
        };
        ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_x_coop))?
    } else {
        let shader_name = if ctx_has_int_dot(ctx) {
            "gemm_int8_split_draft_verify_sdot"
        } else {
            "gemm_int8_split_draft_verify_core13"
        };
        ctx.load_pipeline(
            shader_name,
            NextGenLayoutKind::LayoutB,
            Some(clamp_subtractive_wg_size(ctx, 128)),
        )?
    };
    let ep_wg = clamp_subtractive_wg_size(ctx, 64);
    let fixup_pipe = ctx.load_pipeline(
        "epilogue_int8_nonfinite_ieee754_core13",
        NextGenLayoutKind::LayoutB,
        Some(ep_wg),
    )?;
    let ep_pipe = ctx.load_pipeline(
        "epilogue_int8_splitk_scale_rne_core13",
        NextGenLayoutKind::LayoutB,
        Some(ep_wg),
    )?;
    let cold_pipe = ctx.load_pipeline(
        "epilogue_int8_kulisch_cold_split_draft_core13",
        NextGenLayoutKind::LayoutE,
        Some(ep_wg),
    )?;

    struct PendingInt8VerifySibling {
        weight_buf1: BufferBinding,
        weight_buf2: BufferBinding,
        partials_binding: BufferBinding,
        bias_binding: BufferBinding,
        scale_binding: BufferBinding,
        output_buf: BufferBinding,
        pass1_pc: MatrixPushConstants,
        ep_grid_x: u32,
        kulisch_lane: KulischLaneLease,
    }

    let total_siblings = siblings.len() as u32;
    let flush_verify_chunk = |rec: &mut NextGenCommandRecorder<'_>,
                              scratch: &MatrixDispatchScratch,
                              pending: &mut Vec<PendingInt8VerifySibling>|
     -> Result<(), String> {
        if pending.is_empty() {
            return Ok(());
        }
        rec.compute_barrier();
        let sliced_act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
        let nf_slot_binding = scratch.nonfinite_indirect_slot_binding(0);
        let nf_indirect_buf = scratch.subtractive_nonfinite_indirect_buf.raw_buffer();
        let nf_indirect_off = scratch.nonfinite_indirect_slot_offset(0);
        for item in pending.iter() {
            let mut fixup_pc = item.pass1_pc;
            fixup_pc.flags |= PC_FLAG_RESET_NONFINITE_INDIRECT
                | (total_siblings << PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT);
            rec.dispatch_indirect_raw_pc(
                &fixup_pipe,
                &[
                    item.weight_buf1,
                    item.weight_buf2,
                    input_act,
                    sliced_act_binding,
                    item.partials_binding,
                    nf_slot_binding,
                ],
                bytemuck::bytes_of(&fixup_pc),
                nf_indirect_buf,
                nf_indirect_off,
            )?;
        }
        rec.compute_barrier();
        let dummy_binding = ctx.dummy_binding();
        for item in pending.iter() {
            let mut ep_pc = item.pass1_pc;
            ep_pc.flags &= !PC_FLAG_KULISCH_SLOT_1;
            ep_pc.flags |= item.kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
            rec.dispatch(
                &ep_pipe,
                &[
                    item.partials_binding,
                    item.kulisch_lane.producer_binding,
                    dummy_binding,
                    item.bias_binding,
                    item.output_buf,
                    item.scale_binding,
                ],
                &ep_pc,
                item.ep_grid_x,
                n_tokens,
                1,
            )?;
        }
        record_batched_kulisch_indirects(rec, pending.as_slice(), true, |rec, item| {
            let mut cold_pc = item.pass1_pc;
            cold_pc.flags &= !PC_FLAG_KULISCH_SLOT_1;
            cold_pc.flags |= item.kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
            // Note: `epilogue_int8_kulisch_cold_split_draft_core13` binds
            // `binding 3 = row_scale_buf` and `binding 5 = bias_buf` (swapped vs epilogue/producer).
            rec.dispatch_indirect(
                &cold_pipe,
                &[
                    item.weight_buf1,
                    item.weight_buf2,
                    input_act,
                    item.scale_binding,
                    item.output_buf,
                    item.bias_binding,
                    item.kulisch_lane.worklist_binding,
                ],
                &cold_pc,
                item.kulisch_lane.indirect_buffer,
                item.kulisch_lane.indirect_offset,
            )
        })?;
        pending.clear();
        Ok(())
    };

    let partials_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
    let partials_cap = scratch.splitk_partials_buf.byte_len;
    let mut partials_offset = 0usize;
    let mut pending: Vec<PendingInt8VerifySibling> = Vec::with_capacity(KULISCH_COLD_LANES);

    for &(weight, bias_opt, output) in siblings {
        let hdr1 = weight.buf1_header.unwrap();
        let hdr2 = weight.buf2_header.unwrap();
        let buf2 = weight.weight_buf2.as_ref().unwrap();
        let orig_m = hdr1.orig_m;
        let num_m_tiles = orig_m.div_ceil(16);
        let out_row_stride_u32 = match out_dtype {
            NextGenDtype::Fp32 => orig_m,
            _ => orig_m.div_ceil(2),
        };
        let one_slice_bytes = (orig_m as usize)
            .saturating_mul(n_tokens as usize)
            .saturating_mul(16)
            .max(partials_align)
            .div_ceil(partials_align)
            .saturating_mul(partials_align);

        if pending.len() >= KULISCH_COLD_LANES
            || partials_offset.saturating_add(one_slice_bytes) > partials_cap
        {
            flush_verify_chunk(rec, scratch, &mut pending)?;
            partials_offset = 0;
        }

        let remaining_partials_cap = partials_cap.saturating_sub(partials_offset);
        if remaining_partials_cap < one_slice_bytes {
            return Err(format!(
                "{}: INT8 Verify sibling partials ({} B) exceed splitk_partials_buf ({} B)",
                weight.logical_name, one_slice_bytes, partials_cap
            ));
        }

        let (mut split_k_slices, mut split_k_tiles_per_slice) = if can_coop {
            plan_mode_a_swar_coop_split_k(
                orig_m,
                shared_k,
                n_tokens,
                active_sgs,
                ctx.estimated_compute_units(),
                sum_grid_x,
                shared_group_k_blocks,
                remaining_partials_cap,
            )
            .map(|(slices, tiles_per, _)| (slices, tiles_per))
            .unwrap_or((1u32, shared_num_blk64))
        } else {
            (1u32, shared_num_blk64)
        };

        let mut slice_bytes = (orig_m as usize)
            .saturating_mul(n_tokens as usize)
            .saturating_mul(split_k_slices as usize)
            .saturating_mul(16)
            .max(partials_align)
            .div_ceil(partials_align)
            .saturating_mul(partials_align);
        if slice_bytes > remaining_partials_cap {
            split_k_slices = 1;
            split_k_tiles_per_slice = shared_num_blk64;
            slice_bytes = one_slice_bytes;
        }

        let partials_binding = BufferBinding::slice(
            &scratch.splitk_partials_buf,
            partials_offset as u64,
            slice_bytes as u64,
        );
        partials_offset = partials_offset.saturating_add(slice_bytes);

        let lane_idx = pending.len();
        let kulisch_lane = scratch.lease_kulisch_lane(lane_idx);

        let mut pass1_flags = (out_dtype as u32)
            | ((NextGenDtype::Bf16 as u32) << 4)
            | (FormatId::Int8Centered7BitSwarTile.as_u32() << 8)
            | (act_layout_mode << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
        if split_k_slices > 1 {
            pass1_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }
        if weight.column_shift_buf.is_some() {
            pass1_flags |= PC_FLAG_HAS_ROW_SCALE;
        }
        let bias_bind = match bias_opt {
            Some(b) => {
                pass1_flags |= PC_FLAG_HAS_BIAS;
                b
            }
            None => ctx.dummy_binding(),
        };
        let scale_bind = weight
            .column_shift_buf
            .as_ref()
            .map(|b| BufferBinding::whole(b))
            .unwrap_or_else(|| ctx.dummy_binding());

        let pass1_pc = build_int8_push_constants(
            orig_m,
            n_tokens,
            shared_k,
            shared_num_blk64,
            pass1_flags,
            split_k_slices,
            split_k_tiles_per_slice,
            hdr1.tiles_data_word_off,
            hdr2.tile_off_word_off,
            hdr2.tail_csr_rowptr_word_off,
            hdr2.tiles_data_word_off,
            act_btile_base_u32,
            out_row_stride_u32,
            0,
            0,
            num_m_tiles,
            0,
            shared_group_k_blocks,
        );

        let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
        let weight_buf2 = BufferBinding::whole(buf2);
        let grid_x = if can_coop {
            orig_m.div_ceil(rows_per_wg).max(1)
        } else {
            num_m_tiles
        };
        rec.dispatch(
            &pass1_pipe,
            &[
                weight_buf1,
                weight_buf2,
                BufferBinding::whole(&scratch.sliced_act_buf),
                BufferBinding::whole(&scratch.subtractive_nonfinite_indirect_buf),
                partials_binding,
                scale_bind,
            ],
            &pass1_pc,
            grid_x,
            split_k_slices,
            num_token_tiles,
        )?;

        let items_per_tok = if out_dtype == NextGenDtype::Fp32 {
            orig_m
        } else {
            orig_m.div_ceil(2)
        };
        let ep_grid_x = items_per_tok.div_ceil(ep_wg).max(1);
        pending.push(PendingInt8VerifySibling {
            weight_buf1,
            weight_buf2,
            partials_binding,
            bias_binding: bias_bind,
            scale_binding: scale_bind,
            output_buf: output,
            pass1_pc,
            ep_grid_x,
            kulisch_lane,
        });
    }

    flush_verify_chunk(rec, scratch, &mut pending)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_select_int8_draft_wg_for_cus_tinyllama() {
        let cus = 64u32;
        assert_eq!(select_int8_draft_wg_for_cus(cus, 128, 160, 32), 256); // q_proj in {q,k,v}
        assert_eq!(select_int8_draft_wg_for_cus(cus, 16, 160, 32), 256); // k/v_proj in {q,k,v}
        assert_eq!(select_int8_draft_wg_for_cus(cus, 128, 128, 32), 256); // o_proj
        assert_eq!(select_int8_draft_wg_for_cus(cus, 128, 128, 88), 256); // down_proj
        assert_eq!(select_int8_draft_wg_for_cus(cus, 352, 704, 32), 128); // gate/up
        assert_eq!(select_int8_draft_wg_for_cus(cus, 2000, 2000, 32), 64); // lm_head
    }

    #[test]
    fn test_select_int8_exact_n1_wg_for_cus_tinyllama() {
        let cus = 64u32;
        assert_eq!(select_int8_exact_n1_wg_for_cus(cus, 16, 32), 256); // k/v_proj
        assert_eq!(select_int8_exact_n1_wg_for_cus(cus, 128, 32), 256); // q/o_proj
        assert_eq!(select_int8_exact_n1_wg_for_cus(cus, 128, 88), 256); // down_proj
        assert_eq!(select_int8_exact_n1_wg_for_cus(cus, 352, 32), 128); // gate/up
        assert_eq!(select_int8_exact_n1_wg_for_cus(cus, 2000, 32), 128); // lm_head
        assert_eq!(select_int8_exact_n1_wg_for_cus(16, 16, 4), 256); // 16-CU <= cus
        assert_eq!(select_int8_exact_n1_wg_for_cus(16, 64, 4), 128); // 16-CU > cus
        assert_eq!(select_int8_exact_n1_wg_for_cus(128, 128, 4), 256); // 128-CU <= cus
    }

    #[test]
    fn test_buffer_ranges_overlap() {
        assert!(buffer_ranges_overlap(0, VK_WHOLE_SIZE, 256, 256));
        assert!(buffer_ranges_overlap(0, 512, 256, 512));
        assert!(!buffer_ranges_overlap(0, 256, 256, 256));
        assert!(!buffer_ranges_overlap(512, 256, 0, 256));
    }
}
