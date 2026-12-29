// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Strict `3`-pass Cooperative-Matrix Verify dispatcher for `FormatId::Bf16SubtractiveSevenOctave`
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/verify_dispatch.rs`).
//!
//! Plans group-aligned Split-K slices (`primary_slices` + power-of-two `deep_slices`), launches
//! `Pass 1A` (`gemm_subtractive_seven_octave_{dual_window,n16}_verify_coop` for aligned
//! Mode-0 tensors and `gemm_subtractive_seven_octave_multimode_ragged_{dual_window,n16}_verify_coop`
//! for multimode or ragged tensors) and `Pass 1B` (`gemm_bf16_subtractive_seven_octave_deep_bands_core13`)
//! together in a single pure concurrent `33`-pair (`pair = 0..=32`) direct dispatch wave
//! over pre-sliced Stage-A `B`-tiles and `act_meta_buf` (`462` octaves, `0` indirect launches,
//! `0` internal barriers), and finalizes with `Pass 2` (`epilogue_bf16_subtractive_splitk_rne_core13`,
//! `StickySplitKPartI64` -> single final `RNE`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, subtractive_seven_octave}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    MatrixPushConstants, NextGenDtype, NextGenLayoutKind, SubtractiveSevenOctavePushConstants,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS,
    PC_FLAG_IS_SPLIT_K_PASS1, PC_FLAG_NONFINITE_RESET_CONSUMERS_MASK,
    PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT, PC_FLAG_RESET_NONFINITE_INDIRECT,
    PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES, PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD,
    SUBTRACTIVE_NONFINITE_INDIRECT_WGS,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, plan_mode_a_swar_coop_split_k, resolve_effective_group_k_blocks,
    MatrixDispatchScratch, VerifyStageFilter, STAGE_A_BLK_STRIDE_BYTES, STAGE_A_BLK_STRIDE_WORDS,
    STAGE_A_COLPACK_BTILE_STRIDE_BYTES,
};
use crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES;
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_coop_eligible,
    record_subtractive_seven_octave_stage_a_slice_pass, select_subtractive_act_layout_mode,
    subtractive_btile_slots_for_mode, subtractive_coop_active_subgroups,
    subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Plan `(primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_partials_bytes)` for
/// `SubtractiveSevenOctave` strict `3`-pass Verify, delegating `primary_slices` to
/// `plan_mode_a_swar_coop_split_k` (`target = 4 * CUs`, keeping `primary_slices = 1` when
/// `base_workgroups` already fills `>= 75%` of `4 * CUs` such as `192`-WG stacked `gate_up` to
/// avoid inflating `verify_pass2` Split-K partial bandwidth) and then sizing concurrent-aware
/// power-of-two `deep_slices in {0, 1, 2, 4}` (`target_deep = 8 * CUs`, capped to `1` when
/// `base_deep_workgroups >= 384`, `2` when `>= 128`, `4` otherwise) within remaining
/// `max_partials_bytes`, strictly enforcing `tiles_per_slice % effective_group_k == 0`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_subtractive_seven_octave_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    subgroups_per_workgroup: u32,
    deep_subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    concurrent_deep_workgroups_x: u32,
    group_k_blocks: u32,
    has_deep_bands: bool,
    max_partials_bytes: usize,
) -> Option<(u32, u32, u32, u32, usize)> {
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let min_deep_slices = usize::from(has_deep_bands);
    let min_total_slices = 1usize + min_deep_slices;
    let min_bytes = (one_slice_bytes.saturating_mul(min_total_slices) + 255) & !255;
    if min_bytes > max_partials_bytes {
        return None;
    }
    let active_subgroups = subgroups_per_workgroup.clamp(1, 8);
    let deep_active_subgroups = deep_subgroups_per_workgroup.clamp(1, 8);
    let deep_rows_per_workgroup = 16u32.saturating_mul(deep_active_subgroups);
    let deep_workgroups_x = original_rows.div_ceil(deep_rows_per_workgroup).max(1);
    let num_blk64 = original_cols.div_ceil(64).max(1);
    let effective_group_k = if num_blk64 >= group_k_blocks.max(1) {
        group_k_blocks.max(1)
    } else {
        1
    };
    let num_groups = num_blk64.div_ceil(effective_group_k).max(1);
    let deep_token_tiles = if select_subtractive_act_layout_mode(token_count)
        == ACT_LAYOUT_MODE_STANDARD_A0_A1
    {
        token_count.div_ceil(16).max(1)
    } else {
        token_count.div_ceil(8).max(1)
    };
    let base_deep_workgroups = concurrent_deep_workgroups_x
        .max(deep_workgroups_x)
        .saturating_mul(deep_token_tiles)
        .max(1);

    // Compute `primary_slices` first, reserving 1 partial slice for `Pass 1B` when `has_deep_bands`.
    let aligned_cap = max_partials_bytes & !255;
    let max_primary_bytes =
        aligned_cap.saturating_sub(min_deep_slices.saturating_mul(one_slice_bytes));
    let (mut primary_slices, mut tiles_per_slice) = if let Some((p_slices, p_tiles, _)) =
        plan_mode_a_swar_coop_split_k(
            original_rows,
            original_cols,
            token_count,
            active_subgroups,
            num_compute_units,
            concurrent_workgroups_x,
            effective_group_k,
            max_primary_bytes,
        )
        .filter(|(_, p_tiles, _)| (*p_tiles % effective_group_k) == 0)
    {
        (p_slices, p_tiles)
    } else {
        (1u32, num_groups.saturating_mul(effective_group_k))
    };
    // Lever 1 (`lx = 256` preserved for full B-tile sharing): for short-K (`num_blk64 == 16`,
    // `gk == 2`, `num_groups == 8`) low-WG Verify pairs (`concurrent_workgroups_x <= CUs`, e.g.
    // `o_proj`/`qkv`/`up` on `M <= 4096` at 64 CUs), allow `primary_slices = 8` (`2` blk64 = `1`
    // superblock per slice) when it fits in `max_primary_bytes`, doubling active WGs across all CUs.
    let effective_cus = num_compute_units.max(1);
    if token_count <= 16
        && num_blk64 == 16
        && effective_group_k == 2
        && concurrent_workgroups_x <= effective_cus
        && primary_slices < 8
        && (8usize).saturating_mul(one_slice_bytes) <= max_primary_bytes
    {
        primary_slices = 8;
        tiles_per_slice = 2;
    }

    // Size concurrent-aware power-of-two `deep_slices in {0, 1, 2, 4}` (`target_deep = 8 * CUs`)
    // within remaining `max_partials_bytes`: `Pass 1B` (`1.9%` of weights) executes concurrently
    // alongside `Pass 1A` (`98.1%`), so capping `max_deep_slices` (`>= 6 * CUs` -> `1`,
    // `>= 2 * CUs` -> `2`, else `4`; preserving `384`/`128` at `64` CUs) avoids serial header
    // pointer-chasing and excessive `Pass 2` partial reads/writes without taking slices from `Pass 1A`.
    let max_deep_slices: u32 = if base_deep_workgroups >= effective_cus.saturating_mul(6) {
        1
    } else if base_deep_workgroups >= effective_cus.saturating_mul(2) {
        2
    } else {
        4
    };
    let target_deep_workgroups = effective_cus.saturating_mul(8);
    let mut deep_slices: u32 = if !has_deep_bands {
        0
    } else {
        let desired_deep = (target_deep_workgroups / base_deep_workgroups)
            .clamp(1, max_deep_slices)
            .min(num_groups)
            .max(1);
        (1u32 << (31u32 - desired_deep.leading_zeros())).min(max_deep_slices)
    };
    while deep_slices > 1 {
        let needed_bytes = (token_count as usize)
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
    let total_bytes = (token_count as usize)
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
    let fallback_bytes = ((token_count as usize)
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

/// Plan `(primary_slices, deep_slices = 0, total_slices, tiles_per_slice, aligned_partials_bytes)`
/// for universal `Tier B` (`OpSDot`) / `Tier C` (`Core-1.3` SWAR) `2D` Verify
/// (`gemm_subtractive_seven_octave_verify_{sdot,swar}`, `16` rows × `4` tokens per WG, fusing
/// `Pass 1A` + `Pass 1B` deep bands into each `effective_group_k`-aligned Split-K slice).
#[inline]
#[allow(clippy::too_many_arguments)]
pub(crate) fn plan_subtractive_seven_octave_tier_bc_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    max_partials_bytes: usize,
) -> Option<(u32, u32, u32, u32, usize)> {
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let one_slice_aligned = (one_slice_bytes + 255) & !255;
    if one_slice_aligned > max_partials_bytes {
        return None;
    }
    let workgroups_x = original_rows.div_ceil(16).max(1);
    let token_tiles = token_count.div_ceil(4).max(1);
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
        .saturating_mul(token_tiles)
        .max(1);
    let max_slices_by_cap = (max_partials_bytes / one_slice_bytes)
        .clamp(1, SPLITK_MAX_SLICES as usize) as u32;
    let max_slices_by_k = (num_blk64 / 4).clamp(1, SPLITK_MAX_SLICES);
    let desired = if base_wgs >= target_wgs {
        1
    } else {
        (target_wgs / base_wgs)
            .min(max_slices_by_k)
            .min(num_groups)
            .min(max_slices_by_cap)
            .max(1)
    };
    let groups_per_slice = num_groups.div_ceil(desired).max(1);
    let primary_slices = num_groups.div_ceil(groups_per_slice).max(1);
    let tiles_per_slice = groups_per_slice.saturating_mul(effective_group_k);
    let total_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(primary_slices as usize)
        .saturating_mul(16)
        .max(256);
    let aligned_bytes = (total_bytes + 255) & !255;
    if aligned_bytes <= max_partials_bytes {
        return Some((
            primary_slices,
            0,
            primary_slices,
            tiles_per_slice,
            aligned_bytes,
        ));
    }
    let aligned_single_tiles = num_groups.saturating_mul(effective_group_k);
    Some((1, 0, 1, aligned_single_tiles, one_slice_aligned))
}

/// Prepared `SubtractiveSevenOctave` Pass 1A / Pass 1B dispatch job so standalone projections and
/// unstacked sibling projections overlap ALL unified `33`-pair `Pass 1A` and `Pass 1B` passes
/// concurrently in one pure direct dispatch wave (`0` indirect launches, `0` intermediate barriers).
pub(crate) struct SubtractiveVerifyJob<'a> {
    pub(crate) weight: &'a LoadedNextGenWeight,
    pub(crate) act_binding: BufferBinding,
    pub(crate) act_meta_binding: BufferBinding,
    pub(crate) partials_binding: BufferBinding,
    pub(crate) base_push_constants: SubtractiveSevenOctavePushConstants,
    pub(crate) primary_slices: u32,
    pub(crate) deep_slices: u32,
    pub(crate) total_slices: u32,
    pub(crate) tiles_per_slice: u32,
    pub(crate) group_k_blocks: u32,
    pub(crate) act_layout_mode: u32,
    pub(crate) grid_x: u32,
    pub(crate) use_coop: bool,
}

/// Dispatch one or more `SubtractiveSevenOctave` Pass 1A + Pass 1B jobs concurrently in a single
/// pure direct wave (`0` indirect dispatches, `0` intra-verify barriers):
/// - `Tier B/C` (`!job.use_coop`): single direct pass with `ctx.dummy_binding()` at binding `3`.
/// - `Tier A` (`job.use_coop`): binds `job.act_meta_binding` at binding `3` (`act_meta_buf`) and
///   launches all unified `33`-pair (`pair = 0..=32`) `Pass 1A` and `Pass 1B` (`CoopMat`)
///   dispatches directly into disjoint `partials_out_buf` slices.
pub(crate) fn record_subtractive_seven_octave_verify_jobs(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    jobs: &[SubtractiveVerifyJob<'_>],
    token_count: u32,
    coop_workgroup_size: u32,
) -> Result<(), String> {
    if jobs.is_empty() {
        return Ok(());
    }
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

    let active_coop_wg =
        clamp_subtractive_wg_size(ctx, coop_workgroup_size).min(subtractive_coop_wg_size(ctx));

    for job in jobs {
        let weight_buf2_binding = job
            .weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding());
        if !job.use_coop {
            if run_primary {
                let tier_bc_wg = clamp_subtractive_wg_size(ctx, 256);
                let is_fp16_sub = job.weight.format_id
                    == crate::next_gen_runtime::abi::FormatId::Fp16SubtractiveFourOctave;
                let tier_bc_shader = if is_fp16_sub {
                    if ctx_has_int_dot(ctx) {
                        "gemm_fp16_subtractive_four_octave_verify_sdot"
                    } else {
                        "gemm_fp16_subtractive_four_octave_verify_core13"
                    }
                } else if ctx_has_int_dot(ctx) {
                    "gemm_bf16_subtractive_seven_octave_verify_sdot"
                } else {
                    "gemm_bf16_subtractive_seven_octave_verify_core13"
                };
                let tier_bc_pipe = ctx.load_pipeline(
                    tier_bc_shader,
                    NextGenLayoutKind::LayoutB,
                    Some(tier_bc_wg),
                )?;
                let tier_bc_bindings = [
                    BufferBinding::whole(&job.weight.weight_buf1),
                    weight_buf2_binding,
                    job.act_binding,
                    ctx.dummy_binding(),
                    job.partials_binding,
                    ctx.dummy_binding(),
                ];
                let mut tier_bc_pc = job.base_push_constants;
                tier_bc_pc.flags = (tier_bc_pc.flags & !(0x3 << PC_FLAG_ACT_LAYOUT_MODE_SHIFT))
                    | ((job.act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
                if job.total_slices > 1 {
                    tier_bc_pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                }
                tier_bc_pc.configure_primary_pass(
                    job.total_slices,
                    job.tiles_per_slice,
                    job.group_k_blocks,
                    0,
                    job.base_push_constants.aux_word_offset,
                );
                let tier_bc_token_tiles = token_count.div_ceil(4).max(1);
                recorder.dispatch_raw_pc(
                    &tier_bc_pipe,
                    &tier_bc_bindings,
                    tier_bc_pc.as_bytes(),
                    job.grid_x,
                    job.primary_slices,
                    tier_bc_token_tiles,
                )?;
            }
            continue;
        }

        debug_assert!(active_coop_wg >= 128 && active_coop_wg <= subtractive_coop_wg_size(ctx));
        let buf1_header = job
            .weight
            .buf1_header
            .as_ref()
            .ok_or_else(|| format!("missing Buffer1Header for {}", job.weight.logical_name))?;
        let is_single_window_n16 = job.act_layout_mode == ACT_LAYOUT_MODE_STANDARD_A0_A1;
        let token_tiles = if is_single_window_n16 {
            token_count.div_ceil(16).max(1)
        } else {
            token_count.div_ceil(8).max(1)
        };
        let coop_bindings = [
            BufferBinding::whole(&job.weight.weight_buf1),
            weight_buf2_binding,
            job.act_binding,
            job.act_meta_binding,
            job.partials_binding,
            ctx.dummy_binding(),
        ];

        if run_primary {
            let use_multimode_ragged = buf1_header.has_non_primary_modes()
                || buf1_header.has_ragged_zero_pad()
                || (job.base_push_constants.flags
                    & (PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES
                        | PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD))
                    != 0
                || (job.base_push_constants.m % 16 != 0)
                || (job.base_push_constants.k % 64 != 0);
            let primary_shader = if buf1_header.is_fp16_subtractive_four_octave() {
                if is_single_window_n16 {
                    "gemm_fp16_subtractive_four_octave_n16_verify_coop"
                } else {
                    "gemm_fp16_subtractive_four_octave_dual_window_verify_coop"
                }
            } else {
                match (use_multimode_ragged, is_single_window_n16) {
                    (false, false) => "gemm_bf16_subtractive_seven_octave_dual_window_verify_coop",
                    (false, true) => "gemm_bf16_subtractive_seven_octave_n16_verify_coop",
                    (true, false) => {
                        "gemm_bf16_subtractive_seven_octave_multimode_ragged_dual_window_verify_coop"
                    }
                    (true, true) => "gemm_bf16_subtractive_seven_octave_multimode_ragged_n16_verify_coop",
                }
            };
            let primary_pipe = ctx.load_pipeline(
                primary_shader,
                NextGenLayoutKind::LayoutB,
                Some(active_coop_wg),
            )?;
            let mut primary_pc = job.base_push_constants;
            primary_pc.flags |= (job.act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
            if job.total_slices > 1 {
                primary_pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
            }
            primary_pc.configure_primary_pass(
                job.total_slices,
                job.tiles_per_slice,
                job.group_k_blocks,
                0,
                job.base_push_constants.aux_word_offset,
            );
            recorder.dispatch_raw_pc(
                &primary_pipe,
                &coop_bindings,
                primary_pc.as_bytes(),
                job.grid_x,
                job.primary_slices,
                token_tiles,
            )?;
        }

        if run_deep && job.deep_slices > 0 {
            let is_fp16_sub = buf1_header.is_fp16_subtractive_four_octave();
            let deep_shader = if is_fp16_sub {
                "gemm_fp16_subtractive_four_octave_deep_bands_coop"
            } else {
                "gemm_bf16_subtractive_seven_octave_deep_bands_core13"
            };
            // BF16 `deep_bands_coop` V6c uses dynamic `SpecId 3/5` LDS (`6 KB` @ lx=128) and 48 VGPRs
            // with 0 workgroup barriers: `lx = 128` (`4` waves/WG) hits the RDNA 4 `8` WGs/CU cap at
            // `32` waves/CU (2x the `16`-wave/CU ceiling of `lx = 64`) while still giving 2x more WGs
            // than `lx = 256` on small-M layers (`Core Rule 16`).
            let deep_wg = if is_fp16_sub {
                active_coop_wg
            } else {
                clamp_subtractive_wg_size(ctx, 128).min(active_coop_wg)
            };
            let deep_active_sg = subtractive_coop_active_subgroups(ctx, deep_wg);
            let deep_grid_x = if is_fp16_sub {
                job.grid_x
            } else {
                job.base_push_constants
                    .num_m_tiles
                    .div_ceil(deep_active_sg)
                    .max(1)
            };
            let deep_pipe = ctx.load_pipeline(
                deep_shader,
                NextGenLayoutKind::LayoutB,
                Some(deep_wg),
            )?;
            let mut deep_pc = job.base_push_constants;
            deep_pc.flags |= (job.act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
            deep_pc.configure_deep_bands_pass(
                job.total_slices,
                job.primary_slices,
                job.group_k_blocks,
                0,
                job.base_push_constants.deep_bands_dir_word_off,
            );
            recorder.dispatch_raw_pc(
                &deep_pipe,
                &coop_bindings,
                deep_pc.as_bytes(),
                deep_grid_x,
                job.deep_slices,
                token_tiles,
            )?;
        }
    }
    Ok(())
}

/// Dispatch pure `Pass 2` (`epilogue_fp16_splitk_rne_core13` for `FP16`, `epilogue_bf16_subtractive_splitk_rne_core13`
/// otherwise, `Layout C`, `lx = 128`): `splitk_reduce + bias + RNE` ONLY (`0` weight, CSR, or cold reads).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_epilogue(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    bias_binding: Option<BufferBinding>,
    out_binding: BufferBinding,
    partials_binding: BufferBinding,
    push_constants: &MatrixPushConstants,
    token_count: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let epilogue_wg = clamp_subtractive_wg_size(ctx, 128);
    if out_dtype == NextGenDtype::Fp16 {
        let epilogue_pipe = ctx.load_pipeline(
            "epilogue_fp16_splitk_rne_core13",
            NextGenLayoutKind::LayoutA,
            Some(epilogue_wg),
        )?;
        let epilogue_bindings = [
            partials_binding,
            bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
            out_binding,
            ctx.dummy_binding(),
        ];
        let items = push_constants.m.div_ceil(2);
        recorder.dispatch(
            &epilogue_pipe,
            &epilogue_bindings,
            push_constants,
            items.div_ceil(epilogue_wg).max(1),
            token_count,
            1,
        )
    } else {
        let epilogue_pipe = ctx.load_pipeline(
            "epilogue_bf16_subtractive_splitk_rne_core13",
            NextGenLayoutKind::LayoutC,
            Some(epilogue_wg),
        )?;
        let epilogue_bindings = [
            partials_binding,
            bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
            out_binding,
        ];
        let token_tile_shift: u32 = if token_count <= 1 {
            0
        } else if token_count <= 2 {
            1
        } else if token_count <= 4 {
            2
        } else if token_count <= 8 {
            3
        } else {
            4
        };
        let token_tile_size = 1u32 << token_tile_shift;
        let rows_per_workgroup = (epilogue_wg >> token_tile_shift).max(1);
        recorder.dispatch(
            &epilogue_pipe,
            &epilogue_bindings,
            push_constants,
            push_constants.m.div_ceil(rows_per_workgroup).max(1),
            token_count.div_ceil(token_tile_size).max(1),
            1,
        )
    }
}

/// Deferred cold-Kulisch indirect dispatch descriptor for `SubtractiveSevenOctave` / `Fp16SubtractiveFourOctave`.
pub(crate) struct PendingSubtractiveCold {
    cold_shader: &'static str,
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    sliced_act_binding: BufferBinding,
    bias_binding: BufferBinding,
    out_binding: BufferBinding,
    push_constants: MatrixPushConstants,
    lease: crate::next_gen_runtime::dispatch_matrix::KulischLaneLease,
}

/// Dispatch `Pass 2` epilogue producer on `lane_index` and return a deferred cold-Kulisch descriptor
/// for batched `vkCmdDispatchIndirect` (`record_subtractive_seven_octave_cold_indirect`).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_epilogue_producer(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    sliced_act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_binding: BufferBinding,
    partials_binding: BufferBinding,
    sub_pc: &SubtractiveSevenOctavePushConstants,
    token_count: u32,
    out_dtype: NextGenDtype,
    lane_index: usize,
) -> Result<Option<PendingSubtractiveCold>, String> {
    let is_fp16_subtractive =
        weight.format_id == crate::next_gen_runtime::abi::FormatId::Fp16SubtractiveFourOctave;
    if weight.format_id != crate::next_gen_runtime::abi::FormatId::Bf16SubtractiveSevenOctave
        && !is_fp16_subtractive
    {
        let mpc: MatrixPushConstants = bytemuck::cast(*sub_pc);
        record_subtractive_seven_octave_epilogue(
            ctx,
            recorder,
            bias_binding,
            out_binding,
            partials_binding,
            &mpc,
            token_count,
            out_dtype,
        )?;
        return Ok(None);
    }
    let epilogue_wg = clamp_subtractive_wg_size(ctx, 128);
    let lease = scratch.lease_kulisch_lane(lane_index);
    let mut k_pc = *sub_pc;
    k_pc.flags &= !crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1;
    k_pc.flags |= lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_SUBTRACTIVE_KULISCH_SLOT_1);
    let k_mpc: MatrixPushConstants = bytemuck::cast(k_pc);
    let use_fp16_epilogue = out_dtype == NextGenDtype::Fp16;
    let epilogue_pipe = ctx.load_pipeline(
        if use_fp16_epilogue {
            "epilogue_fp16_splitk_rne_core13"
        } else {
            "epilogue_bf16_subtractive_splitk_kulisch_rne_core13"
        },
        NextGenLayoutKind::LayoutA,
        Some(epilogue_wg),
    )?;
    let bias_or_dummy = bias_binding.unwrap_or_else(|| ctx.dummy_binding());
    let epilogue_bindings = [
        partials_binding,
        bias_or_dummy,
        out_binding,
        lease.producer_binding,
    ];
    if use_fp16_epilogue {
        let items = k_pc.m.div_ceil(2);
        recorder.dispatch(
            &epilogue_pipe,
            &epilogue_bindings,
            &k_mpc,
            items.div_ceil(epilogue_wg).max(1),
            token_count,
            1,
        )?;
    } else {
        let token_tile_shift: u32 = if token_count <= 1 {
            0
        } else if token_count <= 2 {
            1
        } else if token_count <= 4 {
            2
        } else if token_count <= 8 {
            3
        } else {
            4
        };
        let token_tile_size = 1u32 << token_tile_shift;
        let rows_per_workgroup = (epilogue_wg >> token_tile_shift).max(1);
        recorder.dispatch(
            &epilogue_pipe,
            &epilogue_bindings,
            &k_mpc,
            k_pc.m.div_ceil(rows_per_workgroup).max(1),
            token_count.div_ceil(token_tile_size).max(1),
            1,
        )?;
    }
    let w2_binding = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    Ok(Some(PendingSubtractiveCold {
        cold_shader: if is_fp16_subtractive {
            "epilogue_fp16_kulisch_cold_subtractive_core13"
        } else {
            "epilogue_bf16_kulisch_cold_subtractive_core13"
        },
        weight_buf1: BufferBinding::whole(&weight.weight_buf1),
        weight_buf2: w2_binding,
        sliced_act_binding,
        bias_binding: bias_or_dummy,
        out_binding,
        push_constants: k_mpc,
        lease,
    }))
}

/// Record one deferred cold-Kulisch indirect dispatch for `SubtractiveSevenOctave` / `Fp16SubtractiveFourOctave`.
pub(crate) fn record_subtractive_seven_octave_cold_indirect(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    pending: &PendingSubtractiveCold,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        pending.cold_shader,
        NextGenLayoutKind::LayoutB,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    let cold_bindings = [
        pending.weight_buf1,
        pending.weight_buf2,
        pending.sliced_act_binding,
        pending.bias_binding,
        pending.out_binding,
        pending.lease.worklist_binding,
    ];
    recorder.dispatch_indirect(
        &cold_pipe,
        &cold_bindings,
        &pending.push_constants,
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

/// Dispatch `Pass 2` (`epilogue_bf16_subtractive_splitk_kulisch_rne_core13` / `epilogue_fp16_splitk_rne_core13`)
/// + GPU-resident ping-pong `vkCmdDispatchIndirect` -> `epilogue_{bf16,fp16}_kulisch_cold_subtractive_core13`
/// (`0` D2H sync) on lane `0`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_epilogue_with_cold(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    sliced_act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_binding: BufferBinding,
    partials_binding: BufferBinding,
    sub_pc: &SubtractiveSevenOctavePushConstants,
    token_count: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if let Some(pending_cold) = record_subtractive_seven_octave_epilogue_producer(
        ctx,
        recorder,
        scratch,
        weight,
        sliced_act_binding,
        bias_binding,
        out_binding,
        partials_binding,
        sub_pc,
        token_count,
        out_dtype,
        0,
    )? {
        crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
            recorder,
            &[pending_cold],
            true,
            |rec, pending| record_subtractive_seven_octave_cold_indirect(ctx, rec, pending),
        )?;
    }
    Ok(())
}

/// Dispatch standalone zero-cost pure-integer IEEE-754 non-finite (`±Inf`/`NaN`) fixup pass
/// (`epilogue_bf16_subtractive_nonfinite_ieee754_core13`, `Layout B`, `lx = 64`, `0 OpTypeFloat`):
/// - When `b1.has_nonfinite_exceptions()` is `true`: direct `vkCmdDispatch(64, 1, 1)`.
/// - Otherwise (`99.9999%` of weights): `vkCmdDispatchIndirect` against
///   `scratch.subtractive_nonfinite_indirect_buf[indirect_slot]` (`0` waves launched on finite
///   activations; `64` persistent WGs on non-finite activations).
/// - When `reset_consumer_count > 0`, sets `PC_FLAG_RESET_NONFINITE_INDIRECT` + consumer count
///   so the final completing WG self-resets the indirect slot back to `[0, 1, 1, 0]` on GPU.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_nonfinite_fixup(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    raw_input_bf16: BufferBinding,
    sliced_act_binding: BufferBinding,
    out_binding: BufferBinding,
    base_push_constants: &SubtractiveSevenOctavePushConstants,
    indirect_slot: usize,
    reset_consumer_count: u32,
) -> Result<(), String> {
    let b1 = weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for {}", weight.logical_name))?;
    let fixup_wg = clamp_subtractive_wg_size(ctx, 64);
    let fixup_shader = if b1.is_fp16_subtractive_four_octave() {
        "epilogue_fp16_subtractive_nonfinite_ieee754_core13"
    } else {
        "epilogue_bf16_subtractive_nonfinite_ieee754_core13"
    };
    let fixup_pipe = ctx.load_pipeline(
        fixup_shader,
        NextGenLayoutKind::LayoutB,
        Some(fixup_wg),
    )?;
    let weight_buf2_binding = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    let indirect_binding = scratch.nonfinite_indirect_slot_binding(indirect_slot);
    let bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        weight_buf2_binding,
        raw_input_bf16,
        sliced_act_binding,
        out_binding,
        indirect_binding,
    ];
    let mut fixup_pc = *base_push_constants;
    // Always use the weight header's exact super-block stride for Buffer 1/2 tile header & deep-band decode.
    fixup_pc.group_k_blocks = b1.group_k_blocks();
    fixup_pc.flags &= !(PC_FLAG_RESET_NONFINITE_INDIRECT | PC_FLAG_NONFINITE_RESET_CONSUMERS_MASK);
    if reset_consumer_count > 0 {
        debug_assert!(reset_consumer_count <= 15);
        fixup_pc.flags |= PC_FLAG_RESET_NONFINITE_INDIRECT
            | ((reset_consumer_count.min(15) & 0xF) << PC_FLAG_NONFINITE_RESET_CONSUMERS_SHIFT);
    }
    if b1.has_nonfinite_exceptions() {
        recorder.dispatch_raw_pc(
            &fixup_pipe,
            &bindings,
            fixup_pc.as_bytes(),
            SUBTRACTIVE_NONFINITE_INDIRECT_WGS,
            1,
            1,
        )
    } else {
        recorder.dispatch_indirect_raw_pc(
            &fixup_pipe,
            &bindings,
            fixup_pc.as_bytes(),
            scratch.subtractive_nonfinite_indirect_buf.raw_buffer(),
            scratch.nonfinite_indirect_slot_offset(indirect_slot),
        )
    }
}

/// Record two independent `Subtractive` `Tier A` `CoopMat` Verify projections (`w0(in0) -> out0`
/// and `w1(in1) -> out1`, e.g. `GPTNeoX` parallel-residual `(qkv_proj, up_proj)` or
/// `(o_proj, down_proj)`) concurrently across all 64 CUs:
///   1. Concurrent Stage-A into disjoint 256B-aligned slices of `sliced_act_buf` (slots `0` & `1`) -> Barrier
///   2. Concurrent `Pass 1A` + `Pass 1B` via `record_subtractive_seven_octave_verify_jobs(&[job0, job1])` -> Barrier
///   3. Concurrent `Pass 2` epilogues + indirect non-finite fixups -> Barrier
/// Returns `Ok(true)` if dispatched concurrently, or `Ok(false)` when ineligible or scratch is too small.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_verify_independent_pair(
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
    token_count: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<bool, String> {
    if token_count == 0
        || scratch.verify_stage_filter != VerifyStageFilter::All
        || !is_subtractive_seven_octave_coop_eligible(ctx, w0)
        || !is_subtractive_seven_octave_coop_eligible(ctx, w1)
    {
        return Ok(false);
    }
    let (Some(b0), Some(b1)) = (w0.buf1_header.as_ref(), w1.buf1_header.as_ref()) else {
        return Ok(false);
    };

    let act_layout_mode = select_subtractive_act_layout_mode(token_count);
    let dual_tiles = (token_count.div_ceil(8).max(1)) as usize;
    let single_tiles = (token_count.div_ceil(16).max(1)) as usize;
    let btile_slots = subtractive_btile_slots_for_mode(act_layout_mode, dual_tiles, single_tiles);
    let align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);

    let slice_spec = |orig_k: u32| -> (u32, u32, usize) {
        let k_blk64 = orig_k.div_ceil(64).max(1);
        let total_blks = token_count.saturating_mul(k_blk64);
        let base_words = total_blks.saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
        let raw_bytes = (total_blks as usize)
            .saturating_mul(STAGE_A_BLK_STRIDE_BYTES)
            .saturating_add(
                btile_slots
                    .saturating_mul(k_blk64 as usize)
                    .saturating_mul(STAGE_A_COLPACK_BTILE_STRIDE_BYTES),
            )
            .max(256);
        let aligned = (raw_bytes + align - 1) & !(align - 1);
        (base_words, k_blk64, aligned)
    };
    let (base_words0, k_blk0, act_bytes0) = slice_spec(b0.orig_k);
    let (base_words1, k_blk1, act_bytes1) = slice_spec(b1.orig_k);
    if act_bytes0.saturating_add(act_bytes1) > scratch.sliced_act_buf.byte_len() {
        return Ok(false);
    }

    let coop_wg = subtractive_coop_wg_size(ctx);
    let active_sg = subtractive_coop_active_subgroups(ctx, coop_wg);
    let wg_rows = subtractive_coop_rows_per_wg(ctx, coop_wg);
    let grid_x0 = b0.orig_m.div_ceil(wg_rows).max(1);
    let grid_x1 = b1.orig_m.div_ceil(wg_rows).max(1);
    let concurrent_wgs_x = grid_x0.saturating_add(grid_x1);
    let deep_wg0 = if b0.is_fp16_subtractive_four_octave() {
        coop_wg
    } else {
        clamp_subtractive_wg_size(ctx, 128).min(coop_wg)
    };
    let deep_wg1 = if b1.is_fp16_subtractive_four_octave() {
        coop_wg
    } else {
        clamp_subtractive_wg_size(ctx, 128).min(coop_wg)
    };
    let deep_sg0 = subtractive_coop_active_subgroups(ctx, deep_wg0);
    let deep_sg1 = subtractive_coop_active_subgroups(ctx, deep_wg1);
    let deep_grid_x0 = b0.orig_m.div_ceil(16u32.saturating_mul(deep_sg0)).max(1);
    let deep_grid_x1 = b1.orig_m.div_ceil(16u32.saturating_mul(deep_sg1)).max(1);
    let concurrent_deep_wgs_x = deep_grid_x0.saturating_add(deep_grid_x1);
    // Asymmetric-K Split-K occupancy: when one projection has >= 2x the K depth of its
    // concurrent partner (e.g. `down_proj` vs `o_proj`), the shorter-K partner drains first,
    // so let the deeper-K projection size its Split-K slices against its own `grid_x`.
    let wgs_for_0 = if b0.orig_k >= b1.orig_k.saturating_mul(2) {
        grid_x0
    } else {
        concurrent_wgs_x
    };
    let wgs_for_1 = if b1.orig_k >= b0.orig_k.saturating_mul(2) {
        grid_x1
    } else {
        concurrent_wgs_x
    };
    let deep_wgs_for_0 = if b0.orig_k >= b1.orig_k.saturating_mul(2) {
        deep_grid_x0
    } else {
        concurrent_deep_wgs_x
    };
    let deep_wgs_for_1 = if b1.orig_k >= b0.orig_k.saturating_mul(2) {
        deep_grid_x1
    } else {
        concurrent_deep_wgs_x
    };
    let num_cus = ctx.estimated_compute_units().max(1);

    let gk0 = resolve_effective_group_k_blocks(b0.group_k_blocks(), k_blk0);
    let gk1 = resolve_effective_group_k_blocks(b1.group_k_blocks(), k_blk1);
    let deep0 = b0.has_deep_bands();
    let deep1 = b1.has_deep_bands();

    let total_part_cap = scratch.splitk_partials_buf.byte_len();
    let sum_m = (b0.orig_m as usize).saturating_add(b1.orig_m as usize).max(1);
    let b0_part_cap = ((total_part_cap.saturating_mul(b0.orig_m as usize)) / sum_m) & !255;
    let Some((prim0, deep_s0, tot0, tps0, part_bytes0)) = plan_subtractive_seven_octave_split_k(
        b0.orig_m,
        b0.orig_k,
        token_count,
        active_sg,
        deep_sg0,
        num_cus,
        wgs_for_0,
        deep_wgs_for_0,
        gk0,
        deep0,
        b0_part_cap,
    ) else {
        return Ok(false);
    };
    let part_bytes0_aligned = (part_bytes0 + align - 1) & !(align - 1);
    let rem_part_cap = total_part_cap.saturating_sub(part_bytes0_aligned);
    let Some((prim1, deep_s1, tot1, tps1, part_bytes1)) = plan_subtractive_seven_octave_split_k(
        b1.orig_m,
        b1.orig_k,
        token_count,
        active_sg,
        deep_sg1,
        num_cus,
        wgs_for_1,
        deep_wgs_for_1,
        gk1,
        deep1,
        rem_part_cap,
    ) else {
        return Ok(false);
    };
    let part_bytes1_aligned = (part_bytes1 + align - 1) & !(align - 1);
    if part_bytes0_aligned.saturating_add(part_bytes1_aligned) > total_part_cap {
        return Ok(false);
    }

    let act_slice0 = BufferBinding::slice(&scratch.sliced_act_buf, 0, act_bytes0 as u64);
    let act_slice1 = BufferBinding::slice(&scratch.sliced_act_buf, act_bytes0 as u64, act_bytes1 as u64);
    let part_slice0 = BufferBinding::slice(&scratch.splitk_partials_buf, 0, part_bytes0_aligned as u64);
    let part_slice1 = BufferBinding::slice(
        &scratch.splitk_partials_buf,
        part_bytes0_aligned as u64,
        part_bytes1_aligned as u64,
    );

    // 1. Concurrent Stage-A into disjoint `sliced_act_buf` slices + non-finite slots 0 & 1.
    scratch.clear_stage_a_cache();
    record_subtractive_seven_octave_stage_a_slice_pass(
        ctx,
        rec,
        in0,
        w0.column_shift_buf.as_deref().map(BufferBinding::whole),
        act_slice0,
        scratch.nonfinite_indirect_slot_binding(0),
        token_count,
        b0.orig_k,
        base_words0,
        base_words0,
        gk0,
        act_layout_mode,
        false,
        act_dtype,
    )?;
    record_subtractive_seven_octave_stage_a_slice_pass(
        ctx,
        rec,
        in1,
        w1.column_shift_buf.as_deref().map(BufferBinding::whole),
        act_slice1,
        scratch.nonfinite_indirect_slot_binding(1),
        token_count,
        b1.orig_k,
        base_words1,
        base_words1,
        gk1,
        act_layout_mode,
        false,
        act_dtype,
    )?;
    rec.compute_barrier();

    // 2. Concurrent `Pass 1A` + `Pass 1B` across both projections.
    let mut pc0 = MatrixPushConstants::from_headers(b0, w0.buf2_header.as_ref(), token_count, act_dtype, out_dtype);
    pc0.act_b1_or_rem_u32 = base_words0;
    pc0.act_xt_u32 = base_words0;
    pc0.split_k_slices = tot0;
    pc0.split_k_tiles_per_slice = tps0;
    if bias0.is_some() {
        pc0.flags |= PC_FLAG_HAS_BIAS;
        pc0.bias_word_offset = 0;
    }
    let mut sub_pc0 = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(&pc0, b0, w0.buf2_header.as_ref());
    sub_pc0.group_k_blocks = gk0;

    let mut pc1 = MatrixPushConstants::from_headers(b1, w1.buf2_header.as_ref(), token_count, act_dtype, out_dtype);
    pc1.act_b1_or_rem_u32 = base_words1;
    pc1.act_xt_u32 = base_words1;
    pc1.split_k_slices = tot1;
    pc1.split_k_tiles_per_slice = tps1;
    if bias1.is_some() {
        pc1.flags |= PC_FLAG_HAS_BIAS;
        pc1.bias_word_offset = 0;
    }
    let mut sub_pc1 = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(&pc1, b1, w1.buf2_header.as_ref());
    sub_pc1.group_k_blocks = gk1;

    let jobs = [
        SubtractiveVerifyJob {
            weight: w0,
            act_binding: act_slice0,
            act_meta_binding: scratch.nonfinite_indirect_slot_binding(0),
            partials_binding: part_slice0,
            base_push_constants: sub_pc0,
            primary_slices: prim0,
            deep_slices: deep_s0,
            total_slices: tot0,
            tiles_per_slice: tps0,
            group_k_blocks: gk0,
            act_layout_mode,
            grid_x: grid_x0,
            use_coop: true,
        },
        SubtractiveVerifyJob {
            weight: w1,
            act_binding: act_slice1,
            act_meta_binding: scratch.nonfinite_indirect_slot_binding(1),
            partials_binding: part_slice1,
            base_push_constants: sub_pc1,
            primary_slices: prim1,
            deep_slices: deep_s1,
            total_slices: tot1,
            tiles_per_slice: tps1,
            group_k_blocks: gk1,
            act_layout_mode,
            grid_x: grid_x1,
            use_coop: true,
        },
    ];
    record_subtractive_seven_octave_verify_jobs(ctx, rec, scratch, &jobs, token_count, coop_wg)?;
    rec.compute_barrier();

    // 3. `Pass 2` epilogues batched on lanes `0, 1` -> `B_c2i` -> concurrent cold Kulisch +
    // non-finite fixups (coalesced when both weights are finite because `cold_kulisch` skips
    // `ACT_FLAG_HAS_COLD` tokens; serialized by `B_ci2c` when either weight has non-finite
    // exceptions) -> trailing `B_ci2c`.
    let mut sub_pc0_epi = sub_pc0;
    sub_pc0_epi.flags |= (act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
    let mut sub_pc1_epi = sub_pc1;
    sub_pc1_epi.flags |= (act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
    let mut pending_cold = Vec::with_capacity(2);
    if let Some(pending) = record_subtractive_seven_octave_epilogue_producer(
        ctx, rec, scratch, w0, act_slice0, bias0, out0, part_slice0, &sub_pc0_epi, token_count, out_dtype, 0,
    )? {
        pending_cold.push(pending);
    }
    if let Some(pending) = record_subtractive_seven_octave_epilogue_producer(
        ctx, rec, scratch, w1, act_slice1, bias1, out1, part_slice1, &sub_pc1_epi, token_count, out_dtype, 1,
    )? {
        pending_cold.push(pending);
    }
    let both_weights_finite = !b0.has_nonfinite_exceptions() && !b1.has_nonfinite_exceptions();
    rec.compute_to_indirect_barrier();
    for pending in &pending_cold {
        record_subtractive_seven_octave_cold_indirect(ctx, rec, pending)?;
    }
    if !pending_cold.is_empty() && !both_weights_finite {
        rec.compute_and_indirect_read_to_compute_barrier();
    }
    record_subtractive_seven_octave_nonfinite_fixup(ctx, rec, scratch, w0, in0, act_slice0, out0, &sub_pc0, 0, 1)?;
    record_subtractive_seven_octave_nonfinite_fixup(ctx, rec, scratch, w1, in1, act_slice1, out1, &sub_pc1, 1, 1)?;
    rec.compute_and_indirect_read_to_compute_barrier();
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
    use crate::next_gen_codec::binary_format::{bf16_pack, FormatId as CodecFormatId};
    use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId};
    use crate::next_gen_runtime::dispatch_matrix::{
        record_linear_bf16, record_linear_bf16_siblings,
    };
    use std::sync::Arc;

    fn upload_test_weight(
        ctx: &NextGenVulkanContext,
        name: &str,
        weights_bf16: &[u16],
        rows: usize,
        cols: usize,
    ) -> LoadedNextGenWeight {
        let encoded = encode_bf16_subtractive_seven_octave_tensor(
            weights_bf16,
            1,
            rows,
            cols,
            &[],
            Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            },
        )
        .expect("encode test weight");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&encoded.buf1_u32);
        let b2_bytes: &[u8] =
            bytemuck::cast_slice(encoded.buf2_u32.as_ref().expect("buf2 required"));
        LoadedNextGenWeight {
            logical_name: name.to_string(),
            format_id: FormatId::Bf16SubtractiveSevenOctave,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![rows, cols],
            buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).expect("parse b1")),
            buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).expect("parse b2")),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1")),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).expect("upload b2"))),
            column_shift_buf: None,
            paired_perm_group: None,
        }
    }

    #[test]
    fn test_nonfinite_self_reset_siblings_deep_band_and_fp32_exact() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let rows = 17usize; // odd ragged M to test BF16 odd-row partner preservation + FP32
        let cols = 65usize; // ragged K to test ragged boundary + deep-band overlay
        let in_stride_u16 = cols.div_ceil(2) * 2;

        // Weight A (finite, with a Pass-1B deep-band negative non-zero at row 1, col 3):
        //   row 0: col 0 = +1.0 (0x3F80), col 3 = +0.0
        //   row 1: col 0 = +1.0 (0x3F80), col 3 = -2^-15 (exp=112 -> >7 octaves below exp=127 -> deep band!)
        let mut w_fin = vec![0x3F80u16; rows * cols];
        w_fin[3] = 0x0000;
        w_fin[cols + 3] = bf16_pack(1, 112, 0);
        let loaded_fin = upload_test_weight(&ctx, "test.fin_deep_ragged", &w_fin, rows, cols);
        assert!(loaded_fin.buf1_header.as_ref().unwrap().has_deep_bands());
        assert!(!loaded_fin.buf1_header.as_ref().unwrap().has_nonfinite_exceptions());

        // Weight B (non-finite: row 0 col 3 = +Inf -> tests (+Inf w) * (+Inf x) == +Inf, NOT NaN!):
        let mut w_nf = vec![0x3F80u16; rows * cols];
        w_nf[3] = 0x7F80; // +Inf
        w_nf[2 * cols + 3] = 0xFF80; // -Inf
        let loaded_nf = upload_test_weight(&ctx, "test.nf_inf_x_inf", &w_nf, rows, cols);
        assert!(loaded_nf.buf1_header.as_ref().unwrap().has_nonfinite_exceptions());

        let mut x_nf = vec![0u16; 2 * in_stride_u16];
        for tok in 0..2 {
            for c in 0..cols {
                x_nf[tok * in_stride_u16 + c] = 0x3F80; // +1.0
            }
        }
        // tok 0 has +Inf at col 3; tok 1 stays 100% finite!
        x_nf[3] = 0x7F80;
        let x_nf_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_nf)).unwrap();
        let out_a_dev = ctx.allocator.alloc_device_buffer(2 * rows * 4).unwrap();
        let out_b_dev = ctx.allocator.alloc_device_buffer(2 * rows * 4).unwrap();
        let mut scratch = MatrixDispatchScratch::allocate(&ctx, 2, cols as u32, rows as u32).unwrap();

        // 1. Sibling pair `{loaded_fin (indirect), loaded_nf (direct)}` on FP32 output sharing slot 0!
        let mut rec = ctx.begin_recording(true).unwrap();
        record_linear_bf16_siblings(
            &ctx,
            &mut rec,
            &mut scratch,
            &[
                (&loaded_fin, None, BufferBinding::whole(&out_a_dev)),
                (&loaded_nf, None, BufferBinding::whole(&out_b_dev)),
            ],
            BufferBinding::whole(&x_nf_dev),
            2,
            false,
            NextGenDtype::Fp32,
        )
        .expect("record siblings nonfinite FP32");
        ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();

        // Verify indirect slot 0 self-reset cleanly back to [0, 1, 1, 0] on GPU!
        let indirect_raw = ctx
            .download_from_device(&scratch.subtractive_nonfinite_indirect_buf, 0, 16)
            .unwrap();
        let indirect_words: &[u32] = bytemuck::cast_slice(&indirect_raw);
        assert_eq!(
            indirect_words,
            &[0u32, 1u32, 1u32, 0u32],
            "indirect slot 0 failed to self-reset to [0, 1, 1, 0]"
        );

        let out_a_raw = ctx.download_from_device(&out_a_dev, 0, 2 * rows * 4).unwrap();
        let out_a: &[u32] = bytemuck::cast_slice(&out_a_raw);
        // loaded_fin tok 0: row 0 has w[0,3]=0.0 * +Inf -> qNaN (0x7FC00000);
        //                   row 1 has deep-band w[1,3]=-2^-15 * +Inf -> -Inf (0xFF800000)!
        assert_eq!(out_a[0], 0x7FC0_0000, "0.0 * +Inf FP32 expected qNaN");
        assert_eq!(out_a[1], 0xFF80_0000, "deep-band negative * +Inf FP32 expected -Inf");
        assert_eq!(out_a[rows - 1], 0x7F80_0000, "odd final row (+1.0 * +Inf) expected +Inf");
        // loaded_fin tok 1 is finite: row 0 = 64.0 (0x42800000)
        assert_eq!(out_a[rows], 0x4280_0000, "unaffected finite tok 1 row 0 corrupted");

        let out_b_raw = ctx.download_from_device(&out_b_dev, 0, 2 * rows * 4).unwrap();
        let out_b: &[u32] = bytemuck::cast_slice(&out_b_raw);
        // loaded_nf tok 0: row 0 has (+Inf w) * (+Inf x) -> +Inf (0x7F800000), NOT NaN!
        //                  row 2 has (-Inf w) * (+Inf x) -> -Inf (0xFF800000), NOT NaN!
        assert_eq!(out_b[0], 0x7F80_0000, "(+Inf w) * (+Inf x) must be +Inf, not NaN");
        assert_eq!(out_b[2], 0xFF80_0000, "(-Inf w) * (+Inf x) must be -Inf, not NaN");

        // 2. Follow-up finite dispatch on the EXACT same `scratch` verifies slot 0 stays [0, 1, 1, 0]
        //    (0 waves launched by indirect fixup) and returns exact finite outputs.
        let mut x_fin = vec![0u16; in_stride_u16];
        for c in 0..cols {
            x_fin[c] = 0x3F80;
        }
        let x_fin_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_fin)).unwrap();
        let mut rec2 = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx,
            &mut rec2,
            &mut scratch,
            &loaded_fin,
            BufferBinding::whole(&x_fin_dev),
            None,
            BufferBinding::whole(&out_a_dev),
            1,
            false,
            NextGenDtype::Fp32,
        )
        .expect("follow-up finite linear");
        ctx.submit_and_wait(&rec2.finish().unwrap()).unwrap();
        let indirect_after = ctx
            .download_from_device(&scratch.subtractive_nonfinite_indirect_buf, 0, 16)
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&indirect_after),
            &[0u32, 1u32, 1u32, 0u32]
        );
        let out_fin_raw = ctx.download_from_device(&out_a_dev, 0, rows * 4).unwrap();
        let out_fin: &[u32] = bytemuck::cast_slice(&out_fin_raw);
        assert_eq!(out_fin[0], 0x4280_0000, "follow-up finite row 0 expected 64.0");

        // 3. Mixed `[Subtractive_0, Subtractive_1, Passthrough]` siblings on non-finite input:
        //    verifies shared Stage-A skips redundant `stage_a_bf16_funnel_activation_preslice_core13`, sequential `splitk_partials_buf`
        //    consumers emit trailing barriers, and `last_subtractive_idx` self-resets slot 0 to `[0, 1, 1, 0]`
        //    despite the trailing `Passthrough` sibling, leaving a follow-up finite call exact.
        let mut w_pt = vec![0u16; rows * in_stride_u16];
        for r in 0..rows {
            for c in 0..cols {
                w_pt[r * in_stride_u16 + c] = 0x3F80; // +1.0
            }
        }
        w_pt[3] = 0x0000; // row 0 col 3 = 0.0 -> 0.0 * +Inf = qNaN on tok 0, 64.0 on tok 1
        let loaded_pt = LoadedNextGenWeight {
            logical_name: "test.trailing_passthrough".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![rows, cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_pt))
                    .expect("upload passthrough weight"),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let out_pt_dev = ctx.allocator.alloc_device_buffer(2 * rows * 4).unwrap();

        let mut rec3 = ctx.begin_recording(true).unwrap();
        record_linear_bf16_siblings(
            &ctx,
            &mut rec3,
            &mut scratch,
            &[
                (&loaded_fin, None, BufferBinding::whole(&out_a_dev)),
                (&loaded_nf, None, BufferBinding::whole(&out_b_dev)),
                (&loaded_pt, None, BufferBinding::whole(&out_pt_dev)),
            ],
            BufferBinding::whole(&x_nf_dev),
            2,
            false,
            NextGenDtype::Fp32,
        )
        .expect("record mixed [Subtractive_0, Subtractive_1, Passthrough] nonfinite FP32");
        ctx.submit_and_wait(&rec3.finish().unwrap()).unwrap();

        let indirect_mixed = ctx
            .download_from_device(&scratch.subtractive_nonfinite_indirect_buf, 0, 16)
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&indirect_mixed),
            &[0u32, 1u32, 1u32, 0u32],
            "mixed [Subtractive_0, Subtractive_1, Passthrough] failed to self-reset slot 0 to [0, 1, 1, 0]"
        );

        let out_a_mixed_raw = ctx.download_from_device(&out_a_dev, 0, 2 * rows * 4).unwrap();
        let out_a_mixed: &[u32] = bytemuck::cast_slice(&out_a_mixed_raw);
        assert_eq!(out_a_mixed[0], 0x7FC0_0000, "mixed Subtractive_0 0.0 * +Inf expected qNaN");
        assert_eq!(out_a_mixed[1], 0xFF80_0000, "mixed Subtractive_0 deep-band negative * +Inf expected -Inf");
        assert_eq!(out_a_mixed[rows - 1], 0x7F80_0000, "mixed Subtractive_0 odd final row expected +Inf");
        assert_eq!(out_a_mixed[rows], 0x4280_0000, "mixed Subtractive_0 finite tok 1 row 0 expected 64.0");

        let out_b_mixed_raw = ctx.download_from_device(&out_b_dev, 0, 2 * rows * 4).unwrap();
        let out_b_mixed: &[u32] = bytemuck::cast_slice(&out_b_mixed_raw);
        assert_eq!(out_b_mixed[0], 0x7F80_0000, "mixed Subtractive_1 (+Inf w) * (+Inf x) expected +Inf");
        assert_eq!(out_b_mixed[2], 0xFF80_0000, "mixed Subtractive_1 (-Inf w) * (+Inf x) expected -Inf");

        let out_pt_raw = ctx.download_from_device(&out_pt_dev, 0, 2 * rows * 4).unwrap();
        let out_pt: &[u32] = bytemuck::cast_slice(&out_pt_raw);
        assert_eq!(out_pt[0], 0x7FC0_0000, "mixed Passthrough 0.0 * +Inf expected qNaN");
        assert_eq!(out_pt[1], 0x7F80_0000, "mixed Passthrough +1.0 * +Inf expected +Inf");
        assert_eq!(out_pt[rows], 0x4280_0000, "mixed Passthrough finite tok 1 row 0 expected 64.0");
        assert_eq!(out_pt[rows + 1], 0x4282_0000, "mixed Passthrough finite tok 1 row 1 expected 65.0");

        // Follow-up finite dispatch on the exact same `scratch` verifies slot 0 stays `[0, 1, 1, 0]`
        // and finite outputs remain bit-exact after the mixed trailing-Passthrough non-finite batch.
        let mut rec4 = ctx.begin_recording(true).unwrap();
        record_linear_bf16(
            &ctx,
            &mut rec4,
            &mut scratch,
            &loaded_fin,
            BufferBinding::whole(&x_fin_dev),
            None,
            BufferBinding::whole(&out_a_dev),
            1,
            false,
            NextGenDtype::Fp32,
        )
        .expect("follow-up finite linear after mixed Passthrough siblings");
        ctx.submit_and_wait(&rec4.finish().unwrap()).unwrap();

        let indirect_after_mixed = ctx
            .download_from_device(&scratch.subtractive_nonfinite_indirect_buf, 0, 16)
            .unwrap();
        assert_eq!(
            bytemuck::cast_slice::<u8, u32>(&indirect_after_mixed),
            &[0u32, 1u32, 1u32, 0u32],
            "follow-up finite dispatch left indirect slot 0 dirty"
        );
        let out_fin_after_raw = ctx.download_from_device(&out_a_dev, 0, rows * 4).unwrap();
        let out_fin_after: &[u32] = bytemuck::cast_slice(&out_fin_after_raw);
        assert_eq!(
            out_fin_after[0], 0x4280_0000,
            "follow-up finite row 0 after mixed siblings expected 64.0"
        );
        assert_eq!(
            out_fin_after[rows - 1], 0x4282_0000,
            "follow-up finite odd final row after mixed siblings expected 65.0"
        );
    }

    #[test]
    fn test_plan_subtractive_seven_octave_split_k() {
        const CAP_128_MIB: usize = 128 * 1024 * 1024;

        // 1. Qwen3-8B stacked `gate_up` `[24576, 4096]` on 64-CU R9700 (`base = 192 >= 75%` of 256,
        //    BF16 deep pass `deep_sg = 4` -> `deep_base = 384 >= 6 * 64`):
        //    delegates cleanly to `plan_mode_a_swar_coop_split_k` (`primary_slices = 1`, 64 blk/slice)
        //    and sets `deep_slices = 1` (12 MiB <= 128 MiB) without inflating
        //    `verify_pass2` Split-K partial traffic.
        let gate_up_n16 = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("gate_up N=16 plan");
        assert_eq!(gate_up_n16, (1, 1, 2, 64, 12_582_912));

        // Same split at `N = 8` (dual-window `K = 7` Verify).
        let gate_up_n8 = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            8,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("gate_up N=8 plan");
        assert_eq!(gate_up_n8, (1, 1, 2, 64, 6_291_456));

        // Without deep bands, `primary_slices == 1` and `deep_slices == 0`.
        let gate_up_no_deep = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            false,
            CAP_128_MIB,
        )
        .expect("gate_up no-deep plan");
        assert_eq!(gate_up_no_deep, (1, 0, 1, 64, 6_291_456));

        // 2. Qwen3-8B `down_proj` `[4096, 12288]` on 64-CU R9700 (`base = 32`, `deep_base = 64 < 128`):
        //    `primary_slices == 8` (`8 * 32 = 256`), `deep_slices == 4` (concurrent-aware cap `4`).
        let down_proj = plan_subtractive_seven_octave_split_k(
            4_096,
            12_288,
            16,
            8,
            4,
            64,
            32,
            64,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("down_proj N=16 plan");
        assert_eq!(down_proj, (8, 4, 12, 24, 12_582_912));

        // Qwen3-8B `o_proj` `[4096, 4096]` (`base = 32`, `deep_base = 64 < 128`) &
        // `{Q,K,V}` (`concurrent_wg_x = 48`, `concurrent_deep_wg_x = 96 < 128`).
        let o_proj = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            64,
            32,
            64,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("o_proj N=16 plan");
        assert_eq!(o_proj, (8, 4, 12, 8, 12_582_912));

        let qkv_q = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            64,
            48,
            96,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("qkv Q N=16 plan");
        assert_eq!(qkv_q, (4, 4, 8, 16, 8_388_608));

        // Large-batch `gate_up` (`N = 32`, `base_deep_workgroups = 384 * 2 = 768 >= 384`):
        // concurrent-aware cap clamps `deep_slices = 1`.
        let gate_up_n32 = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            32,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("gate_up N=32 plan");
        assert_eq!(gate_up_n32, (1, 1, 2, 64, 25_165_824));

        // 3. No multi-wave `primary_slices == 1` override when `plan_mode_a_swar_coop_split_k`
        //    keeps `primary_slices == 1` (`base = 160` / `deep_base = 320` on 64-CU,
        //    `base = 128` / `deep_base = 256` on 48-CU).
        let no_override_64cu = plan_subtractive_seven_octave_split_k(
            20_480,
            3_072,
            16,
            8,
            4,
            64,
            160,
            320,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("base=160 64-CU plan");
        assert_eq!(no_override_64cu.0, 1);
        assert_eq!(no_override_64cu.1, 1);
        assert_eq!(no_override_64cu.3, 48);

        let no_override_48cu = plan_subtractive_seven_octave_split_k(
            16_384,
            3_072,
            16,
            8,
            4,
            48,
            128,
            256,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("base=128 48-CU plan");
        assert_eq!(no_override_48cu.0, 1);
        assert_eq!(no_override_48cu.1, 1);
        assert_eq!(no_override_48cu.3, 48);

        // 3b. Dynamic CU scaling across 16 / 64 / 128 CUs on identical [4096, 4096] shape
        // (`base_deep_workgroups = 64` at BF16 `deep_sg = 4`):
        // - 16 CUs: target_primary = 64 -> primary = 2; max_deep (64 >= 2*16) = 2, target_deep = 128 -> deep = 2.
        // - 64 CUs: target_primary = 256 -> primary = 8; max_deep (64 < 2*64) = 4, target_deep = 512 -> deep = 4.
        // - 128 CUs: target_primary = 512 -> primary = 16; max_deep (64 < 2*128) = 4, target_deep = 1024 -> deep = 4.
        let scale_16cu = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            16,
            32,
            64,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("16-CU scaling plan");
        let scale_64cu = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            64,
            32,
            64,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("64-CU scaling plan");
        let scale_128cu = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            128,
            32,
            64,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("128-CU scaling plan");
        assert_eq!((scale_16cu.0, scale_16cu.1), (2, 2));
        assert_eq!((scale_64cu.0, scale_64cu.1), (8, 4));
        assert_eq!((scale_128cu.0, scale_128cu.1), (16, 4));
        // On base_deep_workgroups = 384 (BF16 `deep_sg = 4`): 16 CUs (>= 6*16=96 -> max_deep=1),
        // 128 CUs (>= 2*128=256 -> max_deep=2).
        let deep_16cu = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            16,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("16-CU deep plan");
        let deep_128cu = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            128,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("128-CU deep plan");
        assert_eq!(deep_16cu.1, 1);
        assert_eq!(deep_128cu.1, 2);

        // 3c. FP16 (`deep_sg = 8`, 128 rows/WG) preserves full 128-row/WG deep occupancy
        //     (e.g. Pythia-410M `up_proj` `[4096, 1024]`, `N = 8`, 64 CUs -> `deep_base = 32`).
        let pythia_fp16_up = plan_subtractive_seven_octave_split_k(
            4_096,
            1_024,
            8,
            8,
            8,
            64,
            32,
            32,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("FP16 Pythia up_proj plan");
        assert_eq!(pythia_fp16_up, (8, 4, 12, 2, 6_291_456));

        // 4. Ragged dimensions safety (`M = 17, K = 65` tiny ragged & `K = 3969` ragged-K with 63 blk64).
        let tiny_ragged = plan_subtractive_seven_octave_split_k(
            17,
            65,
            2,
            8,
            4,
            64,
            1,
            1,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("tiny ragged plan");
        assert_eq!(tiny_ragged.0, 1);
        assert_eq!(tiny_ragged.1, 1);
        assert_eq!(tiny_ragged.2, 2);
        assert_eq!(tiny_ragged.3, 2);

        let ragged_k = plan_subtractive_seven_octave_split_k(
            24_576,
            3_969,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            CAP_128_MIB,
        )
        .expect("ragged K=3969 plan");
        assert_eq!(ragged_k.0, 1);
        assert_eq!(ragged_k.1, 1);
        assert_eq!(ragged_k.2, 2);
        assert_eq!(ragged_k.3, 64);
        assert_eq!(ragged_k.3 % 2, 0);
        assert!((ragged_k.0 - 1) * ragged_k.3 < 63);
        assert!(ragged_k.0 * ragged_k.3 >= 63);

        // 5. Small-cap safety on `gate_up` (`one_slice_bytes = 6 MiB`) and `deep_slices` halving
        //    on `o_proj` (`one_slice_bytes = 1 MiB`).
        let one_slice_bytes = 16usize * 24_576 * 16;
        assert!(plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            one_slice_bytes,
        )
        .is_none());

        let cap_2_slices = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            2 * one_slice_bytes,
        )
        .expect("2-slice cap plan");
        assert_eq!(cap_2_slices, (1, 1, 2, 64, 2 * one_slice_bytes));

        let cap_3_slices = plan_subtractive_seven_octave_split_k(
            24_576,
            4_096,
            16,
            8,
            4,
            64,
            192,
            384,
            2,
            true,
            3 * one_slice_bytes,
        )
        .expect("3-slice cap plan");
        assert_eq!(cap_3_slices, (1, 1, 2, 64, 2 * one_slice_bytes));

        let o_proj_one_slice = 16usize * 4_096 * 16;
        let o_proj_cap_10 = plan_subtractive_seven_octave_split_k(
            4_096,
            4_096,
            16,
            8,
            4,
            64,
            32,
            64,
            2,
            true,
            10 * o_proj_one_slice,
        )
        .expect("o_proj 10-slice cap plan");
        assert_eq!(o_proj_cap_10, (8, 2, 10, 8, 10 * o_proj_one_slice));
    }
}
