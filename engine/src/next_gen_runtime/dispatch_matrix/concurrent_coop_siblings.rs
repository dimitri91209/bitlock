// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Concurrent `CoopMat` sibling projection dispatcher (`{Q, K, V}`, `{Gate, Up}`)
//! (`engine/src/next_gen_runtime/dispatch_matrix/concurrent_coop_siblings.rs`).
//!
//! Dispatches all compatible `CoopMat` siblings concurrently using disjoint `256 B`-aligned
//! `Split-K` partial slices and a single shared barrier before Pass-2 epilogues.
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix::linear_siblings`.
//! Calls: `super::{planning, stage_a}`, `crate::next_gen_runtime::{abi, buffer_arena, subtractive_seven_octave, vulkan_context}`.

use super::stage_a::{MatrixDispatchScratch, VerifyStageFilter};
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, SubtractiveSevenOctavePushConstants,
    PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_HAS_BIAS, SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_coop_eligible,
    is_subtractive_seven_octave_verify_eligible, plan_subtractive_seven_octave_split_k,
    plan_subtractive_seven_octave_tier_bc_split_k, record_subtractive_seven_octave_epilogue,
    record_subtractive_seven_octave_nonfinite_fixup,
    record_subtractive_seven_octave_verify_jobs, select_subtractive_verify_act_layout_mode,
    subtractive_coop_active_subgroups, subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
    validate_subtractive_seven_octave_capabilities, SubtractiveVerifyJob,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Per-sibling Stage-A activation binding descriptor for concurrent Verify.
#[derive(Clone, Copy)]
pub(super) struct SiblingActBinding {
    pub(super) act_slice: BufferBinding,
    pub(super) residual_band_offset: u32,
    pub(super) transposed_act_offset: u32,
    pub(super) group_k_blocks: u32,
    pub(super) nonfinite_indirect_slot: usize,
}

/// Dispatch all `bfp16_coop` sibling projections concurrently using disjoint `256 B`-aligned
/// slices of `scratch.splitk_partials_buf` for 2-pass Mode-A SWAR siblings (`S > 1`), followed
/// by a single compute barrier and concurrent Pass-2 epilogue dispatches (`2` barriers total
/// instead of serializing `{gate, up}` or `{Q, K, V}` with `4–6` barriers).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_concurrent_bfp16_coop_siblings(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    sibling_act_bindings: &[SiblingActBinding],
    token_count: u32,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    for &(weight, _, _) in siblings {
        validate_subtractive_seven_octave_capabilities(ctx, weight, false)?;
    }
    let subtractive_coop_wg = subtractive_coop_wg_size(ctx);
    let subtractive_subgroups_per_wg =
        subtractive_coop_active_subgroups(ctx, subtractive_coop_wg);
    let subtractive_rows_per_wg = subtractive_coop_rows_per_wg(ctx, subtractive_coop_wg);
    let num_compute_units = ctx.estimated_compute_units().max(1);
    let concurrent_workgroups_x: u32 = siblings
        .iter()
        .filter_map(|&(weight, _, _)| {
            let header = weight.buf1_header.as_ref()?;
            let wg_rows = if is_subtractive_seven_octave_coop_eligible(ctx, weight) {
                subtractive_rows_per_wg
            } else {
                16
            };
            Some(header.orig_m.div_ceil(wg_rows).max(1))
        })
        .fold(0u32, u32::saturating_add);
    let bf16_deep_wg = clamp_subtractive_wg_size(ctx, 128).min(subtractive_coop_wg);
    let bf16_deep_subgroups_per_wg = subtractive_coop_active_subgroups(ctx, bf16_deep_wg);
    let concurrent_deep_workgroups_x: u32 = siblings
        .iter()
        .filter_map(|&(weight, _, _)| {
            let header = weight.buf1_header.as_ref()?;
            let deep_wg_rows = if is_subtractive_seven_octave_coop_eligible(ctx, weight) {
                let deep_sg = if header.is_fp16_subtractive_four_octave() {
                    subtractive_subgroups_per_wg
                } else {
                    bf16_deep_subgroups_per_wg
                };
                16u32.saturating_mul(deep_sg)
            } else {
                16
            };
            Some(header.orig_m.div_ceil(deep_wg_rows).max(1))
        })
        .fold(0u32, u32::saturating_add);

    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    let total_partials_cap = scratch.splitk_partials_buf.byte_len();
    let sib_min_bytes: Vec<usize> = siblings
        .iter()
        .map(|&(weight, _, _)| {
            let Some(header) = weight.buf1_header.as_ref() else {
                return 0usize;
            };
            let has_subtractive_deep = is_subtractive_seven_octave_coop_eligible(ctx, weight)
                && header.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let min_slices = 1usize + usize::from(has_subtractive_deep);
            let one_slice = (token_count as usize)
                .saturating_mul(header.orig_m as usize)
                .saturating_mul(16)
                .max(256);
            (one_slice.saturating_mul(min_slices) + 255) & !255
        })
        .collect();
    let sib_orig_m: Vec<usize> = siblings
        .iter()
        .map(|&(weight, _, _)| {
            weight
                .buf1_header
                .as_ref()
                .map_or(0usize, |h| h.orig_m as usize)
        })
        .collect();
    let mut partials_cursor = 0usize;
    let mut subtractive_jobs: Vec<SubtractiveVerifyJob<'_>> = Vec::new();
    let mut subtractive_nonfinite_jobs: Vec<(
        &LoadedNextGenWeight,
        BufferBinding,
        BufferBinding,
        SubtractiveSevenOctavePushConstants,
        usize,
    )> = Vec::new();
    let mut epilogue_jobs: Vec<(
        &LoadedNextGenWeight,
        BufferBinding,
        Option<BufferBinding>,
        BufferBinding,
        BufferBinding,
        MatrixPushConstants,
        SubtractiveSevenOctavePushConstants,
    )> = Vec::new();

    for (sibling_idx, &(weight, bias_binding, output_binding)) in siblings.iter().enumerate() {
        let buf1_header = weight.buf1_header.as_ref().unwrap();
        let SiblingActBinding {
            act_slice,
            residual_band_offset,
            transposed_act_offset,
            group_k_blocks,
            nonfinite_indirect_slot,
        } = sibling_act_bindings[sibling_idx];
        let mut push_constants = MatrixPushConstants::from_headers(
            buf1_header,
            weight.buf2_header.as_ref(),
            token_count,
            act_dtype,
            out_dtype,
        );
        push_constants.act_b1_or_rem_u32 = residual_band_offset;
        push_constants.act_xt_u32 = transposed_act_offset;
        if bias_binding.is_some() {
            push_constants.flags |= PC_FLAG_HAS_BIAS;
            push_constants.bias_word_offset = 0;
        }
        let remaining_partials = total_partials_cap.saturating_sub(partials_cursor);
        let reserved_tail_bytes: usize = sib_min_bytes[(sibling_idx + 1)..].iter().sum();
        let max_safe_for_sibling = remaining_partials.saturating_sub(reserved_tail_bytes);
        let tail_m: usize = sib_orig_m[sibling_idx..].iter().sum::<usize>().max(1);
        let fair_share = (((remaining_partials as u128)
            .saturating_mul(sib_orig_m[sibling_idx] as u128))
            / (tail_m as u128)) as usize;
        let sibling_partials_budget = fair_share
            .max(sib_min_bytes[sibling_idx])
            .min(max_safe_for_sibling)
            & !255;
        let use_subtractive_verify = is_subtractive_seven_octave_verify_eligible(ctx, weight);
        if use_subtractive_verify {
            let use_coop = is_subtractive_seven_octave_coop_eligible(ctx, weight);
            let act_layout_mode = select_subtractive_verify_act_layout_mode(ctx, weight, token_count);
            let has_deep_bands = use_coop
                && buf1_header.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let deep_subgroups_per_wg = if buf1_header.is_fp16_subtractive_four_octave() {
                subtractive_subgroups_per_wg
            } else {
                bf16_deep_subgroups_per_wg
            };
            let splitk_plan = if use_coop {
                plan_subtractive_seven_octave_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    subtractive_subgroups_per_wg,
                    deep_subgroups_per_wg,
                    num_compute_units,
                    concurrent_workgroups_x,
                    concurrent_deep_workgroups_x,
                    group_k_blocks,
                    has_deep_bands,
                    sibling_partials_budget,
                )
            } else {
                plan_subtractive_seven_octave_tier_bc_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    num_compute_units,
                    concurrent_workgroups_x,
                    group_k_blocks,
                    sibling_partials_budget,
                )
            };
            let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_bytes)) =
                splitk_plan
            else {
                return Err(format!(
                    "SubtractiveSevenOctave sibling Verify partials ({} rows x {} tokens) exceed splitk_partials_buf remaining capacity ({} bytes)",
                    buf1_header.orig_m, token_count, remaining_partials
                ));
            };
            let partials_slice = BufferBinding::slice(
                &scratch.splitk_partials_buf,
                partials_cursor as u64,
                aligned_bytes as u64,
            );
            partials_cursor += aligned_bytes;
            push_constants.split_k_slices = total_slices;
            push_constants.split_k_tiles_per_slice = tiles_per_slice;
            let mut sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                &push_constants,
                buf1_header,
                weight.buf2_header.as_ref(),
            );
            sub_pc.group_k_blocks = group_k_blocks;
            let wg_rows = if use_coop { subtractive_rows_per_wg } else { 16 };
            let grid_x = buf1_header.orig_m.div_ceil(wg_rows).max(1);
            subtractive_jobs.push(SubtractiveVerifyJob {
                weight,
                act_binding: act_slice,
                act_meta_binding: scratch.nonfinite_indirect_slot_binding(nonfinite_indirect_slot),
                partials_binding: partials_slice,
                base_push_constants: sub_pc,
                primary_slices,
                deep_slices,
                total_slices,
                tiles_per_slice,
                group_k_blocks,
                act_layout_mode,
                grid_x,
                use_coop,
            });
            if matches!(
                scratch.verify_stage_filter,
                VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
            ) {
                let mut epi_sub_pc = sub_pc;
                epi_sub_pc.flags |= (act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                epilogue_jobs.push((
                    weight,
                    act_slice,
                    bias_binding,
                    output_binding,
                    partials_slice,
                    push_constants,
                    epi_sub_pc,
                ));
                if scratch.verify_stage_filter == VerifyStageFilter::All {
                    subtractive_nonfinite_jobs.push((
                        weight,
                        act_slice,
                        output_binding,
                        sub_pc,
                        nonfinite_indirect_slot,
                    ));
                }
            }
            continue;
        }
        return Err(format!(
            "record_concurrent_bfp16_coop_siblings: unsupported non-subtractive sibling format {:?}",
            weight.format_id
        ));
    }
    if !subtractive_jobs.is_empty() {
        record_subtractive_seven_octave_verify_jobs(
            ctx,
            recorder,
            scratch,
            &subtractive_jobs,
            token_count,
            subtractive_coop_wg,
        )?;
    }
    recorder.compute_barrier();
    if !epilogue_jobs.is_empty() {
        let total_chunks = epilogue_jobs.len().div_ceil(super::KULISCH_COLD_LANES);
        for (chunk_idx, chunk) in epilogue_jobs.chunks(super::KULISCH_COLD_LANES).enumerate() {
            let mut pending_cold = Vec::with_capacity(chunk.len());
            for (
                lane_index,
                (
                    weight,
                    act_slice,
                    bias_binding,
                    output_binding,
                    partials_slice,
                    push_constants,
                    epi_sub_pc,
                ),
            ) in chunk.iter().enumerate()
            {
                if matches!(
                    weight.format_id,
                    FormatId::Bf16SubtractiveSevenOctave | FormatId::Fp16SubtractiveFourOctave
                ) {
                    if weight.buf1_header.is_some() {
                        if let Some(pending) =
                            crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_epilogue_producer(
                                ctx,
                                recorder,
                                scratch,
                                weight,
                                *act_slice,
                                *bias_binding,
                                *output_binding,
                                *partials_slice,
                                epi_sub_pc,
                                token_count,
                                out_dtype,
                                lane_index,
                            )?
                        {
                            pending_cold.push(pending);
                        }
                    } else {
                        record_subtractive_seven_octave_epilogue(
                            ctx,
                            recorder,
                            *bias_binding,
                            *output_binding,
                            *partials_slice,
                            push_constants,
                            token_count,
                            out_dtype,
                        )?;
                    }
                } else {
                    return Err(format!(
                        "record_concurrent_bfp16_coop_siblings: unsupported epilogue format {:?}",
                        weight.format_id
                    ));
                }
            }
            let is_last_chunk = chunk_idx + 1 == total_chunks;
            if !is_last_chunk || subtractive_nonfinite_jobs.is_empty() {
                if pending_cold.is_empty() {
                    recorder.compute_barrier();
                } else {
                    super::record_batched_kulisch_indirects(
                        recorder,
                        &pending_cold,
                        true,
                        |rec, pending| {
                            crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_cold_indirect(
                                ctx, rec, pending,
                            )
                        },
                    )?;
                }
            } else {
                // When every sibling weight is finite (`!has_nonfinite_exceptions()`, 100% of real
                // model weights), `cold_kulisch` returns early on any token with `ACT_FLAG_HAS_COLD`
                // while `nonfinite_fixup` writes exclusively to those non-finite tokens -> strictly
                // disjoint token writes allow coalescing both indirect dispatches into ONE single
                // `compute_to_indirect_barrier()` + ONE trailing `compute_and_indirect_read_to_compute_barrier()`.
                let all_weights_finite = subtractive_nonfinite_jobs.iter().all(|&(weight, _, _, _, _)| {
                    !weight
                        .buf1_header
                        .as_ref()
                        .is_some_and(crate::next_gen_runtime::abi::Buffer1Header::has_nonfinite_exceptions)
                });
                recorder.compute_to_indirect_barrier();
                for pending in &pending_cold {
                    crate::next_gen_runtime::subtractive_seven_octave::verify_dispatch::record_subtractive_seven_octave_cold_indirect(
                        ctx, recorder, pending,
                    )?;
                }
                if !pending_cold.is_empty() && !all_weights_finite {
                    recorder.compute_and_indirect_read_to_compute_barrier();
                }
                let mut slot_indirect_counts = [0u32; SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS];
                let mut slot_direct_counts = [0u32; SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS];
                for &(weight, _, _, _, slot_idx) in &subtractive_nonfinite_jobs {
                    if weight
                        .buf1_header
                        .as_ref()
                        .is_some_and(crate::next_gen_runtime::abi::Buffer1Header::has_nonfinite_exceptions)
                    {
                        slot_direct_counts[slot_idx] += 1;
                    } else {
                        slot_indirect_counts[slot_idx] += 1;
                    }
                }
                for &(weight, act_slice, output_binding, ref sub_pc, slot_idx) in
                    &subtractive_nonfinite_jobs
                {
                    let is_direct = weight
                        .buf1_header
                        .as_ref()
                        .is_some_and(crate::next_gen_runtime::abi::Buffer1Header::has_nonfinite_exceptions);
                    let reset_consumers = if slot_indirect_counts[slot_idx] > 0 {
                        if is_direct {
                            0
                        } else {
                            slot_indirect_counts[slot_idx]
                        }
                    } else {
                        slot_direct_counts[slot_idx]
                    };
                    record_subtractive_seven_octave_nonfinite_fixup(
                        ctx,
                        recorder,
                        scratch,
                        weight,
                        input_bf16,
                        act_slice,
                        output_binding,
                        sub_pc,
                        slot_idx,
                        reset_consumers,
                    )?;
                }
                scratch.clear_stage_a_cache();
                recorder.compute_and_indirect_read_to_compute_barrier();
            }
        }
    }
    Ok(())
}
