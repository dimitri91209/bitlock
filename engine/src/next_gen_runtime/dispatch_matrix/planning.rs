// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware capability predicates, `Split-K` / `CoopMat` planners, and Mode-A SWAR Pass-2 epilogue
//! (`engine/src/next_gen_runtime/dispatch_matrix/planning.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix::{concurrent_coop_siblings, linear_siblings, linear_single, moe_dispatch}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, splitk_planner, subtractive_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    NEXTGEN_STORAGE_FLAG_COOP_MAT, NEXTGEN_STORAGE_FLAG_INT_DOT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::is_subtractive_seven_octave_verify_eligible;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;

#[inline]
pub(crate) fn ctx_has_coop_mat(ctx: &NextGenVulkanContext) -> bool {
    (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
}

#[inline]
pub(crate) fn ctx_has_int_dot(ctx: &NextGenVulkanContext) -> bool {
    (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_INT_DOT) != 0
}

#[inline]
pub(crate) fn clamp_wg_override(ctx: &NextGenVulkanContext, requested_wg: u32) -> u32 {
    requested_wg.min(ctx.caps.max_compute_work_group_invocations.max(64))
}

/// Compute `(split_k_slices, tiles_per_slice, aligned_partials_bytes)` for two-pass
/// `CoopMat` `Split-K`, saturating `1` full wave (`<= 4 * num_compute_units` workgroups, e.g.
/// `<= 256` WGs on a `64`-CU R9700, capped at `SPLITK_MAX_SLICES = 16` per `ZERO_TO_ONE_SPEC.md`
/// §6.4) without creating 2nd-wave CU tails or trailing-slice load imbalance, strictly bounded by
/// `max_partials_bytes`.
///
/// Returns `None` when `base_workgroups >= target_workgroups` or when partials exceed capacity.
#[inline]
pub(crate) fn plan_mode_a_swar_coop_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    max_partials_bytes: usize,
) -> Option<(u32, u32, usize)> {
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let one_slice_aligned = (one_slice_bytes + 255) & !255;
    if one_slice_aligned > max_partials_bytes {
        return None;
    }
    let rows_per_workgroup = 16u32.saturating_mul(subgroups_per_workgroup.max(1));
    let workgroups_x = original_rows.div_ceil(rows_per_workgroup).max(1);
    let token_tiles = token_count.div_ceil(16).max(1);
    let num_blk64 = original_cols.div_ceil(64).max(1);
    let effective_group_k = group_k_blocks.min(num_blk64).max(1);
    let target_workgroups = num_compute_units.max(1).saturating_mul(4);
    let base_workgroups = concurrent_workgroups_x
        .max(workgroups_x)
        .saturating_mul(token_tiles)
        .max(1);
    if base_workgroups >= target_workgroups {
        return None;
    }
    // Floor division avoids 2nd-wave CU tails (e.g. Qwen3-8B {Q,K,V} base=48 -> S=4 single-wave
    // 192 WGs; {gate,up} base=192 -> S=1 single-wave 192 WGs halving Pass-2 partials traffic;
    // o_proj / down_proj base=32 -> S=8 exact 256 WGs).
    let max_single_wave_slices = (target_workgroups / base_workgroups).max(1);
    let max_slices_by_k = (num_blk64 / 4)
        .clamp(1, crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES);
    let max_slices_by_group = num_blk64.div_ceil(effective_group_k).max(1);
    let max_slices_by_cap = (max_partials_bytes / one_slice_bytes)
        .clamp(1, crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES as usize)
        as u32;
    let mut split_k_slices = max_single_wave_slices
        .min(max_slices_by_k)
        .min(max_slices_by_group)
        .min(max_slices_by_cap)
        .max(1);
    // Prefer an exact divisor of `num_blk64` when it maintains >= 75% CU fill so every slice
    // executes identical `tiles_per_slice` work (e.g. 5 -> 4 for K=4096 -> exact 16 tiles/slice).
    if split_k_slices > 1 && (num_blk64 % split_k_slices) != 0 {
        let min_fill_workgroups = target_workgroups.saturating_mul(3) / 4;
        let mut candidate_slices = split_k_slices - 1;
        while candidate_slices >= 2 {
            if (num_blk64 % candidate_slices) == 0
                && candidate_slices.saturating_mul(base_workgroups) >= min_fill_workgroups
            {
                split_k_slices = candidate_slices;
                break;
            }
            candidate_slices -= 1;
        }
    }
    loop {
        // Align `tiles_per_slice` to a multiple of `effective_group_k` so every Split-K slice
        // starts on a `group_k_blocks`-aligned boundary matching `stage_a_bf16_funnel_activation_preslice_core13` 1:1.
        let aligned_tiles_per_slice = num_blk64
            .div_ceil(split_k_slices)
            .div_ceil(effective_group_k)
            .saturating_mul(effective_group_k);
        let actual_slices = num_blk64.div_ceil(aligned_tiles_per_slice).max(1);
        let total_bytes = (token_count as usize)
            .saturating_mul(original_rows as usize)
            .saturating_mul(actual_slices as usize)
            .saturating_mul(16)
            .max(256);
        let aligned_bytes = (total_bytes + 255) & !255;
        if aligned_bytes <= max_partials_bytes {
            return Some((actual_slices, aligned_tiles_per_slice, aligned_bytes));
        }
        if split_k_slices <= 1 {
            return None;
        }
        split_k_slices -= 1;
    }
}


#[inline]
pub(super) fn sibling_uses_bfp16_coop(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    _n: u32,
    is_mode_a_draft: bool,
) -> bool {
    !is_mode_a_draft && is_subtractive_seven_octave_verify_eligible(ctx, weight)
}

#[inline]
pub(super) fn sibling_uses_karatsuba_coop(
    _ctx: &NextGenVulkanContext,
    _weight: &LoadedNextGenWeight,
    _n: u32,
    _is_mode_a_draft: bool,
) -> bool {
    false
}

