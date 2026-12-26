// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hardware capability predicates, `Split-K` / `CoopMat` planners, and Mode-A SWAR Pass-2 epilogue
//! (`engine/src/next_gen_runtime/dispatch_matrix/planning.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix::{concurrent_coop_siblings, linear_siblings, linear_single, moe_dispatch}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, splitk_planner, subtractive_seven_octave, vulkan_context}`.

use super::stage_a::BF16_KARATSUBA_CROSSOVER_N;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenLayoutKind, ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2,
    NEXTGEN_STORAGE_FLAG_COOP_MAT, NEXTGEN_STORAGE_FLAG_INT_DOT, PC_FLAG_BITNEST_1R,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::is_subtractive_seven_octave_verify_eligible;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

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

#[inline]
pub(super) fn bfp16_coop_wg(ctx: &NextGenVulkanContext, _n: u32) -> u32 {
    // Cooperative WG=256 `gemm_bf16_mode_a_swar_coop` / `gemm_bf16_bfp16_coop` covers ALL `N = 1..16`
    // in 16,384 B LDS with 0 per-blk64 accumulator spills and 32 waves/CU occupancy (`§4.2.3 L146`).
    clamp_wg_override(ctx, 256)
}

/// Return true when `weight` and `ctx` qualify for the `BitNest-1R` zero-shift direct-to-Karatsuba
/// Cooperative-Matrix Verify path (`gemm_bf16_mode_a_bitnest1r_coop` + `epilogue_mode_a_swar_cold_csr_rne`).
#[inline]
pub(super) fn is_bitnest1r_coop_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
        && buf1.is_bitnest_1r()
        && ctx_has_coop_mat(ctx)
        && ctx_has_int_dot(ctx)
        && ctx.base_spec.subgroup_size == 32
        && ctx.base_spec.cm_m == 16
        && ctx.base_spec.cm_n == 16
        && ctx.base_spec.cm_k == 16
        && clamp_wg_override(ctx, 256) >= 64
}

/// Select `Stage A` / `Pass 1` column-packing layout mode for `BitNest-1R` Verify:
/// - `N <= 4`: Triple-Window Column-Packed `A0|A1|A2` (`cols 0..3 | 4..7 | 8..11`, `-67%` `v_wmma`).
/// - `5 <= N <= 8`: Dual-Window Column-Packed `A0|A1` (`cols 0..7 | 8..15`, `-50%` `v_wmma`).
/// - `N >= 9`: Standard `A0 + if (has_a1)` (`cols 0..15`).
#[inline]
pub(super) const fn select_bitnest1r_act_layout_mode(token_count: u32) -> u32 {
    if token_count <= 4 {
        ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2
    } else if token_count <= 8 {
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    }
}

/// Select the single-purpose regime-split `BitNest-1R` Pass-1 Verify shader (`Core Rule 2` & Spec 04 §4.1).
#[inline]
pub(super) const fn select_bitnest1r_verify_shader(act_layout_mode: u32) -> &'static str {
    match act_layout_mode {
        ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2 => "gemm_bitnest1r_colpacked_a0a1a2_verify_coop",
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1 => "gemm_bitnest1r_colpacked_a0a1_verify_coop",
        _ => "gemm_bitnest1r_n16_verify_coop",
    }
}

/// Return true when `weight` and `ctx` qualify for the two-pass Wave32 `16x16x16` Mode-A Format-1
/// SWAR Cooperative-Matrix path (`gemm_bf16_mode_a_swar_coop` + `epilogue_mode_a_swar_cold_csr_rne`).
#[inline]
pub(super) fn is_mode_a_swar_coop_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_BUF2_HAS_TAIL_CSR) != 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
        && ctx.base_spec.subgroup_size == 32
        && ctx.base_spec.cm_m == 16
        && ctx.base_spec.cm_n == 16
        && ctx.base_spec.cm_k == 16
        && clamp_wg_override(ctx, 256) >= 64
}

/// Compute `(split_k_slices, tiles_per_slice, aligned_partials_bytes)` for `BitNest-1R` two-pass
/// Verify (`gemm_bitnest1r_*_verify_coop` + `epilogue_bitnest1r_cold_csr_rne`). Unlike legacy
/// Mode-A SWAR (which falls back to single-pass `gemm_bf16_bfp16_coop` when `base_workgroups >=
/// target_workgroups`), `BitNest-1R` ALWAYS runs its own two-pass pipeline, returning `S = 1`
/// (`tiles_per_slice = num_blk64`) whenever the grid already saturates the GPU (e.g. `lm_head`
/// `M = 151,936` -> `1,187` WGs) as long as `one_slice_aligned <= max_partials_bytes`.
#[inline]
#[allow(clippy::too_many_arguments)]
pub(super) fn plan_bitnest1r_coop_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    max_partials_bytes: usize,
) -> Option<(u32, u32, usize)> {
    if let Some(plan) = plan_mode_a_swar_coop_split_k(
        original_rows,
        original_cols,
        token_count,
        subgroups_per_workgroup,
        num_compute_units,
        concurrent_workgroups_x,
        group_k_blocks,
        max_partials_bytes,
    ) {
        return Some(plan);
    }
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let one_slice_aligned = (one_slice_bytes + 255) & !255;
    if one_slice_aligned > max_partials_bytes {
        return None;
    }
    let num_blk64 = original_cols.div_ceil(64).max(1);
    Some((1, num_blk64, one_slice_aligned))
}

/// Compute `(split_k_slices, tiles_per_slice, aligned_partials_bytes)` for two-pass
/// `gemm_bf16_mode_a_swar_coop` + `epilogue_mode_a_swar_cold_csr_rne`, saturating `1` full
/// wave (`<= 4 * num_compute_units` workgroups, e.g. `<= 256` WGs on a `64`-CU R9700, capped
/// at `SPLITK_MAX_SLICES = 16` per `ZERO_TO_ONE_SPEC.md` §6.4) without creating 2nd-wave CU
/// tails or trailing-slice load imbalance, strictly bounded by `max_partials_bytes`.
///
/// Returns `None` when `base_workgroups >= target_workgroups` (e.g. large prefill `N > 16`,
/// routing directly to single-pass `gemm_bf16_bfp16_coop`) or when partials exceed capacity.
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
        // starts on a `group_k_blocks`-aligned boundary matching `act_preslice_bf16` 1:1.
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


/// Dispatch Pass 2 (`epilogue_mode_a_swar_cold_csr_rne`) using a 2D row×token workgroup
/// (`grid_y = 1` for all `N <= 16`, reading each `Row-CSR` and cold-block weight once across
/// all `N <= 16` tokens) merging `StickySplitKPartI64` partials, rare cold activation lanes,
/// `64K`-chunked `Row-CSR`, and bias before single final IEEE-754 `RNE`.
#[allow(clippy::too_many_arguments)]
pub(super) fn record_mode_a_swar_coop_epilogue(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_binding: BufferBinding,
    partials_binding: BufferBinding,
    push_constants: &MatrixPushConstants,
    token_count: u32,
) -> Result<(), String> {
    let is_bitnest_1r = (push_constants.flags & PC_FLAG_BITNEST_1R) != 0;
    let epilogue_workgroup_size = if is_bitnest_1r {
        clamp_wg_override(ctx, 256)
    } else {
        clamp_wg_override(ctx, 128)
    };
    let weight_buf2_binding = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    if is_bitnest_1r {
        let cold_pipe = ctx.load_pipeline(
            "epilogue_bitnest1r_cold_only",
            NextGenLayoutKind::LayoutA,
            Some(epilogue_workgroup_size),
        )?;
        let cold_bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            weight_buf2_binding,
            act_binding,
            partials_binding,
        ];
        let cold_rows_per_wg = (epilogue_workgroup_size >> 4).max(1);
        let cold_grid_x = push_constants.m.div_ceil(cold_rows_per_wg).max(1);
        let cold_grid_y = token_count.div_ceil(16).max(1);
        recorder.dispatch(&cold_pipe, &cold_bindings, push_constants, cold_grid_x, cold_grid_y, 1)?;
        recorder.compute_barrier();
    }
    let epilogue_shader_name = if is_bitnest_1r {
        "epilogue_bitnest1r_cold_csr_rne"
    } else {
        "epilogue_mode_a_swar_cold_csr_rne"
    };
    let epilogue_pipe = ctx.load_pipeline(
        epilogue_shader_name,
        NextGenLayoutKind::LayoutB,
        Some(epilogue_workgroup_size),
    )?;
    let epilogue_bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        weight_buf2_binding,
        act_binding,
        bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
        out_binding,
        partials_binding,
    ];
    let token_shift: u32 = if token_count <= 1 {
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
    let token_stride = 1u32 << token_shift;
    let rows_per_workgroup = if is_bitnest_1r {
        (epilogue_workgroup_size >> 4).max(1)
    } else {
        (epilogue_workgroup_size >> token_shift).max(1)
    };
    let grid_x = push_constants.m.div_ceil(rows_per_workgroup).max(1);
    let grid_y = token_count.div_ceil(token_stride).max(1);
    recorder.dispatch(&epilogue_pipe, &epilogue_bindings, push_constants, grid_x, grid_y, 1)
}

#[inline]
pub(super) fn sibling_uses_bfp16_coop(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    n: u32,
    is_mode_a_draft: bool,
) -> bool {
    if !is_mode_a_draft && is_subtractive_seven_octave_verify_eligible(ctx, weight) {
        return true;
    }
    if !ctx_has_coop_mat(ctx)
        || !ctx_has_int_dot(ctx)
        || ctx.base_spec.subgroup_size != 32
        || ctx.base_spec.cm_m != 16
        || ctx.base_spec.cm_n != 16
        || ctx.base_spec.cm_k != 16
        || ctx.base_spec.local_size_x < 256
        || bfp16_coop_wg(ctx, n) < 256
    {
        return false;
    }
    let Some(b1) = weight.buf1_header.as_ref() else {
        return false;
    };
    // Format 2 with `BUF1_FLAG_HAS_O1_ROW_OFFSETS` emits interleaved `[row_sub|row_ext]`
    // (`anchor_and_pack.rs:1113`), which `gemm_bf16_bfp16_coop` does not decode; route it
    // to `gemm_bf16_karatsuba_coop` which reads per-row `row_off12_b1`.
    let o1_ok = (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0;
    (n >= 2 || b1.is_bitnest_1r())
        && n < BF16_KARATSUBA_CROSSOVER_N
        && !is_mode_a_draft
        && (weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
            || weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            || weight.format_id == FormatId::Bf16Swar4Lane12OctDirect)
        && o1_ok
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
}

#[inline]
pub(super) fn sibling_uses_karatsuba_coop(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    n: u32,
    is_mode_a_draft: bool,
) -> bool {
    if !ctx_has_coop_mat(ctx) || weight.buf1_header.is_none() {
        return false;
    }
    let use_bfp16_coop = sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft);
    !(n == 1 || is_mode_a_draft) && !use_bfp16_coop
}

