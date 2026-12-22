// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Deterministic `N <= 4` `Split-K` decode planner (`R_WG = 16`) and static scratch sizing
//! (`engine/src/next_gen_runtime/splitk_planner.rs`).
//!
//! Implements the exact pure-integer `Split-K` trigger gate from `ZERO_TO_ONE_SPEC.md` §6.4:
//!   `target_wgs = 4 * num_compute_units`, `g_m = ceil(M / R_WG)`, `num_blk64 = ceil(K / 64)`.
//!   Enable `S > 1` iff `N <= 4 && num_blk64 >= 16 && g_m < target_wgs`, with
//!   `S = min(ceil(target_wgs / g_m), floor(num_blk64 / 4), 16)`.
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, speculative_burst}`.
//! Calls: Pure integer arithmetic only (`0` float ops).

/// Default rows per workgroup in `10.939 bpw` tile-stream mode (`HAS_O1_ROW_OFFSETS == 0`).
pub const SPLITK_TILE_STREAM_R_WG: u32 = 16;

/// Maximum number of `Split-K` slices (`<= 16`, fitting contiguous partials in L2 cache).
pub const SPLITK_MAX_SLICES: u32 = 16;

/// Byte size of one `StickySplitKPartI64` (`uvec4(acc_lo, acc_hi, exp2, flags)`).
/// Never `_i32` per `proofs/ACCUMULATOR_WIDTH_REFERENCE.md` §3.2.
pub const SPLITK_PART_I64_BYTES: usize = 16;

/// Byte size of one `StickySplitKPartU128` (`2 x uvec4`, `FP32` only).
pub const SPLITK_PART_U128_BYTES: usize = 32;

/// Resolved `Split-K` dispatch geometry for a single matrix multiplication.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SplitKPlan {
    /// Number of `K`-slices (`1` = disabled, `2..=16` = active 2-pass `Split-K`).
    pub slices: u32,
    /// Number of `64`-column blocks per slice (`ceil(num_blk64 / slices)`).
    pub tiles_per_slice: u32,
    /// Number of row workgroups `g_m = ceil(M / r_wg)`.
    pub grid_m: u32,
    /// Required scratch buffer size in bytes (`0` when `slices == 1`).
    pub scratch_bytes: usize,
}

impl SplitKPlan {
    /// Plan deterministic `Split-K` execution using strictly integer arithmetic.
    pub fn plan(
        rows_m: u32,
        batch_n: u32,
        cols_k: u32,
        rows_per_workgroup: u32,
        num_compute_units: u32,
        is_fp32_weight: bool,
    ) -> Self {
        let effective_rows_per_workgroup = rows_per_workgroup.max(1);
        let num_blk64 = cols_k.div_ceil(64);
        let grid_m = rows_m.div_ceil(effective_rows_per_workgroup);
        let target_workgroups = num_compute_units.max(1).saturating_mul(4);

        let slices = if batch_n <= 4 && num_blk64 >= 16 && grid_m < target_workgroups {
            let needed_slices = target_workgroups.div_ceil(grid_m);
            let max_slices_by_k = num_blk64 / 4;
            needed_slices.min(max_slices_by_k).min(SPLITK_MAX_SLICES).max(1)
        } else {
            1
        };

        let tiles_per_slice = num_blk64.div_ceil(slices);
        let scratch_bytes = if slices > 1 {
            let part_bytes = if is_fp32_weight {
                SPLITK_PART_U128_BYTES
            } else {
                SPLITK_PART_I64_BYTES
            };
            (batch_n as usize)
                .saturating_mul(rows_m as usize)
                .saturating_mul(slices as usize)
                .saturating_mul(part_bytes)
        } else {
            0
        };

        Self {
            slices,
            tiles_per_slice,
            grid_m,
            scratch_bytes,
        }
    }

    #[inline]
    pub const fn is_active(&self) -> bool {
        self.slices > 1
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_splitk_plan_rdna4_64cu_targets() {
        // TinyLlama k_proj / v_proj: M=256, K=2048 -> g_m=16, target=256, num_blk64=32 -> max_by_k=8 -> S=8.
        let p_tiny_kv = SplitKPlan::plan(256, 1, 2048, SPLITK_TILE_STREAM_R_WG, 64, false);
        assert_eq!(p_tiny_kv.slices, 8);
        assert_eq!(p_tiny_kv.tiles_per_slice, 4);
        assert_eq!(p_tiny_kv.grid_m, 16);
        assert_eq!(p_tiny_kv.scratch_bytes, 256 * 8 * 16);

        // Qwen3-8B k_proj / v_proj: M=1024, K=4096 -> g_m=64, target=256 -> S=4.
        let p_qwen_kv = SplitKPlan::plan(1024, 1, 4096, SPLITK_TILE_STREAM_R_WG, 64, false);
        assert_eq!(p_qwen_kv.slices, 4);
        assert_eq!(p_qwen_kv.tiles_per_slice, 16);
        assert_eq!(p_qwen_kv.grid_m, 64);

        // Large M >= 4096: g_m >= 256 -> S=1 (disabled).
        let p_large = SplitKPlan::plan(4096, 1, 4096, SPLITK_TILE_STREAM_R_WG, 64, false);
        assert_eq!(p_large.slices, 1);
        assert_eq!(p_large.scratch_bytes, 0);

        // Batch N > 4 -> S=1 (disabled; CoopMat handles N >= 5).
        let p_batch = SplitKPlan::plan(256, 5, 2048, SPLITK_TILE_STREAM_R_WG, 64, false);
        assert_eq!(p_batch.slices, 1);

        // Short K < 1024 -> S=1 (disabled).
        let p_short_k = SplitKPlan::plan(256, 1, 512, SPLITK_TILE_STREAM_R_WG, 64, false);
        assert_eq!(p_short_k.slices, 1);
    }
}
