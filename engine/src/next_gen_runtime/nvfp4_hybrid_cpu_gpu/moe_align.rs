// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer MoE route tile-alignment counting sort
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/moe_align.rs`).
//!
//! Ported from the distinct `moe_align` / `moe_align_tiles` kernels in:
//! - `rdna4-kernels/sources/02_flydsl_gfx120x_kernels/moe/moe_nvfp4_gfx120x.py` (`build_moe_align_module`)
//! - `rdna4-kernels/sources/02_flydsl_gfx120x_kernels/moe/moe_nvfp4_lowp_gfx120x.py` (`build_moe_align_tiles_module`)
//!
//! Unlike [`crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::resident_sort`] (which omits empty
//! padding and sorts active experts by ascending count for all-resident layers), `moe_align`
//! groups `(token, slot)` route pairs by canonical expert ID into fixed `tile_rows`-sized tiles,
//! padding partial tail rows and unused trailing tiles with `-1` (`MOE_ALIGN_PAD_SENTINEL`).
//! Unlike the FlyDSL GPU kernel (capped at `1024` experts), this portable CPU implementation
//! supports arbitrary `num_experts >= 1` and `tile_rows >= 1`.
//!
//! Used by: hybrid batched NVFP4 MoE tile dispatch (`nvfp4_hybrid_cpu_gpu`).
//! Calls: pure `std` integer operations only (`0` OS/GPU/float dependencies).

/// Sentinel stored in padded route rows and unused tile expert entries.
pub const MOE_ALIGN_PAD_SENTINEL: i32 = -1;

/// Output buffers produced by [`align_moe_routes_to_tiles`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MoeAlignedTiles {
    /// Length `padded_tiles * tile_rows`. Each active entry holds the original `(token, slot)`
    /// pair index `p` (`0..route_expert_ids.len()`); padded tail slots hold `-1`.
    pub sorted_pair_ids: Vec<i32>,
    /// Length `padded_tiles`. Each active tile holds its owning expert ID; unused trailing tiles
    /// hold `-1`.
    pub tile_expert_ids: Vec<i32>,
    /// Exact number of active (non-empty) tiles emitted (`<= padded_tiles`).
    pub active_tiles: usize,
    /// Total tile capacity (`max_tiles.unwrap_or(active_tiles)`).
    pub padded_tiles: usize,
    /// Number of rows per aligned tile (`>= 1`).
    pub tile_rows: usize,
    /// Per-expert route counts (length `num_experts`).
    pub expert_counts: Vec<i32>,
    /// Per-expert starting tile index (length `num_experts + 1`); `expert_tile_offsets[e+1] -
    /// expert_tile_offsets[e]` is the exact tile count for expert `e`.
    pub expert_tile_offsets: Vec<i32>,
}

/// Errors returned by [`align_moe_routes_to_tiles`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum MoeAlignError {
    ZeroExperts,
    ZeroTileRows,
    ExpertIdOutOfRange {
        pair_idx: usize,
        expert_id: i32,
        num_experts: usize,
    },
    MaxTilesTooSmall {
        required_tiles: usize,
        max_tiles: usize,
    },
    IntegerOverflow {
        context: &'static str,
        value: usize,
    },
}

impl core::fmt::Display for MoeAlignError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroExperts => write!(f, "moe_align requires num_experts > 0"),
            Self::ZeroTileRows => write!(f, "moe_align requires tile_rows > 0"),
            Self::ExpertIdOutOfRange {
                pair_idx,
                expert_id,
                num_experts,
            } => write!(
                f,
                "moe_align pair[{pair_idx}] expert_id {expert_id} out of range [0, {num_experts})"
            ),
            Self::MaxTilesTooSmall {
                required_tiles,
                max_tiles,
            } => write!(
                f,
                "moe_align requires {required_tiles} tiles, exceeding max_tiles {max_tiles}"
            ),
            Self::IntegerOverflow { context, value } => {
                write!(f, "moe_align integer overflow in {context}: {value}")
            }
        }
    }
}

impl std::error::Error for MoeAlignError {}

/// Counting-sort `route_expert_ids` into `tile_rows`-aligned tiles padded with `-1`.
///
/// Mirrors `build_moe_align_tiles_module` semantics deterministically:
/// - Within each expert, pair indices appear in strictly ascending original order (`0..pairs`).
/// - Every active tile `t` maps exclusively to one expert ID `tile_expert_ids[t]`.
/// - Partial tail rows within each active expert's last tile are filled with `-1`.
/// - When `max_tiles` is `Some(cap)`, trailing tiles `active_tiles..cap` and their rows are
///   filled with `-1` (returning [`MoeAlignError::MaxTilesTooSmall`] if `active_tiles > cap`).
///
/// Used by: hybrid batched NVFP4 MoE tile dispatch and parity tests.
/// Calls: pure checked integer arithmetic.
pub fn align_moe_routes_to_tiles(
    route_expert_ids: &[i32],
    num_experts: usize,
    tile_rows: usize,
    max_tiles: Option<usize>,
) -> Result<MoeAlignedTiles, MoeAlignError> {
    if num_experts == 0 {
        return Err(MoeAlignError::ZeroExperts);
    }
    if tile_rows == 0 {
        return Err(MoeAlignError::ZeroTileRows);
    }
    let pairs = route_expert_ids.len();
    let _ = usize_to_i32("num_experts", num_experts)?;
    let _ = usize_to_i32("pairs", pairs)?;

    let mut expert_counts = vec![0i32; num_experts];
    for (pair_idx, &expert_id) in route_expert_ids.iter().enumerate() {
        if expert_id < 0 || (expert_id as usize) >= num_experts {
            return Err(MoeAlignError::ExpertIdOutOfRange {
                pair_idx,
                expert_id,
                num_experts,
            });
        }
        let e = expert_id as usize;
        expert_counts[e] =
            expert_counts[e]
                .checked_add(1)
                .ok_or(MoeAlignError::IntegerOverflow {
                    context: "expert_counts",
                    value: pairs,
                })?;
    }

    let mut expert_tile_offsets = vec![0i32; num_experts + 1];
    let mut active_tiles = 0usize;
    for (e, &count) in expert_counts.iter().enumerate() {
        expert_tile_offsets[e] = usize_to_i32("expert_tile_offsets", active_tiles)?;
        let tiles_for_e = (count as usize).div_ceil(tile_rows);
        active_tiles = active_tiles
            .checked_add(tiles_for_e)
            .ok_or(MoeAlignError::IntegerOverflow {
                context: "active_tiles",
                value: active_tiles,
            })?;
    }
    expert_tile_offsets[num_experts] = usize_to_i32("expert_tile_offsets", active_tiles)?;

    let padded_tiles = match max_tiles {
        Some(cap) => {
            if active_tiles > cap {
                return Err(MoeAlignError::MaxTilesTooSmall {
                    required_tiles: active_tiles,
                    max_tiles: cap,
                });
            }
            cap
        }
        None => active_tiles,
    };
    let total_rows = padded_tiles
        .checked_mul(tile_rows)
        .ok_or(MoeAlignError::IntegerOverflow {
            context: "total_rows",
            value: padded_tiles,
        })?;
    let _ = usize_to_i32("total_rows", total_rows)?;

    let mut sorted_pair_ids = vec![MOE_ALIGN_PAD_SENTINEL; total_rows];
    let mut tile_expert_ids = vec![MOE_ALIGN_PAD_SENTINEL; padded_tiles];
    let mut write_cursors = vec![0usize; num_experts];

    for e in 0..num_experts {
        let t0 = expert_tile_offsets[e] as usize;
        let t1 = expert_tile_offsets[e + 1] as usize;
        for tile_idx in t0..t1 {
            tile_expert_ids[tile_idx] = e as i32;
        }
        write_cursors[e] = t0 * tile_rows;
    }

    for (pair_idx, &expert_id) in route_expert_ids.iter().enumerate() {
        let e = expert_id as usize;
        let dst = write_cursors[e];
        sorted_pair_ids[dst] = pair_idx as i32;
        write_cursors[e] = dst + 1;
    }

    Ok(MoeAlignedTiles {
        sorted_pair_ids,
        tile_expert_ids,
        active_tiles,
        padded_tiles,
        tile_rows,
        expert_counts,
        expert_tile_offsets,
    })
}

/// Upper bound on active tiles for `pairs` routes across `num_experts` experts at `tile_rows`.
///
/// Mirrors the `max_tiles` sizing bound used before launching `moe_align_tiles`: every expert
/// can incur at most `tile_rows - 1` padding slots, bounded by `num_experts`.
///
/// Used by: scratch buffer allocation for hybrid batched MoE.
/// Calls: pure integer arithmetic.
#[inline]
pub fn moe_align_worst_case_tiles(pairs: usize, num_experts: usize, tile_rows: usize) -> usize {
    if pairs == 0 || num_experts == 0 || tile_rows == 0 {
        return 0;
    }
    let min_tiles = pairs.div_ceil(tile_rows);
    let max_from_pairs = pairs;
    min_tiles
        .saturating_add(num_experts.saturating_sub(1))
        .min(max_from_pairs)
}

#[inline]
fn usize_to_i32(context: &'static str, value: usize) -> Result<i32, MoeAlignError> {
    i32::try_from(value).map_err(|_| MoeAlignError::IntegerOverflow { context, value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_align_tiles_exact_layout_and_padding() {
        // 4 experts, tile_rows = 4
        // exp 0: 1 pair  -> 1 tile (row 0 = pair 2, rows 1..4 = -1)
        // exp 1: 0 pairs -> 0 tiles
        // exp 2: 5 pairs -> 2 tiles (pairs 0,1,3,4 | pair 5, -1,-1,-1)
        // exp 3: 4 pairs -> 1 tile (pairs 6,7,8,9)
        let routes = [2, 2, 0, 2, 2, 2, 3, 3, 3, 3];
        let aligned = align_moe_routes_to_tiles(&routes, 4, 4, Some(6)).expect("valid align");

        assert_eq!(aligned.active_tiles, 4);
        assert_eq!(aligned.padded_tiles, 6);
        assert_eq!(aligned.expert_counts, vec![1, 0, 5, 4]);
        assert_eq!(aligned.expert_tile_offsets, vec![0, 1, 1, 3, 4]);
        assert_eq!(aligned.tile_expert_ids, vec![0, 2, 2, 3, -1, -1]);
        assert_eq!(
            aligned.sorted_pair_ids,
            vec![
                2, -1, -1, -1, // tile 0: exp 0
                0, 1, 3, 4, // tile 1: exp 2
                5, -1, -1, -1, // tile 2: exp 2
                6, 7, 8, 9, // tile 3: exp 3
                -1, -1, -1, -1, // tile 4: unused
                -1, -1, -1, -1, // tile 5: unused
            ]
        );
    }

    #[test]
    fn test_align_tiles_worst_case_bound_and_errors() {
        assert_eq!(moe_align_worst_case_tiles(0, 8, 16), 0);
        assert_eq!(moe_align_worst_case_tiles(10, 512, 16), 10);
        assert_eq!(moe_align_worst_case_tiles(100, 4, 16), 10);

        let empty = align_moe_routes_to_tiles(&[], 4, 16, Some(2)).unwrap();
        assert_eq!(empty.active_tiles, 0);
        assert_eq!(empty.tile_expert_ids, vec![-1, -1]);
        assert_eq!(empty.sorted_pair_ids.len(), 32);
        assert!(empty.sorted_pair_ids.iter().all(|&v| v == -1));

        assert_eq!(
            align_moe_routes_to_tiles(&[0], 0, 16, None),
            Err(MoeAlignError::ZeroExperts)
        );
        assert_eq!(
            align_moe_routes_to_tiles(&[0], 4, 0, None),
            Err(MoeAlignError::ZeroTileRows)
        );
        assert_eq!(
            align_moe_routes_to_tiles(&[0, 4], 4, 16, None),
            Err(MoeAlignError::ExpertIdOutOfRange {
                pair_idx: 1,
                expert_id: 4,
                num_experts: 4,
            })
        );
        assert_eq!(
            align_moe_routes_to_tiles(&[0, 1], 4, 2, Some(1)),
            Err(MoeAlignError::MaxTilesTooSmall {
                required_tiles: 2,
                max_tiles: 1,
            })
        );
    }
}
