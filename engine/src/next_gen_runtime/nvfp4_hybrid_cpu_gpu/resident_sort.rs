// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Host-only all-resident MoE route grouping permutation
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/resident_sort.rs`).
//!
//! Ported from `Strata-orig/src/prefill/mmq_resident_sort.hpp` with exact pure-integer indexing,
//! explicit bounds/overflow validation, and zero float arithmetic.
//!
//! When every expert in a MoE layer is resident on the primary device (so no expert needs PCIe
//! streaming during batched prefill), sorting active experts by ascending routed-token count
//! (tie-breaking by ascending expert ID) groups small experts together first and keeps within-expert
//! token traversal strictly deterministic (token-major, then rank-major).
//!
//! **Critical indexing invariant:** Unlike an expert-ID prefix array where `off[e + 1] - off[e]`
//! equals expert `e`'s count, after sorting `off[e]` is the **start offset** for expert `e` in the
//! packed route array, and `order[idx]` records the execution order. Callers must read the count
//! from `counts[e]` (never `off[e + 1] - off[e]`).
//!
//! Used by: hybrid batched prefill dispatcher (`nvfp4_hybrid_cpu_gpu`).
//! Calls: pure `std` integer operations only (`0` OS/GPU/float dependencies).

/// Inputs describing whether a MoE layer is eligible for resident count-ascending route sorting.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResidentSortEligibility<'a> {
    /// Caller explicitly enabled resident sorting (e.g., opt-in runtime flag).
    pub requested: bool,
    /// Batched quantized GEMM path is active for this layer.
    pub use_batched_gemm: bool,
    /// Primary expert cache is active.
    pub has_expert_cache: bool,
    /// Per-expert device residency slot (`>= 0` means resident; `< 0` means missing / cold).
    pub layer_resident_slots: &'a [i32],
    /// Expected expert count for this layer (`> 0`).
    pub num_experts: usize,
    /// True when the layer is configured to stream all experts from host/disk.
    pub stream_all: bool,
    /// True when the layer's pending stream list is empty.
    pub layer_stream_empty: bool,
}

/// Output permutation produced by [`build_resident_sorted_routes`].
///
/// For `routes = route_expert_ids.len()` and `top_k` routes per token:
/// - `order` lists each expert with `counts[e] > 0` exactly once, sorted by `(counts[e], e)`.
/// - `counts[e]` is the exact routed assignment count for expert `e`.
/// - `expert_start_offsets[e]` is the start offset in the packed array for expert `e`
///   (and `expert_start_offsets[num_experts]` is the total packed route count `routes`).
///   Note: do **not** compute `expert_start_offsets[e + 1] - expert_start_offsets[e]` as a count
///   because experts are laid out in `order`, not in ascending expert-ID order.
/// - `route_to_packed_slot[route_idx]` maps an original `(token, rank)` route index to its packed
///   position `p`.
/// - `packed_slot_to_token[p]` maps a packed position `p` back to its source token index
///   `route_idx / top_k`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ResidentSortedRoutes {
    pub order: Vec<i32>,
    pub counts: Vec<i32>,
    pub expert_start_offsets: Vec<i32>,
    pub route_to_packed_slot: Vec<i32>,
    pub packed_slot_to_token: Vec<i32>,
    pub total_routes: usize,
    pub top_k: usize,
}

/// Validation errors returned by [`build_resident_sorted_routes`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ResidentSortError {
    ZeroExperts,
    ZeroTopK,
    RouteCountNotDivisibleByTopK { routes: usize, top_k: usize },
    ExpertIdOutOfRange { route_idx: usize, expert_id: i32, num_experts: usize },
    IntegerIndexOverflow { context: &'static str, value: usize },
}

impl core::fmt::Display for ResidentSortError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroExperts => write!(f, "resident sort requires num_experts > 0"),
            Self::ZeroTopK => write!(f, "resident sort requires top_k > 0"),
            Self::RouteCountNotDivisibleByTopK { routes, top_k } => {
                write!(f, "route count {routes} is not divisible by top_k {top_k}")
            }
            Self::ExpertIdOutOfRange {
                route_idx,
                expert_id,
                num_experts,
            } => write!(
                f,
                "route[{route_idx}] expert_id {expert_id} out of range [0, {num_experts})"
            ),
            Self::IntegerIndexOverflow { context, value } => {
                write!(f, "resident sort i32 index overflow in {context}: {value}")
            }
        }
    }
}

impl std::error::Error for ResidentSortError {}

/// Return `true` iff a MoE layer satisfies all preconditions for resident count-ascending sorting.
///
/// Mirrors `strata::prefill::detail::mmq_resident_sort_eligible`:
/// - Any partial or streamed layer remains in canonical expert-ID order.
/// - Every expert `0..num_experts` (including unselected ones) must be resident (`slot >= 0`).
///
/// Used by: hybrid batched prefill dispatcher.
/// Calls: pure integer slice checks.
pub fn is_resident_sort_eligible(spec: ResidentSortEligibility<'_>) -> bool {
    if !spec.requested || !spec.use_batched_gemm || !spec.has_expert_cache || spec.num_experts == 0 {
        return false;
    }
    if spec.layer_resident_slots.len() < spec.num_experts {
        return false;
    }
    if spec.stream_all && !spec.layer_stream_empty {
        return false;
    }
    spec.layer_resident_slots[..spec.num_experts]
        .iter()
        .all(|&slot| slot >= 0)
}

/// Build the count-ascending, deterministic resident-sorted route permutation.
///
/// Mirrors `strata::prefill::detail::mmq_resident_sort_rows`, adding full bounds and `i32`
/// overflow checks so malformed routing tables fail cleanly without panics or wraparound.
///
/// Used by: hybrid batched prefill dispatcher.
/// Calls: `usize_to_i32`.
pub fn build_resident_sorted_routes(
    route_expert_ids: &[i32],
    num_experts: usize,
    top_k: usize,
) -> Result<ResidentSortedRoutes, ResidentSortError> {
    if num_experts == 0 {
        return Err(ResidentSortError::ZeroExperts);
    }
    if top_k == 0 {
        return Err(ResidentSortError::ZeroTopK);
    }
    let routes = route_expert_ids.len();
    if routes % top_k != 0 {
        return Err(ResidentSortError::RouteCountNotDivisibleByTopK { routes, top_k });
    }
    let _ = usize_to_i32("num_experts", num_experts)?;
    let _ = usize_to_i32("routes", routes)?;

    let mut counts = vec![0i32; num_experts];
    for (route_idx, &expert_id) in route_expert_ids.iter().enumerate() {
        if expert_id < 0 || (expert_id as usize) >= num_experts {
            return Err(ResidentSortError::ExpertIdOutOfRange {
                route_idx,
                expert_id,
                num_experts,
            });
        }
        let e = expert_id as usize;
        counts[e] = counts[e]
            .checked_add(1)
            .ok_or(ResidentSortError::IntegerIndexOverflow {
                context: "expert_count",
                value: routes,
            })?;
    }

    let mut order: Vec<i32> = (0..num_experts)
        .filter(|&e| counts[e] > 0)
        .map(|e| e as i32)
        .collect();
    order.sort_by(|&a, &b| {
        let ca = counts[a as usize];
        let cb = counts[b as usize];
        ca.cmp(&cb).then_with(|| a.cmp(&b))
    });

    let mut expert_start_offsets = vec![0i32; num_experts + 1];
    let mut cursor = 0i32;
    for &expert_id in &order {
        let e = expert_id as usize;
        expert_start_offsets[e] = cursor;
        cursor = cursor
            .checked_add(counts[e])
            .ok_or(ResidentSortError::IntegerIndexOverflow {
                context: "expert_start_offsets",
                value: routes,
            })?;
    }
    expert_start_offsets[num_experts] = cursor;

    let mut fill_cursor = expert_start_offsets[..num_experts].to_vec();
    let mut route_to_packed_slot = vec![0i32; routes];
    let mut packed_slot_to_token = vec![0i32; routes];

    // Preserve token-major, rank-major traversal so within-expert row order stays deterministic.
    for (route_idx, &expert_id) in route_expert_ids.iter().enumerate() {
        let e = expert_id as usize;
        let packed_slot = fill_cursor[e];
        fill_cursor[e] = packed_slot + 1;
        route_to_packed_slot[route_idx] = packed_slot;
        packed_slot_to_token[packed_slot as usize] = (route_idx / top_k) as i32;
    }

    Ok(ResidentSortedRoutes {
        order,
        counts,
        expert_start_offsets,
        route_to_packed_slot,
        packed_slot_to_token,
        total_routes: routes,
        top_k,
    })
}

/// Convenience helper returning the exact `(start_offset, count)` slice range in the packed route
/// buffer for one active `expert_id` (`None` if `expert_id` is out of range or has zero routes).
///
/// Used by: hybrid batched prefill dispatcher and verification tests.
/// Calls: None.
#[inline]
pub fn active_expert_packed_range(
    sorted: &ResidentSortedRoutes,
    expert_id: usize,
) -> Option<(usize, usize)> {
    if expert_id >= sorted.counts.len() {
        return None;
    }
    let count = sorted.counts[expert_id];
    if count <= 0 {
        return None;
    }
    let start = sorted.expert_start_offsets[expert_id] as usize;
    Some((start, count as usize))
}

#[inline]
fn usize_to_i32(context: &'static str, value: usize) -> Result<i32, ResidentSortError> {
    i32::try_from(value).map_err(|_| ResidentSortError::IntegerIndexOverflow { context, value })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_eligibility_checks_all_preconditions() {
        let all_res = [0, 5, 2, 1];
        let base = ResidentSortEligibility {
            requested: true,
            use_batched_gemm: true,
            has_expert_cache: true,
            layer_resident_slots: &all_res,
            num_experts: 4,
            stream_all: false,
            layer_stream_empty: true,
        };
        assert!(is_resident_sort_eligible(base));

        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            requested: false,
            ..base
        }));
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            use_batched_gemm: false,
            ..base
        }));
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            has_expert_cache: false,
            ..base
        }));
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            num_experts: 0,
            ..base
        }));
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            num_experts: 5,
            ..base
        }));
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            stream_all: true,
            layer_stream_empty: false,
            ..base
        }));
        assert!(is_resident_sort_eligible(ResidentSortEligibility {
            stream_all: true,
            layer_stream_empty: true,
            ..base
        }));

        let missing_unselected = [0, 1, -1, 3];
        assert!(!is_resident_sort_eligible(ResidentSortEligibility {
            layer_resident_slots: &missing_unselected,
            ..base
        }));
    }

    #[test]
    fn test_resident_sort_ascending_count_tie_break_and_bijection() {
        // 4 tokens, top_k = 2 -> 8 routes
        // Expert 2: 4 hits (tokens 0, 1, 2, 3)
        // Expert 0: 2 hits (tokens 0, 3)
        // Expert 3: 2 hits (tokens 1, 2)
        // Expert 1: 0 hits (omitted from order)
        let routes = [2, 0, 3, 2, 2, 3, 0, 2];
        let sorted = build_resident_sorted_routes(&routes, 4, 2).expect("valid routes");

        // Counts ascending: (2, exp 0), (2, exp 3), (4, exp 2)
        assert_eq!(sorted.order, vec![0, 3, 2]);
        assert_eq!(sorted.counts, vec![2, 0, 4, 2]);
        assert_eq!(sorted.expert_start_offsets, vec![0, 0, 4, 2, 8]);
        assert_eq!(active_expert_packed_range(&sorted, 1), None);
        assert_eq!(active_expert_packed_range(&sorted, 0), Some((0, 2)));
        assert_eq!(active_expert_packed_range(&sorted, 3), Some((2, 2)));
        assert_eq!(active_expert_packed_range(&sorted, 2), Some((4, 4)));

        // Verify bijection & token-major within-expert order
        let mut seen = vec![false; routes.len()];
        for (route_idx, &exp) in routes.iter().enumerate() {
            let slot = sorted.route_to_packed_slot[route_idx] as usize;
            assert!(!seen[slot]);
            seen[slot] = true;
            assert_eq!(sorted.packed_slot_to_token[slot], (route_idx / 2) as i32);
            let (start, count) = active_expert_packed_range(&sorted, exp as usize).unwrap();
            assert!(slot >= start && slot < start + count);
        }
        assert!(seen.into_iter().all(|v| v));

        // Exact within-expert token lists
        assert_eq!(&sorted.packed_slot_to_token[0..2], &[0, 3]); // expert 0
        assert_eq!(&sorted.packed_slot_to_token[2..4], &[1, 2]); // expert 3
        assert_eq!(&sorted.packed_slot_to_token[4..8], &[0, 1, 2, 3]); // expert 2
    }

    #[test]
    fn test_resident_sort_empty_and_error_cases() {
        let empty = build_resident_sorted_routes(&[], 3, 2).expect("empty routes valid");
        assert!(empty.order.is_empty());
        assert_eq!(empty.counts, vec![0, 0, 0]);
        assert_eq!(empty.expert_start_offsets, vec![0, 0, 0, 0]);

        assert_eq!(
            build_resident_sorted_routes(&[0], 0, 1),
            Err(ResidentSortError::ZeroExperts)
        );
        assert_eq!(
            build_resident_sorted_routes(&[0], 2, 0),
            Err(ResidentSortError::ZeroTopK)
        );
        assert_eq!(
            build_resident_sorted_routes(&[0, 1, 0], 2, 2),
            Err(ResidentSortError::RouteCountNotDivisibleByTopK {
                routes: 3,
                top_k: 2,
            })
        );
        assert_eq!(
            build_resident_sorted_routes(&[0, -1], 2, 2),
            Err(ResidentSortError::ExpertIdOutOfRange {
                route_idx: 1,
                expert_id: -1,
                num_experts: 2,
            })
        );
        assert_eq!(
            build_resident_sorted_routes(&[0, 2], 2, 2),
            Err(ResidentSortError::ExpertIdOutOfRange {
                route_idx: 1,
                expert_id: 2,
                num_experts: 2,
            })
        );
    }
}
