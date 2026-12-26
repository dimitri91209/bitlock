// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer deterministic Mixture-of-Experts (`MoE`) `top_k` router selection
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/moe_topk.rs`).
//!
//! Single-purpose Rust port of `build_moe_topk_module` from
//! `02_flydsl_gfx120x_kernels/moe/moe_nvfp4_gfx120x.py`. Pairs directly with
//! `super::moe_align::align_moe_routes_to_tiles` (`Core Rule 2` — zero duplicated counting sort).
//!
//! **Integer-Based Repository Mandate (`Core Rule 14`):**
//! - Zero `f32`/`f64` arithmetic or comparisons. Raw `BF16` logit bits are mapped through an
//!   exact monotonic signed-magnitude-to-integer key where `-0.0` and `+0.0` share key `0`,
//!   `NaN` logits are skipped, and exact ties select the strictly **lowest** expert index.
//!
//! Used by: `hybrid_moe_dispatch`, `moe_align` callers, `hybrid_parity_tests`.
//! Calls: pure `std` integer operations only (`0` OS/GPU/float dependencies).

/// Exact deterministic top-k routing assignment for a single `(token, slot)` pair.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MoERoutePair {
    /// Source token index in `[0, num_tokens)`.
    pub token_index: u32,
    /// Top-k slot index in `[0, top_k)`.
    pub route_slot: u32,
    /// Selected expert identifier in `[0, num_experts)`.
    pub expert_id: u32,
    /// Raw `BF16` logit bits of the winning expert (preserved bit-for-bit, zero rounding).
    pub logit_bf16_bits: u16,
}

/// Map a finite or infinite `BF16` bit pattern (`u16`) to an exact order-preserving `i32` key.
///
/// Returns `None` for `NaN` (`exp == 0xFF && mant != 0`). Maps both `+0.0` (`0x0000`) and
/// `-0.0` (`0x8000`) to `0` so zero ties break deterministically by lowest expert index.
/// Strictly preserves IEEE-754 total ordering: `key(a) > key(b)` iff `a > b`.
#[inline]
pub fn bf16_bits_to_ordered_key(bits: u16) -> Option<i32> {
    let exp_bits = (bits >> 7) & 0xFF;
    let mant_bits = bits & 0x7F;
    if exp_bits == 0xFF && mant_bits != 0 {
        return None;
    }
    let mag = (bits & 0x7FFF) as i32;
    if mag == 0 {
        return Some(0);
    }
    if (bits & 0x8000) != 0 {
        Some(-mag)
    } else {
        Some(mag)
    }
}

/// Select the deterministic `top_k` expert indices per token from raw `BF16` router logits.
///
/// Mirrors `build_moe_topk_module` with exact pure-integer ordering:
/// - `logits_bf16`: row-major `[num_tokens, logit_stride]` slice (with `logit_stride >= num_experts`).
/// - Strict comparison `candidate_key > best_key || (candidate_key == best_key && idx < best_idx)`
///   ensures the lowest expert index always wins exact ties.
/// - `NaN` entries are excluded from selection.
///
/// Returns a flat `Vec<MoERoutePair>` of length `num_tokens * top_k`. Returns an error if
/// `logit_stride < num_experts`, `top_k > num_experts`, `logits_bf16` is too short, or a token
/// has fewer than `top_k` non-`NaN` logits.
pub fn select_moe_topk_bf16(
    logits_bf16: &[u16],
    num_tokens: usize,
    num_experts: usize,
    logit_stride: usize,
    top_k: usize,
) -> Result<Vec<MoERoutePair>, String> {
    if num_tokens == 0 || top_k == 0 {
        return Ok(Vec::new());
    }
    if num_experts == 0 {
        return Err("select_moe_topk_bf16: num_experts must be > 0".to_string());
    }
    if top_k > num_experts {
        return Err(format!(
            "select_moe_topk_bf16: top_k ({top_k}) exceeds num_experts ({num_experts})"
        ));
    }
    if logit_stride < num_experts {
        return Err(format!(
            "select_moe_topk_bf16: logit_stride ({logit_stride}) < num_experts ({num_experts})"
        ));
    }
    let required = (num_tokens - 1)
        .checked_mul(logit_stride)
        .and_then(|off| off.checked_add(num_experts))
        .ok_or_else(|| "select_moe_topk_bf16: buffer size overflow".to_string())?;
    if logits_bf16.len() < required {
        return Err(format!(
            "select_moe_topk_bf16: logits_bf16 too short ({} < {required})",
            logits_bf16.len()
        ));
    }

    let mut out = Vec::with_capacity(num_tokens.saturating_mul(top_k));
    let mut keys: Vec<Option<i32>> = Vec::with_capacity(num_experts);
    let mut picked: Vec<bool> = vec![false; num_experts];

    for tok in 0..num_tokens {
        let row_start = tok * logit_stride;
        let row = &logits_bf16[row_start..row_start + num_experts];
        keys.clear();
        let mut valid_count = 0usize;
        for &bits in row {
            let k = bf16_bits_to_ordered_key(bits);
            if k.is_some() {
                valid_count += 1;
            }
            keys.push(k);
        }
        if valid_count < top_k {
            return Err(format!(
                "select_moe_topk_bf16: token {tok} has only {valid_count} non-NaN logits, need {top_k}"
            ));
        }
        picked.fill(false);

        for slot in 0..top_k {
            let mut best_key: Option<i32> = None;
            let mut best_expert = 0usize;
            for (exp, &opt_key) in keys.iter().enumerate() {
                if picked[exp] {
                    continue;
                }
                let Some(cand_key) = opt_key else {
                    continue;
                };
                let take = match best_key {
                    None => true,
                    Some(bk) => cand_key > bk || (cand_key == bk && exp < best_expert),
                };
                if take {
                    best_key = Some(cand_key);
                    best_expert = exp;
                }
            }
            picked[best_expert] = true;
            out.push(MoERoutePair {
                token_index: tok as u32,
                route_slot: slot as u32,
                expert_id: best_expert as u32,
                logit_bf16_bits: row[best_expert],
            });
        }
    }

    Ok(out)
}

/// Extract flat `i32` expert IDs directly compatible with `super::moe_align::align_moe_routes_to_tiles`.
#[inline]
pub fn extract_expert_ids_i32(routes: &[MoERoutePair]) -> Vec<i32> {
    routes.iter().map(|r| r.expert_id as i32).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bf16_ordered_key_and_tie_break() {
        let vals = [
            0xFF80u16, // -Inf
            0xC000u16, // -2.0
            0xBF80u16, // -1.0
            0x8000u16, // -0.0
            0x0000u16, // +0.0
            0x3F80u16, // +1.0
            0x4000u16, // +2.0
            0x7F80u16, // +Inf
        ];
        let keys: Vec<i32> = vals
            .iter()
            .map(|&b| bf16_bits_to_ordered_key(b).unwrap())
            .collect();
        for w in keys.windows(2) {
            assert!(w[0] <= w[1]);
        }
        assert_eq!(bf16_bits_to_ordered_key(0x8000), Some(0));
        assert_eq!(bf16_bits_to_ordered_key(0x0000), Some(0));
        assert_eq!(bf16_bits_to_ordered_key(0x7FC0), None);
        assert_eq!(bf16_bits_to_ordered_key(0xFF81), None);

        // Lowest index wins ties (including -0.0 vs +0.0) and NaN is skipped.
        let logits = [
            0x7FC0u16, // 0: NaN (skipped)
            0x8000u16, // 1: -0.0 (tie with idx 3, lower idx wins!)
            0x3F80u16, // 2: +1.0
            0x0000u16, // 3: +0.0
            0x4000u16, // 4: +2.0 (tie with idx 5, idx 4 wins)
            0x4000u16, // 5: +2.0
        ];
        let routes = select_moe_topk_bf16(&logits, 1, 6, 6, 4).unwrap();
        assert_eq!(extract_expert_ids_i32(&routes), vec![4, 5, 2, 1]);
        assert_eq!(routes[0].logit_bf16_bits, 0x4000);
        assert_eq!(routes[3].logit_bf16_bits, 0x8000);
    }

    #[test]
    fn test_topk_rejects_bad_shapes_and_insufficient_finite() {
        assert!(select_moe_topk_bf16(&[0x7FC0, 0x3F80], 1, 2, 2, 2).is_err());
        assert!(select_moe_topk_bf16(&[0x3F80], 1, 2, 1, 1).is_err());
        assert!(select_moe_topk_bf16(&[0x3F80], 1, 1, 1, 2).is_err());
        assert_eq!(select_moe_topk_bf16(&[], 0, 4, 4, 2).unwrap(), vec![]);
    }
}
