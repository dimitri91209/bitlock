// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit-in-the-last-place (`ULP`), native-precision componentwise tolerance, and vocabulary
//! margin-preservation (`ClippedLogitGap`) parity verifiers.
//!
//! Ordered top-to-bottom from scalar/tensor bit-pattern comparison (`ParityMetrics`,
//! `compare_f32_slices_ulp`) through native floating-point precision tolerance verification
//! (`BhNew7Result`, `check_bh_new_7`) up to end-to-end language-model vocabulary logit-margin
//! verification (`ClippedLogitGapResult`, `compute_clipped_logit_gap`).
//!
//! Used by: `crate::backends::cpu::mod`, `crate::verification::backend_bench_runner`,
//! `crate::cli::commands_bench`, and integration parity suites in `engine/tests/`.
//! Calls: `crate::common::dtypes` constants, standard IEEE-754 bit inspections, and `serde`.

use crate::common::dtypes::{
    BITLOCK_DTYPE_AUTO, BITLOCK_DTYPE_BF16, BITLOCK_DTYPE_F16, BITLOCK_DTYPE_F32, BITLOCK_DTYPE_F64,
    BITLOCK_DTYPE_F8_E4M3, BITLOCK_DTYPE_F8_E5M2, BITLOCK_DTYPE_UE4M3,
};
use serde::{Deserialize, Serialize};

// ============================================================================
// Stage 1: f32 Bitwise & Unit-in-the-Last-Place Slice Comparator
// ============================================================================

/// Summary statistics comparing two equal-length `f32` slices in raw IEEE-754 bits,
/// monotonic unit-in-the-last-place (`ULP`) ordinal distance, and absolute difference.
///
/// Used by: `compare_f32_slices_ulp`, `crate::verification::backend_bench_runner::KernelBenchReport`,
/// `crate::cli::commands_bench`, and `engine/tests/exhaustive_parity.rs`.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ParityMetrics {
    /// Total number of `f32` elements compared.
    pub num_elements: usize,
    /// Number of elements where `actual[i].to_bits() != expected[i].to_bits()`.
    pub bit_mismatches: usize,
    /// Maximum IEEE-754 `f32` unit-in-the-last-place ordinal distance across all elements.
    pub max_ulp: u32,
    /// Maximum finite or infinite absolute difference `|actual[i] - expected[i]|`.
    pub max_abs_diff: f32,
}

/// Compute the IEEE-754 `f32` unit-in-the-last-place (`ULP`) ordinal distance between `a` and `b`.
///
/// Mathematical exactness: Maps sign-magnitude IEEE-754 bit patterns `(ia < 0 ? i32::MIN - ia : ia)`
/// onto a monotonically increasing two's-complement integer scale across `(-infinity, +infinity)`,
/// treating `(NaN, NaN)` and `(+0.0, -0.0)` as distance `0`, then computes the exact 64-bit unsigned
/// difference so large opposing-sign floats never overflow 32-bit subtraction.
///
/// Used by: `compare_f32_slices_ulp`.
/// Calls: `f32::is_nan`, `f32::to_bits`, `i64::unsigned_abs`.
#[inline]
fn f32_ulp_distance(a: f32, b: f32) -> u32 {
    if a.is_nan() && b.is_nan() {
        return 0;
    }
    if a == 0.0 && b == 0.0 {
        return 0;
    }
    let ia = a.to_bits() as i32;
    let ib = b.to_bits() as i32;
    let oa = if ia < 0 { i32::MIN - ia } else { ia };
    let ob = if ib < 0 { i32::MIN - ib } else { ib };
    (oa as i64 - ob as i64).unsigned_abs() as u32
}

/// Compare two equal-length `f32` slices element-by-element and return raw bit mismatch count,
/// maximum unit-in-the-last-place distance, and maximum absolute difference.
///
/// Used by: `crate::verification::backend_bench_runner`, `crate::cli::commands_bench`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `f32::to_bits`, `f32_ulp_distance`, `f32::abs`.
pub fn compare_f32_slices_ulp(actual: &[f32], expected: &[f32]) -> ParityMetrics {
    assert_eq!(actual.len(), expected.len());
    let mut bit_mismatches = 0usize;
    let mut max_ulp = 0u32;
    let mut max_abs_diff = 0.0f32;

    for (&a, &b) in actual.iter().zip(expected.iter()) {
        if a.to_bits() != b.to_bits() {
            bit_mismatches += 1;
        }
        let ulp = f32_ulp_distance(a, b);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        let diff = (a - b).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
    }

    ParityMetrics {
        num_elements: actual.len(),
        bit_mismatches,
        max_ulp,
        max_abs_diff,
    }
}

// ============================================================================
// Stage 2: Native-Precision Componentwise Half-ULP Tolerance Verifier
// ============================================================================

/// Outcome of checking componentwise native-precision unit-in-the-last-place (`ULP`) tolerance
/// `|test[i] - ref_f64[i]| <= ulp_factor * ULP(native_dtype, ref_f64[i])`.
///
/// Used by: `check_bh_new_7` and integration parity tests in `engine/tests/runtime_parity/*`.
/// Calls: None (serializable report struct).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct BhNew7Result {
    /// Number of scalar elements checked.
    pub count: usize,
    /// Worst-case absolute error `max_i |test[i] - ref_f64[i]|`.
    pub max_abs_err: f64,
    /// Worst-case normalized error ratio `max_i (|test[i] - ref_f64[i]| / ULP(native_dtype, ref_f64[i]))`.
    pub max_ulp_ratio: f64,
    /// Number of elements exceeding `ulp_factor * ULP(native_dtype, ref_f64[i])` or mismatching `NaN` status.
    pub num_violations: usize,
    /// True iff `num_violations == 0`.
    pub passed: bool,
}

/// Verify componentwise native-precision rounding fidelity (`|test[i] - ref_f64[i]| <= ulp_factor * ULP`),
/// where `ULP(native_dtype, r) = 2^(floor(log2(|r|)) - mantissa_bits)` for nonzero finite `r`
/// (`mantissa_bits`: `2` for `F8_E5M2`, `3` for `F8_E4M3`/`UE4M3`, `7` for `BF16`, `10` for `F16`,
/// `23` for `F32`, `52` for `F64`) and minimum normal/subnormal quantum at `r == 0.0`.
///
/// Mathematical exactness: With `ulp_factor = 0.5`, passing (`num_violations == 0`) certifies that every
/// output scalar lies within half a unit in the last place of the exact `f64` reference dot product at
/// the target format's mantissa precision (outcome-lossless round-to-nearest-even fidelity).
///
/// Used by: `engine/tests/runtime_parity/*`.
/// Calls: `f64::is_finite`, `f64::is_nan`, `f64::log2`, `f64::powi`.
pub fn check_bh_new_7(
    test: &[f64],
    ref_f64: &[f64],
    native_dtype: u8,
    ulp_factor: f64,
) -> BhNew7Result {
    let n = test.len().min(ref_f64.len());
    let mut max_abs = 0.0f64;
    let mut max_ratio = 0.0f64;
    let mut violations = 0usize;
    let native_mant_bits: i32 = match native_dtype {
        BITLOCK_DTYPE_AUTO | BITLOCK_DTYPE_F8_E4M3 | BITLOCK_DTYPE_UE4M3 => 3,
        BITLOCK_DTYPE_F8_E5M2 => 2,
        BITLOCK_DTYPE_BF16 => 7,
        BITLOCK_DTYPE_F16 => 10,
        BITLOCK_DTYPE_F32 => 23,
        BITLOCK_DTYPE_F64 => 52,
        _ => 7,
    };
    for i in 0..n {
        let r = ref_f64[i];
        let t = test[i];
        let err = (t - r).abs();
        if err > max_abs {
            max_abs = err;
        }
        if !r.is_finite() || !t.is_finite() {
            if r.is_nan() != t.is_nan() {
                violations += 1;
            }
            continue;
        }
        let ulp = if r == 0.0 {
            match native_dtype {
                BITLOCK_DTYPE_F16 => 2.0f64.powi(-24),
                BITLOCK_DTYPE_F32 => f32::MIN_POSITIVE as f64,
                BITLOCK_DTYPE_F64 => f64::MIN_POSITIVE,
                _ => 2.0f64.powi(-133),
            }
        } else {
            let exp = r.abs().log2().floor() as i32;
            2.0f64.powi(exp - native_mant_bits)
        };
        let ratio = if ulp > 0.0 { err / ulp } else { 0.0 };
        if ratio > max_ratio {
            max_ratio = ratio;
        }
        if err > ulp_factor * ulp {
            violations += 1;
        }
    }
    BhNew7Result {
        count: n,
        max_abs_err: max_abs,
        max_ulp_ratio: max_ratio,
        num_violations: violations,
        passed: violations == 0,
    }
}

// ============================================================================
// Stage 3: Vocabulary Distribution Clipped Logit-Gap Verifier
// ============================================================================

/// Summary of vocabulary top-1 vs runner-up logit-margin preservation (`ClippedLogitGap`) across
/// `num_tokens` token positions of vocabulary size `vocab`.
///
/// Used by: `compute_clipped_logit_gap` and `engine/tests/runtime_parity/multi_dtype_and_h64.rs`.
/// Calls: None (serializable report struct).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ClippedLogitGapResult {
    /// Number of token vocabulary distributions evaluated.
    pub num_tokens: usize,
    /// Number of token positions where greedy top-1 `argmax(test) != argmax(reference)`.
    pub greedy_mismatches: usize,
    /// Arithmetic mean of per-token clipped logit-margin gaps (`min(raw_gap, cap)`).
    pub mean_clipped_gap: f64,
    /// Maximum per-token clipped logit-margin gap across all evaluated tokens.
    pub max_clipped_gap: f64,
    /// Number of token positions whose clipped logit-margin gap exceeds `0.50` nats.
    pub num_gt_050: usize,
}

/// Compute `ClippedLogitGap` (capped per token at `cap`, typically `5.0`) between `logits_test`
/// and `logits_ref` across `logits_ref.len() / vocab` token distributions of width `vocab`.
///
/// Mathematical exactness: Measure shift-invariant decision-boundary distortion on log-softmax logits:
/// - When greedy `argmax` matches (`r_best == t_best`), measures `|(ref[r_best] - ref[r_second]) - (test[t_best] - test[r_second])|`
///   against the reference runner-up `r_second`.
/// - When greedy `argmax` flips (`r_best != t_best`), measures the combined margin reversal
///   `|(ref[r_best] - ref[t_best]) + (test[t_best] - test[r_best])|`, clipped at `cap` so extreme
///   negative-mask logits (`-1e9`) cannot dominate the mean.
///
/// Used by: `engine/tests/runtime_parity/multi_dtype_and_h64.rs`.
/// Calls: `f64::abs`, `f64::min`.
pub fn compute_clipped_logit_gap(
    logits_test: &[f64],
    logits_ref: &[f64],
    vocab: usize,
    cap: f64,
) -> ClippedLogitGapResult {
    let n_tok = logits_ref.len() / vocab.max(1);
    let mut sum_gap = 0.0f64;
    let mut max_gap = 0.0f64;
    let mut greedy_mismatches = 0usize;
    let mut num_gt_050 = 0usize;
    for t in 0..n_tok {
        let rt = &logits_ref[t * vocab..(t + 1) * vocab];
        let tt = &logits_test[t * vocab..(t + 1) * vocab];
        let mut r_best = 0usize;
        let mut t_best = 0usize;
        for v in 1..vocab {
            if rt[v] > rt[r_best] {
                r_best = v;
            }
            if tt[v] > tt[t_best] {
                t_best = v;
            }
        }
        let gap = if r_best == t_best {
            let mut r_second = if r_best == 0 { 1 } else { 0 };
            for v in 0..vocab {
                if v != r_best && rt[v] > rt[r_second] {
                    r_second = v;
                }
            }
            let ref_margin = rt[r_best] - rt[r_second];
            let tst_margin = tt[t_best] - tt[r_second];
            (ref_margin - tst_margin).abs().min(cap)
        } else {
            greedy_mismatches += 1;
            let ref_margin = rt[r_best] - rt[t_best];
            let tst_margin = tt[t_best] - tt[r_best];
            (ref_margin + tst_margin).abs().min(cap)
        };
        sum_gap += gap;
        if gap > max_gap {
            max_gap = gap;
        }
        if gap > 0.50 {
            num_gt_050 += 1;
        }
    }
    ClippedLogitGapResult {
        num_tokens: n_tok,
        greedy_mismatches,
        mean_clipped_gap: if n_tok > 0 {
            sum_gap / (n_tok as f64)
        } else {
            0.0
        },
        max_clipped_gap: max_gap,
        num_gt_050,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ulp_bh_new_7_and_clipped_logit_gap_invariants() {
        let a = [0.0f32, 1.0, f32::NAN];
        let b = [-0.0f32, f32::from_bits(1.0f32.to_bits() + 1), f32::NAN];
        let pm = compare_f32_slices_ulp(&a, &b);
        assert_eq!(pm.max_ulp, 1);

        // At `ref = 1.0` in `BF16` (`7` mantissa bits), `1 ULP = 2^-7 = 0.0078125`, so `0.5 ULP = 0.00390625`.
        let bh_pass = check_bh_new_7(&[1.0 + 0.00390625], &[1.0], BITLOCK_DTYPE_BF16, 0.5);
        assert!(bh_pass.passed);
        let bh_fail = check_bh_new_7(&[1.0 + 0.004], &[1.0], BITLOCK_DTYPE_BF16, 0.5);
        assert!(!bh_fail.passed);

        // Shift invariance of `ClippedLogitGap`: adding a constant `+10.0` to all logits yields `0.0` gap.
        let ref_logits = [3.0f64, 1.0, -2.0];
        let tst_logits = [13.0f64, 11.0, 8.0];
        let cg = compute_clipped_logit_gap(&tst_logits, &ref_logits, 3, 5.0);
        assert_eq!(cg.greedy_mismatches, 0);
        assert_eq!(cg.max_clipped_gap, 0.0);
    }
}
