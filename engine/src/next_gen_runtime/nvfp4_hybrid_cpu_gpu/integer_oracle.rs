// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer (`i32` / `i64` / `i128`) exact dyadic reference oracle and `ULP` ordinal
//! comparator for `NVFP4` (`E2M1` + `F8_E4M3FN` + `FP32` `s2`) CPU + GPU hybrid execution
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/integer_oracle.rs`).
//!
//! Zero `f32` / `f64` math, zero float accumulators, zero double-rounding (`Core Rule 14`).
//! Reuses canonical primitives from `super::nvfp4_cpu_math` (`StickyAccI64`, `StickySuperAccI128`,
//! `E2M1_DOUBLED_SIGNED`, `E2M1_BIASED_U8`, `decode_e4m3fn_dyadic`, `f32_bits_to_exact_dyadic`,
//! `exact_dyadic_to_f32_bits_rne`, `sticky_shr_u128`) and
//! `crate::next_gen_runtime::oracle_tests::{bf16_to_exact_dyadic, exact_dyadic_to_bf16_rne}`
//! (`Core Rule 2` — zero duplicate structs or LUTs).
//!
//! Backed formally by `proofs/ACCUMULATOR_WIDTH_REFERENCE.md`:
//! - `sticky_i64_dtype_matched_rne_exact` (`StickyAccI64`, non-`FP32` paths)
//! - `sticky_lsb_superacc_rne_exact` (`StickySuperAccI128`, `FP32` paths only)
//! - `BitLock.NextGenNvfp4E2M1Delta4ScalesSpec`
//!
//! Used by: `hybrid_parity_tests.rs`, `moe_combine_exact.rs`, and peer unit tests.
//! Calls: `super::nvfp4_cpu_math::*`, `crate::next_gen_runtime::oracle_tests::*`.

pub use super::nvfp4_cpu_math::{
    bf16_to_exact_dyadic, exact_dyadic_to_bf16_rne, exact_dyadic_to_f32_bits_rne,
    exact_dyadic_to_fp16_rne, f32_bits_to_exact_dyadic, fp16_bits_to_exact_dyadic,
    sticky_shr_u128, StickyAccI64, StickySuperAccI128, E2M1_BIASED_U8, E2M1_DOUBLED_SIGNED,
};

/// Canonical errors returned by exact pure-integer `NVFP4` oracle helpers.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Nvfp4OracleError {
    /// Input slice length does not match `k_cols` or required packed byte/scale counts.
    ShapeMismatch(&'static str),
    /// Encountered a `NaN` or `±Inf` encoding in a weight scale (`0x7F`/`0xFF`), `s2`, or activation.
    NonFiniteInput(&'static str),
}

// ============================================================================
// Stage 1: Oracle Nibble / Strict-Scale / `FP16` Dyadic Helpers
// ============================================================================

/// Extract the `i`-th packed `E2M1` nibble from a row-major packed byte slice
/// (low nibble = even index, high nibble = odd index).
#[inline]
pub const fn read_packed_e2m1_nibble(packed: &[u8], elem_idx: usize) -> u8 {
    let byte = packed[elem_idx >> 1];
    if (elem_idx & 1) == 0 {
        byte & 0x0F
    } else {
        (byte >> 4) & 0x0F
    }
}

/// Strict `F8_E4M3FN` dyadic decode for oracle checks: returns `None` on `0x7F`/`0xFF` (`NaN`),
/// otherwise delegates to `nvfp4_cpu_math::decode_e4m3fn_dyadic` (`value = signed_sig * 2^exp2`).
#[inline]
pub const fn decode_f8_e4m3fn_strict_dyadic(raw_byte: u8) -> Option<(i128, i32)> {
    if (raw_byte & 0x7F) == 0x7F {
        return None;
    }
    let (is_neg, mant, exp2) = super::nvfp4_cpu_math::decode_e4m3fn_dyadic(raw_byte);
    if mant == 0 {
        return Some((0, 0));
    }
    let signed = if is_neg { -(mant as i128) } else { mant as i128 };
    Some((signed, exp2 as i32))
}

/// Narrow a signed `i128` into `StickyAccI64` (`|acc| < 2^61`) via `sticky_shr_u128`.
#[inline]
fn sticky_i64_from_i128(val: i128, exp2: i32) -> StickyAccI64 {
    if val == 0 {
        return StickyAccI64::ZERO;
    }
    let neg = val < 0;
    let mut mag = val.unsigned_abs();
    let msb = 127 - mag.leading_zeros();
    let mut out_exp = exp2;
    if msb >= 61 {
        let sh = msb - 60;
        mag = sticky_shr_u128(mag, sh);
        out_exp = out_exp.saturating_add(sh as i32);
    }
    let signed = if neg { -(mag as i64) } else { mag as i64 };
    StickyAccI64::from_i64(signed, out_exp)
}

// ============================================================================
// Stage 2: Exact `NVFP4` Micro-Block & Row Dot-Product Oracles
// ============================================================================

/// Exact `16`-element `W4A8` bias-12 integer micro-block dot product.
///
/// Proves the `VPDPBUSD` / `maddubs` cancellation identity in pure `i32`:
/// `neg_bias + sum_{i=0..15} (2*w_i + 12) * q_i == sum_{i=0..15} (2*w_i) * q_i`.
pub fn exact_nvfp4_w4a8_block16_dot_i32(w_packed_8b: &[u8; 8], q_x: &[i8; 16]) -> (i32, i32) {
    let mut sum_q: i32 = 0;
    let mut unsigned_dot: i32 = 0;
    for (i, &qv) in q_x.iter().enumerate() {
        let q = qv as i32;
        let u = E2M1_BIASED_U8[read_packed_e2m1_nibble(w_packed_8b, i) as usize] as i32;
        sum_q += q;
        unsigned_dot += u * q;
    }
    let neg_bias = -super::nvfp4_cpu_math::E2M1_BIAS * sum_q;
    (neg_bias + unsigned_dot, neg_bias)
}

/// Exact signed dyadic accumulation of a single `NVFP4` row dot product against `BF16` activations:
/// `s2 * sum_{g} S_blk[g] * sum_{i=0..15} (E2M1(w[g,i]) * x[g,i])`.
///
/// Strictly honors per-projection `s_2` semantics (never folds `s_down` into `up` before
/// intermediate quantization; `Strata-orig/docs/NVFP4.md`).
pub fn exact_nvfp4_dot_bf16_sticky_i64(
    w_packed: &[u8],
    w_scales: &[u8],
    global_s2_bits: u32,
    x_bf16: &[u16],
    k_cols: usize,
) -> Result<StickyAccI64, Nvfp4OracleError> {
    if k_cols == 0 {
        return Ok(StickyAccI64::ZERO);
    }
    let n_blks = k_cols.div_ceil(16);
    if w_packed.len() < k_cols.div_ceil(2) || w_scales.len() < n_blks || x_bf16.len() < k_cols {
        return Err(Nvfp4OracleError::ShapeMismatch(
            "NVFP4 row/scale/activation length mismatch",
        ));
    }
    let (s2_neg, s2_exp, s2_sig) = f32_bits_to_exact_dyadic(global_s2_bits)
        .ok_or(Nvfp4OracleError::NonFiniteInput("global s2"))?;
    if s2_sig == 0 {
        return Ok(StickyAccI64::ZERO);
    }
    let s2_signed = if s2_neg {
        -(s2_sig as i128)
    } else {
        s2_sig as i128
    };

    let mut acc = StickyAccI64::ZERO;
    for blk in 0..n_blks {
        let (sb_sig, sb_exp) = decode_f8_e4m3fn_strict_dyadic(w_scales[blk])
            .ok_or(Nvfp4OracleError::NonFiniteInput("E4M3FN block scale"))?;
        if sb_sig == 0 {
            continue;
        }
        let col0 = blk * 16;
        let col1 = (col0 + 16).min(k_cols);
        let mut blk_terms: Vec<(i128, i32)> = Vec::with_capacity(col1 - col0);
        for (off, &xb) in x_bf16[col0..col1].iter().enumerate() {
            let (sx, ex, mx) = bf16_to_exact_dyadic(xb)
                .ok_or(Nvfp4OracleError::NonFiniteInput("BF16 activation"))?;
            if mx == 0 {
                continue;
            }
            let w2 = E2M1_DOUBLED_SIGNED[read_packed_e2m1_nibble(w_packed, col0 + off) as usize]
                as i128;
            if w2 == 0 {
                continue;
            }
            let x_signed = if sx { -(mx as i128) } else { mx as i128 };
            blk_terms.push((w2 * x_signed, ex - 1));
        }
        if blk_terms.is_empty() {
            continue;
        }
        let min_e = blk_terms.iter().map(|&(_, e)| e).min().unwrap();
        let max_e = blk_terms.iter().map(|&(_, e)| e).max().unwrap();
        let mut blk_sum_acc = StickyAccI64::ZERO;
        if max_e - min_e <= 50 {
            let mut sum: i128 = 0;
            for (sig, e) in blk_terms {
                sum += sig << ((e - min_e) as u32);
            }
            if sum != 0 {
                blk_sum_acc = sticky_i64_from_i128(sum * sb_sig, min_e + sb_exp);
            }
        } else {
            for (sig, e) in blk_terms {
                blk_sum_acc =
                    blk_sum_acc.merge(sticky_i64_from_i128(sig * sb_sig, e + sb_exp));
            }
        }
        if blk_sum_acc.acc != 0 {
            let term = sticky_i64_from_i128(
                (blk_sum_acc.acc as i128) * s2_signed,
                blk_sum_acc.exp2 + s2_exp,
            );
            acc = acc.merge(term);
        }
    }
    Ok(acc)
}

/// Exact `NVFP4 x BF16 -> BF16` dot product with single final `RNE` cast.
pub fn exact_nvfp4_dot_bf16_rne(
    w_packed: &[u8],
    w_scales: &[u8],
    global_s2_bits: u32,
    x_bf16: &[u16],
    k_cols: usize,
) -> Result<u16, Nvfp4OracleError> {
    Ok(exact_nvfp4_dot_bf16_sticky_i64(w_packed, w_scales, global_s2_bits, x_bf16, k_cols)?
        .to_bf16_rne())
}

/// Exact `NVFP4 x BF16 -> FP32` dot product using isolated `StickySuperAccI128` (`Core Rule 14`).
pub fn exact_nvfp4_dot_bf16_to_f32_rne(
    w_packed: &[u8],
    w_scales: &[u8],
    global_s2_bits: u32,
    x_bf16: &[u16],
    k_cols: usize,
) -> Result<u32, Nvfp4OracleError> {
    if k_cols == 0 {
        return Ok(0);
    }
    let n_blks = k_cols.div_ceil(16);
    if w_packed.len() < k_cols.div_ceil(2) || w_scales.len() < n_blks || x_bf16.len() < k_cols {
        return Err(Nvfp4OracleError::ShapeMismatch(
            "NVFP4 row/scale/activation length mismatch",
        ));
    }
    let (s2_neg, s2_exp, s2_sig) = f32_bits_to_exact_dyadic(global_s2_bits)
        .ok_or(Nvfp4OracleError::NonFiniteInput("global s2"))?;
    if s2_sig == 0 {
        return Ok(0);
    }
    let s2_signed = if s2_neg {
        -(s2_sig as i128)
    } else {
        s2_sig as i128
    };
    let mut super_acc = StickySuperAccI128::ZERO;
    for blk in 0..n_blks {
        let (sb_sig, sb_exp) = decode_f8_e4m3fn_strict_dyadic(w_scales[blk])
            .ok_or(Nvfp4OracleError::NonFiniteInput("E4M3FN block scale"))?;
        if sb_sig == 0 {
            continue;
        }
        let col0 = blk * 16;
        let col1 = (col0 + 16).min(k_cols);
        for (off, &xb) in x_bf16[col0..col1].iter().enumerate() {
            let (sx, ex, mx) = bf16_to_exact_dyadic(xb)
                .ok_or(Nvfp4OracleError::NonFiniteInput("BF16 activation"))?;
            if mx == 0 {
                continue;
            }
            let w2 = E2M1_DOUBLED_SIGNED[read_packed_e2m1_nibble(w_packed, col0 + off) as usize]
                as i128;
            if w2 == 0 {
                continue;
            }
            let x_signed = if sx { -(mx as i128) } else { mx as i128 };
            let prod = w2 * x_signed * sb_sig * s2_signed;
            super_acc.merge_term(prod < 0, prod.unsigned_abs(), ex - 1 + sb_exp + s2_exp);
        }
    }
    Ok(super_acc.to_f32_bits_rne())
}

// ============================================================================
// Stage 3: Pure-Integer Ordinal `ULP` Comparator (`0` Float Arithmetic)
// ============================================================================

/// Summary of a pure-integer raw-bit and `ULP` ordinal comparison across two equal-length outputs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct IntegerParityReport {
    pub num_elements: usize,
    pub bit_mismatches: usize,
    pub max_ulp: u32,
    pub first_mismatch_idx: Option<usize>,
}

/// Exact `BF16` IEEE-754 ordinal `ULP` distance (`+0.0`/`-0.0` and `NaN`/`NaN` have distance `0`).
#[inline]
pub const fn bf16_ulp_distance(a: u16, b: u16) -> u32 {
    let a_nan = (a & 0x7FFF) > 0x7F80;
    let b_nan = (b & 0x7FFF) > 0x7F80;
    if (a_nan && b_nan) || ((a & 0x7FFF) == 0 && (b & 0x7FFF) == 0) {
        return 0;
    }
    let ia = a as i16;
    let ib = b as i16;
    let oa = if ia < 0 { i16::MIN.wrapping_sub(ia) } else { ia };
    let ob = if ib < 0 { i16::MIN.wrapping_sub(ib) } else { ib };
    ((oa as i32) - (ob as i32)).unsigned_abs()
}

/// Exact `FP32` IEEE-754 ordinal `ULP` distance (`+0.0`/`-0.0` and `NaN`/`NaN` have distance `0`).
#[inline]
pub const fn f32_ulp_distance(a: u32, b: u32) -> u32 {
    let a_nan = (a & 0x7FFF_FFFF) > 0x7F80_0000;
    let b_nan = (b & 0x7FFF_FFFF) > 0x7F80_0000;
    if (a_nan && b_nan) || ((a & 0x7FFF_FFFF) == 0 && (b & 0x7FFF_FFFF) == 0) {
        return 0;
    }
    let ia = a as i32;
    let ib = b as i32;
    let oa = if ia < 0 { i32::MIN.wrapping_sub(ia) } else { ia };
    let ob = if ib < 0 { i32::MIN.wrapping_sub(ib) } else { ib };
    ((oa as i64) - (ob as i64)).unsigned_abs() as u32
}

/// Compare two `BF16` raw-bit slices in pure integer arithmetic (`0` floats).
pub fn compare_bf16_bits_exact(actual: &[u16], expected: &[u16]) -> IntegerParityReport {
    assert_eq!(actual.len(), expected.len());
    let mut bit_mismatches = 0usize;
    let mut max_ulp = 0u32;
    let mut first_mismatch_idx = None;
    for (idx, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        if a != b {
            bit_mismatches += 1;
            if first_mismatch_idx.is_none() {
                first_mismatch_idx = Some(idx);
            }
        }
        let ulp = bf16_ulp_distance(a, b);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
    }
    IntegerParityReport {
        num_elements: actual.len(),
        bit_mismatches,
        max_ulp,
        first_mismatch_idx,
    }
}

/// Compare two `FP32` raw-bit slices in pure integer arithmetic (`0` floats).
pub fn compare_f32_bits_exact(actual: &[u32], expected: &[u32]) -> IntegerParityReport {
    assert_eq!(actual.len(), expected.len());
    let mut bit_mismatches = 0usize;
    let mut max_ulp = 0u32;
    let mut first_mismatch_idx = None;
    for (idx, (&a, &b)) in actual.iter().zip(expected.iter()).enumerate() {
        if a != b {
            bit_mismatches += 1;
            if first_mismatch_idx.is_none() {
                first_mismatch_idx = Some(idx);
            }
        }
        let ulp = f32_ulp_distance(a, b);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
    }
    IntegerParityReport {
        num_elements: actual.len(),
        bit_mismatches,
        max_ulp,
        first_mismatch_idx,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn w4a8_bias12_cancellation_matches_direct_i32_dot() {
        let w_packed: [u8; 8] = [0x91, 0xA2, 0xB3, 0xC4, 0xD5, 0xE6, 0xF7, 0x80];
        let q_x: [i8; 16] = [
            -127, 127, -64, 63, -15, 14, -7, 8, 1, -1, 0, 120, -119, 33, -42, 99,
        ];
        let (cancelled_dot, neg_bias) = exact_nvfp4_w4a8_block16_dot_i32(&w_packed, &q_x);
        let direct_dot: i32 = (0..16)
            .map(|i| {
                (E2M1_DOUBLED_SIGNED[read_packed_e2m1_nibble(&w_packed, i) as usize] as i32)
                    * (q_x[i] as i32)
            })
            .sum();
        assert_eq!(cancelled_dot, direct_dot);
        assert_eq!(neg_bias, -12 * q_x.iter().map(|&v| v as i32).sum::<i32>());
    }

    #[test]
    fn f8_e4m3fn_strict_rejects_only_nan_bytes() {
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0x7F), None);
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0xFF), None);
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0x00), Some((0, 0)));
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0x01), Some((1, -9)));
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0x7E), Some((14, 5)));
        assert_eq!(decode_f8_e4m3fn_strict_dyadic(0xFE), Some((-14, 5)));
        for b in 0u8..=255 {
            assert_eq!(decode_f8_e4m3fn_strict_dyadic(b).is_none(), (b & 0x7F) == 0x7F);
        }
    }

    #[test]
    fn sticky_i64_and_superacc_i128_cancellation_and_rne_exact() {
        // ACCUMULATOR_WIDTH_REFERENCE.md §3.2 counterexample #1: 2^20 + 2^-10 - 2^20 == 2^-10 (0x3A80)
        let t0 = StickyAccI64::from_i64(1, 20);
        let t1 = StickyAccI64::from_i64(1, -10);
        let t2 = StickyAccI64::from_i64(-1, 20);
        assert_eq!(t0.merge(t1).merge(t2).to_bf16_rne(), 0x3A80);
        assert_eq!(t0.merge(t2).merge(t1).to_bf16_rne(), 0x3A80);

        // Counterexample #3: 28560*2^16 + 28557 - 28560*2^16 == 28557.0 (FP32 0x46DF1A00)
        let d0 = StickyAccI64::from_i64(28560, 16);
        let d1 = StickyAccI64::from_i64(28557, 0);
        let d2 = StickyAccI64::from_i64(-28560, 16);
        assert_eq!(d0.merge(d1).merge(d2).to_f32_bits_rne(), 0x46DF_1A00);

        // Negative-hi + tiny negative/positive lo preserves sign-magnitude direction.
        let neg_hi = StickyAccI64::from_i64(-4, 0);
        let pos_hi = StickyAccI64::from_i64(4, 0);
        assert!(neg_hi.merge(StickyAccI64::from_i64(1, -100)).merge(pos_hi).acc > 0);
        assert!(neg_hi.merge(StickyAccI64::from_i64(-1, -100)).merge(pos_hi).acc < 0);
        assert_eq!(StickyAccI64::from_i64(i64::MIN, 0), StickyAccI64 { acc: -1, exp2: 63 });

        // SuperAcc wide-span cancellation: 2^100 + 2^-24 - 2^100 == 2^-24.
        let s_hi = StickySuperAccI128::from_sign_mag(false, 1, 100);
        let s_lo = StickySuperAccI128::from_sign_mag(false, 1, -24);
        let s_neg = StickySuperAccI128::from_sign_mag(true, 1, 100);
        assert_eq!(s_hi.merge(s_lo).merge(s_neg).to_f32_bits_rne(), exact_dyadic_to_f32_bits_rne(1, -24));
        assert!(!s_hi.merge(StickySuperAccI128::from_sign_mag(false, 1, -100)).merge(s_neg).is_neg);

        // FP16 tie-to-even + subnormal + NVFP4 row parity.
        assert_eq!(exact_dyadic_to_fp16_rne(2049, -11), 0x3C00);
        assert_eq!(exact_dyadic_to_fp16_rne(2051, -11), 0x3C02);
        assert_eq!(exact_dyadic_to_fp16_rne(1, -24), 0x0001);
        let w_packed = [0x22u8; 8];
        let x_bf16 = [0x3F80u16; 16];
        assert_eq!(exact_nvfp4_dot_bf16_rne(&w_packed, &[0x38], 0x3F80_0000, &x_bf16, 16).unwrap(), 0x4180);
        assert_eq!(
            exact_nvfp4_dot_bf16_to_f32_rne(&w_packed, &[0x38], 0x3F80_0000, &x_bf16, 16).unwrap(),
            0x4180_0000
        );
        assert_eq!(
            exact_nvfp4_dot_bf16_rne(&w_packed, &[0x7F], 0x3F80_0000, &x_bf16, 16),
            Err(Nvfp4OracleError::NonFiniteInput("E4M3FN block scale"))
        );
    }

    #[test]
    fn ulp_distance_treats_signed_zeros_and_nans_as_zero() {
        assert_eq!(bf16_ulp_distance(0x0000, 0x8000), 0);
        assert_eq!(bf16_ulp_distance(0x7FC0, 0x7FC1), 0);
        assert_eq!(bf16_ulp_distance(0x3F80, 0x3F81), 1);
        assert_eq!(f32_ulp_distance(0x0000_0000, 0x8000_0000), 0);
        assert_eq!(f32_ulp_distance(0x7FC0_0000, 0x7FC0_0001), 0);
        assert_eq!(compare_bf16_bits_exact(&[0x3F80, 0x4000], &[0x3F80, 0x4001]).max_ulp, 1);
        assert_eq!(compare_f32_bits_exact(&[0x3F80_0000], &[0x3F80_0000]).bit_mismatches, 0);
    }
}
