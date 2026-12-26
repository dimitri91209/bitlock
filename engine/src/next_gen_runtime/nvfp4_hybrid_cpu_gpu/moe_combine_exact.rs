// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer Mixture-of-Experts (`MoE`) weighted output combiner
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/moe_combine_exact.rs`).
//!
//! Clean single-purpose Rust port of `build_moe_combine_module` from
//! `02_flydsl_gfx120x_kernels/moe/moe_nvfp4_gfx120x.py` and the host output reduction
//! `accumulate_job_outputs` from `01_deepseek_strata_nvfp4/src/kernels/cpu/nvfp4_modelopt_pool.cpp`.
//!
//! **Zero Duplication & Accumulator Width Isolation (`Core Rules 2 & 14`):**
//! - Reuses canonical `StickyAccI64`, `StickySuperAccI128`, `fp16_bits_to_exact_dyadic`, and
//!   `f32_bits_to_exact_dyadic` from `super::nvfp4_cpu_math`, and `bf16_to_exact_dyadic` from
//!   `crate::next_gen_runtime::oracle_tests`.
//! - `BF16` / `FP16` non-`FP32` MoE combine uses **`StickyAccI64`** (`62`-bit window, §2 Row 4 & §3.3).
//! - `FP32`-I/O MoE combine uses isolated **`StickySuperAccI128`** (`126`-bit window, §2 Row 6 & §3.4).
//! - **Zero** `f32`/`f64` accumulators and **zero** intermediate `BF16`/`FP16` double-rounding before
//!   the single final IEEE-754 `RNE` cast.
//!
//! Used by: `hybrid_moe_dispatch`, `hybrid_parity_tests`.
//! Calls: `super::nvfp4_cpu_math`, `crate::next_gen_runtime::oracle_tests`.

use super::nvfp4_cpu_math::{
    f32_bits_to_exact_dyadic, fp16_bits_to_exact_dyadic, StickyAccI64, StickySuperAccI128,
};
use crate::next_gen_runtime::oracle_tests::bf16_to_exact_dyadic;

/// Quiet `BF16` NaN bit pattern returned on invalid (`Inf - Inf` / `NaN`) combinations.
pub const BF16_QNAN_BITS: u16 = 0x7FC0;
/// Quiet `FP16` NaN bit pattern returned on invalid (`Inf - Inf` / `NaN`) combinations.
pub const FP16_QNAN_BITS: u16 = 0x7E00;
/// Quiet `FP32` NaN bit pattern returned on invalid (`Inf - Inf` / `NaN`) combinations.
pub const FP32_QNAN_BITS: u32 = 0x7FC0_0000;

/// Exact IEEE-754 special-value classification for finite/infinite/`NaN` tracking without floats.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum NonFiniteState {
    Finite,
    PosInf,
    NegInf,
    Nan,
}

impl NonFiniteState {
    #[inline]
    fn merge(self, other: Self) -> Self {
        match (self, other) {
            (Self::Nan, _) | (_, Self::Nan) => Self::Nan,
            (Self::PosInf, Self::NegInf) | (Self::NegInf, Self::PosInf) => Self::Nan,
            (Self::PosInf, _) | (_, Self::PosInf) => Self::PosInf,
            (Self::NegInf, _) | (_, Self::NegInf) => Self::NegInf,
            (Self::Finite, Self::Finite) => Self::Finite,
        }
    }
}

#[inline]
fn classify_bf16(bits: u16) -> Result<(bool, i32, u32), NonFiniteState> {
    match bf16_to_exact_dyadic(bits) {
        Some(v) => Ok(v),
        None if (bits & 0x7F) != 0 => Err(NonFiniteState::Nan),
        None if (bits & 0x8000) != 0 => Err(NonFiniteState::NegInf),
        None => Err(NonFiniteState::PosInf),
    }
}

#[inline]
fn classify_fp16(bits: u16) -> Result<(bool, i32, u32), NonFiniteState> {
    match fp16_bits_to_exact_dyadic(bits) {
        Some(v) => Ok(v),
        None if (bits & 0x3FF) != 0 => Err(NonFiniteState::Nan),
        None if (bits & 0x8000) != 0 => Err(NonFiniteState::NegInf),
        None => Err(NonFiniteState::PosInf),
    }
}

#[inline]
fn classify_f32(bits: u32) -> Result<(bool, i32, u32), NonFiniteState> {
    match f32_bits_to_exact_dyadic(bits) {
        Some(v) => Ok(v),
        None if (bits & 0x7F_FFFF) != 0 => Err(NonFiniteState::Nan),
        None if (bits & 0x8000_0000) != 0 => Err(NonFiniteState::NegInf),
        None => Err(NonFiniteState::PosInf),
    }
}

#[inline]
fn product_nonfinite(
    a: Result<(bool, i32, u32), NonFiniteState>,
    b: Result<(bool, i32, u32), NonFiniteState>,
) -> NonFiniteState {
    let unpack = |r: Result<(bool, i32, u32), NonFiniteState>| match r {
        Ok((s, _, m)) => (s, false, m == 0, false),
        Err(NonFiniteState::PosInf) => (false, true, false, false),
        Err(NonFiniteState::NegInf) => (true, true, false, false),
        Err(NonFiniteState::Nan) => (false, false, false, true),
        Err(NonFiniteState::Finite) => (false, false, false, false),
    };
    let (sa, ia, za, na) = unpack(a);
    let (sb, ib, zb, nb) = unpack(b);
    if na || nb || (ia && zb) || (ib && za) {
        return NonFiniteState::Nan;
    }
    if ia || ib {
        if sa ^ sb {
            NonFiniteState::NegInf
        } else {
            NonFiniteState::PosInf
        }
    } else {
        NonFiniteState::Finite
    }
}

#[inline]
fn merge_term_i64(
    acc: &mut StickyAccI64,
    nf: &mut NonFiniteState,
    val: Result<(bool, i32, u32), NonFiniteState>,
    weight: Result<(bool, i32, u32), NonFiniteState>,
) {
    match (val, weight) {
        (Ok((sv, ev, mv)), Ok((sw, ew, mw))) => {
            if mv != 0 && mw != 0 {
                // BF16/FP16 (<= 11 bits) * FP32 (<= 24 bits) <= 35 bits, always exact in i64.
                let prod_mag = (mv as i64) * (mw as i64);
                let prod_sig = if sv ^ sw { -prod_mag } else { prod_mag };
                acc.merge_term(prod_sig, ev + ew);
            }
        }
        (va, wa) => *nf = nf.merge(product_nonfinite(va, wa)),
    }
}

#[inline]
fn merge_term_i128(
    acc: &mut StickySuperAccI128,
    nf: &mut NonFiniteState,
    val: Result<(bool, i32, u32), NonFiniteState>,
    weight: Result<(bool, i32, u32), NonFiniteState>,
) {
    match (val, weight) {
        (Ok((sv, ev, mv)), Ok((sw, ew, mw))) => {
            if mv != 0 && mw != 0 {
                let prod_mag = (mv as u128) * (mw as u128);
                acc.merge_term(sv ^ sw, prod_mag, ev + ew);
            }
        }
        (va, wa) => *nf = nf.merge(product_nonfinite(va, wa)),
    }
}

fn validate_combine_buffers<T>(
    fn_name: &str,
    expert_outputs: &[&[T]],
    route_weights: Option<&[u32]>,
    shared_output: Option<(&[T], u32)>,
    hidden_dim: usize,
    out_len: usize,
) -> Result<(), String> {
    if let Some(wts) = route_weights {
        if wts.len() != expert_outputs.len() {
            return Err(format!(
                "{fn_name}: output count ({}) != weight count ({})",
                expert_outputs.len(),
                wts.len()
            ));
        }
    }
    if out_len < hidden_dim {
        return Err(format!("{fn_name}: output too short ({out_len} < {hidden_dim})"));
    }
    for (s, row) in expert_outputs.iter().enumerate() {
        if row.len() < hidden_dim {
            return Err(format!(
                "{fn_name}: expert {s} row too short ({} < {hidden_dim})",
                row.len()
            ));
        }
    }
    if let Some((sh, _)) = shared_output {
        if sh.len() < hidden_dim {
            return Err(format!(
                "{fn_name}: shared row too short ({} < {hidden_dim})",
                sh.len()
            ));
        }
    }
    Ok(())
}

/// Combine routed `BF16` expert outputs with exact `FP32`-bit routing weights (plus optional
/// pre-gated shared expert `BF16` output) using `StickyAccI64` and a single final `RNE` cast.
///
/// Mirrors `build_moe_combine_module` without its intermediate `BF16` double-rounding bug:
/// `out[c] = RNE_bf16(sum_s (y_s[c] * w_s) + shared_gate * shared[c])`.
pub fn combine_moe_bf16_sticky_i64(
    expert_outputs: &[&[u16]],
    route_weights_f32_bits: &[u32],
    shared_output: Option<(&[u16], u32)>,
    hidden_dim: usize,
    out_bf16: &mut [u16],
) -> Result<(), String> {
    validate_combine_buffers(
        "combine_moe_bf16_sticky_i64",
        expert_outputs,
        Some(route_weights_f32_bits),
        shared_output,
        hidden_dim,
        out_bf16.len(),
    )?;

    let weights: Vec<_> = route_weights_f32_bits
        .iter()
        .map(|&bits| classify_f32(bits))
        .collect();
    let shared_gate = shared_output.map(|(_, g)| classify_f32(g));

    // Fast stack-allocated single-pass exact `i64` exponent-window path (`<= 16` experts, finite
    // weights within 12 octaves, finite column values within 12 octaves):
    //   |w_scaled| <= 2^24 * 2^12 = 2^36; |x_sig| <= 2^8; |shifted| <= 2^44 * 2^12 = 2^56;
    //   sum of <= 17 terms (16 routed + 1 shared) < 2^61 < i64::MAX (provably 0 overflow, 0 loss).
    let n_exp = expert_outputs.len();
    let total_terms = n_exp + usize::from(shared_output.is_some());
    if n_exp <= 16 {
        let mut all_w_finite = true;
        let mut w_min_exp = i32::MAX;
        let mut w_max_exp = i32::MIN;
        let mut has_nz_w = false;
        let mut w_raw = [(false, 0i32, 0i64); 17];
        for (s, &w) in weights.iter().enumerate() {
            match w {
                Ok((sw, ew, mw)) => {
                    if mw != 0 {
                        has_nz_w = true;
                        w_min_exp = w_min_exp.min(ew);
                        w_max_exp = w_max_exp.max(ew);
                        w_raw[s] = (sw, ew, mw as i64);
                    }
                }
                Err(_) => all_w_finite = false,
            }
        }
        if let Some(g) = shared_gate {
            match g {
                Ok((sw, ew, mw)) => {
                    if mw != 0 {
                        has_nz_w = true;
                        w_min_exp = w_min_exp.min(ew);
                        w_max_exp = w_max_exp.max(ew);
                        w_raw[n_exp] = (sw, ew, mw as i64);
                    }
                }
                Err(_) => all_w_finite = false,
            }
        }
        if all_w_finite && (!has_nz_w || w_max_exp - w_min_exp <= 12) {
            let mut w_scaled = [0i64; 17];
            if has_nz_w {
                for s in 0..total_terms {
                    let (sw, ew, mw) = w_raw[s];
                    if mw != 0 {
                        let sh = (ew - w_min_exp) as u32;
                        let mag = mw << sh;
                        w_scaled[s] = if sw { -mag } else { mag };
                    }
                }
            }
            // Pre-scale finite weights cleanly once; `OR`-accumulate exponent fields per column so
            // the common finite path runs branch-free without per-expert non-finite branches.
            let shared_slice = shared_output.map(|(sh, _)| sh);
            for (col, out_slot) in out_bf16[..hidden_dim].iter_mut().enumerate() {
                let mut x_min_e = i32::MAX;
                let mut x_max_e = i32::MIN;
                let mut any_nz_x = false;
                let mut exp_and = 0u16;
                let mut x_sig = [0i64; 17];
                let mut x_exp = [0i32; 17];

                for s in 0..n_exp {
                    let bits = expert_outputs[s][col];
                    let ef = bits & 0x7F80;
                    if ef == 0x7F80 {
                        exp_and = 0x7F80;
                        break;
                    }
                    let ws = w_scaled[s];
                    if ws == 0 {
                        continue;
                    }
                    let mant = bits & 0x7F;
                    if ef == 0 && mant == 0 {
                        continue;
                    }
                    let (e, sig) = if ef == 0 {
                        (-133i32, mant as i64)
                    } else {
                        (((ef >> 7) as i32) - 134, (0x80u16 | mant) as i64)
                    };
                    x_sig[s] = if (bits >> 15) != 0 { -sig } else { sig };
                    x_exp[s] = e;
                    any_nz_x = true;
                    x_min_e = x_min_e.min(e);
                    x_max_e = x_max_e.max(e);
                }
                if exp_and == 0 {
                    if let Some(sh) = shared_slice {
                        let bits = sh[col];
                        let ef = bits & 0x7F80;
                        if ef == 0x7F80 {
                            exp_and = 0x7F80;
                        } else if w_scaled[n_exp] != 0 {
                            let mant = bits & 0x7F;
                            if ef != 0 || mant != 0 {
                                let (e, sig) = if ef == 0 {
                                    (-133i32, mant as i64)
                                } else {
                                    (((ef >> 7) as i32) - 134, (0x80u16 | mant) as i64)
                                };
                                x_sig[n_exp] = if (bits >> 15) != 0 { -sig } else { sig };
                                x_exp[n_exp] = e;
                                any_nz_x = true;
                                x_min_e = x_min_e.min(e);
                                x_max_e = x_max_e.max(e);
                            }
                        }
                    }
                }
                if exp_and == 0 && (!any_nz_x || x_max_e - x_min_e <= 12) {
                    if !any_nz_x {
                        *out_slot = 0;
                    } else {
                        let mut sum = 0i64;
                        for s in 0..total_terms {
                            let xs = x_sig[s];
                            if xs != 0 {
                                sum += (xs * w_scaled[s]) << ((x_exp[s] - x_min_e) as u32);
                            }
                        }
                        *out_slot = StickyAccI64::from_i64(sum, w_min_exp + x_min_e).to_bf16_rne();
                    }
                    continue;
                }
                // Rare column fallback (`Inf`/`NaN` or `> 12`-octave span).
                let mut acc = StickyAccI64::ZERO;
                let mut nf = NonFiniteState::Finite;
                for (s, row) in expert_outputs.iter().enumerate() {
                    merge_term_i64(&mut acc, &mut nf, classify_bf16(row[col]), weights[s]);
                }
                if let (Some((sh, _)), Some(g)) = (shared_output, shared_gate) {
                    merge_term_i64(&mut acc, &mut nf, classify_bf16(sh[col]), g);
                }
                *out_slot = match nf {
                    NonFiniteState::Finite => acc.to_bf16_rne(),
                    NonFiniteState::PosInf => 0x7F80,
                    NonFiniteState::NegInf => 0xFF80,
                    NonFiniteState::Nan => BF16_QNAN_BITS,
                };
            }
            return Ok(());
        }
    }

    for col in 0..hidden_dim {
        let mut acc = StickyAccI64::ZERO;
        let mut nf = NonFiniteState::Finite;
        for (s, row) in expert_outputs.iter().enumerate() {
            merge_term_i64(&mut acc, &mut nf, classify_bf16(row[col]), weights[s]);
        }
        if let (Some((sh, _)), Some(g)) = (shared_output, shared_gate) {
            merge_term_i64(&mut acc, &mut nf, classify_bf16(sh[col]), g);
        }
        out_bf16[col] = match nf {
            NonFiniteState::Finite => acc.to_bf16_rne(),
            NonFiniteState::PosInf => 0x7F80,
            NonFiniteState::NegInf => 0xFF80,
            NonFiniteState::Nan => BF16_QNAN_BITS,
        };
    }
    Ok(())
}

/// Combine routed `FP16` expert outputs with exact `FP32`-bit routing weights (plus optional
/// shared expert `FP16` output) using `StickyAccI64` and a single final `RNE` cast.
pub fn combine_moe_fp16_sticky_i64(
    expert_outputs: &[&[u16]],
    route_weights_f32_bits: &[u32],
    shared_output: Option<(&[u16], u32)>,
    hidden_dim: usize,
    out_fp16: &mut [u16],
) -> Result<(), String> {
    validate_combine_buffers(
        "combine_moe_fp16_sticky_i64",
        expert_outputs,
        Some(route_weights_f32_bits),
        shared_output,
        hidden_dim,
        out_fp16.len(),
    )?;

    let weights: Vec<_> = route_weights_f32_bits
        .iter()
        .map(|&bits| classify_f32(bits))
        .collect();
    let shared_gate = shared_output.map(|(_, g)| classify_f32(g));

    for col in 0..hidden_dim {
        let mut acc = StickyAccI64::ZERO;
        let mut nf = NonFiniteState::Finite;
        for (s, row) in expert_outputs.iter().enumerate() {
            merge_term_i64(&mut acc, &mut nf, classify_fp16(row[col]), weights[s]);
        }
        if let (Some((sh, _)), Some(g)) = (shared_output, shared_gate) {
            merge_term_i64(&mut acc, &mut nf, classify_fp16(sh[col]), g);
        }
        out_fp16[col] = match nf {
            NonFiniteState::Finite => acc.to_fp16_rne(),
            NonFiniteState::PosInf => 0x7C00,
            NonFiniteState::NegInf => 0xFC00,
            NonFiniteState::Nan => FP16_QNAN_BITS,
        };
    }
    Ok(())
}

/// Combine routed `FP32`-bit expert outputs (plus optional shared expert `FP32` output) using
/// the isolated `126`-bit **`StickySuperAccI128`** (`Core Rule 14`, §3.4) and one final `RNE` cast.
///
/// Mirrors `accumulate_job_outputs` across arbitrary CPU/GPU partial sums with zero float drift.
pub fn combine_moe_fp32_bits_superacc_i128(
    expert_outputs_f32_bits: &[&[u32]],
    route_weights_f32_bits: Option<&[u32]>,
    shared_output_f32_bits: Option<(&[u32], u32)>,
    hidden_dim: usize,
    out_f32_bits: &mut [u32],
) -> Result<(), String> {
    validate_combine_buffers(
        "combine_moe_fp32_bits_superacc_i128",
        expert_outputs_f32_bits,
        route_weights_f32_bits,
        shared_output_f32_bits,
        hidden_dim,
        out_f32_bits.len(),
    )?;

    let weights: Option<Vec<_>> =
        route_weights_f32_bits.map(|wts| wts.iter().map(|&bits| classify_f32(bits)).collect());
    let shared_gate = shared_output_f32_bits.map(|(_, g)| classify_f32(g));

    for col in 0..hidden_dim {
        let mut acc = StickySuperAccI128::ZERO;
        let mut nf = NonFiniteState::Finite;
        for (s, row) in expert_outputs_f32_bits.iter().enumerate() {
            let w = match &weights {
                Some(ws) => ws[s],
                None => Ok((false, 0, 1)),
            };
            merge_term_i128(&mut acc, &mut nf, classify_f32(row[col]), w);
        }
        if let (Some((sh, _)), Some(g)) = (shared_output_f32_bits, shared_gate) {
            merge_term_i128(&mut acc, &mut nf, classify_f32(sh[col]), g);
        }
        out_f32_bits[col] = match nf {
            NonFiniteState::Finite => acc.to_f32_bits_rne(),
            NonFiniteState::PosInf => 0x7F80_0000,
            NonFiniteState::NegInf => 0xFF80_0000,
            NonFiniteState::Nan => FP32_QNAN_BITS,
        };
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_combine_bf16_eliminates_double_rounding_and_is_order_independent() {
        let e0 = [0x4980u16, 0x3F80u16]; // 2^20, 1.0
        let e1 = [0x3A80u16, 0x3F80u16]; // 2^-10, 1.0
        let e2 = [0xC980u16, 0x3F80u16]; // -2^20, 1.0
        let one = 0x3F80_0000u32;
        let half = 0x3F00_0000u32;
        let mut out_a = [0u16; 2];
        let mut out_b = [0u16; 2];
        combine_moe_bf16_sticky_i64(&[&e0, &e1, &e2], &[one, one, one], None, 2, &mut out_a)
            .unwrap();
        combine_moe_bf16_sticky_i64(&[&e2, &e0, &e1], &[one, one, one], None, 2, &mut out_b)
            .unwrap();
        assert_eq!(out_a, out_b);
        assert_eq!(out_a[0], 0x3A80); // exact 2^-10
        assert_eq!(out_a[1], 0x4040); // 3.0

        let mut out_sh = [0u16; 2];
        combine_moe_bf16_sticky_i64(
            &[&[0x3F80, 0x3F80]],
            &[one],
            Some((&[0x4080, 0x4000], half)),
            2,
            &mut out_sh,
        )
        .unwrap();
        assert_eq!(out_sh, [0x4040, 0x4000]);
    }

    #[test]
    fn test_combine_fp16_and_fp32_superacc_i128_exact() {
        let mut out_h = [0u16; 1];
        // FP16: 1.5 * 0.5 + 1.0 * 0.5 = 1.25 (0x3D00)
        combine_moe_fp16_sticky_i64(
            &[&[0x3E00], &[0x3C00]],
            &[0x3F00_0000, 0x3F00_0000],
            None,
            1,
            &mut out_h,
        )
        .unwrap();
        assert_eq!(out_h, [0x3D00]);

        // FP32 wide cancellation: +2^50 + 2^-50 - 2^50 == +2^-50
        let p_2_50: u32 = ((127 + 50) as u32) << 23;
        let n_2_50: u32 = 0x8000_0000 | p_2_50;
        let p_2_n50: u32 = ((127 - 50) as u32) << 23;
        let mut out_a = [0u32; 1];
        let mut out_b = [0u32; 1];
        combine_moe_fp32_bits_superacc_i128(
            &[&[p_2_50], &[p_2_n50], &[n_2_50]],
            None,
            None,
            1,
            &mut out_a,
        )
        .unwrap();
        combine_moe_fp32_bits_superacc_i128(
            &[&[p_2_n50], &[n_2_50], &[p_2_50]],
            None,
            None,
            1,
            &mut out_b,
        )
        .unwrap();
        assert_eq!(out_a, [p_2_n50]);
        assert_eq!(out_b, [p_2_n50]);
    }

    #[test]
    fn test_combine_nonfinite_propagation() {
        let mut out = [0u16; 2];
        // col 0: (+Inf)*1.0 + (-Inf)*1.0 = qNaN; col 1: (+Inf)*1.0 + 0.0*0.0 = +Inf.
        combine_moe_bf16_sticky_i64(
            &[&[0x7F80, 0x7F80], &[0xFF80, 0x0000]],
            &[0x3F80_0000, 0x3F80_0000],
            None,
            2,
            &mut out,
        )
        .unwrap();
        assert_eq!(out, [BF16_QNAN_BITS, 0x7F80]);

        // col 0: (+Inf) * 0.0 = qNaN; col 1: (-Inf) * 0.0 + (-Inf) * (-1.0) = qNaN.
        let mut out2 = [0u16; 2];
        combine_moe_bf16_sticky_i64(
            &[&[0x7F80, 0xFF80]],
            &[0x0000_0000],
            Some((&[0x0000, 0xFF80], 0xBF80_0000)),
            2,
            &mut out2,
        )
        .unwrap();
        assert_eq!(out2, [BF16_QNAN_BITS, BF16_QNAN_BITS]);

        // col 0: (-Inf) * (-1.0) = +Inf.
        let mut out3 = [0u16; 1];
        combine_moe_bf16_sticky_i64(&[&[0xFF80]], &[0xBF80_0000], None, 1, &mut out3).unwrap();
        assert_eq!(out3, [0x7F80]);

        // Regression tests for #1511 signed-infinity multiplication:
        // (-Inf)*(-2.0) = +Inf, (-Inf)*(+Inf) = -Inf, (-Inf)*(-Inf) = +Inf.
        assert_eq!(
            product_nonfinite(Err(NonFiniteState::NegInf), Ok((true, 1, 1))),
            NonFiniteState::PosInf
        );
        assert_eq!(
            product_nonfinite(Err(NonFiniteState::NegInf), Err(NonFiniteState::PosInf)),
            NonFiniteState::NegInf
        );
        assert_eq!(
            product_nonfinite(Err(NonFiniteState::NegInf), Err(NonFiniteState::NegInf)),
            NonFiniteState::PosInf
        );
    }
}
