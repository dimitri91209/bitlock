// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Independent 64-bit floating-point and dyadic rational reference general matrix multiplication oracles.
//!
//! Evaluates dequantized linear projections (`W * X * post_scale + bias`) in pure scalar IEEE-754
//! `f64` arithmetic and exact `896`-bit Kulisch fixed-point dyadic rational (`Q -> RNE`) arithmetic
//! without vectorization or fused-multiply-add contraction shortcuts so GPU Matrix-Core, Vulkan WGSL,
//! and CPU `AVX-512 VNNI` kernels can be audited against an independent mathematical reference oracle.
//!
//! Used by: `crate::backends::cpu::mod`, `crate::verification::gpu_verify_suite`,
//! `crate::cli::commands_bench`, `crate::runtime`, and parity suites in `engine/tests/`.
//! Calls: `crate::backends::cpu::avx512_kernels` scalar decoders, `crate::common::{binary_io, dtypes, float_formats}`,
//! and `rayon` parallel iterators.

use crate::backends::cpu::avx512_kernels::{
    decode_float_elem_f64, decode_int_fp4_elem_f32, decode_scale_f64,
};
use crate::codec::FloatFormat;
use crate::common::binary_io::read_u32_le;
use crate::common::dtypes::{
    BITLOCK_DTYPE_AUTO, BITLOCK_DTYPE_BF16, BITLOCK_DTYPE_F16, BITLOCK_DTYPE_F32, BITLOCK_DTYPE_F64,
    BITLOCK_DTYPE_F8_E4M3, BITLOCK_DTYPE_F8_E5M2, BITLOCK_DTYPE_I4_PACKED,
};
use crate::common::float_formats::sign_extend_i4;
use rayon::prelude::*;

/// Evaluate dequantized reference general matrix multiplication
/// `C[M, N] = W_raw[M, K] * (X_i8[K, N] * 2^act_scale_exp)` in `f64` and round each output once to `f32`.
///
/// Mathematical exactness: Every finite `F8E5M2`, `F8E4M3`, `BF16`, `F16`, and `F32` weight has `<= 24`
/// significand bits and every `i8` activation has `<= 8` bits, so each product `w_val * x_val` requires
/// at most `32` significand bits and is represented with `0.0` rounding error in `53`-bit IEEE-754 `f64`.
///
/// Used by: `crate::verification::gpu_verify_suite`, `crate::cli::commands_bench`, and
/// `engine/tests/exhaustive_parity.rs`.
/// Calls: `FloatFormat::raw_bits_to_f64`, `f64::powi`.
pub fn cpu_fp64_reference_gemm(
    fmt: FloatFormat,
    raw_w_elements: &[u32],
    x_rowmajor_i8: &[i8],
    m: usize,
    n: usize,
    k: usize,
    act_scale_exp: i32,
) -> Vec<f32> {
    let act_scale = 2.0_f64.powi(act_scale_exp);
    let mut out = vec![0.0f32; m * n];
    out.par_chunks_mut(n).enumerate().for_each(|(row, c_row)| {
        for col in 0..n {
            let mut sum = 0.0f64;
            for kk in 0..k {
                let w_val = fmt.raw_bits_to_f64(raw_w_elements[row * k + kk]);
                let x_val = (x_rowmajor_i8[kk * n + col] as f64) * act_scale;
                sum += w_val * x_val;
            }
            c_row[col] = sum as f32;
        }
    });
    out
}

/// Evaluate an independent pure-scalar `f64` reference general matrix multiplication across arbitrary
/// floating-point, integer, 4-bit micro-scaled (`NVFP4`, `NF4`), and group-quantized (`GPTQ` / `AWQ`
/// `qzeros` + `g_idx`) weight/activation/scale/bias data types, writing `[N, M]` row-major `f64` outputs
/// `out[col_n * m + rg]` (`0` Single-Instruction-Multiple-Data intrinsics, `0` Fused-Multiply-Add shortcuts).
///
/// Mathematical exactness: Decodes every weight, zero-point, companion scale, activation, and additive
/// bias into `f64` in canonical `0..K` column order so runtime kernels can verify half-unit-in-the-last-place
/// parity (`check_bh_new_7`) against an unvectorized reference implementation.
///
/// Used by: `crate::runtime` and integration parity suites in `engine/tests/runtime_parity/*`.
/// Calls: `decode_float_elem_f64`, `read_u32_le`, `sign_extend_i4`, `decode_int_fp4_elem_f32`,
/// `decode_scale_f64`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_fp64_reference_any_dtype_gemm(
    w_bytes: &[u8],
    scale_bytes: Option<&[u8]>,
    qzeros_bytes: Option<&[u8]>,
    g_idx_u32: Option<&[u32]>,
    bias_bytes: Option<&[u8]>,
    x_bytes: &[u8],
    tensor_scale_s2: f64,
    post_scale_f64: f64,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    scale_dtype: u8,
    zero_dtype: u8,
    bias_dtype: u8,
    scale_mode: u32,
    group_size: usize,
    scale_cols: usize,
    gptq_v1_plus_one: bool,
    qweight_k_major_gptq: bool,
) -> Vec<f64> {
    let gs = group_size.max(1);
    let num_blks16 = k.div_ceil(16);
    let mut out = vec![0.0f64; m * n];
    for col_n in 0..n {
        for rg in 0..m {
            let mut acc = 0.0f64;
            for kg in 0..k {
                let x_val = decode_float_elem_f64(x_bytes, col_n * k + kg, x_dtype);
                let mut w_val = if matches!(
                    w_dtype,
                    BITLOCK_DTYPE_AUTO
                        | BITLOCK_DTYPE_F8_E5M2
                        | BITLOCK_DTYPE_F8_E4M3
                        | BITLOCK_DTYPE_BF16
                        | BITLOCK_DTYPE_F16
                        | BITLOCK_DTYPE_F32
                        | BITLOCK_DTYPE_F64
                ) {
                    decode_float_elem_f64(w_bytes, rg * k + kg, w_dtype)
                } else if qweight_k_major_gptq {
                    let w = read_u32_le(w_bytes, (kg >> 3) * m + rg);
                    let nib = ((w >> ((kg & 7) * 4)) & 0xF) as u8;
                    if w_dtype == BITLOCK_DTYPE_I4_PACKED {
                        sign_extend_i4(nib) as f64
                    } else {
                        nib as f64
                    }
                } else {
                    decode_int_fp4_elem_f32(w_bytes, rg * k + kg, w_dtype) as f64
                };
                let g_col = match g_idx_u32 {
                    Some(g) => g[kg] as usize,
                    None => kg / gs,
                };
                if let Some(zb) = qzeros_bytes {
                    if zero_dtype != BITLOCK_DTYPE_AUTO {
                        let mut zp = if scale_mode == 10 || gptq_v1_plus_one {
                            let m8 = m.div_ceil(8);
                            let word = read_u32_le(zb, g_col * m8 + (rg >> 3));
                            ((word >> ((rg & 7) * 4)) & 0xF) as f64
                        } else {
                            let z_idx = if scale_mode == 2 {
                                rg
                            } else {
                                rg * scale_cols + g_col
                            };
                            decode_int_fp4_elem_f32(zb, z_idx, zero_dtype) as f64
                        };
                        if gptq_v1_plus_one {
                            zp += 1.0;
                        }
                        w_val -= zp;
                    }
                }
                let mut sc = tensor_scale_s2;
                if let Some(sb) = scale_bytes {
                    if scale_mode != 0 {
                        let si = match scale_mode {
                            2 => rg,
                            3 | 4 | 5 => rg * num_blks16 + (kg >> 4),
                            8 => (rg / gs) * scale_cols + g_col,
                            9 => rg * scale_cols + g_col,
                            10 => g_col * m + rg,
                            _ => 0,
                        };
                        sc *= decode_scale_f64(sb, si, scale_dtype);
                    }
                }
                acc += (w_val * sc) * x_val;
            }
            let mut y = acc * post_scale_f64;
            if let Some(bb) = bias_bytes {
                y += decode_float_elem_f64(bb, rg, bias_dtype);
            }
            out[col_n * m + rg] = y;
        }
    }
    out
}

/// Fixed-point `896`-bit (`14 x u64`) Kulisch superaccumulator representing exact signed dyadic rationals
/// at unit `2^-384`, covering the entire finite product/sum range of `BF16`, `FP16`, `FP32`, `FP8`, `NVFP4`,
/// `INT8`, and `INT4` general matrix multiplications (`2^-350` through `2^+511`) with zero intermediate rounding.
#[derive(Clone, Copy)]
struct Kulisch896 {
    words: [u64; 14],
}

impl Kulisch896 {
    const EXP_FLOOR: i32 = -384;

    /// Construct a zero-initialized `896`-bit (`14 x u64`) two's-complement fixed-point Kulisch superaccumulator.
    ///
    /// Used by: `cpu_dyadic_rational_rne_gemm`.
    /// Calls: None (`const` array literal).
    #[inline]
    const fn zero() -> Self {
        Self { words: [0u64; 14] }
    }

    /// Add any finite dyadic `f64` whose lowest set bit lies at or above `2^-384` with zero rounding loss.
    ///
    /// Exactness: Every product of two `<= 24`-bit significand inputs (`FP32`, `BF16`, `FP16`, `FP8`,
    /// `NVFP4`, `INT8`, `INT4`) has `<= 48 <= 53` significand bits and unbiased exponent `>= -298`,
    /// so `(w as f64) * (x as f64)` is exact in `Q` and shifts into `words[0..14]` with `bit_pos >= 34`.
    ///
    /// Used by: `cpu_dyadic_rational_rne_gemm`.
    /// Calls: `f64::to_bits`, `u64::overflowing_add`, and `u64::overflowing_sub`.
    #[inline]
    fn add_exact_f64(&mut self, val: f64) {
        if val == 0.0 || !val.is_finite() {
            return;
        }
        let bits = val.to_bits();
        let neg = (bits >> 63) != 0;
        let exp = ((bits >> 52) & 0x7FF) as i32;
        let frac = bits & ((1u64 << 52) - 1);
        let (sig, unbiased_lsb) = if exp == 0 {
            (frac, -1074)
        } else {
            ((1u64 << 52) | frac, exp - 1075)
        };
        let shift = unbiased_lsb - Self::EXP_FLOOR;
        if shift < 0 {
            return;
        }
        let w_idx = (shift as usize) >> 6;
        let b_off = (shift as usize) & 63;
        if w_idx >= 14 {
            return;
        }
        let mut term = [0u64; 14];
        term[w_idx] = sig << b_off;
        if b_off > 0 && w_idx + 1 < 14 {
            term[w_idx + 1] = sig >> (64 - b_off);
        }
        if neg {
            let mut borrow = 0u64;
            for i in 0..14 {
                let (d1, b1) = self.words[i].overflowing_sub(term[i]);
                let (d2, b2) = d1.overflowing_sub(borrow);
                self.words[i] = d2;
                borrow = (b1 as u64) + (b2 as u64);
            }
        } else {
            let mut carry = 0u64;
            for i in 0..14 {
                let (s1, c1) = self.words[i].overflowing_add(term[i]);
                let (s2, c2) = s1.overflowing_add(carry);
                self.words[i] = s2;
                carry = (c1 as u64) + (c2 as u64);
            }
        }
    }

    /// Round the exact signed rational value in `self` once to an IEEE-754 `(e_bits, m_bits)` bit pattern
    /// (`(8, 23)` for `FP32`, `(8, 7)` for `BF16`, `(5, 10)` for `FP16`) using round-to-nearest-even (`RNE`).
    ///
    /// Used by: `cpu_dyadic_rational_rne_gemm`.
    /// Calls: `u64::overflowing_add` and `u64::leading_zeros`.
    #[inline]
    fn to_ieee_bits_rne(&self, e_bits: u32, m_bits: u32) -> u32 {
        let sign = ((self.words[13] >> 63) & 1) as u32;
        let mut mag = self.words;
        if sign != 0 {
            let mut carry = 1u64;
            for w in &mut mag {
                let (inv, c) = (!*w).overflowing_add(carry);
                *w = inv;
                carry = c as u64;
            }
        }
        let mut top_w = None;
        for i in (0..14).rev() {
            if mag[i] != 0 {
                top_w = Some(i);
                break;
            }
        }
        let Some(hi_idx) = top_w else {
            return 0u32;
        };
        let msb = (hi_idx * 64) + (63 - (mag[hi_idx].leading_zeros() as usize));
        let unbiased_exp = (msb as i32) + Self::EXP_FLOOR;
        let bias = (1i32 << (e_bits - 1)) - 1;
        let e_min = 1 - bias;
        let sign_shift = e_bits + m_bits;

        let lsb_pos: usize = if unbiased_exp >= e_min {
            msb - (m_bits as usize)
        } else {
            ((e_min - (m_bits as i32)) - Self::EXP_FLOOR) as usize
        };

        let get_bit = |pos: usize| -> bool {
            let wi = pos >> 6;
             wi < 14 && ((mag[wi] >> (pos & 63)) & 1) != 0
        };
        let mut q_int = 0u32;
        for b in 0..=(m_bits as usize) {
            if get_bit(lsb_pos + b) {
                q_int |= 1u32 << b;
            }
        }
        let half_pos = lsb_pos - 1;
        let half_bit = get_bit(half_pos);
        let mut sticky = false;
        let hw = half_pos >> 6;
        let hb = half_pos & 63;
        if hb > 0 && (mag[hw] & ((1u64 << hb) - 1)) != 0 {
            sticky = true;
        } else {
            for w in mag.iter().take(hw) {
                if *w != 0 {
                    sticky = true;
                    break;
                }
            }
        }

        let round_up = half_bit && (sticky || ((q_int & 1) != 0));
        let q_rnd = q_int + (round_up as u32);
        if unbiased_exp >= e_min {
            let mut biased_e = unbiased_exp + bias;
            let mut sig = q_rnd;
            if sig >= (1u32 << (m_bits + 1)) {
                sig >>= 1;
                biased_e += 1;
            }
            let max_exp_field = (1i32 << e_bits) - 1;
            if biased_e >= max_exp_field {
                (sign << sign_shift) | ((max_exp_field as u32) << m_bits)
            } else {
                (sign << sign_shift) | ((biased_e as u32) << m_bits) | (sig & ((1u32 << m_bits) - 1))
            }
        } else if q_rnd >= (1u32 << m_bits) {
            (sign << sign_shift) | (1u32 << m_bits)
        } else if q_rnd == 0 {
            sign << sign_shift
        } else {
            (sign << sign_shift) | q_rnd
        }
    }
}

/// Evaluate exact associative dyadic rational general matrix multiplication
/// `Y[col_n, rg] = RNE( sum_{kg=0..k-1} W[rg, kg] * X[col_n, kg] + bias[rg] )`
/// using an `896`-bit Kulisch fixed-point superaccumulator (`0` intermediate rounding across `K`),
/// returning raw IEEE-754 output bit patterns (`u32`: `16`-bit for `BF16`/`FP16`, `32`-bit for `FP32`)
/// in `[N, M]` column-batch layout `out[col_n * m + rg]`.
///
/// Used by: `engine/tests/cdna_wave64_semantic_audit.rs`, Vulkan shader parity tests in
/// `crate::backends::vulkan::pipelines`, and unit tests.
/// Calls: `Kulisch896::zero`, `decode_float_elem_f64`, `decode_int_fp4_elem_f32`,
/// `Kulisch896::add_exact_f64`, and `Kulisch896::to_ieee_bits_rne`.
#[allow(clippy::too_many_arguments)]
pub fn cpu_dyadic_rational_rne_gemm(
    w_bytes: &[u8],
    x_bytes: &[u8],
    bias_bytes: Option<&[u8]>,
    m: usize,
    n: usize,
    k: usize,
    w_dtype: u8,
    x_dtype: u8,
    bias_dtype: u8,
    out_dtype: u8,
) -> Vec<u32> {
    let (e_bits, m_bits) = match out_dtype {
        BITLOCK_DTYPE_BF16 => (8u32, 7u32),
        BITLOCK_DTYPE_F16 => (5u32, 10u32),
        _ => (8u32, 23u32),
    };
    let mut out = vec![0u32; m * n];
    for col_n in 0..n {
        for rg in 0..m {
            let mut acc = Kulisch896::zero();
            for kg in 0..k {
                let w_val = if matches!(
                    w_dtype,
                    BITLOCK_DTYPE_AUTO
                        | BITLOCK_DTYPE_F8_E5M2
                        | BITLOCK_DTYPE_F8_E4M3
                        | BITLOCK_DTYPE_BF16
                        | BITLOCK_DTYPE_F16
                        | BITLOCK_DTYPE_F32
                        | BITLOCK_DTYPE_F64
                ) {
                    decode_float_elem_f64(w_bytes, rg * k + kg, w_dtype)
                } else {
                    decode_int_fp4_elem_f32(w_bytes, rg * k + kg, w_dtype) as f64
                };
                let x_val = decode_float_elem_f64(x_bytes, col_n * k + kg, x_dtype);
                acc.add_exact_f64(w_val * x_val);
            }
            if let Some(bb) = bias_bytes {
                acc.add_exact_f64(decode_float_elem_f64(bb, rg, bias_dtype));
            }
            out[col_n * m + rg] = acc.to_ieee_bits_rne(e_bits, m_bits);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp64_reference_oracles_agree_on_dyadic_bf16() {
        // 2x2 BF16 weights `[1.0, -0.5; 2.0, 1.5]` (`0x3F80`, `0xBF00`, `0x4000`, `0x3FC0`)
        let raw_bf16: [u16; 4] = [0x3F80, 0xBF00, 0x4000, 0x3FC0];
        let raw_u32: Vec<u32> = raw_bf16.iter().map(|&b| b as u32).collect();
        let mut w_bytes = Vec::with_capacity(8);
        for &b in &raw_bf16 {
            w_bytes.extend_from_slice(&b.to_le_bytes());
        }
        // X = `[4, -2]^T * 2^-1` = `[2.0, -1.0]^T`
        let x_i8: [i8; 2] = [4, -2];
        let mut x_f32_bytes = Vec::with_capacity(8);
        for &v in &[2.0f32, -1.0f32] {
            x_f32_bytes.extend_from_slice(&v.to_le_bytes());
        }

        let c_ref_f32 = cpu_fp64_reference_gemm(FloatFormat::BF16, &raw_u32, &x_i8, 2, 1, 2, -1);
        let c_any_f64 = cpu_fp64_reference_any_dtype_gemm(
            &w_bytes,
            None,
            None,
            None,
            None,
            &x_f32_bytes,
            1.0,
            1.0,
            2,
            1,
            2,
            BITLOCK_DTYPE_BF16,
            BITLOCK_DTYPE_F32,
            BITLOCK_DTYPE_F32,
            BITLOCK_DTYPE_AUTO,
            BITLOCK_DTYPE_F32,
            0,
            1,
            0,
            false,
            false,
        );
        assert_eq!(c_ref_f32, vec![2.5f32, 2.5f32]);
        assert_eq!(c_any_f64, vec![2.5f64, 2.5f64]);

        // Verify Kulisch `Q -> RNE` superaccumulator survives `200`-octave catastrophic cancellation
        // `(+2^100) * 1.0 + (2^-30) * 1.0 + (-2^100) * 1.0 == 2^-30` where `f64` rounds to `0.0`!
        let w_cancel: [f32; 3] = [2.0f32.powi(100), 2.0f32.powi(-30), -2.0f32.powi(100)];
        let x_ones: [f32; 3] = [1.0, 1.0, 1.0];
        let wb: Vec<u8> = w_cancel.iter().flat_map(|v| v.to_le_bytes()).collect();
        let xb: Vec<u8> = x_ones.iter().flat_map(|v| v.to_le_bytes()).collect();
        let rne_f32 = cpu_dyadic_rational_rne_gemm(
            &wb,
            &xb,
            None,
            1,
            1,
            3,
            BITLOCK_DTYPE_F32,
            BITLOCK_DTYPE_F32,
            BITLOCK_DTYPE_AUTO,
            BITLOCK_DTYPE_F32,
        );
        assert_eq!(rne_f32[0], (2.0f32.powi(-30)).to_bits());
    }
}
