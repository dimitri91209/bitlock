// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact pure-integer block-16 activation quantizer for NVFP4 CPU expert kernels.
//!
//! Replaces the reference `127.0f / amax` float quantizer in `nvfp4_modelopt_{avx2,avx512}.cpp`
//! with exact power-of-two exponent alignment and integer round-to-nearest-even (`RNE`):
//! - Zero float division, zero float scale rounding (`scale_x[b] = 2^exp2_scale[b]` exactly!).
//! - Produces `q_i8` in `[-127, 127]`, exact `exp2_scale: i32`, and
//!   `neg_bias[g] = -12 * (q[4*g] + q[4*g+1] + q[4*g+2] + q[4*g+3])` for bias-12 `E2M1` dots.
//! - OS-agnostic pure Rust `std`, identical across x86_64, aarch64, Linux, Windows, macOS.
//!
//! Used by: `nvfp4_cpu_kernels`, hybrid CPU/GPU parity tests.
//! Calls: `super::nvfp4_cpu_math::{bf16_to_exact_dyadic, f32_bits_to_exact_dyadic, E2M1_BIAS}`.

use super::nvfp4_cpu_math::{bf16_to_exact_dyadic, f32_bits_to_exact_dyadic, E2M1_BIAS};

/// Elements per NVFP4 quantization / scale block (`16`).
pub const NVFP4_BLOCK_ELEMS: usize = 16;

/// Quantized `INT8` activation vector with exact power-of-two per-block scales and bias-12 sums.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct QuantizedActivation {
    /// Quantized signed activations (`len == k_cols`), each in `[-127, 127]`.
    pub q_i8: Vec<i8>,
    /// Exact power-of-two exponent per 16-element block (`len == k_cols / 16`).
    /// Real dequantized activation is `q_i8[16*b + i] * 2^exp2_scale[b]`.
    pub exp2_scale: Vec<i32>,
    /// Precomputed `-12 * sum4(q_i8)` per 4-element group (`len == k_cols / 4`).
    pub neg_bias: Vec<i32>,
}

/// Shift unsigned magnitude right by `shift` bits using exact integer `RNE` (ties-to-even).
#[inline]
const fn shr_rne_u64(mag: u64, shift: u32) -> u64 {
    if shift == 0 || mag == 0 {
        return mag;
    }
    if shift >= 64 {
        return 0;
    }
    let q = mag >> shift;
    let rem = mag & ((1u64 << shift) - 1);
    let half = 1u64 << (shift - 1);
    if rem > half || (rem == half && (q & 1) == 1) {
        q + 1
    } else {
        q
    }
}

/// Core exact dyadic block-16 quantizer shared by `BF16` and `FP32` inputs (`Core Rule 2`).
///
/// Selects `scale_exp2 = max_msb_exp - 6` so the largest element aligns into `[64, 128)`, rounds
/// every element with exact integer `RNE`, clamps to `[-127, 127]`, and computes the 4 bias-12
/// group corrections. Zero floating-point operations.
fn quantize_dyadic_block16(
    elems: [Option<(bool, i32, u32)>; NVFP4_BLOCK_ELEMS],
    q_out: &mut [i8; NVFP4_BLOCK_ELEMS],
    neg_bias_out: &mut [i32; 4],
) -> i32 {
    let mut has_nonzero = false;
    let mut max_msb_exp = i32::MIN;

    for e in &elems {
        if let Some((_neg, exp2, sig)) = *e {
            if sig != 0 {
                let msb = 31 - (sig.leading_zeros() as i32);
                let elem_msb_exp = exp2 + msb;
                if !has_nonzero || elem_msb_exp > max_msb_exp {
                    has_nonzero = true;
                    max_msb_exp = elem_msb_exp;
                }
            }
        }
    }

    if !has_nonzero {
        *q_out = [0i8; NVFP4_BLOCK_ELEMS];
        *neg_bias_out = [0i32; 4];
        return 0;
    }

    let scale_exp2 = max_msb_exp - 6;
    for (i, e) in elems.iter().enumerate() {
        let q = match *e {
            Some((neg, exp2, sig)) if sig != 0 => {
                let shift = scale_exp2 - exp2;
                let mag = if shift <= 0 {
                    let lsh = (-shift) as u32;
                    if lsh >= 8 {
                        127u64
                    } else {
                        ((sig as u64) << lsh).min(127)
                    }
                } else {
                    shr_rne_u64(sig as u64, shift as u32).min(127)
                };
                if neg {
                    -(mag as i8)
                } else {
                    mag as i8
                }
            }
            _ => 0i8,
        };
        q_out[i] = q;
    }

    for g in 0..4 {
        let base = g * 4;
        let sum4 = (q_out[base] as i32)
            + (q_out[base + 1] as i32)
            + (q_out[base + 2] as i32)
            + (q_out[base + 3] as i32);
        neg_bias_out[g] = -E2M1_BIAS * sum4;
    }

    scale_exp2
}

/// Quantize one 16-element `BF16` block with exact power-of-two scale and integer `RNE`.
#[inline]
pub fn quantize_act_bf16_block16(
    src: &[u16; NVFP4_BLOCK_ELEMS],
    q_out: &mut [i8; NVFP4_BLOCK_ELEMS],
    neg_bias_out: &mut [i32; 4],
) -> i32 {
    let mut elems = [None; NVFP4_BLOCK_ELEMS];
    for i in 0..NVFP4_BLOCK_ELEMS {
        elems[i] = bf16_to_exact_dyadic(src[i]);
    }
    quantize_dyadic_block16(elems, q_out, neg_bias_out)
}

/// Quantize one 16-element `FP32` bit block with exact power-of-two scale and integer `RNE`.
#[inline]
pub fn quantize_act_f32_block16(
    src_bits: &[u32; NVFP4_BLOCK_ELEMS],
    q_out: &mut [i8; NVFP4_BLOCK_ELEMS],
    neg_bias_out: &mut [i32; 4],
) -> i32 {
    let mut elems = [None; NVFP4_BLOCK_ELEMS];
    for i in 0..NVFP4_BLOCK_ELEMS {
        elems[i] = f32_bits_to_exact_dyadic(src_bits[i]);
    }
    quantize_dyadic_block16(elems, q_out, neg_bias_out)
}

/// Quantize a full `BF16` activation row of length `k_cols` (must be a multiple of `16`).
pub fn quantize_act_bf16_row(src_bf16: &[u16]) -> Result<QuantizedActivation, String> {
    if src_bf16.len() % NVFP4_BLOCK_ELEMS != 0 {
        return Err(format!(
            "quantize_act_bf16_row: length {} is not a multiple of {}",
            src_bf16.len(),
            NVFP4_BLOCK_ELEMS
        ));
    }
    let n_blocks = src_bf16.len() / NVFP4_BLOCK_ELEMS;
    let mut q_i8 = vec![0i8; src_bf16.len()];
    let mut exp2_scale = vec![0i32; n_blocks];
    let mut neg_bias = vec![0i32; n_blocks * 4];

    for b in 0..n_blocks {
        let src_blk: &[u16; NVFP4_BLOCK_ELEMS] = src_bf16[b * 16..(b + 1) * 16]
            .try_into()
            .expect("exact 16-element BF16 block");
        let q_blk: &mut [i8; NVFP4_BLOCK_ELEMS] = (&mut q_i8[b * 16..(b + 1) * 16])
            .try_into()
            .expect("exact 16-element i8 block");
        let nb_blk: &mut [i32; 4] = (&mut neg_bias[b * 4..(b + 1) * 4])
            .try_into()
            .expect("exact 4-element neg_bias block");
        exp2_scale[b] = quantize_act_bf16_block16(src_blk, q_blk, nb_blk);
    }

    Ok(QuantizedActivation {
        q_i8,
        exp2_scale,
        neg_bias,
    })
}

/// Quantize a full `FP32`-bit activation row of length `k_cols` (must be a multiple of `16`).
pub fn quantize_act_f32_row(src_f32_bits: &[u32]) -> Result<QuantizedActivation, String> {
    if src_f32_bits.len() % NVFP4_BLOCK_ELEMS != 0 {
        return Err(format!(
            "quantize_act_f32_row: length {} is not a multiple of {}",
            src_f32_bits.len(),
            NVFP4_BLOCK_ELEMS
        ));
    }
    let n_blocks = src_f32_bits.len() / NVFP4_BLOCK_ELEMS;
    let mut q_i8 = vec![0i8; src_f32_bits.len()];
    let mut exp2_scale = vec![0i32; n_blocks];
    let mut neg_bias = vec![0i32; n_blocks * 4];

    for b in 0..n_blocks {
        let src_blk: &[u32; NVFP4_BLOCK_ELEMS] = src_f32_bits[b * 16..(b + 1) * 16]
            .try_into()
            .expect("exact 16-element FP32 block");
        let q_blk: &mut [i8; NVFP4_BLOCK_ELEMS] = (&mut q_i8[b * 16..(b + 1) * 16])
            .try_into()
            .expect("exact 16-element i8 block");
        let nb_blk: &mut [i32; 4] = (&mut neg_bias[b * 4..(b + 1) * 4])
            .try_into()
            .expect("exact 4-element neg_bias block");
        exp2_scale[b] = quantize_act_f32_block16(src_blk, q_blk, nb_blk);
    }

    Ok(QuantizedActivation {
        q_i8,
        exp2_scale,
        neg_bias,
    })
}

/// Elements per GPU-matching exact `BF16` slicing block (`64` = `4` NVFP4 scale groups).
pub const NVFP4_SLICE_BLOCK_ELEMS: usize = 64;

/// Sentinel exponent matching `gpu_vulkan/next_gen/nvfp4/include/nvfp4_inline_and_draft_helpers.glsl`.
pub const NVFP4_NEG_INF_EXP: i32 = -1_000_000;

/// Compute the signed exponent contribution for a finite normal `BF16` element, bumping by `+1`
/// when positive `mant7 == 0x7F` so `(sv + 128) >> 8` never overflows signed `i8` (`+127`).
///
/// Exact Rust counterpart to `nvfp4_bf16_slice_exp` in `nvfp4_inline_and_draft_helpers.glsl`.
#[inline]
pub const fn nvfp4_bf16_slice_exp(raw16: u16) -> i32 {
    let exp_field = (raw16 >> 7) & 0xFF;
    if exp_field == 0 || exp_field == 0xFF {
        return NVFP4_NEG_INF_EXP;
    }
    let bump = if (raw16 >> 15) == 0 && (raw16 & 0x7F) == 0x7F {
        1
    } else {
        0
    };
    (exp_field as i32) + bump
}

/// Slice one raw `BF16` value into exact `(b0_hi, b0_lo, b1_hi, b1_lo, is_b1, is_cold)` bytes
/// relative to `block_max_exp`.
///
/// Exact bit-for-bit Rust counterpart to `nvfp4_slice_bf16_b0_b1` in
/// `gpu_vulkan/next_gen/nvfp4/include/nvfp4_inline_and_draft_helpers.glsl`.
#[inline]
pub const fn nvfp4_slice_bf16_b0_b1(
    raw16: u16,
    block_max_exp: i32,
) -> (i8, i8, i8, i8, bool, bool) {
    let exp_field = (raw16 >> 7) & 0xFF;
    let mant7 = raw16 & 0x7F;
    if exp_field == 0xFF {
        return (0, 0, 0, 0, false, true);
    }
    if exp_field == 0 {
        return (0, 0, 0, 0, false, mant7 != 0);
    }
    let sign = (raw16 >> 15) & 1;
    let exp_delta = block_max_exp - (exp_field as i32);
    if exp_delta >= 16 || (exp_delta == 8 && sign == 0 && mant7 == 0x7F) {
        return (0, 0, 0, 0, false, true);
    }
    let mant8 = (0x80u16 | mant7) as i32;
    let sm = -(sign as i32);
    if exp_delta < 8 {
        let mag = mant8 << (7 - exp_delta);
        let sv = (mag ^ sm) - sm;
        let bh = (sv + 128) >> 8;
        let bl = sv - (bh << 8);
        (bh as i8, bl as i8, 0, 0, false, false)
    } else {
        let mag = mant8 << (15 - exp_delta);
        let sv = (mag ^ sm) - sm;
        let bh = (sv + 128) >> 8;
        let bl = sv - (bh << 8);
        (0, 0, bh as i8, bl as i8, true, false)
    }
}

/// Lossless exact `BF16` block-64 sliced activation matching `moe_nvfp4_gemv_3d_exact_n1_sdot.comp`
/// bit-for-bit (`0` rounding loss on CPU cold MoE, identical integer math to GPU hot MoE).
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Bf16SlicedActivation {
    pub k_cols: usize,
    pub n_blocks64: usize,
    pub b0_hi: Vec<i8>,
    pub b0_lo: Vec<i8>,
    pub b1_hi: Vec<i8>,
    pub b1_lo: Vec<i8>,
    /// Precomputed `-12 * sum4(...)` bias-12 group corrections (scalar 4-element quads).
    pub b0_hi_nb: Vec<i32>,
    pub b0_lo_nb: Vec<i32>,
    pub b1_hi_nb: Vec<i32>,
    pub b1_lo_nb: Vec<i32>,
    /// Precomputed `-12 * sum8(...)` lane biases matching AVX-512 `dpbusd` 8-element lanes.
    pub b0_hi_nb16: Vec<i32>,
    pub b0_lo_nb16: Vec<i32>,
    pub b1_hi_nb16: Vec<i32>,
    pub b1_lo_nb16: Vec<i32>,
    pub block_act_exp: Vec<i32>,
    pub block_has_b1: Vec<bool>,
    pub block_all_zero_norm: Vec<bool>,
    /// Sparse per-block `(elem_in_blk64, raw_bf16)` entries for cold residuals, subnormals, Inf/NaN.
    pub block_cold: Vec<Vec<(u8, u16)>>,
    pub has_any_b1: bool,
    pub has_any_cold: bool,
    /// Pre-interleaved `[chunk8][even64 | odd64]` bytes for zero-repack 8-row AVX-512 VNNI.
    pub b0_hi_eo: Vec<i8>,
    pub b0_lo_eo: Vec<i8>,
    pub b1_hi_eo: Vec<i8>,
    pub b1_lo_eo: Vec<i8>,
    /// Minimum `block_act_exp` when `max - min <= 12` and `!has_any_b1 && !has_any_cold`
    /// (provably overflow-free `i64` exponent-window fast path).
    pub fast_base_act_exp: Option<i32>,
    /// Per-16-element-group shift `block_act_exp[g / 4] - fast_base_act_exp` in `[0, 12]`.
    pub fast_act_shift_i64: Vec<i64>,
}

#[inline]
fn fill_neg_bias_and_eo(
    src: &[i8],
    nb_out: &mut [i32],
    nb16_out: &mut [i32],
    eo_out: &mut [i8],
) {
    let n_quads = src.len() / 4;
    for q in 0..n_quads {
        let base = q * 4;
        let s = (src[base] as i32)
            + (src[base + 1] as i32)
            + (src[base + 2] as i32)
            + (src[base + 3] as i32);
        nb_out[q] = -E2M1_BIAS * s;
    }
    let n_blocks16 = src.len() / 16;
    let chunks8 = n_blocks16 / 8;
    for c in 0..chunks8 {
        let b0 = c * 8;
        let dst_even = c * 128;
        let dst_odd = dst_even + 64;
        for blk_in in 0..8 {
            let b = b0 + blk_in;
            let s_base = b * 16;
            let d_base = blk_in * 8;
            for p in 0..8 {
                eo_out[dst_even + d_base + p] = src[s_base + p * 2];
                eo_out[dst_odd + d_base + p] = src[s_base + p * 2 + 1];
            }
            let nbp = &nb_out[b * 4..(b + 1) * 4];
            nb16_out[c * 16 + blk_in * 2] = nbp[0] + nbp[1];
            nb16_out[c * 16 + blk_in * 2 + 1] = nbp[2] + nbp[3];
        }
    }
}

/// Slice a `BF16` activation row into an existing [`Bf16SlicedActivation`] buffer (`0` loss).
pub fn slice_act_bf16_row_into(
    src_bf16: &[u16],
    dst: &mut Bf16SlicedActivation,
) -> Result<(), String> {
    if src_bf16.len() % NVFP4_SLICE_BLOCK_ELEMS != 0 {
        return Err(format!(
            "slice_act_bf16_row_into: length {} is not a multiple of {}",
            src_bf16.len(),
            NVFP4_SLICE_BLOCK_ELEMS
        ));
    }
    let k = src_bf16.len();
    let n_blk = k / NVFP4_SLICE_BLOCK_ELEMS;
    let n_quads = k / 4;
    let n_blk16 = k / 16;
    let eo_len = (n_blk16 / 8) * 128;
    let nb16_len = (n_blk16 / 8) * 16;

    dst.k_cols = k;
    dst.n_blocks64 = n_blk;
    dst.b0_hi.resize(k, 0);
    dst.b0_lo.resize(k, 0);
    dst.b1_hi.resize(k, 0);
    dst.b1_lo.resize(k, 0);
    dst.b0_hi_nb.resize(n_quads, 0);
    dst.b0_lo_nb.resize(n_quads, 0);
    dst.b1_hi_nb.resize(n_quads, 0);
    dst.b1_lo_nb.resize(n_quads, 0);
    dst.b0_hi_nb16.resize(nb16_len, 0);
    dst.b0_lo_nb16.resize(nb16_len, 0);
    dst.b1_hi_nb16.resize(nb16_len, 0);
    dst.b1_lo_nb16.resize(nb16_len, 0);
    dst.block_act_exp.resize(n_blk, 0);
    dst.block_has_b1.resize(n_blk, false);
    dst.block_all_zero_norm.resize(n_blk, false);
    dst.block_cold.resize_with(n_blk, Vec::new);
    dst.b0_hi_eo.resize(eo_len, 0);
    dst.b0_lo_eo.resize(eo_len, 0);
    dst.b1_hi_eo.resize(eo_len, 0);
    dst.b1_lo_eo.resize(eo_len, 0);
    dst.fast_act_shift_i64.resize(n_blk16, 0);

    dst.has_any_b1 = false;
    dst.has_any_cold = false;
    let mut min_act_exp = i32::MAX;
    let mut max_act_exp = i32::MIN;
    let mut any_norm_blk = false;

    for blk in 0..n_blk {
        let base = blk * NVFP4_SLICE_BLOCK_ELEMS;
        let mut max_exp = NVFP4_NEG_INF_EXP;
        for &raw16 in &src_bf16[base..base + NVFP4_SLICE_BLOCK_ELEMS] {
            let e = nvfp4_bf16_slice_exp(raw16);
            if e > max_exp {
                max_exp = e;
            }
        }
        let all_zero_norm = max_exp == NVFP4_NEG_INF_EXP;
        let act_exp = if all_zero_norm { 0 } else { max_exp };
        dst.block_all_zero_norm[blk] = all_zero_norm;
        dst.block_act_exp[blk] = act_exp;
        if !all_zero_norm {
            any_norm_blk = true;
            if act_exp < min_act_exp {
                min_act_exp = act_exp;
            }
            if act_exp > max_act_exp {
                max_act_exp = act_exp;
            }
        }

        let cold_vec = &mut dst.block_cold[blk];
        cold_vec.clear();
        let mut has_b1 = false;
        for i in 0..NVFP4_SLICE_BLOCK_ELEMS {
            let raw16 = src_bf16[base + i];
            let (b0h, b0l, b1h, b1l, is_b1, is_cold) = nvfp4_slice_bf16_b0_b1(raw16, act_exp);
            dst.b0_hi[base + i] = b0h;
            dst.b0_lo[base + i] = b0l;
            dst.b1_hi[base + i] = b1h;
            dst.b1_lo[base + i] = b1l;
            if is_b1 {
                has_b1 = true;
            }
            if is_cold {
                cold_vec.push((i as u8, raw16));
            }
        }
        dst.block_has_b1[blk] = has_b1;
        if has_b1 {
            dst.has_any_b1 = true;
        }
        if !cold_vec.is_empty() {
            dst.has_any_cold = true;
        }
    }

    fill_neg_bias_and_eo(&dst.b0_hi, &mut dst.b0_hi_nb, &mut dst.b0_hi_nb16, &mut dst.b0_hi_eo);
    fill_neg_bias_and_eo(&dst.b0_lo, &mut dst.b0_lo_nb, &mut dst.b0_lo_nb16, &mut dst.b0_lo_eo);
    if dst.has_any_b1 {
        fill_neg_bias_and_eo(&dst.b1_hi, &mut dst.b1_hi_nb, &mut dst.b1_hi_nb16, &mut dst.b1_hi_eo);
        fill_neg_bias_and_eo(&dst.b1_lo, &mut dst.b1_lo_nb, &mut dst.b1_lo_nb16, &mut dst.b1_lo_eo);
    }

    if !dst.has_any_b1
        && !dst.has_any_cold
        && any_norm_blk
        && max_act_exp - min_act_exp <= 12
    {
        dst.fast_base_act_exp = Some(min_act_exp);
        for g in 0..n_blk16 {
            let blk = g / 4;
            dst.fast_act_shift_i64[g] = if dst.block_all_zero_norm[blk] {
                0
            } else {
                (dst.block_act_exp[blk] - min_act_exp) as i64
            };
        }
    } else {
        dst.fast_base_act_exp = None;
    }

    Ok(())
}

/// Slice a full `BF16` activation row into an exact lossless [`Bf16SlicedActivation`].
pub fn slice_act_bf16_row(src_bf16: &[u16]) -> Result<Bf16SlicedActivation, String> {
    let mut dst = Bf16SlicedActivation::default();
    slice_act_bf16_row_into(src_bf16, &mut dst)?;
    Ok(dst)
}
