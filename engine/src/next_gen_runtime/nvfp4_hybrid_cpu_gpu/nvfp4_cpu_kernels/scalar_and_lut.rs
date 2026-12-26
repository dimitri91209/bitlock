// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Portable scalar pure-integer NVFP4 row-dot kernels, compile-time `F8_E4M3FN` LUTs,
//! exact `StickyAccI64` / `StickySuperAccI128` block mergers, and ISA dispatch wrappers.
//!
//! Used by: `nvfp4_cpu_kernels/{mod, simd_kernels, tile_projection, exact_bf16_scalar}.rs`.
//! Calls: `super::active_cpu_isa`, `super::simd_kernels`, `super::super::cpu_caps`,
//! `super::super::nvfp4_cpu_math`, `super::super::nvfp4_cpu_quant`.

#[cfg(target_arch = "x86_64")]
use super::simd_kernels::{nvfp4_row_dot_avx2, nvfp4_row_dot_avx512_vnni};
use super::active_cpu_isa;
use super::super::cpu_caps::Nvfp4CpuIsa;
use super::super::nvfp4_cpu_math::{
    decode_e4m3fn_dyadic, f32_bits_to_exact_dyadic, StickyAccI64, StickySuperAccI128,
    E2M1_BIASED_U8,
};
use super::super::nvfp4_cpu_quant::QuantizedActivation;

/// Portable scalar 16-element bias-12 `NVFP4 x INT8` integer dot product.
///
/// Unpacks 8 packed bytes (`low nibble = 2*i`, `high nibble = 2*i + 1`) via `E2M1_BIASED_U8` and
/// adds `neg_bias[g] = -12 * sum4(q)` per 4-element group, returning exact `sum_k (2*w_k) * q_k`.
#[inline]
pub fn block16_biased_dot_scalar(
    packed_w: &[u8; 8],
    q_act: &[i8; 16],
    neg_bias: &[i32; 4],
) -> i32 {
    let mut sum = 0i32;
    for g in 0..4 {
        let mut dot4 = neg_bias[g];
        let byte0 = packed_w[g * 2];
        let byte1 = packed_w[g * 2 + 1];
        let w = [
            E2M1_BIASED_U8[(byte0 & 0x0F) as usize] as i32,
            E2M1_BIASED_U8[((byte0 >> 4) & 0x0F) as usize] as i32,
            E2M1_BIASED_U8[(byte1 & 0x0F) as usize] as i32,
            E2M1_BIASED_U8[((byte1 >> 4) & 0x0F) as usize] as i32,
        ];
        for j in 0..4 {
            dot4 += w[j] * (q_act[g * 4 + j] as i32);
        }
        sum += dot4;
    }
    sum
}

/// Fold one 16-element exact integer dot result with its `F8_E4M3FN` weight scale and exact
/// power-of-two activation scale into `StickyAccI64` (`-1` shift undoes `E2M1` doubling).
#[inline]
pub(super) fn merge_block16_into_sticky_i64(
    acc: &mut StickyAccI64,
    raw_doubled_dot: i32,
    scale_e4m3: u8,
    act_exp2: i32,
) {
    if raw_doubled_dot == 0 {
        return;
    }
    let (scale_neg, scale_mant, scale_exp2) = decode_e4m3fn_dyadic(scale_e4m3);
    if scale_mant == 0 {
        return;
    }
    let mag = (raw_doubled_dot as i64) * (scale_mant as i64);
    let signed = if scale_neg { -mag } else { mag };
    // Exact exponent: (scale_exp2 - 1) undoes doubled E2M1 integer LUT; + act_exp2 applies 2^exp.
    acc.merge_term(signed, (scale_exp2 as i32) - 1 + act_exp2);
}

/// Fold one 16-element exact integer dot result into isolated `StickySuperAccI128` (`FP32` path).
#[inline]
fn merge_block16_into_sticky_i128(
    acc: &mut StickySuperAccI128,
    raw_doubled_dot: i32,
    scale_e4m3: u8,
    act_exp2: i32,
) {
    if raw_doubled_dot == 0 {
        return;
    }
    let (scale_neg, scale_mant, scale_exp2) = decode_e4m3fn_dyadic(scale_e4m3);
    if scale_mant == 0 {
        return;
    }
    let is_neg = (raw_doubled_dot < 0) ^ scale_neg;
    let mag = (raw_doubled_dot.unsigned_abs() as u128) * (scale_mant as u128);
    acc.merge_term(is_neg, mag, (scale_exp2 as i32) - 1 + act_exp2);
}

/// Scalar row dot product returning exact canonical `StickyAccI64` (before `weight_scale_2`).
pub fn nvfp4_row_dot_scalar(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
) -> StickyAccI64 {
    let n_blocks = act.exp2_scale.len();
    debug_assert_eq!(packed_w_row.len(), n_blocks * 8);
    debug_assert_eq!(scales_e4m3_row.len(), n_blocks);
    let mut acc = StickyAccI64::ZERO;
    for b in 0..n_blocks {
        let wp: &[u8; 8] = packed_w_row[b * 8..(b + 1) * 8]
            .try_into()
            .expect("8 packed bytes per NVFP4 block");
        let qp: &[i8; 16] = act.q_i8[b * 16..(b + 1) * 16]
            .try_into()
            .expect("16 quantized activations per NVFP4 block");
        let nbp: &[i32; 4] = act.neg_bias[b * 4..(b + 1) * 4]
            .try_into()
            .expect("4 bias terms per NVFP4 block");
        let raw_dot = block16_biased_dot_scalar(wp, qp, nbp);
        merge_block16_into_sticky_i64(&mut acc, raw_dot, scales_e4m3_row[b], act.exp2_scale[b]);
    }
    acc
}

/// Exact compile-time `F8_E4M3FN` signed mantissa LUT (`0x00`/`0x80`/`0x7F`/`0xFF` -> `0`).
const E4M3_SIGNED_MANT_LUT: [i64; 256] = {
    let mut lut = [0i64; 256];
    let mut b = 0usize;
    while b < 256 {
        let (neg, mant, _exp2) = decode_e4m3fn_dyadic(b as u8);
        let m = mant as i64;
        lut[b] = if neg { -m } else { m };
        b += 1;
    }
    lut
};

/// Exact compile-time `F8_E4M3FN` dyadic exponent LUT (`exp2 - 1` undoing doubled `E2M1`).
const E4M3_EXP2_MINUS1_LUT: [i32; 256] = {
    let mut lut = [0i32; 256];
    let mut b = 0usize;
    while b < 256 {
        let (_neg, _mant, exp2) = decode_e4m3fn_dyadic(b as u8);
        lut[b] = (exp2 as i32) - 1;
        b += 1;
    }
    lut
};

/// Exact deferred-canonicalization `StickyAccI64` block fold shared by `AVX2` and `AVX-512 VNNI`
/// (`Core Rules 2 & 14`: `|acc| < 2^60`, `|diff| <= 38`, zero intermediate truncation).
#[inline(always)]
pub(super) fn fold_block_fast_i64(
    raw_dot: i32,
    scale_e4m3: u8,
    act_exp2: i32,
    fast_sum: &mut i64,
    fast_exp: &mut i32,
    fast_init: &mut bool,
    slow_active: &mut bool,
    slow_acc: &mut StickyAccI64,
) {
    const FAST_ACC_LIMIT: u64 = 1u64 << 60;
    if raw_dot == 0 {
        return;
    }
    let s_idx = scale_e4m3 as usize;
    let sm = E4M3_SIGNED_MANT_LUT[s_idx];
    if sm == 0 {
        return;
    }
    let signed = (raw_dot as i64) * sm;
    let te = E4M3_EXP2_MINUS1_LUT[s_idx] + act_exp2;
    if !*slow_active {
        if !*fast_init {
            *fast_sum = signed;
            *fast_exp = te;
            *fast_init = true;
            return;
        }
        let diff = (te as i64) - (*fast_exp as i64);
        if diff == 0 {
            if let Some(next) = fast_sum.checked_add(signed) {
                if next.unsigned_abs() < FAST_ACC_LIMIT {
                    *fast_sum = next;
                    return;
                }
            }
        } else if diff > 0 && diff <= 38 {
            let shifted = signed << (diff as u32);
            if let Some(next) = fast_sum.checked_add(shifted) {
                if next.unsigned_abs() < FAST_ACC_LIMIT {
                    *fast_sum = next;
                    return;
                }
            }
        } else if diff < 0 && diff >= -38 {
            if *fast_sum == 0 {
                *fast_sum = signed;
                *fast_exp = te;
                return;
            }
            let lsh = (-diff) as u32;
            let msb = 63 - fast_sum.unsigned_abs().leading_zeros();
            if msb + lsh < 60 {
                if let Some(next) = (*fast_sum << lsh).checked_add(signed) {
                    if next.unsigned_abs() < FAST_ACC_LIMIT {
                        *fast_sum = next;
                        *fast_exp = te;
                        return;
                    }
                }
            }
        }
        *slow_acc = StickyAccI64::from_i64(*fast_sum, *fast_exp);
        *slow_active = true;
    }
    *slow_acc = slow_acc.merge(StickyAccI64::from_i64(signed, te));
}

/// Dispatch NVFP4 row dot for an explicit `Nvfp4CpuIsa` tier (pure-integer, bit-exact across tiers).
#[inline]
pub fn nvfp4_row_dot_for_isa(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
    isa: Nvfp4CpuIsa,
) -> StickyAccI64 {
    #[cfg(target_arch = "x86_64")]
    {
        if act.exp2_scale.len() >= 8
            && isa == Nvfp4CpuIsa::Avx512Vnni
            && std::is_x86_feature_detected!("avx512f")
            && std::is_x86_feature_detected!("avx512bw")
            && std::is_x86_feature_detected!("avx512vbmi")
            && std::is_x86_feature_detected!("avx512vnni")
        {
            // SAFETY: runtime-verified `avx512f+bw+vbmi+vnni` support above.
            return unsafe { nvfp4_row_dot_avx512_vnni(packed_w_row, scales_e4m3_row, act) };
        }
        if act.exp2_scale.len() >= 2
            && matches!(isa, Nvfp4CpuIsa::Avx2 | Nvfp4CpuIsa::Avx512Vnni)
            && std::is_x86_feature_detected!("avx2")
        {
            // SAFETY: runtime-verified `avx2` support above.
            return unsafe { nvfp4_row_dot_avx2(packed_w_row, scales_e4m3_row, act) };
        }
    }
    let _ = isa;
    nvfp4_row_dot_scalar(packed_w_row, scales_e4m3_row, act)
}

/// Dispatch NVFP4 row dot using runtime-detected `Nvfp4CpuCaps`.
#[inline]
pub fn nvfp4_row_dot_dispatch(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
) -> StickyAccI64 {
    nvfp4_row_dot_for_isa(packed_w_row, scales_e4m3_row, act, active_cpu_isa())
}

/// Exact row dot using isolated 126-bit `StickySuperAccI128` for `FP32`-output paths.
pub fn nvfp4_row_dot_fp32_exact(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
) -> StickySuperAccI128 {
    let n_blocks = act.exp2_scale.len();
    debug_assert_eq!(packed_w_row.len(), n_blocks * 8);
    debug_assert_eq!(scales_e4m3_row.len(), n_blocks);
    let mut acc = StickySuperAccI128::ZERO;
    for b in 0..n_blocks {
        let wp: &[u8; 8] = packed_w_row[b * 8..(b + 1) * 8]
            .try_into()
            .expect("8 packed bytes per NVFP4 block");
        let qp: &[i8; 16] = act.q_i8[b * 16..(b + 1) * 16]
            .try_into()
            .expect("16 quantized activations per NVFP4 block");
        let nbp: &[i32; 4] = act.neg_bias[b * 4..(b + 1) * 4]
            .try_into()
            .expect("4 bias terms per NVFP4 block");
        let raw_dot = block16_biased_dot_scalar(wp, qp, nbp);
        merge_block16_into_sticky_i128(&mut acc, raw_dot, scales_e4m3_row[b], act.exp2_scale[b]);
    }
    acc
}

/// Apply exact `FP32` global scale (`weight_scale_2`) bits to `StickyAccI64`.
#[inline]
pub fn apply_f32_scale_sticky_i64(acc: StickyAccI64, scale_f32_bits: u32) -> StickyAccI64 {
    match f32_bits_to_exact_dyadic(scale_f32_bits) {
        Some((neg, exp2, sig)) => acc.apply_dyadic_scale(neg, sig, exp2),
        None => StickyAccI64::ZERO,
    }
}
