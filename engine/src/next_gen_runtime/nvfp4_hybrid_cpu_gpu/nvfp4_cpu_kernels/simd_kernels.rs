// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime-dispatched `x86_64` `AVX-512 VNNI + VBMI` and `AVX2` pure-integer NVFP4
//! row-dot kernels and pre-transposed [`PreparedActAvx512`] activation buffers.
//!
//! Used by: `nvfp4_cpu_kernels/{mod, scalar_and_lut, tile_projection, exact_bf16_avx512}.rs`.
//! Calls: `super::scalar_and_lut`, `super::super::nvfp4_cpu_math`, `super::super::nvfp4_cpu_quant`.

#[cfg(target_arch = "x86_64")]
use super::scalar_and_lut::{
    block16_biased_dot_scalar, fold_block_fast_i64, merge_block16_into_sticky_i64,
};
#[cfg(target_arch = "x86_64")]
use super::super::nvfp4_cpu_math::StickyAccI64;
use super::super::nvfp4_cpu_quant::QuantizedActivation;

/// Compile-time `AVX-512 VBMI` even-byte gather indices (`0, 2, 4, ..., 126`).
#[cfg(target_arch = "x86_64")]
const EVEN_BYTE_IDX_64: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        a[i] = (i * 2) as u8;
        i += 1;
    }
    a
};

/// Compile-time `AVX-512 VBMI` odd-byte gather indices (`1, 3, 5, ..., 127`).
#[cfg(target_arch = "x86_64")]
const ODD_BYTE_IDX_64: [u8; 64] = {
    let mut a = [0u8; 64];
    let mut i = 0usize;
    while i < 64 {
        a[i] = (i * 2 + 1) as u8;
        i += 1;
    }
    a
};

/// Pre-permuted pure-integer activation packet shared across all rows/tiles of one token (`0` floats).
///
/// Stores `[even64 | odd64]` 128-byte super-blocks (`q_eo`), pre-paired `neg_bias` (`nb16`) for
/// branchless `VPDPBUSD`, and an exact overflow-proved `i64` exponent window when `e_span <= 22`
/// (`<= 24` for `n_blocks <= 40`).
#[derive(Clone, Debug)]
pub struct PreparedActAvx512 {
    pub n_blocks: usize,
    pub q_eo: Vec<u8>,
    pub nb16: Vec<i32>,
    pub act_shift_i64: Vec<i64>,
    pub fast_base_exp: Option<i32>,
}

impl PreparedActAvx512 {
    /// Build a reusable pure-integer AVX-512 prepared activation from raw slices (`0` allocs into caller struct).
    pub fn from_raw_slices(q_i8: &[i8], exp2_scale: &[i32], neg_bias: &[i32]) -> Self {
        let n_blocks = exp2_scale.len();
        let chunks8 = n_blocks / 8;
        let mut q_eo = vec![0u8; chunks8 * 128];
        let mut nb16 = vec![0i32; chunks8 * 16];
        let mut act_shift_i64 = vec![0i64; chunks8 * 8];

        let mut min_e = i32::MAX;
        let mut max_e = i32::MIN;
        let mut has_nz = false;
        let mut blk_nz_mask = [0u64; 16]; // handles up to 1024 blocks stack-only
        let use_stack = n_blocks <= 1024;
        let mut heap_nz = if use_stack {
            Vec::new()
        } else {
            vec![false; n_blocks]
        };
        for b in 0..n_blocks {
            let nz = q_i8[b * 16..(b + 1) * 16].iter().any(|&v| v != 0);
            if use_stack {
                if nz {
                    blk_nz_mask[b >> 6] |= 1u64 << (b & 63);
                }
            } else {
                heap_nz[b] = nz;
            }
            if nz {
                has_nz = true;
                let e = exp2_scale[b];
                if e < min_e {
                    min_e = e;
                }
                if e > max_e {
                    max_e = e;
                }
            }
        }
        let max_span = if n_blocks <= 40 {
            24
        } else if n_blocks <= 160 {
            22
        } else if n_blocks <= 640 {
            20
        } else {
            16
        };
        let fast_base_exp = if !has_nz {
            Some(0)
        } else if (max_e as i64) - (min_e as i64) <= max_span as i64 {
            Some(min_e)
        } else {
            None
        };

        for c in 0..chunks8 {
            let b0 = c * 8;
            let dst_base = c * 128;
            for blk in 0..8 {
                let b = b0 + blk;
                let src = &q_i8[b * 16..(b + 1) * 16];
                for j in 0..8 {
                    q_eo[dst_base + blk * 8 + j] = src[j * 2] as u8;
                    q_eo[dst_base + 64 + blk * 8 + j] = src[j * 2 + 1] as u8;
                }
                let nbp = &neg_bias[b * 4..(b + 1) * 4];
                nb16[c * 16 + blk * 2] = nbp[0] + nbp[1];
                nb16[c * 16 + blk * 2 + 1] = nbp[2] + nbp[3];
                if let Some(base_e) = fast_base_exp {
                    let nz = if use_stack {
                        (blk_nz_mask[b >> 6] & (1u64 << (b & 63))) != 0
                    } else {
                        heap_nz[b]
                    };
                    act_shift_i64[b] = if nz {
                        (exp2_scale[b] - base_e) as i64
                    } else {
                        0
                    };
                }
            }
        }

        Self {
            n_blocks,
            q_eo,
            nb16,
            act_shift_i64,
            fast_base_exp,
        }
    }

    /// Build a reusable pure-integer AVX-512 prepared activation from `act`.
    pub fn from_activation(act: &QuantizedActivation) -> Self {
        Self::from_raw_slices(&act.q_i8, &act.exp2_scale, &act.neg_bias)
    }
}

/// Branchless pure-integer AVX-512 decode + accumulate for one packed 8-block (128-element)
/// weight row inside the `i64` exponent window (`0` floats, `0` store-to-load stalls).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
#[inline]
unsafe fn avx512_accum_row_8blk(
    wp: *const u8,
    sp: *const u8,
    lut: std::arch::x86_64::__m512i,
    nib_mask: std::arch::x86_64::__m512i,
    q_even: std::arch::x86_64::__m512i,
    q_odd: std::arch::x86_64::__m512i,
    nb16: std::arch::x86_64::__m512i,
    act_shift8: std::arch::x86_64::__m512i,
    zero: std::arch::x86_64::__m512i,
    c_7f: std::arch::x86_64::__m512i,
    c_80: std::arch::x86_64::__m512i,
    c_07: std::arch::x86_64::__m512i,
    c_08: std::arch::x86_64::__m512i,
    c_01: std::arch::x86_64::__m512i,
    acc: &mut std::arch::x86_64::__m512i,
) {
    use std::arch::x86_64::{
        _mm512_add_epi32, _mm512_add_epi64, _mm512_and_si512, _mm512_cmpeq_epi64_mask,
        _mm512_cmpgt_epi64_mask, _mm512_cvtepu8_epi64, _mm512_dpbusd_epi32, _mm512_loadu_si512,
        _mm512_mask_mov_epi64, _mm512_mask_sub_epi64, _mm512_mul_epi32, _mm512_or_si512,
        _mm512_shuffle_epi8, _mm512_sllv_epi64, _mm512_srli_epi16, _mm512_srli_epi64,
        _mm512_sub_epi64, _mm512_test_epi64_mask, _mm_loadl_epi64, __m128i,
    };

    let raw64 = _mm512_loadu_si512(wp as *const _);
    let lo_nibs = _mm512_and_si512(raw64, nib_mask);
    let hi_nibs = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), nib_mask);
    let c_even = _mm512_shuffle_epi8(lut, lo_nibs);
    let c_odd = _mm512_shuffle_epi8(lut, hi_nibs);
    let dp16 = _mm512_dpbusd_epi32(_mm512_dpbusd_epi32(nb16, c_even, q_even), c_odd, q_odd);
    let dot8 = _mm512_add_epi32(dp16, _mm512_srli_epi64(dp16, 32));

    let s_u64 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(sp as *const __m128i));
    let neg_mask = _mm512_test_epi64_mask(s_u64, c_80);
    let abs7 = _mm512_and_si512(s_u64, c_7f);
    let is_nan = _mm512_cmpeq_epi64_mask(abs7, c_7f);
    let is_sub = _mm512_cmpgt_epi64_mask(c_08, abs7);
    let norm_mant = _mm512_or_si512(_mm512_and_si512(abs7, c_07), c_08);
    let mant_u = _mm512_mask_mov_epi64(_mm512_mask_mov_epi64(norm_mant, is_sub, abs7), is_nan, zero);
    let s_mant = _mm512_mask_sub_epi64(mant_u, neg_mask, zero, mant_u);
    let norm_exp = _mm512_sub_epi64(_mm512_srli_epi64(abs7, 3), c_01);
    let s_exp = _mm512_mask_mov_epi64(norm_exp, is_sub | is_nan, zero);

    let prod = _mm512_mul_epi32(dot8, s_mant);
    let shifted = _mm512_sllv_epi64(prod, _mm512_add_epi64(s_exp, act_shift8));
    *acc = _mm512_add_epi64(*acc, shifted);
}

/// 8-row register-blocked pure-integer `AVX-512 VNNI + VBMI` dot product over `PreparedActAvx512`.
/// Returns 8 bit-exact `StickyAccI64` accumulators (zero floats, zero 64B store-to-load stalls).
///
/// # Safety
/// Caller must ensure `avx512f`, `avx512bw`, `avx512vbmi`, and `avx512vnni` are supported, and
/// `prep.fast_base_exp.is_some()`.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub unsafe fn nvfp4_8row_dot_prepared_avx512_vnni(
    wp0: *const u8,
    w_stride: usize,
    sp0: *const u8,
    s_stride: usize,
    act_q_i8: &[i8],
    act_exp2: &[i32],
    act_neg_bias: &[i32],
    prep: &PreparedActAvx512,
    out8: &mut [StickyAccI64; 8],
) {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm512_broadcast_i32x4, _mm512_loadu_si512, _mm512_reduce_add_epi64,
        _mm512_set1_epi64, _mm512_set1_epi8, _mm512_setzero_si512, _mm_setr_epi8,
    };

    let base_e = prep.fast_base_exp.expect("fast_base_exp required");
    let n_blocks = prep.n_blocks;
    let chunks8 = n_blocks / 8;

    let lut_lo: __m128i = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    );
    let lut: __m512i = _mm512_broadcast_i32x4(lut_lo);
    let nib_mask: __m512i = _mm512_set1_epi8(0x0F);
    let zero: __m512i = _mm512_setzero_si512();
    let c_7f = _mm512_set1_epi64(0x7F);
    let c_80 = _mm512_set1_epi64(0x80);
    let c_07 = _mm512_set1_epi64(0x07);
    let c_08 = _mm512_set1_epi64(0x08);
    let c_01 = _mm512_set1_epi64(0x01);

    let mut acc = [zero; 8];
    let q_eo_ptr = prep.q_eo.as_ptr();
    let nb_ptr = prep.nb16.as_ptr();
    let sh_ptr = prep.act_shift_i64.as_ptr();

    for c in 0..chunks8 {
        let b0 = c * 8;
        let q_even = _mm512_loadu_si512(q_eo_ptr.add(c * 128) as *const __m512i);
        let q_odd = _mm512_loadu_si512(q_eo_ptr.add(c * 128 + 64) as *const __m512i);
        let nb16 = _mm512_loadu_si512(nb_ptr.add(c * 16) as *const __m512i);
        let act_shift8 = _mm512_loadu_si512(sh_ptr.add(b0) as *const __m512i);
        let w_off = b0 * 8;
        for r in 0..8 {
            avx512_accum_row_8blk(
                wp0.add(r * w_stride + w_off),
                sp0.add(r * s_stride + b0),
                lut,
                nib_mask,
                q_even,
                q_odd,
                nb16,
                act_shift8,
                zero,
                c_7f,
                c_80,
                c_07,
                c_08,
                c_01,
                &mut acc[r],
            );
        }
    }

    let acc_exp = base_e - 10;
    for r in 0..8 {
        let sum = _mm512_reduce_add_epi64(acc[r]);
        let mut out = StickyAccI64::from_i64(sum, acc_exp);
        if chunks8 * 8 < n_blocks {
            let wp = std::slice::from_raw_parts(wp0.add(r * w_stride), n_blocks * 8);
            let sp = std::slice::from_raw_parts(sp0.add(r * s_stride), n_blocks);
            for b in (chunks8 * 8)..n_blocks {
                let w_blk: &[u8; 8] = wp[b * 8..(b + 1) * 8].try_into().expect("8 bytes");
                let q_blk: &[i8; 16] = act_q_i8[b * 16..(b + 1) * 16].try_into().expect("16 q");
                let nb_blk: &[i32; 4] = act_neg_bias[b * 4..(b + 1) * 4].try_into().expect("4 nb");
                let raw_dot = block16_biased_dot_scalar(w_blk, q_blk, nb_blk);
                merge_block16_into_sticky_i64(&mut out, raw_dot, sp[b], act_exp2[b]);
            }
        }
        out8[r] = out;
    }
}

/// Runtime-dispatched `x86_64` `AVX-512 VNNI + VBMI` integer row dot product (8 blocks / 128 elems
/// per iteration, `4x` wider than `AVX2`), returning bit-exact `StickyAccI64` (`0` floats).
///
/// # Safety
/// Caller must ensure `avx512f`, `avx512bw`, `avx512vbmi`, and `avx512vnni` are supported.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub unsafe fn nvfp4_row_dot_avx512_vnni(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
) -> StickyAccI64 {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm512_and_si512, _mm512_broadcast_i32x4, _mm512_dpbusd_epi32,
        _mm512_loadu_si512, _mm512_permutex2var_epi8, _mm512_set1_epi8, _mm512_setzero_si512,
        _mm512_shuffle_epi8, _mm512_srli_epi16, _mm512_storeu_si512, _mm_setr_epi8,
    };

    let n_blocks = act.exp2_scale.len();
    debug_assert_eq!(packed_w_row.len(), n_blocks * 8);
    debug_assert_eq!(scales_e4m3_row.len(), n_blocks);

    // Fast branchless pure-integer path when all nonzero block exponents fit inside one i64 window.
    if n_blocks >= 8 {
        let prep = PreparedActAvx512::from_activation(act);
        if let Some(base_e) = prep.fast_base_exp {
            use std::arch::x86_64::{_mm512_reduce_add_epi64, _mm512_set1_epi64};
            let lut_lo: __m128i = _mm_setr_epi8(
                12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
            );
            let lut: __m512i = _mm512_broadcast_i32x4(lut_lo);
            let nib_mask: __m512i = _mm512_set1_epi8(0x0F);
            let zero: __m512i = _mm512_setzero_si512();
            let c_7f = _mm512_set1_epi64(0x7F);
            let c_80 = _mm512_set1_epi64(0x80);
            let c_07 = _mm512_set1_epi64(0x07);
            let c_08 = _mm512_set1_epi64(0x08);
            let c_01 = _mm512_set1_epi64(0x01);
            let mut acc = zero;
            let chunks8 = n_blocks / 8;
            let w_base = packed_w_row.as_ptr();
            let s_base = scales_e4m3_row.as_ptr();
            let q_eo_ptr = prep.q_eo.as_ptr();
            let nb_ptr = prep.nb16.as_ptr();
            let sh_ptr = prep.act_shift_i64.as_ptr();
            for c in 0..chunks8 {
                let b0 = c * 8;
                let q_even = _mm512_loadu_si512(q_eo_ptr.add(c * 128) as *const __m512i);
                let q_odd = _mm512_loadu_si512(q_eo_ptr.add(c * 128 + 64) as *const __m512i);
                let nb16 = _mm512_loadu_si512(nb_ptr.add(c * 16) as *const __m512i);
                let act_shift8 = _mm512_loadu_si512(sh_ptr.add(b0) as *const __m512i);
                avx512_accum_row_8blk(
                    w_base.add(b0 * 8),
                    s_base.add(b0),
                    lut,
                    nib_mask,
                    q_even,
                    q_odd,
                    nb16,
                    act_shift8,
                    zero,
                    c_7f,
                    c_80,
                    c_07,
                    c_08,
                    c_01,
                    &mut acc,
                );
            }
            let mut out = StickyAccI64::from_i64(_mm512_reduce_add_epi64(acc), base_e - 10);
            for b in (chunks8 * 8)..n_blocks {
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
                merge_block16_into_sticky_i64(&mut out, raw_dot, scales_e4m3_row[b], act.exp2_scale[b]);
            }
            return out;
        }
    }

    let lut_lo: __m128i = _mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    );
    let lut: __m512i = _mm512_broadcast_i32x4(lut_lo);
    let nib_mask: __m512i = _mm512_set1_epi8(0x0F);
    let idx_even: __m512i = _mm512_loadu_si512(EVEN_BYTE_IDX_64.as_ptr() as *const __m512i);
    let idx_odd: __m512i = _mm512_loadu_si512(ODD_BYTE_IDX_64.as_ptr() as *const __m512i);
    let zero: __m512i = _mm512_setzero_si512();

    let mut fast_sum: i64 = 0;
    let mut fast_exp: i32 = 0;
    let mut fast_init = false;
    let mut slow_active = false;
    let mut slow_acc = StickyAccI64::ZERO;

    let chunks8 = n_blocks / 8;
    let mut tmp = [0i32; 16];
    let w_base = packed_w_row.as_ptr();
    let q_base = act.q_i8.as_ptr();
    let nb_base = act.neg_bias.as_ptr();

    for c in 0..chunks8 {
        let b0 = c * 8;
        let raw64 = _mm512_loadu_si512(w_base.add(b0 * 8) as *const __m512i);
        let lo_nibs = _mm512_and_si512(raw64, nib_mask);
        let hi_nibs = _mm512_and_si512(_mm512_srli_epi16(raw64, 4), nib_mask);
        let c_even = _mm512_shuffle_epi8(lut, lo_nibs);
        let c_odd = _mm512_shuffle_epi8(lut, hi_nibs);

        let qa = _mm512_loadu_si512(q_base.add(b0 * 16) as *const __m512i);
        let qb = _mm512_loadu_si512(q_base.add(b0 * 16 + 64) as *const __m512i);
        let q_even = _mm512_permutex2var_epi8(qa, idx_even, qb);
        let q_odd = _mm512_permutex2var_epi8(qa, idx_odd, qb);

        let acc0 = _mm512_dpbusd_epi32(zero, c_even, q_even);
        let acc1 = _mm512_dpbusd_epi32(acc0, c_odd, q_odd);
        _mm512_storeu_si512(tmp.as_mut_ptr() as *mut __m512i, acc1);

        for blk in 0..8 {
            let b = b0 + blk;
            let nbp = nb_base.add(b * 4);
            let nb_sum = *nbp + *nbp.add(1) + *nbp.add(2) + *nbp.add(3);
            let raw_dot = tmp[blk * 2] + tmp[blk * 2 + 1] + nb_sum;
            fold_block_fast_i64(
                raw_dot,
                *scales_e4m3_row.get_unchecked(b),
                *act.exp2_scale.get_unchecked(b),
                &mut fast_sum,
                &mut fast_exp,
                &mut fast_init,
                &mut slow_active,
                &mut slow_acc,
            );
        }
    }

    for b in (chunks8 * 8)..n_blocks {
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
        fold_block_fast_i64(
            raw_dot,
            scales_e4m3_row[b],
            act.exp2_scale[b],
            &mut fast_sum,
            &mut fast_exp,
            &mut fast_init,
            &mut slow_active,
            &mut slow_acc,
        );
    }

    if slow_active {
        slow_acc
    } else if fast_init {
        StickyAccI64::from_i64(fast_sum, fast_exp)
    } else {
        StickyAccI64::ZERO
    }
}

/// Runtime-dispatched `x86_64` `AVX2` integer row dot product returning bit-exact `StickyAccI64`.
///
/// Uses `_mm256_shuffle_epi8` for bias-12 `E2M1` unpacking and `_mm256_maddubs_epi16` +
/// `_mm256_madd_epi16` for exact integer inner dots across 2 blocks (32 elements) per iteration.
///
/// # Safety
/// Caller must ensure `AVX2` is supported on the current CPU (`is_x86_feature_detected!("avx2")`).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
pub unsafe fn nvfp4_row_dot_avx2(
    packed_w_row: &[u8],
    scales_e4m3_row: &[u8],
    act: &QuantizedActivation,
) -> StickyAccI64 {
    use std::arch::x86_64::{
        __m128i, __m256i, _mm256_add_epi32, _mm256_and_si256, _mm256_broadcastsi128_si256,
        _mm256_cvtepu8_epi16, _mm256_loadu_si256, _mm256_madd_epi16, _mm256_maddubs_epi16,
        _mm256_or_si256, _mm256_set1_epi16, _mm256_set1_epi8, _mm256_shuffle_epi8,
        _mm256_slli_epi16, _mm256_storeu_si256, _mm_loadu_si128,
    };

    let n_blocks = act.exp2_scale.len();
    debug_assert_eq!(packed_w_row.len(), n_blocks * 8);
    debug_assert_eq!(scales_e4m3_row.len(), n_blocks);

    let lut_lo: __m128i = std::arch::x86_64::_mm_setr_epi8(
        12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0,
    );
    let lut: __m256i = _mm256_broadcastsi128_si256(lut_lo);
    let nib_mask: __m256i = _mm256_set1_epi8(0x0F);
    let ones16: __m256i = _mm256_set1_epi16(1);

    let mut fast_sum: i64 = 0;
    let mut fast_exp: i32 = 0;
    let mut fast_init = false;
    let mut slow_active = false;
    let mut slow_acc = StickyAccI64::ZERO;

    let pairs = n_blocks / 2;
    let mut tmp = [0i32; 8];
    let w_base = packed_w_row.as_ptr();
    let q_base = act.q_i8.as_ptr();
    let nb_base = act.neg_bias.as_ptr();

    for p in 0..pairs {
        let b0 = p * 2;
        let wp = w_base.add(b0 * 8) as *const __m128i;
        let w16 = _mm256_cvtepu8_epi16(_mm_loadu_si128(wp));
        let nibbles = _mm256_and_si256(_mm256_or_si256(w16, _mm256_slli_epi16(w16, 4)), nib_mask);
        let codes = _mm256_shuffle_epi8(lut, nibbles);

        let qp = q_base.add(b0 * 16) as *const __m256i;
        let nbp = nb_base.add(b0 * 4) as *const __m256i;
        let qv = _mm256_loadu_si256(qp);
        let nb = _mm256_loadu_si256(nbp);

        let prod16 = _mm256_maddubs_epi16(codes, qv);
        let prod32 = _mm256_madd_epi16(prod16, ones16);
        let lane_sum = _mm256_add_epi32(nb, prod32);
        _mm256_storeu_si256(tmp.as_mut_ptr() as *mut __m256i, lane_sum);

        let dot_b0 = tmp[0] + tmp[1] + tmp[2] + tmp[3];
        let dot_b1 = tmp[4] + tmp[5] + tmp[6] + tmp[7];
        fold_block_fast_i64(
            dot_b0,
            *scales_e4m3_row.get_unchecked(b0),
            *act.exp2_scale.get_unchecked(b0),
            &mut fast_sum,
            &mut fast_exp,
            &mut fast_init,
            &mut slow_active,
            &mut slow_acc,
        );
        fold_block_fast_i64(
            dot_b1,
            *scales_e4m3_row.get_unchecked(b0 + 1),
            *act.exp2_scale.get_unchecked(b0 + 1),
            &mut fast_sum,
            &mut fast_exp,
            &mut fast_init,
            &mut slow_active,
            &mut slow_acc,
        );
    }

    // Odd trailing 16-element block (when `n_blocks` is odd) uses scalar path cleanly.
    if n_blocks % 2 != 0 {
        let b = n_blocks - 1;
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
        fold_block_fast_i64(
            raw_dot,
            scales_e4m3_row[b],
            act.exp2_scale[b],
            &mut fast_sum,
            &mut fast_exp,
            &mut fast_init,
            &mut slow_active,
            &mut slow_acc,
        );
    }
    if slow_active {
        slow_acc
    } else if fast_init {
        StickyAccI64::from_i64(fast_sum, fast_exp)
    } else {
        StickyAccI64::ZERO
    }
}
