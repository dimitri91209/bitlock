// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! 8-row single-weight-load pure-integer `AVX-512 VNNI + VBMI` dot product over
//! [`Bf16SlicedActivation`], bit-exact with [`super::exact_bf16_scalar::nvfp4_row_dot_bf16_exact_scalar`].
//!
//! Used by: `nvfp4_cpu_kernels/{mod, exact_bf16_scalar}.rs`.
//! Calls: `super::{exact_bf16_scalar, scalar_and_lut}`, `super::super::{nvfp4_cpu_math, nvfp4_cpu_quant}`.

#[cfg(target_arch = "x86_64")]
use super::exact_bf16_scalar::{decode_e4m3_sig4_eff_exp, merge_cold_group16, ExactMoEAcc};
#[cfg(target_arch = "x86_64")]
use super::scalar_and_lut::block16_biased_dot_scalar;
#[cfg(target_arch = "x86_64")]
use super::super::nvfp4_cpu_math::StickyAccI64;
#[cfg(target_arch = "x86_64")]
use super::super::nvfp4_cpu_quant::Bf16SlicedActivation;

/// 8-row single-weight-load pure-integer `AVX-512 VNNI + VBMI` dot product over
/// [`Bf16SlicedActivation`]. Produces results bit-for-bit identical to
/// [`nvfp4_row_dot_bf16_exact_scalar`] and `moe_nvfp4_gemv_3d_exact_n1_sdot.comp`.
///
/// # Safety
/// Caller must ensure `avx512f`, `avx512bw`, `avx512vbmi`, and `avx512vnni` are supported.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,avx512bw,avx512vbmi,avx512vnni")]
pub unsafe fn nvfp4_8row_dot_bf16_exact_avx512_vnni(
    wp0: *const u8,
    w_stride: usize,
    sp0: *const u8,
    s_stride: usize,
    act: &Bf16SlicedActivation,
    out8: &mut [ExactMoEAcc; 8],
) {
    use std::arch::x86_64::{
        __m128i, __m512i, _mm512_add_epi32, _mm512_add_epi64, _mm512_and_si512,
        _mm512_broadcast_i32x4, _mm512_cmpeq_epi64_mask, _mm512_cmpgt_epi64_mask,
        _mm512_cvtepu8_epi64, _mm512_dpbusd_epi32, _mm512_loadu_si512, _mm512_mask_mov_epi64,
        _mm512_mask_sub_epi64, _mm512_mul_epi32, _mm512_or_si512, _mm512_reduce_add_epi64,
        _mm512_set1_epi64, _mm512_set1_epi8, _mm512_setzero_si512, _mm512_shuffle_epi8,
        _mm512_slli_epi32, _mm512_sllv_epi64, _mm512_srli_epi16, _mm512_srli_epi64,
        _mm512_storeu_si512, _mm512_sub_epi64, _mm512_test_epi64_mask, _mm_loadl_epi64,
        _mm_setr_epi8,
    };

    let n_blk16 = act.n_blocks64 * 4;
    let chunks8 = n_blk16 / 8;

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

    let hi_eo_ptr = act.b0_hi_eo.as_ptr();
    let lo_eo_ptr = act.b0_lo_eo.as_ptr();
    let hi_nb_ptr = act.b0_hi_nb16.as_ptr();
    let lo_nb_ptr = act.b0_lo_nb16.as_ptr();

    // Fast provably overflow-free `i64` exponent-window path:
    // |band0_scaled| < 2^27, s_exp <= 14, act_shift <= 12 -> < 2^53; n_blk16 <= 1024 -> < 2^63.
    if let Some(base_act_exp) = act.fast_base_act_exp {
        if n_blk16 <= 1024 {
            let mut acc = [zero; 8];
            let sh_ptr = act.fast_act_shift_i64.as_ptr();
            for c in 0..chunks8 {
                let g0 = c * 8;
                let hi_e = _mm512_loadu_si512(hi_eo_ptr.add(c * 128) as *const __m512i);
                let hi_o = _mm512_loadu_si512(hi_eo_ptr.add(c * 128 + 64) as *const __m512i);
                let lo_e = _mm512_loadu_si512(lo_eo_ptr.add(c * 128) as *const __m512i);
                let lo_o = _mm512_loadu_si512(lo_eo_ptr.add(c * 128 + 64) as *const __m512i);
                let hi_nb16 = _mm512_loadu_si512(hi_nb_ptr.add(c * 16) as *const __m512i);
                let lo_nb16 = _mm512_loadu_si512(lo_nb_ptr.add(c * 16) as *const __m512i);
                let act_shift8 = _mm512_loadu_si512(sh_ptr.add(g0) as *const __m512i);
                let w_off = g0 * 8;
                for r in 0..8 {
                    let raw64 = _mm512_loadu_si512(wp0.add(r * w_stride + w_off) as *const _);
                    let c_even = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw64, nib_mask));
                    let c_odd = _mm512_shuffle_epi8(
                        lut,
                        _mm512_and_si512(_mm512_srli_epi16(raw64, 4), nib_mask),
                    );
                    let dp_hi = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(hi_nb16, c_even, hi_e),
                        c_odd,
                        hi_o,
                    );
                    let dp_lo = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(lo_nb16, c_even, lo_e),
                        c_odd,
                        lo_o,
                    );
                    let dot_hi8 = _mm512_add_epi32(dp_hi, _mm512_srli_epi64(dp_hi, 32));
                    let dot_lo8 = _mm512_add_epi32(dp_lo, _mm512_srli_epi64(dp_lo, 32));
                    let band0 = _mm512_add_epi32(_mm512_slli_epi32(dot_hi8, 8), dot_lo8);

                    let s_u64 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(
                        sp0.add(r * s_stride + g0) as *const __m128i,
                    ));
                    let neg_mask = _mm512_test_epi64_mask(s_u64, c_80);
                    let abs7 = _mm512_and_si512(s_u64, c_7f);
                    let is_nan = _mm512_cmpeq_epi64_mask(abs7, c_7f);
                    let is_sub = _mm512_cmpgt_epi64_mask(c_08, abs7);
                    let norm_mant = _mm512_or_si512(_mm512_and_si512(abs7, c_07), c_08);
                    let mant_u = _mm512_mask_mov_epi64(
                        _mm512_mask_mov_epi64(norm_mant, is_sub, abs7),
                        is_nan,
                        zero,
                    );
                    let s_mant = _mm512_mask_sub_epi64(mant_u, neg_mask, zero, mant_u);
                    let norm_exp = _mm512_sub_epi64(_mm512_srli_epi64(abs7, 3), c_01);
                    let s_exp = _mm512_mask_mov_epi64(norm_exp, is_sub | is_nan, zero);

                    let prod = _mm512_mul_epi32(band0, s_mant);
                    let shifted = _mm512_sllv_epi64(prod, _mm512_add_epi64(s_exp, act_shift8));
                    acc[r] = _mm512_add_epi64(acc[r], shifted);
                }
            }
            let acc_exp = base_act_exp - 151;
            for r in 0..8 {
                let mut res = ExactMoEAcc {
                    acc: StickyAccI64::from_i64(_mm512_reduce_add_epi64(acc[r]), acc_exp),
                    nan: false,
                    inf_sign: 0,
                };
                if chunks8 * 8 < n_blk16 {
                    let wp = std::slice::from_raw_parts(wp0.add(r * w_stride), n_blk16 * 8);
                    let sp = std::slice::from_raw_parts(sp0.add(r * s_stride), n_blk16);
                    for g in (chunks8 * 8)..n_blk16 {
                        let blk = g / 4;
                        if act.block_all_zero_norm[blk] {
                            continue;
                        }
                        let (s_sign, s_sig4, s_eff_exp) = decode_e4m3_sig4_eff_exp(sp[g]);
                        if s_sig4 == 0 {
                            continue;
                        }
                        let wp_g: &[u8; 8] = wp[g * 8..(g + 1) * 8].try_into().expect("8");
                        let e0 = g * 16;
                        let nb0 = g * 4;
                        let dh = block16_biased_dot_scalar(
                            wp_g,
                            (&act.b0_hi[e0..e0 + 16]).try_into().expect("16"),
                            (&act.b0_hi_nb[nb0..nb0 + 4]).try_into().expect("4"),
                        );
                        let dl = block16_biased_dot_scalar(
                            wp_g,
                            (&act.b0_lo[e0..e0 + 16]).try_into().expect("16"),
                            (&act.b0_lo_nb[nb0..nb0 + 4]).try_into().expect("4"),
                        );
                        let mut b0 = ((dh << 8) + dl) * s_sig4;
                        if s_sign {
                            b0 = -b0;
                        }
                        if b0 != 0 {
                            res.acc
                                .merge_term(b0 as i64, s_eff_exp + act.block_act_exp[blk] - 152);
                        }
                    }
                }
                out8[r] = res;
            }
            return;
        }
    }

    // Exact windowed SIMD path (`B1`, `cold`, `Inf`/`NaN`, or wide exponent span):
    // single weight load per 8-group chunk using AVX-512 VNNI `dpbusd` + exact `i64` exponent-window
    // accumulators (`act_shift <= 11`, `n_blk16 <= 1024` => |sum| < 3.23e18 < i64::MAX).
    // Flushes to `StickyAccI64` only when a chunk leaves the 11-octave window; handles sparse `cold`
    // residuals in a post-pass outside the hot 8-row ZMM loop (`0` per-lane scalar merges!).
    let b1_hi_eo_ptr = act.b1_hi_eo.as_ptr();
    let b1_lo_eo_ptr = act.b1_lo_eo.as_ptr();
    let b1_hi_nb_ptr = act.b1_hi_nb16.as_ptr();
    let b1_lo_nb_ptr = act.b1_lo_nb16.as_ptr();

    let mut accs = [ExactMoEAcc::ZERO; 8];
    let mut win_b0 = [zero; 8];
    let mut win_b1 = [zero; 8];
    let mut win_base: Option<i32> = None;
    let mut win_b1_active = false;
    let mut win_groups = 0usize;

    let flush_window = |accs: &mut [ExactMoEAcc; 8],
                        win_b0: &mut [__m512i; 8],
                        win_b1: &mut [__m512i; 8],
                        win_base: &mut Option<i32>,
                        win_b1_active: &mut bool,
                        win_groups: &mut usize,
                        zero: __m512i| {
        if let Some(wb) = *win_base {
            let e0 = wb - 151;
            let e1 = wb - 159;
            for r in 0..8 {
                let s0 = _mm512_reduce_add_epi64(win_b0[r]);
                if s0 != 0 {
                    accs[r].acc.merge_term(s0, e0);
                }
                win_b0[r] = zero;
                if *win_b1_active {
                    let s1 = _mm512_reduce_add_epi64(win_b1[r]);
                    if s1 != 0 {
                        accs[r].acc.merge_term(s1, e1);
                    }
                    win_b1[r] = zero;
                }
            }
            *win_base = None;
            *win_b1_active = false;
            *win_groups = 0;
        }
    };

    for c in 0..chunks8 {
        let g0 = c * 8;
        let blk_a = g0 / 4;
        let blk_b = blk_a + 1;
        let za = act.block_all_zero_norm[blk_a];
        let zb = act.block_all_zero_norm[blk_b];
        if za && zb {
            continue;
        }
        let ea = act.block_act_exp[blk_a];
        let eb = act.block_act_exp[blk_b];
        let c_min = if za {
            eb
        } else if zb {
            ea
        } else {
            ea.min(eb)
        };
        let c_max = if za {
            eb
        } else if zb {
            ea
        } else {
            ea.max(eb)
        };
        let chunk_b1 = (!za && act.block_has_b1[blk_a]) || (!zb && act.block_has_b1[blk_b]);

        // Determine whether this chunk fits inside the current 11-octave exact `i64` window.
        let need_flush = match win_base {
            None => false,
            Some(wb) => {
                win_groups + 8 > 1024 || c_min < wb || c_max - wb > 11
            }
        };
        if need_flush {
            flush_window(
                &mut accs,
                &mut win_b0,
                &mut win_b1,
                &mut win_base,
                &mut win_b1_active,
                &mut win_groups,
                zero,
            );
        }

        // Fast per-chunk window if both blocks fit within 11 octaves (true ~99.9% of the time).
        if c_max - c_min <= 11 {
            let wb = match win_base {
                Some(existing) => existing,
                None => {
                    win_base = Some(c_min);
                    c_min
                }
            };
            win_groups += 8;
            if chunk_b1 {
                win_b1_active = true;
            }
            let sa = if za { 0i64 } else { (ea - wb) as i64 };
            let sb = if zb { 0i64 } else { (eb - wb) as i64 };
            let sh_arr = [sa, sa, sa, sa, sb, sb, sb, sb];
            let act_shift8 = _mm512_loadu_si512(sh_arr.as_ptr() as *const __m512i);

            let hi_e = _mm512_loadu_si512(hi_eo_ptr.add(c * 128) as *const __m512i);
            let hi_o = _mm512_loadu_si512(hi_eo_ptr.add(c * 128 + 64) as *const __m512i);
            let lo_e = _mm512_loadu_si512(lo_eo_ptr.add(c * 128) as *const __m512i);
            let lo_o = _mm512_loadu_si512(lo_eo_ptr.add(c * 128 + 64) as *const __m512i);
            let hi_nb16 = _mm512_loadu_si512(hi_nb_ptr.add(c * 16) as *const __m512i);
            let lo_nb16 = _mm512_loadu_si512(lo_nb_ptr.add(c * 16) as *const __m512i);
            let (b1_hi_e, b1_hi_o, b1_lo_e, b1_lo_o, b1_hi_nb16, b1_lo_nb16) = if chunk_b1 {
                (
                    _mm512_loadu_si512(b1_hi_eo_ptr.add(c * 128) as *const __m512i),
                    _mm512_loadu_si512(b1_hi_eo_ptr.add(c * 128 + 64) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_eo_ptr.add(c * 128) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_eo_ptr.add(c * 128 + 64) as *const __m512i),
                    _mm512_loadu_si512(b1_hi_nb_ptr.add(c * 16) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_nb_ptr.add(c * 16) as *const __m512i),
                )
            } else {
                (zero, zero, zero, zero, zero, zero)
            };
            let w_off = g0 * 8;
            for r in 0..8 {
                let raw64 = _mm512_loadu_si512(wp0.add(r * w_stride + w_off) as *const _);
                let c_even = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw64, nib_mask));
                let c_odd = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(_mm512_srli_epi16(raw64, 4), nib_mask),
                );
                let dp_hi = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(hi_nb16, c_even, hi_e),
                    c_odd,
                    hi_o,
                );
                let dp_lo = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(lo_nb16, c_even, lo_e),
                    c_odd,
                    lo_o,
                );
                let band0 = _mm512_add_epi32(
                    _mm512_slli_epi32(_mm512_add_epi32(dp_hi, _mm512_srli_epi64(dp_hi, 32)), 8),
                    _mm512_add_epi32(dp_lo, _mm512_srli_epi64(dp_lo, 32)),
                );

                let s_u64 = _mm512_cvtepu8_epi64(_mm_loadl_epi64(
                    sp0.add(r * s_stride + g0) as *const __m128i,
                ));
                let neg_mask = _mm512_test_epi64_mask(s_u64, c_80);
                let abs7 = _mm512_and_si512(s_u64, c_7f);
                let is_nan = _mm512_cmpeq_epi64_mask(abs7, c_7f);
                let is_sub = _mm512_cmpgt_epi64_mask(c_08, abs7);
                let norm_mant = _mm512_or_si512(_mm512_and_si512(abs7, c_07), c_08);
                let mant_u = _mm512_mask_mov_epi64(
                    _mm512_mask_mov_epi64(norm_mant, is_sub, abs7),
                    is_nan,
                    zero,
                );
                let s_mant = _mm512_mask_sub_epi64(mant_u, neg_mask, zero, mant_u);
                let norm_exp = _mm512_sub_epi64(_mm512_srli_epi64(abs7, 3), c_01);
                let s_exp = _mm512_mask_mov_epi64(norm_exp, is_sub | is_nan, zero);
                let total_shift = _mm512_add_epi64(s_exp, act_shift8);

                let prod0 = _mm512_mul_epi32(band0, s_mant);
                win_b0[r] = _mm512_add_epi64(win_b0[r], _mm512_sllv_epi64(prod0, total_shift));
                if chunk_b1 {
                    let d1_hi = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(b1_hi_nb16, c_even, b1_hi_e),
                        c_odd,
                        b1_hi_o,
                    );
                    let d1_lo = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(b1_lo_nb16, c_even, b1_lo_e),
                        c_odd,
                        b1_lo_o,
                    );
                    let band1 = _mm512_add_epi32(
                        _mm512_slli_epi32(
                            _mm512_add_epi32(d1_hi, _mm512_srli_epi64(d1_hi, 32)),
                            8,
                        ),
                        _mm512_add_epi32(d1_lo, _mm512_srli_epi64(d1_lo, 32)),
                    );
                    let prod1 = _mm512_mul_epi32(band1, s_mant);
                    win_b1[r] = _mm512_add_epi64(win_b1[r], _mm512_sllv_epi64(prod1, total_shift));
                }
            }
        } else {
            // Rare: two adjacent 64-element blocks differ by > 11 octaves -> flush window and merge per lane.
            flush_window(
                &mut accs,
                &mut win_b0,
                &mut win_b1,
                &mut win_base,
                &mut win_b1_active,
                &mut win_groups,
                zero,
            );
            let mut b0_tmp = [0i64; 8];
            let mut b1_tmp = [0i64; 8];
            let hi_e = _mm512_loadu_si512(hi_eo_ptr.add(c * 128) as *const __m512i);
            let hi_o = _mm512_loadu_si512(hi_eo_ptr.add(c * 128 + 64) as *const __m512i);
            let lo_e = _mm512_loadu_si512(lo_eo_ptr.add(c * 128) as *const __m512i);
            let lo_o = _mm512_loadu_si512(lo_eo_ptr.add(c * 128 + 64) as *const __m512i);
            let hi_nb16 = _mm512_loadu_si512(hi_nb_ptr.add(c * 16) as *const __m512i);
            let lo_nb16 = _mm512_loadu_si512(lo_nb_ptr.add(c * 16) as *const __m512i);
            let (b1_hi_e, b1_hi_o, b1_lo_e, b1_lo_o, b1_hi_nb16, b1_lo_nb16) = if chunk_b1 {
                (
                    _mm512_loadu_si512(b1_hi_eo_ptr.add(c * 128) as *const __m512i),
                    _mm512_loadu_si512(b1_hi_eo_ptr.add(c * 128 + 64) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_eo_ptr.add(c * 128) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_eo_ptr.add(c * 128 + 64) as *const __m512i),
                    _mm512_loadu_si512(b1_hi_nb_ptr.add(c * 16) as *const __m512i),
                    _mm512_loadu_si512(b1_lo_nb_ptr.add(c * 16) as *const __m512i),
                )
            } else {
                (zero, zero, zero, zero, zero, zero)
            };
            let w_off = g0 * 8;
            for r in 0..8 {
                let sp_r = sp0.add(r * s_stride);
                let raw64 = _mm512_loadu_si512(wp0.add(r * w_stride + w_off) as *const _);
                let c_even = _mm512_shuffle_epi8(lut, _mm512_and_si512(raw64, nib_mask));
                let c_odd = _mm512_shuffle_epi8(
                    lut,
                    _mm512_and_si512(_mm512_srli_epi16(raw64, 4), nib_mask),
                );
                let dp_hi = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(hi_nb16, c_even, hi_e),
                    c_odd,
                    hi_o,
                );
                let dp_lo = _mm512_dpbusd_epi32(
                    _mm512_dpbusd_epi32(lo_nb16, c_even, lo_e),
                    c_odd,
                    lo_o,
                );
                let band0 = _mm512_add_epi32(
                    _mm512_slli_epi32(_mm512_add_epi32(dp_hi, _mm512_srli_epi64(dp_hi, 32)), 8),
                    _mm512_add_epi32(dp_lo, _mm512_srli_epi64(dp_lo, 32)),
                );
                _mm512_storeu_si512(b0_tmp.as_mut_ptr() as *mut __m512i, band0);
                if chunk_b1 {
                    let d1_hi = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(b1_hi_nb16, c_even, b1_hi_e),
                        c_odd,
                        b1_hi_o,
                    );
                    let d1_lo = _mm512_dpbusd_epi32(
                        _mm512_dpbusd_epi32(b1_lo_nb16, c_even, b1_lo_e),
                        c_odd,
                        b1_lo_o,
                    );
                    let band1 = _mm512_add_epi32(
                        _mm512_slli_epi32(
                            _mm512_add_epi32(d1_hi, _mm512_srli_epi64(d1_hi, 32)),
                            8,
                        ),
                        _mm512_add_epi32(d1_lo, _mm512_srli_epi64(d1_lo, 32)),
                    );
                    _mm512_storeu_si512(b1_tmp.as_mut_ptr() as *mut __m512i, band1);
                }
                for lane in 0..8 {
                    let g = g0 + lane;
                    let blk = g / 4;
                    if act.block_all_zero_norm[blk] {
                        continue;
                    }
                    let (s_sign, s_sig4, s_eff_exp) = decode_e4m3_sig4_eff_exp(*sp_r.add(g));
                    if s_sig4 == 0 {
                        continue;
                    }
                    let mut sb0 = (b0_tmp[lane] as i32) * s_sig4;
                    if s_sign {
                        sb0 = -sb0;
                    }
                    if act.block_has_b1[blk] {
                        let mut sb1 = (b1_tmp[lane] as i32) * s_sig4;
                        if s_sign {
                            sb1 = -sb1;
                        }
                        let sum64 = ((sb0 as i64) << 8) + (sb1 as i64);
                        if sum64 != 0 {
                            accs[r]
                                .acc
                                .merge_term(sum64, s_eff_exp + act.block_act_exp[blk] - 160);
                        }
                    } else if sb0 != 0 {
                        accs[r]
                            .acc
                            .merge_term(sb0 as i64, s_eff_exp + act.block_act_exp[blk] - 152);
                    }
                }
            }
        }
    }

    flush_window(
        &mut accs,
        &mut win_b0,
        &mut win_b1,
        &mut win_base,
        &mut win_b1_active,
        &mut win_groups,
        zero,
    );

    // Sparse post-pass strictly for blocks with cold residuals / subnormals / Inf / NaN.
    if act.has_any_cold {
        let cold_end = chunks8 * 8;
        for blk in 0..(cold_end / 4) {
            if act.block_cold[blk].is_empty() {
                continue;
            }
            for grp_in_blk in 0..4 {
                let g = blk * 4 + grp_in_blk;
                for r in 0..8 {
                    let (s_sign, s_sig4, s_eff_exp) =
                        decode_e4m3_sig4_eff_exp(*sp0.add(r * s_stride + g));
                    let w_blk = std::slice::from_raw_parts(wp0.add(r * w_stride + g * 8), 8);
                    merge_cold_group16(
                        &mut accs[r],
                        w_blk,
                        s_sign,
                        s_sig4,
                        s_eff_exp,
                        grp_in_blk,
                        &act.block_cold[blk],
                    );
                }
            }
        }
    }
    if chunks8 * 8 < n_blk16 {
        for r in 0..8 {
            let wp = std::slice::from_raw_parts(wp0.add(r * w_stride), n_blk16 * 8);
            let sp = std::slice::from_raw_parts(sp0.add(r * s_stride), n_blk16);
            for g in (chunks8 * 8)..n_blk16 {
                let blk = g / 4;
                let grp_in_blk = g & 3;
                let has_cold = !act.block_cold[blk].is_empty();
                if act.block_all_zero_norm[blk] && !has_cold {
                    continue;
                }
                let (s_sign, s_sig4, s_eff_exp) = decode_e4m3_sig4_eff_exp(sp[g]);
                let w_blk = &wp[g * 8..(g + 1) * 8];
                if s_sig4 == 0 {
                    if has_cold {
                        merge_cold_group16(
                            &mut accs[r],
                            w_blk,
                            s_sign,
                            0,
                            s_eff_exp,
                            grp_in_blk,
                            &act.block_cold[blk],
                        );
                    }
                    continue;
                }
                let wp_g: &[u8; 8] = w_blk.try_into().expect("8");
                let e0 = g * 16;
                let nb0 = g * 4;
                let dh = block16_biased_dot_scalar(
                    wp_g,
                    (&act.b0_hi[e0..e0 + 16]).try_into().expect("16"),
                    (&act.b0_hi_nb[nb0..nb0 + 4]).try_into().expect("4"),
                );
                let dl = block16_biased_dot_scalar(
                    wp_g,
                    (&act.b0_lo[e0..e0 + 16]).try_into().expect("16"),
                    (&act.b0_lo_nb[nb0..nb0 + 4]).try_into().expect("4"),
                );
                let mut sb0 = ((dh << 8) + dl) * s_sig4;
                if s_sign {
                    sb0 = -sb0;
                }
                if act.block_has_b1[blk] {
                    let d1h = block16_biased_dot_scalar(
                        wp_g,
                        (&act.b1_hi[e0..e0 + 16]).try_into().expect("16"),
                        (&act.b1_hi_nb[nb0..nb0 + 4]).try_into().expect("4"),
                    );
                    let d1l = block16_biased_dot_scalar(
                        wp_g,
                        (&act.b1_lo[e0..e0 + 16]).try_into().expect("16"),
                        (&act.b1_lo_nb[nb0..nb0 + 4]).try_into().expect("4"),
                    );
                    let mut sb1 = ((d1h << 8) + d1l) * s_sig4;
                    if s_sign {
                        sb1 = -sb1;
                    }
                    let sum64 = ((sb0 as i64) << 8) + (sb1 as i64);
                    if sum64 != 0 {
                        accs[r]
                            .acc
                            .merge_term(sum64, s_eff_exp + act.block_act_exp[blk] - 160);
                    }
                } else if sb0 != 0 {
                    accs[r]
                        .acc
                        .merge_term(sb0 as i64, s_eff_exp + act.block_act_exp[blk] - 152);
                }
                if has_cold {
                    merge_cold_group16(
                        &mut accs[r],
                        w_blk,
                        s_sign,
                        s_sig4,
                        s_eff_exp,
                        grp_in_blk,
                        &act.block_cold[blk],
                    );
                }
            }
        }
    }
    *out8 = accs;
}
