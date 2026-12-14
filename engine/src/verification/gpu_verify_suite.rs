// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Deterministic GPU verification fixture synthesis and `run_gpu_verify_suite` orchestrator.
//!
//! Builds exhaustive `BF16` (`65,536 * 2`) and stratified `F32` (`262,144`) bit-pattern test vectors,
//! multi-pass sparse-INT4 matrices, `ExactFunnel` vocabulary fixtures (`BF16` `32768x3840`, `FP32`
//! `4096x2048`, `FP64` `2048x2048`), and `2048x2048` `NVFP4` + full-cascade `BF16` fixtures once on CPU,
//! then dispatches `run_single_backend_verification` across HIP and/or Vulkan.
//!
//! Used by: `crate::lib::run_gpu_verify_suite`, `crate::cli::commands_bench::run_gpu_verify`, and `engine/tests/exhaustive_parity.rs`.
//! Calls: `crate::common::prng::splitmix64_next`, `crate::common::float_formats::{bf16_to_f64, f64_to_bf16_bits}`,
//! `crate::codec` packers, `crate::backends::cpu` reference kernels, `crate::backends::hip::HipBackend`,
//! `crate::backends::vulkan::VulkanBackend`, and `crate::verification::backend_bench_runner`.

use crate::backends::cpu::{
    cpu_octave_2of4_clz_sparse_int4_gemm, cpu_fp64_reference_gemm, cpu_native_bf16_gemm_f32,
    cpu_native_bf16_gemv_f32, cpu_nvfp4_inreg_gemm_f32, cpu_nvfp4_inreg_gemv_f32,
    cpu_full_bf16_gemm_f32, cpu_funnel_gemv_f32, ldexp_f32,
};
use crate::backends::hip::HipBackend;
use crate::backends::vulkan::VulkanBackend;
use crate::codec::{
    pack_activations_i8_colmajor, pack_bf16_for_gpu_dequant, pack_direct_nvfp4_matrix,
    pack_f32_for_gpu_dequant, pack_matrix_for_gpu_gemm, pack_native_bf16_pairs,
    pack_full_bf16_for_gpu_gemm, pack_exact_funnel_matrix, pack_exact_funnel_matrix_u32,
    DirectNvfp4Matrix, FullBf16GpuBuffers, ExactFunnelMatrix,
};
use crate::common::dtypes::FloatFormat;
use crate::common::float_formats::{bf16_to_f64, f64_to_bf16_bits};
use crate::common::prng::splitmix64_next;
use crate::verification::backend_bench_runner::{
    run_single_backend_verification, GpuVerifySuiteReport, PreparedGpuVerifyFixtures,
};
use rayon::prelude::*;

/// Synthesize exhaustive `BF16` (`131,072` values = ordered `0..=65535` + shuffled `0..=65535`),
/// stratified `F32` (`262,144` values covering `+-0`, `+-Inf`, `NaN`, subnormals, and normals),
/// and three sparse-INT4 / multi-pass GEMM test matrices (`64x64x64`, `128x64x256` `BF16`, `64x64x128` `F32`).
///
/// Used by: `prepare_shared_verify_fixtures`.
/// Calls: `splitmix64_next`.
#[allow(clippy::type_complexity)]
fn build_gpu_test_vectors() -> (
    Vec<u16>,
    Vec<u32>,
    (Vec<u32>, Vec<i8>),
    (Vec<u32>, Vec<i8>),
    (Vec<u32>, Vec<i8>),
) {
    let mut bf16_vec = Vec::with_capacity(131_072);
    for raw in 0..=65535u32 {
        bf16_vec.push(raw as u16);
    }
    let mut rng = 0xC0FF_EE12_3456_789Au64;
    let mut shuffled: Vec<u16> = (0..=65535u32).map(|x| x as u16).collect();
    for i in (1..shuffled.len()).rev() {
        let j = (splitmix64_next(&mut rng) as usize) % (i + 1);
        shuffled.swap(i, j);
    }
    bf16_vec.extend_from_slice(&shuffled);

    let mut f32_vec = Vec::with_capacity(262_144);
    f32_vec.push(0x0000_0000);
    f32_vec.push(0x8000_0000);
    f32_vec.push(0x7F80_0000);
    f32_vec.push(0xFF80_0000);
    f32_vec.push(0x7FC0_0001);
    f32_vec.push(0x7FA0_1234);
    f32_vec.push(0xFFC0_BEEF);
    f32_vec.push(0x0000_0001);
    f32_vec.push(0x8000_0001);
    f32_vec.push(0x007F_FFFF);
    f32_vec.push(0x807F_FFFF);
    while f32_vec.len() < 262_144 {
        let r = splitmix64_next(&mut rng);
        let mode = r & 15;
        let bits = match mode {
            0 => 0u32,
            1 => 0x8000_0000u32,
            2 => (((r >> 8) as u32 & 1) << 31) | ((r >> 16) as u32 & 0x007F_FFFF),
            3 => (((r >> 8) as u32 & 1) << 31) | 0x7F80_0000 | ((r >> 16) as u32 & 0x007F_FFFF),
            _ => {
                let s = ((r >> 4) & 1) as u32;
                let e = 1u32 + (((r >> 8) as u32) % 254);
                let m = ((r >> 20) as u32) & 0x007F_FFFF;
                (s << 31) | (e << 23) | m
            }
        };
        f32_vec.push(bits);
    }

    let (m1, n1, k1) = (64usize, 64usize, 64usize);
    let mut w_exact = vec![0u32; m1 * k1];
    for row in 0..m1 {
        for q_idx in 0..(k1 / 4) {
            let pattern_kind = (row + q_idx) % 9;
            let active_lanes: &[usize] = match pattern_kind {
                0 => &[],
                1 => &[0, 1],
                2 => &[0, 2],
                3 => &[0, 3],
                4 => &[1, 2],
                5 => &[1, 3],
                6 => &[2, 3],
                7 => &[0, 2, 3],
                _ => &[0, 1, 2, 3],
            };
            for &l in active_lanes {
                let r = splitmix64_next(&mut rng);
                let sign = ((r >> 3) & 1) as u32;
                let exp = if l == active_lanes[0] && (q_idx % 4 == 1) {
                    127u32
                } else {
                    124u32 + (((r >> 8) as u32) & 3)
                };
                let mant = ((r >> 16) as u32) & 0x7F;
                w_exact[row * k1 + q_idx * 4 + l] = (sign << 15) | (exp << 7) | mant;
            }
            if q_idx % 4 == 3 {
                let blk_start = row * k1 + (q_idx - 3) * 4;
                if w_exact[blk_start..blk_start + 16].iter().any(|&v| v != 0) {
                    for item in w_exact.iter_mut().skip(blk_start).take(16) {
                        if *item != 0 {
                            *item = (*item & 0x807F) | (127u32 << 7);
                            break;
                        }
                    }
                }
            }
        }
    }
    let mut x_exact = vec![0i8; k1 * n1];
    for val in &mut x_exact {
        *val = ((splitmix64_next(&mut rng) % 255) as i32 - 127) as i8;
    }

    let (m2, n2, k2) = (128usize, 64usize, 256usize);
    let mut w_mp_bf16 = vec![0u32; m2 * k2];
    for v in &mut w_mp_bf16 {
        let r = splitmix64_next(&mut rng);
        *v = match r % 32 {
            0..=5 => 0u32,
            6 => 0x8000u32,
            7 => (((r >> 8) as u32 & 1) << 15) | ((r >> 16) as u32 & 0x7F).max(1),
            _ => {
                let s = ((r >> 7) & 1) as u32;
                let e = 114u32 + (((r >> 12) as u32) % 16);
                let m = ((r >> 24) as u32) & 0x7F;
                (s << 15) | (e << 7) | m
            }
        };
    }
    let mut x_mp_bf16 = vec![0i8; k2 * n2];
    for v in &mut x_mp_bf16 {
        *v = ((splitmix64_next(&mut rng) % 255) as i32 - 127) as i8;
    }

    let (m3, n3, k3) = (64usize, 64usize, 128usize);
    let mut w_mp_f32 = vec![0u32; m3 * k3];
    for v in &mut w_mp_f32 {
        let r = splitmix64_next(&mut rng);
        *v = match r % 32 {
            0..=7 => 0u32,
            8 => 0x8000_0000u32,
            9 => (((r >> 8) as u32 & 1) << 31) | ((r >> 16) as u32 & 0x007F_FFFF).max(1),
            _ => {
                let s = ((r >> 7) & 1) as u32;
                let e = 116u32 + (((r >> 12) as u32) % 14);
                let m = ((r >> 24) as u32) & 0x007F_FFFF;
                (s << 31) | (e << 23) | m
            }
        };
    }
    let mut x_mp_f32 = vec![0i8; k3 * n3];
    for v in &mut x_mp_f32 {
        *v = ((splitmix64_next(&mut rng) % 255) as i32 - 127) as i8;
    }

    (
        bf16_vec,
        f32_vec,
        (w_exact, x_exact),
        (w_mp_bf16, x_mp_bf16),
        (w_mp_f32, x_mp_f32),
    )
}

/// Build the `[32768, 3840]` `BF16` `ExactFunnel` vocabulary fixture and exact `f64` greedy-argmax oracle.
///
/// Used by: `prepare_shared_verify_fixtures`.
/// Calls: `splitmix64_next`, `pack_activations_i8_colmajor`, `ldexp_f32`, `pack_native_bf16_pairs`,
/// `bf16_to_f64`, `pack_exact_funnel_matrix_u32`.
#[allow(clippy::type_complexity)]
fn build_vocab32k_funnel_bf16_fixture() -> (
    ExactFunnelMatrix,
    Vec<u32>,
    Vec<i8>,
    Vec<u32>,
    Vec<f32>,
    Vec<usize>,
    usize,
    usize,
    usize,
    i32,
) {
    let (m, n, k) = (32768usize, 32usize, 3840usize);
    let act_exp = -7i32;

    let mut x_i8 = vec![0i8; k * n];
    let mut rng_x = 0x51A7_E023_9876_5432u64;
    for val in &mut x_i8 {
        let v = ((splitmix64_next(&mut rng_x) % 241) as i32) - 120;
        *val = if v == 0 { 17 } else { v as i8 };
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();

    let mut winner_rows = vec![0usize; n];
    for (col, wrow) in winner_rows.iter_mut().enumerate() {
        *wrow = (col * 997 + 137) % m;
    }

    let mut w_u32 = vec![0u32; m * k];
    w_u32
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, row_slice)| {
            let mut rng =
                0x9988_7766_5544_3322u64 ^ ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for item in row_slice.iter_mut().take(k) {
                let r = splitmix64_next(&mut rng);
                *item = match r % 16 {
                    0..=2 => 0u32,
                    3 => 0x8000u32,
                    _ => {
                        let s = ((r >> 3) & 1) as u32;
                        let e = 121u32 + (((r >> 8) as u32) % 6);
                        let mt = ((r >> 16) as u32) & 0x7F;
                        (s << 15) | (e << 7) | mt
                    }
                };
            }
            for (col, &wrow) in winner_rows.iter().enumerate() {
                if row == wrow {
                    let k_start = (col * 96) % (k - 128);
                    for kk in k_start..(k_start + 128) {
                        let xv = x_i8[kk * n + col];
                        let sign = if xv < 0 { 1u32 } else { 0u32 };
                        row_slice[kk] = (sign << 15) | (127u32 << 7) | ((kk as u32 * 5) & 0x7F);
                    }
                }
            }
        });

    let raw_u16: Vec<u16> = w_u32.iter().map(|&v| v as u16).collect();
    let nat_pairs = pack_native_bf16_pairs(&raw_u16);
    drop(raw_u16);

    let true_argmax: Vec<usize> = {
        let mut best_scores = vec![f64::NEG_INFINITY; n];
        let mut best_rows = vec![0usize; n];
        let row_best: Vec<Vec<(usize, f64)>> = (0..m)
            .into_par_iter()
            .map(|row| {
                let row_slice = &w_u32[row * k..(row + 1) * k];
                let mut cols = Vec::with_capacity(n);
                for col in 0..n {
                    let mut sum = 0.0f64;
                    for kk in 0..k {
                        let wv = bf16_to_f64(row_slice[kk] as u16);
                        let xv = ldexp_f32(x_i8[kk * n + col] as f32, act_exp) as f64;
                        sum += wv * xv;
                    }
                    cols.push((row, sum));
                }
                cols
            })
            .collect();
        for cols in row_best {
            for (col, (row, s)) in cols.into_iter().enumerate() {
                if s > best_scores[col] {
                    best_scores[col] = s;
                    best_rows[col] = row;
                }
            }
        }
        best_rows
    };

    let funnel = pack_exact_funnel_matrix_u32(FloatFormat::BF16, &w_u32, m, k);
    (
        funnel,
        nat_pairs,
        x_i8,
        x_col,
        x0_f32,
        true_argmax,
        m,
        n,
        k,
        act_exp,
    )
}

/// Build the `[4096, 2048]` `FP32` `ExactFunnel` vocabulary fixture and exact `f64` greedy-argmax oracle.
///
/// Used by: `prepare_shared_verify_fixtures`.
/// Calls: `splitmix64_next`, `pack_activations_i8_colmajor`, `ldexp_f32`, `pack_exact_funnel_matrix_u32`.
#[allow(clippy::type_complexity)]
fn build_fp32_funnel_fixture() -> (
    ExactFunnelMatrix,
    Vec<u32>,
    Vec<f32>,
    Vec<usize>,
    usize,
    usize,
    usize,
    i32,
) {
    let (m, n, k) = (4096usize, 32usize, 2048usize);
    let act_exp = -7i32;

    let mut x_i8 = vec![0i8; k * n];
    let mut rng_x = 0x1357_9BDF_2468_ACE0u64;
    for val in &mut x_i8 {
        let v = ((splitmix64_next(&mut rng_x) % 241) as i32) - 120;
        *val = if v == 0 { 11 } else { v as i8 };
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();

    let mut w_u32 = vec![0u32; m * k];
    w_u32
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, row_slice)| {
            let mut rng =
                0xAA55_1234_5678_9ABCu64 ^ ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for item in row_slice.iter_mut().take(k) {
                let r = splitmix64_next(&mut rng);
                let sign = ((r >> 4) & 1) as u32;
                let e = 120u32 + (((r >> 8) as u32) % 6);
                let mt = ((r >> 16) as u32) & 0x007F_FFFF;
                *item = (sign << 31) | (e << 23) | mt;
            }
            for col in 0..n {
                if row == (col * 127 + 19) % m {
                    let k_start = (col * 64) % (k - 96);
                    for kk in k_start..(k_start + 96) {
                        let sign = if x_i8[kk * n + col] < 0 { 1u32 } else { 0u32 };
                        row_slice[kk] =
                            (sign << 31) | (127u32 << 23) | ((kk as u32 * 4099) & 0x007F_FFFF);
                    }
                }
            }
        });

    let true_argmax: Vec<usize> = {
        let mut best_scores = vec![f64::NEG_INFINITY; n];
        let mut best_rows = vec![0usize; n];
        let rows: Vec<Vec<f64>> = (0..m)
            .into_par_iter()
            .map(|row| {
                let rs = &w_u32[row * k..(row + 1) * k];
                let mut sums = vec![0.0f64; n];
                for kk in 0..k {
                    let wv = f32::from_bits(rs[kk]) as f64;
                    for col in 0..n {
                        sums[col] += wv * (ldexp_f32(x_i8[kk * n + col] as f32, act_exp) as f64);
                    }
                }
                sums
            })
            .collect();
        for (row, sums) in rows.into_iter().enumerate() {
            for col in 0..n {
                if sums[col] > best_scores[col] {
                    best_scores[col] = sums[col];
                    best_rows[col] = row;
                }
            }
        }
        best_rows
    };

    let funnel = pack_exact_funnel_matrix_u32(FloatFormat::F32, &w_u32, m, k);
    (funnel, x_col, x0_f32, true_argmax, m, n, k, act_exp)
}

/// Build the `[2048, 2048]` `FP64` `ExactFunnel` vocabulary fixture and exact `f64` greedy-argmax oracle.
///
/// Used by: `prepare_shared_verify_fixtures`.
/// Calls: `splitmix64_next`, `pack_activations_i8_colmajor`, `ldexp_f32`, `pack_exact_funnel_matrix`.
#[allow(clippy::type_complexity)]
fn build_fp64_funnel_fixture() -> (
    ExactFunnelMatrix,
    Vec<u32>,
    Vec<f32>,
    Vec<usize>,
    usize,
    usize,
    usize,
    i32,
) {
    let (m, n, k) = (2048usize, 32usize, 2048usize);
    let act_exp = -7i32;

    let mut x_i8 = vec![0i8; k * n];
    let mut rng_x = 0xFEDC_BA98_7654_3210u64;
    for val in &mut x_i8 {
        let v = ((splitmix64_next(&mut rng_x) % 241) as i32) - 120;
        *val = if v == 0 { 13 } else { v as i8 };
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();

    let mut w_f64 = vec![0u64; m * k];
    w_f64
        .par_chunks_mut(k)
        .enumerate()
        .for_each(|(row, row_slice)| {
            let mut rng =
                0x3141_5926_5358_9793u64 ^ ((row as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
            for item in row_slice.iter_mut().take(k) {
                let r = splitmix64_next(&mut rng);
                let sign = (r >> 63) & 1;
                let exp = 1016u64 + ((r >> 8) % 6);
                let mant = r & ((1u64 << 52) - 1);
                *item = (sign << 63) | (exp << 52) | mant;
            }
            for col in 0..n {
                if row == (col * 61 + 7) % m {
                    let k_start = (col * 64) % (k - 96);
                    for kk in k_start..(k_start + 96) {
                        let sign = if x_i8[kk * n + col] < 0 { 1u64 } else { 0u64 };
                        row_slice[kk] = (sign << 63) | (1023u64 << 52) | ((kk as u64) << 40);
                    }
                }
            }
        });

    let true_argmax: Vec<usize> = {
        let mut best_scores = vec![f64::NEG_INFINITY; n];
        let mut best_rows = vec![0usize; n];
        let rows: Vec<Vec<f64>> = (0..m)
            .into_par_iter()
            .map(|row| {
                let rs = &w_f64[row * k..(row + 1) * k];
                let mut sums = vec![0.0f64; n];
                for kk in 0..k {
                    let wv = f64::from_bits(rs[kk]);
                    for col in 0..n {
                        sums[col] += wv * (ldexp_f32(x_i8[kk * n + col] as f32, act_exp) as f64);
                    }
                }
                sums
            })
            .collect();
        for (row, sums) in rows.into_iter().enumerate() {
            for col in 0..n {
                if sums[col] > best_scores[col] {
                    best_scores[col] = sums[col];
                    best_rows[col] = row;
                }
            }
        }
        best_rows
    };

    let mut raw_bytes = Vec::with_capacity(w_f64.len() * 8);
    for &bits in &w_f64 {
        raw_bytes.extend_from_slice(&bits.to_le_bytes());
    }
    let funnel = pack_exact_funnel_matrix(FloatFormat::F64, &raw_bytes, m, k);
    (funnel, x_col, x0_f32, true_argmax, m, n, k, act_exp)
}

/// Build `[2048, 2048]` `NVFP4` (`N = 64`) and full-cascade `BF16` fixtures including `Q = +-2040` centered-split edge cases.
///
/// Used by: `prepare_shared_verify_fixtures`.
/// Calls: `splitmix64_next`, `pack_activations_i8_colmajor`, `ldexp_f32`, `pack_direct_nvfp4_matrix`,
/// `f64_to_bf16_bits`, `pack_full_bf16_for_gpu_gemm`, `pack_native_bf16_pairs`.
#[allow(clippy::type_complexity)]
fn build_nvfp4_and_bf16_2048_fixtures() -> (
    DirectNvfp4Matrix,
    Vec<u32>,
    Vec<f32>,
    FullBf16GpuBuffers,
    Vec<u32>,
    Vec<u32>,
    Vec<i8>,
    usize,
    usize,
    usize,
    i32,
) {
    let (m, n, k) = (2048usize, 64usize, 2048usize);
    let act_exp = -6i32;

    let mut rng = 0xBEEF_CAFE_BABE_1234u64;
    let mut x_i8 = vec![0i8; k * n];
    for val in &mut x_i8 {
        *val = ((splitmix64_next(&mut rng) % 255) as i32 - 127) as i8;
    }
    let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
    let x0_f32: Vec<f32> = (0..k)
        .map(|kk| ldexp_f32(x_i8[kk * n] as f32, act_exp))
        .collect();

    let mut w_nvfp4_packed_u8 = vec![0u8; m * (k / 2)];
    for byte in &mut w_nvfp4_packed_u8 {
        *byte = (splitmix64_next(&mut rng) & 0xFF) as u8;
    }
    let valid_e4m3_scales: [u8; 8] = [0x28, 0x30, 0x38, 0x3C, 0x40, 0x44, 0x48, 0x4C];
    let mut w_scales_e4m3 = vec![0u8; m * (k / 16)];
    for sc in &mut w_scales_e4m3 {
        let idx = (splitmix64_next(&mut rng) as usize) % valid_e4m3_scales.len();
        *sc = valid_e4m3_scales[idx];
    }
    let nvfp4 = pack_direct_nvfp4_matrix(&w_nvfp4_packed_u8, &w_scales_e4m3, 0.25f32, m, k);

    let mut w_bf16_u16 = vec![0u16; m * k];
    for (idx, val) in w_bf16_u16.iter_mut().enumerate() {
        let r = splitmix64_next(&mut rng);
        *val = match r % 32 {
            0..=3 => 0u16,
            4 => 0x8000u16,
            5 => (((r >> 8) as u16 & 1) << 15) | (((r >> 16) as u16 & 0x7F).max(1)),
            _ => {
                let s = ((r >> 7) & 1) as u16;
                let e = 120u16 + (((r >> 12) as u16) % 8);
                let mt = ((r >> 24) as u16) & 0x7F;
                if idx % 1021 == 0 {
                    f64_to_bf16_bits(if s == 1 { -1.9921875 } else { 1.9921875 })
                } else {
                    (s << 15) | (e << 7) | mt
                }
            }
        };
    }
    let w_bf16_u32: Vec<u32> = w_bf16_u16.iter().map(|&v| v as u32).collect();
    let tcas_full_bf16 = pack_full_bf16_for_gpu_gemm(&w_bf16_u16, m, k);
    let nat_bf16_pairs = pack_native_bf16_pairs(&w_bf16_u16);

    (
        nvfp4,
        x_col,
        x0_f32,
        tcas_full_bf16,
        nat_bf16_pairs,
        w_bf16_u32,
        x_i8,
        m,
        n,
        k,
        act_exp,
    )
}

/// Construct all shared deterministic fixtures and compute their CPU and `f64` reference outputs once.
///
/// Used by: `run_gpu_verify_suite`.
/// Calls: `build_gpu_test_vectors`, `build_vocab32k_funnel_bf16_fixture`, `build_fp32_funnel_fixture`,
/// `build_fp64_funnel_fixture`, `build_nvfp4_and_bf16_2048_fixtures`, and CPU reference kernels.
fn prepare_shared_verify_fixtures() -> PreparedGpuVerifyFixtures {
    let (
        bf16_vec,
        f32_vec,
        (w_exact, x_exact),
        (w_mp_bf16, x_mp_bf16),
        (w_mp_f32, x_mp_f32),
    ) = build_gpu_test_vectors();

    let bf16_gpu_bufs = pack_bf16_for_gpu_dequant(&bf16_vec);
    let f32_gpu_bufs = pack_f32_for_gpu_dequant(&f32_vec);

    let act_exp = -6i32;
    let gemm1_bufs = pack_matrix_for_gpu_gemm(FloatFormat::BF16, &w_exact, 64, 64, act_exp);
    let x1_col = pack_activations_i8_colmajor(&x_exact, 64, 64);
    let ref1_cpu = cpu_octave_2of4_clz_sparse_int4_gemm(&gemm1_bufs, &x1_col, 64, act_exp);
    let ref1_fp64 =
        cpu_fp64_reference_gemm(FloatFormat::BF16, &w_exact, &x_exact, 64, 64, 64, act_exp);

    let gemm2_bufs = pack_matrix_for_gpu_gemm(FloatFormat::BF16, &w_mp_bf16, 128, 256, act_exp);
    let x2_col = pack_activations_i8_colmajor(&x_mp_bf16, 256, 64);
    let ref2_cpu = cpu_octave_2of4_clz_sparse_int4_gemm(&gemm2_bufs, &x2_col, 64, act_exp);
    let ref2_fp64 =
        cpu_fp64_reference_gemm(FloatFormat::BF16, &w_mp_bf16, &x_mp_bf16, 128, 64, 256, act_exp);

    let gemm3_bufs = pack_matrix_for_gpu_gemm(FloatFormat::F32, &w_mp_f32, 64, 128, act_exp);
    let x3_col = pack_activations_i8_colmajor(&x_mp_f32, 128, 64);
    let ref3_cpu = cpu_octave_2of4_clz_sparse_int4_gemm(&gemm3_bufs, &x3_col, 64, act_exp);
    let ref3_fp64 =
        cpu_fp64_reference_gemm(FloatFormat::F32, &w_mp_f32, &x_mp_f32, 64, 64, 128, act_exp);

    let (
        v32k_funnel,
        v32k_nat_pairs,
        _v32k_x_i8,
        v32k_x_col,
        v32k_x0_f32,
        v32k_true_argmax,
        gm,
        gn,
        gk,
        g_act_exp,
    ) = build_vocab32k_funnel_bf16_fixture();
    let v32k_nat_gemv_cpu = cpu_native_bf16_gemv_f32(&v32k_nat_pairs, &v32k_x0_f32, gm, gk);
    let v32k_nat_gemm_cpu =
        cpu_native_bf16_gemm_f32(&v32k_nat_pairs, &v32k_x_col, gm, gn, gk, g_act_exp);
    let v32k_funnel_gemv_cpu = cpu_funnel_gemv_f32(&v32k_funnel, &v32k_x0_f32);

    let (fp32_funnel, fp32_x_col, fp32_x0_f32, fp32_true_argmax, f32_m, f32_n, f32_k, f32_act_exp) =
        build_fp32_funnel_fixture();
    let fp32_funnel_gemv_cpu = cpu_funnel_gemv_f32(&fp32_funnel, &fp32_x0_f32);

    let (fp64_funnel, fp64_x_col, fp64_x0_f32, fp64_true_argmax, f64_m, f64_n, f64_k, f64_act_exp) =
        build_fp64_funnel_fixture();
    let fp64_funnel_gemv_cpu = cpu_funnel_gemv_f32(&fp64_funnel, &fp64_x0_f32);
    let _fp64_row0_recon = fp64_funnel.reconstruct_row_f64(0);
    let fp64_x0_f64: Vec<f64> = fp64_x0_f32.iter().map(|&v| v as f64).collect();
    let _fp64_row0_eval = fp64_funnel.eval_row_exact_f64(0, &fp64_x0_f64);

    let (
        nvfp4_mat,
        nv_x_col,
        nv_x0_f32,
        tcas_full_bf16,
        nat_2048_pairs,
        w_2048_bf16_u32,
        x_2048_i8,
        m2k,
        n2k,
        k2k,
        act_2k,
    ) = build_nvfp4_and_bf16_2048_fixtures();
    let nv_gemv_cpu = cpu_nvfp4_inreg_gemv_f32(&nvfp4_mat, &nv_x0_f32);
    let nv_gemm_cpu = cpu_nvfp4_inreg_gemm_f32(&nvfp4_mat, &nv_x_col, n2k, act_2k);
    let nat_2048_gemv_cpu = cpu_native_bf16_gemv_f32(&nat_2048_pairs, &nv_x0_f32, m2k, k2k);
    let nat_2048_gemm_cpu =
        cpu_native_bf16_gemm_f32(&nat_2048_pairs, &nv_x_col, m2k, n2k, k2k, act_2k);
    let full_2048_cpu = cpu_full_bf16_gemm_f32(&tcas_full_bf16, &nv_x_col, n2k, act_2k);
    let full_2048_fp64 = cpu_fp64_reference_gemm(
        FloatFormat::BF16,
        &w_2048_bf16_u32,
        &x_2048_i8,
        m2k,
        n2k,
        k2k,
        act_2k,
    );

    PreparedGpuVerifyFixtures {
        bf16_vec,
        f32_vec,
        bf16_gpu_bufs,
        f32_gpu_bufs,
        act_exp,
        gemm1_bufs,
        x1_col,
        ref1_cpu,
        ref1_fp64,
        gemm2_bufs,
        x2_col,
        ref2_cpu,
        ref2_fp64,
        gemm3_bufs,
        x3_col,
        ref3_cpu,
        ref3_fp64,
        vocab32k_funnel: v32k_funnel,
        vocab32k_nat_pairs: v32k_nat_pairs,
        vocab32k_x_col: v32k_x_col,
        vocab32k_x0_f32: v32k_x0_f32,
        vocab32k_true_argmax: v32k_true_argmax,
        gemm_m: gm,
        gemm_n: gn,
        gemm_k: gk,
        gemm_act_exp: g_act_exp,
        vocab32k_nat_gemv_cpu: v32k_nat_gemv_cpu,
        vocab32k_nat_gemm_cpu: v32k_nat_gemm_cpu,
        vocab32k_funnel_gemv_cpu: v32k_funnel_gemv_cpu,
        fp32_funnel,
        fp32_x_col,
        fp32_x0_f32,
        fp32_true_argmax,
        f32_m,
        f32_n,
        f32_k,
        f32_act_exp,
        fp32_funnel_gemv_cpu,
        fp64_funnel,
        fp64_x_col,
        fp64_x0_f32,
        fp64_true_argmax,
        f64_m,
        f64_n,
        f64_k,
        f64_act_exp,
        fp64_funnel_gemv_cpu,
        nvfp4_mat,
        nv_x_col,
        nv_x0_f32,
        tcas_full_bf16,
        nat_2048_pairs,
        m2k,
        n2k,
        k2k,
        act_2k,
        nv_gemv_cpu,
        nv_gemm_cpu,
        nat_2048_gemv_cpu,
        nat_2048_gemm_cpu,
        full_2048_cpu,
        full_2048_fp64,
    }
}

/// Run the full GPU numerical parity and throughput suite across `"hip"`, `"vulkan"`, or `"both"` / `"all"`.
///
/// Exactness: Returns `Ok(GpuVerifySuiteReport)` only when every requested backend passes 100% of
/// bitwise, unit-in-the-last-place (`ULP`), greedy-argmax divergence, and `VRAM`-reduction gates
/// via `crate::backends::traits::GpuVerifyBackend`; returns `Err` with pretty-printed JSON diagnostics otherwise.
///
/// Used by: `crate::cli::commands_bench::run_gpu_verify` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `prepare_shared_verify_fixtures`, `HipBackend::new`, `VulkanBackend::new`,
/// `run_single_backend_verification`.
pub fn run_gpu_verify_suite(backend_filter: &str) -> Result<GpuVerifySuiteReport, String> {
    let want_hip = backend_filter == "hip" || backend_filter == "both" || backend_filter == "all";
    let want_vulkan =
        backend_filter == "vulkan" || backend_filter == "both" || backend_filter == "all";
    if !want_hip && !want_vulkan {
        return Err(format!(
            "invalid --backend '{}': expected 'hip', 'vulkan', or 'both'",
            backend_filter
        ));
    }

    let fx = prepare_shared_verify_fixtures();
    let mut results = Vec::new();
    let warmup = 3usize;
    let iters = 15usize;

    if want_hip {
        let hip = HipBackend::new()?;
        results.push(run_single_backend_verification(&hip, &fx, warmup, iters)?);
    }

    if want_vulkan {
        let vk = VulkanBackend::new()?;
        results.push(run_single_backend_verification(&vk, &fx, warmup, iters)?);
    }

    let all_ok = !results.is_empty() && results.iter().all(|r| r.all_checks_passed);
    let report = GpuVerifySuiteReport {
        project: "bitlock".to_string(),
        authors: "BitLock Maintainers & Contributors (Apache-2.0)".to_string(),
        all_backends_passed: all_ok,
        results,
    };

    if !all_ok {
        return Err(format!(
            "gpu-verify failed: {}",
            serde_json::to_string_pretty(&report).unwrap_or_default()
        ));
    }
    Ok(report)
}
