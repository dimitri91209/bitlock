// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backend-neutral GPU verification report schemas and generic `GpuVerifyBackend` runner
//! (`engine/src/verification/backend_bench_runner.rs`).
//!
//! Defines the JSON-serializable report schemas (`KernelBenchReport`, `ExactFunnelVerifyReport`,
//! `FullBf16VerifyReport`, `GreedyTokenDivergenceReport`, `BackendVerifyResult`,
//! `GpuVerifySuiteReport`) and executes the complete verification and benchmark sequence generically
//! over any `B: crate::backends::traits::GpuVerifyBackend` (`HipBackend` or `VulkanBackend`),
//! eliminating per-backend driver wrapper structs and duplicated benchmark methods.
//!
//! Used by: `crate::verification::gpu_verify_suite`, `crate::lib`, `crate::cli::commands_bench`,
//! and `engine/tests/exhaustive_parity.rs`.
//! Calls: `crate::backends::traits::{GpuLaunchTiming, GpuVerifyBackend}`,
//! `crate::common::hardware_specs::{effective_gbps, gemm_tflops}`, `crate::codec`, and `crate::backends::cpu`.

use crate::backends::cpu::{
    compare_f32_slices_ulp, exact_funnel_patch_gemm, exact_funnel_patch_gemv, ParityMetrics,
};
use crate::backends::traits::{GpuLaunchTiming, GpuVerifyBackend};
use crate::codec::{
    DirectNvfp4Matrix, GpuDequantBuffersBf16, GpuDequantBuffersF32, GpuGemmBuffers,
    FullBf16GpuBuffers, ExactFunnelMatrix,
};
use crate::common::hardware_specs::{effective_gbps, gemm_tflops};
use serde::{Deserialize, Serialize};

/// Per-kernel benchmark and numerical parity summary comparing GPU output against CPU reference output.
///
/// Exactness: Preserves the exact JSON field schema and IEEE-754 64-bit millisecond / bandwidth /
/// throughput metrics emitted by `bitlock gpu-verify`.
///
/// Used by: `BackendVerifyResult` and `run_single_backend_verification`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KernelBenchReport {
    pub shape: String,
    pub vs_cpu: ParityMetrics,
    pub kernel_ms: f64,
    pub h2d_ms: f64,
    pub d2h_ms: f64,
    pub effective_gbps: f64,
    pub tflops: f64,
    pub vram_bytes: usize,
    pub native_vram_bytes: usize,
    pub vram_reduction_pct: f64,
    pub speedup_vs_native_bf16: f64,
}

/// Verification report for Two-Plane `ExactFunnel` vocabulary projections (`Plane-A` GPU + `Plane-B` host patch).
///
/// Exactness: Tracks greedy top-1 token divergence counts (`0` required across `GEMV` and `GEMM`),
/// Plane-B survivor rates, and exact Plane-A Video Random-Access Memory (`VRAM`) byte savings.
///
/// Used by: `BackendVerifyResult` and `run_single_backend_verification`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExactFunnelVerifyReport {
    pub shape: String,
    pub dtype: String,
    pub num_tokens: usize,
    pub gemv_plane_a_vs_cpu: ParityMetrics,
    pub gemv_greedy_divergences: usize,
    pub gemm_greedy_divergences: usize,
    pub gemv_plane_b_survivor_count: usize,
    pub gemm_plane_b_survivor_count: usize,
    pub gemm_plane_b_survivor_rate: f64,
    pub vram_plane_a_bytes: usize,
    pub native_vram_bytes: usize,
    pub vram_bits_per_weight: f64,
    pub native_bits_per_weight: f64,
    pub vram_reduction_pct: f64,
    pub gemv_kernel_ms: f64,
    pub gemm_kernel_ms: f64,
    pub gemv_speedup_vs_native_bf16: Option<f64>,
    pub gemm_speedup_vs_native_bf16: Option<f64>,
    pub passed: bool,
}

/// Verification report for full lossless 16-bit brain-float (`BF16`) cascade general matrix-matrix multiplication.
///
/// Exactness: Compares GPU full-cascade output against CPU integer-cascade, CPU native `BF16`, and
/// IEEE-754 64-bit (`f64`) reference outputs alongside `VRAM` byte counts and kernel timings.
///
/// Used by: `BackendVerifyResult` and `run_single_backend_verification`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FullBf16VerifyReport {
    pub shape: String,
    pub vs_cpu: ParityMetrics,
    pub vs_native_bf16_cpu: ParityMetrics,
    pub vs_fp64: ParityMetrics,
    pub kernel_ms: f64,
    pub h2d_ms: f64,
    pub d2h_ms: f64,
    pub vram_bytes: usize,
    pub native_vram_bytes: usize,
    pub speedup_vs_native_bf16: f64,
    pub passed: bool,
}

/// Aggregate greedy-argmax token divergence summary across `BF16`, `FP32`, and `FP64` `ExactFunnel` vocabularies.
///
/// Exactness: Certifies `divergences == 0` across all single-token (`GEMV`) and multi-token (`GEMM`) columns.
///
/// Used by: `BackendVerifyResult` and `run_single_backend_verification`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GreedyTokenDivergenceReport {
    pub divergences: usize,
    pub total_tokens: usize,
    pub rate: f64,
    pub bf16_vocab32k_32768x3840: String,
    pub fp32: String,
    pub fp64: String,
}

/// Complete verification and throughput result for a single GPU backend (`"hip"` or `"vulkan"`).
///
/// Exactness: Preserves 100% identical field names and serialization layout for `BENCHMARK_AND_PARITY_REPORT.json`
/// and `bitlock gpu-verify`.
///
/// Used by: `GpuVerifySuiteReport` and `run_single_backend_verification`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BackendVerifyResult {
    pub backend: String,
    pub device_name: String,
    pub driver_or_arch_info: String,
    pub bf16_clz_dequant_tested_patterns: usize,
    pub bf16_clz_dequant_bit_mismatches: usize,
    pub bf16_clz_dequant_ms: f64,
    pub f32_clz_dequant_tested_patterns: usize,
    pub f32_clz_dequant_bit_mismatches: usize,
    pub f32_clz_dequant_ms: f64,
    pub exact_tile_gemm_64x64x64_vs_fp64: ParityMetrics,
    pub exact_tile_gemm_64x64x64_vs_cpu: ParityMetrics,
    pub exact_tile_gemm_ms: f64,
    pub multipass_gemm_128x64x256_bf16_vs_cpu: ParityMetrics,
    pub multipass_gemm_128x64x256_bf16_vs_fp64: ParityMetrics,
    pub multipass_gemm_bf16_ms: f64,
    pub multipass_gemm_64x64x128_f32_vs_cpu: ParityMetrics,
    pub multipass_gemm_64x64x128_f32_vs_fp64: ParityMetrics,
    pub multipass_gemm_f32_ms: f64,
    pub native_bf16_gemm_ms: f64,
    pub native_bf16_gemv_ms: f64,
    pub tcas_plane_a_vocab32k_gemm_ms: f64,
    pub tcas_funnel_vocab32k_gemv_ms: f64,
    pub nvfp4_inreg_gemm_ms: f64,
    pub nvfp4_inreg_gemv_ms: f64,
    pub tcas_full_bf16_2048_gemm_ms: f64,
    pub speedup_tcas_plane_a_vs_native_bf16_gemm: f64,
    pub speedup_tcas_funnel_vs_native_bf16_gemv: f64,
    pub speedup_nvfp4_vs_native_bf16_gemm: f64,
    pub speedup_nvfp4_vs_native_bf16_gemv: f64,
    pub speedup_tcas_full_vs_native_bf16_gemm: f64,
    pub greedy_token_divergence: GreedyTokenDivergenceReport,
    pub native_bf16_vocab32k_gemv: KernelBenchReport,
    pub native_bf16_vocab32k_gemm: KernelBenchReport,
    pub native_bf16_2048_gemv: KernelBenchReport,
    pub native_bf16_2048_gemm: KernelBenchReport,
    pub nvfp4_inreg_gemv: KernelBenchReport,
    pub nvfp4_inreg_gemm: KernelBenchReport,
    pub tcas_exact_funnel_bf16_vocab32k: ExactFunnelVerifyReport,
    pub tcas_exact_funnel_fp32: ExactFunnelVerifyReport,
    pub tcas_exact_funnel_fp64: ExactFunnelVerifyReport,
    pub tcas_full_cascade_bf16_2048x2048: FullBf16VerifyReport,
    pub all_checks_passed: bool,
}

/// Top-level multi-backend GPU verification suite report emitted by `bitlock gpu-verify`.
///
/// Exactness: Requires `all_backends_passed == true` across every requested backend.
///
/// Used by: `crate::verification::gpu_verify_suite::run_gpu_verify_suite`, `crate::cli::commands_bench`,
/// and `engine/tests/exhaustive_parity.rs`.
/// Calls: None (plain serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GpuVerifySuiteReport {
    pub project: String,
    pub authors: String,
    pub all_backends_passed: bool,
    pub results: Vec<BackendVerifyResult>,
}

/// Backward-compatible alias to the canonical `GpuLaunchTiming` stage-timing record in `backends::traits`.
///
/// Exactness: Identical `{ h2d_ms, kernel_ms, d2h_ms }` fields in `f64` milliseconds.
///
/// Used by: Callers referencing `BenchStageTimings` in `crate::verification::backend_bench_runner`.
/// Calls: None.
pub type BenchStageTimings = GpuLaunchTiming;

/// Precomputed deterministic test vectors, packed matrices, and CPU/FP64 reference outputs shared across backends.
///
/// Exactness: Built once by `crate::verification::gpu_verify_suite::prepare_shared_verify_fixtures` and
/// borrowed immutably by each GPU backend run so HIP and Vulkan evaluate bit-identical inputs and references.
///
/// Used by: `run_single_backend_verification` and `gpu_verify_suite::run_gpu_verify_suite`.
/// Calls: None (data container).
pub struct PreparedGpuVerifyFixtures {
    pub bf16_vec: Vec<u16>,
    pub f32_vec: Vec<u32>,
    pub bf16_gpu_bufs: GpuDequantBuffersBf16,
    pub f32_gpu_bufs: GpuDequantBuffersF32,
    pub act_exp: i32,
    pub gemm1_bufs: GpuGemmBuffers,
    pub x1_col: Vec<u32>,
    pub ref1_cpu: Vec<f32>,
    pub ref1_fp64: Vec<f32>,
    pub gemm2_bufs: GpuGemmBuffers,
    pub x2_col: Vec<u32>,
    pub ref2_cpu: Vec<f32>,
    pub ref2_fp64: Vec<f32>,
    pub gemm3_bufs: GpuGemmBuffers,
    pub x3_col: Vec<u32>,
    pub ref3_cpu: Vec<f32>,
    pub ref3_fp64: Vec<f32>,
    pub vocab32k_funnel: ExactFunnelMatrix,
    pub vocab32k_nat_pairs: Vec<u32>,
    pub vocab32k_x_col: Vec<u32>,
    pub vocab32k_x0_f32: Vec<f32>,
    pub vocab32k_true_argmax: Vec<usize>,
    pub gemm_m: usize,
    pub gemm_n: usize,
    pub gemm_k: usize,
    pub gemm_act_exp: i32,
    pub vocab32k_nat_gemv_cpu: Vec<f32>,
    pub vocab32k_nat_gemm_cpu: Vec<f32>,
    pub vocab32k_funnel_gemv_cpu: Vec<f32>,
    pub fp32_funnel: ExactFunnelMatrix,
    pub fp32_x_col: Vec<u32>,
    pub fp32_x0_f32: Vec<f32>,
    pub fp32_true_argmax: Vec<usize>,
    pub f32_m: usize,
    pub f32_n: usize,
    pub f32_k: usize,
    pub f32_act_exp: i32,
    pub fp32_funnel_gemv_cpu: Vec<f32>,
    pub fp64_funnel: ExactFunnelMatrix,
    pub fp64_x_col: Vec<u32>,
    pub fp64_x0_f32: Vec<f32>,
    pub fp64_true_argmax: Vec<usize>,
    pub f64_m: usize,
    pub f64_n: usize,
    pub f64_k: usize,
    pub f64_act_exp: i32,
    pub fp64_funnel_gemv_cpu: Vec<f32>,
    pub nvfp4_mat: DirectNvfp4Matrix,
    pub nv_x_col: Vec<u32>,
    pub nv_x0_f32: Vec<f32>,
    pub tcas_full_bf16: FullBf16GpuBuffers,
    pub nat_2048_pairs: Vec<u32>,
    pub m2k: usize,
    pub n2k: usize,
    pub k2k: usize,
    pub act_2k: i32,
    pub nv_gemv_cpu: Vec<f32>,
    pub nv_gemm_cpu: Vec<f32>,
    pub nat_2048_gemv_cpu: Vec<f32>,
    pub nat_2048_gemm_cpu: Vec<f32>,
    pub full_2048_cpu: Vec<f32>,
    pub full_2048_fp64: Vec<f32>,
}

/// Find the row index (`0..m`) attaining the strictly first maximum score in column `col` of row-major `[m, n]` `scores`.
///
/// Exactness: Uses strict `>` comparison from `row = 0` upward so tie-breaking matches deterministic greedy decoding.
///
/// Used by: `run_single_backend_verification` for multi-token greedy argmax verification.
/// Calls: None (linear scan).
fn argmax_col_f32_slice(scores: &[f32], m: usize, n: usize, col: usize) -> usize {
    let mut best_row = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for row in 0..m {
        let v = scores[row * n + col];
        if v > best_val {
            best_val = v;
            best_row = row;
        }
    }
    best_row
}

/// Find the element index attaining the strictly first maximum score in a 1D `scores` vector.
///
/// Exactness: Uses strict `>` comparison from index `0` upward so tie-breaking matches deterministic greedy decoding.
///
/// Used by: `run_single_backend_verification` for single-token (`GEMV`) greedy argmax verification.
/// Calls: None (linear scan).
fn argmax_vec_f32(scores: &[f32]) -> usize {
    let mut best_row = 0usize;
    let mut best_val = f32::NEG_INFINITY;
    for (row, &v) in scores.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_row = row;
        }
    }
    best_row
}

/// Execute all dequantization, sparse-INT4 `GEMM`, `ExactFunnel` (`BF16`/`FP32`/`FP64`), `NVFP4`, and
/// full-cascade `BF16` benchmarks generically on `drv` against `fx` and return `BackendVerifyResult`.
///
/// Exactness: Allocates one reusable benchmark workspace via `GpuVerifyBackend::create_bench_workspace`
/// and runs identical bitwise, unit-in-the-last-place (`ULP`), greedy-argmax divergence, and `VRAM`
/// reduction assertions across both AMD HIP and Vulkan.
///
/// Used by: `crate::verification::gpu_verify_suite::run_gpu_verify_suite`.
/// Calls: `GpuVerifyBackend` trait methods, `compare_f32_slices_ulp`, `exact_funnel_patch_gemv`,
/// `exact_funnel_patch_gemm`, `argmax_vec_f32`, `argmax_col_f32_slice`, `effective_gbps`, `gemm_tflops`.
pub fn run_single_backend_verification<B: GpuVerifyBackend>(
    drv: &B,
    fx: &PreparedGpuVerifyFixtures,
    warmup: usize,
    iters: usize,
) -> Result<BackendVerifyResult, String> {
    let mut ws = drv.create_bench_workspace()?;

    let (bf16_out, bf16_ms) = drv.dequant_bf16_verify(&fx.bf16_gpu_bufs)?;
    let bf16_mis = fx
        .bf16_vec
        .iter()
        .zip(bf16_out.iter())
        .filter(|(a, b)| a != b)
        .count();
    let (f32_out, f32_ms) = drv.dequant_f32_verify(&fx.f32_gpu_bufs)?;
    let f32_mis = fx
        .f32_vec
        .iter()
        .zip(f32_out.iter())
        .filter(|(a, b)| a != b)
        .count();

    let (c1, ms1) = drv.gemm_octave_2of4_clz_verify(&fx.gemm1_bufs, &fx.x1_col, 64, fx.act_exp)?;
    let p1_fp64 = compare_f32_slices_ulp(&c1, &fx.ref1_fp64);
    let p1_cpu = compare_f32_slices_ulp(&c1, &fx.ref1_cpu);

    let (c2, ms2) = drv.gemm_octave_2of4_clz_verify(&fx.gemm2_bufs, &fx.x2_col, 64, fx.act_exp)?;
    let p2_cpu = compare_f32_slices_ulp(&c2, &fx.ref2_cpu);
    let p2_fp64 = compare_f32_slices_ulp(&c2, &fx.ref2_fp64);

    let (c3, ms3) = drv.gemm_octave_2of4_clz_verify(&fx.gemm3_bufs, &fx.x3_col, 64, fx.act_exp)?;
    let p3_cpu = compare_f32_slices_ulp(&c3, &fx.ref3_cpu);
    let p3_fp64 = compare_f32_slices_ulp(&c3, &fx.ref3_fp64);

    // Vocab-32k [32768, 3840] Native BF16 + Two-Plane ExactFunnel
    let ((out_gn_gemv, t_gn_gemv), (out_gn_gemm, t_gn_gemm)) = drv.bench_native_bf16_pair(
        &mut ws,
        &fx.vocab32k_nat_pairs,
        &fx.vocab32k_x0_f32,
        &fx.vocab32k_x_col,
        fx.gemm_m,
        fx.gemm_n,
        fx.gemm_k,
        fx.gemm_act_exp,
        warmup,
        iters,
    )?;
    let p_gn_gemv = compare_f32_slices_ulp(&out_gn_gemv, &fx.vocab32k_nat_gemv_cpu);
    let p_gn_gemm = compare_f32_slices_ulp(&out_gn_gemm, &fx.vocab32k_nat_gemm_cpu);

    let ((out_gt_gemv, t_gt_gemv), (out_gt_gemm, t_gt_gemm)) = drv.bench_funnel_plane_a_pair(
        &mut ws,
        &fx.vocab32k_funnel,
        &fx.vocab32k_x0_f32,
        &fx.vocab32k_x_col,
        fx.gemm_m,
        fx.gemm_n,
        fx.gemm_k,
        fx.gemm_act_exp,
        warmup,
        iters,
    )?;
    let p_gt_gemv = compare_f32_slices_ulp(&out_gt_gemv, &fx.vocab32k_funnel_gemv_cpu);
    let (gt_patched_gemv, v32k_pb_gemv) =
        exact_funnel_patch_gemv(&fx.vocab32k_funnel, &out_gt_gemv, &fx.vocab32k_x0_f32);
    let (gt_patched_gemm, v32k_pb_gemm) = exact_funnel_patch_gemm(
        &fx.vocab32k_funnel,
        &out_gt_gemm,
        &fx.vocab32k_x_col,
        fx.gemm_n,
        fx.gemm_act_exp,
    );
    let v32k_gemv_div = usize::from(argmax_vec_f32(&gt_patched_gemv) != fx.vocab32k_true_argmax[0]);
    let v32k_gemm_div = (0..fx.gemm_n)
        .filter(|&c| argmax_col_f32_slice(&gt_patched_gemm, fx.gemm_m, fx.gemm_n, c) != fx.vocab32k_true_argmax[c])
        .count();

    // FP32 [4096, 2048] ExactFunnel
    let ((out_f32_gemv, t_f32_gemv), (out_f32_gemm, t_f32_gemm)) = drv.bench_funnel_plane_a_pair(
        &mut ws,
        &fx.fp32_funnel,
        &fx.fp32_x0_f32,
        &fx.fp32_x_col,
        fx.f32_m,
        fx.f32_n,
        fx.f32_k,
        fx.f32_act_exp,
        warmup,
        iters,
    )?;
    let p_f32_gemv = compare_f32_slices_ulp(&out_f32_gemv, &fx.fp32_funnel_gemv_cpu);
    let (f32_patched_gemv, f32_pb_gemv) =
        exact_funnel_patch_gemv(&fx.fp32_funnel, &out_f32_gemv, &fx.fp32_x0_f32);
    let (f32_patched_gemm, f32_pb_gemm) = exact_funnel_patch_gemm(
        &fx.fp32_funnel,
        &out_f32_gemm,
        &fx.fp32_x_col,
        fx.f32_n,
        fx.f32_act_exp,
    );
    let f32_gemv_div = usize::from(argmax_vec_f32(&f32_patched_gemv) != fx.fp32_true_argmax[0]);
    let f32_gemm_div = (0..fx.f32_n)
        .filter(|&c| {
            argmax_col_f32_slice(&f32_patched_gemm, fx.f32_m, fx.f32_n, c) != fx.fp32_true_argmax[c]
        })
        .count();

    // FP64 [2048, 2048] ExactFunnel
    let ((out_f64_gemv, t_f64_gemv), (out_f64_gemm, t_f64_gemm)) = drv.bench_funnel_plane_a_pair(
        &mut ws,
        &fx.fp64_funnel,
        &fx.fp64_x0_f32,
        &fx.fp64_x_col,
        fx.f64_m,
        fx.f64_n,
        fx.f64_k,
        fx.f64_act_exp,
        warmup,
        iters,
    )?;
    let p_f64_gemv = compare_f32_slices_ulp(&out_f64_gemv, &fx.fp64_funnel_gemv_cpu);
    let (f64_patched_gemv, f64_pb_gemv) =
        exact_funnel_patch_gemv(&fx.fp64_funnel, &out_f64_gemv, &fx.fp64_x0_f32);
    let (f64_patched_gemm, f64_pb_gemm) = exact_funnel_patch_gemm(
        &fx.fp64_funnel,
        &out_f64_gemm,
        &fx.fp64_x_col,
        fx.f64_n,
        fx.f64_act_exp,
    );
    let f64_gemv_div = usize::from(argmax_vec_f32(&f64_patched_gemv) != fx.fp64_true_argmax[0]);
    let f64_gemm_div = (0..fx.f64_n)
        .filter(|&c| {
            argmax_col_f32_slice(&f64_patched_gemm, fx.f64_m, fx.f64_n, c) != fx.fp64_true_argmax[c]
        })
        .count();

    // 2048x2048 Native BF16 + NVFP4 In-Register + Multi-Tier Full-Cascade BF16
    let ((out_n2k_gemv, t_n2k_gemv), (out_n2k_gemm, t_n2k_gemm)) = drv.bench_native_bf16_pair(
        &mut ws,
        &fx.nat_2048_pairs,
        &fx.nv_x0_f32,
        &fx.nv_x_col,
        fx.m2k,
        fx.n2k,
        fx.k2k,
        fx.act_2k,
        warmup,
        iters,
    )?;
    let p_n2k_gemv = compare_f32_slices_ulp(&out_n2k_gemv, &fx.nat_2048_gemv_cpu);
    let p_n2k_gemm = compare_f32_slices_ulp(&out_n2k_gemm, &fx.nat_2048_gemm_cpu);

    let ((out_nv_gemv, t_nv_gemv), (out_nv_gemm, t_nv_gemm), nv_vram_bytes) = drv.bench_nvfp4_pair(
        &mut ws,
        &fx.nvfp4_mat,
        &fx.nv_x0_f32,
        &fx.nv_x_col,
        fx.m2k,
        fx.n2k,
        fx.k2k,
        fx.act_2k,
        warmup,
        iters,
    )?;
    let p_nv_gemv = compare_f32_slices_ulp(&out_nv_gemv, &fx.nv_gemv_cpu);
    let p_nv_gemm = compare_f32_slices_ulp(&out_nv_gemm, &fx.nv_gemm_cpu);

    let (out_full_gemm, t_full_gemm, full_vram_bytes) = drv.bench_full_bf16(
        &mut ws,
        &fx.tcas_full_bf16,
        &fx.nv_x_col,
        fx.m2k,
        fx.n2k,
        fx.k2k,
        fx.act_2k,
        warmup,
        iters,
    )?;
    let p_full_cpu = compare_f32_slices_ulp(&out_full_gemm, &fx.full_2048_cpu);
    let p_full_nat = compare_f32_slices_ulp(&out_full_gemm, &fx.nat_2048_gemm_cpu);
    let p_full_fp64 = compare_f32_slices_ulp(&out_full_gemm, &fx.full_2048_fp64);

    let v32k_nat_bytes = fx.gemm_m * fx.gemm_k * 2;
    let v32k_pa_bytes = fx.vocab32k_funnel.vram_plane_a_bytes();
    let v32k_red_pct = (1.0 - (v32k_pa_bytes as f64) / (v32k_nat_bytes as f64)) * 100.0;
    let v32k_pb_rate = (v32k_pb_gemm as f64) / ((fx.gemm_m * fx.gemm_n) as f64);

    let fp32_nat_bytes = fx.f32_m * fx.f32_k * 4;
    let fp32_pa_bytes = fx.fp32_funnel.vram_plane_a_bytes();
    let fp32_red_pct = (1.0 - (fp32_pa_bytes as f64) / (fp32_nat_bytes as f64)) * 100.0;
    let fp32_pb_rate = (f32_pb_gemm as f64) / ((fx.f32_m * fx.f32_n) as f64);

    let fp64_nat_bytes = fx.f64_m * fx.f64_k * 8;
    let fp64_pa_bytes = fx.fp64_funnel.vram_plane_a_bytes();
    let fp64_red_pct = (1.0 - (fp64_pa_bytes as f64) / (fp64_nat_bytes as f64)) * 100.0;
    let fp64_pb_rate = (f64_pb_gemm as f64) / ((fx.f64_m * fx.f64_n) as f64);

    let nat_2k_bytes = fx.m2k * fx.k2k * 2;

    let sp_tcas_gemm = t_gn_gemm.kernel_ms / t_gt_gemm.kernel_ms.max(1e-6);
    let sp_tcas_gemv = t_gn_gemv.kernel_ms / t_gt_gemv.kernel_ms.max(1e-6);
    let sp_nv_gemm = t_n2k_gemm.kernel_ms / t_nv_gemm.kernel_ms.max(1e-6);
    let sp_nv_gemv = t_n2k_gemv.kernel_ms / t_nv_gemv.kernel_ms.max(1e-6);
    let sp_full_gemm = t_n2k_gemm.kernel_ms / t_full_gemm.kernel_ms.max(1e-6);

    let v32k_ok = p_gn_gemv.max_abs_diff < 1e-3
        && p_gn_gemm.max_abs_diff < 1e-3
        && p_gt_gemv.max_abs_diff < 1e-3
        && v32k_gemv_div == 0
        && v32k_gemm_div == 0
        && v32k_pb_rate < 0.02
        && v32k_red_pct > 46.0;
    let fp32_ok = p_f32_gemv.max_abs_diff < 1e-3
        && f32_gemv_div == 0
        && f32_gemm_div == 0
        && fp32_red_pct > 73.0;
    let fp64_ok = p_f64_gemv.max_abs_diff < 1e-3
        && f64_gemv_div == 0
        && f64_gemm_div == 0
        && fp64_red_pct > 86.0;
    let nv_ok = p_nv_gemv.max_abs_diff < 1e-3 && p_nv_gemm.max_abs_diff < 1e-3;
    let n2k_ok = p_n2k_gemv.max_abs_diff < 1e-3 && p_n2k_gemm.max_abs_diff < 1e-3;
    let full_ok = p_full_cpu.max_abs_diff < 1e-3
        && p_full_nat.max_abs_diff < 1e-3
        && p_full_fp64.max_abs_diff < 1e-2;
    let v01_ok = bf16_mis == 0
        && f32_mis == 0
        && p1_fp64.bit_mismatches == 0
        && p1_fp64.max_ulp == 0
        && p1_cpu.bit_mismatches == 0
        && p2_cpu.bit_mismatches == 0
        && p2_cpu.max_ulp == 0
        && p2_fp64.max_abs_diff < 1e-3
        && p3_cpu.bit_mismatches == 0
        && p3_cpu.max_ulp == 0
        && p3_fp64.max_abs_diff < 1e-3;

    let total_div = v32k_gemv_div
        + v32k_gemm_div
        + f32_gemv_div
        + f32_gemm_div
        + f64_gemv_div
        + f64_gemm_div;

    Ok(BackendVerifyResult {
        backend: drv.backend_id().to_string(),
        device_name: drv.device_label(),
        driver_or_arch_info: drv.driver_or_arch_info(),
        bf16_clz_dequant_tested_patterns: fx.bf16_vec.len(),
        bf16_clz_dequant_bit_mismatches: bf16_mis,
        bf16_clz_dequant_ms: bf16_ms,
        f32_clz_dequant_tested_patterns: fx.f32_vec.len(),
        f32_clz_dequant_bit_mismatches: f32_mis,
        f32_clz_dequant_ms: f32_ms,
        exact_tile_gemm_64x64x64_vs_fp64: p1_fp64,
        exact_tile_gemm_64x64x64_vs_cpu: p1_cpu,
        exact_tile_gemm_ms: ms1,
        multipass_gemm_128x64x256_bf16_vs_cpu: p2_cpu,
        multipass_gemm_128x64x256_bf16_vs_fp64: p2_fp64,
        multipass_gemm_bf16_ms: ms2,
        multipass_gemm_64x64x128_f32_vs_cpu: p3_cpu,
        multipass_gemm_64x64x128_f32_vs_fp64: p3_fp64,
        multipass_gemm_f32_ms: ms3,
        native_bf16_gemm_ms: t_gn_gemm.kernel_ms,
        native_bf16_gemv_ms: t_gn_gemv.kernel_ms,
        tcas_plane_a_vocab32k_gemm_ms: t_gt_gemm.kernel_ms,
        tcas_funnel_vocab32k_gemv_ms: t_gt_gemv.kernel_ms,
        nvfp4_inreg_gemm_ms: t_nv_gemm.kernel_ms,
        nvfp4_inreg_gemv_ms: t_nv_gemv.kernel_ms,
        tcas_full_bf16_2048_gemm_ms: t_full_gemm.kernel_ms,
        speedup_tcas_plane_a_vs_native_bf16_gemm: sp_tcas_gemm,
        speedup_tcas_funnel_vs_native_bf16_gemv: sp_tcas_gemv,
        speedup_nvfp4_vs_native_bf16_gemm: sp_nv_gemm,
        speedup_nvfp4_vs_native_bf16_gemv: sp_nv_gemv,
        speedup_tcas_full_vs_native_bf16_gemm: sp_full_gemm,
        greedy_token_divergence: GreedyTokenDivergenceReport {
            divergences: total_div,
            total_tokens: fx.gemm_n,
            rate: (total_div as f64) / ((fx.gemm_n * 3) as f64),
            bf16_vocab32k_32768x3840: format!("{}/{}", v32k_gemm_div, fx.gemm_n),
            fp32: format!("{}/{}", f32_gemm_div, fx.f32_n),
            fp64: format!("{}/{}", f64_gemm_div, fx.f64_n),
        },
        native_bf16_vocab32k_gemv: KernelBenchReport {
            shape: format!("{}x{}", fx.gemm_m, fx.gemm_k),
            vs_cpu: p_gn_gemv,
            kernel_ms: t_gn_gemv.kernel_ms,
            h2d_ms: t_gn_gemv.h2d_ms,
            d2h_ms: t_gn_gemv.d2h_ms,
            effective_gbps: effective_gbps(v32k_nat_bytes, t_gn_gemv.kernel_ms),
            tflops: gemm_tflops(fx.gemm_m, 1, fx.gemm_k, t_gn_gemv.kernel_ms),
            vram_bytes: v32k_nat_bytes,
            native_vram_bytes: v32k_nat_bytes,
            vram_reduction_pct: 0.0,
            speedup_vs_native_bf16: 1.0,
        },
        native_bf16_vocab32k_gemm: KernelBenchReport {
            shape: format!("{}x{}x{}", fx.gemm_m, fx.gemm_n, fx.gemm_k),
            vs_cpu: p_gn_gemm,
            kernel_ms: t_gn_gemm.kernel_ms,
            h2d_ms: t_gn_gemm.h2d_ms,
            d2h_ms: t_gn_gemm.d2h_ms,
            effective_gbps: effective_gbps(v32k_nat_bytes, t_gn_gemm.kernel_ms),
            tflops: gemm_tflops(fx.gemm_m, fx.gemm_n, fx.gemm_k, t_gn_gemm.kernel_ms),
            vram_bytes: v32k_nat_bytes,
            native_vram_bytes: v32k_nat_bytes,
            vram_reduction_pct: 0.0,
            speedup_vs_native_bf16: 1.0,
        },
        native_bf16_2048_gemv: KernelBenchReport {
            shape: format!("{}x{}", fx.m2k, fx.k2k),
            vs_cpu: p_n2k_gemv,
            kernel_ms: t_n2k_gemv.kernel_ms,
            h2d_ms: t_n2k_gemv.h2d_ms,
            d2h_ms: t_n2k_gemv.d2h_ms,
            effective_gbps: effective_gbps(nat_2k_bytes, t_n2k_gemv.kernel_ms),
            tflops: gemm_tflops(fx.m2k, 1, fx.k2k, t_n2k_gemv.kernel_ms),
            vram_bytes: nat_2k_bytes,
            native_vram_bytes: nat_2k_bytes,
            vram_reduction_pct: 0.0,
            speedup_vs_native_bf16: 1.0,
        },
        native_bf16_2048_gemm: KernelBenchReport {
            shape: format!("{}x{}x{}", fx.m2k, fx.n2k, fx.k2k),
            vs_cpu: p_n2k_gemm,
            kernel_ms: t_n2k_gemm.kernel_ms,
            h2d_ms: t_n2k_gemm.h2d_ms,
            d2h_ms: t_n2k_gemm.d2h_ms,
            effective_gbps: effective_gbps(nat_2k_bytes, t_n2k_gemm.kernel_ms),
            tflops: gemm_tflops(fx.m2k, fx.n2k, fx.k2k, t_n2k_gemm.kernel_ms),
            vram_bytes: nat_2k_bytes,
            native_vram_bytes: nat_2k_bytes,
            vram_reduction_pct: 0.0,
            speedup_vs_native_bf16: 1.0,
        },
        nvfp4_inreg_gemv: KernelBenchReport {
            shape: format!("{}x{}", fx.m2k, fx.k2k),
            vs_cpu: p_nv_gemv,
            kernel_ms: t_nv_gemv.kernel_ms,
            h2d_ms: t_nv_gemv.h2d_ms,
            d2h_ms: t_nv_gemv.d2h_ms,
            effective_gbps: effective_gbps(nv_vram_bytes, t_nv_gemv.kernel_ms),
            tflops: gemm_tflops(fx.m2k, 1, fx.k2k, t_nv_gemv.kernel_ms),
            vram_bytes: nv_vram_bytes,
            native_vram_bytes: nat_2k_bytes,
            vram_reduction_pct: (1.0 - (nv_vram_bytes as f64) / (nat_2k_bytes as f64)) * 100.0,
            speedup_vs_native_bf16: sp_nv_gemv,
        },
        nvfp4_inreg_gemm: KernelBenchReport {
            shape: format!("{}x{}x{}", fx.m2k, fx.n2k, fx.k2k),
            vs_cpu: p_nv_gemm,
            kernel_ms: t_nv_gemm.kernel_ms,
            h2d_ms: t_nv_gemm.h2d_ms,
            d2h_ms: t_nv_gemm.d2h_ms,
            effective_gbps: effective_gbps(nv_vram_bytes, t_nv_gemm.kernel_ms),
            tflops: gemm_tflops(fx.m2k, fx.n2k, fx.k2k, t_nv_gemm.kernel_ms),
            vram_bytes: nv_vram_bytes,
            native_vram_bytes: nat_2k_bytes,
            vram_reduction_pct: (1.0 - (nv_vram_bytes as f64) / (nat_2k_bytes as f64)) * 100.0,
            speedup_vs_native_bf16: sp_nv_gemm,
        },
        tcas_exact_funnel_bf16_vocab32k: ExactFunnelVerifyReport {
            shape: format!("{}x{}", fx.gemm_m, fx.gemm_k),
            dtype: "BF16".to_string(),
            num_tokens: fx.gemm_n,
            gemv_plane_a_vs_cpu: p_gt_gemv,
            gemv_greedy_divergences: v32k_gemv_div,
            gemm_greedy_divergences: v32k_gemm_div,
            gemv_plane_b_survivor_count: v32k_pb_gemv,
            gemm_plane_b_survivor_count: v32k_pb_gemm,
            gemm_plane_b_survivor_rate: v32k_pb_rate,
            vram_plane_a_bytes: v32k_pa_bytes,
            native_vram_bytes: v32k_nat_bytes,
            vram_bits_per_weight: (v32k_pa_bytes as f64 * 8.0) / ((fx.gemm_m * fx.gemm_k) as f64),
            native_bits_per_weight: 16.0,
            vram_reduction_pct: v32k_red_pct,
            gemv_kernel_ms: t_gt_gemv.kernel_ms,
            gemm_kernel_ms: t_gt_gemm.kernel_ms,
            gemv_speedup_vs_native_bf16: Some(sp_tcas_gemv),
            gemm_speedup_vs_native_bf16: Some(sp_tcas_gemm),
            passed: v32k_ok,
        },
        tcas_exact_funnel_fp32: ExactFunnelVerifyReport {
            shape: format!("{}x{}", fx.f32_m, fx.f32_k),
            dtype: "FP32".to_string(),
            num_tokens: fx.f32_n,
            gemv_plane_a_vs_cpu: p_f32_gemv,
            gemv_greedy_divergences: f32_gemv_div,
            gemm_greedy_divergences: f32_gemm_div,
            gemv_plane_b_survivor_count: f32_pb_gemv,
            gemm_plane_b_survivor_count: f32_pb_gemm,
            gemm_plane_b_survivor_rate: fp32_pb_rate,
            vram_plane_a_bytes: fp32_pa_bytes,
            native_vram_bytes: fp32_nat_bytes,
            vram_bits_per_weight: (fp32_pa_bytes as f64 * 8.0) / ((fx.f32_m * fx.f32_k) as f64),
            native_bits_per_weight: 32.0,
            vram_reduction_pct: fp32_red_pct,
            gemv_kernel_ms: t_f32_gemv.kernel_ms,
            gemm_kernel_ms: t_f32_gemm.kernel_ms,
            gemv_speedup_vs_native_bf16: None,
            gemm_speedup_vs_native_bf16: None,
            passed: fp32_ok,
        },
        tcas_exact_funnel_fp64: ExactFunnelVerifyReport {
            shape: format!("{}x{}", fx.f64_m, fx.f64_k),
            dtype: "FP64".to_string(),
            num_tokens: fx.f64_n,
            gemv_plane_a_vs_cpu: p_f64_gemv,
            gemv_greedy_divergences: f64_gemv_div,
            gemm_greedy_divergences: f64_gemm_div,
            gemv_plane_b_survivor_count: f64_pb_gemv,
            gemm_plane_b_survivor_count: f64_pb_gemm,
            gemm_plane_b_survivor_rate: fp64_pb_rate,
            vram_plane_a_bytes: fp64_pa_bytes,
            native_vram_bytes: fp64_nat_bytes,
            vram_bits_per_weight: (fp64_pa_bytes as f64 * 8.0) / ((fx.f64_m * fx.f64_k) as f64),
            native_bits_per_weight: 64.0,
            vram_reduction_pct: fp64_red_pct,
            gemv_kernel_ms: t_f64_gemv.kernel_ms,
            gemm_kernel_ms: t_f64_gemm.kernel_ms,
            gemv_speedup_vs_native_bf16: None,
            gemm_speedup_vs_native_bf16: None,
            passed: fp64_ok,
        },
        tcas_full_cascade_bf16_2048x2048: FullBf16VerifyReport {
            shape: format!("{}x{}x{}", fx.m2k, fx.n2k, fx.k2k),
            vs_cpu: p_full_cpu,
            vs_native_bf16_cpu: p_full_nat,
            vs_fp64: p_full_fp64,
            kernel_ms: t_full_gemm.kernel_ms,
            h2d_ms: t_full_gemm.h2d_ms,
            d2h_ms: t_full_gemm.d2h_ms,
            vram_bytes: full_vram_bytes,
            native_vram_bytes: nat_2k_bytes,
            speedup_vs_native_bf16: sp_full_gemm,
            passed: full_ok,
        },
        all_checks_passed: v01_ok && v32k_ok && fp32_ok && fp64_ok && nv_ok && n2k_ok && full_ok,
    })
}

/// Per-shape result row for the Phase V.3 Cold-L3 `VkQueryPool` single-layer benchmark gate.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulkanColdL3ShapeResult {
    pub index: usize,
    pub family: String,
    pub m: u32,
    pub k: u32,
    pub n: u32,
    pub stored_bytes: usize,
    pub native_bytes: usize,
    pub bytes_saving_pct: f64,
    pub bitlock_us: f64,
    pub native_us: f64,
    pub speedup: f64,
    pub max_abs_err: f32,
    pub is_fp32_exact_only: bool,
    pub passed: bool,
}

/// Aggregate report for the Phase V.3 Cold-L3 `VkQueryPool` `29`-shape single-layer gate + `FP32` exactness.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VulkanColdL3GateReport {
    pub device_summary: String,
    pub eviction_ring_min_bytes: usize,
    pub warmup_ms: f64,
    pub paired_windows: usize,
    pub quantized_shapes_passed: usize,
    pub quantized_shapes_total: usize,
    pub fp32_shapes_passed: usize,
    pub fp32_shapes_total: usize,
    pub rows: Vec<VulkanColdL3ShapeResult>,
    pub all_passed: bool,
}

/// Run the live Cold-L3 `VkQueryPool` single-layer gate across all `29` non-`FP32` quantized
/// layer shapes (`N=1` decode & `N>=4` prefill spanning `BF16` `subfmt 22/21`, `FP16` `subfmt 23/19`,
/// `FP8 E4M3` `subfmt 25`, `W8A8 INT8`, `GPTQ INT4`, `NVFP4`) plus `2` `FP32` (`subfmt 24`)
/// exactness checks.
///
/// Protocol: `>= 96 MiB` L3 eviction ring (`ring_slots` distinct VRAM weight copies cycled per
/// dispatch), `>= 500 ms` GPU clock-stabilization warmup, and `5` alternating paired windows
/// (`[BitLock, Native]` vs `[Native, BitLock]`) timed strictly on-GPU with `vkCmdWriteTimestamp2`.
pub fn run_vulkan_cold_l3_29_shape_gate(
    vk: &crate::backends::vulkan::VulkanBackend,
) -> Result<VulkanColdL3GateReport, String> {
    use crate::backends::vulkan::loader::{
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    };
    use crate::backends::vulkan::VulkanBackend;
    use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
    use crate::codec::{encode_bitlock_v3, BitLockV3EncodeSpec};
    use crate::common::disable_flags::DisabledDtypesMask;
    use crate::common::dtypes::{
        DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
        LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
    };
    use crate::common::gpu_abi_layout::{
        parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
        AccuracyMode, TensorRole, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
        MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
        MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET,
        MC_PLAN_HEADER_WORDS, MC_WORD_COMPANION_DTYPE_CFG, MC_WORD_GROUP_SIZE_PACKED, MC_WORD_NATIVE_DTYPE,
        MC_WORD_NUM_BUCKETS, MC_WORD_PLANES_BYTE_LEN, MC_WORD_SCALE_COLS, MC_WORD_STATIC_FLAGS,
        PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
        PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META, PLANE_TIER_BIAS,
        PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_W_SUM,
    };
    use crate::common::prng::splitmix64_next;
    use std::time::Instant;

    #[derive(Clone, Copy)]
    enum ShapeKind {
        Bf16Sub22,
        Bf16Sub21,
        Fp16Sub23,
        Fp16Sub19,
        Fp8Sub25,
        Int8Sub2,
        GptqSparseInt4,
        Nvfp4Sparse,
        Fp32Sub24,
    }

    struct ShapeCase {
        name: &'static str,
        kind: ShapeKind,
        m: u32,
        k: u32,
        n: u32,
    }

    // 29 non-FP32 quantized shapes (N=1 decode & N>=4 prefill) + 2 FP32 exactness shapes.
    const CASES: &[ShapeCase] = &[
        // BF16 subfmt 22 (6 shapes)
        ShapeCase { name: "BF16_subfmt22_4096x4096_N1", kind: ShapeKind::Bf16Sub22, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "BF16_subfmt22_11008x4096_N1", kind: ShapeKind::Bf16Sub22, m: 11008, k: 4096, n: 1 },
        ShapeCase { name: "BF16_subfmt22_4096x11008_N1", kind: ShapeKind::Bf16Sub22, m: 4096, k: 11008, n: 1 },
        ShapeCase { name: "BF16_subfmt22_14336x4096_N1", kind: ShapeKind::Bf16Sub22, m: 14336, k: 4096, n: 1 },
        ShapeCase { name: "BF16_subfmt22_4096x4096_N32", kind: ShapeKind::Bf16Sub22, m: 4096, k: 4096, n: 32 },
        ShapeCase { name: "BF16_subfmt22_11008x4096_N32", kind: ShapeKind::Bf16Sub22, m: 11008, k: 4096, n: 32 },
        // BF16 subfmt 21 (4 shapes)
        ShapeCase { name: "BF16_subfmt21_4096x4096_N1", kind: ShapeKind::Bf16Sub21, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "BF16_subfmt21_8192x4096_N1", kind: ShapeKind::Bf16Sub21, m: 8192, k: 4096, n: 1 },
        ShapeCase { name: "BF16_subfmt21_4096x8192_N1", kind: ShapeKind::Bf16Sub21, m: 4096, k: 8192, n: 1 },
        ShapeCase { name: "BF16_subfmt21_4096x4096_N32", kind: ShapeKind::Bf16Sub21, m: 4096, k: 4096, n: 32 },
        // FP16 subfmt 23 (5 shapes)
        ShapeCase { name: "FP16_subfmt23_4096x4096_N1", kind: ShapeKind::Fp16Sub23, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "FP16_subfmt23_11008x4096_N1", kind: ShapeKind::Fp16Sub23, m: 11008, k: 4096, n: 1 },
        ShapeCase { name: "FP16_subfmt23_4096x11008_N1", kind: ShapeKind::Fp16Sub23, m: 4096, k: 11008, n: 1 },
        ShapeCase { name: "FP16_subfmt23_4096x4096_N32", kind: ShapeKind::Fp16Sub23, m: 4096, k: 4096, n: 32 },
        ShapeCase { name: "FP16_subfmt23_8192x4096_N32", kind: ShapeKind::Fp16Sub23, m: 8192, k: 4096, n: 32 },
        // FP16 subfmt 19 (3 shapes)
        ShapeCase { name: "FP16_subfmt19_4096x4096_N1", kind: ShapeKind::Fp16Sub19, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "FP16_subfmt19_8192x4096_N1", kind: ShapeKind::Fp16Sub19, m: 8192, k: 4096, n: 1 },
        ShapeCase { name: "FP16_subfmt19_4096x4096_N32", kind: ShapeKind::Fp16Sub19, m: 4096, k: 4096, n: 32 },
        // FP8 E4M3 subfmt 25 (4 shapes)
        ShapeCase { name: "FP8_subfmt25_4096x4096_N1", kind: ShapeKind::Fp8Sub25, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "FP8_subfmt25_11008x4096_N1", kind: ShapeKind::Fp8Sub25, m: 11008, k: 4096, n: 1 },
        ShapeCase { name: "FP8_subfmt25_4096x11008_N1", kind: ShapeKind::Fp8Sub25, m: 4096, k: 11008, n: 1 },
        ShapeCase { name: "FP8_subfmt25_4096x4096_N32", kind: ShapeKind::Fp8Sub25, m: 4096, k: 4096, n: 32 },
        // W8A8 INT8 (3 shapes)
        ShapeCase { name: "W8A8_INT8_4096x4096_N1", kind: ShapeKind::Int8Sub2, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "W8A8_INT8_8192x4096_N1", kind: ShapeKind::Int8Sub2, m: 8192, k: 4096, n: 1 },
        ShapeCase { name: "W8A8_INT8_4096x4096_N32", kind: ShapeKind::Int8Sub2, m: 4096, k: 4096, n: 32 },
        // GPTQ INT4 (2 shapes)
        ShapeCase { name: "GPTQ_INT4_4096x4096_N1", kind: ShapeKind::GptqSparseInt4, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "GPTQ_INT4_4096x4096_N32", kind: ShapeKind::GptqSparseInt4, m: 4096, k: 4096, n: 32 },
        // NVFP4 (2 shapes)
        ShapeCase { name: "NVFP4_4096x4096_N1", kind: ShapeKind::Nvfp4Sparse, m: 4096, k: 4096, n: 1 },
        ShapeCase { name: "NVFP4_4096x4096_N32", kind: ShapeKind::Nvfp4Sparse, m: 4096, k: 4096, n: 32 },
        // FP32 exactness (2 shapes)
        ShapeCase { name: "FP32_subfmt24_1024x1024_N1", kind: ShapeKind::Fp32Sub24, m: 1024, k: 1024, n: 1 },
        ShapeCase { name: "FP32_subfmt24_1024x1024_N16", kind: ShapeKind::Fp32Sub24, m: 1024, k: 1024, n: 16 },
    ];

    let eviction_min_bytes: usize = 256 * 1024 * 1024;
    let paired_windows: usize = 5;

    // >= 500 ms GPU clock-stabilization warmup before timed windows.
    let warmup_start = Instant::now();
    {
        let wm = 2048u32;
        let wk = 2048u32;
        let w_raw = vec![0x3C00u16; (wm * wk) as usize];
        let x_raw = vec![0x3C00u16; wk as usize];
        let b_w = vk.create_ro_bytes_padded("vk_warm_w", bytemuck::cast_slice(&w_raw))?;
        let b_x = vk.create_ro_bytes_padded("vk_warm_x", bytemuck::cast_slice(&x_raw))?;
        let b_y = vk.create_rw_zero_buf("vk_warm_y", (wm as usize) * 2)?;
        let (ps_sig, ps_ef) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let mut g = vk.create_reusable_graph()?;
        g.begin(true)?;
        for _ in 0..8 {
            vk.record_gemv_passthrough_native(
                &mut g,
                VulkanBackend::buf_binding(&b_w),
                None,
                None,
                None,
                VulkanBackend::buf_binding(&b_x),
                None,
                VulkanBackend::buf_binding(&b_y),
                ps_sig,
                ps_ef,
                1.0,
                wm,
                1,
                wk,
                LSI4_DTYPE_BF16 as u32,
                LSI4_DTYPE_BF16 as u32,
                LSI4_DTYPE_BF16 as u32,
                0,
                0,
                0,
                wm,
                0,
                1u32 << 1,
            )?;
            g.cmd_barrier_compute_rw();
        }
        g.end()?;
        while warmup_start.elapsed().as_millis() < 520 {
            vk.submit_graph_and_wait(&g)?;
        }
    }
    let warmup_ms = warmup_start.elapsed().as_secs_f64() * 1000.0;

    let mut rows = Vec::with_capacity(CASES.len());
    let mut quantized_passed = 0usize;
    let mut quantized_total = 0usize;
    let mut fp32_passed = 0usize;
    let mut fp32_total = 0usize;

    for (idx, case) in CASES.iter().enumerate() {
        let m = case.m as usize;
        let k = case.k as usize;
        let n = case.n as usize;
        let mut rng = 0xD1B5_4A32_D192_ED03u64 ^ ((idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));

        let (dtype_code, native_dtype_u8, act_dtype_u8, out_dtype_u8, raw_bytes): (
            DtypeCode,
            u8,
            u8,
            u8,
            Vec<u8>,
        ) = match case.kind {
            ShapeKind::Bf16Sub22 => {
                // Realistic tight-exponent LLM BF16 weights -> subfmt 22 (11.125 b/w).
                let mut vals = vec![0u16; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u16;
                    let e = 122u16 + (((r >> 8) as u16) & 3);
                    let mt = ((r >> 16) as u16) & 0x7F;
                    *v = (s << 15) | (e << 7) | mt;
                }
                (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, bytemuck::cast_slice(&vals).to_vec())
            }
            ShapeKind::Bf16Sub21 => {
                // Wider exponent spread (10 exponents) -> genuinely exercises subfmt 21 (12.125 b/w).
                let mut vals = vec![0u16; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u16;
                    let e = 118u16 + (((r >> 8) as u16) % 10);
                    let mt = ((r >> 16) as u16) & 0x7F;
                    *v = (s << 15) | (e << 7) | mt;
                }
                (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, bytemuck::cast_slice(&vals).to_vec())
            }
            ShapeKind::Fp16Sub23 => {
                // Realistic tight-exponent LLM FP16 weights -> subfmt 23 (14.125 b/w).
                let mut vals = vec![0u16; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u16;
                    let e = 11u16 + (((r >> 8) as u16) & 3);
                    let mt = ((r >> 16) as u16) & 0x3FF;
                    *v = (s << 15) | (e << 10) | mt;
                }
                (DtypeCode::F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, bytemuck::cast_slice(&vals).to_vec())
            }
            ShapeKind::Fp16Sub19 => {
                // Wider FP16 exponent range (10 exponents) -> genuinely exercises subfmt 19 (14.625 b/w).
                let mut vals = vec![0u16; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u16;
                    let e = 7u16 + (((r >> 8) as u16) % 10);
                    let mt = ((r >> 16) as u16) & 0x3FF;
                    *v = (s << 15) | (e << 10) | mt;
                }
                (DtypeCode::F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, bytemuck::cast_slice(&vals).to_vec())
            }
            ShapeKind::Fp8Sub25 => {
                // Tight-exponent FP8 E4M3 weights -> subfmt 25 (7.125 b/w).
                let mut vals = vec![0u8; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u8;
                    let e = 5u8 + (((r >> 8) as u8) & 3);
                    let mt = ((r >> 16) as u8) & 0x7;
                    *v = (s << 7) | (e << 3) | mt;
                }
                (DtypeCode::F8E4M3, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, vals)
            }
            ShapeKind::Int8Sub2 => {
                // W8A8 INT8 weights in [-7, 7] -> subfmt 2 (4.0 b/w vs 8.0 b/w).
                let mut vals = vec![0u8; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let q = ((r % 15) as i8) - 7;
                    *v = q as u8;
                }
                (DtypeCode::I8, LSI4_DTYPE_I8, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, vals)
            }
            ShapeKind::GptqSparseInt4 => {
                // 2:4 sparse GPTQ U4 weights (0 in pruned lanes, 1..7 in active lanes) -> subfmt 1 (3.0 b/w vs 4.0 b/w).
                let mut raw = vec![0u8; m * k / 2];
                for quad_i in 0..(m * k / 4) {
                    let r = splitmix64_next(&mut rng);
                    let l0 = (r & 1) as usize;
                    let l1 = 2 + (((r >> 2) & 1) as usize);
                    let mut q = [0u8; 4];
                    q[l0] = (1 + ((r >> 4) % 7)) as u8;
                    q[l1] = (1 + ((r >> 12) % 7)) as u8;
                    raw[quad_i * 2] = (q[0] & 0xF) | ((q[1] & 0xF) << 4);
                    raw[quad_i * 2 + 1] = (q[2] & 0xF) | ((q[3] & 0xF) << 4);
                }
                (DtypeCode::U4, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, raw)
            }
            ShapeKind::Nvfp4Sparse => {
                // 2:4 sparse NVFP4 weights -> subfmt 1 (3.0 b/w vs 4.0 b/w).
                let mut raw = vec![0u8; m * k / 2];
                for quad_i in 0..(m * k / 4) {
                    let r = splitmix64_next(&mut rng);
                    let l0 = (r & 1) as usize;
                    let l1 = 2 + (((r >> 2) & 1) as usize);
                    let mut q = [0u8; 4];
                    q[l0] = (1 + ((r >> 4) % 7)) as u8;
                    q[l1] = (1 + ((r >> 12) % 7)) as u8;
                    raw[quad_i * 2] = (q[0] & 0xF) | ((q[1] & 0xF) << 4);
                    raw[quad_i * 2 + 1] = (q[2] & 0xF) | ((q[3] & 0xF) << 4);
                }
                (DtypeCode::Nvfp4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, raw)
            }
            ShapeKind::Fp32Sub24 => {
                // Tight-exponent FP32 weights -> subfmt 24 (27.125 b/w vs 32 b/w).
                let mut vals = vec![0u32; m * k];
                for v in &mut vals {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 3) & 1) as u32;
                    let e = 123u32 + (((r >> 8) as u32) & 3);
                    let mt = ((r >> 16) as u32) & 0x007F_FFFF;
                    *v = (s << 31) | (e << 23) | mt;
                }
                (DtypeCode::F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, bytemuck::cast_slice(&vals).to_vec())
            }
        };

        let native_bytes = raw_bytes.len();
        let spec = BitLockV3EncodeSpec {
            native_dtype: dtype_code,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: if matches!(case.kind, ShapeKind::Bf16Sub22 | ShapeKind::Bf16Sub21) {
                AccuracyMode::StrictBitwise
            } else {
                AccuracyMode::from_u8(1).unwrap()
            },
            m_rows: case.m,
            k_cols: case.k,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask::default(),
            bitwise_strict: matches!(case.kind, ShapeKind::Fp32Sub24),
            ..Default::default()
        };
        let encoded = encode_bitlock_v3(&spec, &raw_bytes)?;
        let stored_bytes = encoded.payload.len();
        let is_fp32 = matches!(case.kind, ShapeKind::Fp32Sub24);
        let bytes_saving_pct = if native_bytes > 0 {
            100.0 * (1.0 - (stored_bytes as f64) / (native_bytes as f64))
        } else {
            0.0
        };

        // Parse V3 swizzled bucket metadata into mc_plan_words (plus tile_dir if multi-bucket/indexed).
        let (_, entries) = parse_v3_payload_directory_slice(&encoded.payload)?;
        let num_tiles_m = m.div_ceil(16);
        let num_b64_col = k.div_ceil(64);
        let total_tiles = num_tiles_m * num_b64_col;
        let mut buckets_words: Vec<u32> = Vec::new();
        let mut parsed_swiz = Vec::new();
        for e in entries {
            if e.tier_id == PLANE_ID_GPU_EXEC_META
                || e.tier_id == PLANE_TIER_ROW_ENVELOPE
                || e.tier_id == PLANE_TIER_BIAS
                || e.tier_id == PLANE_TIER_W_SUM
                || (e.plane_flags
                    & (PLANE_FLAG_PLANE_B | PLANE_FLAG_H64 | PLANE_FLAG_CSR_PATCH | PLANE_FLAG_SIDEBAND))
                    != 0
            {
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let pslice = v3_plane_slice(&encoded.payload, e)?;
                let shdr = parse_swizzled_tile_plane_header(pslice)?;
                let cfg4 = (shdr.subfmt as u32)
                    | ((shdr.scale_fmt as u32) << 8)
                    | ((shdr.weight_slice_count as u32) << 16)
                    | ((shdr.aux_stride_64 as u32) << 24);
                let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                bkt[MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
                bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                buckets_words.extend_from_slice(&bkt);
                parsed_swiz.push((shdr, pslice));
            }
        }
        let swiz_cnt = parsed_swiz.len() as u32;
        let is_uniform_single = parsed_swiz.len() == 1
            && parsed_swiz[0].0.idx_offset == 0
            && (parsed_swiz[0].0.tile_count as usize) == total_tiles;
        let d_tdir = if !is_uniform_single && !parsed_swiz.is_empty() {
            let mut tdir = vec![0u32; total_tiles * 2];
            for (b_idx, &(shdr, pslice)) in parsed_swiz.iter().enumerate() {
                if shdr.idx_offset == 0 {
                    for t_idx in 0..(shdr.tile_count as usize).min(total_tiles) {
                        tdir[t_idx * 2] = t_idx as u32;
                        tdir[t_idx * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                    }
                } else {
                    let ioff = shdr.idx_offset as usize;
                    let cnt = shdr.tile_count as usize;
                    let idx_s = &pslice[ioff..ioff + cnt * 4];
                    for t_idx in 0..cnt {
                        let tid = crate::common::binary_io::read_u32_le(idx_s, t_idx) as usize;
                        if tid < total_tiles {
                            tdir[tid * 2] = t_idx as u32;
                            tdir[tid * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                        }
                    }
                }
            }
            Some(vk.create_ro_bytes_padded("vk_cl3_tdir", bytemuck::cast_slice(&tdir))?)
        } else {
            None
        };
        let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + buckets_words.len()];
        mc_words[MC_WORD_PLANES_BYTE_LEN] = encoded.payload.len() as u32;
        mc_words[MC_WORD_COMPANION_DTYPE_CFG] = 0;
        mc_words[MC_WORD_GROUP_SIZE_PACKED] = 0;
        mc_words[MC_WORD_SCALE_COLS] = 0;
        mc_words[MC_WORD_STATIC_FLAGS] = 0;
        mc_words[MC_WORD_NUM_BUCKETS] = swiz_cnt;
        mc_words[MC_WORD_NATIVE_DTYPE] = native_dtype_u8 as u32;
        mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&buckets_words);

        // Synthesize activations X [N, K].
        let x_bytes: Vec<u8> = match act_dtype_u8 {
            LSI4_DTYPE_F32 => {
                let mut x = vec![0.0f32; n * k];
                for v in &mut x {
                    let r = splitmix64_next(&mut rng);
                    *v = (((r % 2001) as f32) - 1000.0) * 0.001;
                }
                bytemuck::cast_slice(&x).to_vec()
            }
            LSI4_DTYPE_F16 => {
                let mut x = vec![0u16; n * k];
                for v in &mut x {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 2) & 1) as u16;
                    let e = 12u16 + (((r >> 8) as u16) & 3);
                    let mt = ((r >> 16) as u16) & 0x3FF;
                    *v = (s << 15) | (e << 10) | mt;
                }
                bytemuck::cast_slice(&x).to_vec()
            }
            _ => {
                let mut x = vec![0u16; n * k];
                for v in &mut x {
                    let r = splitmix64_next(&mut rng);
                    let s = ((r >> 2) & 1) as u16;
                    let e = 124u16 + (((r >> 8) as u16) & 3);
                    let mt = ((r >> 16) as u16) & 0x7F;
                    *v = (s << 15) | (e << 7) | mt;
                }
                bytemuck::cast_slice(&x).to_vec()
            }
        };

        // Allocate Cold-L3 eviction ring (>= 256 MiB / >= 3 slots per side -> >> 64 MiB L3).
        let ring_slots = if is_fp32 {
            1usize
        } else {
            eviction_min_bytes.div_ceil(native_bytes.max(1)).clamp(3, 12)
        };
        let mut bitlock_ring = Vec::with_capacity(ring_slots);
        let mut native_ring = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            bitlock_ring.push(vk.create_ro_bytes_padded("vk_cl3_bl", &encoded.payload)?);
            native_ring.push(vk.create_ro_bytes_padded("vk_cl3_nat", &raw_bytes)?);
        }
        let d_mc = vk.create_ro_bytes_padded("vk_cl3_mc", bytemuck::cast_slice(&mc_words))?;
        let d_x = vk.create_ro_bytes_padded("vk_cl3_x", &x_bytes)?;
        let out_bytes_len = n * m * if out_dtype_u8 == LSI4_DTYPE_F32 { 4 } else { 2 };
        let d_y_bl = vk.create_rw_zero_buf("vk_cl3_y_bl", out_bytes_len)?;
        let d_y_nat = vk.create_rw_zero_buf("vk_cl3_y_nat", out_bytes_len)?;

        let (ps_sig, ps_ef) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let dtypes_packed = (act_dtype_u8 as u32)
            | ((out_dtype_u8 as u32) << 8)
            | ((native_dtype_u8 as u32) << 24);
        let call_flags = 1u32 << 1; // LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED

        let td_bind = d_tdir.as_ref().map(VulkanBackend::buf_binding);
        let record_bitlock = |g: &mut crate::backends::vulkan::VulkanCommandGraph,
                              slot: usize|
         -> Result<(), String> {
            let p_bind = VulkanBackend::buf_binding(&bitlock_ring[slot]);
            let mc_bind = VulkanBackend::buf_binding(&d_mc);
            let x_bind = VulkanBackend::buf_binding(&d_x);
            let y_bind = VulkanBackend::buf_binding(&d_y_bl);
            match (case.kind, case.n <= 4) {
                (ShapeKind::Bf16Sub22 | ShapeKind::Bf16Sub21, true) => vk.record_gemv_bf16_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, y_bind, ps_sig,
                    ps_ef, case.m, case.n, case.k, dtypes_packed, call_flags, case.m,
                ),
                (ShapeKind::Bf16Sub22 | ShapeKind::Bf16Sub21, false) => vk.record_gemm_bf16_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, y_bind, ps_sig,
                    ps_ef, case.m, case.n, case.k, dtypes_packed, call_flags, case.m,
                ),
                (ShapeKind::Fp16Sub23 | ShapeKind::Fp16Sub19, true) => vk.record_gemv_fp16_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, y_bind, ps_sig,
                    ps_ef, case.m, case.n, case.k, dtypes_packed, call_flags, case.m, None,
                ),
                (ShapeKind::Fp16Sub23 | ShapeKind::Fp16Sub19, false) => vk.record_gemm_fp16_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, y_bind, ps_sig,
                    ps_ef, case.m, case.n, case.k, dtypes_packed, call_flags, case.m,
                ),
                (ShapeKind::Fp32Sub24, true) => vk.record_gemv_strict(
                    g, true, false, p_bind, Some(mc_bind), td_bind, x_bind, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (ShapeKind::Fp32Sub24, false) => vk.record_gemm_dyadic_strict(
                    g, true, false, p_bind, Some(mc_bind), td_bind, x_bind, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (ShapeKind::Fp8Sub25, true) => vk.record_gemv_fp8_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (ShapeKind::Int8Sub2, true) => vk.record_gemv_int8_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (ShapeKind::GptqSparseInt4, true) => vk.record_gemv_gptq_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (ShapeKind::Nvfp4Sparse, true) => vk.record_gemv_nvfp4_fast(
                    g, p_bind, mc_bind, td_bind, x_bind, None, None, None, None, None, None,
                    y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags,
                    case.m,
                ),
                (_, false) => vk.record_gemm_direct_int(
                    g, false, false, p_bind, Some(mc_bind), td_bind, x_bind, None, None, None, None,
                    None, None, None, y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k,
                    dtypes_packed, call_flags, case.m, 0, 0, 0,
                ),
            }
        };

        let record_native = |g: &mut crate::backends::vulkan::VulkanCommandGraph,
                             slot: usize|
         -> Result<(), String> {
            let w_bind = VulkanBackend::buf_binding(&native_ring[slot]);
            let x_bind = VulkanBackend::buf_binding(&d_x);
            let y_bind = VulkanBackend::buf_binding(&d_y_nat);
            match (case.kind, case.n <= 4) {
                (ShapeKind::Bf16Sub22 | ShapeKind::Bf16Sub21, false) => {
                    vk.record_gemm_passthrough_bf16(
                        g, w_bind, x_bind, None, y_bind, ps_sig, ps_ef, case.m, case.n, case.k,
                        dtypes_packed, call_flags, case.m,
                    )
                }
                (ShapeKind::Fp16Sub23 | ShapeKind::Fp16Sub19, false) => {
                    vk.record_gemm_passthrough_fp16(
                        g, w_bind, x_bind, None, y_bind, ps_sig, ps_ef, case.m, case.n, case.k,
                        dtypes_packed, call_flags, case.m,
                    )
                }
                (ShapeKind::Fp32Sub24, true) => vk.record_gemv_strict(
                    g, true, true, w_bind, None, None, x_bind, None, None, None, None, y_bind,
                    ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags, case.m,
                ),
                (ShapeKind::Fp32Sub24, false) => vk.record_gemm_dyadic_strict(
                    g, true, true, w_bind, None, None, x_bind, None, None, None, None, y_bind,
                    ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed, call_flags, case.m,
                ),
                (
                    ShapeKind::Fp8Sub25
                    | ShapeKind::Int8Sub2
                    | ShapeKind::GptqSparseInt4
                    | ShapeKind::Nvfp4Sparse,
                    true,
                ) => vk.record_gemv_prequant_raw(
                    g,
                    w_bind,
                    None,
                    None,
                    None,
                    x_bind,
                    None,
                    y_bind,
                    ps_sig,
                    ps_ef,
                    1.0,
                    case.m,
                    case.n,
                    case.k,
                    native_dtype_u8 as u32,
                    act_dtype_u8 as u32,
                    out_dtype_u8 as u32,
                    0,
                    0,
                    0,
                    case.m,
                    0,
                    call_flags,
                ),
                (
                    ShapeKind::Fp8Sub25
                    | ShapeKind::Int8Sub2
                    | ShapeKind::GptqSparseInt4
                    | ShapeKind::Nvfp4Sparse,
                    false,
                ) => vk.record_gemm_direct_int(
                    g, false, true, w_bind, None, None, x_bind, None, None, None, None, None, None,
                    None, y_bind, ps_sig, ps_ef, 1.0, case.m, case.n, case.k, dtypes_packed,
                    call_flags, case.m, 0, 0, 0,
                ),
                (_, true) => vk.record_gemv_passthrough_native(
                    g,
                    w_bind,
                    None,
                    None,
                    None,
                    x_bind,
                    None,
                    y_bind,
                    ps_sig,
                    ps_ef,
                    1.0,
                    case.m,
                    case.n,
                    case.k,
                    native_dtype_u8 as u32,
                    act_dtype_u8 as u32,
                    out_dtype_u8 as u32,
                    0,
                    0,
                    0,
                    case.m,
                    0,
                    call_flags,
                ),
            }
        };

        let ts_pool = vk.create_timestamp_pool(4)?;
        let mut graph = vk.create_reusable_graph()?;
        let mut bl_samples_us = Vec::with_capacity(paired_windows);
        let mut nat_samples_us = Vec::with_capacity(paired_windows);

        // Per-shape untimed warmup (re-stabilizes GPU GFXCLK/UCLK symmetrically after CPU
        // encode_bitlock_v3 idle gap, warming shader pipelines and TLB before timed windows).
        graph.begin(true)?;
        record_bitlock(&mut graph, 0)?;
        graph.cmd_barrier_compute_rw();
        record_native(&mut graph, 0)?;
        graph.cmd_barrier_compute_rw();
        graph.end()?;
        let case_warm_t0 = Instant::now();
        loop {
            vk.submit_graph_and_wait(&graph)?;
            if is_fp32 || case_warm_t0.elapsed().as_millis() >= 25 {
                break;
            }
        }

        let win_cnt = if is_fp32 { 1 } else { paired_windows };
        for w_idx in 0..win_cnt {
            let bl_first = (w_idx & 1) == 0;
            graph.begin(false)?;
            graph.cmd_reset_timestamps(&ts_pool, 0, 4);
            if bl_first {
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
                for s in 0..ring_slots {
                    record_bitlock(&mut graph, s)?;
                    graph.cmd_barrier_compute_rw();
                }
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
                for s in 0..ring_slots {
                    record_native(&mut graph, s)?;
                    graph.cmd_barrier_compute_rw();
                }
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
            } else {
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
                for s in 0..ring_slots {
                    record_native(&mut graph, s)?;
                    graph.cmd_barrier_compute_rw();
                }
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
                for s in 0..ring_slots {
                    record_bitlock(&mut graph, s)?;
                    graph.cmd_barrier_compute_rw();
                }
                graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
            }
            graph.end()?;
            vk.submit_graph_and_wait(&graph)?;
            let bl_us = (ts_pool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64);
            let nat_us = (ts_pool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64);
            bl_samples_us.push(bl_us);
            nat_samples_us.push(nat_us);
        }
        bl_samples_us.sort_by(|a, b| a.total_cmp(b));
        nat_samples_us.sort_by(|a, b| a.total_cmp(b));
        let bitlock_us = bl_samples_us[bl_samples_us.len() / 2];
        let native_us = nat_samples_us[nat_samples_us.len() / 2];
        let speedup = if bitlock_us > 0.0 {
            native_us / bitlock_us
        } else {
            0.0
        };

        // Verify numerical accuracy (BitLock vs Native output).
        let mut y_bl_bytes = vec![0u8; out_bytes_len];
        let mut y_nat_bytes = vec![0u8; out_bytes_len];
        vk.readback_into(&d_y_bl, &mut y_bl_bytes)?;
        vk.readback_into(&d_y_nat, &mut y_nat_bytes)?;
        let mut max_abs_err = 0.0f32;
        if out_dtype_u8 == LSI4_DTYPE_F32 {
            let a: &[f32] = bytemuck::cast_slice(&y_bl_bytes);
            let b: &[f32] = bytemuck::cast_slice(&y_nat_bytes);
            for (&va, &vb) in a.iter().zip(b.iter()) {
                if va.to_bits() != vb.to_bits() {
                    max_abs_err = max_abs_err.max((va - vb).abs());
                }
            }
        } else if out_dtype_u8 == LSI4_DTYPE_BF16 {
            let a: &[u16] = bytemuck::cast_slice(&y_bl_bytes);
            let b: &[u16] = bytemuck::cast_slice(&y_nat_bytes);
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let fa = f32::from_bits((va as u32) << 16);
                let fb = f32::from_bits((vb as u32) << 16);
                max_abs_err = max_abs_err.max((fa - fb).abs());
            }
        } else {
            let a: &[u16] = bytemuck::cast_slice(&y_bl_bytes);
            let b: &[u16] = bytemuck::cast_slice(&y_nat_bytes);
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let fa = crate::common::float_formats::f16_bits_to_f32(va);
                let fb = crate::common::float_formats::f16_bits_to_f32(vb);
                max_abs_err = max_abs_err.max((fa - fb).abs());
            }
        }

        let size_ok = stored_bytes < native_bytes;
        let speed_ok = is_fp32 || (bitlock_us < native_us);
        let acc_ok = if is_fp32 {
            y_bl_bytes == y_nat_bytes
        } else {
            max_abs_err.is_finite() && max_abs_err <= 1e-2
        };
        let passed = size_ok && speed_ok && acc_ok;
        if is_fp32 {
            fp32_total += 1;
            if passed {
                fp32_passed += 1;
            }
        } else {
            quantized_total += 1;
            if passed {
                quantized_passed += 1;
            }
        }
        rows.push(VulkanColdL3ShapeResult {
            index: idx + 1,
            family: case.name.to_string(),
            m: case.m,
            k: case.k,
            n: case.n,
            stored_bytes,
            native_bytes,
            bytes_saving_pct,
            bitlock_us,
            native_us,
            speedup,
            max_abs_err,
            is_fp32_exact_only: is_fp32,
            passed,
        });
    }

    let all_passed = quantized_passed == quantized_total && fp32_passed == fp32_total;
    Ok(VulkanColdL3GateReport {
        device_summary: vk.profile_summary(),
        eviction_ring_min_bytes: eviction_min_bytes,
        warmup_ms,
        paired_windows,
        quantized_shapes_passed: quantized_passed,
        quantized_shapes_total: quantized_total,
        fp32_shapes_passed: fp32_passed,
        fp32_shapes_total: fp32_total,
        rows,
        all_passed,
    })
}

/// Per-shape Cold-L3 `lm_head` benchmark & zero-flip exactness row (`Phase V.4` gate).
#[derive(Clone, Debug)]
pub struct VulkanColdL3LmHeadResult {
    pub index: usize,
    pub family: String,
    pub m: u32,
    pub k: u32,
    pub stored_bytes: usize,
    pub native_bytes: usize,
    pub bytes_saving_pct: f64,
    pub bitlock_us: f64,
    pub native_us: f64,
    pub speedup: f64,
    pub survivors: u32,
    pub top1_bitlock: usize,
    pub top1_native: usize,
    pub top1_margin: f32,
    pub passed: bool,
}

/// Aggregate Cold-L3 `lm_head` report across all `7` input dtypes (`BF16`, `FP16`, `FP32`,
/// `FP8 E4M3`, `W8A8 INT8`, `GPTQ INT4`, `NVFP4`) on `50304x1024` / `32000x2048` / `32000x4096`.
#[derive(Clone, Debug)]
pub struct VulkanColdL3LmHeadReport {
    pub device_summary: String,
    pub eviction_ring_min_bytes: usize,
    pub warmup_ms: f64,
    pub paired_windows: usize,
    pub rows: Vec<VulkanColdL3LmHeadResult>,
    pub all_passed: bool,
}

/// Execute the mandatory Phase V.4 Cold-L3 `VkQueryPool` `lm_head` gate (`warmup >= 500ms`,
/// `ring >= 256 MiB`, `5` paired windows) on `50304x1024`, `32000x2048`, and `32000x4096` across
/// all `7` input dtypes (`BF16`/`FP16`/`FP32` two-plane `subfmt 7` + `LPB7` `ExactFunnel` plus
/// `FP8 E4M3`/`W8A8 INT8`/`GPTQ INT4`/`NVFP4` single-plane `lm_head`), proving
/// `stored_bytes < native_bytes`, `bitlock_us < native_us`, and `0` top-1 flips (`0` ties).
pub fn run_vulkan_cold_l3_lm_head_gate(
    vk: &crate::backends::vulkan::VulkanBackend,
) -> Result<VulkanColdL3LmHeadReport, String> {
    use crate::backends::vulkan::loader::{
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    };
    use crate::backends::vulkan::VulkanBackend;
    use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
    use crate::codec::{encode_bitlock_v3, AccuracyMode, BitLockV3EncodeSpec};
    use crate::common::disable_flags::DisabledDtypesMask;
    use crate::common::dtypes::{
        DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
        LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
    };
    use crate::common::gpu_abi_layout::{
        parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
        TensorRole, ENC_SPLIT3_BF16, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
        MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
        MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET,
        MC_PLAN_HEADER_WORDS, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS, MC_WORD_PLANES_BYTE_LEN,
        PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_ID_GPU_EXEC_META,
        PLANE_TIER_ROW_ENVELOPE,
    };
    use crate::common::splitmix64_next;
    use std::time::Instant;

    #[derive(Clone, Copy)]
    enum LmHeadKind {
        FunnelBf16,
        FunnelFp16,
        FunnelFp32,
        Fp8Sub25,
        Int8Sub2,
        GptqInt4,
        Nvfp4,
    }
    struct LmHeadCase {
        name: &'static str,
        kind: LmHeadKind,
        m: u32,
        k: u32,
    }

    let cases: &[LmHeadCase] = &[
        LmHeadCase { name: "lm_head_bf16_funnel_50304x1024", kind: LmHeadKind::FunnelBf16, m: 50304, k: 1024 },
        LmHeadCase { name: "lm_head_bf16_funnel_32000x2048", kind: LmHeadKind::FunnelBf16, m: 32000, k: 2048 },
        LmHeadCase { name: "lm_head_bf16_funnel_32000x4096", kind: LmHeadKind::FunnelBf16, m: 32000, k: 4096 },
        LmHeadCase { name: "lm_head_fp16_funnel_50304x1024", kind: LmHeadKind::FunnelFp16, m: 50304, k: 1024 },
        LmHeadCase { name: "lm_head_fp16_funnel_32000x2048", kind: LmHeadKind::FunnelFp16, m: 32000, k: 2048 },
        LmHeadCase { name: "lm_head_fp32_funnel_50304x1024", kind: LmHeadKind::FunnelFp32, m: 50304, k: 1024 },
        LmHeadCase { name: "lm_head_fp8_50304x1024", kind: LmHeadKind::Fp8Sub25, m: 50304, k: 1024 },
        LmHeadCase { name: "lm_head_int8_50304x1024", kind: LmHeadKind::Int8Sub2, m: 50304, k: 1024 },
        LmHeadCase { name: "lm_head_gptq_int4_32000x2048", kind: LmHeadKind::GptqInt4, m: 32000, k: 2048 },
        LmHeadCase { name: "lm_head_nvfp4_32000x2048", kind: LmHeadKind::Nvfp4, m: 32000, k: 2048 },
    ];

    let eviction_min_bytes: usize = 256 * 1024 * 1024;
    let paired_windows: usize = 5;

    // 1. Mandatory >= 500 ms GPU clock stabilization warmup before any timed window.
    let warmup_t0 = Instant::now();
    {
        let wb = vk.create_ro_bytes_padded("vk_lm_warm_w", &vec![0x3Cu8; 4 * 1024 * 1024])?;
        let xb = vk.create_ro_bytes_padded("vk_lm_warm_x", &vec![0x3Cu8; 4096])?;
        let yb = vk.create_rw_zero_buf("vk_lm_warm_y", 4096)?;
        let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let mut g = vk.create_reusable_graph()?;
        g.begin(true)?;
        vk.record_gemv_passthrough_native(
            &mut g,
            VulkanBackend::buf_binding(&wb),
            None,
            None,
            None,
            VulkanBackend::buf_binding(&xb),
            None,
            VulkanBackend::buf_binding(&yb),
            ps_s,
            ps_e,
            1.0,
            1024,
            1,
            2048,
            LSI4_DTYPE_BF16 as u32,
            LSI4_DTYPE_BF16 as u32,
            LSI4_DTYPE_BF16 as u32,
            0,
            0,
            0,
            1024,
            0,
            1u32 << 1,
        )?;
        g.end()?;
        while warmup_t0.elapsed().as_secs_f64() * 1000.0 < 520.0 {
            vk.submit_graph_and_wait(&g)?;
        }
    }
    let warmup_ms = warmup_t0.elapsed().as_secs_f64() * 1000.0;

    let mut rows = Vec::with_capacity(cases.len());
    for (idx, case) in cases.iter().enumerate() {
        let m = case.m as usize;
        let k = case.k as usize;
        let mut rng =
            0x5EED_CAFE_0000_0000u64 ^ (idx as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        let winner_row = ((idx * 3571 + 137) % m) as usize;

        let (dtype_code, native_dt_u8, act_dt_u8, out_dt_u8, raw_bytes): (
            DtypeCode,
            u8,
            u8,
            u8,
            Vec<u8>,
        ) = match case.kind {
            LmHeadKind::FunnelBf16 => {
                let mut w = vec![0u16; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = splitmix64_next(&mut rng);
                        let s = if r == winner_row { 0u16 } else { ((v >> 3) & 1) as u16 };
                        let e = if r == winner_row {
                            125u16 + (((v >> 8) as u16) & 1)
                        } else {
                            122u16 + (((v >> 8) as u16) % 3)
                        };
                        let mt = ((v >> 16) as u16) & 0x7F;
                        w[r * k + c] = (s << 15) | (e << 7) | mt;
                    }
                }
                (DtypeCode::BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, bytemuck::cast_slice(&w).to_vec())
            }
            LmHeadKind::FunnelFp16 => {
                let mut w = vec![0u16; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = splitmix64_next(&mut rng);
                        let s = if r == winner_row { 0u16 } else { ((v >> 3) & 1) as u16 };
                        let e = if r == winner_row {
                            13u16 + (((v >> 8) as u16) & 1)
                        } else {
                            10u16 + (((v >> 8) as u16) % 3)
                        };
                        let mt = ((v >> 16) as u16) & 0x3FF;
                        w[r * k + c] = (s << 15) | (e << 10) | mt;
                    }
                }
                (DtypeCode::F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, LSI4_DTYPE_F16, bytemuck::cast_slice(&w).to_vec())
            }
            LmHeadKind::FunnelFp32 => {
                let mut w = vec![0u32; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = splitmix64_next(&mut rng);
                        let s = if r == winner_row { 0u32 } else { ((v >> 3) & 1) as u32 };
                        let e = if r == winner_row {
                            125u32 + (((v >> 8) as u32) & 1)
                        } else {
                            122u32 + (((v >> 8) as u32) % 3)
                        };
                        let mt = ((v >> 16) as u32) & 0x7F_FFFF;
                        w[r * k + c] = (s << 31) | (e << 23) | mt;
                    }
                }
                (DtypeCode::F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, bytemuck::cast_slice(&w).to_vec())
            }
            LmHeadKind::Fp8Sub25 => {
                let mut w = vec![0u8; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = splitmix64_next(&mut rng);
                        let s = if r == winner_row { 0u8 } else { ((v >> 2) & 1) as u8 };
                        let e = if r == winner_row { 7u8 } else { 4u8 + (((v >> 8) as u8) % 3) };
                        let mt = ((v >> 16) as u8) & 7;
                        w[r * k + c] = (s << 7) | (e << 3) | mt;
                    }
                }
                (DtypeCode::F8E4M3, LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, w)
            }
            LmHeadKind::Int8Sub2 => {
                let mut w = vec![0i8; m * k];
                for r in 0..m {
                    for c in 0..k {
                        let v = splitmix64_next(&mut rng);
                        let q = if r == winner_row {
                            (3 + (v % 4)) as i8
                        } else {
                            (((v % 13) as i32) - 6) as i8
                        };
                        w[r * k + c] = q;
                    }
                }
                (DtypeCode::I8, LSI4_DTYPE_I8, LSI4_DTYPE_I8, LSI4_DTYPE_BF16, bytemuck::cast_slice(&w).to_vec())
            }
            LmHeadKind::GptqInt4 => {
                // 2:4 sparse GPTQ U4 weights (matching subfmt 1 / 3.0 b/w vs 4.0 b/w).
                let mut w = vec![0u8; (m * k) / 2];
                for r in 0..m {
                    for quad in 0..(k / 4) {
                        let v = splitmix64_next(&mut rng);
                        let l0 = (v & 1) as usize;
                        let l1 = 2 + (((v >> 2) & 1) as usize);
                        let mut q = [0u8; 4];
                        if r == winner_row {
                            q[l0] = 7;
                            q[l1] = 7;
                        } else {
                            q[l0] = (1 + ((v >> 4) % 4)) as u8;
                            q[l1] = (1 + ((v >> 12) % 4)) as u8;
                        }
                        let off = r * (k / 2) + quad * 2;
                        w[off] = (q[0] & 0xF) | ((q[1] & 0xF) << 4);
                        w[off + 1] = (q[2] & 0xF) | ((q[3] & 0xF) << 4);
                    }
                }
                (DtypeCode::U4, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, w)
            }
            LmHeadKind::Nvfp4 => {
                // 2:4 sparse NVFP4 weights (matching subfmt 1 / 3.0 b/w vs 4.0 b/w).
                let mut w = vec![0u8; (m * k) / 2];
                for r in 0..m {
                    for quad in 0..(k / 4) {
                        let v = splitmix64_next(&mut rng);
                        let l0 = (v & 1) as usize;
                        let l1 = 2 + (((v >> 2) & 1) as usize);
                        let mut q = [0u8; 4];
                        if r == winner_row {
                            q[l0] = 7;
                            q[l1] = 7;
                        } else {
                            q[l0] = (1 + ((v >> 4) % 4)) as u8;
                            q[l1] = (1 + ((v >> 12) % 4)) as u8;
                        }
                        let off = r * (k / 2) + quad * 2;
                        w[off] = (q[0] & 0xF) | ((q[1] & 0xF) << 4);
                        w[off + 1] = (q[2] & 0xF) | ((q[3] & 0xF) << 4);
                    }
                }
                (DtypeCode::Nvfp4, LSI4_DTYPE_NVFP4, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, w)
            }
        };

        let is_funnel_case = matches!(
            case.kind,
            LmHeadKind::FunnelBf16 | LmHeadKind::FunnelFp16 | LmHeadKind::FunnelFp32
        );
        let spec = BitLockV3EncodeSpec {
            native_dtype: dtype_code,
            role: if is_funnel_case {
                TensorRole::EmbedOrTiedLmHead
            } else {
                TensorRole::LinearWeight2D
            },
            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
            m_rows: case.m,
            k_cols: case.k,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask::default(),
            enable_exact_funnel: is_funnel_case,
            ..Default::default()
        };
        let encoded = encode_bitlock_v3(&spec, &raw_bytes)?;
        let native_bytes = raw_bytes.len();
        let stored_bytes = encoded.payload.len();
        let bytes_saving_pct =
            ((native_bytes as f64 - stored_bytes as f64) / native_bytes as f64) * 100.0;

        // Build positive-biased activation vector so `winner_row` has a clear non-tie margin.
        let x_bytes: Vec<u8> = match act_dt_u8 {
            LSI4_DTYPE_I8 => {
                let mut x = vec![0i8; k];
                for v in &mut x {
                    *v = (4 + (splitmix64_next(&mut rng) % 12)) as i8;
                }
                bytemuck::cast_slice(&x).to_vec()
            }
            LSI4_DTYPE_F32 => {
                let mut x = vec![0f32; k];
                for v in &mut x {
                    *v = 0.25 + ((splitmix64_next(&mut rng) % 64) as f32) * 0.015625;
                }
                bytemuck::cast_slice(&x).to_vec()
            }
            LSI4_DTYPE_F16 => {
                let mut x = vec![0u16; k];
                for v in &mut x {
                    let f = 0.25f32 + ((splitmix64_next(&mut rng) % 64) as f32) * 0.015625;
                    *v = crate::common::float_formats::f32_to_f16_bits_rne_safe(f);
                }
                bytemuck::cast_slice(&x).to_vec()
            }
            _ => {
                let mut x = vec![0u16; k];
                for v in &mut x {
                    let f = 0.25f32 + ((splitmix64_next(&mut rng) % 64) as f32) * 0.015625;
                    *v = crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(f);
                }
                bytemuck::cast_slice(&x).to_vec()
            }
        };

        let (_, entries) = parse_v3_payload_directory_slice(&encoded.payload)?;
        let out_bytes_len = m * if out_dt_u8 == LSI4_DTYPE_F32 { 4 } else { 2 };
        let d_x = vk.create_ro_bytes_padded("vk_lm_x", &x_bytes)?;
        let d_y_bl = vk.create_rw_zero_buf("vk_lm_y_bl", out_bytes_len)?;
        let d_y_nat = vk.create_rw_zero_buf("vk_lm_y_nat", out_bytes_len)?;
        let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let dtypes_pk = (act_dt_u8 as u32)
            | ((out_dt_u8 as u32) << 8)
            | ((native_dt_u8 as u32) << 24);
        let call_flags = 1u32 << 1;

        let ring_slots = eviction_min_bytes.div_ceil(native_bytes.max(1)).clamp(3, 8);
        let mut native_ring = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            native_ring.push(vk.create_ro_bytes_padded("vk_lm_nat", &raw_bytes)?);
        }

        let mut bl_samples_us = Vec::with_capacity(paired_windows);
        let mut nat_samples_us = Vec::with_capacity(paired_windows);
        let mut survivors_out = m as u32;

        if is_funnel_case {
            // Split physical-tail LPB7 Plane-B into VulkanMappedHostBuffer (0 VRAM copies).
            let pa_ent = entries
                .iter()
                .find(|e| {
                    (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                        && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                })
                .ok_or_else(|| format!("{}: missing Plane-A", case.name))?;
            let pb_ent = entries
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16)
                .ok_or_else(|| format!("{}: missing LPB7 Plane-B", case.name))?;
            let b_off = pb_ent.offset_u32 as usize;
            let pa_prefix = &encoded.payload[..b_off];
            let pb_slice = v3_plane_slice(&encoded.payload, pb_ent)?;
            let shdr = parse_swizzled_tile_plane_header(v3_plane_slice(&encoded.payload, pa_ent)?)?;
            let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
            mc_words[MC_WORD_PLANES_BYTE_LEN] = b_off as u32;
            mc_words[MC_WORD_NUM_BUCKETS] = 1;
            mc_words[MC_WORD_NATIVE_DTYPE] = native_dt_u8 as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
                | ((shdr.scale_fmt as u32) << 8)
                | ((shdr.weight_slice_count as u32) << 16)
                | ((shdr.aux_stride_64 as u32) << 24);
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] = pa_ent.elem_dtype as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
            let d_mc = vk.create_ro_bytes_padded("vk_lm_mc", bytemuck::cast_slice(&mc_words))?;
            let pb_host = vk.create_mapped_host_buffer(pb_slice)?;

            // Extract certified row_err[M] from ExecMeta or RowEnvelope.
            let mut row_err_f32 = vec![0.0f32; m];
            if let Some(me) = entries.iter().find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META) {
                let ms = v3_plane_slice(&encoded.payload, me)?;
                let (_, mh, mslice) =
                    crate::codec::parse_gpu_exec_meta_slice(me.offset_u32 as usize, ms)?;
                let re_off = mh.row_err_off_u32 as usize;
                for r in 0..m {
                    row_err_f32[r] = crate::common::binary_io::read_f32_le(&mslice[re_off..], r);
                }
            } else if let Some(re) = entries.iter().find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE) {
                let rs = v3_plane_slice(&encoded.payload, re)?;
                for r in 0..m {
                    let sq = crate::common::binary_io::read_f32_le(rs, r * 4 + 3).max(0.0) as f64;
                    row_err_f32[r] = if sq == 0.0 {
                        0.0
                    } else {
                        ((sq.sqrt() as f32).max(0.0)).next_up()
                    };
                }
            }
            let d_row_err =
                vk.create_ro_bytes_padded("vk_lm_re", bytemuck::cast_slice(&row_err_f32))?;
            let surv_cap = (case.m).min(4096);
            let d_scores = vk.create_rw_zero_buf("vk_lm_sc", m * 4)?;
            let d_part = vk.create_rw_zero_buf("vk_lm_pt", 64 * 4)?;
            let d_cnt = vk.create_rw_zero_buf("vk_lm_ct", 16)?;
            let d_xn = vk.create_rw_zero_buf("vk_lm_xn", 16)?;
            let d_mlb = vk.create_rw_zero_buf("vk_lm_lb", 16)?;
            let d_sidx = vk.create_rw_zero_buf("vk_lm_si", (surv_cap as usize) * 4)?;
            let d_nsurv = vk.create_rw_zero_buf("vk_lm_ns", 16)?;

            let mut bl_ring = Vec::with_capacity(ring_slots);
            for _ in 0..ring_slots {
                bl_ring.push(vk.create_ro_bytes_padded("vk_lm_pa", pa_prefix)?);
            }

            let qpool = vk.create_timestamp_pool(4)?;
            let mut g_pair = vk.create_reusable_graph()?;
            let use_fp32_u128 = matches!(case.kind, LmHeadKind::FunnelFp32);

            // Per-shape untimed symmetric warmup (re-stabilizes GPU GFXCLK/UCLK after CPU
            // encode_bitlock_v3 idle gap before timed Cold-L3 windows).
            g_pair.begin(true)?;
            vk.record_exact_funnel_pipeline(
                &mut g_pair,
                use_fp32_u128,
                VulkanBackend::buf_binding(&bl_ring[0]),
                VulkanBackend::mapped_host_binding(&pb_host),
                VulkanBackend::buf_binding(&d_mc),
                VulkanBackend::buf_binding(&d_row_err),
                VulkanBackend::buf_binding(&d_x),
                None,
                None,
                VulkanBackend::buf_binding(&d_scores),
                VulkanBackend::buf_binding(&d_part),
                VulkanBackend::buf_binding(&d_cnt),
                VulkanBackend::buf_binding(&d_xn),
                VulkanBackend::buf_binding(&d_mlb),
                VulkanBackend::buf_binding(&d_sidx),
                VulkanBackend::buf_binding(&d_nsurv),
                VulkanBackend::buf_binding(&d_y_bl),
                ps_s,
                ps_e,
                ps_s,
                ps_e,
                0x3F80_0000u32,
                0x3F80_0000u32,
                case.m,
                1,
                case.k,
                surv_cap,
                act_dt_u8,
                out_dt_u8,
                0,
                native_dt_u8,
                0,
                false,
                case.m,
                pb_slice.len() as u32,
            )?;
            g_pair.cmd_barrier_compute_rw();
            if use_fp32_u128 {
                vk.record_gemv_strict(
                    &mut g_pair,
                    true,
                    true,
                    VulkanBackend::buf_binding(&native_ring[0]),
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y_nat),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    dtypes_pk,
                    call_flags,
                    case.m,
                )?;
            } else {
                vk.record_gemv_passthrough_native(
                    &mut g_pair,
                    VulkanBackend::buf_binding(&native_ring[0]),
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    VulkanBackend::buf_binding(&d_y_nat),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    native_dt_u8 as u32,
                    act_dt_u8 as u32,
                    out_dt_u8 as u32,
                    0,
                    0,
                    0,
                    case.m,
                    0,
                    call_flags,
                )?;
            }
            g_pair.end()?;
            let case_warm_t0 = Instant::now();
            loop {
                vk.submit_graph_and_wait(&g_pair)?;
                if case_warm_t0.elapsed().as_millis() >= 45 {
                    break;
                }
            }

            for w_idx in 0..paired_windows {
                let bl_first = (w_idx & 1) == 0;
                g_pair.begin(false)?;
                g_pair.cmd_reset_timestamps(&qpool, 0, 4);
                let rec_bl = |g: &mut crate::backends::vulkan::VulkanCommandGraph| -> Result<(), String> {
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
                    for s in 0..ring_slots {
                        vk.record_exact_funnel_pipeline(
                            g,
                            use_fp32_u128,
                            VulkanBackend::buf_binding(&bl_ring[s]),
                            VulkanBackend::mapped_host_binding(&pb_host),
                            VulkanBackend::buf_binding(&d_mc),
                            VulkanBackend::buf_binding(&d_row_err),
                            VulkanBackend::buf_binding(&d_x),
                            None,
                            None,
                            VulkanBackend::buf_binding(&d_scores),
                            VulkanBackend::buf_binding(&d_part),
                            VulkanBackend::buf_binding(&d_cnt),
                            VulkanBackend::buf_binding(&d_xn),
                            VulkanBackend::buf_binding(&d_mlb),
                            VulkanBackend::buf_binding(&d_sidx),
                            VulkanBackend::buf_binding(&d_nsurv),
                            VulkanBackend::buf_binding(&d_y_bl),
                            ps_s,
                            ps_e,
                            ps_s,
                            ps_e,
                            0x3F80_0000u32,
                            0x3F80_0000u32,
                            case.m,
                            1,
                            case.k,
                            surv_cap,
                            act_dt_u8,
                            out_dt_u8,
                            0,
                            native_dt_u8,
                            0,
                            false,
                            case.m,
                            pb_slice.len() as u32,
                        )?;
                        g.cmd_barrier_compute_rw();
                    }
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
                    Ok(())
                };
                let rec_nat = |g: &mut crate::backends::vulkan::VulkanCommandGraph| -> Result<(), String> {
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
                    for s in 0..ring_slots {
                        if use_fp32_u128 {
                            vk.record_gemv_strict(
                                g,
                                true,
                                true,
                                VulkanBackend::buf_binding(&native_ring[s]),
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_y_nat),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                dtypes_pk,
                                call_flags,
                                case.m,
                            )?;
                        } else {
                            vk.record_gemv_passthrough_native(
                                g,
                                VulkanBackend::buf_binding(&native_ring[s]),
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                VulkanBackend::buf_binding(&d_y_nat),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                native_dt_u8 as u32,
                                act_dt_u8 as u32,
                                out_dt_u8 as u32,
                                0,
                                0,
                                0,
                                case.m,
                                0,
                                call_flags,
                            )?;
                        }
                        g.cmd_barrier_compute_rw();
                    }
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
                    Ok(())
                };
                if bl_first {
                    rec_bl(&mut g_pair)?;
                    rec_nat(&mut g_pair)?;
                } else {
                    rec_nat(&mut g_pair)?;
                    rec_bl(&mut g_pair)?;
                }
                g_pair.end()?;
                vk.submit_graph_and_wait(&g_pair)?;
                bl_samples_us.push((qpool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64));
                nat_samples_us.push((qpool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64));
            }
            let mut ns_arr = [0u32; 1];
            vk.readback_into(&d_nsurv, &mut ns_arr)?;
            survivors_out = ns_arr[0];
        } else {
            // Single-plane prequantized lm_head (FP8 E4M3 / W8A8 INT8 / GPTQ INT4 / NVFP4).
            let swiz_planes: Vec<&crate::common::gpu_abi_layout::V3PlaneEntry> = entries
                .iter()
                .filter(|e| {
                    (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                        && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                })
                .collect();
            let mut mc_words =
                vec![0u32; MC_PLAN_HEADER_WORDS + swiz_planes.len() * MC_BUCKET_STRIDE_WORDS];
            mc_words[MC_WORD_PLANES_BYTE_LEN] = encoded.payload.len() as u32;
            mc_words[MC_WORD_NUM_BUCKETS] = swiz_planes.len() as u32;
            mc_words[MC_WORD_NATIVE_DTYPE] = native_dt_u8 as u32;
            let num_b64 = k.div_ceil(64);
            let total_tiles = m.div_ceil(16) * num_b64;
            let mut needs_tdir = swiz_planes.len() > 1;
            for (bi, e) in swiz_planes.iter().enumerate() {
                let shdr = parse_swizzled_tile_plane_header(v3_plane_slice(&encoded.payload, e)?)?;
                if shdr.idx_offset != 0 {
                    needs_tdir = true;
                }
                let bb = MC_PLAN_HEADER_WORDS + bi * MC_BUCKET_STRIDE_WORDS;
                mc_words[bb + MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                mc_words[bb + MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = shdr.weight_slice_offset;
                mc_words[bb + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                mc_words[bb + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                mc_words[bb + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
                    | ((shdr.scale_fmt as u32) << 8)
                    | ((shdr.weight_slice_count as u32) << 16)
                    | ((shdr.aux_stride_64 as u32) << 24);
                mc_words[bb + MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                mc_words[bb + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
            }
            let d_tdir = if needs_tdir {
                let mut tdw = vec![0u32; total_tiles * 2];
                for (bi, e) in swiz_planes.iter().enumerate() {
                    let ps = v3_plane_slice(&encoded.payload, e)?;
                    let shdr = parse_swizzled_tile_plane_header(ps)?;
                    if shdr.idx_offset == 0 {
                        for tid in 0..(shdr.tile_count as usize).min(total_tiles) {
                            tdw[tid * 2] = tid as u32;
                            tdw[tid * 2 + 1] = (bi as u32) | ((shdr.subfmt as u32) << 8);
                        }
                    } else {
                        let ioff = shdr.idx_offset as usize;
                        for ti in 0..(shdr.tile_count as usize) {
                            let tid = crate::common::binary_io::read_u32_le(ps, ioff + ti * 4) as usize;
                            if tid < total_tiles {
                                tdw[tid * 2] = ti as u32;
                                tdw[tid * 2 + 1] = (bi as u32) | ((shdr.subfmt as u32) << 8);
                            }
                        }
                    }
                }
                Some(vk.create_ro_bytes_padded("vk_lm_td", bytemuck::cast_slice(&tdw))?)
            } else {
                None
            };
            let d_mc = vk.create_ro_bytes_padded("vk_lm_mc", bytemuck::cast_slice(&mc_words))?;
            let mut bl_ring = Vec::with_capacity(ring_slots);
            for _ in 0..ring_slots {
                bl_ring.push(vk.create_ro_bytes_padded("vk_lm_bl", &encoded.payload)?);
            }
            let qpool = vk.create_timestamp_pool(4)?;
            let mut g_pair = vk.create_reusable_graph()?;
            let td_bind = d_tdir.as_ref().map(VulkanBackend::buf_binding);

            // Per-shape untimed symmetric warmup (re-stabilizes GPU GFXCLK/UCLK after CPU
            // encode_bitlock_v3 idle gap before timed Cold-L3 windows).
            g_pair.begin(true)?;
            match native_dt_u8 {
                LSI4_DTYPE_F8_E4M3 => vk.record_gemv_fp8_fast(
                    &mut g_pair,
                    VulkanBackend::buf_binding(&bl_ring[0]),
                    VulkanBackend::buf_binding(&d_mc),
                    td_bind,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y_bl),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    dtypes_pk,
                    call_flags,
                    case.m,
                )?,
                LSI4_DTYPE_NVFP4 => vk.record_gemv_nvfp4_fast(
                    &mut g_pair,
                    VulkanBackend::buf_binding(&bl_ring[0]),
                    VulkanBackend::buf_binding(&d_mc),
                    td_bind,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y_bl),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    dtypes_pk,
                    call_flags,
                    case.m,
                )?,
                LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED => vk.record_gemv_gptq_fast(
                    &mut g_pair,
                    VulkanBackend::buf_binding(&bl_ring[0]),
                    VulkanBackend::buf_binding(&d_mc),
                    td_bind,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y_bl),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    dtypes_pk,
                    call_flags,
                    case.m,
                )?,
                _ => vk.record_gemv_int8_fast(
                    &mut g_pair,
                    VulkanBackend::buf_binding(&bl_ring[0]),
                    VulkanBackend::buf_binding(&d_mc),
                    td_bind,
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y_bl),
                    ps_s,
                    ps_e,
                    1.0,
                    case.m,
                    1,
                    case.k,
                    dtypes_pk,
                    call_flags,
                    case.m,
                )?,
            }
            g_pair.cmd_barrier_compute_rw();
            vk.record_gemv_prequant_raw(
                &mut g_pair,
                VulkanBackend::buf_binding(&native_ring[0]),
                None,
                None,
                None,
                VulkanBackend::buf_binding(&d_x),
                None,
                VulkanBackend::buf_binding(&d_y_nat),
                ps_s,
                ps_e,
                1.0,
                case.m,
                1,
                case.k,
                native_dt_u8 as u32,
                act_dt_u8 as u32,
                out_dt_u8 as u32,
                0,
                0,
                0,
                case.m,
                0,
                call_flags,
            )?;
            g_pair.cmd_barrier_compute_rw();
            g_pair.end()?;
            let case_warm_t0 = Instant::now();
            loop {
                vk.submit_graph_and_wait(&g_pair)?;
                if case_warm_t0.elapsed().as_millis() >= 45 {
                    break;
                }
            }

            for w_idx in 0..paired_windows {
                let bl_first = (w_idx & 1) == 0;
                g_pair.begin(false)?;
                g_pair.cmd_reset_timestamps(&qpool, 0, 4);
                let rec_bl = |g: &mut crate::backends::vulkan::VulkanCommandGraph| -> Result<(), String> {
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
                    for s in 0..ring_slots {
                        match native_dt_u8 {
                            LSI4_DTYPE_F8_E4M3 => vk.record_gemv_fp8_fast(
                                g,
                                VulkanBackend::buf_binding(&bl_ring[s]),
                                VulkanBackend::buf_binding(&d_mc),
                                td_bind,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_y_bl),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                dtypes_pk,
                                call_flags,
                                case.m,
                            )?,
                            LSI4_DTYPE_NVFP4 => vk.record_gemv_nvfp4_fast(
                                g,
                                VulkanBackend::buf_binding(&bl_ring[s]),
                                VulkanBackend::buf_binding(&d_mc),
                                td_bind,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_y_bl),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                dtypes_pk,
                                call_flags,
                                case.m,
                            )?,
                            LSI4_DTYPE_U4_PACKED | LSI4_DTYPE_I4_PACKED => vk.record_gemv_gptq_fast(
                                g,
                                VulkanBackend::buf_binding(&bl_ring[s]),
                                VulkanBackend::buf_binding(&d_mc),
                                td_bind,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_y_bl),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                dtypes_pk,
                                call_flags,
                                case.m,
                            )?,
                            _ => vk.record_gemv_int8_fast(
                                g,
                                VulkanBackend::buf_binding(&bl_ring[s]),
                                VulkanBackend::buf_binding(&d_mc),
                                td_bind,
                                VulkanBackend::buf_binding(&d_x),
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                None,
                                VulkanBackend::buf_binding(&d_y_bl),
                                ps_s,
                                ps_e,
                                1.0,
                                case.m,
                                1,
                                case.k,
                                dtypes_pk,
                                call_flags,
                                case.m,
                            )?,
                        }
                        g.cmd_barrier_compute_rw();
                    }
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
                    Ok(())
                };
                let rec_nat = |g: &mut crate::backends::vulkan::VulkanCommandGraph| -> Result<(), String> {
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
                    for s in 0..ring_slots {
                        vk.record_gemv_prequant_raw(
                            g,
                            VulkanBackend::buf_binding(&native_ring[s]),
                            None,
                            None,
                            None,
                            VulkanBackend::buf_binding(&d_x),
                            None,
                            VulkanBackend::buf_binding(&d_y_nat),
                            ps_s,
                            ps_e,
                            1.0,
                            case.m,
                            1,
                            case.k,
                            native_dt_u8 as u32,
                            act_dt_u8 as u32,
                            out_dt_u8 as u32,
                            0,
                            0,
                            0,
                            case.m,
                            0,
                            call_flags,
                        )?;
                        g.cmd_barrier_compute_rw();
                    }
                    g.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
                    Ok(())
                };
                if bl_first {
                    rec_bl(&mut g_pair)?;
                    rec_nat(&mut g_pair)?;
                } else {
                    rec_nat(&mut g_pair)?;
                    rec_bl(&mut g_pair)?;
                }
                g_pair.end()?;
                vk.submit_graph_and_wait(&g_pair)?;
                bl_samples_us.push((qpool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64));
                nat_samples_us.push((qpool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64));
            }
        }

        bl_samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        nat_samples_us.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bitlock_us = bl_samples_us[bl_samples_us.len() / 2];
        let native_us = nat_samples_us[nat_samples_us.len() / 2];
        let speedup = if bitlock_us > 0.0 { native_us / bitlock_us } else { 0.0 };

        let mut y_bl_b = vec![0u8; out_bytes_len];
        let mut y_nat_b = vec![0u8; out_bytes_len];
        vk.readback_into(&d_y_bl, &mut y_bl_b)?;
        vk.readback_into(&d_y_nat, &mut y_nat_b)?;

        let decode_f32_vec = |bytes: &[u8]| -> Vec<f32> {
            match out_dt_u8 {
                LSI4_DTYPE_F32 => bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
                LSI4_DTYPE_F16 => bytemuck::cast_slice::<u8, u16>(bytes)
                    .iter()
                    .map(|&h| crate::common::float_formats::f16_bits_to_f32(h))
                    .collect(),
                _ => bytemuck::cast_slice::<u8, u16>(bytes)
                    .iter()
                    .map(|&b| f32::from_bits((b as u32) << 16))
                    .collect(),
            }
        };
        let vb = decode_f32_vec(&y_bl_b);
        let vn = decode_f32_vec(&y_nat_b);
        let argmax_and_margin = |v: &[f32]| -> (usize, f32) {
            let mut best_i = 0usize;
            let mut best_v = f32::NEG_INFINITY;
            let mut second_v = f32::NEG_INFINITY;
            for (i, &x) in v.iter().enumerate() {
                if x > best_v {
                    second_v = best_v;
                    best_v = x;
                    best_i = i;
                } else if x > second_v {
                    second_v = x;
                }
            }
            (best_i, best_v - second_v)
        };
        let (top1_bl, margin_bl) = argmax_and_margin(&vb);
        let (top1_nat, _) = argmax_and_margin(&vn);
        let passed = stored_bytes < native_bytes
            && bitlock_us < native_us
            && top1_bl == top1_nat
            && margin_bl > 0.0;

        rows.push(VulkanColdL3LmHeadResult {
            index: idx + 1,
            family: case.name.to_string(),
            m: case.m,
            k: case.k,
            stored_bytes,
            native_bytes,
            bytes_saving_pct,
            bitlock_us,
            native_us,
            speedup,
            survivors: survivors_out,
            top1_bitlock: top1_bl,
            top1_native: top1_nat,
            top1_margin: margin_bl,
            passed,
        });
    }

    let all_passed = rows.iter().all(|r| r.passed);
    Ok(VulkanColdL3LmHeadReport {
        device_summary: vk.profile_summary(),
        eviction_ring_min_bytes: eviction_min_bytes,
        warmup_ms,
        paired_windows,
        rows,
        all_passed,
    })
}

/// Result row for a single Phase V.5 Cold-L3 paired `MoE` or `Conv` (`groups=1` / `groups>1`) shape.
#[derive(Clone, Debug, Serialize)]
pub struct VulkanColdL3MoeConvResult {
    pub index: usize,
    pub name: String,
    pub stored_bytes: usize,
    pub native_bytes: usize,
    pub bytes_saving_pct: f64,
    pub bitlock_us: f64,
    pub native_us: f64,
    pub speedup: f64,
    pub max_abs_diff: f32,
    pub zero_ulp_exact: bool,
    pub passed: bool,
}

/// Complete Phase V.5 Vulkan Cold-L3 paired `MoE` & `Conv` benchmark report (`VkQueryPool`).
#[derive(Clone, Debug, Serialize)]
pub struct VulkanColdL3MoeConvReport {
    pub device_summary: String,
    pub eviction_ring_min_bytes: usize,
    pub warmup_ms: f64,
    pub paired_windows: usize,
    pub rows: Vec<VulkanColdL3MoeConvResult>,
    pub all_passed: bool,
}

/// Execute the mandatory Phase V.5 Vulkan Cold-L3 paired GPU benchmark gate (`VkQueryPool`,
/// `warmup >= 500 ms`, eviction ring `>= 256 MiB`, `5` alternating paired windows) proving
/// compressed `MoE` (`BF16`, `FP16`) and compressed `Conv` (`groups=1` `Conv2d`, `groups=16`
/// `Conv1d`) beat native `Passthrough` in both `stored_bytes < native_bytes` and
/// `bitlock_us < native_us` with `0`-ULP exact parity.
pub fn run_vulkan_cold_l3_moe_and_conv_gate(
    vk: &crate::backends::vulkan::VulkanBackend,
) -> Result<VulkanColdL3MoeConvReport, String> {
    use crate::backends::vulkan::loader::{
        VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT,
    };
    use crate::backends::vulkan::{
        VulkanBackend, VulkanDeviceBuffer, VulkanMoeExpertEntry, VulkanMoeFamily,
        VulkanMoeProjDesc, VK_MOE_AUX_PASSTHROUGH, VK_MOE_PROJ_FLAG_ACTIVE,
        VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU, VK_MOE_PROJ_FLAG_IS_PASSTHROUGH, VK_MOE_W_DTYPES_PK,
        VK_MOE_W_K_COLS, VK_MOE_W_MC_PLAN_LO, VK_MOE_W_M_TOTAL_ROWS, VK_MOE_W_PLANES_BYTES,
        VK_MOE_W_PLANES_LO, VK_MOE_W_PROJ_FLAGS, VK_MOE_W_POST_SCALE_EXP_FLAGS, VK_MOE_W_POST_SCALE_SIG32,
        VK_MOE_W_ROW_OFFSET, VK_MOE_W_SCALE2_BITS,
    };
    use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
    use crate::codec::{
        encode_bitlock_v3, parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice,
        DisabledDtypesMask, BitLockV3EncodeSpec, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    };
    use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16};
    use crate::common::gpu_abi_layout::{
        compute_recip_u32, AccuracyMode, Lsi4Conv3dParams, Lsi4ConvTransposeParams, TensorRole,
        LSI4_CONV_FLAG_NONE, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
        MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
        MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET,
        MC_PLAN_HEADER_WORDS, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS, MC_WORD_PLANES_BYTE_LEN,
        TILE_SCALE_EXP8_16, TILE_SUBFMT_BF16_8OCT_11BIT, TILE_SUBFMT_FP16_8OCT_14BIT,
    };
    use crate::common::prng::splitmix64_next;

    let eviction_min_bytes: usize = 256 * 1024 * 1024;
    let paired_windows: usize = 5;

    let qpool = vk.create_timestamp_pool(4)?;

    // 1. Mandatory >= 520 ms GPU frequency warmup.
    let warmup_t0 = std::time::Instant::now();
    {
        let w_raw = vec![0x3F80u16; 1024 * 2048];
        let x_raw = vec![0x3F80u16; 2048];
        let wb = vk.create_ro_bytes_padded("v5_warm_w", bytemuck::cast_slice(&w_raw))?;
        let xb = vk.create_ro_bytes_padded("v5_warm_x", bytemuck::cast_slice(&x_raw))?;
        let yb = vk.create_rw_zero_buf("v5_warm_y", 1024 * 2)?;
        let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let mut g = vk.create_reusable_graph()?;
        g.begin(true)?;
        vk.record_gemv_passthrough_native(
            &mut g,
            VulkanBackend::buf_binding(&wb),
            None,
            None,
            None,
            VulkanBackend::buf_binding(&xb),
            None,
            VulkanBackend::buf_binding(&yb),
            ps_s,
            ps_e,
            1.0,
            1024,
            1,
            2048,
            LSI4_DTYPE_BF16 as u32,
            LSI4_DTYPE_BF16 as u32,
            LSI4_DTYPE_BF16 as u32,
            0,
            0,
            0,
            1024,
            0,
            1u32 << 1,
        )?;
        g.end()?;
        while warmup_t0.elapsed().as_secs_f64() * 1000.0 < 520.0 {
            vk.submit_graph_and_wait(&g)?;
        }
    }
    let warmup_ms = warmup_t0.elapsed().as_secs_f64() * 1000.0;

    // Helper: generate realistic narrow-exponent LLM BF16/FP16 weights.
    let make_llm_u16_weights = |n_elems: usize, is_fp16: bool, seed: u64| -> Vec<u8> {
        let mut rng = seed;
        let mut out = vec![0u16; n_elems];
        for v_out in &mut out {
            let v = splitmix64_next(&mut rng);
            let s = ((v >> 3) & 1) as u16;
            if is_fp16 {
                let e = 11u16 + (((v >> 8) as u16) % 3);
                let mt = ((v >> 16) as u16) & 0x3FF;
                *v_out = (s << 15) | (e << 10) | mt;
            } else {
                let e = 122u16 + (((v >> 8) as u16) % 3);
                let mt = ((v >> 16) as u16) & 0x7F;
                *v_out = (s << 15) | (e << 7) | mt;
            }
        }
        bytemuck::cast_slice(&out).to_vec()
    };

    // Helper: encode [rows x cols] u16 raw bytes into V3LT + mc_words.
    let encode_v3lt_and_mc = |raw: &[u8],
                              rows: usize,
                              cols: usize,
                              is_fp16: bool,
                              role: TensorRole|
     -> Result<(Vec<u8>, Vec<u32>), String> {
        let dc = if is_fp16 {
            DtypeCode::F16
        } else {
            DtypeCode::BF16
        };
        let dt_u8 = if is_fp16 {
            LSI4_DTYPE_F16
        } else {
            LSI4_DTYPE_BF16
        };
        let spec = BitLockV3EncodeSpec {
            native_dtype: dc,
            role,
            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
            m_rows: rows as u32,
            k_cols: cols as u32,
            num_experts: 1,
            // Legacy `Bf16Fast` (`record_moe_4launch_pipeline` / `record_gemm_bf16_fast`) consumes
            // `TILE_SUBFMT_BF16_8OCT_11BIT` (`subfmt 22`) rather than `subfmt 32`.
            disabled_dtypes: DisabledDtypesMask::default(),
            ..Default::default()
        };
        let enc = if is_fp16 {
            encode_bitlock_v3(&spec, raw)?
        } else {
            crate::codec::swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid_no_two_plane(
                &spec,
                AccuracyMode::from_u8(1).unwrap(),
                raw,
                raw,
                rows,
                cols,
            )?
        };
        let (_hdr, entries) = parse_v3_payload_directory_slice(&enc.payload)?;
        let mut bkts = Vec::new();
        let mut n_bkt = 0u32;
        for &e in entries {
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let off = e.offset_u32 as usize;
                let sh = parse_swizzled_tile_plane_header(&enc.payload[off..off + 32])?;
                let mut b = [0u32; MC_BUCKET_STRIDE_WORDS];
                b[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                b[MC_BUCKET_WORD_WEIGHT_SLICE_OFFSET] = sh.weight_slice_offset;
                b[MC_BUCKET_WORD_SCALE_OFFSET] = sh.scale_offset;
                b[MC_BUCKET_WORD_AUX_OFFSET] = sh.aux_offset;
                b[MC_BUCKET_WORD_SUBFMT_CFG] = (sh.subfmt as u32)
                    | ((sh.scale_fmt as u32) << 8)
                    | ((sh.weight_slice_count as u32) << 16)
                    | ((sh.aux_stride_64 as u32) << 24);
                b[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                b[MC_BUCKET_WORD_TILE_COUNT] = sh.tile_count;
                bkts.extend_from_slice(&b);
                n_bkt += 1;
            }
        }
        let mut mc = vec![0u32; MC_PLAN_HEADER_WORDS + bkts.len()];
        mc[MC_WORD_PLANES_BYTE_LEN] = enc.payload.len() as u32;
        mc[MC_WORD_NUM_BUCKETS] = n_bkt;
        mc[MC_WORD_NATIVE_DTYPE] = dt_u8 as u32;
        mc[MC_PLAN_HEADER_WORDS..].copy_from_slice(&bkts);
        Ok((enc.payload, mc))
    };

    let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
    let mut rows: Vec<VulkanColdL3MoeConvResult> = Vec::new();

    // ------------------------------------------------------------------------
    // Cases 1 & 2: Compressed 4-Launch MoE (BF16 & FP16, N=1, E=4, top_k=2, 2048x2048)
    // ------------------------------------------------------------------------
    for (c_idx, &(name, is_fp16)) in [
        ("MoE 4-Launch BF16 (N=1, E=4, k=2, 2048x2048)", false),
        ("MoE 4-Launch FP16 (N=1, E=4, k=2, 2048x2048)", true),
    ]
    .iter()
    .enumerate()
    {
        let num_e = 4usize;
        let inter = 2048usize;
        let hidden = 2048usize;
        let top_k = 2usize;
        let dt_u8 = if is_fp16 {
            LSI4_DTYPE_F16
        } else {
            LSI4_DTYPE_BF16
        };
        let fam = if is_fp16 {
            VulkanMoeFamily::Fp16Fast
        } else {
            VulkanMoeFamily::Bf16Fast
        };
        let fam_id = if is_fp16 { 1u32 } else { 0u32 };

        let gu_raw = make_llm_u16_weights(
            num_e * 2 * inter * hidden,
            is_fp16,
            0xA100_0001u64 + (c_idx as u64) * 17,
        );
        let dn_raw = make_llm_u16_weights(
            num_e * hidden * inter,
            is_fp16,
            0xB200_0002u64 + (c_idx as u64) * 17,
        );
        let (gu_v3, gu_mc) = encode_v3lt_and_mc(
            &gu_raw,
            num_e * 2 * inter,
            hidden,
            is_fp16,
            TensorRole::MoeExpert3D,
        )?;
        let (dn_v3, dn_mc) = encode_v3lt_and_mc(
            &dn_raw,
            num_e * hidden,
            inter,
            is_fp16,
            TensorRole::MoeExpert3D,
        )?;

        let native_bytes = gu_raw.len() + dn_raw.len();
        let stored_bytes = gu_v3.len() + dn_v3.len() + (gu_mc.len() + dn_mc.len()) * 4;
        let bytes_saving_pct = (1.0 - (stored_bytes as f64) / (native_bytes as f64)) * 100.0;

        // Touched bytes per call = top_k / num_e of native_bytes (~50 MiB); ring_slots=6 -> ~300 MiB touched >> 64 MiB L3!
        let touched_per_slot = (native_bytes * top_k) / num_e;
        let ring_slots = eviction_min_bytes.div_ceil(touched_per_slot).max(4);

        let build_moe_table = |gu_buf: &VulkanDeviceBuffer,
                               gu_mc_opt: Option<&VulkanDeviceBuffer>,
                               dn_buf: &VulkanDeviceBuffer,
                               dn_mc_opt: Option<&VulkanDeviceBuffer>,
                               is_pt: bool|
         -> Result<VulkanDeviceBuffer, String> {
            let mut entries = vec![VulkanMoeExpertEntry::default(); num_e];
            let aux_fl = if is_pt { VK_MOE_AUX_PASSTHROUGH } else { 0 };
            let p_fl_gu = VK_MOE_PROJ_FLAG_ACTIVE
                | VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU
                | if is_pt {
                    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH
                } else {
                    0
                };
            let p_fl_dn = VK_MOE_PROJ_FLAG_ACTIVE
                | if is_pt {
                    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH
                } else {
                    0
                };
            let dtypes_pk = (dt_u8 as u32) | (fam_id << 16) | (aux_fl << 24);
            for (eid, entry) in entries.iter_mut().enumerate() {
                for (slot_i, row_off) in [(0usize, eid * 2 * inter), (1usize, eid * 2 * inter + inter)] {
                    let mut p = VulkanMoeProjDesc::default();
                    p.set_bda(VK_MOE_W_PLANES_LO, gu_buf.device_address());
                    if let Some(mc) = gu_mc_opt {
                        p.set_bda(VK_MOE_W_MC_PLAN_LO, mc.device_address());
                    }
                    p.words[VK_MOE_W_ROW_OFFSET] = row_off as u32;
                    p.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * 2 * inter) as u32;
                    p.words[VK_MOE_W_K_COLS] = hidden as u32;
                    p.words[VK_MOE_W_POST_SCALE_SIG32] = ps_s;
                    p.words[VK_MOE_W_POST_SCALE_EXP_FLAGS] = ps_e;
                    p.words[VK_MOE_W_SCALE2_BITS] = 0x3F80_0000u32;
                    p.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                    p.words[VK_MOE_W_PLANES_BYTES] = gu_buf.byte_len() as u32;
                    p.words[VK_MOE_W_PROJ_FLAGS] = p_fl_gu;
                    entry.projs[slot_i] = p;
                }
                let mut pd = VulkanMoeProjDesc::default();
                pd.set_bda(VK_MOE_W_PLANES_LO, dn_buf.device_address());
                if let Some(mc) = dn_mc_opt {
                    pd.set_bda(VK_MOE_W_MC_PLAN_LO, mc.device_address());
                }
                pd.words[VK_MOE_W_ROW_OFFSET] = (eid * hidden) as u32;
                pd.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * hidden) as u32;
                pd.words[VK_MOE_W_K_COLS] = inter as u32;
                pd.words[VK_MOE_W_POST_SCALE_SIG32] = ps_s;
                pd.words[VK_MOE_W_POST_SCALE_EXP_FLAGS] = ps_e;
                pd.words[VK_MOE_W_SCALE2_BITS] = 0x3F80_0000u32;
                pd.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                pd.words[VK_MOE_W_PLANES_BYTES] = dn_buf.byte_len() as u32;
                pd.words[VK_MOE_W_PROJ_FLAGS] = p_fl_dn;
                entry.projs[2] = pd;
            }
            vk.create_ro_bytes_padded("v5_cl3_moe_tab", bytemuck::cast_slice(&entries))
        };

        let mut bl_slots: Vec<(
            VulkanDeviceBuffer,
            VulkanDeviceBuffer,
            VulkanDeviceBuffer,
            VulkanDeviceBuffer,
            VulkanDeviceBuffer,
        )> = Vec::with_capacity(ring_slots);
        let mut nat_slots: Vec<(VulkanDeviceBuffer, VulkanDeviceBuffer, VulkanDeviceBuffer)> =
            Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            let g_b = vk.create_ro_bytes_padded("v5_bl_gu", &gu_v3)?;
            let g_m = vk.create_ro_bytes_padded("v5_bl_gumc", bytemuck::cast_slice(&gu_mc))?;
            let d_b = vk.create_ro_bytes_padded("v5_bl_dn", &dn_v3)?;
            let d_m = vk.create_ro_bytes_padded("v5_bl_dnmc", bytemuck::cast_slice(&dn_mc))?;
            let tab = build_moe_table(&g_b, Some(&g_m), &d_b, Some(&d_m), false)?;
            bl_slots.push((g_b, g_m, d_b, d_m, tab));

            let ng_b = vk.create_ro_bytes_padded("v5_nat_gu", &gu_raw)?;
            let nd_b = vk.create_ro_bytes_padded("v5_nat_dn", &dn_raw)?;
            let ntab = build_moe_table(&ng_b, None, &nd_b, None, true)?;
            nat_slots.push((ng_b, nd_b, ntab));
        }

        let x_bytes = make_llm_u16_weights(hidden, is_fp16, 0xC300_0003u64 + c_idx as u64);
        let d_x = vk.create_ro_bytes_padded("v5_moe_x", &x_bytes)?;
        let eids: [i32; 2] = [1, 3];
        let ews: [f32; 2] = [0.625, 0.375];
        let d_eids = vk.create_ro_bytes_padded("v5_moe_eids", bytemuck::cast_slice(&eids))?;
        let d_ews = vk.create_ro_bytes_padded("v5_moe_ews", bytemuck::cast_slice(&ews))?;
        let d_cnts = vk.create_rw_zero_buf("v5_moe_ecnt", num_e * 8)?;
        let d_routes = vk.create_rw_zero_buf("v5_moe_rt", top_k * 8)?;
        let d_wl = vk.create_rw_zero_buf("v5_moe_wl", top_k * 16)?;
        let d_ct = vk.create_rw_zero_buf("v5_moe_ct", 16)?;
        let d_inter = vk.create_rw_zero_buf("v5_moe_inter", top_k * inter * 4)?;
        let d_sticky = vk.create_rw_zero_buf("v5_moe_sticky", top_k * hidden * 16)?;
        let d_y_bl = vk.create_rw_zero_buf("v5_moe_y_bl", hidden * 2)?;
        let d_y_nat = vk.create_rw_zero_buf("v5_moe_y_nat", hidden * 2)?;

        let is_mc_uni_fast = |mc: &[u32], fp16: bool| -> bool {
            mc.len() >= MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS
                && mc[MC_WORD_NUM_BUCKETS] == 1
                && {
                    let cfg4 = mc[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG];
                    let sf = (cfg4 & 0xFF) as u8;
                    let scf = ((cfg4 >> 8) & 0xFF) as u8;
                    scf == TILE_SCALE_EXP8_16
                        && sf == if fp16 {
                            TILE_SUBFMT_FP16_8OCT_14BIT
                        } else {
                            TILE_SUBFMT_BF16_8OCT_11BIT
                        }
                }
        };
        let gu_uni_fast = is_mc_uni_fast(&gu_mc, is_fp16);
        let dn_uni_fast = is_mc_uni_fast(&dn_mc, is_fp16);

        let mut g_bl = vk.create_reusable_graph()?;
        g_bl.begin(true)?;
        g_bl.cmd_reset_timestamps(&qpool, 0, 2);
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        for slot in &bl_slots {
            vk.record_moe_4launch_pipeline(
                &mut g_bl,
                fam,
                fam,
                true,
                gu_uni_fast,
                dn_uni_fast,
                VulkanBackend::buf_binding(&slot.4),
                None,
                VulkanBackend::buf_binding(&d_eids),
                Some(VulkanBackend::buf_binding(&d_ews)),
                VulkanBackend::buf_binding(&d_cnts),
                VulkanBackend::buf_binding(&d_routes),
                VulkanBackend::buf_binding(&d_wl),
                VulkanBackend::buf_binding(&d_ct),
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_inter),
                VulkanBackend::buf_binding(&d_sticky),
                VulkanBackend::buf_binding(&d_y_bl),
                num_e as u32,
                1,
                top_k as u32,
                inter as u32,
                hidden as u32,
                dt_u8,
                dt_u8 as u32,
                dt_u8 as u32,
                0x3F80_0000u32,
            )?;
            g_bl.cmd_barrier_compute_rw();
        }
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        g_bl.end()?;

        let mut g_nat = vk.create_reusable_graph()?;
        g_nat.begin(true)?;
        g_nat.cmd_reset_timestamps(&qpool, 2, 2);
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
        for slot in &nat_slots {
            vk.record_moe_4launch_pipeline(
                &mut g_nat,
                fam,
                fam,
                true,
                false,
                false,
                VulkanBackend::buf_binding(&slot.2),
                None,
                VulkanBackend::buf_binding(&d_eids),
                Some(VulkanBackend::buf_binding(&d_ews)),
                VulkanBackend::buf_binding(&d_cnts),
                VulkanBackend::buf_binding(&d_routes),
                VulkanBackend::buf_binding(&d_wl),
                VulkanBackend::buf_binding(&d_ct),
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_inter),
                VulkanBackend::buf_binding(&d_sticky),
                VulkanBackend::buf_binding(&d_y_nat),
                num_e as u32,
                1,
                top_k as u32,
                inter as u32,
                hidden as u32,
                dt_u8,
                dt_u8 as u32,
                dt_u8 as u32,
                0x3F80_0000u32,
            )?;
            g_nat.cmd_barrier_compute_rw();
        }
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
        g_nat.end()?;

        // Symmetric untimed warmup re-stabilizing GFXCLK/UCLK after CPU encode + H2D ring upload.
        let case_warm_t0 = std::time::Instant::now();
        loop {
            vk.submit_graph_and_wait(&g_bl)?;
            vk.submit_graph_and_wait(&g_nat)?;
            if case_warm_t0.elapsed().as_millis() >= 25 {
                break;
            }
        }

        let mut bl_us_samples = Vec::with_capacity(paired_windows);
        let mut nat_us_samples = Vec::with_capacity(paired_windows);
        for w in 0..paired_windows {
            if (w & 1) == 0 {
                vk.submit_graph_and_wait(&g_bl)?;
                vk.submit_graph_and_wait(&g_nat)?;
            } else {
                vk.submit_graph_and_wait(&g_nat)?;
                vk.submit_graph_and_wait(&g_bl)?;
            }
            bl_us_samples.push((qpool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64));
            nat_us_samples.push((qpool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64));
        }
        bl_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        nat_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bitlock_us = bl_us_samples[paired_windows / 2];
        let native_us = nat_us_samples[paired_windows / 2];
        let speedup = if bitlock_us > 0.0 {
            native_us / bitlock_us
        } else {
            0.0
        };

        let mut y_bl_h = vec![0u8; hidden * 2];
        let mut y_nat_h = vec![0u8; hidden * 2];
        vk.readback_into(&d_y_bl, &mut y_bl_h)?;
        vk.readback_into(&d_y_nat, &mut y_nat_h)?;
        let zero_ulp_exact = y_bl_h == y_nat_h;
        let max_abs_diff = bytemuck::cast_slice::<u8, u16>(&y_bl_h)
            .iter()
            .zip(bytemuck::cast_slice::<u8, u16>(&y_nat_h).iter())
            .map(|(&a, &b)| {
                let fa = if is_fp16 {
                    crate::common::float_formats::f16_bits_to_f32(a)
                } else {
                    f32::from_bits((a as u32) << 16)
                };
                let fb = if is_fp16 {
                    crate::common::float_formats::f16_bits_to_f32(b)
                } else {
                    f32::from_bits((b as u32) << 16)
                };
                (fa - fb).abs()
            })
            .fold(0.0f32, f32::max);
        let passed = stored_bytes < native_bytes && bitlock_us < native_us && zero_ulp_exact;
        rows.push(VulkanColdL3MoeConvResult {
            index: rows.len() + 1,
            name: name.to_string(),
            stored_bytes,
            native_bytes,
            bytes_saving_pct,
            bitlock_us,
            native_us,
            speedup,
            max_abs_diff,
            zero_ulp_exact,
            passed,
        });
    }

    // ------------------------------------------------------------------------
    // Case 3: Compressed Conv2d groups=1 BF16 (C_out=2048, C_in=256, k=3x3 -> k_patch=2304, B=1, 4x4)
    // ------------------------------------------------------------------------
    {
        let c_out = 2048usize;
        let c_in = 256usize;
        let k_patch = c_in * 9; // 2304
        let h_in = 6u32;
        let w_in = 6u32;
        let h_out = 4u32;
        let w_out = 4u32;
        let s_out = h_out * w_out; // 16
        let bs = s_out;
        let w_raw = make_llm_u16_weights(c_out * k_patch, false, 0xD400_0004u64);
        let (w_v3, w_mc) =
            encode_v3lt_and_mc(&w_raw, c_out, k_patch, false, TensorRole::Conv1dWeight)?;
        let native_bytes = w_raw.len();
        let stored_bytes = w_v3.len() + w_mc.len() * 4;
        let bytes_saving_pct = (1.0 - (stored_bytes as f64) / (native_bytes as f64)) * 100.0;
        let ring_slots = eviction_min_bytes.div_ceil(native_bytes).max(4);

        let mut bl_slots: Vec<(VulkanDeviceBuffer, VulkanDeviceBuffer)> =
            Vec::with_capacity(ring_slots);
        let mut nat_slots: Vec<VulkanDeviceBuffer> = Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            bl_slots.push((
                vk.create_ro_bytes_padded("v5_c2d_bl_w", &w_v3)?,
                vk.create_ro_bytes_padded("v5_c2d_bl_mc", bytemuck::cast_slice(&w_mc))?,
            ));
            nat_slots.push(vk.create_ro_bytes_padded("v5_c2d_nat_w", &w_raw)?);
        }

        let x_raw = make_llm_u16_weights(c_in * (h_in * w_in) as usize, false, 0xD400_0005u64);
        let d_x = vk.create_ro_bytes_padded("v5_c2d_x", &x_raw)?;
        let d_col = vk.create_rw_zero_buf("v5_c2d_col", (bs as usize) * k_patch * 2)?;
        let d_nhwc = vk.create_rw_zero_buf("v5_c2d_nhwc", (bs as usize) * c_out * 2)?;
        let d_y_bl = vk.create_rw_zero_buf("v5_c2d_y_bl", (bs as usize) * c_out * 2)?;
        let d_y_nat = vk.create_rw_zero_buf("v5_c2d_y_nat", (bs as usize) * c_out * 2)?;

        let conv_p = Lsi4Conv3dParams {
            batch_size: 1,
            groups: 1,
            in_channels_per_group: c_in as u32,
            out_channels_per_group: c_out as u32,
            d_in: 1,
            h_in,
            w_in,
            k_d: 1,
            k_h: 3,
            k_w: 3,
            stride_d: 1,
            stride_h: 1,
            stride_w: 1,
            pad_d: 0,
            pad_h: 0,
            pad_w: 0,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
            d_out: 1,
            h_out,
            w_out,
            out_hw: s_out,
            spatial_out_elems: s_out,
            k_hw: 9,
            k_dhw: 9,
            k_patch: k_patch as u32,
            in_hw: h_in * w_in,
            in_dhw: h_in * w_in,
            flags: LSI4_CONV_FLAG_NONE,
            recip_w_out: compute_recip_u32(w_out),
            recip_out_hw: compute_recip_u32(s_out),
            recip_s_out: compute_recip_u32(s_out),
            recip_k_w: compute_recip_u32(3),
            recip_k_hw: compute_recip_u32(9),
            recip_k_dhw: compute_recip_u32(9),
        };
        let tr_p = Lsi4ConvTransposeParams {
            batch_size: 1,
            groups: 1,
            spatial_out_elems: s_out,
            out_channels_per_group: c_out as u32,
        };
        let dtypes_pk = (LSI4_DTYPE_BF16 as u32)
            | ((LSI4_DTYPE_BF16 as u32) << 8)
            | ((LSI4_DTYPE_BF16 as u32) << 24);
        let call_fl = 1u32 << 1; // WRITE_ROWMAJOR_TYPED

        let mut g_bl = vk.create_reusable_graph()?;
        g_bl.begin(true)?;
        g_bl.cmd_reset_timestamps(&qpool, 0, 2);
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        for (wb, mcb) in &bl_slots {
            vk.record_conv3d_im2col(
                &mut g_bl,
                false,
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_col),
                &conv_p,
            )?;
            g_bl.cmd_barrier_compute_rw();
            vk.record_gemm_bf16_fast(
                &mut g_bl,
                VulkanBackend::buf_binding(wb),
                VulkanBackend::buf_binding(mcb),
                None,
                VulkanBackend::buf_binding(&d_col),
                None,
                None,
                None,
                None,
                VulkanBackend::buf_binding(&d_nhwc),
                ps_s,
                ps_e,
                c_out as u32,
                bs,
                k_patch as u32,
                dtypes_pk,
                call_fl,
                c_out as u32,
            )?;
            g_bl.cmd_barrier_compute_rw();
            vk.record_conv_nhwc_to_nchw(
                &mut g_bl,
                false,
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_y_bl),
                &tr_p,
            )?;
            g_bl.cmd_barrier_compute_rw();
        }
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        g_bl.end()?;

        let mut g_nat = vk.create_reusable_graph()?;
        g_nat.begin(true)?;
        g_nat.cmd_reset_timestamps(&qpool, 2, 2);
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
        for wb in &nat_slots {
            vk.record_conv3d_im2col(
                &mut g_nat,
                false,
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_col),
                &conv_p,
            )?;
            g_nat.cmd_barrier_compute_rw();
            vk.record_gemm_passthrough_bf16(
                &mut g_nat,
                VulkanBackend::buf_binding(wb),
                VulkanBackend::buf_binding(&d_col),
                None,
                VulkanBackend::buf_binding(&d_nhwc),
                ps_s,
                ps_e,
                c_out as u32,
                bs,
                k_patch as u32,
                dtypes_pk,
                call_fl,
                c_out as u32,
            )?;
            g_nat.cmd_barrier_compute_rw();
            vk.record_conv_nhwc_to_nchw(
                &mut g_nat,
                false,
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_y_nat),
                &tr_p,
            )?;
            g_nat.cmd_barrier_compute_rw();
        }
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
        g_nat.end()?;

        // Symmetric untimed warmup re-stabilizing GFXCLK/UCLK after CPU encode + H2D ring upload.
        let case_warm_t0 = std::time::Instant::now();
        loop {
            vk.submit_graph_and_wait(&g_bl)?;
            vk.submit_graph_and_wait(&g_nat)?;
            if case_warm_t0.elapsed().as_millis() >= 25 {
                break;
            }
        }

        let mut bl_us_samples = Vec::with_capacity(paired_windows);
        let mut nat_us_samples = Vec::with_capacity(paired_windows);
        for w in 0..paired_windows {
            if (w & 1) == 0 {
                vk.submit_graph_and_wait(&g_bl)?;
                vk.submit_graph_and_wait(&g_nat)?;
            } else {
                vk.submit_graph_and_wait(&g_nat)?;
                vk.submit_graph_and_wait(&g_bl)?;
            }
            bl_us_samples.push((qpool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64));
            nat_us_samples.push((qpool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64));
        }
        bl_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        nat_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bitlock_us = bl_us_samples[paired_windows / 2];
        let native_us = nat_us_samples[paired_windows / 2];
        let speedup = if bitlock_us > 0.0 {
            native_us / bitlock_us
        } else {
            0.0
        };

        let mut y_bl_h = vec![0u8; (bs as usize) * c_out * 2];
        let mut y_nat_h = vec![0u8; (bs as usize) * c_out * 2];
        vk.readback_into(&d_y_bl, &mut y_bl_h)?;
        vk.readback_into(&d_y_nat, &mut y_nat_h)?;
        let zero_ulp_exact = y_bl_h == y_nat_h;
        let max_abs_diff = bytemuck::cast_slice::<u8, u16>(&y_bl_h)
            .iter()
            .zip(bytemuck::cast_slice::<u8, u16>(&y_nat_h).iter())
            .map(|(&a, &b)| {
                (f32::from_bits((a as u32) << 16) - f32::from_bits((b as u32) << 16)).abs()
            })
            .fold(0.0f32, f32::max);
        let passed = stored_bytes < native_bytes && bitlock_us < native_us && zero_ulp_exact;
        rows.push(VulkanColdL3MoeConvResult {
            index: rows.len() + 1,
            name: "Conv2d G=1 BF16 (2048x256, k=3x3, 4x4)".to_string(),
            stored_bytes,
            native_bytes,
            bytes_saving_pct,
            bitlock_us,
            native_us,
            speedup,
            max_abs_diff,
            zero_ulp_exact,
            passed,
        });
    }

    // ------------------------------------------------------------------------
    // Case 4: Compressed Grouped Conv1d G=16 BF16 (C_out=4096, C_in=4096, k=3 -> m_g=256, k_patch=768, L=16)
    // ------------------------------------------------------------------------
    {
        let g = 16usize;
        let m_g = 256usize;
        let c_out = g * m_g; // 4096
        let c_in_g = 256usize;
        let c_in = g * c_in_g;
        let k_patch = c_in_g * 3; // 768
        let w_in = 18u32;
        let w_out = 16u32;
        let bs = w_out;
        let w_raw = make_llm_u16_weights(c_out * k_patch, false, 0xE500_0006u64);
        let (w_v3, w_mc) =
            encode_v3lt_and_mc(&w_raw, c_out, k_patch, false, TensorRole::Conv1dWeight)?;
        let native_bytes = w_raw.len();
        let stored_bytes = w_v3.len() + w_mc.len() * 4;
        let bytes_saving_pct = (1.0 - (stored_bytes as f64) / (native_bytes as f64)) * 100.0;
        let ring_slots = eviction_min_bytes.div_ceil(native_bytes).max(4);

        let build_grp_table = |w_buf: &VulkanDeviceBuffer,
                               mc_opt: Option<&VulkanDeviceBuffer>,
                               is_pt: bool|
         -> Result<VulkanDeviceBuffer, String> {
            let mut entries = vec![VulkanMoeExpertEntry::default(); g];
            let aux_fl = if is_pt { VK_MOE_AUX_PASSTHROUGH } else { 0 };
            let p_fl = VK_MOE_PROJ_FLAG_ACTIVE
                | if is_pt {
                    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH
                } else {
                    0
                };
            let dtypes_pk = (LSI4_DTYPE_BF16 as u32) | (aux_fl << 24);
            for (eid, entry) in entries.iter_mut().enumerate() {
                let mut pd = VulkanMoeProjDesc::default();
                pd.set_bda(VK_MOE_W_PLANES_LO, w_buf.device_address());
                if let Some(mc) = mc_opt {
                    pd.set_bda(VK_MOE_W_MC_PLAN_LO, mc.device_address());
                }
                pd.words[VK_MOE_W_ROW_OFFSET] = (eid * m_g) as u32;
                pd.words[VK_MOE_W_M_TOTAL_ROWS] = c_out as u32;
                pd.words[VK_MOE_W_K_COLS] = k_patch as u32;
                pd.words[VK_MOE_W_POST_SCALE_SIG32] = ps_s;
                pd.words[VK_MOE_W_POST_SCALE_EXP_FLAGS] = ps_e;
                pd.words[VK_MOE_W_SCALE2_BITS] = 0x3F80_0000u32;
                pd.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                pd.words[VK_MOE_W_PLANES_BYTES] = w_buf.byte_len() as u32;
                pd.words[VK_MOE_W_PROJ_FLAGS] = p_fl;
                entry.projs[2] = pd;
            }
            vk.create_ro_bytes_padded("v5_c1d_gtab", bytemuck::cast_slice(&entries))
        };

        let mut bl_slots: Vec<(VulkanDeviceBuffer, VulkanDeviceBuffer, VulkanDeviceBuffer)> =
            Vec::with_capacity(ring_slots);
        let mut nat_slots: Vec<(VulkanDeviceBuffer, VulkanDeviceBuffer)> =
            Vec::with_capacity(ring_slots);
        for _ in 0..ring_slots {
            let wb = vk.create_ro_bytes_padded("v5_c1d_bl_w", &w_v3)?;
            let mcb = vk.create_ro_bytes_padded("v5_c1d_bl_mc", bytemuck::cast_slice(&w_mc))?;
            let tab = build_grp_table(&wb, Some(&mcb), false)?;
            bl_slots.push((wb, mcb, tab));

            let nwb = vk.create_ro_bytes_padded("v5_c1d_nat_w", &w_raw)?;
            let ntab = build_grp_table(&nwb, None, true)?;
            nat_slots.push((nwb, ntab));
        }

        let x_raw = make_llm_u16_weights(c_in * (w_in as usize), false, 0xE500_0007u64);
        let d_x = vk.create_ro_bytes_padded("v5_c1d_x", &x_raw)?;
        let d_col = vk.create_rw_zero_buf("v5_c1d_col", g * (bs as usize) * k_patch * 2)?;
        let d_nhwc = vk.create_rw_zero_buf("v5_c1d_nhwc", g * (bs as usize) * m_g * 2)?;
        let d_y_bl = vk.create_rw_zero_buf("v5_c1d_y_bl", g * (bs as usize) * m_g * 2)?;
        let d_y_nat = vk.create_rw_zero_buf("v5_c1d_y_nat", g * (bs as usize) * m_g * 2)?;
        let mut g_ids = Vec::with_capacity(g * (bs as usize));
        for grp in 0..(g as i32) {
            for _ in 0..bs {
                g_ids.push(grp);
            }
        }
        let d_gids = vk.create_ro_bytes_padded("v5_c1d_gids", bytemuck::cast_slice(&g_ids))?;
        let n_grp_toks = (g as u32) * bs;
        let d_cnts = vk.create_rw_zero_buf("v5_c1d_ecnt", g * 8)?;
        let d_routes = vk.create_rw_zero_buf("v5_c1d_rt", (n_grp_toks as usize) * 8)?;
        let d_wl = vk.create_rw_zero_buf(
            "v5_c1d_wl",
            (VulkanBackend::moe_max_active_tiles(g as u32, n_grp_toks) as usize) * 16,
        )?;
        let d_ct = vk.create_rw_zero_buf("v5_c1d_ct", 16)?;

        let conv_p = Lsi4Conv3dParams {
            batch_size: 1,
            groups: g as u32,
            in_channels_per_group: c_in_g as u32,
            out_channels_per_group: m_g as u32,
            d_in: 1,
            h_in: 1,
            w_in,
            k_d: 1,
            k_h: 1,
            k_w: 3,
            stride_d: 1,
            stride_h: 1,
            stride_w: 1,
            pad_d: 0,
            pad_h: 0,
            pad_w: 0,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
            d_out: 1,
            h_out: 1,
            w_out,
            out_hw: w_out,
            spatial_out_elems: w_out,
            k_hw: 3,
            k_dhw: 3,
            k_patch: k_patch as u32,
            in_hw: w_in,
            in_dhw: w_in,
            flags: LSI4_CONV_FLAG_NONE,
            recip_w_out: compute_recip_u32(w_out),
            recip_out_hw: compute_recip_u32(w_out),
            recip_s_out: compute_recip_u32(w_out),
            recip_k_w: compute_recip_u32(3),
            recip_k_hw: compute_recip_u32(3),
            recip_k_dhw: compute_recip_u32(3),
        };
        let tr_p = Lsi4ConvTransposeParams {
            batch_size: 1,
            groups: g as u32,
            spatial_out_elems: w_out,
            out_channels_per_group: m_g as u32,
        };

        let mut g_bl = vk.create_reusable_graph()?;
        g_bl.begin(true)?;
        g_bl.cmd_reset_timestamps(&qpool, 0, 2);
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        for slot in &bl_slots {
            vk.record_conv3d_im2col(
                &mut g_bl,
                false,
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_col),
                &conv_p,
            )?;
            g_bl.cmd_barrier_compute_rw();
            vk.record_moe_grouped_pipeline(
                &mut g_bl,
                VulkanMoeFamily::Bf16Fast,
                false,
                false,
                true,
                VulkanBackend::buf_binding(&slot.2),
                None,
                VulkanBackend::buf_binding(&d_gids),
                None,
                VulkanBackend::buf_binding(&d_cnts),
                VulkanBackend::buf_binding(&d_routes),
                VulkanBackend::buf_binding(&d_wl),
                VulkanBackend::buf_binding(&d_ct),
                VulkanBackend::buf_binding(&d_col),
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_nhwc),
                g as u32,
                n_grp_toks,
                1,
                m_g as u32,
                k_patch as u32,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16 as u32,
            )?;
            g_bl.cmd_barrier_compute_rw();
            vk.record_conv_nhwc_to_nchw(
                &mut g_bl,
                false,
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_y_bl),
                &tr_p,
            )?;
            g_bl.cmd_barrier_compute_rw();
        }
        g_bl.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        g_bl.end()?;

        let mut g_nat = vk.create_reusable_graph()?;
        g_nat.begin(true)?;
        g_nat.cmd_reset_timestamps(&qpool, 2, 2);
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 2);
        for slot in &nat_slots {
            vk.record_conv3d_im2col(
                &mut g_nat,
                false,
                VulkanBackend::buf_binding(&d_x),
                VulkanBackend::buf_binding(&d_col),
                &conv_p,
            )?;
            g_nat.cmd_barrier_compute_rw();
            vk.record_moe_grouped_pipeline(
                &mut g_nat,
                VulkanMoeFamily::Bf16Fast,
                false,
                false,
                true,
                VulkanBackend::buf_binding(&slot.1),
                None,
                VulkanBackend::buf_binding(&d_gids),
                None,
                VulkanBackend::buf_binding(&d_cnts),
                VulkanBackend::buf_binding(&d_routes),
                VulkanBackend::buf_binding(&d_wl),
                VulkanBackend::buf_binding(&d_ct),
                VulkanBackend::buf_binding(&d_col),
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_nhwc),
                g as u32,
                n_grp_toks,
                1,
                m_g as u32,
                k_patch as u32,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16 as u32,
            )?;
            g_nat.cmd_barrier_compute_rw();
            vk.record_conv_nhwc_to_nchw(
                &mut g_nat,
                false,
                VulkanBackend::buf_binding(&d_nhwc),
                VulkanBackend::buf_binding(&d_y_nat),
                &tr_p,
            )?;
            g_nat.cmd_barrier_compute_rw();
        }
        g_nat.cmd_write_timestamp(&qpool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 3);
        g_nat.end()?;

        // Symmetric untimed warmup re-stabilizing GFXCLK/UCLK after CPU encode + H2D ring upload.
        let case_warm_t0 = std::time::Instant::now();
        loop {
            vk.submit_graph_and_wait(&g_bl)?;
            vk.submit_graph_and_wait(&g_nat)?;
            if case_warm_t0.elapsed().as_millis() >= 25 {
                break;
            }
        }

        let mut bl_us_samples = Vec::with_capacity(paired_windows);
        let mut nat_us_samples = Vec::with_capacity(paired_windows);
        for w in 0..paired_windows {
            if (w & 1) == 0 {
                vk.submit_graph_and_wait(&g_bl)?;
                vk.submit_graph_and_wait(&g_nat)?;
            } else {
                vk.submit_graph_and_wait(&g_nat)?;
                vk.submit_graph_and_wait(&g_bl)?;
            }
            bl_us_samples.push((qpool.read_elapsed_ms(0, 1)? * 1000.0) / (ring_slots as f64));
            nat_us_samples.push((qpool.read_elapsed_ms(2, 3)? * 1000.0) / (ring_slots as f64));
        }
        bl_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        nat_us_samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let bitlock_us = bl_us_samples[paired_windows / 2];
        let native_us = nat_us_samples[paired_windows / 2];
        let speedup = if bitlock_us > 0.0 {
            native_us / bitlock_us
        } else {
            0.0
        };

        let mut y_bl_h = vec![0u8; c_out * (bs as usize) * 2];
        let mut y_nat_h = vec![0u8; c_out * (bs as usize) * 2];
        vk.readback_into(&d_y_bl, &mut y_bl_h)?;
        vk.readback_into(&d_y_nat, &mut y_nat_h)?;
        let zero_ulp_exact = y_bl_h == y_nat_h;
        let max_abs_diff = bytemuck::cast_slice::<u8, u16>(&y_bl_h)
            .iter()
            .zip(bytemuck::cast_slice::<u8, u16>(&y_nat_h).iter())
            .map(|(&a, &b)| {
                (f32::from_bits((a as u32) << 16) - f32::from_bits((b as u32) << 16)).abs()
            })
            .fold(0.0f32, f32::max);
        let passed = stored_bytes < native_bytes && bitlock_us < native_us && zero_ulp_exact;
        rows.push(VulkanColdL3MoeConvResult {
            index: rows.len() + 1,
            name: "Conv1d G=16 BF16 (4096x4096, k=3, L=16)".to_string(),
            stored_bytes,
            native_bytes,
            bytes_saving_pct,
            bitlock_us,
            native_us,
            speedup,
            max_abs_diff,
            zero_ulp_exact,
            passed,
        });
    }

    let all_passed = rows.iter().all(|r| r.passed);
    Ok(VulkanColdL3MoeConvReport {
        device_summary: vk.profile_summary(),
        eviction_ring_min_bytes: eviction_min_bytes,
        warmup_ms,
        paired_windows,
        rows,
        all_passed,
    })
}
