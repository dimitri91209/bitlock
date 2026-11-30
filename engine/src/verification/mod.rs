// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! GPU backend numerical parity verification and kernel benchmark suite (`engine/src/verification/`).
//!
//! Dispatches deterministic bit-exact dequantization, sparse signed 4-bit (`INT4`), Two-Plane
//! `ExactFunnel` (`BF16`, `FP32`, `FP64`), 4-bit micro-scaled float (`NVFP4`), and full-cascade
//! `BF16` verification generically across any `crate::backends::traits::GpuVerifyBackend`
//! (`HipBackend` and `VulkanBackend`) with zero per-backend wrapper duplication.
//!
//! Used by: `crate::lib`, `crate::cli::commands_bench`, and `engine/tests/exhaustive_parity.rs`.
//! Calls: `backend_bench_runner` and `gpu_verify_suite` (via `crate::backends::traits::GpuVerifyBackend`).

pub mod backend_bench_runner;
pub mod gpu_verify_suite;

pub use backend_bench_runner::{
    BackendVerifyResult, ExactFunnelVerifyReport, GpuVerifySuiteReport,
    GreedyTokenDivergenceReport, KernelBenchReport, TcasFullBf16VerifyReport,
};
pub use gpu_verify_suite::run_gpu_verify_suite;
