// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! BitLock (`lsi4`) Rust library crate root (`rlib` and C dynamic library `cdylib` for `liblsi4.so`).
//!
//! Declares canonical domain folders in strict chronological execution order (`common` -> `codec` ->
//! `packaging` -> `backends` -> `runtime` -> `verification` -> `cli`), followed by backward-compatible
//! module shims preserving legacy crate-level import paths.
//!
//! Used by: `bitlock` / `lsi4` binaries, `liblsi4.so` C and Python callers, and tests in `engine/tests/`.
//! Calls: Re-exports `crate::verification` benchmark/parity report structs and `run_gpu_verify_suite`.

pub mod common;
pub mod codec;
pub mod next_gen_codec;
pub mod packaging;
pub mod backends;
pub mod runtime;
pub mod next_gen_runtime;
pub mod verification;
pub mod serve;
pub mod cli;

// Backward-compatible legacy module shims (ordered chronologically matching the domain pipeline).
pub mod stream;
pub mod model_packager;
pub mod gpu_hip;
pub mod gpu_vulkan;
pub mod cpu_matmul;
pub mod runtime_exec;

pub use crate::verification::{
    run_gpu_verify_suite, BackendVerifyResult, ExactFunnelVerifyReport, GpuVerifySuiteReport,
    GreedyTokenDivergenceReport, KernelBenchReport, FullBf16VerifyReport,
};
