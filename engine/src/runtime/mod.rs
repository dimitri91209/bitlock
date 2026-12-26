// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Post-quantization full-model runtime facade (`engine/src/runtime/`) exposing the thread-safe
//! Vulkan `BitLockModelRunner` handle and its C Application Binary Interface (`C-ABI`) entrypoints.
//!
//! Submodules are ordered chronologically:
//! `model_runner` -> `c_abi_exports`.
//!
//! Used by: `crate::lib` (`bitlock::runtime`), `crate::cli`, `crate::next_gen_runtime`, and
//! external C/Python callers (`include/bitlock_runtime.h`, `integrations/bitlock/engine_runner.py`).
//! Calls: Re-exports canonical runner and C-ABI symbols from `model_runner` and `c_abi_exports`.

pub mod model_runner;
pub mod c_abi_exports;

pub use c_abi_exports::*;
pub(crate) use model_runner::ensure_process_rlimit_nofile_once;
pub use model_runner::{
    BitLockModelRunner, BitLockModelRunnerInfo, BitLockRuntimeTelemetry, FinishReason,
    KvCacheGeometry, ModelBenchResult, ModelGenerateResult, StreamGenerateResult,
};
