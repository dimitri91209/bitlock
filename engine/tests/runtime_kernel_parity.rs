// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Cargo integration test root (`engine/tests/runtime_kernel_parity.rs`) delegating to the
//! shared test harness (`common/`) and modular runtime parity submodules (`runtime_parity/`).
//!
//! Covers all 23 multi-backend runtime parity tests across C Application Binary Interface (`C-ABI`)
//! struct layouts, 512-bit Advanced Vector Extensions Vector Neural Network Instructions
//! (`AVX-512 VNNI`), HIP, Vulkan, 64-point Walsh-Hadamard (`H_64`) transforms, `ExactFunnel`
//! pruning, Mixture-of-Experts (`MoE`) routing, `.lsi4` / `.safetensors` model handles, and
//! zero-host-synchronization Matrix-Core execution telemetry.
//!
//! Used by: Cargo integration test target `runtime_kernel_parity` (`cargo test --test runtime_kernel_parity`).
//! Calls: `common` (`engine/tests/common/mod.rs`) and `runtime_parity` (`engine/tests/runtime_parity/mod.rs`).

mod common;
mod runtime_parity;
