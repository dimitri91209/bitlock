// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared integration-test harness module (`engine/tests/common/`) imported across all 5 test suites.
//!
//! Centralizes ephemeral `/dev/shm` scratch directories (`temp_dirs`), `.safetensors` shard writers
//! (`safetensors_builder`), deterministic synthetic tensor/PRNG generators (`tensor_generators`),
//! GPU concurrency locks (`gpu_test_guard`), and `f64` oracle/ABI assertions (`oracle_assertions`).
//!
//! Used by: `cli_and_abi_integration.rs`, `exhaustive_parity.rs`, `runtime_kernel_parity.rs`,
//! `tcas_v3_codec_parity.rs`, and `v03_streaming_packager.rs`.
//! Calls: Re-exports `temp_dirs`, `safetensors_builder`, `tensor_generators`, `gpu_test_guard`, and `oracle_assertions`.

#![allow(dead_code, unused_imports)]

pub mod temp_dirs;
pub mod safetensors_builder;
pub mod tensor_generators;
pub mod gpu_test_guard;
pub mod oracle_assertions;

pub use gpu_test_guard::*;
pub use oracle_assertions::*;
pub use safetensors_builder::*;
pub use temp_dirs::*;
pub use tensor_generators::*;
