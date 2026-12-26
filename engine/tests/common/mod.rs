// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared integration-test harness module (`engine/tests/common/`).
//!
//! Centralizes ephemeral `/dev/shm` scratch directories (`temp_dirs`) and `.safetensors` shard
//! writers (`safetensors_builder`).
//!
//! Used by: `cli_and_abi_integration.rs`.
//! Calls: Re-exports `temp_dirs` and `safetensors_builder`.

#![allow(dead_code, unused_imports)]

pub mod safetensors_builder;
pub mod temp_dirs;

pub use safetensors_builder::*;
pub use temp_dirs::*;
