// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! BitLock (`bitlock`) Rust library crate root (`rlib` and C dynamic library `cdylib` for `libbitlock.so`).
//!
//! Declares canonical domain folders in strict chronological execution order (`common` ->
//! `next_gen_codec` -> `backends` -> `runtime` -> `next_gen_runtime` -> `serve` -> `cli`).
//!
//! Used by: `bitlock` binary, `libbitlock.so` C and Python callers, and crate examples/tests.
//! Calls: Exposes top-level crate modules only.

pub mod common;
pub mod next_gen_codec;
pub mod backends;
pub mod runtime;
pub mod next_gen_runtime;
pub mod serve;
pub mod cli;
