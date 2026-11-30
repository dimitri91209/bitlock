// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible legacy module shim re-exporting canonical post-quantization runtime types,
//! constants, helpers, and `liblsi4.so` C Application Binary Interface (`C-ABI`) entrypoints from
//! `crate::runtime`.
//!
//! Preserves `100%` of original `lsi4::runtime_exec::*` import paths while housing every symbol
//! once inside `engine/src/runtime/`.
//!
//! Used by: `crate::lib` (`lsi4::runtime_exec`), `crate::cli`, `crate::verification`, and
//! integration tests in `engine/tests/`.
//! Calls: Re-exports `crate::runtime::*`.

pub use crate::runtime::*;
