// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible module shim re-exporting the modular CPU backend (`crate::backends::cpu`).
//!
//! Preserves all historical `lsi4::cpu_matmul::*` public functions, compile-time lookup tables,
//! capability detectors, reference oracles, and numerical parity metrics without code duplication.
//!
//! Used by: `crate::lib` (`lsi4::cpu_matmul`), `crate::runtime`, `crate::verification`,
//! `crate::cli::commands_bench`, and integration parity suites in `engine/tests/`.
//! Calls: Re-exports `crate::backends::cpu::*`.

pub use crate::backends::cpu::*;
