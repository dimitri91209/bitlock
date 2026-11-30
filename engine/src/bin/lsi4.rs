// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Alias `lsi4` command-line executable entrypoint sharing `lsi4::cli::run_cli` with `bitlock`.
//!
//! Used by: Cargo `[[bin]] name = "lsi4"` target (`engine/Cargo.toml`) and CLI integration tests.
//! Calls: `lsi4::cli::run_cli` and `std::process::exit`.

use std::process;

/// Entrypoint for the `lsi4` CLI binary; delegates directly to `lsi4::cli::run_cli`.
///
/// Used by: Operating system process loader when invoking `lsi4`.
/// Calls: `lsi4::cli::run_cli`, `process::exit`.
fn main() {
    if let Err(e) = lsi4::cli::run_cli() {
        eprintln!("ERROR: {}", e);
        process::exit(1);
    }
}
