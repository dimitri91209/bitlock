// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Primary `bitlock` command-line executable entrypoint.
//!
//! Delegates all argument parsing, YAML configuration loading, and subcommand execution to `bitlock::cli::run_cli`.
//!
//! Used by: Cargo `[[bin]] name = "bitlock"` target (`engine/Cargo.toml`).
//! Calls: `bitlock::cli::run_cli` and `std::process::exit`.

use std::process;

/// Entrypoint for the `bitlock` CLI binary; prints errors to `stderr` and exits with status `1` on failure.
///
/// Used by: Operating system process loader when invoking `bitlock`.
/// Calls: `bitlock::cli::run_cli`, `process::exit`.
fn main() {
    bitlock::common::host_resources::init_default_rayon_pool();
    if let Err(e) = bitlock::cli::run_cli() {
        eprintln!("ERROR: {}", e);
        process::exit(1);
    }
}
