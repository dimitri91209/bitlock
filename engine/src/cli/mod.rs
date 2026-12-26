// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Modular command-line interface dispatcher (`engine/src/cli/`) for the `bitlock` binary.
//!
//! Ordered chronologically: YAML configuration loading (`yaml_config`) -> shared CLI flags (`args`)
//! -> subcommand handlers (`commands_quantize`, `commands_verify_inspect`, `commands_emit_configs`,
//! `commands_bench`, `commands_nextgen`, `serve`, `commands_update`) -> top-level argument router
//! (`run_cli_from_args`, `run_cli`).
//!
//! Used by: `engine/src/main.rs` (`bitlock` binary).
//! Calls: `crate::runtime::ensure_process_rlimit_nofile_once`, `args::print_usage`,
//! `commands_quantize::*`, `commands_verify_inspect::*`, `commands_emit_configs::run_emit_configs`,
//! `commands_bench::*`, `commands_nextgen::*`, `serve::run_serve`, and `commands_update::run_update`.

pub mod yaml_config;
pub mod args;
pub mod commands_quantize;
pub mod commands_verify_inspect;
pub mod commands_emit_configs;
pub mod commands_bench;
pub mod commands_nextgen;
pub mod serve;
pub mod commands_update;

use crate::runtime::ensure_process_rlimit_nofile_once;
use args::print_usage;
use commands_bench::{run_gpu_verify, run_model_bench};
use commands_emit_configs::run_emit_configs;
use commands_nextgen::{run_nextgen_bench, run_nextgen_generate, run_nextgen_roundtrip};
use commands_quantize::{run_dequantize, run_quantize, run_quantize_model, run_slice_safetensors};
use commands_update::run_update;
use commands_verify_inspect::{run_inspect, run_verify};
use serve::run_serve;
use std::env;

/// Dispatch a slice of command-line arguments (excluding `argv[0]`) to the matching BitLock subcommand.
///
/// Bare flag invocations (such as `bitlock --config bitlock.yaml`) route automatically to `quantize-model`,
/// after ensuring `RLIMIT_NOFILE >= 4096` once per process.
///
/// Used by: `run_cli` and CLI unit tests.
/// Calls: `ensure_process_rlimit_nofile_once`, `print_usage`, `run_quantize_model`, `run_quantize`,
/// `run_dequantize`, `run_verify`, `run_inspect`, `run_emit_configs`, `run_slice_safetensors`,
/// `run_gpu_verify`, `run_model_bench`, `run_nextgen_*`, `run_serve`, and `run_update`.
pub fn run_cli_from_args(args: &[String]) -> Result<(), String> {
    ensure_process_rlimit_nofile_once();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_usage();
        return Ok(());
    }
    if args[0] == "-V" || args[0] == "--version" {
        println!("bitlock {}", crate::serve::BITLOCK_VERSION);
        return Ok(());
    }

    let known_subcmds = [
        "quantize-model",
        "quantize",
        "dequantize",
        "verify",
        "inspect",
        "emit-configs",
        "slice-safetensors",
        "gpu-verify",
        "model-bench",
        "roundtrip",
        "generate",
        "bench",
        "serve",
        "update",
    ];
    let (subcmd, owned_rest): (&str, Vec<String>) = if known_subcmds.contains(&args[0].as_str()) {
        (args[0].as_str(), args[1..].to_vec())
    } else if args[0].starts_with('-') {
        if args.iter().any(|a| a == "--serve") {
            let filtered = args
                .iter()
                .filter(|a| a.as_str() != "--serve")
                .cloned()
                .collect();
            ("serve", filtered)
        } else if args.iter().any(|a| a == "--update") {
            let filtered = args
                .iter()
                .filter(|a| a.as_str() != "--update")
                .cloned()
                .collect();
            ("update", filtered)
        } else {
            ("quantize-model", args.to_vec())
        }
    } else {
        (args[0].as_str(), args[1..].to_vec())
    };
    let rest: &[String] = &owned_rest;

    match subcmd {
        "quantize-model" => run_quantize_model(rest),
        "quantize" => run_quantize(rest),
        "dequantize" => run_dequantize(rest),
        "verify" => run_verify(rest),
        "inspect" => run_inspect(rest),
        "emit-configs" => run_emit_configs(rest),
        "slice-safetensors" => run_slice_safetensors(rest),
        "gpu-verify" => run_gpu_verify(rest),
        "model-bench" => run_model_bench(rest),
        "roundtrip" => run_nextgen_roundtrip(rest),
        "generate" => run_nextgen_generate(rest),
        "bench" => run_nextgen_bench(rest),
        "serve" => run_serve(rest),
        "update" => run_update(rest),
        other => {
            print_usage();
            Err(format!("unknown subcommand '{}'", other))
        }
    }
}

/// Read `std::env::args()` (skipping `argv[0]`), raise `RLIMIT_NOFILE >= 4096` once per process,
/// and execute the BitLock / BITLOCK CLI.
///
/// Used by: `engine/src/main.rs` and `engine/src/bin/bitlock.rs`.
/// Calls: `ensure_process_rlimit_nofile_once`, `env::args`, and `run_cli_from_args`.
pub fn run_cli() -> Result<(), String> {
    ensure_process_rlimit_nofile_once();
    let args: Vec<String> = env::args().skip(1).collect();
    run_cli_from_args(&args)
}
