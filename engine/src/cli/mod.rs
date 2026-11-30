// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Modular command-line interface dispatcher (`engine/src/cli/`) shared by `bitlock` and `lsi4`.
//!
//! Ordered chronologically: YAML configuration loading (`yaml_config`) -> shared CLI flags (`args`)
//! -> subcommand handlers (`commands_quantize`, `commands_verify_inspect`, `commands_emit_configs`,
//! `commands_bench`) -> top-level argument router (`run_cli_from_args`, `run_cli`).
//!
//! Used by: `engine/src/main.rs` (`bitlock` binary), `engine/src/bin/lsi4.rs` (`lsi4` binary), and `crate::config_yaml`.
//! Calls: `crate::runtime::pointer_and_aux::ensure_process_rlimit_nofile_once`, `args::print_usage`,
//! `commands_quantize::*`, `commands_verify_inspect::*`, `commands_emit_configs::run_emit_configs`,
//! and `commands_bench::*`.

pub mod yaml_config;
pub mod args;
pub mod commands_quantize;
pub mod commands_verify_inspect;
pub mod commands_emit_configs;
pub mod commands_bench;

use crate::runtime::pointer_and_aux::ensure_process_rlimit_nofile_once;
use args::print_usage;
use commands_bench::{run_cpu_bench, run_gpu_verify, run_model_bench};
use commands_emit_configs::run_emit_configs;
use commands_quantize::{run_dequantize, run_quantize, run_quantize_model, run_slice_safetensors};
use commands_verify_inspect::{run_inspect, run_verify};
use std::env;

/// Dispatch a slice of command-line arguments (excluding `argv[0]`) to the matching BitLock subcommand.
///
/// Bare flag invocations (such as `bitlock --config bitlock.yaml`) route automatically to `quantize-model`,
/// after ensuring `RLIMIT_NOFILE >= 4096` once per process.
///
/// Used by: `run_cli` and CLI unit tests.
/// Calls: `ensure_process_rlimit_nofile_once`, `print_usage`, `run_quantize_model`, `run_quantize`,
/// `run_dequantize`, `run_verify`, `run_inspect`, `run_emit_configs`, `run_slice_safetensors`,
/// `run_gpu_verify`, and `run_cpu_bench`.
pub fn run_cli_from_args(args: &[String]) -> Result<(), String> {
    ensure_process_rlimit_nofile_once();
    if args.is_empty() || args[0] == "-h" || args[0] == "--help" || args[0] == "help" {
        print_usage();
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
        "cpu-bench",
    ];
    let (subcmd, rest): (&str, &[String]) = if known_subcmds.contains(&args[0].as_str()) {
        (args[0].as_str(), &args[1..])
    } else if args[0].starts_with('-') {
        ("quantize-model", args)
    } else {
        (args[0].as_str(), &args[1..])
    };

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
        "cpu-bench" => run_cpu_bench(rest),
        other => {
            print_usage();
            Err(format!("unknown subcommand '{}'", other))
        }
    }
}

/// Read `std::env::args()` (skipping `argv[0]`), raise `RLIMIT_NOFILE >= 4096` once per process,
/// and execute the BitLock / LSI4 CLI.
///
/// Used by: `engine/src/main.rs` and `engine/src/bin/lsi4.rs`.
/// Calls: `ensure_process_rlimit_nofile_once`, `env::args`, and `run_cli_from_args`.
pub fn run_cli() -> Result<(), String> {
    ensure_process_rlimit_nofile_once();
    let args: Vec<String> = env::args().skip(1).collect();
    run_cli_from_args(&args)
}
