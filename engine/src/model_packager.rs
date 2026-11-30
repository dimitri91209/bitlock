// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible legacy module shim re-exporting `crate::packaging::checkpoint_packager`
//! alongside `--disable-*` CSV/flag parsers from `crate::common::disable_flags`.
//!
//! Preserves existing `lsi4::model_packager::{ModelOutputFormat, QuantizeModelOpts, ShardSummary,
//! QuantizeModelSummary, quantize_model_streaming, dequantize_auto, verify_auto, inspect_auto}` paths.
//!
//! Used by: `crate::cli::{commands_quantize, commands_verify_inspect}` and `engine/tests/v03_streaming_packager.rs`.
//! Calls: Re-exports `crate::packaging::checkpoint_packager::*` and `crate::common::disable_flags` (`0` local logic).

pub use crate::common::disable_flags::{parse_disabled_dtypes_csv, parse_disabled_dtypes_flags};
pub use crate::packaging::checkpoint_packager::{
    dequantize_auto, inspect_auto, quantize_model_streaming, verify_auto, ModelOutputFormat,
    QuantizeModelOpts, QuantizeModelSummary, ShardSummary,
};
