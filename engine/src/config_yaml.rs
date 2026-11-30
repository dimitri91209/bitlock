// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible module re-exporting `crate::cli::yaml_config` (`bitlock.yaml` parser).
//!
//! Preserves existing `lsi4::config_yaml::{BitLockYamlConfig, DisableConfig, ServeConfig, load_yaml_config, parse_yaml_str}`
//! import paths without duplicating the canonical implementation in `engine/src/cli/yaml_config.rs`.
//!
//! Used by: External crate consumers and legacy module paths referencing `lsi4::config_yaml`.
//! Calls: Re-exports `crate::cli::yaml_config::*`.

pub use crate::cli::yaml_config::{
    load_yaml_config, parse_yaml_str, BitLockYamlConfig, DisableConfig, ServeConfig,
};
