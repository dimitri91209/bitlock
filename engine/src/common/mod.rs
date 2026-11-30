// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single canonical shared foundation module (`engine/src/common/`) imported across Rust codecs,
//! streaming packagers, hardware backends, runtime executors, verification suites, CLI handlers, and tests.
//!
//! Submodules are ordered top-to-bottom from lowest-level data types and bit-bijections up to
//! `.safetensors` header parsing, C/GPU binary descriptor contracts, and deterministic PRNGs.
//!
//! Used by: `crate::lib`, `crate::verification`, `crate::cli`, `crate::config_yaml`, and `engine/tests/`.
//! Calls: Re-exports canonical items from `dtypes`, `float_formats`, `binary_io`, `checksum`,
//! `disable_flags`, `size_parser`, `hardware_specs`, `safetensors_header`, `gpu_abi_layout`, and `prng`.

pub mod dtypes;
pub mod float_formats;
pub mod binary_io;
pub mod checksum;
pub mod disable_flags;
pub mod size_parser;
pub mod hardware_specs;
pub mod safetensors_header;
pub mod gpu_abi_layout;
pub mod prng;

pub use binary_io::*;
pub use checksum::*;
pub use disable_flags::*;
pub use dtypes::*;
pub use float_formats::*;
pub use gpu_abi_layout::*;
pub use hardware_specs::*;
pub use prng::*;
pub use safetensors_header::*;
pub use size_parser::*;
