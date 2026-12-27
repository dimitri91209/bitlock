// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single canonical shared foundation module (`engine/src/common/`) imported across the
//! next-gen codec, Vulkan runtime, OpenAI serving layer, CLI handlers, and microbenchmarks.
//!
//! Submodules are ordered top-to-bottom from low-level float bit-bijections, binary I/O, and
//! CRC32C checksums up to `.safetensors` header parsing, C-ABI backend/dtype layout constants,
//! host resource / memory-budget detection, deterministic PRNGs, and sampling configuration.
//!
//! Used by: `crate::lib`, `crate::cli`, `crate::runtime`, `crate::next_gen_codec`,
//! `crate::next_gen_runtime`, `crate::serve`, and `engine/examples/`.
//! Calls: Re-exports canonical items from `float_formats`, `binary_io`, `checksum`,
//! `disable_flags`, `hardware_specs`, `safetensors_header`, `gpu_abi_layout`, `prng`,
//! `positioned_io`, `host_resources`, `memory_budget`, and `sampling_config`.

pub mod binary_io;
pub mod checksum;
pub mod disable_flags;
pub mod float_formats;
pub mod gpu_abi_layout;
pub mod hardware_specs;
pub mod host_resources;
pub mod memory_budget;
pub mod positioned_io;
pub mod prng;
pub mod safetensors_header;
pub mod sampling_config;

pub use binary_io::*;
pub use checksum::*;
pub use disable_flags::*;
pub use float_formats::*;
pub use gpu_abi_layout::*;
pub use hardware_specs::*;
pub use host_resources::*;
pub use memory_budget::*;
pub use positioned_io::*;
pub use prng::*;
pub use safetensors_header::*;
pub use sampling_config::*;
