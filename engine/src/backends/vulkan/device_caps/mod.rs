// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Physical device scoring, Vulkan `1.3+` feature and extension probing, cooperative-matrix shape
//! enumeration, deterministic 3-tier `VulkanExecProfile` construction, and live `query_mem_info()`
//! queries (`engine/src/backends/vulkan/device_caps/`).
//!
//! Stage 2 of the vendor-neutral Vulkan `1.3+` compute backend pipeline, split into focused
//! submodules ordered from data definitions to device creation:
//! 1. `types_and_overrides`: `VulkanTier`, `VulkanStorageProfile`, `CoopMatShape`,
//!    `VulkanMemoryTypes`, `VulkanDeviceCaps`, and `VulkanProfileOverrides`.
//! 2. `execution_profile`: Deterministic `VulkanExecProfile` tier, subgroup, workgroup, and
//!    cooperative-matrix shape selection (`Core Rule 16`).
//! 3. `physical_device_probe`: Queue-family selection, memory-type resolution, extension
//!    enumeration, and `probe_physical_device_caps`.
//! 4. `device_creation_and_memory`: Physical device scoring, logical `VkDevice` creation
//!    (`select_and_create_device*`), `query_mem_info`, and `probe_default_vram_bytes`.
//!
//! Used by: `crate::backends::vulkan::{allocator, pipeline_cache, command_graph, mod}`,
//! `crate::next_gen_runtime`, and `crate::cli`.
//! Calls: `crate::backends::vulkan::loader` and re-exports canonical items from all submodules.

pub mod types_and_overrides;
pub mod execution_profile;
pub mod physical_device_probe;
pub mod device_creation_and_memory;
#[cfg(test)]
mod tests;

pub use device_creation_and_memory::*;
pub use execution_profile::*;
pub use physical_device_probe::*;
pub use types_and_overrides::*;
