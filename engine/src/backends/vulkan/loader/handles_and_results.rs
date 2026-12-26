// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Primitive Vulkan handles, API version packing helpers, and `VkResult` diagnostic converters
//! (`engine/src/backends/vulkan/loader/handles_and_results.rs`).
//!
//! Used by: All sibling `loader` submodules, `device_caps`, `allocator`, `pipeline_cache`,
//! `command_graph`, and `crate::next_gen_runtime`.
//! Calls: None (pure C-ABI type definitions and integer bit-packing helpers).

#![allow(dead_code)]

use std::ffi::c_void;

// =============================================================================
// 1. Primitive Vulkan Handles, Version Packing & Result Codes
// =============================================================================

pub type VkBool32 = u32;
pub type VkFlags = u32;
pub type VkFlags64 = u64;
pub type VkDeviceSize = u64;
pub type VkDeviceAddress = u64;
pub type VkResult = i32;
pub type VkStructureType = u32;

// Dispatchable handles (pointer-sized opaque handles).
pub type VkInstance = *mut c_void;
pub type VkPhysicalDevice = *mut c_void;
pub type VkDevice = *mut c_void;
pub type VkQueue = *mut c_void;
pub type VkCommandBuffer = *mut c_void;

// Non-dispatchable handles (always 64-bit unsigned integers per Vulkan specification).
pub type VkBuffer = u64;
pub type VkDeviceMemory = u64;
pub type VkCommandPool = u64;
pub type VkFence = u64;
pub type VkSemaphore = u64;
pub type VkQueryPool = u64;
pub type VkShaderModule = u64;
pub type VkPipelineCache = u64;
pub type VkPipeline = u64;
pub type VkPipelineLayout = u64;
pub type VkDescriptorSetLayout = u64;
pub type VkDescriptorPool = u64;
pub type VkDescriptorSet = u64;

pub const VK_TRUE: VkBool32 = 1;
pub const VK_FALSE: VkBool32 = 0;
pub const VK_NULL_HANDLE: u64 = 0;
pub const VK_WHOLE_SIZE: VkDeviceSize = u64::MAX;
pub const VK_QUEUE_FAMILY_IGNORED: u32 = u32::MAX;
pub const VK_MAX_PHYSICAL_DEVICE_NAME_SIZE: usize = 256;
pub const VK_UUID_SIZE: usize = 16;
pub const VK_MAX_EXTENSION_NAME_SIZE: usize = 256;
pub const VK_MAX_MEMORY_TYPES: usize = 32;
pub const VK_MAX_MEMORY_HEAPS: usize = 16;

// Vulkan subgroup feature capability bits (`VkSubgroupFeatureFlagBits`).
pub const VK_SUBGROUP_FEATURE_BASIC_BIT: VkFlags = 0x0000_0001;
pub const VK_SUBGROUP_FEATURE_ARITHMETIC_BIT: VkFlags = 0x0000_0004;
pub const VK_SUBGROUP_FEATURE_BALLOT_BIT: VkFlags = 0x0000_0008;
pub const VK_SUBGROUP_FEATURE_SHUFFLE_BIT: VkFlags = 0x0000_0010;
pub const VK_SUBGROUP_REQUIRED_OPS_MASK: VkFlags = VK_SUBGROUP_FEATURE_BASIC_BIT
    | VK_SUBGROUP_FEATURE_ARITHMETIC_BIT
    | VK_SUBGROUP_FEATURE_BALLOT_BIT
    | VK_SUBGROUP_FEATURE_SHUFFLE_BIT;

// Descriptor pool exhaustion result codes.
pub const VK_ERROR_FRAGMENTED_POOL: VkResult = -12;
pub const VK_ERROR_OUT_OF_POOL_MEMORY: VkResult = -1000069000;

/// Encode a Vulkan API version word `(variant, major, minor, patch)`.
///
/// Used by: `VkInstanceTable::create` and `device_caps` API version checks.
/// Calls: None.
#[inline]
pub const fn vk_make_api_version(variant: u32, major: u32, minor: u32, patch: u32) -> u32 {
    (variant << 29) | (major << 22) | (minor << 12) | patch
}

/// Extract major API version component from a packed Vulkan version word.
#[inline]
pub const fn vk_api_version_major(version: u32) -> u32 {
    (version >> 22) & 0x7F
}

/// Extract minor API version component from a packed Vulkan version word.
#[inline]
pub const fn vk_api_version_minor(version: u32) -> u32 {
    (version >> 12) & 0x3FF
}

/// Extract patch API version component from a packed Vulkan version word.
#[inline]
pub const fn vk_api_version_patch(version: u32) -> u32 {
    version & 0xFFF
}

pub const VK_API_VERSION_1_0: u32 = vk_make_api_version(0, 1, 0, 0);
pub const VK_API_VERSION_1_3: u32 = vk_make_api_version(0, 1, 3, 0);

// VkResult constants
pub const VK_SUCCESS: VkResult = 0;
pub const VK_NOT_READY: VkResult = 1;
pub const VK_TIMEOUT: VkResult = 2;
pub const VK_INCOMPLETE: VkResult = 5;
pub const VK_ERROR_OUT_OF_HOST_MEMORY: VkResult = -1;
pub const VK_ERROR_OUT_OF_DEVICE_MEMORY: VkResult = -2;
pub const VK_ERROR_INITIALIZATION_FAILED: VkResult = -3;
pub const VK_ERROR_DEVICE_LOST: VkResult = -4;
pub const VK_ERROR_MEMORY_MAP_FAILED: VkResult = -5;
pub const VK_ERROR_LAYER_NOT_PRESENT: VkResult = -6;
pub const VK_ERROR_EXTENSION_NOT_PRESENT: VkResult = -7;
pub const VK_ERROR_FEATURE_NOT_PRESENT: VkResult = -8;
pub const VK_ERROR_INCOMPATIBLE_DRIVER: VkResult = -9;
pub const VK_ERROR_TOO_MANY_OBJECTS: VkResult = -10;

/// Format a Vulkan `VkResult` status code into a human-readable diagnostic string.
///
/// Used by: `vk_check`.
/// Calls: None.
pub fn vk_result_name(code: VkResult) -> &'static str {
    match code {
        VK_SUCCESS => "VK_SUCCESS",
        VK_NOT_READY => "VK_NOT_READY",
        VK_TIMEOUT => "VK_TIMEOUT",
        VK_INCOMPLETE => "VK_INCOMPLETE",
        VK_ERROR_OUT_OF_HOST_MEMORY => "VK_ERROR_OUT_OF_HOST_MEMORY",
        VK_ERROR_OUT_OF_DEVICE_MEMORY => "VK_ERROR_OUT_OF_DEVICE_MEMORY",
        VK_ERROR_INITIALIZATION_FAILED => "VK_ERROR_INITIALIZATION_FAILED",
        VK_ERROR_DEVICE_LOST => "VK_ERROR_DEVICE_LOST",
        VK_ERROR_MEMORY_MAP_FAILED => "VK_ERROR_MEMORY_MAP_FAILED",
        VK_ERROR_LAYER_NOT_PRESENT => "VK_ERROR_LAYER_NOT_PRESENT",
        VK_ERROR_EXTENSION_NOT_PRESENT => "VK_ERROR_EXTENSION_NOT_PRESENT",
        VK_ERROR_FEATURE_NOT_PRESENT => "VK_ERROR_FEATURE_NOT_PRESENT",
        VK_ERROR_INCOMPATIBLE_DRIVER => "VK_ERROR_INCOMPATIBLE_DRIVER",
        VK_ERROR_TOO_MANY_OBJECTS => "VK_ERROR_TOO_MANY_OBJECTS",
        _ => "VK_RESULT_UNKNOWN",
    }
}

/// Convert a Vulkan `VkResult` into `Result<(), String>` with contextual operation label `op`.
///
/// Used by: All modules in `crate::backends::vulkan`.
/// Calls: `vk_result_name`.
#[inline]
pub fn vk_check(res: VkResult, op: &str) -> Result<(), String> {
    if res == VK_SUCCESS {
        Ok(())
    } else {
        Err(format!(
            "{} failed with {} ({})",
            op,
            vk_result_name(res),
            res
        ))
    }
}

