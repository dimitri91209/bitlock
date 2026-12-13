// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic `libvulkan` Foreign Function Interface (`FFI`), Vulkan `1.3+` C-ABI structures, and
//! typed instance/device function dispatch tables (`engine/src/backends/vulkan/loader.rs`).
//!
//! Stage 1 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: loads `libvulkan.so.1`
//! (Linux), `vulkan-1.dll` (Windows), or `libMoltenVK.dylib` / `libvulkan.1.dylib` (macOS) at
//! runtime via `libloading` with zero compile-time Vulkan SDK link dependency, auto-enables
//! `VK_KHR_portability_enumeration` when advertised, and manages `VkInstance` and `VkDevice`
//! lifetimes via reference-counted `Arc` dispatch tables.
//!
//! Used by: `crate::backends::vulkan::{device_caps, allocator, pipeline_cache, command_graph, launchers, mod}`.
//! Calls: `libloading::Library` (`dlopen` / `dlsym`) and `vkGetInstanceProcAddr` / `vkGetDeviceProcAddr`.

#![allow(dead_code)]

use libloading::Library;
use std::ffi::{c_char, c_int, c_void, CStr, CString};
use std::ptr;
use std::sync::Arc;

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
pub const VK_API_VERSION_1_1: u32 = vk_make_api_version(0, 1, 1, 0);
pub const VK_API_VERSION_1_2: u32 = vk_make_api_version(0, 1, 2, 0);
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

// =============================================================================
// 2. Official Vulkan 1.3 / 1.4 Structure Types, Bitflags & Enumerations
// =============================================================================

pub const VK_STRUCTURE_TYPE_APPLICATION_INFO: VkStructureType = 0;
pub const VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO: VkStructureType = 1;
pub const VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO: VkStructureType = 2;
pub const VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO: VkStructureType = 3;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO: VkStructureType = 4;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO: VkStructureType = 5;
pub const VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE: VkStructureType = 6;
pub const VK_STRUCTURE_TYPE_FENCE_CREATE_INFO: VkStructureType = 8;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO: VkStructureType = 9;
pub const VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO: VkStructureType = 11;
pub const VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO: VkStructureType = 12;
pub const VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO: VkStructureType = 16;
pub const VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO: VkStructureType = 17;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO: VkStructureType = 18;
pub const VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO: VkStructureType = 29;
pub const VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO: VkStructureType = 30;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO: VkStructureType = 32;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO: VkStructureType = 33;
pub const VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO: VkStructureType = 34;
pub const VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET: VkStructureType = 35;
pub const VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO: VkStructureType = 39;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO: VkStructureType = 40;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO: VkStructureType = 42;

// Promoted Vulkan 1.1 / 1.2 / 1.3 & KHR/EXT structure types
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2: VkStructureType = 1_000_059_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2: VkStructureType = 1_000_059_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2: VkStructureType = 1_000_059_006;
pub const VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO: VkStructureType = 1_000_060_000;
pub const VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO: VkStructureType = 1_000_072_000;
pub const VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR: VkStructureType = 1_000_074_000;
pub const VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR: VkStructureType = 1_000_074_001;
pub const VK_STRUCTURE_TYPE_MEMORY_GET_FD_INFO_KHR: VkStructureType = 1_000_074_002;
pub const VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO: VkStructureType = 1_000_077_000;
pub const VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR: VkStructureType = 1_000_079_000;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR: VkStructureType = 1_000_079_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR: VkStructureType =
    1_000_080_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES: VkStructureType =
    1_000_082_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES: VkStructureType =
    1_000_083_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES: VkStructureType = 1_000_094_000;
pub const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_REQUIREMENTS: VkStructureType = 1_000_127_000;
pub const VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO: VkStructureType = 1_000_127_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR: VkStructureType =
    1_000_141_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES: VkStructureType = 1_000_177_000;
pub const VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT: VkStructureType = 1_000_178_000;
pub const VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT: VkStructureType = 1_000_178_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT: VkStructureType =
    1_000_178_002;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES: VkStructureType =
    1_000_207_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_PROPERTIES: VkStructureType =
    1_000_207_001;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO: VkStructureType = 1_000_207_002;
pub const VK_STRUCTURE_TYPE_TIMELINE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1_000_207_003;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO: VkStructureType = 1_000_207_004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO: VkStructureType = 1_000_207_005;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES: VkStructureType =
    1_000_225_000;
pub const VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO:
    VkStructureType = 1_000_225_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES: VkStructureType =
    1_000_225_002;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT: VkStructureType =
    1_000_237_000;
pub const VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO: VkStructureType = 1_000_244_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES: VkStructureType =
    1_000_257_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES: VkStructureType =
    1_000_280_000;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES:
    VkStructureType = 1_000_280_001;
pub const VK_STRUCTURE_TYPE_MEMORY_BARRIER_2: VkStructureType = 1_000_314_000;
pub const VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2: VkStructureType = 1_000_314_001;
pub const VK_STRUCTURE_TYPE_DEPENDENCY_INFO: VkStructureType = 1_000_314_003;
pub const VK_STRUCTURE_TYPE_SUBMIT_INFO_2: VkStructureType = 1_000_314_004;
pub const VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO: VkStructureType = 1_000_314_005;
pub const VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO: VkStructureType = 1_000_314_006;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES: VkStructureType =
    1_000_314_007;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR: VkStructureType =
    1_000_506_000;
pub const VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR: VkStructureType = 1_000_506_001;
pub const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR: VkStructureType =
    1_000_506_002;

// Instance / device / pipeline / descriptor bitflags
pub const VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR: VkFlags = 0x0000_0001;

pub const VK_PHYSICAL_DEVICE_TYPE_OTHER: u32 = 0;
pub const VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU: u32 = 1;
pub const VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU: u32 = 2;
pub const VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU: u32 = 3;
pub const VK_PHYSICAL_DEVICE_TYPE_CPU: u32 = 4;

pub const VK_QUEUE_GRAPHICS_BIT: VkFlags = 0x0000_0001;
pub const VK_QUEUE_COMPUTE_BIT: VkFlags = 0x0000_0002;
pub const VK_QUEUE_TRANSFER_BIT: VkFlags = 0x0000_0004;

pub const VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;
pub const VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT: VkFlags = 0x0000_0002;
pub const VK_MEMORY_PROPERTY_HOST_COHERENT_BIT: VkFlags = 0x0000_0004;
pub const VK_MEMORY_PROPERTY_HOST_CACHED_BIT: VkFlags = 0x0000_0008;
pub const VK_MEMORY_HEAP_DEVICE_LOCAL_BIT: VkFlags = 0x0000_0001;

pub const VK_MEMORY_ALLOCATE_DEVICE_MASK_BIT: VkFlags = 0x0000_0001;
pub const VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT: VkFlags = 0x0000_0002;

pub const VK_BUFFER_USAGE_TRANSFER_SRC_BIT: VkFlags = 0x0000_0001;
pub const VK_BUFFER_USAGE_TRANSFER_DST_BIT: VkFlags = 0x0000_0002;
pub const VK_BUFFER_USAGE_STORAGE_BUFFER_BIT: VkFlags = 0x0000_0020;
pub const VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT: VkFlags = 0x0000_0100;
pub const VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT: VkFlags = 0x0002_0000;

pub const VK_SHARING_MODE_EXCLUSIVE: u32 = 0;

pub const VK_SHADER_STAGE_COMPUTE_BIT: VkFlags = 0x0000_0020;
pub const VK_PIPELINE_BIND_POINT_COMPUTE: u32 = 1;
pub const VK_PIPELINE_SHADER_STAGE_CREATE_ALLOW_VARYING_SUBGROUP_SIZE_BIT: VkFlags = 0x0000_0001;
pub const VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT: VkFlags = 0x0000_0002;

pub const VK_DESCRIPTOR_TYPE_STORAGE_BUFFER: u32 = 7;
pub const VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR: VkFlags = 0x0000_0001;

pub const VK_COMMAND_POOL_CREATE_TRANSIENT_BIT: VkFlags = 0x0000_0001;
pub const VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT: VkFlags = 0x0000_0002;
pub const VK_COMMAND_BUFFER_LEVEL_PRIMARY: u32 = 0;
pub const VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT: VkFlags = 0x0000_0001;
pub const VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT: VkFlags = 0x0000_0004;

pub const VK_SEMAPHORE_TYPE_BINARY: u32 = 0;
pub const VK_SEMAPHORE_TYPE_TIMELINE: u32 = 1;

pub const VK_QUERY_TYPE_TIMESTAMP: u32 = 2;
pub const VK_QUERY_RESULT_64_BIT: VkFlags = 0x0000_0001;
pub const VK_QUERY_RESULT_WAIT_BIT: VkFlags = 0x0000_0002;

// Synchronization2 pipeline stages & access masks (64-bit)
pub const VK_PIPELINE_STAGE_2_NONE: VkFlags64 = 0;
pub const VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT: VkFlags64 = 0x0000_0001;
pub const VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT: VkFlags64 = 0x0000_0002;
pub const VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT: VkFlags64 = 0x0000_0800;
pub const VK_PIPELINE_STAGE_2_TRANSFER_BIT: VkFlags64 = 0x0000_1000;
pub const VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT: VkFlags64 = 0x0000_2000;
pub const VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT: VkFlags64 = 0x0001_0000;
pub const VK_PIPELINE_STAGE_2_COPY_BIT: VkFlags64 = 0x0001_0000_0000;

pub const VK_ACCESS_2_NONE: VkFlags64 = 0;
pub const VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT: VkFlags64 = 0x0000_0001;
pub const VK_ACCESS_2_SHADER_READ_BIT: VkFlags64 = 0x0000_0020;
pub const VK_ACCESS_2_SHADER_WRITE_BIT: VkFlags64 = 0x0000_0040;
pub const VK_ACCESS_2_TRANSFER_READ_BIT: VkFlags64 = 0x0000_0800;
pub const VK_ACCESS_2_TRANSFER_WRITE_BIT: VkFlags64 = 0x0000_1000;
pub const VK_ACCESS_2_MEMORY_READ_BIT: VkFlags64 = 0x0000_8000;
pub const VK_ACCESS_2_MEMORY_WRITE_BIT: VkFlags64 = 0x0001_0000;

// External memory & semaphore handle bitflags
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_OPAQUE_FD_BIT: VkFlags = 0x0000_0001;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT: VkFlags = 0x0000_0080;
pub const VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT: VkFlags = 0x0000_0200;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT: VkFlags = 0x0000_0001;
pub const VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_SYNC_FD_BIT: VkFlags = 0x0000_0010;

// Cooperative matrix component types & scopes (VK_KHR_cooperative_matrix + VK_KHR_shader_bfloat16)
pub const VK_COMPONENT_TYPE_FLOAT16_KHR: i32 = 0;
pub const VK_COMPONENT_TYPE_FLOAT32_KHR: i32 = 1;
pub const VK_COMPONENT_TYPE_FLOAT64_KHR: i32 = 2;
pub const VK_COMPONENT_TYPE_SINT8_KHR: i32 = 3;
pub const VK_COMPONENT_TYPE_SINT16_KHR: i32 = 4;
pub const VK_COMPONENT_TYPE_SINT32_KHR: i32 = 5;
pub const VK_COMPONENT_TYPE_SINT64_KHR: i32 = 6;
pub const VK_COMPONENT_TYPE_UINT8_KHR: i32 = 7;
pub const VK_COMPONENT_TYPE_UINT16_KHR: i32 = 8;
pub const VK_COMPONENT_TYPE_UINT32_KHR: i32 = 9;
pub const VK_COMPONENT_TYPE_UINT64_KHR: i32 = 10;
pub const VK_COMPONENT_TYPE_BFLOAT16_KHR: i32 = 1_000_141_000;

pub const VK_SCOPE_DEVICE_KHR: i32 = 1;
pub const VK_SCOPE_WORKGROUP_KHR: i32 = 2;
pub const VK_SCOPE_SUBGROUP_KHR: i32 = 3;
pub const VK_SCOPE_QUEUE_FAMILY_KHR: i32 = 5;

// Extension name constants (NUL-terminated ASCII C strings)
pub const EXT_KHR_PORTABILITY_ENUMERATION: &str = "VK_KHR_portability_enumeration";
pub const EXT_KHR_PORTABILITY_SUBSET: &str = "VK_KHR_portability_subset";
pub const EXT_KHR_COOPERATIVE_MATRIX: &str = "VK_KHR_cooperative_matrix";
pub const EXT_KHR_SHADER_BFLOAT16: &str = "VK_KHR_shader_bfloat16";
pub const EXT_KHR_PUSH_DESCRIPTOR: &str = "VK_KHR_push_descriptor";
pub const EXT_KHR_EXTERNAL_MEMORY_FD: &str = "VK_KHR_external_memory_fd";
pub const EXT_KHR_EXTERNAL_SEMAPHORE_FD: &str = "VK_KHR_external_semaphore_fd";
pub const EXT_EXT_EXTERNAL_MEMORY_HOST: &str = "VK_EXT_external_memory_host";
pub const EXT_EXT_EXTERNAL_MEMORY_DMA_BUF: &str = "VK_EXT_external_memory_dma_buf";
pub const EXT_EXT_MEMORY_BUDGET: &str = "VK_EXT_memory_budget";

// =============================================================================
// 3. Exact `#[repr(C)]` Vulkan C-ABI Structures
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkApplicationInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub p_application_name: *const c_char,
    pub application_version: u32,
    pub p_engine_name: *const c_char,
    pub engine_version: u32,
    pub api_version: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkInstanceCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_application_info: *const VkApplicationInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExtensionProperties {
    pub extension_name: [c_char; VK_MAX_EXTENSION_NAME_SIZE],
    pub spec_version: u32,
}

impl Default for VkExtensionProperties {
    fn default() -> Self {
        Self {
            extension_name: [0; VK_MAX_EXTENSION_NAME_SIZE],
            spec_version: 0,
        }
    }
}

impl VkExtensionProperties {
    pub fn name_str(&self) -> String {
        unsafe { CStr::from_ptr(self.extension_name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkExtent3D {
    pub width: u32,
    pub height: u32,
    pub depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkQueueFamilyProperties {
    pub queue_flags: VkFlags,
    pub queue_count: u32,
    pub timestamp_valid_bits: u32,
    pub min_image_transfer_granularity: VkExtent3D,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkPhysicalDeviceLimits {
    pub max_image_dimension_1d: u32,
    pub max_image_dimension_2d: u32,
    pub max_image_dimension_3d: u32,
    pub max_image_dimension_cube: u32,
    pub max_image_array_layers: u32,
    pub max_texel_buffer_elements: u32,
    pub max_uniform_buffer_range: u32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_memory_allocation_count: u32,
    pub max_sampler_allocation_count: u32,
    pub buffer_image_granularity: VkDeviceSize,
    pub sparse_address_space_size: VkDeviceSize,
    pub max_bound_descriptor_sets: u32,
    pub max_per_stage_descriptor_samplers: u32,
    pub max_per_stage_descriptor_uniform_buffers: u32,
    pub max_per_stage_descriptor_storage_buffers: u32,
    pub max_per_stage_descriptor_sampled_images: u32,
    pub max_per_stage_descriptor_storage_images: u32,
    pub max_per_stage_descriptor_input_attachments: u32,
    pub max_per_stage_resources: u32,
    pub max_descriptor_set_samplers: u32,
    pub max_descriptor_set_uniform_buffers: u32,
    pub max_descriptor_set_uniform_buffers_dynamic: u32,
    pub max_descriptor_set_storage_buffers: u32,
    pub max_descriptor_set_storage_buffers_dynamic: u32,
    pub max_descriptor_set_sampled_images: u32,
    pub max_descriptor_set_storage_images: u32,
    pub max_descriptor_set_input_attachments: u32,
    pub max_vertex_input_attributes: u32,
    pub max_vertex_input_bindings: u32,
    pub max_vertex_input_attribute_offset: u32,
    pub max_vertex_input_binding_stride: u32,
    pub max_vertex_output_components: u32,
    pub max_tessellation_generation_level: u32,
    pub max_tessellation_patch_size: u32,
    pub max_tessellation_control_per_vertex_input_components: u32,
    pub max_tessellation_control_per_vertex_output_components: u32,
    pub max_tessellation_control_per_patch_output_components: u32,
    pub max_tessellation_control_total_output_components: u32,
    pub max_tessellation_evaluation_input_components: u32,
    pub max_tessellation_evaluation_output_components: u32,
    pub max_geometry_shader_invocations: u32,
    pub max_geometry_input_components: u32,
    pub max_geometry_output_components: u32,
    pub max_geometry_output_vertices: u32,
    pub max_geometry_total_output_components: u32,
    pub max_fragment_input_components: u32,
    pub max_fragment_output_attachments: u32,
    pub max_fragment_dual_src_attachments: u32,
    pub max_fragment_combined_output_resources: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_count: [u32; 3],
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub sub_pixel_precision_bits: u32,
    pub sub_texel_precision_bits: u32,
    pub mipmap_precision_bits: u32,
    pub max_draw_indexed_index_value: u32,
    pub max_draw_indirect_count: u32,
    pub max_sampler_lod_bias: f32,
    pub max_sampler_anisotropy: f32,
    pub max_viewports: u32,
    pub max_viewport_dimensions: [u32; 2],
    pub viewport_bounds_range: [f32; 2],
    pub viewport_sub_pixel_bits: u32,
    pub min_memory_map_alignment: usize,
    pub min_texel_buffer_offset_alignment: VkDeviceSize,
    pub min_uniform_buffer_offset_alignment: VkDeviceSize,
    pub min_storage_buffer_offset_alignment: VkDeviceSize,
    pub min_texel_offset: i32,
    pub max_texel_offset: u32,
    pub min_texel_gather_offset: i32,
    pub max_texel_gather_offset: u32,
    pub min_interpolation_offset: f32,
    pub max_interpolation_offset: f32,
    pub sub_pixel_interpolation_offset_bits: u32,
    pub max_framebuffer_width: u32,
    pub max_framebuffer_height: u32,
    pub max_framebuffer_layers: u32,
    pub framebuffer_color_sample_counts: VkFlags,
    pub framebuffer_depth_sample_counts: VkFlags,
    pub framebuffer_stencil_sample_counts: VkFlags,
    pub framebuffer_no_attachments_sample_counts: VkFlags,
    pub max_color_attachments: u32,
    pub sampled_image_color_sample_counts: VkFlags,
    pub sampled_image_integer_sample_counts: VkFlags,
    pub sampled_image_depth_sample_counts: VkFlags,
    pub sampled_image_stencil_sample_counts: VkFlags,
    pub storage_image_sample_counts: VkFlags,
    pub max_sample_mask_words: u32,
    pub timestamp_compute_and_graphics: VkBool32,
    pub timestamp_period: f32,
    pub max_clip_distances: u32,
    pub max_cull_distances: u32,
    pub max_combined_clip_and_cull_distances: u32,
    pub discrete_queue_priorities: u32,
    pub point_size_range: [f32; 2],
    pub line_width_range: [f32; 2],
    pub point_size_granularity: f32,
    pub line_width_granularity: f32,
    pub strict_lines: VkBool32,
    pub standard_sample_locations: VkBool32,
    pub optimal_buffer_copy_offset_alignment: VkDeviceSize,
    pub optimal_buffer_copy_row_pitch_alignment: VkDeviceSize,
    pub non_coherent_atom_size: VkDeviceSize,
}

impl Default for VkPhysicalDeviceLimits {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct VkPhysicalDeviceSparseProperties {
    pub residency_standard_2d_block_shape: VkBool32,
    pub residency_standard_2d_multisample_block_shape: VkBool32,
    pub residency_standard_3d_block_shape: VkBool32,
    pub residency_aligned_mip_size: VkBool32,
    pub residency_non_resident_strict: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties {
    pub api_version: u32,
    pub driver_version: u32,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub device_name: [c_char; VK_MAX_PHYSICAL_DEVICE_NAME_SIZE],
    pub pipeline_cache_uuid: [u8; VK_UUID_SIZE],
    pub limits: VkPhysicalDeviceLimits,
    pub sparse_properties: VkPhysicalDeviceSparseProperties,
}

impl Default for VkPhysicalDeviceProperties {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl VkPhysicalDeviceProperties {
    pub fn device_name_str(&self) -> String {
        unsafe { CStr::from_ptr(self.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned()
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceProperties2 {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub properties: VkPhysicalDeviceProperties,
}

impl Default for VkPhysicalDeviceProperties2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
            p_next: ptr::null_mut(),
            properties: VkPhysicalDeviceProperties::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkPhysicalDeviceFeatures {
    pub robust_buffer_access: VkBool32,
    pub full_draw_index_uint32: VkBool32,
    pub image_cube_array: VkBool32,
    pub independent_blend: VkBool32,
    pub geometry_shader: VkBool32,
    pub tessellation_shader: VkBool32,
    pub sample_rate_shading: VkBool32,
    pub dual_src_blend: VkBool32,
    pub logic_op: VkBool32,
    pub multi_draw_indirect: VkBool32,
    pub draw_indirect_first_instance: VkBool32,
    pub depth_clamp: VkBool32,
    pub depth_bias_clamp: VkBool32,
    pub fill_mode_non_solid: VkBool32,
    pub depth_bounds: VkBool32,
    pub wide_lines: VkBool32,
    pub large_points: VkBool32,
    pub alpha_to_one: VkBool32,
    pub multi_viewport: VkBool32,
    pub sampler_anisotropy: VkBool32,
    pub texture_compression_etc2: VkBool32,
    pub texture_compression_astc_ldr: VkBool32,
    pub texture_compression_bc: VkBool32,
    pub occlusion_query_precise: VkBool32,
    pub pipeline_statistics_query: VkBool32,
    pub vertex_pipeline_stores_and_atomics: VkBool32,
    pub fragment_stores_and_atomics: VkBool32,
    pub shader_tessellation_and_geometry_point_size: VkBool32,
    pub shader_image_gather_extended: VkBool32,
    pub shader_storage_image_extended_formats: VkBool32,
    pub shader_storage_image_multisample: VkBool32,
    pub shader_storage_image_read_without_format: VkBool32,
    pub shader_storage_image_write_without_format: VkBool32,
    pub shader_uniform_buffer_array_dynamic_indexing: VkBool32,
    pub shader_sampled_image_array_dynamic_indexing: VkBool32,
    pub shader_storage_buffer_array_dynamic_indexing: VkBool32,
    pub shader_storage_image_array_dynamic_indexing: VkBool32,
    pub shader_clip_distance: VkBool32,
    pub shader_cull_distance: VkBool32,
    pub shader_float64: VkBool32,
    pub shader_int64: VkBool32,
    pub shader_int16: VkBool32,
    pub shader_resource_residency: VkBool32,
    pub shader_resource_min_lod: VkBool32,
    pub sparse_binding: VkBool32,
    pub sparse_residency_buffer: VkBool32,
    pub sparse_residency_image_2d: VkBool32,
    pub sparse_residency_image_3d: VkBool32,
    pub sparse_residency_2_samples: VkBool32,
    pub sparse_residency_4_samples: VkBool32,
    pub sparse_residency_8_samples: VkBool32,
    pub sparse_residency_16_samples: VkBool32,
    pub sparse_residency_aliased: VkBool32,
    pub variable_multisample_rate: VkBool32,
    pub inherited_queries: VkBool32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceFeatures2 {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub features: VkPhysicalDeviceFeatures,
}

impl Default for VkPhysicalDeviceFeatures2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
            p_next: ptr::null_mut(),
            features: VkPhysicalDeviceFeatures::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct VkMemoryType {
    pub property_flags: VkFlags,
    pub heap_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Default, Debug)]
pub struct VkMemoryHeap {
    pub size: VkDeviceSize,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties {
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

impl Default for VkPhysicalDeviceMemoryProperties {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryProperties2 {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub memory_properties: VkPhysicalDeviceMemoryProperties,
}

impl Default for VkPhysicalDeviceMemoryProperties2 {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
            p_next: ptr::null_mut(),
            memory_properties: VkPhysicalDeviceMemoryProperties::default(),
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub heap_budget: [VkDeviceSize; VK_MAX_MEMORY_HEAPS],
    pub heap_usage: [VkDeviceSize; VK_MAX_MEMORY_HEAPS],
}

impl Default for VkPhysicalDeviceMemoryBudgetPropertiesEXT {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_BUDGET_PROPERTIES_EXT,
            p_next: ptr::null_mut(),
            heap_budget: [0; VK_MAX_MEMORY_HEAPS],
            heap_usage: [0; VK_MAX_MEMORY_HEAPS],
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSubgroupProperties {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub subgroup_size: u32,
    pub supported_stages: VkFlags,
    pub supported_operations: VkFlags,
    pub quad_operations_in_all_stages: VkBool32,
}

impl Default for VkPhysicalDeviceSubgroupProperties {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_PROPERTIES,
            p_next: ptr::null_mut(),
            subgroup_size: 0,
            supported_stages: 0,
            supported_operations: 0,
            quad_operations_in_all_stages: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSubgroupSizeControlProperties {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub max_compute_workgroup_subgroups: u32,
    pub required_subgroup_size_stages: VkFlags,
}

impl Default for VkPhysicalDeviceSubgroupSizeControlProperties {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_PROPERTIES,
            p_next: ptr::null_mut(),
            min_subgroup_size: 0,
            max_subgroup_size: 0,
            max_compute_workgroup_subgroups: 0,
            required_subgroup_size_stages: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSubgroupSizeControlFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub subgroup_size_control: VkBool32,
    pub compute_full_subgroups: VkBool32,
}

impl Default for VkPhysicalDeviceSubgroupSizeControlFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
            p_next: ptr::null_mut(),
            subgroup_size_control: 0,
            compute_full_subgroups: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub required_subgroup_size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDevice8BitStorageFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub storage_buffer_8bit_access: VkBool32,
    pub uniform_and_storage_buffer_8bit_access: VkBool32,
    pub storage_push_constant8: VkBool32,
}

impl Default for VkPhysicalDevice8BitStorageFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_8bit_access: 0,
            uniform_and_storage_buffer_8bit_access: 0,
            storage_push_constant8: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDevice16BitStorageFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub storage_buffer_16bit_access: VkBool32,
    pub uniform_and_storage_buffer_16bit_access: VkBool32,
    pub storage_push_constant16: VkBool32,
    pub storage_input_output16: VkBool32,
}

impl Default for VkPhysicalDevice16BitStorageFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
            p_next: ptr::null_mut(),
            storage_buffer_16bit_access: 0,
            uniform_and_storage_buffer_16bit_access: 0,
            storage_push_constant16: 0,
            storage_input_output16: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceShaderFloat16Int8Features {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub shader_float16: VkBool32,
    pub shader_int8: VkBool32,
}

impl Default for VkPhysicalDeviceShaderFloat16Int8Features {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
            p_next: ptr::null_mut(),
            shader_float16: 0,
            shader_int8: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceBufferDeviceAddressFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub buffer_device_address: VkBool32,
    pub buffer_device_address_capture_replay: VkBool32,
    pub buffer_device_address_multi_device: VkBool32,
}

impl Default for VkPhysicalDeviceBufferDeviceAddressFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
            p_next: ptr::null_mut(),
            buffer_device_address: 0,
            buffer_device_address_capture_replay: 0,
            buffer_device_address_multi_device: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceTimelineSemaphoreFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub timeline_semaphore: VkBool32,
}

impl Default for VkPhysicalDeviceTimelineSemaphoreFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
            p_next: ptr::null_mut(),
            timeline_semaphore: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceSynchronization2Features {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub synchronization2: VkBool32,
}

impl Default for VkPhysicalDeviceSynchronization2Features {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
            p_next: ptr::null_mut(),
            synchronization2: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceShaderIntegerDotProductFeatures {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub shader_integer_dot_product: VkBool32,
}

impl Default for VkPhysicalDeviceShaderIntegerDotProductFeatures {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
            p_next: ptr::null_mut(),
            shader_integer_dot_product: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceShaderIntegerDotProductProperties {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub integer_dot_product_8bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_8bit_signed_accelerated: VkBool32,
    pub integer_dot_product_8bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_4x8bit_packed_unsigned_accelerated: VkBool32,
    pub integer_dot_product_4x8bit_packed_signed_accelerated: VkBool32,
    pub integer_dot_product_4x8bit_packed_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_16bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_16bit_signed_accelerated: VkBool32,
    pub integer_dot_product_16bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_32bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_32bit_signed_accelerated: VkBool32,
    pub integer_dot_product_32bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_64bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_64bit_signed_accelerated: VkBool32,
    pub integer_dot_product_64bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_8bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_8bit_signed_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_8bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_4x8bit_packed_unsigned_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_4x8bit_packed_signed_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_4x8bit_packed_mixed_signedness_accelerated:
        VkBool32,
    pub integer_dot_product_accumulating_saturating_16bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_16bit_signed_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_16bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_32bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_32bit_signed_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_32bit_mixed_signedness_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_64bit_unsigned_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_64bit_signed_accelerated: VkBool32,
    pub integer_dot_product_accumulating_saturating_64bit_mixed_signedness_accelerated: VkBool32,
}

impl Default for VkPhysicalDeviceShaderIntegerDotProductProperties {
    fn default() -> Self {
        let mut s: Self = unsafe { std::mem::zeroed() };
        s.s_type = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_PROPERTIES;
        s
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub cooperative_matrix: VkBool32,
    pub cooperative_matrix_robust_buffer_access: VkBool32,
}

impl Default for VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
            p_next: ptr::null_mut(),
            cooperative_matrix: 0,
            cooperative_matrix_robust_buffer_access: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceCooperativeMatrixPropertiesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub cooperative_matrix_supported_stages: VkFlags,
}

impl Default for VkPhysicalDeviceCooperativeMatrixPropertiesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
            p_next: ptr::null_mut(),
            cooperative_matrix_supported_stages: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct VkCooperativeMatrixPropertiesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub m_size: u32,
    pub n_size: u32,
    pub k_size: u32,
    pub a_type: i32,
    pub b_type: i32,
    pub c_type: i32,
    pub result_type: i32,
    pub saturating_accumulation: VkBool32,
    pub scope: i32,
}

impl Default for VkCooperativeMatrixPropertiesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_COOPERATIVE_MATRIX_PROPERTIES_KHR,
            p_next: ptr::null_mut(),
            m_size: 0,
            n_size: 0,
            k_size: 0,
            a_type: 0,
            b_type: 0,
            c_type: 0,
            result_type: 0,
            saturating_accumulation: 0,
            scope: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub shader_bfloat16_type: VkBool32,
    pub shader_bfloat16_dot_product: VkBool32,
    pub shader_bfloat16_cooperative_matrix: VkBool32,
}

impl Default for VkPhysicalDeviceShaderBfloat16FeaturesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
            p_next: ptr::null_mut(),
            shader_bfloat16_type: 0,
            shader_bfloat16_dot_product: 0,
            shader_bfloat16_cooperative_matrix: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDevicePushDescriptorPropertiesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub max_push_descriptors: u32,
}

impl Default for VkPhysicalDevicePushDescriptorPropertiesKHR {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PUSH_DESCRIPTOR_PROPERTIES_KHR,
            p_next: ptr::null_mut(),
            max_push_descriptors: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub min_imported_host_pointer_alignment: VkDeviceSize,
}

impl Default for VkPhysicalDeviceExternalMemoryHostPropertiesEXT {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_EXTERNAL_MEMORY_HOST_PROPERTIES_EXT,
            p_next: ptr::null_mut(),
            min_imported_host_pointer_alignment: 0,
        }
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDeviceQueueCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
    pub queue_count: u32,
    pub p_queue_priorities: *const f32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDeviceCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_create_info_count: u32,
    pub p_queue_create_infos: *const VkDeviceQueueCreateInfo,
    pub enabled_layer_count: u32,
    pub pp_enabled_layer_names: *const *const c_char,
    pub enabled_extension_count: u32,
    pub pp_enabled_extension_names: *const *const c_char,
    pub p_enabled_features: *const VkPhysicalDeviceFeatures,
}

// Buffer, Memory, External Memory & Device Address structs
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub size: VkDeviceSize,
    pub usage: VkFlags,
    pub sharing_mode: u32,
    pub queue_family_index_count: u32,
    pub p_queue_family_indices: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExternalMemoryBufferCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub handle_types: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy, Default)]
pub struct VkMemoryRequirements {
    pub size: VkDeviceSize,
    pub alignment: VkDeviceSize,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryAllocateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub allocation_size: VkDeviceSize,
    pub memory_type_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryAllocateFlagsInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub device_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryDedicatedAllocateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub image: u64,
    pub buffer: VkBuffer,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImportMemoryFdInfoKHR {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub handle_type: VkFlags,
    pub fd: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryFdPropertiesKHR {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImportMemoryHostPointerInfoEXT {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub handle_type: VkFlags,
    pub p_host_pointer: *mut c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryHostPointerPropertiesEXT {
    pub s_type: VkStructureType,
    pub p_next: *mut c_void,
    pub memory_type_bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferDeviceAddressInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub buffer: VkBuffer,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMappedMemoryRange {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub memory: VkDeviceMemory,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

// Shader, Specialization, Pipeline & Descriptor structs
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkShaderModuleCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub code_size: usize,
    pub p_code: *const u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSpecializationMapEntry {
    pub constant_id: u32,
    pub offset: u32,
    pub size: usize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSpecializationInfo {
    pub map_entry_count: u32,
    pub p_map_entries: *const VkSpecializationMapEntry,
    pub data_size: usize,
    pub p_data: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineShaderStageCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkFlags,
    pub module: VkShaderModule,
    pub p_name: *const c_char,
    pub p_specialization_info: *const VkSpecializationInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkComputePipelineCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub stage: VkPipelineShaderStageCreateInfo,
    pub layout: VkPipelineLayout,
    pub base_pipeline_handle: VkPipeline,
    pub base_pipeline_index: i32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineCacheCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub initial_data_size: usize,
    pub p_initial_data: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPushConstantRange {
    pub stage_flags: VkFlags,
    pub offset: u32,
    pub size: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetLayoutBinding {
    pub binding: u32,
    pub descriptor_type: u32,
    pub descriptor_count: u32,
    pub stage_flags: VkFlags,
    pub p_immutable_samplers: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetLayoutCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub binding_count: u32,
    pub p_bindings: *const VkDescriptorSetLayoutBinding,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkPipelineLayoutCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub set_layout_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
    pub push_constant_range_count: u32,
    pub p_push_constant_ranges: *const VkPushConstantRange,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorPoolSize {
    pub descriptor_type: u32,
    pub descriptor_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorPoolCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub max_sets: u32,
    pub pool_size_count: u32,
    pub p_pool_sizes: *const VkDescriptorPoolSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorSetAllocateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub descriptor_pool: VkDescriptorPool,
    pub descriptor_set_count: u32,
    pub p_set_layouts: *const VkDescriptorSetLayout,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDescriptorBufferInfo {
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub range: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkWriteDescriptorSet {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub dst_set: VkDescriptorSet,
    pub dst_binding: u32,
    pub dst_array_element: u32,
    pub descriptor_count: u32,
    pub descriptor_type: u32,
    pub p_image_info: *const c_void,
    pub p_buffer_info: *const VkDescriptorBufferInfo,
    pub p_texel_buffer_view: *const u64,
}

// Command buffers, Synchronization2, Timeline Semaphores & Queries
#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandPoolCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub queue_family_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandBufferAllocateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub command_pool: VkCommandPool,
    pub level: u32,
    pub command_buffer_count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandBufferBeginInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub p_inheritance_info: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferCopy {
    pub src_offset: VkDeviceSize,
    pub dst_offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VkDispatchIndirectCommand {
    pub x: u32,
    pub y: u32,
    pub z: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkMemoryBarrier2 {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub src_stage_mask: VkFlags64,
    pub src_access_mask: VkFlags64,
    pub dst_stage_mask: VkFlags64,
    pub dst_access_mask: VkFlags64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkBufferMemoryBarrier2 {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub src_stage_mask: VkFlags64,
    pub src_access_mask: VkFlags64,
    pub dst_stage_mask: VkFlags64,
    pub dst_access_mask: VkFlags64,
    pub src_queue_family_index: u32,
    pub dst_queue_family_index: u32,
    pub buffer: VkBuffer,
    pub offset: VkDeviceSize,
    pub size: VkDeviceSize,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkDependencyInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub dependency_flags: VkFlags,
    pub memory_barrier_count: u32,
    pub p_memory_barriers: *const VkMemoryBarrier2,
    pub buffer_memory_barrier_count: u32,
    pub p_buffer_memory_barriers: *const VkBufferMemoryBarrier2,
    pub image_memory_barrier_count: u32,
    pub p_image_memory_barriers: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreSubmitInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub semaphore: VkSemaphore,
    pub value: u64,
    pub stage_mask: VkFlags64,
    pub device_index: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkCommandBufferSubmitInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub command_buffer: VkCommandBuffer,
    pub device_mask: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSubmitInfo2 {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub wait_semaphore_info_count: u32,
    pub p_wait_semaphore_infos: *const VkSemaphoreSubmitInfo,
    pub command_buffer_info_count: u32,
    pub p_command_buffer_infos: *const VkCommandBufferSubmitInfo,
    pub signal_semaphore_info_count: u32,
    pub p_signal_semaphore_infos: *const VkSemaphoreSubmitInfo,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkFenceCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreTypeCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub semaphore_type: u32,
    pub initial_value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreWaitInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub semaphore_count: u32,
    pub p_semaphores: *const VkSemaphore,
    pub p_values: *const u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreSignalInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub semaphore: VkSemaphore,
    pub value: u64,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkExportSemaphoreCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub handle_types: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkImportSemaphoreFdInfoKHR {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub semaphore: VkSemaphore,
    pub flags: VkFlags,
    pub handle_type: VkFlags,
    pub fd: c_int,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkSemaphoreGetFdInfoKHR {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub semaphore: VkSemaphore,
    pub handle_type: VkFlags,
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct VkQueryPoolCreateInfo {
    pub s_type: VkStructureType,
    pub p_next: *const c_void,
    pub flags: VkFlags,
    pub query_type: u32,
    pub query_count: u32,
    pub pipeline_statistics: VkFlags,
}

// =============================================================================
// 4. Typed Vulkan Function Pointer Signatures
// =============================================================================

pub type PfnVkVoidFunction = unsafe extern "C" fn();
pub type PfnVkGetInstanceProcAddr =
    unsafe extern "C" fn(VkInstance, *const c_char) -> Option<PfnVkVoidFunction>;
pub type PfnVkGetDeviceProcAddr =
    unsafe extern "C" fn(VkDevice, *const c_char) -> Option<PfnVkVoidFunction>;

pub type PfnVkEnumerateInstanceVersion = unsafe extern "C" fn(*mut u32) -> VkResult;
pub type PfnVkEnumerateInstanceExtensionProperties =
    unsafe extern "C" fn(*const c_char, *mut u32, *mut VkExtensionProperties) -> VkResult;
pub type PfnVkCreateInstance =
    unsafe extern "C" fn(*const VkInstanceCreateInfo, *const c_void, *mut VkInstance) -> VkResult;
pub type PfnVkDestroyInstance = unsafe extern "C" fn(VkInstance, *const c_void);

pub type PfnVkEnumeratePhysicalDevices =
    unsafe extern "C" fn(VkInstance, *mut u32, *mut VkPhysicalDevice) -> VkResult;
pub type PfnVkGetPhysicalDeviceProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties);
pub type PfnVkGetPhysicalDeviceProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceProperties2);
pub type PfnVkGetPhysicalDeviceFeatures =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures);
pub type PfnVkGetPhysicalDeviceFeatures2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceFeatures2);
pub type PfnVkGetPhysicalDeviceMemoryProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties);
pub type PfnVkGetPhysicalDeviceMemoryProperties2 =
    unsafe extern "C" fn(VkPhysicalDevice, *mut VkPhysicalDeviceMemoryProperties2);
pub type PfnVkGetPhysicalDeviceQueueFamilyProperties =
    unsafe extern "C" fn(VkPhysicalDevice, *mut u32, *mut VkQueueFamilyProperties);
pub type PfnVkEnumerateDeviceExtensionProperties = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const c_char,
    *mut u32,
    *mut VkExtensionProperties,
) -> VkResult;
pub type PfnVkGetPhysicalDeviceCooperativeMatrixPropertiesKHR = unsafe extern "C" fn(
    VkPhysicalDevice,
    *mut u32,
    *mut VkCooperativeMatrixPropertiesKHR,
) -> VkResult;
pub type PfnVkCreateDevice = unsafe extern "C" fn(
    VkPhysicalDevice,
    *const VkDeviceCreateInfo,
    *const c_void,
    *mut VkDevice,
) -> VkResult;

pub type PfnVkDestroyDevice = unsafe extern "C" fn(VkDevice, *const c_void);
pub type PfnVkGetDeviceQueue = unsafe extern "C" fn(VkDevice, u32, u32, *mut VkQueue);
pub type PfnVkDeviceWaitIdle = unsafe extern "C" fn(VkDevice) -> VkResult;
pub type PfnVkQueueWaitIdle = unsafe extern "C" fn(VkQueue) -> VkResult;
pub type PfnVkQueueSubmit2 =
    unsafe extern "C" fn(VkQueue, u32, *const VkSubmitInfo2, VkFence) -> VkResult;

pub type PfnVkCreateBuffer = unsafe extern "C" fn(
    VkDevice,
    *const VkBufferCreateInfo,
    *const c_void,
    *mut VkBuffer,
) -> VkResult;
pub type PfnVkDestroyBuffer = unsafe extern "C" fn(VkDevice, VkBuffer, *const c_void);
pub type PfnVkGetBufferMemoryRequirements =
    unsafe extern "C" fn(VkDevice, VkBuffer, *mut VkMemoryRequirements);
pub type PfnVkAllocateMemory = unsafe extern "C" fn(
    VkDevice,
    *const VkMemoryAllocateInfo,
    *const c_void,
    *mut VkDeviceMemory,
) -> VkResult;
pub type PfnVkFreeMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory, *const c_void);
pub type PfnVkBindBufferMemory =
    unsafe extern "C" fn(VkDevice, VkBuffer, VkDeviceMemory, VkDeviceSize) -> VkResult;
pub type PfnVkMapMemory = unsafe extern "C" fn(
    VkDevice,
    VkDeviceMemory,
    VkDeviceSize,
    VkDeviceSize,
    VkFlags,
    *mut *mut c_void,
) -> VkResult;
pub type PfnVkUnmapMemory = unsafe extern "C" fn(VkDevice, VkDeviceMemory);
pub type PfnVkFlushMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub type PfnVkInvalidateMappedMemoryRanges =
    unsafe extern "C" fn(VkDevice, u32, *const VkMappedMemoryRange) -> VkResult;
pub type PfnVkGetBufferDeviceAddress =
    unsafe extern "C" fn(VkDevice, *const VkBufferDeviceAddressInfo) -> VkDeviceAddress;

pub type PfnVkCreateCommandPool = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandPoolCreateInfo,
    *const c_void,
    *mut VkCommandPool,
) -> VkResult;
pub type PfnVkDestroyCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, *const c_void);
pub type PfnVkResetCommandPool = unsafe extern "C" fn(VkDevice, VkCommandPool, VkFlags) -> VkResult;
pub type PfnVkAllocateCommandBuffers = unsafe extern "C" fn(
    VkDevice,
    *const VkCommandBufferAllocateInfo,
    *mut VkCommandBuffer,
) -> VkResult;
pub type PfnVkFreeCommandBuffers =
    unsafe extern "C" fn(VkDevice, VkCommandPool, u32, *const VkCommandBuffer);
pub type PfnVkBeginCommandBuffer =
    unsafe extern "C" fn(VkCommandBuffer, *const VkCommandBufferBeginInfo) -> VkResult;
pub type PfnVkEndCommandBuffer = unsafe extern "C" fn(VkCommandBuffer) -> VkResult;
pub type PfnVkResetCommandBuffer = unsafe extern "C" fn(VkCommandBuffer, VkFlags) -> VkResult;

pub type PfnVkCmdCopyBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkBuffer, u32, *const VkBufferCopy);
pub type PfnVkCmdFillBuffer =
    unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize, VkDeviceSize, u32);
pub type PfnVkCmdPipelineBarrier2 =
    unsafe extern "C" fn(VkCommandBuffer, *const VkDependencyInfo);
pub type PfnVkCmdBindPipeline = unsafe extern "C" fn(VkCommandBuffer, u32, VkPipeline);
pub type PfnVkCmdBindDescriptorSets = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkDescriptorSet,
    u32,
    *const u32,
);
pub type PfnVkCmdPushConstants =
    unsafe extern "C" fn(VkCommandBuffer, VkPipelineLayout, VkFlags, u32, u32, *const c_void);
pub type PfnVkCmdDispatch = unsafe extern "C" fn(VkCommandBuffer, u32, u32, u32);
pub type PfnVkCmdDispatchIndirect = unsafe extern "C" fn(VkCommandBuffer, VkBuffer, VkDeviceSize);
pub type PfnVkCmdResetQueryPool = unsafe extern "C" fn(VkCommandBuffer, VkQueryPool, u32, u32);
pub type PfnVkCmdWriteTimestamp2 =
    unsafe extern "C" fn(VkCommandBuffer, VkFlags64, VkQueryPool, u32);

pub type PfnVkCreateFence = unsafe extern "C" fn(
    VkDevice,
    *const VkFenceCreateInfo,
    *const c_void,
    *mut VkFence,
) -> VkResult;
pub type PfnVkDestroyFence = unsafe extern "C" fn(VkDevice, VkFence, *const c_void);
pub type PfnVkWaitForFences =
    unsafe extern "C" fn(VkDevice, u32, *const VkFence, VkBool32, u64) -> VkResult;
pub type PfnVkResetFences = unsafe extern "C" fn(VkDevice, u32, *const VkFence) -> VkResult;

pub type PfnVkCreateSemaphore = unsafe extern "C" fn(
    VkDevice,
    *const VkSemaphoreCreateInfo,
    *const c_void,
    *mut VkSemaphore,
) -> VkResult;
pub type PfnVkDestroySemaphore = unsafe extern "C" fn(VkDevice, VkSemaphore, *const c_void);
pub type PfnVkGetSemaphoreCounterValue =
    unsafe extern "C" fn(VkDevice, VkSemaphore, *mut u64) -> VkResult;
pub type PfnVkWaitSemaphores =
    unsafe extern "C" fn(VkDevice, *const VkSemaphoreWaitInfo, u64) -> VkResult;
pub type PfnVkSignalSemaphore =
    unsafe extern "C" fn(VkDevice, *const VkSemaphoreSignalInfo) -> VkResult;

pub type PfnVkCreateQueryPool = unsafe extern "C" fn(
    VkDevice,
    *const VkQueryPoolCreateInfo,
    *const c_void,
    *mut VkQueryPool,
) -> VkResult;
pub type PfnVkDestroyQueryPool = unsafe extern "C" fn(VkDevice, VkQueryPool, *const c_void);
pub type PfnVkGetQueryPoolResults = unsafe extern "C" fn(
    VkDevice,
    VkQueryPool,
    u32,
    u32,
    usize,
    *mut c_void,
    VkDeviceSize,
    VkFlags,
) -> VkResult;

pub type PfnVkCreateShaderModule = unsafe extern "C" fn(
    VkDevice,
    *const VkShaderModuleCreateInfo,
    *const c_void,
    *mut VkShaderModule,
) -> VkResult;
pub type PfnVkDestroyShaderModule = unsafe extern "C" fn(VkDevice, VkShaderModule, *const c_void);
pub type PfnVkCreatePipelineCache = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineCacheCreateInfo,
    *const c_void,
    *mut VkPipelineCache,
) -> VkResult;
pub type PfnVkDestroyPipelineCache = unsafe extern "C" fn(VkDevice, VkPipelineCache, *const c_void);
pub type PfnVkGetPipelineCacheData =
    unsafe extern "C" fn(VkDevice, VkPipelineCache, *mut usize, *mut c_void) -> VkResult;
pub type PfnVkCreateDescriptorSetLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetLayoutCreateInfo,
    *const c_void,
    *mut VkDescriptorSetLayout,
) -> VkResult;
pub type PfnVkDestroyDescriptorSetLayout =
    unsafe extern "C" fn(VkDevice, VkDescriptorSetLayout, *const c_void);
pub type PfnVkCreatePipelineLayout = unsafe extern "C" fn(
    VkDevice,
    *const VkPipelineLayoutCreateInfo,
    *const c_void,
    *mut VkPipelineLayout,
) -> VkResult;
pub type PfnVkDestroyPipelineLayout =
    unsafe extern "C" fn(VkDevice, VkPipelineLayout, *const c_void);
pub type PfnVkCreateComputePipelines = unsafe extern "C" fn(
    VkDevice,
    VkPipelineCache,
    u32,
    *const VkComputePipelineCreateInfo,
    *const c_void,
    *mut VkPipeline,
) -> VkResult;
pub type PfnVkDestroyPipeline = unsafe extern "C" fn(VkDevice, VkPipeline, *const c_void);
pub type PfnVkCreateDescriptorPool = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorPoolCreateInfo,
    *const c_void,
    *mut VkDescriptorPool,
) -> VkResult;
pub type PfnVkDestroyDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, *const c_void);
pub type PfnVkResetDescriptorPool =
    unsafe extern "C" fn(VkDevice, VkDescriptorPool, VkFlags) -> VkResult;
pub type PfnVkAllocateDescriptorSets = unsafe extern "C" fn(
    VkDevice,
    *const VkDescriptorSetAllocateInfo,
    *mut VkDescriptorSet,
) -> VkResult;
pub type PfnVkUpdateDescriptorSets =
    unsafe extern "C" fn(VkDevice, u32, *const VkWriteDescriptorSet, u32, *const c_void);

// Optional extension device functions
pub type PfnVkCmdPushDescriptorSetKHR = unsafe extern "C" fn(
    VkCommandBuffer,
    u32,
    VkPipelineLayout,
    u32,
    u32,
    *const VkWriteDescriptorSet,
);
pub type PfnVkGetMemoryFdPropertiesKHR =
    unsafe extern "C" fn(VkDevice, VkFlags, c_int, *mut VkMemoryFdPropertiesKHR) -> VkResult;
pub type PfnVkGetMemoryHostPointerPropertiesEXT = unsafe extern "C" fn(
    VkDevice,
    VkFlags,
    *const c_void,
    *mut VkMemoryHostPointerPropertiesEXT,
) -> VkResult;
pub type PfnVkImportSemaphoreFdKHR =
    unsafe extern "C" fn(VkDevice, *const VkImportSemaphoreFdInfoKHR) -> VkResult;
pub type PfnVkGetSemaphoreFdKHR =
    unsafe extern "C" fn(VkDevice, *const VkSemaphoreGetFdInfoKHR, *mut c_int) -> VkResult;

// =============================================================================
// 5. Dynamic Loader (`VkEntryTable`), `VkInstanceTable`, and `VkDeviceTable`
// =============================================================================

/// Platform candidate shared-library names for dynamic Vulkan ICD loader discovery.
fn vulkan_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &["libvulkan.so.1", "libvulkan.so"]
    }
    #[cfg(target_os = "windows")]
    {
        &["vulkan-1.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "libMoltenVK.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        &["libvulkan.so.1", "libvulkan.so"]
    }
}

unsafe fn load_instance_proc<T>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &str,
) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{}'", name))?;
    let raw = get_proc(instance, cname.as_ptr())
        .ok_or_else(|| format!("vkGetInstanceProcAddr failed to resolve '{}'", name))?;
    Ok(std::mem::transmute_copy(&raw))
}

unsafe fn load_instance_proc_opt<T>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &str,
) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let raw = get_proc(instance, cname.as_ptr())?;
    Some(std::mem::transmute_copy(&raw))
}

unsafe fn load_device_proc<T>(
    get_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &str,
) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{}'", name))?;
    let raw = get_proc(device, cname.as_ptr())
        .ok_or_else(|| format!("vkGetDeviceProcAddr failed to resolve '{}'", name))?;
    Ok(std::mem::transmute_copy(&raw))
}

unsafe fn load_device_proc_opt<T>(
    get_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &str,
) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let raw = get_proc(device, cname.as_ptr())?;
    Some(std::mem::transmute_copy(&raw))
}

/// Dynamically loaded Vulkan ICD loader (`libvulkan`) entry function table.
///
/// Exactness: Retains `_lib: Library` inside an `Arc` owned transitively by `VkInstanceTable` and
/// `VkDeviceTable`, ensuring the shared library stays mapped until every Vulkan object is destroyed.
///
/// Used by: `VkInstanceTable::create` and `VulkanBackend::new`.
/// Calls: `libloading::Library::new`, `vkGetInstanceProcAddr`.
pub struct VkEntryTable {
    _lib: Library,
    pub lib_path: String,
    pub get_instance_proc_addr: PfnVkGetInstanceProcAddr,
    pub enumerate_instance_version: Option<PfnVkEnumerateInstanceVersion>,
    pub enumerate_instance_extension_properties: PfnVkEnumerateInstanceExtensionProperties,
    pub create_instance: PfnVkCreateInstance,
}

unsafe impl Send for VkEntryTable {}
unsafe impl Sync for VkEntryTable {}

impl VkEntryTable {
    /// Dynamically open the system Vulkan loader library (`libvulkan.so.1` / `vulkan-1.dll` /
    /// `libMoltenVK.dylib`) and resolve entry-level dispatch functions.
    ///
    /// Returns a clean `Err` if no Vulkan loader or ICD is installed on the host.
    ///
    /// Used by: `VkInstanceTable::create`.
    /// Calls: `libloading::Library::new`, `vkGetInstanceProcAddr`.
    pub fn load() -> Result<Arc<Self>, String> {
        let mut last_err = String::new();
        let mut loaded: Option<(Library, String)> = None;

        if let Ok(env_path) = std::env::var("LSI4_VULKAN_LIB") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                match unsafe { Library::new(trimmed) } {
                    Ok(lib) => loaded = Some((lib, trimmed.to_string())),
                    Err(e) => last_err = format!("LSI4_VULKAN_LIB='{}': {}", trimmed, e),
                }
            }
        }

        if loaded.is_none() {
            #[allow(unused_mut)]
            let mut dyn_candidates: Vec<String> = vulkan_library_candidates()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            #[cfg(target_os = "macos")]
            if let Ok(sdk) = std::env::var("VULKAN_SDK") {
                let sdk = sdk.trim();
                if !sdk.is_empty() {
                    dyn_candidates.push(format!("{}/macOS/lib/libvulkan.1.dylib", sdk));
                    dyn_candidates.push(format!("{}/macOS/lib/libMoltenVK.dylib", sdk));
                    dyn_candidates.push(format!("{}/lib/libvulkan.1.dylib", sdk));
                    dyn_candidates.push(format!("{}/lib/libMoltenVK.dylib", sdk));
                }
            }
            for cand in &dyn_candidates {
                match unsafe { Library::new(cand) } {
                    Ok(lib) => {
                        loaded = Some((lib, cand.clone()));
                        break;
                    }
                    Err(e) => {
                        if !last_err.is_empty() {
                            last_err.push_str("; ");
                        }
                        last_err.push_str(&format!("{}: {}", cand, e));
                    }
                }
            }
        }

        let (lib, lib_path) = loaded
            .ok_or_else(|| format!("unable to load dynamic Vulkan loader ({})", last_err))?;

        let get_instance_proc_addr: PfnVkGetInstanceProcAddr = unsafe {
            *lib.get::<PfnVkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0")
                .map_err(|e| format!("{} missing vkGetInstanceProcAddr: {}", lib_path, e))?
        };

        let enumerate_instance_version = unsafe {
            load_instance_proc_opt(
                get_instance_proc_addr,
                ptr::null_mut(),
                "vkEnumerateInstanceVersion",
            )
        };
        let enumerate_instance_extension_properties = unsafe {
            load_instance_proc(
                get_instance_proc_addr,
                ptr::null_mut(),
                "vkEnumerateInstanceExtensionProperties",
            )?
        };
        let create_instance = unsafe {
            load_instance_proc(get_instance_proc_addr, ptr::null_mut(), "vkCreateInstance")?
        };

        Ok(Arc::new(Self {
            _lib: lib,
            lib_path,
            get_instance_proc_addr,
            enumerate_instance_version,
            enumerate_instance_extension_properties,
            create_instance,
        }))
    }

    /// Query the highest Vulkan instance API version supported by the loader (`1.0` if absent).
    pub fn instance_api_version(&self) -> u32 {
        if let Some(f) = self.enumerate_instance_version {
            let mut v = VK_API_VERSION_1_0;
            let rc = unsafe { f(&mut v) };
            if rc == VK_SUCCESS {
                return v;
            }
        }
        VK_API_VERSION_1_0
    }

    /// Enumerate all available Vulkan instance extension names.
    pub fn enumerate_instance_extensions(&self) -> Result<Vec<String>, String> {
        let mut count = 0u32;
        vk_check(
            unsafe {
                (self.enumerate_instance_extension_properties)(
                    ptr::null(),
                    &mut count,
                    ptr::null_mut(),
                )
            },
            "vkEnumerateInstanceExtensionProperties(count)",
        )?;
        let mut props = vec![VkExtensionProperties::default(); count as usize];
        if count > 0 {
            vk_check(
                unsafe {
                    (self.enumerate_instance_extension_properties)(
                        ptr::null(),
                        &mut count,
                        props.as_mut_ptr(),
                    )
                },
                "vkEnumerateInstanceExtensionProperties(list)",
            )?;
        }
        Ok(props.iter().map(VkExtensionProperties::name_str).collect())
    }
}

/// Owned Vulkan `VkInstance` and instance-level function dispatch table.
///
/// Exactness: Automatically destroys `VkInstance` on `Drop` only after all child `VkDeviceTable`
/// handles have been released via `Arc`.
///
/// Used by: `device_caps`, `VkDeviceTable`, and `VulkanBackend`.
/// Calls: `VkEntryTable` and `vkGetInstanceProcAddr`.
pub struct VkInstanceTable {
    pub entry: Arc<VkEntryTable>,
    pub instance: VkInstance,
    pub instance_version: u32,
    pub portability_enabled: bool,
    pub destroy_instance: PfnVkDestroyInstance,
    pub enumerate_physical_devices: PfnVkEnumeratePhysicalDevices,
    pub get_physical_device_properties: PfnVkGetPhysicalDeviceProperties,
    pub get_physical_device_properties2: PfnVkGetPhysicalDeviceProperties2,
    pub get_physical_device_features: PfnVkGetPhysicalDeviceFeatures,
    pub get_physical_device_features2: PfnVkGetPhysicalDeviceFeatures2,
    pub get_physical_device_memory_properties: PfnVkGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_memory_properties2: PfnVkGetPhysicalDeviceMemoryProperties2,
    pub get_physical_device_queue_family_properties: PfnVkGetPhysicalDeviceQueueFamilyProperties,
    pub enumerate_device_extension_properties: PfnVkEnumerateDeviceExtensionProperties,
    pub get_physical_device_cooperative_matrix_properties_khr:
        Option<PfnVkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>,
    pub create_device: PfnVkCreateDevice,
    pub get_device_proc_addr: PfnVkGetDeviceProcAddr,
}

unsafe impl Send for VkInstanceTable {}
unsafe impl Sync for VkInstanceTable {}

impl VkInstanceTable {
    /// Create a Vulkan `1.3` compute `VkInstance`, auto-enabling `VK_KHR_portability_enumeration`
    /// when advertised by the host loader (required for macOS / MoltenVK portability ICDs).
    ///
    /// Used by: `VulkanBackend::new`.
    /// Calls: `VkEntryTable::load`, `vkCreateInstance`, `vkGetInstanceProcAddr`.
    pub fn create() -> Result<Arc<Self>, String> {
        let entry = VkEntryTable::load()?;
        let instance_version = entry.instance_api_version();
        if instance_version < VK_API_VERSION_1_3 {
            return Err(format!(
                "Vulkan loader version {}.{}.{} is below required Vulkan 1.3.0",
                vk_api_version_major(instance_version),
                vk_api_version_minor(instance_version),
                vk_api_version_patch(instance_version)
            ));
        }

        let avail_exts = entry.enumerate_instance_extensions()?;
        let has_portability = avail_exts
            .iter()
            .any(|e| e == EXT_KHR_PORTABILITY_ENUMERATION);

        let mut ext_cstrings: Vec<CString> = Vec::new();
        let mut flags: VkFlags = 0;
        if has_portability {
            ext_cstrings.push(CString::new(EXT_KHR_PORTABILITY_ENUMERATION).unwrap());
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        let ext_ptrs: Vec<*const c_char> = ext_cstrings.iter().map(|s| s.as_ptr()).collect();

        let app_name = CString::new("bitlock").unwrap();
        let engine_name = CString::new("bitlock-vulkan-1.3").unwrap();
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: vk_make_api_version(0, 0, 3, 0),
            p_engine_name: engine_name.as_ptr(),
            engine_version: vk_make_api_version(0, 0, 3, 0),
            api_version: VK_API_VERSION_1_3,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: ext_ptrs.len() as u32,
            pp_enabled_extension_names: if ext_ptrs.is_empty() {
                ptr::null()
            } else {
                ext_ptrs.as_ptr()
            },
        };

        let mut instance: VkInstance = ptr::null_mut();
        vk_check(
            unsafe { (entry.create_instance)(&create_info, ptr::null(), &mut instance) },
            "vkCreateInstance(1.3)",
        )?;
        if instance.is_null() {
            return Err("vkCreateInstance succeeded but returned null VkInstance".to_string());
        }

        let gipa = entry.get_instance_proc_addr;
        let destroy_instance: PfnVkDestroyInstance =
            unsafe { load_instance_proc(gipa, instance, "vkDestroyInstance")? };

        let init_table = || -> Result<Self, String> {
            unsafe {
                Ok(Self {
                    entry: Arc::clone(&entry),
                    instance,
                    instance_version,
                    portability_enabled: has_portability,
                    destroy_instance,
                    enumerate_physical_devices: load_instance_proc(
                        gipa,
                        instance,
                        "vkEnumeratePhysicalDevices",
                    )?,
                    get_physical_device_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceProperties",
                    )?,
                    get_physical_device_properties2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceProperties2",
                    )?,
                    get_physical_device_features: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceFeatures",
                    )?,
                    get_physical_device_features2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceFeatures2",
                    )?,
                    get_physical_device_memory_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceMemoryProperties",
                    )?,
                    get_physical_device_memory_properties2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceMemoryProperties2",
                    )?,
                    get_physical_device_queue_family_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceQueueFamilyProperties",
                    )?,
                    enumerate_device_extension_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkEnumerateDeviceExtensionProperties",
                    )?,
                    get_physical_device_cooperative_matrix_properties_khr: load_instance_proc_opt(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
                    ),
                    create_device: load_instance_proc(gipa, instance, "vkCreateDevice")?,
                    get_device_proc_addr: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetDeviceProcAddr",
                    )?,
                })
            }
        };

        match init_table() {
            Ok(tbl) => Ok(Arc::new(tbl)),
            Err(e) => {
                unsafe { (destroy_instance)(instance, ptr::null()) };
                Err(e)
            }
        }
    }
}

impl Drop for VkInstanceTable {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            unsafe {
                (self.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

/// Owned logical `VkDevice` and device-level Vulkan `1.3+` function dispatch table.
///
/// Exactness: Calls `vkDeviceWaitIdle` before `vkDestroyDevice` on `Drop`, and retains an `Arc`
/// to `VkInstanceTable` so the instance and loader library outlive every device handle.
///
/// Used by: `device_caps`, `allocator`, `pipeline_cache`, `command_graph`, and `launchers`.
/// Calls: `vkGetDeviceProcAddr`.
pub struct VkDeviceTable {
    pub instance: Arc<VkInstanceTable>,
    pub device: VkDevice,
    pub destroy_device: PfnVkDestroyDevice,
    pub get_device_queue: PfnVkGetDeviceQueue,
    pub device_wait_idle: PfnVkDeviceWaitIdle,
    pub queue_wait_idle: PfnVkQueueWaitIdle,
    pub queue_submit2: PfnVkQueueSubmit2,
    pub create_buffer: PfnVkCreateBuffer,
    pub destroy_buffer: PfnVkDestroyBuffer,
    pub get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements,
    pub allocate_memory: PfnVkAllocateMemory,
    pub free_memory: PfnVkFreeMemory,
    pub bind_buffer_memory: PfnVkBindBufferMemory,
    pub map_memory: PfnVkMapMemory,
    pub unmap_memory: PfnVkUnmapMemory,
    pub flush_mapped_memory_ranges: PfnVkFlushMappedMemoryRanges,
    pub invalidate_mapped_memory_ranges: PfnVkInvalidateMappedMemoryRanges,
    pub get_buffer_device_address: Option<PfnVkGetBufferDeviceAddress>,
    pub create_command_pool: PfnVkCreateCommandPool,
    pub destroy_command_pool: PfnVkDestroyCommandPool,
    pub reset_command_pool: PfnVkResetCommandPool,
    pub allocate_command_buffers: PfnVkAllocateCommandBuffers,
    pub free_command_buffers: PfnVkFreeCommandBuffers,
    pub begin_command_buffer: PfnVkBeginCommandBuffer,
    pub end_command_buffer: PfnVkEndCommandBuffer,
    pub reset_command_buffer: PfnVkResetCommandBuffer,
    pub cmd_copy_buffer: PfnVkCmdCopyBuffer,
    pub cmd_fill_buffer: PfnVkCmdFillBuffer,
    pub cmd_pipeline_barrier2: PfnVkCmdPipelineBarrier2,
    pub cmd_bind_pipeline: PfnVkCmdBindPipeline,
    pub cmd_bind_descriptor_sets: PfnVkCmdBindDescriptorSets,
    pub cmd_push_constants: PfnVkCmdPushConstants,
    pub cmd_dispatch: PfnVkCmdDispatch,
    pub cmd_dispatch_indirect: PfnVkCmdDispatchIndirect,
    pub cmd_reset_query_pool: PfnVkCmdResetQueryPool,
    pub cmd_write_timestamp2: PfnVkCmdWriteTimestamp2,
    pub create_fence: PfnVkCreateFence,
    pub destroy_fence: PfnVkDestroyFence,
    pub wait_for_fences: PfnVkWaitForFences,
    pub reset_fences: PfnVkResetFences,
    pub create_semaphore: PfnVkCreateSemaphore,
    pub destroy_semaphore: PfnVkDestroySemaphore,
    pub get_semaphore_counter_value: PfnVkGetSemaphoreCounterValue,
    pub wait_semaphores: PfnVkWaitSemaphores,
    pub signal_semaphore: PfnVkSignalSemaphore,
    pub create_query_pool: PfnVkCreateQueryPool,
    pub destroy_query_pool: PfnVkDestroyQueryPool,
    pub get_query_pool_results: PfnVkGetQueryPoolResults,
    pub create_shader_module: PfnVkCreateShaderModule,
    pub destroy_shader_module: PfnVkDestroyShaderModule,
    pub create_pipeline_cache: PfnVkCreatePipelineCache,
    pub destroy_pipeline_cache: PfnVkDestroyPipelineCache,
    pub get_pipeline_cache_data: PfnVkGetPipelineCacheData,
    pub create_descriptor_set_layout: PfnVkCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: PfnVkDestroyDescriptorSetLayout,
    pub create_pipeline_layout: PfnVkCreatePipelineLayout,
    pub destroy_pipeline_layout: PfnVkDestroyPipelineLayout,
    pub create_compute_pipelines: PfnVkCreateComputePipelines,
    pub destroy_pipeline: PfnVkDestroyPipeline,
    pub create_descriptor_pool: PfnVkCreateDescriptorPool,
    pub destroy_descriptor_pool: PfnVkDestroyDescriptorPool,
    pub reset_descriptor_pool: PfnVkResetDescriptorPool,
    pub allocate_descriptor_sets: PfnVkAllocateDescriptorSets,
    pub update_descriptor_sets: PfnVkUpdateDescriptorSets,
    pub cmd_push_descriptor_set_khr: Option<PfnVkCmdPushDescriptorSetKHR>,
    pub get_memory_fd_properties_khr: Option<PfnVkGetMemoryFdPropertiesKHR>,
    pub get_memory_host_pointer_properties_ext: Option<PfnVkGetMemoryHostPointerPropertiesEXT>,
    pub import_semaphore_fd_khr: Option<PfnVkImportSemaphoreFdKHR>,
    pub get_semaphore_fd_khr: Option<PfnVkGetSemaphoreFdKHR>,
}

unsafe impl Send for VkDeviceTable {}
unsafe impl Sync for VkDeviceTable {}

impl VkDeviceTable {
    /// Load all required Vulkan `1.3` and optional KHR/EXT device dispatch pointers for `device`.
    ///
    /// Used by: `device_caps::create_logical_device`.
    /// Calls: `vkGetDeviceProcAddr`.
    pub fn load(instance: Arc<VkInstanceTable>, device: VkDevice) -> Result<Arc<Self>, String> {
        let gdpa = instance.get_device_proc_addr;
        let destroy_device: PfnVkDestroyDevice =
            unsafe { load_device_proc(gdpa, device, "vkDestroyDevice")? };

        let build = || -> Result<Self, String> {
            unsafe {
                let get_buffer_device_address =
                    load_device_proc_opt(gdpa, device, "vkGetBufferDeviceAddress")
                        .or_else(|| load_device_proc_opt(gdpa, device, "vkGetBufferDeviceAddressKHR"));
                Ok(Self {
                    instance: Arc::clone(&instance),
                    device,
                    destroy_device,
                    get_device_queue: load_device_proc(gdpa, device, "vkGetDeviceQueue")?,
                    device_wait_idle: load_device_proc(gdpa, device, "vkDeviceWaitIdle")?,
                    queue_wait_idle: load_device_proc(gdpa, device, "vkQueueWaitIdle")?,
                    queue_submit2: load_device_proc(gdpa, device, "vkQueueSubmit2")?,
                    create_buffer: load_device_proc(gdpa, device, "vkCreateBuffer")?,
                    destroy_buffer: load_device_proc(gdpa, device, "vkDestroyBuffer")?,
                    get_buffer_memory_requirements: load_device_proc(
                        gdpa,
                        device,
                        "vkGetBufferMemoryRequirements",
                    )?,
                    allocate_memory: load_device_proc(gdpa, device, "vkAllocateMemory")?,
                    free_memory: load_device_proc(gdpa, device, "vkFreeMemory")?,
                    bind_buffer_memory: load_device_proc(gdpa, device, "vkBindBufferMemory")?,
                    map_memory: load_device_proc(gdpa, device, "vkMapMemory")?,
                    unmap_memory: load_device_proc(gdpa, device, "vkUnmapMemory")?,
                    flush_mapped_memory_ranges: load_device_proc(
                        gdpa,
                        device,
                        "vkFlushMappedMemoryRanges",
                    )?,
                    invalidate_mapped_memory_ranges: load_device_proc(
                        gdpa,
                        device,
                        "vkInvalidateMappedMemoryRanges",
                    )?,
                    get_buffer_device_address,
                    create_command_pool: load_device_proc(gdpa, device, "vkCreateCommandPool")?,
                    destroy_command_pool: load_device_proc(gdpa, device, "vkDestroyCommandPool")?,
                    reset_command_pool: load_device_proc(gdpa, device, "vkResetCommandPool")?,
                    allocate_command_buffers: load_device_proc(
                        gdpa,
                        device,
                        "vkAllocateCommandBuffers",
                    )?,
                    free_command_buffers: load_device_proc(gdpa, device, "vkFreeCommandBuffers")?,
                    begin_command_buffer: load_device_proc(gdpa, device, "vkBeginCommandBuffer")?,
                    end_command_buffer: load_device_proc(gdpa, device, "vkEndCommandBuffer")?,
                    reset_command_buffer: load_device_proc(gdpa, device, "vkResetCommandBuffer")?,
                    cmd_copy_buffer: load_device_proc(gdpa, device, "vkCmdCopyBuffer")?,
                    cmd_fill_buffer: load_device_proc(gdpa, device, "vkCmdFillBuffer")?,
                    cmd_pipeline_barrier2: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdPipelineBarrier2",
                    )?,
                    cmd_bind_pipeline: load_device_proc(gdpa, device, "vkCmdBindPipeline")?,
                    cmd_bind_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdBindDescriptorSets",
                    )?,
                    cmd_push_constants: load_device_proc(gdpa, device, "vkCmdPushConstants")?,
                    cmd_dispatch: load_device_proc(gdpa, device, "vkCmdDispatch")?,
                    cmd_dispatch_indirect: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdDispatchIndirect",
                    )?,
                    cmd_reset_query_pool: load_device_proc(gdpa, device, "vkCmdResetQueryPool")?,
                    cmd_write_timestamp2: load_device_proc(gdpa, device, "vkCmdWriteTimestamp2")?,
                    create_fence: load_device_proc(gdpa, device, "vkCreateFence")?,
                    destroy_fence: load_device_proc(gdpa, device, "vkDestroyFence")?,
                    wait_for_fences: load_device_proc(gdpa, device, "vkWaitForFences")?,
                    reset_fences: load_device_proc(gdpa, device, "vkResetFences")?,
                    create_semaphore: load_device_proc(gdpa, device, "vkCreateSemaphore")?,
                    destroy_semaphore: load_device_proc(gdpa, device, "vkDestroySemaphore")?,
                    get_semaphore_counter_value: load_device_proc(
                        gdpa,
                        device,
                        "vkGetSemaphoreCounterValue",
                    )?,
                    wait_semaphores: load_device_proc(gdpa, device, "vkWaitSemaphores")?,
                    signal_semaphore: load_device_proc(gdpa, device, "vkSignalSemaphore")?,
                    create_query_pool: load_device_proc(gdpa, device, "vkCreateQueryPool")?,
                    destroy_query_pool: load_device_proc(gdpa, device, "vkDestroyQueryPool")?,
                    get_query_pool_results: load_device_proc(
                        gdpa,
                        device,
                        "vkGetQueryPoolResults",
                    )?,
                    create_shader_module: load_device_proc(gdpa, device, "vkCreateShaderModule")?,
                    destroy_shader_module: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyShaderModule",
                    )?,
                    create_pipeline_cache: load_device_proc(
                        gdpa,
                        device,
                        "vkCreatePipelineCache",
                    )?,
                    destroy_pipeline_cache: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyPipelineCache",
                    )?,
                    get_pipeline_cache_data: load_device_proc(
                        gdpa,
                        device,
                        "vkGetPipelineCacheData",
                    )?,
                    create_descriptor_set_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateDescriptorSetLayout",
                    )?,
                    destroy_descriptor_set_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyDescriptorSetLayout",
                    )?,
                    create_pipeline_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkCreatePipelineLayout",
                    )?,
                    destroy_pipeline_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyPipelineLayout",
                    )?,
                    create_compute_pipelines: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateComputePipelines",
                    )?,
                    destroy_pipeline: load_device_proc(gdpa, device, "vkDestroyPipeline")?,
                    create_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateDescriptorPool",
                    )?,
                    destroy_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyDescriptorPool",
                    )?,
                    reset_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkResetDescriptorPool",
                    )?,
                    allocate_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkAllocateDescriptorSets",
                    )?,
                    update_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkUpdateDescriptorSets",
                    )?,
                    cmd_push_descriptor_set_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkCmdPushDescriptorSetKHR",
                    ),
                    get_memory_fd_properties_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetMemoryFdPropertiesKHR",
                    ),
                    get_memory_host_pointer_properties_ext: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetMemoryHostPointerPropertiesEXT",
                    ),
                    import_semaphore_fd_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkImportSemaphoreFdKHR",
                    ),
                    get_semaphore_fd_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetSemaphoreFdKHR",
                    ),
                })
            }
        };

        match build() {
            Ok(tbl) => Ok(Arc::new(tbl)),
            Err(e) => {
                unsafe { (destroy_device)(device, ptr::null()) };
                Err(e)
            }
        }
    }
}

impl Drop for VkDeviceTable {
    fn drop(&mut self) {
        if !self.device.is_null() {
            unsafe {
                let _ = (self.device_wait_idle)(self.device);
                (self.destroy_device)(self.device, ptr::null());
            }
        }
    }
}
