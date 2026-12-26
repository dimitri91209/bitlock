// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Vendor-neutral Vulkan `1.3+` / SPIR-V `1.6` compute execution backend
//! (`engine/src/backends/vulkan/`).
//!
//! Submodules are arranged in strict chronological lifecycle order:
//! 1. `loader`: Dynamic `libloading` loader (`libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib`),
//!    exact Vulkan `1.3+` C-ABI structures, and `VkInstanceTable` / `VkDeviceTable` dispatch tables.
//! 2. `device_caps`: Physical device scoring, core `1.3` + KHR/EXT capability/extension probing,
//!    `VK_KHR_cooperative_matrix` shape enumeration, deterministic 3-tier `VulkanExecProfile`, and
//!    `VK_EXT_memory_budget` `query_mem_info()` / `probe_default_vram_bytes()`.
//! 3. `allocator`: Bounded `VkDeviceMemory` slab/sub-allocator (`VulkanDeviceBuffer`), persistent
//!    `HOST_VISIBLE | HOST_COHERENT` `VulkanMappedHostBuffer`, DMA-BUF foreign buffer import cache,
//!    and `VulkanStreamWorkspace`.
//! 4. `shader_manifest`: Process-wide live `gpu_vulkan/shader_manifest.json` `.spv` resolver.
//! 5. `pipeline_cache`: SPIR-V `1.6` `.spv` loader, `SpecId 0..5` specialization constant binder,
//!    subgroup-size control, persistent `VkPipelineCache`, and descriptor-ring management.
//! 6. `command_graph`: Reusable `VkCommandBuffer` graph recorder (`vkCmdPipelineBarrier2`),
//!    `VK_KHR_timeline_semaphore`, external semaphore fd interop, and `VkQueryPool` hardware timing.
//!
//! Used by: `crate::backends`, `crate::next_gen_runtime`, and `crate::cli`.
//! Calls: Re-exports canonical items from the 6 submodules.

pub mod loader;
pub mod device_caps;
pub mod allocator;
pub mod shader_manifest;
pub mod pipeline_cache;
pub mod command_graph;

pub use allocator::{
    VulkanActCacheState, VulkanBuffer, VulkanDeviceBuffer, VulkanForeignBufferCache,
    VulkanImportedDmabuf, VulkanMappedHostBuffer, VulkanSlabAllocator, VulkanStreamWorkspace,
    VULKAN_BUFFER_ALIGN,
};
pub use command_graph::{
    VulkanCommandGraph, VulkanCommandGraphRing, VulkanCommandGraphSlot, VulkanExternalSemaphore,
    VulkanTimelineSemaphore, VulkanTimestampQueryPool,
};
pub use device_caps::{
    CoopMatShape, VulkanCoopMatShape, VulkanDeviceCaps, VulkanExecProfile, VulkanMemoryTypes,
    VulkanProfileOverrides, VulkanStorageProfile, VulkanTier, VULKAN_STORAGE_FLAG_16BIT,
    VULKAN_STORAGE_FLAG_8BIT, VULKAN_STORAGE_FLAG_BDA, VULKAN_STORAGE_FLAG_BFLOAT16,
    VULKAN_STORAGE_FLAG_FLOAT16, VULKAN_STORAGE_FLAG_INT64,
};
pub use loader::{
    PfnVkCmdDispatchIndirect, VkDispatchIndirectCommand, VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
    VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
};
pub use pipeline_cache::{
    CachedComputePipeline, VulkanComputePipeline, VulkanDescriptorRing, VulkanPipelineCache,
    VulkanPipelineKey, VulkanSpecConstants, SPEC_ID_CM_K, SPEC_ID_CM_M, SPEC_ID_CM_N,
    SPEC_ID_LOCAL_SIZE_X, SPEC_ID_STORAGE_FLAGS, SPEC_ID_SUBGROUP_SIZE, SPIRV_MAGIC_WORD,
    VULKAN_MAX_PORTABLE_PUSH_CONSTANTS,
};
