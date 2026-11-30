// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Vendor-neutral Vulkan `1.3+` / SPIR-V `1.6` compute execution backend
//! (`engine/src/backends/vulkan/`).
//!
//! Submodules are arranged in strict chronological lifecycle order mirroring `engine/src/backends/hip/`:
//! 1. `loader`: Dynamic `libloading` loader (`libvulkan.so.1` / `vulkan-1.dll` / `libMoltenVK.dylib`),
//!    exact Vulkan `1.3+` C-ABI structures, and `VkInstanceTable` / `VkDeviceTable` dispatch tables.
//! 2. `device_caps`: Physical device scoring, core `1.3` + KHR/EXT capability/extension probing,
//!    `VK_KHR_cooperative_matrix` shape enumeration, deterministic 3-tier `VulkanExecProfile`, and
//!    `VK_EXT_memory_budget` `mem_info()`.
//! 3. `allocator`: Bounded `VkDeviceMemory` slab/sub-allocator (`VulkanDeviceBuffer`), persistent
//!    `HOST_VISIBLE | HOST_COHERENT` `VulkanMappedHostBuffer` for `LPB7` `Plane-B`, zero-copy
//!    DMA-BUF foreign GPU interop (`PtrLocation::HipDevice`), `VulkanStreamWorkspace`, and
//!    persistent weight handles.
//! 4. `pipeline_cache`: SPIR-V `1.6` `.spv` loader, specialization constant binder, subgroup-size
//!    control, persistent `VkPipelineCache`, and push-descriptor / descriptor-ring management.
//! 5. `command_graph`: Reusable `VkCommandBuffer` graph recorder (`vkCmdPipelineBarrier2`),
//!    `VK_KHR_timeline_semaphore`, external semaphore fd interop, and `VkQueryPool` hardware timing.
//! 6. `launchers`: Thin `VulkanBackend` host facade and `GpuVerifyBackend` trait adapter.
//!
//! Used by: `crate::backends`, `crate::runtime`, `crate::verification`, and `crate::gpu_vulkan`.
//! Calls: Re-exports canonical items from the 6 submodules and `crate::backends::traits`.

pub mod loader;
pub mod device_caps;
pub mod allocator;
pub mod pipeline_cache;
pub mod command_graph;
pub mod launchers;

pub use crate::backends::traits::{
    BackboneBufSlice, GpuBackboneBackend, GpuLaunchTiming, GpuVerifyBackend, GpuWeightHandle,
};
pub use allocator::{
    VulkanActCacheState, VulkanBuffer, VulkanDeviceBuffer, VulkanForeignBufferCache,
    VulkanImportedDmabuf, VulkanMappedHostBuffer, VulkanNativeBf16Weights, VulkanNvfp4Weights,
    VulkanSlabAllocator, VulkanStreamWorkspace, VulkanTcasFullBf16Weights,
    VulkanTcasPlaneAWeights, VULKAN_BUFFER_ALIGN,
};
pub use command_graph::{
    HipExtSemSubmitOutcome, VulkanCapturedHostNode, VulkanCommandGraph, VulkanCommandGraphRing,
    VulkanCommandGraphSlot, VulkanExternalSemaphore, VulkanHipSemaphoreRing,
    VulkanTimelineSemaphore, VulkanTimestampQueryPool,
};
pub use device_caps::{
    CoopMatShape, VulkanDeviceCaps, VulkanExecProfile, VulkanMemoryTypes, VulkanProfileOverrides,
    VulkanStorageProfile, VulkanTier, VULKAN_STORAGE_FLAG_16BIT, VULKAN_STORAGE_FLAG_8BIT,
    VULKAN_STORAGE_FLAG_BDA, VULKAN_STORAGE_FLAG_BFLOAT16, VULKAN_STORAGE_FLAG_FLOAT16,
    VULKAN_STORAGE_FLAG_INT64,
};
pub use launchers::{
    select_vulkan_policy_a_tiers, VulkanBackend, VulkanLaunchTiming, VulkanMoeExpertEntry,
    VulkanMoeFamily, VulkanMoeProjDesc, VulkanMoeSlabBuilder, VulkanSwizzledPlaneDispatch,
    VK_MOE_AUX_BIAS, VK_MOE_AUX_CSR, VK_MOE_AUX_G_IDX, VK_MOE_AUX_PASSTHROUGH, VK_MOE_AUX_QZEROS,
    VK_MOE_AUX_SCALE, VK_MOE_AUX_STRICT, VK_MOE_AUX_TILE_DIR, VK_MOE_DOWN_DIRECT_WRITE_Y,
    VK_MOE_DOWN_HAS_DOWN_SCALE, VK_MOE_DOWN_INDEX_BY_TOK, VK_MOE_DOWN_OUT_F32_DIRECT,
    VK_MOE_DTYPE_TORCH_N1, VK_MOE_DTYPE_TORCH_STAGE_RNE, VK_MOE_EXPERT_WORDS,
    VK_MOE_PROJ_FLAG_ACTIVE, VK_MOE_PROJ_FLAG_GPTQ_K_MAJOR, VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU,
    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH, VK_MOE_PROJ_WORDS, VK_MOE_W_BIAS_LO, VK_MOE_W_CSR_CK_LO,
    VK_MOE_W_CSR_CV_LO, VK_MOE_W_CSR_RO_LO, VK_MOE_W_DTYPES_PK, VK_MOE_W_GROUP_SIZE_PK,
    VK_MOE_W_G_IDX_LO, VK_MOE_W_K_COLS, VK_MOE_W_MC_PLAN_LO, VK_MOE_W_M_TOTAL_ROWS,
    VK_MOE_W_PLANES_BYTES, VK_MOE_W_PLANES_LO, VK_MOE_W_PROJ_FLAGS, VK_MOE_W_PS_EXP_FLAGS,
    VK_MOE_W_PS_SIG32, VK_MOE_W_QZEROS_LO, VK_MOE_W_ROW_OFFSET, VK_MOE_W_S2_BITS,
    VK_MOE_W_SCALE_CFG, VK_MOE_W_SCALE_COLS, VK_MOE_W_SCALE_LO, VK_MOE_W_TILE_DIR_LO,
};
pub use pipeline_cache::{
    VulkanComputePipeline, VulkanDescriptorRing, VulkanPipelineCache, VulkanPipelineKey,
    VulkanSpecConstants, SPEC_ID_CM_K, SPEC_ID_CM_M, SPEC_ID_CM_N, SPEC_ID_LOCAL_SIZE_X,
    SPEC_ID_STORAGE_FLAGS, SPEC_ID_SUBGROUP_SIZE, SPIRV_MAGIC_WORD,
    VULKAN_MAX_PORTABLE_PUSH_CONSTANTS,
};
