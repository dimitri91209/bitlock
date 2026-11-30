// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Backward-compatible module shim for the vendor-neutral direct `libvulkan` Vulkan `1.3+` /
//! SPIR-V `1.6` compute backend (`engine/src/gpu_vulkan.rs`).
//!
//! All dynamic `libvulkan` FFI bindings, physical-device capability probing, slab/mapped-host
//! allocation, SPIR-V pipeline caching, reusable command-buffer graphs, and `GpuVerifyBackend`
//! implementations live in `crate::backends::vulkan` and `crate::backends::traits`.
//!
//! Used by: `crate::lib`, `crate::runtime_exec`, `crate::runtime`, and `engine/tests/`.
//! Calls: Re-exports canonical public items from `crate::backends::vulkan`.

pub use crate::backends::vulkan::{
    CoopMatShape, GpuLaunchTiming, GpuVerifyBackend, GpuWeightHandle, VulkanBackend, VulkanBuffer,
    VulkanCommandGraph, VulkanDeviceBuffer, VulkanDeviceCaps, VulkanExecProfile,
    VulkanLaunchTiming, VulkanMappedHostBuffer, VulkanNativeBf16Weights, VulkanNvfp4Weights,
    VulkanPipelineCache, VulkanSlabAllocator, VulkanStorageProfile, VulkanStreamWorkspace,
    VulkanTcasFullBf16Weights, VulkanTcasPlaneAWeights, VulkanTier, VulkanTimelineSemaphore,
    VulkanTimestampQueryPool,
};
