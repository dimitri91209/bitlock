// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Typed `unsafe extern "C"` Vulkan `1.3+` entry, instance, and device function pointer signatures
//! (`engine/src/backends/vulkan/loader/function_pointers.rs`).
//!
//! Used by: `dispatch_tables`, `crate::backends::vulkan::mod`, and `crate::next_gen_runtime`.
//! Calls: `super::{device_capability_structs, handles_and_results, resource_and_command_structs}`.

#![allow(dead_code)]

use super::device_capability_structs::*;
use super::handles_and_results::*;
use super::resource_and_command_structs::*;
use std::ffi::{c_char, c_int, c_void};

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

