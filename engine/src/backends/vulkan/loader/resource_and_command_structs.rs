// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `#[repr(C)]` Vulkan C-ABI structures for logical device creation, buffers, memory
//! allocation/import, shaders, compute pipelines, descriptors, command buffers, synchronization2
//! barriers, timeline/external semaphores, fences, and query pools
//! (`engine/src/backends/vulkan/loader/resource_and_command_structs.rs`).
//!
//! Used by: `function_pointers`, `dispatch_tables`, `device_caps`, `allocator`, `pipeline_cache`,
//! `command_graph`, and `crate::next_gen_runtime`.
//! Calls: `super::{device_capability_structs, handles_and_results}`.

#![allow(dead_code)]

use super::device_capability_structs::VkPhysicalDeviceFeatures;
use super::handles_and_results::*;
use std::ffi::{c_char, c_int, c_void};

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

