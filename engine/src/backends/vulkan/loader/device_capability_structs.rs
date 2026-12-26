// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `#[repr(C)]` Vulkan C-ABI structures for instance creation, physical-device limits,
//! memory heaps, subgroup control, cooperative-matrix shapes, and KHR/EXT feature/property chains
//! (`engine/src/backends/vulkan/loader/device_capability_structs.rs`).
//!
//! Used by: `function_pointers`, `dispatch_tables`, `device_caps`, `allocator`, and `pipeline_cache`.
//! Calls: `super::{constants_and_flags, handles_and_results}`, `std::ffi::CStr`, `std::ptr`.

#![allow(dead_code)]

use super::constants_and_flags::*;
use super::handles_and_results::*;
use std::ffi::{c_char, c_void, CStr};
use std::ptr;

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

