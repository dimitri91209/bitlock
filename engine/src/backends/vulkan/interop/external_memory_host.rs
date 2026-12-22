// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unwired zero-copy host-pointer import via `VK_EXT_external_memory_host` (`A14-002`).
//!
//! Kept compiled inside `backends::vulkan::interop` so `cargo check` keeps it in sync with
//! `VulkanMappedHostBuffer` and `VulkanSlabAllocator` without cluttering `allocator.rs`.

use crate::backends::vulkan::allocator::{
    MappedHostBacking, VulkanMappedHostBuffer, VulkanSlabAllocator,
};
use crate::backends::vulkan::loader::*;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

impl VulkanMappedHostBuffer {
    /// Attempt zero-copy import of an already-pinned host allocation via `VK_EXT_external_memory_host`.
    ///
    /// Safety: Caller must guarantee `host_ptr..host_ptr+byte_len` remains valid and immutable for
    /// the entire lifetime of the returned `VulkanMappedHostBuffer`. Returns `Err` if the pointer or
    /// size does not meet `min_imported_host_pointer_alignment` or the extension is unavailable.
    pub unsafe fn import_host_pointer_zero_copy(
        allocator: &VulkanSlabAllocator,
        host_ptr: *mut c_void,
        byte_len: usize,
    ) -> Result<Self, String> {
        let caps = allocator.caps();
        let align = caps.min_imported_host_pointer_alignment;
        if !caps.external_memory_host || align == 0 {
            return Err("VK_EXT_external_memory_host not supported on this device".to_string());
        }
        let get_props = allocator
            .device()
            .get_memory_host_pointer_properties_ext
            .ok_or_else(|| "missing vkGetMemoryHostPointerPropertiesEXT".to_string())?;
        let addr = host_ptr as usize as u64;
        if addr == 0 || byte_len == 0 || (addr % align) != 0 || ((byte_len as u64) % align) != 0 {
            return Err(format!(
                "host pointer 0x{:x} (len {}) not aligned to minImportedHostPointerAlignment {}",
                addr, byte_len, align
            ));
        }

        let dev = allocator.device();
        let mut ext_buf_info = VkExternalMemoryBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
        };
        let mut usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
        if allocator.uses_bda() {
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: (&mut ext_buf_info as *mut _) as *const c_void,
            flags: 0,
            size: byte_len as u64,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        vk_check(
            (dev.create_buffer)(dev.device, &buf_info, ptr::null(), &mut buffer),
            "vkCreateBuffer(external_host)",
        )?;

        let mut reqs = VkMemoryRequirements::default();
        (dev.get_buffer_memory_requirements)(dev.device, buffer, &mut reqs);

        let mut host_props = VkMemoryHostPointerPropertiesEXT {
            s_type: VK_STRUCTURE_TYPE_MEMORY_HOST_POINTER_PROPERTIES_EXT,
            p_next: ptr::null_mut(),
            memory_type_bits: 0,
        };
        if let Err(e) = vk_check(
            get_props(
                dev.device,
                VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
                host_ptr as *const c_void,
                &mut host_props,
            ),
            "vkGetMemoryHostPointerPropertiesEXT",
        ) {
            (dev.destroy_buffer)(dev.device, buffer, ptr::null());
            return Err(e);
        }

        let type_bits = reqs.memory_type_bits & host_props.memory_type_bits;
        let mem_type = caps
            .memory_types
            .find_memory_type(
                type_bits,
                VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT,
                VK_MEMORY_PROPERTY_HOST_CACHED_BIT,
            )
            .or_else(|| caps.memory_types.find_memory_type(type_bits, 0, 0))
            .ok_or_else(|| {
                (dev.destroy_buffer)(dev.device, buffer, ptr::null());
                format!(
                    "no compatible memory type for imported host pointer (bits=0x{:x})",
                    type_bits
                )
            })?;

        let mut import_info = VkImportMemoryHostPointerInfoEXT {
            s_type: VK_STRUCTURE_TYPE_IMPORT_MEMORY_HOST_POINTER_INFO_EXT,
            p_next: ptr::null(),
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_HOST_ALLOCATION_BIT_EXT,
            p_host_pointer: host_ptr,
        };
        let mut alloc_flags = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: (&mut import_info as *mut _) as *const c_void,
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let pnext = if allocator.uses_bda() {
            (&mut alloc_flags as *mut _) as *const c_void
        } else {
            (&mut import_info as *mut _) as *const c_void
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: pnext,
            allocation_size: byte_len as u64,
            memory_type_index: mem_type,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        if let Err(e) = vk_check(
            (dev.allocate_memory)(dev.device, &alloc_info, ptr::null(), &mut memory),
            "vkAllocateMemory(external_host)",
        ) {
            (dev.destroy_buffer)(dev.device, buffer, ptr::null());
            return Err(e);
        }
        if let Err(e) = vk_check(
            (dev.bind_buffer_memory)(dev.device, buffer, memory, 0),
            "vkBindBufferMemory(external_host)",
        ) {
            (dev.destroy_buffer)(dev.device, buffer, ptr::null());
            (dev.free_memory)(dev.device, memory, ptr::null());
            return Err(e);
        }

        let device_address = allocator.resolve_device_address(buffer);
        Ok(Self {
            backing: MappedHostBacking::ImportedHostPtr {
                device: Arc::clone(dev),
                buffer,
                memory,
                device_address,
                host_ptr: host_ptr as *const u8,
                padded_bytes: byte_len,
            },
            logical_bytes: byte_len,
        })
    }
}
