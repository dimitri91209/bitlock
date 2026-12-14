// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bounded Vulkan `VkDeviceMemory` slab/sub-allocator, persistent host-mapped `Plane-B` buffers,
//! zero-copy DMA-BUF foreign GPU interop (`PtrLocation::HipDevice` -> `VkBuffer`), reusable stream
//! workspaces, and persistent GPU weight handles (`engine/src/backends/vulkan/allocator.rs`).
//!
//! Stage 3 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: eliminates steady-state
//! `vkAllocateMemory` churn via `256`-byte-aligned `DEVICE_LOCAL` and `HOST_VISIBLE | HOST_COHERENT`
//! memory slabs, maps physical-tail `ExactFunnel` `Plane-B` remainders in host-coherent memory with zero
//! `VRAM` footprint and zero bulk Device-to-Host (`D2H`) downloads of `Plane-A`, imports foreign
//! AMD HIP/ROCm `torch.cuda` device buffers zero-copy through `libhsa-runtime64` DMA-BUF export
//! when `VK_EXT_external_memory_dma_buf` + `VK_KHR_external_memory_fd` are available, and provides
//! reusable scratchpad workspaces mirroring `engine/src/backends/hip/{device_buffer,stream_workspace}.rs`.
//!
//! Used by: `crate::backends::vulkan::{command_graph, launchers, mod}`, `crate::runtime`, and `crate::gpu_vulkan`.
//! Calls: `crate::backends::vulkan::{loader, device_caps}`, `crate::backends::traits::GpuWeightHandle`,
//! and lazy `libloading` resolution of `libhsa-runtime64.so.1` for DMA-BUF export.

#![allow(dead_code)]

use crate::backends::traits::GpuWeightHandle;
use crate::backends::vulkan::device_caps::VulkanDeviceCaps;
use crate::backends::vulkan::loader::*;
use libloading::Library;
use std::collections::HashMap;
use std::ffi::{c_int, c_void};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

/// Canonical byte alignment (`256 B`) for all Vulkan storage sub-allocations, matching
/// `LSI4_GPU_EXEC_META_ALIGN` and satisfying every Vulkan `1.3` `minStorageBufferOffsetAlignment`.
pub const VULKAN_BUFFER_ALIGN: u64 = 256;

/// Default slab chunk size (`64 MiB`) for sub-allocated persistent `DEVICE_LOCAL` buffers.
const DEFAULT_DEVICE_SLAB_BYTES: u64 = 64 * 1024 * 1024;

/// Default slab chunk size (`16 MiB`) for sub-allocated `HOST_VISIBLE | HOST_COHERENT` buffers.
const DEFAULT_HOST_SLAB_BYTES: u64 = 16 * 1024 * 1024;

/// Threshold (`32 MiB`) above which an allocation uses dedicated `VkDeviceMemory` instead of a slab.
const DEDICATED_ALLOC_THRESHOLD_BYTES: u64 = 32 * 1024 * 1024;

#[inline]
fn align_up_u64(val: u64, align: u64) -> u64 {
    let a = align.max(1);
    val.div_ceil(a) * a
}

// =============================================================================
// 1. Bounded `VkDeviceMemory` Slabs & `VulkanDeviceBuffer`
// =============================================================================

/// Owned `VkDeviceMemory` slab shared by one or more sub-allocated `VulkanDeviceBuffer`s.
pub(crate) struct VulkanMemorySlab {
    device: Arc<VkDeviceTable>,
    memory: VkDeviceMemory,
    size: u64,
    memory_type_index: u32,
    mapped_ptr: Option<*mut u8>,
    vram_counter: Option<Arc<AtomicU64>>,
}

unsafe impl Send for VulkanMemorySlab {}
unsafe impl Sync for VulkanMemorySlab {}

impl VulkanMemorySlab {
    fn allocate(
        device: &Arc<VkDeviceTable>,
        size: u64,
        memory_type_index: u32,
        enable_bda: bool,
        map_persistently: bool,
        dedicated_buffer: Option<VkBuffer>,
        vram_counter: Option<Arc<AtomicU64>>,
    ) -> Result<Arc<Self>, String> {
        let mut alloc_flags = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: ptr::null(),
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let mut dedicated = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: ptr::null(),
            image: VK_NULL_HANDLE,
            buffer: dedicated_buffer.unwrap_or(VK_NULL_HANDLE),
        };
        let mut pnext: *const c_void = ptr::null();
        if enable_bda {
            alloc_flags.p_next = pnext;
            pnext = (&alloc_flags as *const _) as *const c_void;
        }
        if dedicated_buffer.is_some() {
            dedicated.p_next = pnext;
            pnext = (&dedicated as *const _) as *const c_void;
        }

        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: pnext,
            allocation_size: size,
            memory_type_index,
        };
        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.allocate_memory)(device.device, &alloc_info, ptr::null(), &mut memory) },
            "vkAllocateMemory(slab)",
        )?;

        let mapped_ptr = if map_persistently {
            let mut raw_ptr: *mut c_void = ptr::null_mut();
            let rc = unsafe { (device.map_memory)(device.device, memory, 0, size, 0, &mut raw_ptr) };
            if rc != VK_SUCCESS || raw_ptr.is_null() {
                unsafe {
                    (device.free_memory)(device.device, memory, ptr::null());
                }
                return Err(format!(
                    "vkMapMemory({} B) failed with {} ({})",
                    size,
                    vk_result_name(rc),
                    rc
                ));
            }
            Some(raw_ptr as *mut u8)
        } else {
            None
        };

        if let Some(ref counter) = vram_counter {
            counter.fetch_add(size, Ordering::Relaxed);
        }

        Ok(Arc::new(Self {
            device: Arc::clone(device),
            memory,
            size,
            memory_type_index,
            mapped_ptr,
            vram_counter,
        }))
    }
}

impl Drop for VulkanMemorySlab {
    fn drop(&mut self) {
        if self.memory != VK_NULL_HANDLE {
            unsafe {
                if self.mapped_ptr.is_some() {
                    (self.device.unmap_memory)(self.device.device, self.memory);
                }
                (self.device.free_memory)(self.device.device, self.memory, ptr::null());
            }
            if let Some(ref counter) = self.vram_counter {
                counter.fetch_sub(self.size, Ordering::Relaxed);
            }
        }
    }
}

struct SlabPoolCursor {
    slab: Arc<VulkanMemorySlab>,
    next_offset: u64,
}

/// Bounded `VkDeviceMemory` slab and dedicated-buffer allocator enforcing optional VRAM ceilings.
///
/// Exactness: Sub-allocates `256`-byte aligned storage buffers from reusable `DEVICE_LOCAL` and
/// `HOST_VISIBLE | HOST_COHERENT` slabs to prevent steady-state `vkAllocateMemory` overhead while
/// cleanly bounding total allocated VRAM bytes.
///
/// Used by: `VulkanBackend`, `VulkanMappedHostBuffer`, and `VulkanStreamWorkspace`.
/// Calls: `vkCreateBuffer`, `vkGetBufferMemoryRequirements`, `vkAllocateMemory`, `vkBindBufferMemory`.
pub struct VulkanSlabAllocator {
    device: Arc<VkDeviceTable>,
    caps: VulkanDeviceCaps,
    use_bda: bool,
    vram_budget_bytes: AtomicU64,
    vram_allocated_bytes: Arc<AtomicU64>,
    storage_buffer_alloc_count: AtomicU64,
    device_slabs: Mutex<Vec<SlabPoolCursor>>,
    host_slabs: Mutex<Vec<SlabPoolCursor>>,
}

impl VulkanSlabAllocator {
    /// Construct a new bounded slab allocator for `device` and `caps`.
    pub fn new(
        device: Arc<VkDeviceTable>,
        caps: VulkanDeviceCaps,
        use_bda: bool,
        vram_budget_bytes: u64,
    ) -> Arc<Self> {
        Arc::new(Self {
            device,
            caps,
            use_bda,
            vram_budget_bytes: AtomicU64::new(vram_budget_bytes),
            vram_allocated_bytes: Arc::new(AtomicU64::new(0)),
            storage_buffer_alloc_count: AtomicU64::new(0),
            device_slabs: Mutex::new(Vec::new()),
            host_slabs: Mutex::new(Vec::new()),
        })
    }

    /// Update the soft VRAM allocation ceiling in bytes (`0` = unbounded).
    pub fn set_vram_budget_bytes(&self, budget: u64) {
        self.vram_budget_bytes.store(budget, Ordering::Relaxed);
    }

    /// Return total bytes currently backed by active `DEVICE_LOCAL` allocations from this allocator.
    pub fn vram_allocated_bytes(&self) -> u64 {
        self.vram_allocated_bytes.load(Ordering::Relaxed)
    }

    /// Return total `VkBuffer` objects created through this allocator (telemetry counter).
    pub fn storage_buffer_alloc_count(&self) -> u64 {
        self.storage_buffer_alloc_count.load(Ordering::Relaxed)
    }

    /// Access the underlying `VkDeviceTable`.
    pub fn device(&self) -> &Arc<VkDeviceTable> {
        &self.device
    }

    /// Access the probed `VulkanDeviceCaps`.
    pub fn caps(&self) -> &VulkanDeviceCaps {
        &self.caps
    }

    /// Whether `VK_KHR_buffer_device_address` is active for newly allocated buffers.
    pub fn uses_bda(&self) -> bool {
        self.use_bda
    }

    fn resolve_device_address(&self, buffer: VkBuffer) -> u64 {
        if !self.use_bda {
            return 0;
        }
        let Some(get_bda) = self.device.get_buffer_device_address else {
            return 0;
        };
        let info = VkBufferDeviceAddressInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO,
            p_next: ptr::null(),
            buffer,
        };
        unsafe { get_bda(self.device.device, &info) }
    }

    fn alloc_internal(
        &self,
        logical_bytes: usize,
        usage: VkFlags,
        host_visible: bool,
    ) -> Result<VulkanDeviceBuffer, String> {
        let padded_bytes = align_up_u64((logical_bytes as u64).max(4), 4);
        let mut eff_usage = usage
            | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if self.use_bda {
            eff_usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }

        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            size: padded_bytes,
            usage: eff_usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        vk_check(
            unsafe { (self.device.create_buffer)(self.device.device, &buf_info, ptr::null(), &mut buffer) },
            "vkCreateBuffer",
        )?;

        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            (self.device.get_buffer_memory_requirements)(self.device.device, buffer, &mut reqs);
        }

        let required_flags = if host_visible {
            VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
        } else {
            VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
        };
        let preferred_flags = if host_visible {
            VK_MEMORY_PROPERTY_HOST_CACHED_BIT
        } else {
            0
        };
        let mem_type_index = self
            .caps
            .memory_types
            .find_memory_type(reqs.memory_type_bits, required_flags, preferred_flags)
            .ok_or_else(|| {
                unsafe {
                    (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
                }
                format!(
                    "no compatible Vulkan memory type for bits=0x{:x}, host_visible={}",
                    reqs.memory_type_bits, host_visible
                )
            })?;

        let align = reqs
            .alignment
            .max(VULKAN_BUFFER_ALIGN)
            .max(self.caps.min_storage_buffer_offset_alignment.max(1));
        let alloc_size = align_up_u64(reqs.size, align);
        let budget = self.vram_budget_bytes.load(Ordering::Relaxed);
        let is_vram = !host_visible;

        let (slab, offset) = if alloc_size >= DEDICATED_ALLOC_THRESHOLD_BYTES {
            if is_vram && budget > 0 {
                let cur = self.vram_allocated_bytes.load(Ordering::Relaxed);
                if cur.saturating_add(alloc_size) > budget {
                    unsafe {
                        (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
                    }
                    return Err(format!(
                        "Vulkan VRAM budget exceeded: need {} B, current {} B, budget {} B",
                        alloc_size, cur, budget
                    ));
                }
            }
            let slab = VulkanMemorySlab::allocate(
                &self.device,
                alloc_size,
                mem_type_index,
                self.use_bda,
                host_visible,
                Some(buffer),
                if is_vram {
                    Some(Arc::clone(&self.vram_allocated_bytes))
                } else {
                    None
                },
            )
            .map_err(|e| {
                unsafe {
                    (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
                }
                e
            })?;
            (slab, 0u64)
        } else {
            let pool_lock = if host_visible {
                &self.host_slabs
            } else {
                &self.device_slabs
            };
            let mut pool = pool_lock.lock().unwrap();
            let mut found: Option<(Arc<VulkanMemorySlab>, u64)> = None;
            for entry in pool.iter_mut() {
                if entry.slab.memory_type_index != mem_type_index {
                    continue;
                }
                let aligned_off = align_up_u64(entry.next_offset, align);
                if aligned_off.saturating_add(alloc_size) <= entry.slab.size {
                    entry.next_offset = aligned_off + alloc_size;
                    found = Some((Arc::clone(&entry.slab), aligned_off));
                    break;
                }
            }
            if let Some(hit) = found {
                hit
            } else {
                let default_slab = if host_visible {
                    DEFAULT_HOST_SLAB_BYTES
                } else {
                    DEFAULT_DEVICE_SLAB_BYTES
                };
                let mut slab_size = default_slab.max(alloc_size);
                if is_vram && budget > 0 {
                    let cur = self.vram_allocated_bytes.load(Ordering::Relaxed);
                    let remain = budget.saturating_sub(cur);
                    if remain < alloc_size {
                        unsafe {
                            (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
                        }
                        return Err(format!(
                            "Vulkan VRAM budget exceeded: need {} B, remaining {} B (budget {} B)",
                            alloc_size, remain, budget
                        ));
                    }
                    slab_size = slab_size.min(remain).max(alloc_size);
                }
                let slab = VulkanMemorySlab::allocate(
                    &self.device,
                    slab_size,
                    mem_type_index,
                    self.use_bda,
                    host_visible,
                    None,
                    if is_vram {
                        Some(Arc::clone(&self.vram_allocated_bytes))
                    } else {
                        None
                    },
                )
                .map_err(|e| {
                    unsafe {
                        (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
                    }
                    e
                })?;
                pool.push(SlabPoolCursor {
                    slab: Arc::clone(&slab),
                    next_offset: alloc_size,
                });
                (slab, 0u64)
            }
        };

        if let Err(e) = vk_check(
            unsafe { (self.device.bind_buffer_memory)(self.device.device, buffer, slab.memory, offset) },
            "vkBindBufferMemory",
        ) {
            unsafe {
                (self.device.destroy_buffer)(self.device.device, buffer, ptr::null());
            }
            return Err(e);
        }

        let mapped_ptr = slab
            .mapped_ptr
            .map(|base| unsafe { base.add(offset as usize) });
        let device_address = self.resolve_device_address(buffer);
        self.storage_buffer_alloc_count
            .fetch_add(1, Ordering::Relaxed);

        Ok(VulkanDeviceBuffer {
            device: Arc::clone(&self.device),
            buffer,
            _slab: slab,
            memory_offset: offset,
            byte_len: logical_bytes,
            padded_bytes: padded_bytes as usize,
            device_address,
            mapped_ptr,
        })
    }

    /// Allocate a `DEVICE_LOCAL` storage buffer (`256`-byte aligned) of at least `logical_bytes`.
    pub fn alloc_device_buffer(&self, logical_bytes: usize) -> Result<VulkanDeviceBuffer, String> {
        self.alloc_internal(logical_bytes, 0, false)
    }

    /// Allocate a `DEVICE_LOCAL` storage buffer (`256`-byte aligned) with extra `usage` flags
    /// (e.g., `VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT`).
    pub fn alloc_device_buffer_with_usage(
        &self,
        logical_bytes: usize,
        usage: VkFlags,
    ) -> Result<VulkanDeviceBuffer, String> {
        self.alloc_internal(logical_bytes, usage, false)
    }

    /// Allocate a persistently mapped `HOST_VISIBLE | HOST_COHERENT` storage/staging buffer.
    pub fn alloc_host_visible_buffer(
        &self,
        logical_bytes: usize,
    ) -> Result<VulkanDeviceBuffer, String> {
        self.alloc_internal(logical_bytes, 0, true)
    }
}

/// Persistent Vulkan storage buffer backed by a reference-counted `VkDeviceMemory` slab.
///
/// Exactness: Tracks both exact logical `byte_len` and 4-byte-padded storage size (`padded_bytes`),
/// caches `device_address` when `VK_KHR_buffer_device_address` is enabled, and destroys its
/// `VkBuffer` cleanly on `Drop` while keeping its parent slab alive via `Arc`.
///
/// Used by: `VulkanBackend`, `VulkanStreamWorkspace`, `crate::runtime::plan_binder`, and `crate::gpu_vulkan`.
/// Calls: `vkDestroyBuffer`.
pub struct VulkanDeviceBuffer {
    device: Arc<VkDeviceTable>,
    buffer: VkBuffer,
    _slab: Arc<VulkanMemorySlab>,
    memory_offset: u64,
    pub byte_len: usize,
    pub padded_bytes: usize,
    device_address: u64,
    mapped_ptr: Option<*mut u8>,
}

unsafe impl Send for VulkanDeviceBuffer {}
unsafe impl Sync for VulkanDeviceBuffer {}

impl VulkanDeviceBuffer {
    /// Return the underlying raw `VkBuffer` handle.
    #[inline]
    pub fn raw_buffer(&self) -> VkBuffer {
        self.buffer
    }

    /// Return the sub-allocation byte offset inside its backing `VkDeviceMemory` slab.
    #[inline]
    pub fn memory_offset(&self) -> u64 {
        self.memory_offset
    }

    /// Return the logical byte length of this buffer.
    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    /// Return the 4-byte-aligned backing buffer byte length bound in Vulkan descriptors.
    #[inline]
    pub fn padded_bytes(&self) -> usize {
        self.padded_bytes
    }

    /// Return the 64-bit `VkDeviceAddress` (`0` when `VK_KHR_buffer_device_address` is inactive).
    #[inline]
    pub fn device_address(&self) -> u64 {
        self.device_address
    }

    /// Return `true` when this buffer is persistently host-mapped (`HOST_VISIBLE | HOST_COHERENT`).
    #[inline]
    pub fn is_host_visible(&self) -> bool {
        self.mapped_ptr.is_some()
    }

    /// Borrow the persistently mapped host byte slice if this buffer is host-visible.
    #[inline]
    pub fn as_mapped_slice(&self) -> Option<&[u8]> {
        self.mapped_ptr
            .map(|p| unsafe { std::slice::from_raw_parts(p, self.padded_bytes) })
    }

    /// Borrow the persistently mapped mutable host byte slice if this buffer is host-visible.
    #[inline]
    pub fn as_mapped_slice_mut(&mut self) -> Option<&mut [u8]> {
        self.mapped_ptr
            .map(|p| unsafe { std::slice::from_raw_parts_mut(p, self.padded_bytes) })
    }

    /// Write `src` bytes directly into a host-visible buffer (zeroing trailing 4-byte padding).
    pub fn write_host_bytes(&mut self, src: &[u8]) -> Result<(), String> {
        let Some(dst) = self.as_mapped_slice_mut() else {
            return Err("VulkanDeviceBuffer::write_host_bytes called on non-host-visible buffer".to_string());
        };
        if src.len() > dst.len() {
            return Err(format!(
                "write_host_bytes overflow: src={} B > buffer={} B",
                src.len(),
                dst.len()
            ));
        }
        dst[..src.len()].copy_from_slice(src);
        if src.len() < dst.len() {
            dst[src.len()..].fill(0);
        }
        Ok(())
    }
}

impl Drop for VulkanDeviceBuffer {
    fn drop(&mut self) {
        if self.buffer != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_buffer)(self.device.device, self.buffer, ptr::null());
            }
        }
    }
}

/// Canonical alias preserving `VulkanBuffer` imports in `crate::runtime` and `crate::gpu_vulkan`.
pub type VulkanBuffer = VulkanDeviceBuffer;

// =============================================================================
// 2. Persistent `HOST_VISIBLE | HOST_COHERENT` `VulkanMappedHostBuffer` (`Plane-B`)
// =============================================================================

/// Persistent host-pinned Vulkan buffer mapped into GPU storage address space (`0` VRAM cost),
/// mirroring `HipMappedHostBuffer` for physical-tail `ExactFunnel` `Plane-B` remainders.
///
/// Exactness: Uses either zero-copy `VK_EXT_external_memory_host` import (when alignment matches
/// `min_imported_host_pointer_alignment`) or a persistently mapped `HOST_VISIBLE | HOST_COHERENT`
/// (`HOST_CACHED` preferred) `VkBuffer` mapped once at load time with zero per-token staging and
/// zero bulk D2H downloads of `Plane-A`.
///
/// Used by: `VulkanBackend` and Phase V.4 `ExactFunnel` `Plane-B` plan binding.
/// Calls: `VulkanSlabAllocator::alloc_host_visible_buffer`, `vkCreateBuffer`, `vkAllocateMemory`.
pub struct VulkanMappedHostBuffer {
    backing: MappedHostBacking,
    logical_bytes: usize,
}

enum MappedHostBacking {
    CoherentSlab(VulkanDeviceBuffer),
    ImportedHostPtr {
        device: Arc<VkDeviceTable>,
        buffer: VkBuffer,
        memory: VkDeviceMemory,
        device_address: u64,
        host_ptr: *const u8,
        padded_bytes: usize,
    },
}

unsafe impl Send for VulkanMappedHostBuffer {}
unsafe impl Sync for VulkanMappedHostBuffer {}

impl Drop for MappedHostBacking {
    fn drop(&mut self) {
        if let MappedHostBacking::ImportedHostPtr {
            device,
            buffer,
            memory,
            ..
        } = self
        {
            unsafe {
                if *buffer != VK_NULL_HANDLE {
                    (device.destroy_buffer)(device.device, *buffer, ptr::null());
                }
                if *memory != VK_NULL_HANDLE {
                    (device.free_memory)(device.device, *memory, ptr::null());
                }
            }
        }
    }
}

impl VulkanMappedHostBuffer {
    /// Copy `data` once at load time into a persistently mapped `HOST_VISIBLE | HOST_COHERENT`
    /// Vulkan storage buffer (`0` `DEVICE_LOCAL` VRAM bytes consumed).
    pub fn from_slice(allocator: &VulkanSlabAllocator, data: &[u8]) -> Result<Self, String> {
        let mut buf = allocator.alloc_host_visible_buffer(data.len())?;
        buf.write_host_bytes(data)?;
        Ok(Self {
            backing: MappedHostBacking::CoherentSlab(buf),
            logical_bytes: data.len(),
        })
    }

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
                format!("no compatible memory type for imported host pointer (bits=0x{:x})", type_bits)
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

    #[inline]
    pub fn raw_buffer(&self) -> VkBuffer {
        match &self.backing {
            MappedHostBacking::CoherentSlab(b) => b.raw_buffer(),
            MappedHostBacking::ImportedHostPtr { buffer, .. } => *buffer,
        }
    }

    #[inline]
    pub fn device_address(&self) -> u64 {
        match &self.backing {
            MappedHostBacking::CoherentSlab(b) => b.device_address(),
            MappedHostBacking::ImportedHostPtr { device_address, .. } => *device_address,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.logical_bytes
    }

    #[inline]
    pub fn padded_bytes(&self) -> usize {
        match &self.backing {
            MappedHostBacking::CoherentSlab(b) => b.padded_bytes(),
            MappedHostBacking::ImportedHostPtr { padded_bytes, .. } => *padded_bytes,
        }
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        match &self.backing {
            MappedHostBacking::CoherentSlab(b) => {
                &b.as_mapped_slice().unwrap()[..self.logical_bytes]
            }
            MappedHostBacking::ImportedHostPtr { host_ptr, .. } => unsafe {
                std::slice::from_raw_parts(*host_ptr, self.logical_bytes)
            },
        }
    }
}

// =============================================================================
// 3. Zero-Copy DMA-BUF Foreign GPU Interop (`PtrLocation::HipDevice` -> `VkBuffer`)
// =============================================================================

type HsaExportDmabufFn =
    unsafe extern "C" fn(*const c_void, usize, *mut c_int, *mut u64) -> c_int;
type HsaCloseDmabufFn = unsafe extern "C" fn(c_int) -> c_int;

struct HsaDmabufApi {
    _lib: Library,
    export_dmabuf: HsaExportDmabufFn,
    close_dmabuf: HsaCloseDmabufFn,
}

unsafe impl Send for HsaDmabufApi {}
unsafe impl Sync for HsaDmabufApi {}

fn discover_loaded_hsa_library_from_proc_maps() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            let Some(path_str) = line.split_whitespace().last() else {
                continue;
            };
            if path_str.contains("libhsa-runtime64.so") && Path::new(path_str).is_file() {
                return Some(PathBuf::from(path_str));
            }
        }
        // Also check sibling directory of any already-loaded libamdhip64.so*.
        for line in maps.lines() {
            let Some(path_str) = line.split_whitespace().last() else {
                continue;
            };
            if path_str.contains("libamdhip64.so") {
                if let Some(dir) = Path::new(path_str).parent() {
                    for name in ["libhsa-runtime64.so.1", "libhsa-runtime64.so"] {
                        let cand = dir.join(name);
                        if cand.is_file() {
                            return Some(cand);
                        }
                    }
                }
            }
        }
    }
    None
}

fn load_hsa_dmabuf_api() -> Result<&'static HsaDmabufApi, String> {
    static HSA_API: OnceLock<Result<HsaDmabufApi, String>> = OnceLock::new();
    HSA_API
        .get_or_init(|| {
            let mut candidates: Vec<String> = Vec::new();
            if let Some(mapped) = discover_loaded_hsa_library_from_proc_maps() {
                candidates.push(mapped.to_string_lossy().into_owned());
            }
            candidates.push("libhsa-runtime64.so.1".to_string());
            candidates.push("libhsa-runtime64.so".to_string());

            let mut last_err = String::new();
            for cand in &candidates {
                match unsafe { Library::new(cand) } {
                    Ok(lib) => unsafe {
                        let exp = lib.get::<HsaExportDmabufFn>(b"hsa_amd_portable_export_dmabuf\0");
                        let cls = lib.get::<HsaCloseDmabufFn>(b"hsa_amd_portable_close_dmabuf\0");
                        if let (Ok(export_sym), Ok(close_sym)) = (exp, cls) {
                            let export_dmabuf = *export_sym;
                            let close_dmabuf = *close_sym;
                            return Ok(HsaDmabufApi {
                                _lib: lib,
                                export_dmabuf,
                                close_dmabuf,
                            });
                        }
                        last_err = format!("{} missing hsa_amd_portable_export_dmabuf symbols", cand);
                    },
                    Err(e) => {
                        last_err = format!("{}: {}", cand, e);
                    }
                }
            }
            Err(format!("unable to load libhsa-runtime64 for DMA-BUF interop ({})", last_err))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Zero-copy Vulkan buffer imported from a foreign HIP/ROCm GPU allocation via Linux DMA-BUF.
///
/// Exactness: Preserves the exact byte offset within the underlying exported DMA-BUF object
/// returned by `hsa_amd_portable_export_dmabuf` and releases Vulkan buffer/memory handles on `Drop`
/// without freeing the foreign PyTorch/HIP allocation.
pub struct VulkanImportedDmabuf {
    device: Arc<VkDeviceTable>,
    buffer: VkBuffer,
    memory: VkDeviceMemory,
    byte_offset: u64,
    byte_len: usize,
    device_address: u64,
}

unsafe impl Send for VulkanImportedDmabuf {}
unsafe impl Sync for VulkanImportedDmabuf {}

impl VulkanImportedDmabuf {
    #[inline]
    pub fn raw_buffer(&self) -> VkBuffer {
        self.buffer
    }

    #[inline]
    pub fn byte_offset(&self) -> u64 {
        self.byte_offset
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub fn device_address(&self) -> u64 {
        self.device_address
    }
}

impl Drop for VulkanImportedDmabuf {
    fn drop(&mut self) {
        unsafe {
            if self.buffer != VK_NULL_HANDLE {
                (self.device.destroy_buffer)(self.device.device, self.buffer, ptr::null());
            }
            if self.memory != VK_NULL_HANDLE {
                (self.device.free_memory)(self.device.device, self.memory, ptr::null());
            }
        }
    }
}

/// Thread-safe cache mapping `(foreign_base_ptr, byte_len)` -> zero-copy `VulkanImportedDmabuf`.
pub struct VulkanForeignBufferCache {
    entries: Mutex<HashMap<(usize, usize), Arc<VulkanImportedDmabuf>>>,
}

impl Default for VulkanForeignBufferCache {
    fn default() -> Self {
        Self::new()
    }
}

impl VulkanForeignBufferCache {
    pub fn new() -> Self {
        Self {
            entries: Mutex::new(HashMap::new()),
        }
    }

    /// Import (or reuse cached) zero-copy `VkBuffer` view over a foreign `PtrLocation::HipDevice`
    /// buffer using `hsa_amd_portable_export_dmabuf` + `VK_EXT_external_memory_dma_buf`.
    pub fn get_or_import_hip_ptr(
        &self,
        allocator: &VulkanSlabAllocator,
        hip_ptr: *const c_void,
        byte_len: usize,
    ) -> Result<Arc<VulkanImportedDmabuf>, String> {
        if hip_ptr.is_null() || byte_len == 0 {
            return Err("DMA-BUF import requires non-null pointer and non-zero byte_len".to_string());
        }
        let key = (hip_ptr as usize, byte_len);
        {
            let guard = self.entries.lock().unwrap();
            if let Some(hit) = guard.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }
        let imported = self.import_hip_ptr_fresh(allocator, hip_ptr, byte_len)?;
        self.entries
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&imported));
        Ok(imported)
    }

    /// Always perform a fresh zero-copy DMA-BUF import for a persistent weight `PtrLocation::HipDevice`
    /// buffer without consulting or polluting the transient pointer cache (`0` stale-address aliasing
    /// across sequential model loads when PyTorch recycles device pointers).
    pub fn import_hip_ptr_fresh(
        &self,
        allocator: &VulkanSlabAllocator,
        hip_ptr: *const c_void,
        byte_len: usize,
    ) -> Result<Arc<VulkanImportedDmabuf>, String> {
        if hip_ptr.is_null() || byte_len == 0 {
            return Err("DMA-BUF import requires non-null pointer and non-zero byte_len".to_string());
        }
        let caps = allocator.caps();
        if !caps.external_memory_dma_buf || !caps.external_memory_fd {
            return Err(
                "Vulkan device lacks VK_EXT_external_memory_dma_buf / VK_KHR_external_memory_fd"
                    .to_string(),
            );
        }

        let hsa = load_hsa_dmabuf_api()?;
        let dev = allocator.device();
        let get_fd_props = dev
            .get_memory_fd_properties_khr
            .ok_or_else(|| "missing vkGetMemoryFdPropertiesKHR".to_string())?;

        let mut dmabuf_fd: c_int = -1;
        let mut dmabuf_offset: u64 = 0;
        let hsa_rc =
            unsafe { (hsa.export_dmabuf)(hip_ptr, byte_len, &mut dmabuf_fd, &mut dmabuf_offset) };
        if hsa_rc != 0 || dmabuf_fd < 0 {
            return Err(format!(
                "hsa_amd_portable_export_dmabuf(ptr=0x{:x}, len={}) failed with status {}",
                hip_ptr as usize, byte_len, hsa_rc
            ));
        }

        let total_import_size = dmabuf_offset.saturating_add(byte_len as u64);
        let mut ext_buf = VkExternalMemoryBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXTERNAL_MEMORY_BUFFER_CREATE_INFO,
            p_next: ptr::null(),
            handle_types: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
        };
        let mut usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_SRC_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
        if allocator.uses_bda() {
            usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
        }
        let buf_info = VkBufferCreateInfo {
            s_type: VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            p_next: (&mut ext_buf as *mut _) as *const c_void,
            flags: 0,
            size: total_import_size,
            usage,
            sharing_mode: VK_SHARING_MODE_EXCLUSIVE,
            queue_family_index_count: 0,
            p_queue_family_indices: ptr::null(),
        };
        let mut buffer: VkBuffer = VK_NULL_HANDLE;
        if let Err(e) = vk_check(
            unsafe { (dev.create_buffer)(dev.device, &buf_info, ptr::null(), &mut buffer) },
            "vkCreateBuffer(dmabuf)",
        ) {
            unsafe {
                let _ = (hsa.close_dmabuf)(dmabuf_fd);
            }
            return Err(e);
        }

        let mut reqs = VkMemoryRequirements::default();
        unsafe {
            (dev.get_buffer_memory_requirements)(dev.device, buffer, &mut reqs);
        }

        let mut fd_props = VkMemoryFdPropertiesKHR {
            s_type: VK_STRUCTURE_TYPE_MEMORY_FD_PROPERTIES_KHR,
            p_next: ptr::null_mut(),
            memory_type_bits: 0,
        };
        if let Err(e) = vk_check(
            unsafe {
                get_fd_props(
                    dev.device,
                    VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
                    dmabuf_fd,
                    &mut fd_props,
                )
            },
            "vkGetMemoryFdPropertiesKHR(dmabuf)",
        ) {
            unsafe {
                (dev.destroy_buffer)(dev.device, buffer, ptr::null());
                let _ = (hsa.close_dmabuf)(dmabuf_fd);
            }
            return Err(e);
        }

        let type_bits = reqs.memory_type_bits & fd_props.memory_type_bits;
        let mem_type = caps
            .memory_types
            .find_memory_type(type_bits, VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT, 0)
            .or_else(|| caps.memory_types.find_memory_type(type_bits, 0, 0))
            .ok_or_else(|| {
                unsafe {
                    (dev.destroy_buffer)(dev.device, buffer, ptr::null());
                    let _ = (hsa.close_dmabuf)(dmabuf_fd);
                }
                format!(
                    "no compatible memory type for imported DMA-BUF fd (bits=0x{:x})",
                    type_bits
                )
            })?;

        let mut import_fd = VkImportMemoryFdInfoKHR {
            s_type: VK_STRUCTURE_TYPE_IMPORT_MEMORY_FD_INFO_KHR,
            p_next: ptr::null(),
            handle_type: VK_EXTERNAL_MEMORY_HANDLE_TYPE_DMA_BUF_BIT_EXT,
            fd: dmabuf_fd,
        };
        let mut dedicated = VkMemoryDedicatedAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_DEDICATED_ALLOCATE_INFO,
            p_next: (&mut import_fd as *mut _) as *const c_void,
            image: VK_NULL_HANDLE,
            buffer,
        };
        let mut alloc_flags = VkMemoryAllocateFlagsInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_FLAGS_INFO,
            p_next: (&mut dedicated as *mut _) as *const c_void,
            flags: VK_MEMORY_ALLOCATE_DEVICE_ADDRESS_BIT,
            device_mask: 0,
        };
        let pnext = if allocator.uses_bda() {
            (&mut alloc_flags as *mut _) as *const c_void
        } else {
            (&mut dedicated as *mut _) as *const c_void
        };
        let alloc_info = VkMemoryAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            p_next: pnext,
            allocation_size: reqs.size.max(total_import_size),
            memory_type_index: mem_type,
        };

        let mut memory: VkDeviceMemory = VK_NULL_HANDLE;
        if let Err(e) = vk_check(
            unsafe { (dev.allocate_memory)(dev.device, &alloc_info, ptr::null(), &mut memory) },
            "vkAllocateMemory(dmabuf)",
        ) {
            unsafe {
                (dev.destroy_buffer)(dev.device, buffer, ptr::null());
                // Per Vulkan spec, failed import leaves fd ownership with caller.
                let _ = (hsa.close_dmabuf)(dmabuf_fd);
            }
            return Err(e);
        }

        if let Err(e) = vk_check(
            unsafe { (dev.bind_buffer_memory)(dev.device, buffer, memory, 0) },
            "vkBindBufferMemory(dmabuf)",
        ) {
            unsafe {
                (dev.destroy_buffer)(dev.device, buffer, ptr::null());
                (dev.free_memory)(dev.device, memory, ptr::null());
            }
            return Err(e);
        }

        let base_addr = allocator.resolve_device_address(buffer);
        let device_address = if base_addr != 0 {
            base_addr.saturating_add(dmabuf_offset)
        } else {
            0
        };
        let imported = Arc::new(VulkanImportedDmabuf {
            device: Arc::clone(dev),
            buffer,
            memory,
            byte_offset: dmabuf_offset,
            byte_len,
            device_address,
        });
        Ok(imported)
    }

    /// Clear all cached imported foreign DMA-BUF handles.
    pub fn clear(&self) {
        self.entries.lock().unwrap().clear();
    }

    /// Return the number of currently cached imported foreign buffers.
    pub fn len(&self) -> usize {
        self.entries.lock().unwrap().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

// =============================================================================
// 4. Reusable `VulkanStreamWorkspace` & Persistent Weight Handles
// =============================================================================

/// Monotonic activation-cache tag tracking sibling-projection reuse (`Q`/`K`/`V`, `gate`/`up`),
/// mirroring `crate::backends::hip::ActCacheState`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanActCacheState {
    pub step_seq: u64,
    pub group_id: u32,
    pub seen_slots_mask: u16,
    pub x_ptr: usize,
    pub n_tokens: u32,
    pub k_cols: u32,
    pub act_dtype: u32,
    pub sign_seed_u64: u64,
    pub transform_kind: u32,
    pub has_nat: bool,
    pub has_h64: bool,
}

/// Reusable per-stream Vulkan scratchpad workspace eliminating steady-state buffer allocations
/// across repeated decode, prefill, `Split-K`, and `ExactFunnel` steps.
pub struct VulkanStreamWorkspace {
    pub x_u32: Option<VulkanDeviceBuffer>,
    pub x_f32: Option<VulkanDeviceBuffer>,
    pub out_f32: Option<VulkanDeviceBuffer>,
    pub act_tiles: Option<VulkanDeviceBuffer>,
    pub splitk_partials: Option<VulkanDeviceBuffer>,
    pub staging_up: Option<VulkanDeviceBuffer>,
    pub staging_down: Option<VulkanDeviceBuffer>,
    pub act_cache: VulkanActCacheState,
}

impl Default for VulkanStreamWorkspace {
    fn default() -> Self {
        Self::new()
    }
}

impl VulkanStreamWorkspace {
    pub fn new() -> Self {
        Self {
            x_u32: None,
            x_f32: None,
            out_f32: None,
            act_tiles: None,
            splitk_partials: None,
            staging_up: None,
            staging_down: None,
            act_cache: VulkanActCacheState::default(),
        }
    }

    /// Ensure `slot` holds a `DEVICE_LOCAL` buffer of at least `min_bytes` (monotonic reuse).
    pub fn ensure_device_slot<'a>(
        slot: &'a mut Option<VulkanDeviceBuffer>,
        allocator: &VulkanSlabAllocator,
        min_bytes: usize,
    ) -> Result<&'a VulkanDeviceBuffer, String> {
        let need_realloc = match slot {
            Some(buf) => buf.padded_bytes() < min_bytes,
            None => true,
        };
        if need_realloc {
            *slot = Some(allocator.alloc_device_buffer(min_bytes)?);
        }
        Ok(slot.as_ref().unwrap())
    }

    /// Ensure `slot` holds a persistently mapped `HOST_VISIBLE | HOST_COHERENT` buffer of at least `min_bytes`.
    pub fn ensure_host_slot<'a>(
        slot: &'a mut Option<VulkanDeviceBuffer>,
        allocator: &VulkanSlabAllocator,
        min_bytes: usize,
    ) -> Result<&'a mut VulkanDeviceBuffer, String> {
        let need_realloc = match slot {
            Some(buf) => buf.padded_bytes() < min_bytes,
            None => true,
        };
        if need_realloc {
            *slot = Some(allocator.alloc_host_visible_buffer(min_bytes)?);
        }
        Ok(slot.as_mut().unwrap())
    }
}

/// Persistent Vulkan storage buffers for `NVFP4` (`4.50` bits/weight) `GEMM` and `GEMV`.
pub struct VulkanNvfp4Weights {
    pub b_w: VulkanDeviceBuffer,
    pub b_s: VulkanDeviceBuffer,
    pub tensor_scale_secondary: f32,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for VulkanNvfp4Weights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent Vulkan storage buffers for `ExactFunnel` Plane-A (`8.50` bits/weight) `GEMM` and `GEMV`.
pub struct VulkanFunnelPlaneAWeights {
    pub b_qhi8: VulkanDeviceBuffer,
    pub b_emax: VulkanDeviceBuffer,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for VulkanFunnelPlaneAWeights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent Vulkan storage buffers for full-cascade lossless `BF16` (`q_hi8` + `u_lo4` + CSR residual).
pub struct VulkanFullBf16Weights {
    pub b_qhi8: VulkanDeviceBuffer,
    pub b_ulo4: VulkanDeviceBuffer,
    pub b_emax: VulkanDeviceBuffer,
    pub b_sparse_meta: VulkanDeviceBuffer,
    pub tail_k_base: u32,
    pub tail_sm8_base: u32,
    pub row_esc_base: u32,
    pub esc_k_base: u32,
    pub esc_raw_base: u32,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for VulkanFullBf16Weights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}

/// Persistent Vulkan storage buffer for native `BF16` (`16.00` bits/weight) baseline `GEMM` and `GEMV`.
pub struct VulkanNativeBf16Weights {
    pub b_pairs: VulkanDeviceBuffer,
    pub m: u32,
    pub k: u32,
    pub vram_bytes: usize,
    pub h2d_ms: f64,
}

impl GpuWeightHandle for VulkanNativeBf16Weights {
    #[inline]
    fn vram_bytes(&self) -> usize {
        self.vram_bytes
    }

    #[inline]
    fn h2d_ms(&self) -> f64 {
        self.h2d_ms
    }
}
