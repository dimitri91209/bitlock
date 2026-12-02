// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Reusable `VkCommandBuffer` graph recorder, `VK_KHR_synchronization2` memory barriers,
//! `VK_KHR_timeline_semaphore` non-blocking submissions, external semaphore fd interop, and
//! `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) Cold-L3 hardware clock timing
//! (`engine/src/backends/vulkan/command_graph.rs`).
//!
//! Stage 5 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: provides zero-host-wait
//! capture-once/replay-many compute command graphs (Vulkan analog of HIP Graphs), monotonic 64-bit
//! timeline semaphores via `vkQueueSubmit2`, tight compute-to-compute `vkCmdPipelineBarrier2`
//! transitions, and calibrated GPU-side timestamp queries (`vkCmdWriteTimestamp2`).
//!
//! Used by: `crate::backends::vulkan::{launchers, mod}`, `crate::runtime`.
//! Calls: `crate::backends::vulkan::{loader, allocator, pipeline_cache}` and lazy `libloading`
//! resolution of `libamdhip64.so` for GPU-to-GPU HIP/Vulkan external semaphore handoff.

#![allow(dead_code)]

use crate::backends::vulkan::allocator::VulkanImportedDmabuf;
use crate::backends::vulkan::loader::*;
use crate::backends::vulkan::pipeline_cache::{VulkanComputePipeline, VulkanDescriptorRing};
use libloading::Library;
use std::ffi::{c_int, c_void};
#[cfg(unix)]
use std::os::fd::FromRawFd;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

// =============================================================================
// 1. `VK_KHR_timeline_semaphore` & External Semaphore Interop
// =============================================================================

/// Monotonic 64-bit Vulkan `1.3` timeline semaphore for non-blocking multi-step pipelining.
///
/// Exactness: Advances a lock-free `AtomicU64` target sequence on every submission so decode steps
/// chain strictly in order on the GPU queue without per-layer `vkQueueWaitIdle` stalls.
pub struct VulkanTimelineSemaphore {
    device: Arc<VkDeviceTable>,
    semaphore: VkSemaphore,
    next_value: AtomicU64,
    host_waits: AtomicU64,
}

unsafe impl Send for VulkanTimelineSemaphore {}
unsafe impl Sync for VulkanTimelineSemaphore {}

impl VulkanTimelineSemaphore {
    /// Create a timeline semaphore initialized to `initial_value`.
    pub fn new(device: Arc<VkDeviceTable>, initial_value: u64) -> Result<Arc<Self>, String> {
        let mut type_info = VkSemaphoreTypeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO,
            p_next: ptr::null(),
            semaphore_type: VK_SEMAPHORE_TYPE_TIMELINE,
            initial_value,
        };
        let create_info = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: (&mut type_info as *mut _) as *const c_void,
            flags: 0,
        };
        let mut semaphore: VkSemaphore = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.create_semaphore)(device.device, &create_info, ptr::null(), &mut semaphore) },
            "vkCreateSemaphore(timeline)",
        )?;
        Ok(Arc::new(Self {
            device,
            semaphore,
            next_value: AtomicU64::new(initial_value),
            host_waits: AtomicU64::new(0),
        }))
    }

    #[inline]
    pub fn raw_semaphore(&self) -> VkSemaphore {
        self.semaphore
    }

    /// Return cumulative host blocking `vkWaitSemaphores` calls issued on this timeline semaphore.
    #[inline]
    pub fn host_wait_count(&self) -> u64 {
        self.host_waits.load(Ordering::Relaxed)
    }

    /// Reserve the next monotonically increasing signal value (`prev + 1`).
    #[inline]
    pub fn reserve_next_signal_value(&self) -> u64 {
        self.next_value.fetch_add(1, Ordering::AcqRel) + 1
    }

    /// Return the highest reserved timeline signal value so far.
    #[inline]
    pub fn last_reserved_value(&self) -> u64 {
        self.next_value.load(Ordering::Acquire)
    }

    /// Query the GPU-completed counter value via `vkGetSemaphoreCounterValue`.
    pub fn completed_value(&self) -> Result<u64, String> {
        let mut value = 0u64;
        vk_check(
            unsafe {
                (self.device.get_semaphore_counter_value)(
                    self.device.device,
                    self.semaphore,
                    &mut value,
                )
            },
            "vkGetSemaphoreCounterValue",
        )?;
        Ok(value)
    }

    /// Wait until the timeline semaphore reaches at least `target_value` WITHOUT incrementing
    /// caller-thread `host_wait_count()` (used exclusively by background HIP stream host-function
    /// callbacks and teardown `Drop` drains).
    pub fn wait_internal(&self, target_value: u64, timeout_ns: u64) -> Result<(), String> {
        let wait_info = VkSemaphoreWaitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_WAIT_INFO,
            p_next: ptr::null(),
            flags: 0,
            semaphore_count: 1,
            p_semaphores: &self.semaphore,
            p_values: &target_value,
        };
        vk_check(
            unsafe { (self.device.wait_semaphores)(self.device.device, &wait_info, timeout_ns) },
            "vkWaitSemaphores",
        )
    }

    /// Block the calling host thread until the timeline semaphore reaches at least `target_value`,
    /// incrementing the caller-thread `host_wait_count()` telemetry counter.
    pub fn wait(&self, target_value: u64, timeout_ns: u64) -> Result<(), String> {
        self.host_waits.fetch_add(1, Ordering::Relaxed);
        self.wait_internal(target_value, timeout_ns)
    }

    /// Signal the timeline semaphore directly from the host to `value`.
    pub fn signal_host(&self, value: u64) -> Result<(), String> {
        let sig_info = VkSemaphoreSignalInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SIGNAL_INFO,
            p_next: ptr::null(),
            semaphore: self.semaphore,
            value,
        };
        vk_check(
            unsafe { (self.device.signal_semaphore)(self.device.device, &sig_info) },
            "vkSignalSemaphore",
        )
    }
}

impl Drop for VulkanTimelineSemaphore {
    fn drop(&mut self) {
        if self.semaphore != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_semaphore)(self.device.device, self.semaphore, ptr::null());
            }
        }
    }
}

/// Exportable/importable binary semaphore using `VK_KHR_external_semaphore_fd` for cross-API
/// GPU stream synchronization (e.g., HIP/ROCm -> Vulkan DMA-BUF handoff).
pub struct VulkanExternalSemaphore {
    device: Arc<VkDeviceTable>,
    semaphore: VkSemaphore,
    handle_type: VkFlags,
}

unsafe impl Send for VulkanExternalSemaphore {}
unsafe impl Sync for VulkanExternalSemaphore {}

impl VulkanExternalSemaphore {
    /// Create a binary semaphore configured for POSIX fd export/import (`handle_type`, e.g., `OPAQUE_FD_BIT`).
    pub fn new(device: Arc<VkDeviceTable>, handle_type: VkFlags) -> Result<Self, String> {
        let mut export_info = VkExportSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_EXPORT_SEMAPHORE_CREATE_INFO,
            p_next: ptr::null(),
            handle_types: handle_type,
        };
        let create_info = VkSemaphoreCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO,
            p_next: (&mut export_info as *mut _) as *const c_void,
            flags: 0,
        };
        let mut semaphore: VkSemaphore = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.create_semaphore)(device.device, &create_info, ptr::null(), &mut semaphore) },
            "vkCreateSemaphore(external_fd)",
        )?;
        Ok(Self {
            device,
            semaphore,
            handle_type,
        })
    }

    #[inline]
    pub fn raw_semaphore(&self) -> VkSemaphore {
        self.semaphore
    }

    /// Export a POSIX file descriptor representing this semaphore via `vkGetSemaphoreFdKHR`.
    pub fn export_fd(&self) -> Result<c_int, String> {
        let get_fd = self
            .device
            .get_semaphore_fd_khr
            .ok_or_else(|| "missing vkGetSemaphoreFdKHR".to_string())?;
        let info = VkSemaphoreGetFdInfoKHR {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_GET_FD_INFO_KHR,
            p_next: ptr::null(),
            semaphore: self.semaphore,
            handle_type: self.handle_type,
        };
        let mut fd: c_int = -1;
        vk_check(
            unsafe { get_fd(self.device.device, &info, &mut fd) },
            "vkGetSemaphoreFdKHR",
        )?;
        Ok(fd)
    }

    /// Import a POSIX file descriptor into this semaphore via `vkImportSemaphoreFdKHR`.
    pub fn import_fd(&self, fd: c_int) -> Result<(), String> {
        let import_fn = self
            .device
            .import_semaphore_fd_khr
            .ok_or_else(|| "missing vkImportSemaphoreFdKHR".to_string())?;
        let info = VkImportSemaphoreFdInfoKHR {
            s_type: VK_STRUCTURE_TYPE_IMPORT_SEMAPHORE_FD_INFO_KHR,
            p_next: ptr::null(),
            semaphore: self.semaphore,
            flags: 0,
            handle_type: self.handle_type,
            fd,
        };
        vk_check(
            unsafe { import_fn(self.device.device, &info) },
            "vkImportSemaphoreFdKHR",
        )
    }
}

impl Drop for VulkanExternalSemaphore {
    fn drop(&mut self) {
        if self.semaphore != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_semaphore)(self.device.device, self.semaphore, ptr::null());
            }
        }
    }
}

// =============================================================================
// 2. `VkQueryPool` (`VK_QUERY_TYPE_TIMESTAMP`) Cold-L3 Hardware Clock Reader
// =============================================================================

/// Hardware GPU timestamp query pool (`VK_QUERY_TYPE_TIMESTAMP`) for calibrated Cold-L3 timing.
pub struct VulkanTimestampQueryPool {
    device: Arc<VkDeviceTable>,
    pool: VkQueryPool,
    query_count: u32,
    timestamp_period_ns: f32,
}

unsafe impl Send for VulkanTimestampQueryPool {}
unsafe impl Sync for VulkanTimestampQueryPool {}

impl VulkanTimestampQueryPool {
    /// Allocate a `VK_QUERY_TYPE_TIMESTAMP` query pool holding `query_count` 64-bit slots.
    pub fn new(
        device: Arc<VkDeviceTable>,
        query_count: u32,
        timestamp_period_ns: f32,
    ) -> Result<Self, String> {
        let info = VkQueryPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            query_type: VK_QUERY_TYPE_TIMESTAMP,
            query_count: query_count.max(2),
            pipeline_statistics: 0,
        };
        let mut pool: VkQueryPool = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.create_query_pool)(device.device, &info, ptr::null(), &mut pool) },
            "vkCreateQueryPool(timestamp)",
        )?;
        Ok(Self {
            device,
            pool,
            query_count: query_count.max(2),
            timestamp_period_ns,
        })
    }

    #[inline]
    pub fn raw_pool(&self) -> VkQueryPool {
        self.pool
    }

    #[inline]
    pub fn query_count(&self) -> u32 {
        self.query_count
    }

    #[inline]
    pub fn timestamp_period_ns(&self) -> f32 {
        self.timestamp_period_ns
    }

    /// Read raw 64-bit hardware GPU clock ticks for `[first_query .. first_query + count)`.
    pub fn read_ticks(&self, first_query: u32, count: u32) -> Result<Vec<u64>, String> {
        if first_query.saturating_add(count) > self.query_count {
            return Err(format!(
                "timestamp query range {}..{} exceeds pool size {}",
                first_query,
                first_query.saturating_add(count),
                self.query_count
            ));
        }
        let mut ticks = vec![0u64; count as usize];
        vk_check(
            unsafe {
                (self.device.get_query_pool_results)(
                    self.device.device,
                    self.pool,
                    first_query,
                    count,
                    ticks.len() * std::mem::size_of::<u64>(),
                    ticks.as_mut_ptr() as *mut c_void,
                    std::mem::size_of::<u64>() as u64,
                    VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT,
                )
            },
            "vkGetQueryPoolResults(timestamp)",
        )?;
        Ok(ticks)
    }

    /// Read `(start_idx, end_idx)` GPU ticks and return elapsed hardware execution time in milliseconds.
    pub fn read_elapsed_ms(&self, start_idx: u32, end_idx: u32) -> Result<f64, String> {
        if end_idx == start_idx + 1 {
            let ticks = self.read_ticks(start_idx, 2)?;
            let delta = ticks[1].saturating_sub(ticks[0]);
            return Ok((delta as f64) * (self.timestamp_period_ns as f64) * 1e-6);
        }
        let t0 = self.read_ticks(start_idx, 1)?[0];
        let t1 = self.read_ticks(end_idx, 1)?[0];
        let delta = t1.saturating_sub(t0);
        Ok((delta as f64) * (self.timestamp_period_ns as f64) * 1e-6)
    }
}

impl Drop for VulkanTimestampQueryPool {
    fn drop(&mut self) {
        if self.pool != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_query_pool)(self.device.device, self.pool, ptr::null());
            }
        }
    }
}

// =============================================================================
// 3. Reusable `VkCommandBuffer` Graph Recorder & Replayer
// =============================================================================

/// Reusable Vulkan compute command buffer & dedicated pool supporting capture-once/replay-many
/// decode graphs with `vkCmdPipelineBarrier2` and `vkQueueSubmit2` timeline pipelining.
///
/// Exactness: Recorded without `VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT` in reusable mode so
/// static-shape decode graphs execute `R >= 1` replays with zero CPU command re-recording and
/// zero `vkCmdFillBuffer` counter clears (relying on Lean-proved self-resetting atomic counters).
/// Cache key `(x_buf, slice_buf, x_offset, k, n_chunk, tok_off)` identifying a live `subfmt 31`
/// `BFP24` activation slice in `bf16_peel_slice_scratch` across back-to-back sibling projections.
pub type PeelSliceCacheKey = (usize, usize, u64, u32, u32, u32);

/// Deferred Stage 3 (`bf16_int_peel_patch_epilogue`) dispatch queued behind sibling Stage 2
/// (`gemv_bf16_int_peel_dense`) dispatches sharing a `PeelSliceCacheKey` (`q/k/v` and `gate/up`),
/// allowing all sibling Stage 2 dispatches to co-execute without inter-projection barriers and all
/// sibling Stage 3 dispatches to co-execute after a single `dense -> patch` barrier.
#[derive(Clone)]
pub struct PendingPeelPatch {
    pub pipeline: Arc<VulkanComputePipeline>,
    pub bindings: [(VkBuffer, u64, u64); 7],
    pub push_bytes: [u8; 36],
    pub prealloc_set: Option<VkDescriptorSet>,
    pub gx: u32,
    pub gy: u32,
}

pub struct VulkanCommandGraph {
    device: Arc<VkDeviceTable>,
    command_pool: VkCommandPool,
    command_buffer: VkCommandBuffer,
    fallback_desc_ring: Option<VulkanDescriptorRing>,
    recorded_dispatches: u32,
    recorded_fill_buffers: u32,
    peel_slice_cache: Option<PeelSliceCacheKey>,
    peel_pending_patches: [Option<PendingPeelPatch>; 4],
    peel_pending_count: usize,
    peel_patch_in_flight: bool,
    peel_acc_buf_handle: usize,
    peel_acc_ring_slot: u8,
    peel_acc_ring_in_flight: u8,
}

unsafe impl Send for VulkanCommandGraph {}
unsafe impl Sync for VulkanCommandGraph {}

impl VulkanCommandGraph {
    /// Allocate a resettable primary `VkCommandBuffer` on `queue_family_index`.
    pub fn new(
        device: Arc<VkDeviceTable>,
        queue_family_index: u32,
        need_descriptor_ring: bool,
    ) -> Result<Self, String> {
        let pool_info = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index,
        };
        let mut command_pool: VkCommandPool = VK_NULL_HANDLE;
        vk_check(
            unsafe {
                (device.create_command_pool)(device.device, &pool_info, ptr::null(), &mut command_pool)
            },
            "vkCreateCommandPool",
        )?;

        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut command_buffer: VkCommandBuffer = ptr::null_mut();
        if let Err(e) = vk_check(
            unsafe {
                (device.allocate_command_buffers)(device.device, &alloc_info, &mut command_buffer)
            },
            "vkAllocateCommandBuffers",
        ) {
            unsafe {
                (device.destroy_command_pool)(device.device, command_pool, ptr::null());
            }
            return Err(e);
        }

        let fallback_desc_ring = if need_descriptor_ring {
            Some(VulkanDescriptorRing::new(Arc::clone(&device), 1024, 16)?)
        } else {
            None
        };

        Ok(Self {
            device,
            command_pool,
            command_buffer,
            fallback_desc_ring,
            recorded_dispatches: 0,
            recorded_fill_buffers: 0,
            peel_slice_cache: None,
            peel_pending_patches: [None, None, None, None],
            peel_pending_count: 0,
            peel_patch_in_flight: false,
            peel_acc_buf_handle: 0,
            peel_acc_ring_slot: 0,
            peel_acc_ring_in_flight: 0,
        })
    }

    #[inline]
    pub fn raw_command_buffer(&self) -> VkCommandBuffer {
        self.command_buffer
    }

    #[inline]
    pub fn recorded_dispatches(&self) -> u32 {
        self.recorded_dispatches
    }

    #[inline]
    pub fn recorded_fill_buffers(&self) -> u32 {
        self.recorded_fill_buffers
    }

    /// Reset and begin recording a reusable command buffer (`reusable = true` omits
    /// `ONE_TIME_SUBMIT_BIT` so the recorded graph can be submitted `R >= 1` times without re-recording).
    pub fn begin(&mut self, reusable: bool) -> Result<(), String> {
        self.begin_with_flags(if reusable {
            0
        } else {
            VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
        })
    }

    /// Reset and begin recording a reusable command buffer marked `SIMULTANEOUS_USE_BIT` so back-to-back
    /// timeline-chained decode replays (`VK_KHR_timeline_semaphore`) can be enqueued in one burst
    /// with zero inter-token host waits.
    pub fn begin_reusable_simultaneous(&mut self) -> Result<(), String> {
        self.begin_with_flags(VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT)
    }

    fn begin_with_flags(&mut self, flags: VkFlags) -> Result<(), String> {
        vk_check(
            unsafe { (self.device.reset_command_buffer)(self.command_buffer, 0) },
            "vkResetCommandBuffer",
        )?;
        if let Some(ref ring) = self.fallback_desc_ring {
            ring.reset()?;
        }
        self.recorded_dispatches = 0;
        self.recorded_fill_buffers = 0;
        self.peel_slice_cache = None;
        self.peel_pending_patches = [None, None, None, None];
        self.peel_pending_count = 0;
        self.peel_patch_in_flight = false;
        self.peel_acc_buf_handle = 0;
        self.peel_acc_ring_slot = 0;
        self.peel_acc_ring_in_flight = 0;

        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags,
            p_inheritance_info: ptr::null(),
        };
        vk_check(
            unsafe { (self.device.begin_command_buffer)(self.command_buffer, &begin_info) },
            "vkBeginCommandBuffer",
        )
    }

    /// Finish recording the command buffer.
    pub fn end(&mut self) -> Result<(), String> {
        self.flush_pending_peel_patches();
        vk_check(
            unsafe { (self.device.end_command_buffer)(self.command_buffer) },
            "vkEndCommandBuffer",
        )
    }

    /// Record a `vkCmdCopyBuffer` region copy.
    pub fn cmd_copy_buffer(
        &mut self,
        src: VkBuffer,
        dst: VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) {
        if size == 0 {
            return;
        }
        self.flush_pending_peel_patches();
        let region = VkBufferCopy {
            src_offset,
            dst_offset,
            size,
        };
        unsafe {
            (self.device.cmd_copy_buffer)(self.command_buffer, src, dst, 1, &region);
        }
    }

    /// Record a batched `vkCmdCopyBuffer` across multiple disjoint copy regions (used for
    /// zero-unpack grouped `Conv` 2D row-slice gathering when `groups > 1 && m_g % 16 != 0`).
    pub fn cmd_copy_buffer_regions(
        &mut self,
        src: VkBuffer,
        dst: VkBuffer,
        regions: &[VkBufferCopy],
    ) {
        if regions.is_empty() {
            return;
        }
        self.flush_pending_peel_patches();
        unsafe {
            (self.device.cmd_copy_buffer)(
                self.command_buffer,
                src,
                dst,
                regions.len() as u32,
                regions.as_ptr(),
            );
        }
    }

    /// Record a `vkCmdFillBuffer` initialization (for one-time buffer setup, never decode replay loops).
    pub fn cmd_fill_buffer(&mut self, dst: VkBuffer, offset: u64, size: u64, data: u32) {
        if size == 0 {
            return;
        }
        self.flush_pending_peel_patches();
        self.recorded_fill_buffers = self.recorded_fill_buffers.saturating_add(1);
        unsafe {
            (self.device.cmd_fill_buffer)(self.command_buffer, dst, offset, size, data);
        }
    }

    /// Record a `VK_KHR_synchronization2` global memory barrier via `vkCmdPipelineBarrier2`.
    pub fn cmd_memory_barrier2(
        &mut self,
        src_stage: VkFlags64,
        src_access: VkFlags64,
        dst_stage: VkFlags64,
        dst_access: VkFlags64,
    ) {
        let barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_stage,
            src_access_mask: src_access,
            dst_stage_mask: dst_stage,
            dst_access_mask: dst_access,
        };
        let dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.device.cmd_pipeline_barrier2)(self.command_buffer, &dep);
        }
    }

    /// Record a tight compute-shader write -> compute-shader read/write dependency barrier,
    /// flushing any batched `subfmt 31` sibling `patch_epilogue` dispatches first, then invalidating
    /// the cached activation slice and resetting scratch in-flight state.
    pub fn cmd_barrier_compute_rw(&mut self) {
        self.flush_pending_peel_patches();
        self.peel_slice_cache = None;
        self.peel_patch_in_flight = false;
        self.peel_acc_ring_in_flight = 0;
        self.cmd_barrier_compute_rw_keep_peel_slice();
    }

    /// Record an internal `subfmt 31` (`slice -> dense` or `dense -> patch`) compute barrier while
    /// preserving the cached `bf16_int_peel_act_slice` key across back-to-back sibling projections.
    pub fn cmd_barrier_compute_rw_keep_peel_slice(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    #[inline]
    pub fn check_peel_slice_cached(&self, key: PeelSliceCacheKey) -> bool {
        self.peel_slice_cache == Some(key)
    }

    #[inline]
    pub fn set_peel_slice_cached(&mut self, key: Option<PeelSliceCacheKey>) {
        self.peel_slice_cache = key;
    }

    #[inline]
    pub fn peel_pending_count(&self) -> usize {
        self.peel_pending_count
    }

    #[inline]
    pub fn has_pending_peel_out_conflict(
        &self,
        b_x: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
    ) -> bool {
        for i in 0..self.peel_pending_count {
            if let Some(ref p) = self.peel_pending_patches[i] {
                let p_out = p.bindings[6];
                if p_out.0 == b_out.0 || p_out.0 == b_x.0 {
                    return true;
                }
            }
        }
        false
    }

    #[inline]
    pub fn invalidate_peel_slice_if_buf(&mut self, buf_handle: usize) {
        if self.peel_slice_cache.is_some_and(|k| k.0 == buf_handle) {
            self.flush_pending_peel_patches();
            self.peel_slice_cache = None;
        }
    }

    #[inline]
    pub fn flush_peel_scratch_if_in_flight(&mut self) {
        self.flush_pending_peel_patches();
        if self.peel_patch_in_flight {
            self.cmd_barrier_compute_rw();
        }
    }

    /// Flush all queued sibling Stage 3 (`bf16_int_peel_patch_epilogue`) dispatches behind a single
    /// `dense -> patch` compute barrier with zero inter-projection barriers between siblings.
    pub fn flush_pending_peel_patches(&mut self) {
        if self.peel_pending_count == 0 {
            return;
        }
        self.cmd_barrier_compute_rw_keep_peel_slice();
        let n = self.peel_pending_count;
        self.peel_pending_count = 0;
        for i in 0..n {
            if let Some(p) = self.peel_pending_patches[i].take() {
                self.emit_prevalidated_dispatch(
                    &p.pipeline,
                    &p.bindings,
                    p.prealloc_set,
                    &p.push_bytes,
                    p.gx,
                    p.gy,
                    1,
                );
            }
        }
        self.peel_patch_in_flight = true;
    }

    /// Enqueue a Stage 3 (`bf16_int_peel_patch_epilogue`) dispatch to execute in a barrier-free
    /// sibling batch once all back-to-back Stage 2 (`dense`) projections sharing `PeelSliceCacheKey`
    /// have been issued.
    pub fn enqueue_peel_patch(
        &mut self,
        pipeline: Arc<VulkanComputePipeline>,
        bindings: [(VkBuffer, u64, u64); 7],
        push_bytes: [u8; 36],
        gx: u32,
        gy: u32,
    ) -> Result<(), String> {
        if pipeline.storage_binding_count != 7 {
            return Err(format!(
                "descriptor binding count mismatch: passed 7, pipeline expects {}",
                pipeline.storage_binding_count
            ));
        }
        if pipeline.push_constant_bytes != 36 {
            return Err(format!(
                "push_constant byte size mismatch: passed 36, pipeline expects {}",
                pipeline.push_constant_bytes
            ));
        }
        let prealloc_set = if pipeline.uses_push_descriptors {
            if self.device.cmd_push_descriptor_set_khr.is_none() {
                return Err("pipeline requires VK_KHR_push_descriptor but fn is missing".to_string());
            }
            None
        } else {
            let ring = self
                .fallback_desc_ring
                .as_ref()
                .ok_or_else(|| "descriptor ring unavailable for non-push-descriptor pipeline".to_string())?;
            Some(ring.allocate_and_update_storage_set(pipeline.descriptor_set_layout, &bindings)?)
        };
        if self.peel_pending_count >= 4 {
            self.flush_pending_peel_patches();
        }
        let idx = self.peel_pending_count;
        self.peel_pending_patches[idx] = Some(PendingPeelPatch {
            pipeline,
            bindings,
            push_bytes,
            prealloc_set,
            gx,
            gy,
        });
        self.peel_pending_count = idx + 1;
        Ok(())
    }

    /// Acquire the next slot (`0..4`) in `bf16_peel_acc_scratch`, flushing pending patches and
    /// emitting an internal compute barrier only when wrapping all 4 slots without a barrier.
    pub fn alloc_peel_acc_ring_slot(&mut self, acc_buf_handle: usize) -> usize {
        if self.peel_acc_buf_handle != acc_buf_handle && self.peel_acc_ring_in_flight > 0 {
            self.flush_pending_peel_patches();
            self.cmd_barrier_compute_rw_keep_peel_slice();
            self.peel_patch_in_flight = false;
            self.peel_acc_ring_slot = 0;
            self.peel_acc_ring_in_flight = 0;
        }
        self.peel_acc_buf_handle = acc_buf_handle;
        if self.peel_acc_ring_in_flight >= 4 {
            self.flush_pending_peel_patches();
            self.cmd_barrier_compute_rw_keep_peel_slice();
            self.peel_patch_in_flight = false;
            self.peel_acc_ring_in_flight = 0;
        }
        let slot = (self.peel_acc_ring_slot & 3) as usize;
        self.peel_acc_ring_slot = (self.peel_acc_ring_slot + 1) & 3;
        self.peel_acc_ring_in_flight += 1;
        slot
    }

    /// Record a transfer-write -> compute-read barrier.
    pub fn cmd_barrier_transfer_to_compute(&mut self) {
        self.flush_pending_peel_patches();
        self.peel_slice_cache = None;
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    /// Record a compute-write -> transfer-read barrier.
    pub fn cmd_barrier_compute_to_transfer(&mut self) {
        self.flush_pending_peel_patches();
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT,
        );
    }

    /// Record a per-buffer `VkBufferMemoryBarrier2` transition.
    #[allow(clippy::too_many_arguments)]
    pub fn cmd_buffer_barrier2(
        &mut self,
        buffer: VkBuffer,
        offset: u64,
        size: u64,
        src_stage: VkFlags64,
        src_access: VkFlags64,
        dst_stage: VkFlags64,
        dst_access: VkFlags64,
    ) {
        self.flush_pending_peel_patches();
        let barrier = VkBufferMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: src_stage,
            src_access_mask: src_access,
            dst_stage_mask: dst_stage,
            dst_access_mask: dst_access,
            src_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            dst_queue_family_index: VK_QUEUE_FAMILY_IGNORED,
            buffer,
            offset,
            size,
        };
        let dep = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 0,
            p_memory_barriers: ptr::null(),
            buffer_memory_barrier_count: 1,
            p_buffer_memory_barriers: &barrier,
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.device.cmd_pipeline_barrier2)(self.command_buffer, &dep);
        }
    }

    /// Record a `vkCmdResetQueryPool` before writing timestamps inside the command buffer.
    pub fn cmd_reset_timestamps(
        &mut self,
        pool: &VulkanTimestampQueryPool,
        first_query: u32,
        count: u32,
    ) {
        unsafe {
            (self.device.cmd_reset_query_pool)(
                self.command_buffer,
                pool.raw_pool(),
                first_query,
                count,
            );
        }
    }

    /// Record a hardware GPU timestamp sample via `vkCmdWriteTimestamp2`.
    pub fn cmd_write_timestamp(
        &mut self,
        pool: &VulkanTimestampQueryPool,
        stage_mask2: VkFlags64,
        query_idx: u32,
    ) {
        self.flush_pending_peel_patches();
        unsafe {
            (self.device.cmd_write_timestamp2)(
                self.command_buffer,
                stage_mask2,
                pool.raw_pool(),
                query_idx,
            );
        }
    }

    fn emit_prevalidated_dispatch(
        &mut self,
        pipeline: &VulkanComputePipeline,
        buffers: &[(VkBuffer, u64, u64)],
        prealloc_set: Option<VkDescriptorSet>,
        push_constants: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) {
        unsafe {
            (self.device.cmd_bind_pipeline)(
                self.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline.pipeline,
            );
        }
        if !buffers.is_empty() {
            if let Some(set) = prealloc_set {
                unsafe {
                    (self.device.cmd_bind_descriptor_sets)(
                        self.command_buffer,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipeline.pipeline_layout,
                        0,
                        1,
                        &set,
                        0,
                        ptr::null(),
                    );
                }
            } else if let Some(push_fn) = self.device.cmd_push_descriptor_set_khr {
                let mut infos = [VkDescriptorBufferInfo {
                    buffer: VK_NULL_HANDLE,
                    offset: 0,
                    range: 0,
                }; 16];
                let mut writes = [VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: VK_NULL_HANDLE,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                }; 16];
                for (idx, &(buffer, offset, range)) in buffers.iter().enumerate() {
                    infos[idx] = VkDescriptorBufferInfo {
                        buffer,
                        offset,
                        range,
                    };
                    writes[idx].dst_binding = idx as u32;
                    writes[idx].p_buffer_info = &infos[idx] as *const VkDescriptorBufferInfo;
                }
                unsafe {
                    push_fn(
                        self.command_buffer,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipeline.pipeline_layout,
                        0,
                        buffers.len() as u32,
                        writes.as_ptr(),
                    );
                }
            }
        }
        if !push_constants.is_empty() {
            unsafe {
                (self.device.cmd_push_constants)(
                    self.command_buffer,
                    pipeline.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_constants.len() as u32,
                    push_constants.as_ptr() as *const c_void,
                );
            }
        }
        unsafe {
            (self.device.cmd_dispatch)(self.command_buffer, gx.max(1), gy.max(1), gz.max(1));
        }
        self.recorded_dispatches += 1;
    }

    /// Bind a compiled `VulkanComputePipeline`, storage buffers, and push constants, then dispatch `(gx, gy, gz)`.
    pub fn cmd_dispatch_compute(
        &mut self,
        pipeline: &VulkanComputePipeline,
        buffers: &[(VkBuffer, u64, u64)],
        push_constants: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<(), String> {
        self.flush_pending_peel_patches();
        self.cmd_dispatch_compute_peel_internal(pipeline, buffers, push_constants, gx, gy, gz)
    }

    /// Internal compute dispatch for `subfmt 31` Stage 1 (`act_slice`) and Stage 2 (`dense`) that
    /// preserves queued sibling Stage 3 (`patch_epilogue`) dispatches across `q/k/v` and `gate/up`.
    pub fn cmd_dispatch_compute_peel_internal(
        &mut self,
        pipeline: &VulkanComputePipeline,
        buffers: &[(VkBuffer, u64, u64)],
        push_constants: &[u8],
        gx: u32,
        gy: u32,
        gz: u32,
    ) -> Result<(), String> {
        if buffers.len() != pipeline.storage_binding_count as usize {
            return Err(format!(
                "descriptor binding count mismatch: passed {}, pipeline expects {}",
                buffers.len(),
                pipeline.storage_binding_count
            ));
        }
        if push_constants.len() != pipeline.push_constant_bytes as usize {
            return Err(format!(
                "push_constant byte size mismatch: passed {}, pipeline expects {}",
                push_constants.len(),
                pipeline.push_constant_bytes
            ));
        }

        unsafe {
            (self.device.cmd_bind_pipeline)(
                self.command_buffer,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline.pipeline,
            );
        }

        if !buffers.is_empty() {
            if pipeline.uses_push_descriptors {
                let push_fn = self
                    .device
                    .cmd_push_descriptor_set_khr
                    .ok_or_else(|| "pipeline requires VK_KHR_push_descriptor but fn is missing".to_string())?;
                if buffers.len() <= 16 {
                    let mut infos = [VkDescriptorBufferInfo {
                        buffer: VK_NULL_HANDLE,
                        offset: 0,
                        range: 0,
                    }; 16];
                    let mut writes = [VkWriteDescriptorSet {
                        s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                        p_next: ptr::null(),
                        dst_set: VK_NULL_HANDLE,
                        dst_binding: 0,
                        dst_array_element: 0,
                        descriptor_count: 1,
                        descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                        p_image_info: ptr::null(),
                        p_buffer_info: ptr::null(),
                        p_texel_buffer_view: ptr::null(),
                    }; 16];
                    for (idx, &(buffer, offset, range)) in buffers.iter().enumerate() {
                        infos[idx] = VkDescriptorBufferInfo {
                            buffer,
                            offset,
                            range,
                        };
                        writes[idx].dst_binding = idx as u32;
                        writes[idx].p_buffer_info = &infos[idx] as *const VkDescriptorBufferInfo;
                    }
                    unsafe {
                        push_fn(
                            self.command_buffer,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipeline.pipeline_layout,
                            0,
                            buffers.len() as u32,
                            writes.as_ptr(),
                        );
                    }
                } else {
                    let infos: Vec<VkDescriptorBufferInfo> = buffers
                        .iter()
                        .map(|&(buffer, offset, range)| VkDescriptorBufferInfo {
                            buffer,
                            offset,
                            range,
                        })
                        .collect();
                    let writes: Vec<VkWriteDescriptorSet> = infos
                        .iter()
                        .enumerate()
                        .map(|(idx, info)| VkWriteDescriptorSet {
                            s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                            p_next: ptr::null(),
                            dst_set: VK_NULL_HANDLE,
                            dst_binding: idx as u32,
                            dst_array_element: 0,
                            descriptor_count: 1,
                            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                            p_image_info: ptr::null(),
                            p_buffer_info: info as *const VkDescriptorBufferInfo,
                            p_texel_buffer_view: ptr::null(),
                        })
                        .collect();
                    unsafe {
                        push_fn(
                            self.command_buffer,
                            VK_PIPELINE_BIND_POINT_COMPUTE,
                            pipeline.pipeline_layout,
                            0,
                            writes.len() as u32,
                            writes.as_ptr(),
                        );
                    }
                }
            } else {
                let ring = self
                    .fallback_desc_ring
                    .as_ref()
                    .ok_or_else(|| "descriptor ring unavailable for non-push-descriptor pipeline".to_string())?;
                let set = ring.allocate_and_update_storage_set(
                    pipeline.descriptor_set_layout,
                    buffers,
                )?;
                unsafe {
                    (self.device.cmd_bind_descriptor_sets)(
                        self.command_buffer,
                        VK_PIPELINE_BIND_POINT_COMPUTE,
                        pipeline.pipeline_layout,
                        0,
                        1,
                        &set,
                        0,
                        ptr::null(),
                    );
                }
            }
        }

        if !push_constants.is_empty() {
            unsafe {
                (self.device.cmd_push_constants)(
                    self.command_buffer,
                    pipeline.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    push_constants.len() as u32,
                    push_constants.as_ptr() as *const c_void,
                );
            }
        }

        unsafe {
            (self.device.cmd_dispatch)(self.command_buffer, gx.max(1), gy.max(1), gz.max(1));
        }
        self.recorded_dispatches += 1;
        Ok(())
    }

    /// Submit this recorded command buffer asynchronously via `vkQueueSubmit2`, optionally waiting
    /// on `wait_value` and signaling the next monotonic value on `timeline`.
    pub fn submit_timeline(
        &self,
        queue: VkQueue,
        timeline: &VulkanTimelineSemaphore,
        wait_value: Option<u64>,
    ) -> Result<u64, String> {
        self.submit_timeline_with_ext_semaphores(queue, timeline, wait_value, None, None)
    }

    /// Submit this recorded command buffer asynchronously via `vkQueueSubmit2`, chaining optional
    /// cross-API external binary semaphores (`VulkanExternalSemaphore`) alongside the monotonic
    /// `timeline` semaphore for zero-host-sync GPU-to-GPU HIP/Vulkan handoff.
    pub fn submit_timeline_with_ext_semaphores(
        &self,
        queue: VkQueue,
        timeline: &VulkanTimelineSemaphore,
        wait_value: Option<u64>,
        ext_wait: Option<&VulkanExternalSemaphore>,
        ext_signal: Option<&VulkanExternalSemaphore>,
    ) -> Result<u64, String> {
        let signal_value = timeline.reserve_next_signal_value();
        let mut wait_infos: Vec<VkSemaphoreSubmitInfo> = Vec::with_capacity(2);
        if let Some(v) = wait_value {
            wait_infos.push(VkSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                p_next: ptr::null(),
                semaphore: timeline.raw_semaphore(),
                value: v,
                stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                device_index: 0,
            });
        }
        if let Some(ew) = ext_wait {
            wait_infos.push(VkSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                p_next: ptr::null(),
                semaphore: ew.raw_semaphore(),
                value: 0,
                stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                device_index: 0,
            });
        }

        let mut signal_infos: Vec<VkSemaphoreSubmitInfo> = Vec::with_capacity(2);
        signal_infos.push(VkSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            p_next: ptr::null(),
            semaphore: timeline.raw_semaphore(),
            value: signal_value,
            stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            device_index: 0,
        });
        if let Some(es) = ext_signal {
            signal_infos.push(VkSemaphoreSubmitInfo {
                s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
                p_next: ptr::null(),
                semaphore: es.raw_semaphore(),
                value: 0,
                stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                device_index: 0,
            });
        }

        let cmd_info = VkCommandBufferSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            p_next: ptr::null(),
            command_buffer: self.command_buffer,
            device_mask: 0,
        };
        let submit = VkSubmitInfo2 {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            p_next: ptr::null(),
            flags: 0,
            wait_semaphore_info_count: wait_infos.len() as u32,
            p_wait_semaphore_infos: if wait_infos.is_empty() {
                ptr::null()
            } else {
                wait_infos.as_ptr()
            },
            command_buffer_info_count: 1,
            p_command_buffer_infos: &cmd_info,
            signal_semaphore_info_count: signal_infos.len() as u32,
            p_signal_semaphore_infos: signal_infos.as_ptr(),
        };
        vk_check(
            unsafe { (self.device.queue_submit2)(queue, 1, &submit, VK_NULL_HANDLE) },
            "vkQueueSubmit2(timeline)",
        )?;
        Ok(signal_value)
    }

    /// Submit this recorded command buffer and wait on the signaled timeline counter.
    pub fn submit_and_wait(
        &self,
        queue: VkQueue,
        timeline: &VulkanTimelineSemaphore,
    ) -> Result<u64, String> {
        let signal_val = self.submit_timeline(queue, timeline, None)?;
        timeline.wait(signal_val, u64::MAX)?;
        Ok(signal_val)
    }
}

impl Drop for VulkanCommandGraph {
    fn drop(&mut self) {
        self.fallback_desc_ring = None;
        if self.command_pool != VK_NULL_HANDLE {
            unsafe {
                if !self.command_buffer.is_null() {
                    (self.device.free_command_buffers)(
                        self.device.device,
                        self.command_pool,
                        1,
                        &self.command_buffer,
                    );
                }
                (self.device.destroy_command_pool)(
                    self.device.device,
                    self.command_pool,
                    ptr::null(),
                );
            }
        }
    }
}

// =============================================================================
// 4. Reusable `VulkanCommandGraphRing` for Pipelined Zero-Host-Wait Submissions
// =============================================================================

/// Single reusable command-buffer slot paired with its last submitted timeline value, async
/// host-callback in-flight flag, and any foreign DMA-BUF imports that must outlive GPU execution.
pub struct VulkanCommandGraphSlot {
    pub graph: VulkanCommandGraph,
    last_submit_val: u64,
    in_flight: Arc<AtomicBool>,
    retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
}

impl VulkanCommandGraphSlot {
    /// Record the timeline signal value returned by submitting `self.graph` alongside any DMA-BUF
    /// handles referenced by the recorded commands so they outlive GPU execution.
    #[inline]
    pub fn mark_submitted(
        &mut self,
        signal_val: u64,
        retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    ) {
        self.last_submit_val = signal_val;
        self.retained_dmabufs = retained_dmabufs;
    }

    /// Mark this slot in flight for an asynchronous HIP stream host-function callback, returning
    /// the shared `in_flight` flag cleared by the callback once `vkQueueSubmit2` + `wait_internal`
    /// complete on the stream worker thread.
    #[inline]
    pub fn begin_async_host_flight(&mut self) -> Arc<AtomicBool> {
        self.in_flight.store(true, Ordering::Release);
        Arc::clone(&self.in_flight)
    }
}

/// Lazily growing ring of `(VulkanCommandGraph, last_submit_val, in_flight)` slots enabling
/// zero-caller-wait pipelined command recording and submission on a single `VulkanLinearPlan`.
///
/// Exactness: A slot is never reset while `slot.in_flight == true` or
/// `timeline.completed_value() < slot.last_submit_val`. In `Drop`, all pending async host
/// callbacks are drained via `pending` Condvar BEFORE freeing `VkCommandBuffer`s / `VkCommandPool`.
pub struct VulkanCommandGraphRing {
    device: Arc<VkDeviceTable>,
    timeline: Arc<VulkanTimelineSemaphore>,
    queue_family_index: u32,
    need_descriptor_ring: bool,
    max_slots: usize,
    cursor: usize,
    slots: Vec<VulkanCommandGraphSlot>,
    pending: Arc<(Mutex<usize>, Condvar)>,
}

unsafe impl Send for VulkanCommandGraphRing {}
unsafe impl Sync for VulkanCommandGraphRing {}

impl VulkanCommandGraphRing {
    /// Create a command-graph ring pre-populated with `1` slot and able to grow up to `max_slots`.
    pub fn new(
        device: Arc<VkDeviceTable>,
        timeline: Arc<VulkanTimelineSemaphore>,
        queue_family_index: u32,
        need_descriptor_ring: bool,
        max_slots: usize,
    ) -> Result<Self, String> {
        let first = VulkanCommandGraph::new(
            Arc::clone(&device),
            queue_family_index,
            need_descriptor_ring,
        )?;
        Ok(Self {
            device,
            timeline,
            queue_family_index,
            need_descriptor_ring,
            max_slots: max_slots.max(1),
            cursor: 0,
            slots: vec![VulkanCommandGraphSlot {
                graph: first,
                last_submit_val: 0,
                in_flight: Arc::new(AtomicBool::new(false)),
                retained_dmabufs: Vec::new(),
            }],
            pending: Arc::new((Mutex::new(0usize), Condvar::new())),
        })
    }

    /// Clone the pending async-callback counter/condvar handle owned by this ring.
    #[inline]
    pub fn pending_handle(&self) -> Arc<(Mutex<usize>, Condvar)> {
        Arc::clone(&self.pending)
    }

    /// Acquire a command-graph slot safe to reset and record without disturbing in-flight GPU work
    /// or pending async HIP host-function callbacks.
    pub fn acquire_slot(&mut self) -> Result<&mut VulkanCommandGraphSlot, String> {
        loop {
            let completed = self.timeline.completed_value()?;
            let n = self.slots.len();
            for offset in 0..n {
                let idx = (self.cursor + offset) % n;
                if !self.slots[idx].in_flight.load(Ordering::Acquire)
                    && self.slots[idx].last_submit_val <= completed
                {
                    self.slots[idx].retained_dmabufs.clear();
                    self.cursor = (idx + 1) % n;
                    return Ok(&mut self.slots[idx]);
                }
            }
            if n < self.max_slots {
                let graph = VulkanCommandGraph::new(
                    Arc::clone(&self.device),
                    self.queue_family_index,
                    self.need_descriptor_ring,
                )?;
                self.slots.push(VulkanCommandGraphSlot {
                    graph,
                    last_submit_val: 0,
                    in_flight: Arc::new(AtomicBool::new(false)),
                    retained_dmabufs: Vec::new(),
                });
                let idx = self.slots.len() - 1;
                self.cursor = 0;
                return Ok(&mut self.slots[idx]);
            }
            let mut oldest_direct: Option<u64> = None;
            for slot in &self.slots {
                if !slot.in_flight.load(Ordering::Acquire) && slot.last_submit_val > completed {
                    oldest_direct = Some(match oldest_direct {
                        Some(prev) => prev.min(slot.last_submit_val),
                        None => slot.last_submit_val,
                    });
                }
            }
            if let Some(wait_val) = oldest_direct {
                self.timeline.wait(wait_val, u64::MAX)?;
            } else {
                let mut guard = self.pending.0.lock().unwrap();
                if *guard > 0 {
                    guard = self.pending.1.wait(guard).unwrap();
                    drop(guard);
                }
            }
        }
    }
}

impl Drop for VulkanCommandGraphRing {
    fn drop(&mut self) {
        let mut guard = self.pending.0.lock().unwrap();
        while *guard > 0 {
            guard = self.pending.1.wait(guard).unwrap();
        }
        drop(guard);
        let max_val = self
            .slots
            .iter()
            .map(|s| s.last_submit_val)
            .max()
            .unwrap_or(0);
        if max_val > 0 && self.timeline.completed_value().unwrap_or(0) < max_val {
            let _ = self.timeline.wait_internal(max_val, u64::MAX);
        }
    }
}

// =============================================================================
// 5. Dynamic `libamdhip64.so` Two-Tier Cross-API Stream Bridge
//    - Tier 1: `hipImportExternalSemaphore` (`OPAQUE_FD`) where driver supports it
//    - Tier 2: `hipLaunchHostFunc` + `hipStreamIsCapturing` (Linux ROCm KFD / CUDAGraph)
// =============================================================================

/// ROCm `hipExternalSemaphoreHandleTypeOpaqueFd = 1` matching `VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT = 1`.
const HIP_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD: u32 = 1;
/// ROCm `hipErrorNotSupported = 801` (`hip_runtime_api.h:190`).
const HIP_ERROR_NOT_SUPPORTED: c_int = 801;
/// ROCm `hipStreamCaptureStatusActive = 1`.
pub const HIP_STREAM_CAPTURE_STATUS_ACTIVE: c_int = 1;

const HIP_EXT_SEM_PROBE_UNPROBED: u8 = 0;
const HIP_EXT_SEM_PROBE_SUPPORTED: u8 = 1;
const HIP_EXT_SEM_PROBE_UNSUPPORTED: u8 = 2;

type HipExternalSemaphoreT = *mut c_void;
type HipHostFnT = unsafe extern "C" fn(*mut c_void);

#[repr(C)]
#[derive(Clone, Copy)]
struct HipExternalSemaphoreWin32Handle {
    handle: *mut c_void,
    name: *const c_void,
}

#[repr(C)]
#[derive(Clone, Copy)]
union HipExternalSemaphoreHandleUnion {
    fd: c_int,
    win32: HipExternalSemaphoreWin32Handle,
    nv_sci_sync_obj: *const c_void,
}

/// Exact C-ABI mirror of ROCm `hipExternalSemaphoreHandleDesc` (`hip_runtime_api.h:1497-1509`).
#[repr(C)]
struct HipExternalSemaphoreHandleDesc {
    handle_type: u32,
    handle: HipExternalSemaphoreHandleUnion,
    flags: u32,
    reserved: [u32; 16],
}

#[repr(C)]
struct HipExternalSemaphoreSignalInnerParams {
    fence_value: u64,
    nv_sci_sync_reserved: u64,
    keyed_mutex_key: u64,
    reserved: [u32; 12],
}

/// Exact C-ABI mirror of ROCm `hipExternalSemaphoreSignalParams` (`hip_runtime_api.h:1511-1527`).
#[repr(C)]
struct HipExternalSemaphoreSignalParams {
    params: HipExternalSemaphoreSignalInnerParams,
    flags: u32,
    reserved: [u32; 16],
}

#[repr(C)]
struct HipExternalSemaphoreKeyedMutexWait {
    key: u64,
    timeout_ms: u32,
}

#[repr(C)]
struct HipExternalSemaphoreWaitInnerParams {
    fence_value: u64,
    nv_sci_sync_reserved: u64,
    keyed_mutex: HipExternalSemaphoreKeyedMutexWait,
    reserved: [u32; 10],
}

/// Exact C-ABI mirror of ROCm `hipExternalSemaphoreWaitParams` (`hip_runtime_api.h:1531-1548`).
#[repr(C)]
struct HipExternalSemaphoreWaitParams {
    params: HipExternalSemaphoreWaitInnerParams,
    flags: u32,
    reserved: [u32; 16],
}

const _: () = assert!(std::mem::size_of::<HipExternalSemaphoreHandleDesc>() == 96);
const _: () = assert!(std::mem::size_of::<HipExternalSemaphoreSignalParams>() == 144);
const _: () = assert!(std::mem::size_of::<HipExternalSemaphoreWaitParams>() == 144);

type HipImportExternalSemaphoreFn = unsafe extern "C" fn(
    *mut HipExternalSemaphoreT,
    *const HipExternalSemaphoreHandleDesc,
) -> c_int;
type HipSignalExternalSemaphoresAsyncFn = unsafe extern "C" fn(
    *const HipExternalSemaphoreT,
    *const HipExternalSemaphoreSignalParams,
    u32,
    *mut c_void,
) -> c_int;
type HipWaitExternalSemaphoresAsyncFn = unsafe extern "C" fn(
    *const HipExternalSemaphoreT,
    *const HipExternalSemaphoreWaitParams,
    u32,
    *mut c_void,
) -> c_int;
type HipDestroyExternalSemaphoreFn = unsafe extern "C" fn(HipExternalSemaphoreT) -> c_int;
type HipLaunchHostFuncFn = unsafe extern "C" fn(*mut c_void, HipHostFnT, *mut c_void) -> c_int;
type HipStreamIsCapturingFn = unsafe extern "C" fn(*mut c_void, *mut c_int) -> c_int;
type HipStreamSynchronizeFn = unsafe extern "C" fn(*mut c_void) -> c_int;
type HipPointerGetAttributesFn =
    unsafe extern "C" fn(*mut crate::backends::hip::HipPointerAttributes, *const c_void) -> c_int;
type HipGetLastErrorFn = unsafe extern "C" fn() -> c_int;

#[derive(Clone, Copy)]
struct HipExtSemFns {
    import: HipImportExternalSemaphoreFn,
    signal_async: HipSignalExternalSemaphoresAsyncFn,
    wait_async: HipWaitExternalSemaphoresAsyncFn,
    destroy: HipDestroyExternalSemaphoreFn,
}

struct HipInteropApi {
    _lib: Library,
    ext_sem: Option<HipExtSemFns>,
    launch_host_func: Option<HipLaunchHostFuncFn>,
    stream_is_capturing: Option<HipStreamIsCapturingFn>,
    stream_synchronize: Option<HipStreamSynchronizeFn>,
    pointer_get_attributes: Option<HipPointerGetAttributesFn>,
    get_last_error: Option<HipGetLastErrorFn>,
}

impl HipInteropApi {
    /// Drain any thread-local sticky HIP error left behind by an expected probe failure
    /// (e.g., `hipPointerGetAttributes` on a host pointer or `hipImportExternalSemaphore` returning
    /// `hipErrorNotSupported`) so caller frameworks like PyTorch never observe a stale error.
    #[inline]
    fn clear_last_error(&self) {
        if let Some(get_err) = self.get_last_error {
            unsafe {
                let _ = get_err();
            }
        }
    }
}

unsafe impl Send for HipInteropApi {}
unsafe impl Sync for HipInteropApi {}

fn discover_loaded_hip_library_from_proc_maps() -> Option<PathBuf> {
    #[cfg(target_os = "linux")]
    {
        let maps = std::fs::read_to_string("/proc/self/maps").ok()?;
        for line in maps.lines() {
            let Some(path_str) = line.split_whitespace().last() else {
                continue;
            };
            if path_str.contains("libamdhip64.so") && Path::new(path_str).is_file() {
                return Some(PathBuf::from(path_str));
            }
        }
    }
    None
}

fn load_hip_interop_api() -> Result<&'static HipInteropApi, String> {
    static HIP_INTEROP_API: OnceLock<Result<HipInteropApi, String>> = OnceLock::new();
    HIP_INTEROP_API
        .get_or_init(|| {
            let mut candidates: Vec<String> = Vec::new();
            if let Some(mapped) = discover_loaded_hip_library_from_proc_maps() {
                candidates.push(mapped.to_string_lossy().into_owned());
            }
            candidates.push("libamdhip64.so.7".to_string());
            candidates.push("libamdhip64.so.6".to_string());
            candidates.push("libamdhip64.so".to_string());

            let mut last_err = String::new();
            for cand in &candidates {
                match unsafe { Library::new(cand) } {
                    Ok(lib) => unsafe {
                        let ext_sem = match (
                            lib.get::<HipImportExternalSemaphoreFn>(
                                b"hipImportExternalSemaphore\0",
                            ),
                            lib.get::<HipSignalExternalSemaphoresAsyncFn>(
                                b"hipSignalExternalSemaphoresAsync\0",
                            ),
                            lib.get::<HipWaitExternalSemaphoresAsyncFn>(
                                b"hipWaitExternalSemaphoresAsync\0",
                            ),
                            lib.get::<HipDestroyExternalSemaphoreFn>(
                                b"hipDestroyExternalSemaphore\0",
                            ),
                        ) {
                            (Ok(imp), Ok(sig), Ok(wt), Ok(dst)) => Some(HipExtSemFns {
                                import: *imp,
                                signal_async: *sig,
                                wait_async: *wt,
                                destroy: *dst,
                            }),
                            _ => None,
                        };
                        let launch_host_func = lib
                            .get::<HipLaunchHostFuncFn>(b"hipLaunchHostFunc\0")
                            .ok()
                            .map(|s| *s);
                        let stream_is_capturing = lib
                            .get::<HipStreamIsCapturingFn>(b"hipStreamIsCapturing\0")
                            .ok()
                            .map(|s| *s);
                        let stream_synchronize = lib
                            .get::<HipStreamSynchronizeFn>(b"hipStreamSynchronize\0")
                            .ok()
                            .map(|s| *s);
                        let pointer_get_attributes = lib
                            .get::<HipPointerGetAttributesFn>(b"hipPointerGetAttributes\0")
                            .ok()
                            .map(|s| *s);
                        let get_last_error = lib
                            .get::<HipGetLastErrorFn>(b"hipGetLastError\0")
                            .ok()
                            .map(|s| *s);
                        if ext_sem.is_some()
                            || launch_host_func.is_some()
                            || stream_synchronize.is_some()
                            || pointer_get_attributes.is_some()
                        {
                            return Ok(HipInteropApi {
                                _lib: lib,
                                ext_sem,
                                launch_host_func,
                                stream_is_capturing,
                                stream_synchronize,
                                pointer_get_attributes,
                                get_last_error,
                            });
                        }
                        last_err = format!(
                            "{} missing hip*ExternalSemaphore*, hipLaunchHostFunc, hipStreamSynchronize, and hipPointerGetAttributes symbols",
                            cand
                        );
                    },
                    Err(e) => {
                        last_err = format!("{}: {}", cand, e);
                    }
                }
            }
            Err(format!(
                "unable to load libamdhip64 interop symbols ({})",
                last_err
            ))
        })
        .as_ref()
        .map_err(Clone::clone)
}

/// Query ROCm `hipStreamIsCapturing(hip_stream)` (`0 = None`, `1 = Active`, `2 = Invalidated`).
pub fn query_hip_stream_capture_status(hip_stream: *mut c_void) -> Option<c_int> {
    let api = load_hip_interop_api().ok()?;
    let is_cap = api.stream_is_capturing?;
    let mut status: c_int = 0;
    let rc = unsafe { is_cap(hip_stream, &mut status) };
    if rc == 0 {
        Some(status)
    } else {
        api.clear_last_error();
        None
    }
}

/// Synchronize a foreign HIP stream via lazily loaded `hipStreamSynchronize`.
///
/// Cleanly returns `Ok(())` when `libamdhip64.so` is absent on the host (zero link-time ROCm
/// dependency) or when `hip_stream` is currently actively capturing a HIP graph.
pub fn sync_foreign_hip_stream(hip_stream: *mut c_void) -> Result<(), String> {
    let Ok(api) = load_hip_interop_api() else {
        return Ok(());
    };
    let Some(sync_fn) = api.stream_synchronize else {
        return Ok(());
    };
    if !hip_stream.is_null()
        && query_hip_stream_capture_status(hip_stream) == Some(HIP_STREAM_CAPTURE_STATUS_ACTIVE)
    {
        return Ok(());
    }
    let rc = unsafe { sync_fn(hip_stream) };
    if rc != 0 {
        return Err(format!("hipStreamSynchronize failed: rc={}", rc));
    }
    Ok(())
}

/// Probe whether `ptr` is a foreign HIP device or unified/managed GPU pointer via lazily loaded
/// `hipPointerGetAttributes` (returns `false` cleanly when ROCm is absent).
pub fn query_foreign_hip_device_ptr(ptr: *const c_void) -> bool {
    if ptr.is_null() {
        return false;
    }
    let Ok(api) = load_hip_interop_api() else {
        return false;
    };
    let Some(get_attr) = api.pointer_get_attributes else {
        return false;
    };
    let mut attrs = crate::backends::hip::HipPointerAttributes {
        mem_type: 0,
        device: 0,
        device_pointer: ptr::null_mut(),
        host_pointer: ptr::null_mut(),
        is_managed: 0,
        allocation_flags: 0,
    };
    let rc = unsafe { get_attr(&mut attrs, ptr) };
    if rc != 0 {
        api.clear_last_error();
        return false;
    }
    matches!(attrs.mem_type, 2 | 10 | 3 | 11)
}

#[cfg(unix)]
fn close_raw_fd_best_effort(fd: c_int) {
    if fd >= 0 {
        unsafe {
            let _ = std::fs::File::from_raw_fd(fd);
        }
    }
}

#[cfg(not(unix))]
fn close_raw_fd_best_effort(_fd: c_int) {}

enum HipImportSemError {
    NotSupported,
    Other(String),
}

fn import_vk_sem_into_hip(
    fns: &HipExtSemFns,
    vk_sem: &VulkanExternalSemaphore,
    label: &str,
) -> Result<HipExternalSemaphoreT, HipImportSemError> {
    let fd = vk_sem.export_fd().map_err(HipImportSemError::Other)?;
    let desc = HipExternalSemaphoreHandleDesc {
        handle_type: HIP_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD,
        handle: HipExternalSemaphoreHandleUnion { fd },
        flags: 0,
        reserved: [0u32; 16],
    };
    let mut hip_sem: HipExternalSemaphoreT = ptr::null_mut();
    let rc = unsafe { (fns.import)(&mut hip_sem, &desc) };
    if rc == HIP_ERROR_NOT_SUPPORTED {
        if let Ok(api) = load_hip_interop_api() {
            api.clear_last_error();
        }
        close_raw_fd_best_effort(fd);
        return Err(HipImportSemError::NotSupported);
    }
    if rc != 0 || hip_sem.is_null() {
        if let Ok(api) = load_hip_interop_api() {
            api.clear_last_error();
        }
        close_raw_fd_best_effort(fd);
        return Err(HipImportSemError::Other(format!(
            "hipImportExternalSemaphore({}) failed: rc={}",
            label, rc
        )));
    }
    Ok(hip_sem)
}

/// Persistent bidirectional `(hip_to_vk, vk_to_hip)` external binary semaphore pair exported from
/// Vulkan (`OPAQUE_FD`) and imported into ROCm/HIP for zero-host-wait GPU-to-GPU stream handoff.
struct VulkanHipSemaphorePair {
    fns: HipExtSemFns,
    vk_hip_to_vk: VulkanExternalSemaphore,
    hip_hip_to_vk: HipExternalSemaphoreT,
    vk_vk_to_hip: VulkanExternalSemaphore,
    hip_vk_to_hip: HipExternalSemaphoreT,
    last_timeline_val: u64,
}

unsafe impl Send for VulkanHipSemaphorePair {}
unsafe impl Sync for VulkanHipSemaphorePair {}

impl VulkanHipSemaphorePair {
    fn new(device: Arc<VkDeviceTable>) -> Result<Self, HipImportSemError> {
        let api = load_hip_interop_api().map_err(HipImportSemError::Other)?;
        let fns = api.ext_sem.ok_or(HipImportSemError::NotSupported)?;
        let vk_hip_to_vk = VulkanExternalSemaphore::new(
            Arc::clone(&device),
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        )
        .map_err(HipImportSemError::Other)?;
        let hip_hip_to_vk = import_vk_sem_into_hip(&fns, &vk_hip_to_vk, "hip_to_vk")?;

        let vk_vk_to_hip = match VulkanExternalSemaphore::new(
            device,
            VK_EXTERNAL_SEMAPHORE_HANDLE_TYPE_OPAQUE_FD_BIT,
        ) {
            Ok(s) => s,
            Err(e) => {
                unsafe {
                    let _ = (fns.destroy)(hip_hip_to_vk);
                }
                return Err(HipImportSemError::Other(e));
            }
        };
        let hip_vk_to_hip = match import_vk_sem_into_hip(&fns, &vk_vk_to_hip, "vk_to_hip") {
            Ok(h) => h,
            Err(e) => {
                unsafe {
                    let _ = (fns.destroy)(hip_hip_to_vk);
                }
                return Err(e);
            }
        };

        Ok(Self {
            fns,
            vk_hip_to_vk,
            hip_hip_to_vk,
            vk_vk_to_hip,
            hip_vk_to_hip,
            last_timeline_val: 0,
        })
    }
}

impl Drop for VulkanHipSemaphorePair {
    fn drop(&mut self) {
        unsafe {
            if !self.hip_hip_to_vk.is_null() {
                let _ = (self.fns.destroy)(self.hip_hip_to_vk);
            }
            if !self.hip_vk_to_hip.is_null() {
                let _ = (self.fns.destroy)(self.hip_vk_to_hip);
            }
        }
    }
}

/// Result of attempting Tier 1 (`hipImportExternalSemaphore`) GPU-to-GPU handoff.
pub enum HipExtSemSubmitOutcome {
    /// Successfully submitted with GPU-to-GPU external semaphores; carries Vulkan timeline value.
    Submitted(u64),
    /// Driver returned `hipErrorNotSupported (801)` or lacks external-semaphore symbols;
    /// callers should route to Tier 2 (`hipLaunchHostFunc`) with zero repeated probes.
    Unsupported,
}

/// Tier 1 persistent ring of `(hip_to_vk, vk_to_hip)` external semaphores guarded by a one-time
/// atomic probe (`0 = Unprobed`, `1 = Supported`, `2 = Unsupported`).
pub struct VulkanHipSemaphoreRing {
    device: Arc<VkDeviceTable>,
    timeline: Arc<VulkanTimelineSemaphore>,
    max_slots: usize,
    cursor: usize,
    probe_state: AtomicU8,
    slots: Vec<VulkanHipSemaphorePair>,
}

unsafe impl Send for VulkanHipSemaphoreRing {}
unsafe impl Sync for VulkanHipSemaphoreRing {}

impl VulkanHipSemaphoreRing {
    /// Create an empty lazy-allocated Tier 1 external semaphore ring.
    pub fn new(
        device: Arc<VkDeviceTable>,
        timeline: Arc<VulkanTimelineSemaphore>,
        max_slots: usize,
    ) -> Self {
        Self {
            device,
            timeline,
            max_slots: max_slots.max(1),
            cursor: 0,
            probe_state: AtomicU8::new(HIP_EXT_SEM_PROBE_UNPROBED),
            slots: Vec::new(),
        }
    }

    /// Return whether Tier 1 external semaphore interop has already been probed as unsupported.
    #[inline]
    pub fn is_probed_unsupported(&self) -> bool {
        self.probe_state.load(Ordering::Acquire) == HIP_EXT_SEM_PROBE_UNSUPPORTED
    }

    /// Attempt Tier 1 GPU-to-GPU `hipSignalExternalSemaphoresAsync` -> `vkQueueSubmit2` ->
    /// `hipWaitExternalSemaphoresAsync`. Transitions atomically once to `Unsupported` when ROCm
    /// returns `hipErrorNotSupported (801)` (`0` repeated semaphore/fd allocations).
    pub fn try_submit_synced_with_hip_stream(
        &mut self,
        queue: VkQueue,
        graph: &VulkanCommandGraph,
        hip_stream: *mut c_void,
    ) -> Result<HipExtSemSubmitOutcome, String> {
        if self.is_probed_unsupported() {
            return Ok(HipExtSemSubmitOutcome::Unsupported);
        }

        let slot_idx = if self.slots.len() < self.max_slots {
            match VulkanHipSemaphorePair::new(Arc::clone(&self.device)) {
                Ok(pair) => {
                    self.probe_state
                        .store(HIP_EXT_SEM_PROBE_SUPPORTED, Ordering::Release);
                    self.slots.push(pair);
                    let idx = self.slots.len() - 1;
                    self.cursor = 0;
                    idx
                }
                Err(HipImportSemError::NotSupported) => {
                    self.probe_state
                        .store(HIP_EXT_SEM_PROBE_UNSUPPORTED, Ordering::Release);
                    return Ok(HipExtSemSubmitOutcome::Unsupported);
                }
                Err(HipImportSemError::Other(e)) => return Err(e),
            }
        } else {
            let completed = self.timeline.completed_value()?;
            let n = self.slots.len();
            let mut chosen = None;
            for offset in 0..n {
                let idx = (self.cursor + offset) % n;
                if self.slots[idx].last_timeline_val <= completed {
                    chosen = Some(idx);
                    break;
                }
            }
            if let Some(idx) = chosen {
                self.cursor = (idx + 1) % n;
                idx
            } else {
                let mut oldest_idx = 0usize;
                let mut oldest_val = self.slots[0].last_timeline_val;
                for (i, s) in self.slots.iter().enumerate().skip(1) {
                    if s.last_timeline_val < oldest_val {
                        oldest_val = s.last_timeline_val;
                        oldest_idx = i;
                    }
                }
                if oldest_val > 0 {
                    self.timeline.wait(oldest_val, u64::MAX)?;
                }
                self.cursor = (oldest_idx + 1) % n;
                oldest_idx
            }
        };

        let pair = &mut self.slots[slot_idx];
        let sig_params = HipExternalSemaphoreSignalParams {
            params: HipExternalSemaphoreSignalInnerParams {
                fence_value: 0,
                nv_sci_sync_reserved: 0,
                keyed_mutex_key: 0,
                reserved: [0u32; 12],
            },
            flags: 0,
            reserved: [0u32; 16],
        };
        let rc_sig = unsafe {
            (pair.fns.signal_async)(&pair.hip_hip_to_vk, &sig_params, 1, hip_stream)
        };
        if rc_sig == HIP_ERROR_NOT_SUPPORTED {
            if let Ok(api) = load_hip_interop_api() {
                api.clear_last_error();
            }
            self.probe_state
                .store(HIP_EXT_SEM_PROBE_UNSUPPORTED, Ordering::Release);
            return Ok(HipExtSemSubmitOutcome::Unsupported);
        }
        if rc_sig != 0 {
            return Err(format!(
                "hipSignalExternalSemaphoresAsync(hip_to_vk) failed: rc={}",
                rc_sig
            ));
        }

        let signal_val = graph.submit_timeline_with_ext_semaphores(
            queue,
            &self.timeline,
            None,
            Some(&pair.vk_hip_to_vk),
            Some(&pair.vk_vk_to_hip),
        )?;

        let wait_params = HipExternalSemaphoreWaitParams {
            params: HipExternalSemaphoreWaitInnerParams {
                fence_value: 0,
                nv_sci_sync_reserved: 0,
                keyed_mutex: HipExternalSemaphoreKeyedMutexWait {
                    key: 0,
                    timeout_ms: 0,
                },
                reserved: [0u32; 10],
            },
            flags: 0,
            reserved: [0u32; 16],
        };
        let rc_wait = unsafe {
            (pair.fns.wait_async)(&pair.hip_vk_to_hip, &wait_params, 1, hip_stream)
        };
        if rc_wait != 0 {
            return Err(format!(
                "hipWaitExternalSemaphoresAsync(vk_to_hip) failed: rc={}",
                rc_wait
            ));
        }

        pair.last_timeline_val = signal_val;
        Ok(HipExtSemSubmitOutcome::Submitted(signal_val))
    }
}

impl Drop for VulkanHipSemaphoreRing {
    fn drop(&mut self) {
        let max_val = self
            .slots
            .iter()
            .map(|s| s.last_timeline_val)
            .max()
            .unwrap_or(0);
        if max_val > 0 && self.timeline.completed_value().unwrap_or(0) < max_val {
            let _ = self.timeline.wait_internal(max_val, u64::MAX);
        }
    }
}

fn submit_raw_cmd_buf_timeline(
    device: &VkDeviceTable,
    queue: VkQueue,
    command_buffer: VkCommandBuffer,
    timeline: &VulkanTimelineSemaphore,
) -> Result<u64, String> {
    let signal_value = timeline.reserve_next_signal_value();
    let signal_info = VkSemaphoreSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
        p_next: ptr::null(),
        semaphore: timeline.raw_semaphore(),
        value: signal_value,
        stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
        device_index: 0,
    };
    let cmd_info = VkCommandBufferSubmitInfo {
        s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
        p_next: ptr::null(),
        command_buffer,
        device_mask: 0,
    };
    let submit = VkSubmitInfo2 {
        s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
        p_next: ptr::null(),
        flags: 0,
        wait_semaphore_info_count: 0,
        p_wait_semaphore_infos: ptr::null(),
        command_buffer_info_count: 1,
        p_command_buffer_infos: &cmd_info,
        signal_semaphore_info_count: 1,
        p_signal_semaphore_infos: &signal_info,
    };
    vk_check(
        unsafe { (device.queue_submit2)(queue, 1, &submit, VK_NULL_HANDLE) },
        "vkQueueSubmit2(hip_host_bridge)",
    )?;
    Ok(signal_value)
}

/// Owned payload executed on ROCm's stream worker thread by `hipLaunchHostFunc` for Eager async
/// `hipStream_t` interop (`0` caller-thread host waits).
struct VulkanEagerHostTask {
    device: Arc<VkDeviceTable>,
    queue: VkQueue,
    queue_lock: Arc<Mutex<()>>,
    timeline: Arc<VulkanTimelineSemaphore>,
    queue_submits: Arc<AtomicU64>,
    command_buffer: VkCommandBuffer,
    in_flight: Arc<AtomicBool>,
    pending: Arc<(Mutex<usize>, Condvar)>,
    retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
}

unsafe extern "C" fn vulkan_eager_bridge_cb(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let task = unsafe { Box::from_raw(user_data as *mut VulkanEagerHostTask) };
    let submit_res = {
        let _qguard = task.queue_lock.lock().unwrap();
        let res = submit_raw_cmd_buf_timeline(
            &task.device,
            task.queue,
            task.command_buffer,
            &task.timeline,
        );
        if res.is_ok() {
            task.queue_submits.fetch_add(1, Ordering::Relaxed);
        }
        res
    };
    if let Ok(val) = submit_res {
        let _ = task.timeline.wait_internal(val, u64::MAX);
    }
    let VulkanEagerHostTask {
        in_flight,
        pending,
        retained_dmabufs,
        ..
    } = *task;
    drop(retained_dmabufs);
    in_flight.store(false, Ordering::Release);
    let mut guard = pending.0.lock().unwrap();
    *guard = guard.saturating_sub(1);
    pending.1.notify_all();
}

/// Enqueue a recorded `VulkanCommandGraphSlot` onto an async HIP stream via `hipLaunchHostFunc`
/// (`0` caller-thread blocking waits). Returns `Ok(true)` if enqueued, `Ok(false)` if
/// `hipLaunchHostFunc` is unavailable on this host, or `Err` on HIP driver failure.
#[allow(clippy::too_many_arguments)]
pub fn try_enqueue_hip_eager_host_bridge(
    device: Arc<VkDeviceTable>,
    queue: VkQueue,
    queue_lock: Arc<Mutex<()>>,
    timeline: Arc<VulkanTimelineSemaphore>,
    queue_submits: Arc<AtomicU64>,
    slot: &mut VulkanCommandGraphSlot,
    pending: &Arc<(Mutex<usize>, Condvar)>,
    retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    hip_stream: *mut c_void,
) -> Result<bool, String> {
    let Ok(api) = load_hip_interop_api() else {
        return Ok(false);
    };
    let Some(launch_host_func) = api.launch_host_func else {
        return Ok(false);
    };

    let in_flight = slot.begin_async_host_flight();
    {
        let mut guard = pending.0.lock().unwrap();
        *guard += 1;
    }
    let task = Box::new(VulkanEagerHostTask {
        device,
        queue,
        queue_lock,
        timeline,
        queue_submits,
        command_buffer: slot.graph.raw_command_buffer(),
        in_flight: Arc::clone(&in_flight),
        pending: Arc::clone(pending),
        retained_dmabufs,
    });
    let raw_ptr = Box::into_raw(task) as *mut c_void;
    let rc = unsafe { launch_host_func(hip_stream, vulkan_eager_bridge_cb, raw_ptr) };
    if rc != 0 {
        // Callback was never scheduled: reclaim boxed payload and clear slot/pending state cleanly.
        let _reclaimed = unsafe { Box::from_raw(raw_ptr as *mut VulkanEagerHostTask) };
        in_flight.store(false, Ordering::Release);
        let mut guard = pending.0.lock().unwrap();
        *guard = guard.saturating_sub(1);
        pending.1.notify_all();
        return Err(format!("hipLaunchHostFunc(eager) failed: rc={}", rc));
    }
    Ok(true)
}

/// Persistent reusable `VulkanCommandGraph` host-node payload retained on `VulkanLinearPlan` for
/// HIP / PyTorch `CUDAGraph` capture & multi-replay (`graph.begin(true)`, zero re-recording).
pub struct VulkanCapturedHostNode {
    device: Arc<VkDeviceTable>,
    queue: VkQueue,
    queue_lock: Arc<Mutex<()>>,
    timeline: Arc<VulkanTimelineSemaphore>,
    queue_submits: Arc<AtomicU64>,
    graph: VulkanCommandGraph,
    _retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    active_replays: (Mutex<usize>, Condvar),
    last_submit_val: AtomicU64,
}

unsafe impl Send for VulkanCapturedHostNode {}
unsafe impl Sync for VulkanCapturedHostNode {}

impl Drop for VulkanCapturedHostNode {
    fn drop(&mut self) {
        let mut guard = self.active_replays.0.lock().unwrap();
        while *guard > 0 {
            guard = self.active_replays.1.wait(guard).unwrap();
        }
        drop(guard);
        let last_val = self.last_submit_val.load(Ordering::Acquire);
        if last_val > 0 && self.timeline.completed_value().unwrap_or(0) < last_val {
            let _ = self.timeline.wait_internal(last_val, u64::MAX);
        }
    }
}

unsafe extern "C" fn vulkan_captured_replay_cb(user_data: *mut c_void) {
    if user_data.is_null() {
        return;
    }
    let node = unsafe { &*(user_data as *const VulkanCapturedHostNode) };
    {
        let mut guard = node.active_replays.0.lock().unwrap();
        *guard += 1;
    }
    let submit_res = {
        let _qguard = node.queue_lock.lock().unwrap();
        let res = submit_raw_cmd_buf_timeline(
            &node.device,
            node.queue,
            node.graph.raw_command_buffer(),
            &node.timeline,
        );
        if let Ok(val) = res {
            node.last_submit_val.store(val, Ordering::Release);
            node.queue_submits.fetch_add(1, Ordering::Relaxed);
        }
        res
    };
    if let Ok(val) = submit_res {
        let _ = node.timeline.wait_internal(val, u64::MAX);
    }
    let mut guard = node.active_replays.0.lock().unwrap();
    *guard = guard.saturating_sub(1);
    node.active_replays.1.notify_all();
}

/// Capture a reusable `VulkanCommandGraph` (`graph.begin(true)`) into an active HIP stream capture
/// (`hipStreamCaptureStatusActive == 1`) via `hipLaunchHostFunc`, returning the `Arc` owner that
/// must remain alive on `VulkanLinearPlan` for the lifetime of the captured HIP graph.
pub fn enqueue_hip_captured_host_node(
    device: Arc<VkDeviceTable>,
    queue: VkQueue,
    queue_lock: Arc<Mutex<()>>,
    timeline: Arc<VulkanTimelineSemaphore>,
    queue_submits: Arc<AtomicU64>,
    graph: VulkanCommandGraph,
    retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
    hip_stream: *mut c_void,
) -> Result<Arc<VulkanCapturedHostNode>, String> {
    let api = load_hip_interop_api()?;
    let launch_host_func = api
        .launch_host_func
        .ok_or_else(|| "hipLaunchHostFunc unavailable for HIP graph capture".to_string())?;
    let node = Arc::new(VulkanCapturedHostNode {
        device,
        queue,
        queue_lock,
        timeline,
        queue_submits,
        graph,
        _retained_dmabufs: retained_dmabufs,
        active_replays: (Mutex::new(0usize), Condvar::new()),
        last_submit_val: AtomicU64::new(0),
    });
    let raw_ptr = Arc::as_ptr(&node) as *mut c_void;
    let rc = unsafe { launch_host_func(hip_stream, vulkan_captured_replay_cb, raw_ptr) };
    if rc != 0 {
        return Err(format!("hipLaunchHostFunc(captured) failed: rc={}", rc));
    }
    Ok(node)
}
