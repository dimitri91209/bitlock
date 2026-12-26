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
//! Used by: `crate::backends::vulkan::mod` and `crate::next_gen_runtime`.
//! Calls: `crate::backends::vulkan::{loader, allocator, pipeline_cache}`.

#![allow(dead_code)]

use crate::backends::vulkan::allocator::VulkanImportedDmabuf;
use crate::backends::vulkan::loader::*;
use crate::backends::vulkan::pipeline_cache::{VulkanComputePipeline, VulkanDescriptorRing};
use std::ffi::{c_int, c_void};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};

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
pub struct VulkanCommandGraph {
    pub(super) device: Arc<VkDeviceTable>,
    command_pool: VkCommandPool,
    pub(super) command_buffer: VkCommandBuffer,
    fallback_desc_ring: Option<VulkanDescriptorRing>,
    recorded_dispatches: u32,
    recorded_fill_buffers: u32,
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
        self.recorded_fill_buffers = self.recorded_fill_buffers.saturating_add(1);
        unsafe {
            (self.device.cmd_fill_buffer)(self.command_buffer, dst, offset, size, data);
        }
    }

    /// Record a `vkCmdFillBuffer` 32-bit word fill over `[dst_offset .. dst_offset + byte_size)`.
    #[inline]
    pub fn cmd_fill_buffer_u32(
        &mut self,
        dst_buf: VkBuffer,
        dst_offset: u64,
        byte_size: u64,
        data: u32,
    ) {
        self.cmd_fill_buffer(dst_buf, dst_offset, byte_size, data);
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

    /// Record a tight compute-shader write -> compute-shader read/write dependency barrier.
    pub fn cmd_barrier_compute_rw(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    /// Record a transfer-write -> compute-read barrier.
    pub fn cmd_barrier_transfer_to_compute(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    /// Record a compute-write -> transfer-read barrier.
    pub fn cmd_barrier_compute_to_transfer(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_TRANSFER_READ_BIT,
        );
    }

    /// Record a compute-shader write -> draw-indirect read + compute-shader read/write barrier.
    pub fn cmd_barrier_compute_to_indirect(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    /// Record a graph-replay-safe compute/indirect/transfer -> transfer-write + compute-rw barrier
    /// before pre-zeroing scratch and rebuilding per-expert indirect dispatch tables.
    pub fn cmd_barrier_replay_to_transfer_and_compute(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT
                | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    /// Record a transfer-write + compute-write -> compute-rw + draw-indirect-read barrier.
    pub fn cmd_barrier_transfer_and_compute_to_compute_and_indirect(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_TRANSFER_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_TRANSFER_WRITE_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT
                | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        );
    }

    /// Record a compute-write + draw-indirect-read -> compute-rw barrier (safe before reusing
    /// self-reset indirect counters across waves or replays).
    pub fn cmd_barrier_compute_and_indirect_to_compute(&mut self) {
        self.cmd_memory_barrier2(
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        );
    }

    // Full-memory `vkCmdPipelineBarrier2` barriers are recorded via `cmd_memory_barrier2`.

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
        unsafe {
            (self.device.cmd_write_timestamp2)(
                self.command_buffer,
                stage_mask2,
                pool.raw_pool(),
                query_idx,
            );
        }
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
        self.record_compute_bind_state(pipeline, buffers, push_constants)?;
        unsafe {
            (self.device.cmd_dispatch)(self.command_buffer, gx.max(1), gy.max(1), gz.max(1));
        }
        self.recorded_dispatches += 1;
        Ok(())
    }

    fn record_compute_bind_state(
        &mut self,
        pipeline: &VulkanComputePipeline,
        buffers: &[(VkBuffer, u64, u64)],
        push_constants: &[u8],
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
        Ok(())
    }

    /// Bind a compiled `VulkanComputePipeline`, storage buffers, and push constants, then issue
    /// `vkCmdDispatchIndirect(indirect_buf, indirect_offset)` (`0`-WG safe).
    pub fn cmd_dispatch_compute_indirect(
        &mut self,
        pipeline: &Arc<VulkanComputePipeline>,
        buffers: &[(VkBuffer, u64, u64)],
        push_constants: &[u8],
        indirect_buf: VkBuffer,
        indirect_offset: u64,
    ) -> Result<(), String> {
        self.record_compute_bind_state(pipeline, buffers, push_constants)?;
        unsafe {
            (self.device.cmd_dispatch_indirect)(
                self.command_buffer,
                indirect_buf,
                indirect_offset,
            );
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

