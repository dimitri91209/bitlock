// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unwired per-buffer `VkBufferMemoryBarrier2` sync2 barrier helper (`A14-009`).
//!
//! Kept compiled inside `backends::vulkan::interop` so `cargo check` keeps it in sync with
//! `VulkanCommandGraph` without cluttering `command_graph.rs`.

use crate::backends::vulkan::command_graph::VulkanCommandGraph;
use crate::backends::vulkan::loader::*;
use std::ptr;

impl VulkanCommandGraph {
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
}
