// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unwired `VK_KHR_external_semaphore_fd` async GPU-to-GPU handoff helpers (`A14-017`).
//!
//! Kept compiled inside `backends::vulkan::interop` so `cargo check` keeps them in sync with
//! `VulkanBackend`, `VulkanCommandGraph`, and `VulkanExternalSemaphore` without cluttering
//! `launchers.rs`.

use crate::backends::vulkan::command_graph::{VulkanCommandGraph, VulkanExternalSemaphore};
use crate::backends::vulkan::launchers::VulkanBackend;
use crate::backends::vulkan::loader::VkFlags;
use std::sync::atomic::Ordering;
use std::sync::Arc;

impl VulkanBackend {
    /// Allocate an exportable/importable `VK_KHR_external_semaphore_fd` binary semaphore.
    pub fn create_external_semaphore(
        &self,
        handle_type: VkFlags,
    ) -> Result<VulkanExternalSemaphore, String> {
        if !self.caps.external_semaphore_fd {
            return Err("VK_KHR_external_semaphore_fd not supported on this device".to_string());
        }
        VulkanExternalSemaphore::new(Arc::clone(&self.device), handle_type)
    }

    /// Submit a recorded `VulkanCommandGraph` asynchronously with optional GPU-to-GPU
    /// `VulkanExternalSemaphore` wait/signal dependencies alongside the monotonic timeline counter
    /// (`0` host blocking syncs for foreign `PtrLocation::HipDevice` DMA-BUF interop).
    pub fn submit_graph_timeline_with_ext(
        &self,
        graph: &VulkanCommandGraph,
        wait_value: Option<u64>,
        ext_wait: Option<&VulkanExternalSemaphore>,
        ext_signal: Option<&VulkanExternalSemaphore>,
    ) -> Result<u64, String> {
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline_with_ext_semaphores(
            self.compute_queue,
            &self.timeline,
            wait_value,
            ext_wait,
            ext_signal,
        )?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        Ok(val)
    }
}
