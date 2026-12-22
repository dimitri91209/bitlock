// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unwired Vulkan `1.3+` interop and fine-grained synchronization building blocks
//! (`engine/src/backends/vulkan/interop/`).
//!
//! These modules are intentionally kept inside the crate so `cargo check` continuously
//! type-checks them against `VulkanSlabAllocator`, `VulkanCommandGraph`, and `VulkanBackend`
//! (zero silent bit-rot), while keeping `#![allow(dead_code)]` scoped strictly here rather than
//! mixed into active runtime paths:
//! - `external_memory_host`: `VK_EXT_external_memory_host` zero-copy host pointer import (`A14-002`).
//! - `external_semaphore`: `VK_KHR_external_semaphore_fd` async GPU-to-GPU interop (`A14-017`).
//! - `sync2_barriers`: per-buffer `VkBufferMemoryBarrier2` sync2 transitions (`A14-009`).
//!
//! Used by: Reserved for future zero-copy host/foreign-GPU interop and per-buffer barrier passes.
//! Calls: Inherent `impl` extensions on `VulkanMappedHostBuffer`, `VulkanBackend`, `VulkanCommandGraph`.

#![allow(dead_code)]

pub mod external_memory_host;
pub mod external_semaphore;
pub mod sync2_barriers;
