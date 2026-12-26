// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic `libvulkan` Foreign Function Interface (`FFI`), Vulkan `1.3+` C-ABI structures, and
//! typed instance/device function dispatch tables (`engine/src/backends/vulkan/loader/`).
//!
//! Stage 1 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: loads `libvulkan.so.1`
//! (Linux), `vulkan-1.dll` (Windows), or `libMoltenVK.dylib` / `libvulkan.1.dylib` (macOS) at
//! runtime via `libloading` with zero compile-time Vulkan SDK link dependency, auto-enables
//! `VK_KHR_portability_enumeration` when advertised, and manages `VkInstance` and `VkDevice`
//! lifetimes via reference-counted `Arc` dispatch tables.
//!
//! Submodules (ordered top-to-bottom from primitive ABI types to live dispatch tables):
//! 1. `handles_and_results`: Primitive Vulkan handles, API version packing, and `VkResult` helpers.
//! 2. `constants_and_flags`: Official Vulkan `1.3`/`1.4` structure types, bitflags, and extensions.
//! 3. `device_capability_structs`: `#[repr(C)]` instance, physical-device, and feature/property structs.
//! 4. `resource_and_command_structs`: `#[repr(C)]` buffer, memory, pipeline, descriptor, command, and sync structs.
//! 5. `function_pointers`: Typed `PfnVk*` C-ABI function pointer aliases.
//! 6. `dispatch_tables`: Dynamic `VkEntryTable`, `VkInstanceTable`, and `VkDeviceTable` loaders.
//!
//! Used by: `crate::backends::vulkan::{device_caps, allocator, pipeline_cache, command_graph, mod}`
//! and `crate::next_gen_runtime`.
//! Calls: Re-exports canonical items from all 6 loader submodules.

pub mod handles_and_results;
pub mod constants_and_flags;
pub mod device_capability_structs;
pub mod resource_and_command_structs;
pub mod function_pointers;
pub mod dispatch_tables;

pub use constants_and_flags::*;
pub use device_capability_structs::*;
pub use dispatch_tables::*;
pub use function_pointers::*;
pub use handles_and_results::*;
pub use resource_and_command_structs::*;
