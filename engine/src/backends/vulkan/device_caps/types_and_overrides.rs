// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Core Vulkan capability descriptors, execution tier/storage enums, memory-type maps, and
//! deterministic environment override parsing (`engine/src/backends/vulkan/device_caps/types_and_overrides.rs`).
//!
//! Used by: `execution_profile`, `physical_device_probe`, `device_creation_and_memory`,
//! `crate::backends::vulkan::{allocator, pipeline_cache, mod}`, and `crate::next_gen_runtime`.
//! Calls: `crate::backends::vulkan::loader`, `std::env::var`.

use crate::backends::vulkan::loader::*;

/// Vendor-neutral 3-tier compute execution level selected per operator family.
///
/// - `TierA`: Hardware cooperative matrix (`VK_KHR_cooperative_matrix`, dynamic `(M, N, K)`).
/// - `TierB`: Hardware packed integer dot product (`VK_KHR_shader_integer_dot_product`, `OpSDot`).
/// - `TierC`: Pure subgroup-size-agnostic Vulkan `1.3` core fallback (`8/16/32/64/128` lanes).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanTier {
    TierA,
    TierB,
    TierC,
}

impl VulkanTier {
    pub fn as_str(self) -> &'static str {
        match self {
            VulkanTier::TierA => "TierA(CoopMat)",
            VulkanTier::TierB => "TierB(IntDot)",
            VulkanTier::TierC => "TierC(Core13)",
        }
    }
}

/// Storage and 64-bit integer capability tier (`Full` desktop vs `Core13` portable fallback).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanStorageProfile {
    Full,
    Core13,
}

impl VulkanStorageProfile {
    pub fn as_str(self) -> &'static str {
        match self {
            VulkanStorageProfile::Full => "Profile_Full",
            VulkanStorageProfile::Core13 => "Profile_Core13",
        }
    }
}

/// Specialization bitmask flags passed to SPIR-V shaders via `SPEC_STORAGE_FLAGS`.
pub const VULKAN_STORAGE_FLAG_8BIT: u32 = 1 << 0;
pub const VULKAN_STORAGE_FLAG_16BIT: u32 = 1 << 1;
pub const VULKAN_STORAGE_FLAG_INT64: u32 = 1 << 2;
pub const VULKAN_STORAGE_FLAG_BDA: u32 = 1 << 3;
pub const VULKAN_STORAGE_FLAG_FLOAT16: u32 = 1 << 4;
pub const VULKAN_STORAGE_FLAG_BFLOAT16: u32 = 1 << 5;

/// Probed subgroup-scope non-saturating cooperative matrix shape `(M, N, K)` and component types.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CoopMatShape {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub a_type: i32,
    pub b_type: i32,
    pub c_type: i32,
    pub result_type: i32,
}

/// Canonical alias for [`CoopMatShape`] used by `BF16` two-plane (`subfmt 32`) capability routing.
pub type VulkanCoopMatShape = CoopMatShape;

/// Resolved Vulkan memory-type indices and primary `DEVICE_LOCAL` heap geometry.
#[derive(Clone, Copy, Debug)]
pub struct VulkanMemoryTypes {
    /// Optimal `DEVICE_LOCAL` memory type for persistent VRAM weight and scratch slabs.
    pub device_local_type_index: u32,
    /// `HOST_VISIBLE | HOST_COHERENT` (preferring `HOST_CACHED`) memory type for `ExactFunnel` `Plane-B`
    /// and D2H readbacks.
    pub host_visible_coherent_type_index: u32,
    /// Fast host-upload memory type (`HOST_VISIBLE | HOST_COHERENT`, preferring ReBAR
    /// `DEVICE_LOCAL` when present).
    pub host_upload_type_index: u32,
    /// `true` when `device_local_type_index` is directly host-mappable (UMA or full ReBAR).
    pub device_local_is_host_visible: bool,
    /// Heap index backing `device_local_type_index`.
    pub device_local_heap_index: u32,
    /// Total byte capacity reported for `device_local_heap_index`.
    pub device_local_heap_bytes: u64,
    /// Raw memory properties snapshot for arbitrary `memory_type_bits` filtering (e.g., DMA-BUF).
    pub memory_type_count: u32,
    pub memory_types: [VkMemoryType; VK_MAX_MEMORY_TYPES],
    pub memory_heap_count: u32,
    pub memory_heaps: [VkMemoryHeap; VK_MAX_MEMORY_HEAPS],
}

impl VulkanMemoryTypes {
    /// Find the first memory type index whose bit is set in `type_bits` and whose property flags
    /// contain all bits in `required_flags` (preferring `preferred_flags` when available).
    pub fn find_memory_type(
        &self,
        type_bits: u32,
        required_flags: VkFlags,
        preferred_flags: VkFlags,
    ) -> Option<u32> {
        let count = (self.memory_type_count as usize).min(VK_MAX_MEMORY_TYPES);
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.memory_types[i].property_flags;
                if (flags & required_flags) == required_flags
                    && (flags & preferred_flags) == preferred_flags
                {
                    return Some(i as u32);
                }
            }
        }
        for i in 0..count {
            if (type_bits & (1u32 << i)) != 0 {
                let flags = self.memory_types[i].property_flags;
                if (flags & required_flags) == required_flags {
                    return Some(i as u32);
                }
            }
        }
        None
    }
}

/// Complete probed hardware capability snapshot for a selected Vulkan `1.3+` physical device.
///
/// Used by: `VulkanExecProfile`, `VulkanSlabAllocator`, `VulkanPipelineCache`, and `crate::next_gen_runtime`.
/// Calls: `probe_physical_device_caps`.
#[derive(Clone, Debug)]
pub struct VulkanDeviceCaps {
    pub device_index: usize,
    pub device_name: String,
    pub vendor_id: u32,
    pub device_id: u32,
    pub device_type: u32,
    pub api_version: u32,
    pub driver_version: u32,
    pub compute_queue_family_index: u32,
    pub compute_queue_dedicated: bool,
    pub timestamp_valid_bits: u32,
    pub timestamp_period_ns: f32,
    pub max_storage_buffer_range: u32,
    pub max_push_constants_size: u32,
    pub max_compute_shared_memory_size: u32,
    pub max_compute_work_group_invocations: u32,
    pub max_compute_work_group_size: [u32; 3],
    pub max_compute_work_group_count: [u32; 3],
    pub min_storage_buffer_offset_alignment: u64,
    pub default_subgroup_size: u32,
    pub min_subgroup_size: u32,
    pub max_subgroup_size: u32,
    pub subgroup_supported_stages: u32,
    pub subgroup_supported_operations: u32,
    pub subgroup_size_control: bool,
    pub compute_full_subgroups: bool,
    pub subgroup_required_compute_stage: bool,
    pub shader_int8: bool,
    pub shader_int16: bool,
    pub shader_int64: bool,
    pub shader_float16: bool,
    pub storage_8bit: bool,
    pub storage_16bit: bool,
    pub buffer_device_address: bool,
    pub timeline_semaphore: bool,
    pub synchronization2: bool,
    pub push_descriptor: bool,
    pub max_push_descriptors: u32,
    pub integer_dot_product: bool,
    pub dot_4x8_signed_accel: bool,
    pub dot_4x8_mixed_accel: bool,
    pub dot_4x8_unsigned_accel: bool,
    pub cooperative_matrix: bool,
    pub coop_mat_compute_stage: bool,
    pub coop_mat_shapes: Vec<CoopMatShape>,
    pub shader_bfloat16_type: bool,
    pub shader_bfloat16_dot: bool,
    pub shader_bfloat16_coop_mat: bool,
    pub memory_budget: bool,
    pub external_memory_host: bool,
    pub min_imported_host_pointer_alignment: u64,
    pub external_memory_dma_buf: bool,
    pub external_memory_fd: bool,
    pub external_semaphore_fd: bool,
    pub portability_subset: bool,
    /// Probed GPU Compute Unit / SM / shader-core count (`H5`), falling back to device-type defaults.
    pub detected_compute_units: u32,
    pub enabled_extensions: Vec<String>,
    pub memory_types: VulkanMemoryTypes,
}

/// Optional deterministic environment overrides for cross-tier / cross-storage / dynamic-workgroup
/// portability audits.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct VulkanProfileOverrides {
    pub force_tier: Option<VulkanTier>,
    pub force_storage: Option<VulkanStorageProfile>,
    pub force_subgroup_size: Option<u32>,
    pub force_local_size_x: Option<u32>,
}

/// Parse optional `BITLOCK_VK_NUM_CUS` Compute Unit override (`"auto"` / `"0"` -> `None`,
/// `1..=MAX_CONFIGURABLE_COMPUTE_UNITS` -> `Some(cus)`) without altering `VulkanProfileOverrides`
/// struct literals in locked oracle tests (`H5`).
pub fn parse_env_compute_units_override() -> Result<Option<u32>, String> {
    match std::env::var("BITLOCK_VK_NUM_CUS")
        .ok()
        .map(|s| s.trim().to_ascii_lowercase())
        .as_deref()
    {
        None | Some("") | Some("auto") | Some("0") => Ok(None),
        Some(raw) => {
            let cus: u32 = raw.parse().map_err(|_| {
                format!(
                    "invalid BITLOCK_VK_NUM_CUS='{}' (expected auto or 1..={})",
                    raw,
                    crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS
                )
            })?;
            if cus == 0
                || cus > crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS
            {
                return Err(format!(
                    "unsupported BITLOCK_VK_NUM_CUS={} (expected 1..={})",
                    cus,
                    crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS
                ));
            }
            Ok(Some(cus))
        }
    }
}

/// Alias for [`VulkanProfileOverrides`] used by cross-profile and dynamic `local_size_x` harnesses.
pub type VulkanEnvOverrides = VulkanProfileOverrides;

impl VulkanProfileOverrides {
    /// Parse `BITLOCK_VULKAN_FORCE_TIER`, `BITLOCK_VULKAN_FORCE_STORAGE`, `BITLOCK_VULKAN_SUBGROUP_SIZE`,
    /// and `BITLOCK_VULKAN_LOCAL_SIZE_X`.
    pub fn from_env() -> Result<Self, String> {
        let force_tier = match std::env::var("BITLOCK_VULKAN_FORCE_TIER")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some("a") | Some("tier_a") | Some("coopmat") => Some(VulkanTier::TierA),
            Some("b") | Some("tier_b") | Some("intdot") => Some(VulkanTier::TierB),
            Some("c") | Some("tier_c") | Some("core13") => Some(VulkanTier::TierC),
            Some(other) => {
                return Err(format!(
                    "invalid BITLOCK_VULKAN_FORCE_TIER='{}' (expected auto|a|b|c)",
                    other
                ))
            }
        };

        let force_storage = match std::env::var("BITLOCK_VULKAN_FORCE_STORAGE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some("full") => Some(VulkanStorageProfile::Full),
            Some("core13") => Some(VulkanStorageProfile::Core13),
            Some(other) => {
                return Err(format!(
                    "invalid BITLOCK_VULKAN_FORCE_STORAGE='{}' (expected auto|full|core13)",
                    other
                ))
            }
        };

        let force_subgroup_size = match std::env::var("BITLOCK_VULKAN_SUBGROUP_SIZE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some(raw) => {
                let sz: u32 = raw.parse().map_err(|_| {
                    format!(
                        "invalid BITLOCK_VULKAN_SUBGROUP_SIZE='{}' (expected auto|8|16|32|64|128)",
                        raw
                    )
                })?;
                if !matches!(sz, 8 | 16 | 32 | 64 | 128) {
                    return Err(format!(
                        "unsupported BITLOCK_VULKAN_SUBGROUP_SIZE={} (expected 8, 16, 32, 64, or 128)",
                        sz
                    ));
                }
                Some(sz)
            }
        };

        let force_local_size_x = match std::env::var("BITLOCK_VULKAN_LOCAL_SIZE_X")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some(raw) => {
                let wg: u32 = raw.parse().map_err(|_| {
                    format!(
                        "invalid BITLOCK_VULKAN_LOCAL_SIZE_X='{}' (expected auto|64|128|256)",
                        raw
                    )
                })?;
                if !matches!(wg, 64 | 128 | 256) {
                    return Err(format!(
                        "unsupported BITLOCK_VULKAN_LOCAL_SIZE_X={} (expected 64, 128, or 256)",
                        wg
                    ));
                }
                Some(wg)
            }
        };

        Ok(Self {
            force_tier,
            force_storage,
            force_subgroup_size,
            force_local_size_x,
        })
    }
}

