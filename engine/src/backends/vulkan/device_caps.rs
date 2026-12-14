// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Physical device scoring, Vulkan `1.3+` feature and extension probing, cooperative-matrix shape
//! enumeration, deterministic 3-tier `VulkanExecProfile` construction, and live `mem_info()` queries
//! (`engine/src/backends/vulkan/device_caps.rs`).
//!
//! Stage 2 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: scores available physical
//! devices (`Discrete > Integrated > Virtual > CPU`, overridable via `LSI4_VULKAN_DEVICE`), probes
//! core `1.3` and KHR/EXT capabilities (`subgroupSizeControl`, `shaderIntegerDotProduct`,
//! `VK_KHR_cooperative_matrix`, `VK_KHR_shader_bfloat16`, `8bit`/`16bit_storage`, `shaderInt8`/`16`/`64`,
//! `bufferDeviceAddress`, `timelineSemaphore`, `synchronization2`, `push_descriptor`, `external_memory_*`,
//! `memory_budget`), selects an optimal compute queue family and memory types, creates the logical
//! `VkDevice`, and builds an immutable `VulkanExecProfile` honoring deterministic verification overrides
//! (`LSI4_VULKAN_FORCE_TIER`, `LSI4_VULKAN_FORCE_STORAGE`, `LSI4_VULKAN_SUBGROUP_SIZE`,
//! `LSI4_VULKAN_LOCAL_SIZE_X`).
//!
//! Used by: `crate::backends::vulkan::{allocator, pipeline_cache, command_graph, launchers, mod}`.
//! Calls: `crate::backends::vulkan::loader`.

use crate::backends::vulkan::loader::*;
use std::collections::HashSet;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::Arc;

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
/// Used by: `VulkanExecProfile`, `VulkanSlabAllocator`, `VulkanPipelineCache`, and `VulkanBackend`.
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

/// Alias for [`VulkanProfileOverrides`] used by cross-profile and dynamic `local_size_x` harnesses.
pub type VulkanEnvOverrides = VulkanProfileOverrides;

impl VulkanProfileOverrides {
    /// Parse `LSI4_VULKAN_FORCE_TIER`, `LSI4_VULKAN_FORCE_STORAGE`, `LSI4_VULKAN_SUBGROUP_SIZE`,
    /// and `LSI4_VULKAN_LOCAL_SIZE_X`.
    pub fn from_env() -> Result<Self, String> {
        let force_tier = match std::env::var("LSI4_VULKAN_FORCE_TIER")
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
                    "invalid LSI4_VULKAN_FORCE_TIER='{}' (expected auto|a|b|c)",
                    other
                ))
            }
        };

        let force_storage = match std::env::var("LSI4_VULKAN_FORCE_STORAGE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some("full") => Some(VulkanStorageProfile::Full),
            Some("core13") => Some(VulkanStorageProfile::Core13),
            Some(other) => {
                return Err(format!(
                    "invalid LSI4_VULKAN_FORCE_STORAGE='{}' (expected auto|full|core13)",
                    other
                ))
            }
        };

        let force_subgroup_size = match std::env::var("LSI4_VULKAN_SUBGROUP_SIZE")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some(raw) => {
                let sz: u32 = raw.parse().map_err(|_| {
                    format!(
                        "invalid LSI4_VULKAN_SUBGROUP_SIZE='{}' (expected auto|8|16|32|64|128)",
                        raw
                    )
                })?;
                if !matches!(sz, 8 | 16 | 32 | 64 | 128) {
                    return Err(format!(
                        "unsupported LSI4_VULKAN_SUBGROUP_SIZE={} (expected 8, 16, 32, 64, or 128)",
                        sz
                    ));
                }
                Some(sz)
            }
        };

        let force_local_size_x = match std::env::var("LSI4_VULKAN_LOCAL_SIZE_X")
            .ok()
            .map(|s| s.trim().to_ascii_lowercase())
            .as_deref()
        {
            None | Some("") | Some("auto") => None,
            Some(raw) => {
                let wg: u32 = raw.parse().map_err(|_| {
                    format!(
                        "invalid LSI4_VULKAN_LOCAL_SIZE_X='{}' (expected auto|64|128|256)",
                        raw
                    )
                })?;
                if !matches!(wg, 64 | 128 | 256) {
                    return Err(format!(
                        "unsupported LSI4_VULKAN_LOCAL_SIZE_X={} (expected 64, 128, or 256)",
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

/// Immutable, deterministic Vulkan execution profile constructed once at device initialization.
///
/// Exactness: Routes single-token decode (`N <= 3`), prefill (`N >= 4`), storage accessors,
/// cooperative matrix `(M, N, K)` specialization constants, and subgroup-size control without
/// hardcoding any single vendor's wavefront width or matrix tile dimensions.
///
/// Used by: `VulkanPipelineCache`, `VulkanBackend`, and diagnostic verification harnesses.
/// Calls: `select_preferred_coop_shape`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct VulkanExecProfile {
    pub decode_tier: VulkanTier,
    pub prefill_int_tier: VulkanTier,
    pub prefill_fp16_tier: VulkanTier,
    pub prefill_bf16_tier: VulkanTier,
    pub storage_profile: VulkanStorageProfile,
    pub storage_flags: u32,
    pub target_subgroup_size: u32,
    pub require_subgroup_size_control: bool,
    pub default_local_size_x: u32,
    pub max_shared_mem_bytes: u32,
    pub coop_int8_shape: Option<CoopMatShape>,
    pub bf16_two_plane_coop_sint8_shape: Option<VulkanCoopMatShape>,
    pub coop_fp16_shape: Option<CoopMatShape>,
    pub coop_bf16_shape: Option<CoopMatShape>,
    pub use_push_descriptors: bool,
    pub use_bda: bool,
}

fn select_preferred_coop_shape(
    shapes: &[CoopMatShape],
    priority: &[(u32, u32, u32)],
    a_type: i32,
    b_type: i32,
    c_type: i32,
    result_type: i32,
) -> Option<CoopMatShape> {
    for &(m, n, k) in priority {
        if let Some(&hit) = shapes.iter().find(|s| {
            s.m == m
                && s.n == n
                && s.k == k
                && s.a_type == a_type
                && s.b_type == b_type
                && s.c_type == c_type
                && s.result_type == result_type
        }) {
            return Some(hit);
        }
    }
    None
}

impl VulkanExecProfile {
    /// Construct a deterministic `VulkanExecProfile` from `caps` and optional verification overrides.
    ///
    /// Host probe safeguard: When a device advertises default `subgroupSize = 64` with
    /// `VK_EXT_subgroup_size_control` supporting `minSubgroupSize <= 32 <= maxSubgroupSize` (such as
    /// Mesa RADV `GFX1201`), pins `target_subgroup_size = 32` via
    /// `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` unless overridden via
    /// `LSI4_VULKAN_SUBGROUP_SIZE`.
    pub fn from_caps_with_overrides(
        caps: &VulkanDeviceCaps,
        overrides: VulkanProfileOverrides,
    ) -> Result<Self, String> {
        const INT8_PRIORITY: &[(u32, u32, u32)] = &[
            (16, 16, 32),
            (16, 16, 16),
            (8, 16, 32),
            (8, 8, 32),
            (8, 16, 16),
        ];
        const FP16_PRIORITY: &[(u32, u32, u32)] = &[(16, 16, 16), (8, 16, 16), (8, 8, 16)];
        const BF16_PRIORITY: &[(u32, u32, u32)] = &[(16, 16, 16), (8, 16, 16)];

        let hw_coop_int8 = if caps.cooperative_matrix && caps.coop_mat_compute_stage {
            select_preferred_coop_shape(
                &caps.coop_mat_shapes,
                INT8_PRIORITY,
                VK_COMPONENT_TYPE_SINT8_KHR,
                VK_COMPONENT_TYPE_SINT8_KHR,
                VK_COMPONENT_TYPE_SINT32_KHR,
                VK_COMPONENT_TYPE_SINT32_KHR,
            )
        } else {
            None
        };
        let hw_coop_fp16 = if caps.cooperative_matrix && caps.coop_mat_compute_stage {
            select_preferred_coop_shape(
                &caps.coop_mat_shapes,
                FP16_PRIORITY,
                VK_COMPONENT_TYPE_FLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR,
            )
        } else {
            None
        };
        let hw_coop_bf16 = if caps.cooperative_matrix
            && caps.coop_mat_compute_stage
            && caps.shader_bfloat16_type
            && caps.shader_bfloat16_coop_mat
        {
            select_preferred_coop_shape(
                &caps.coop_mat_shapes,
                BF16_PRIORITY,
                VK_COMPONENT_TYPE_BFLOAT16_KHR,
                VK_COMPONENT_TYPE_BFLOAT16_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR,
                VK_COMPONENT_TYPE_FLOAT32_KHR,
            )
        } else {
            None
        };

        let hw_intdot = caps.integer_dot_product
            && caps.dot_4x8_signed_accel
            && caps.dot_4x8_mixed_accel
            && caps.dot_4x8_unsigned_accel;

        let (decode_tier, prefill_int_tier, prefill_fp16_tier, prefill_bf16_tier) =
            match overrides.force_tier {
                None => {
                    let dec = if hw_intdot {
                        VulkanTier::TierB
                    } else {
                        VulkanTier::TierC
                    };
                    let pre_int = if hw_coop_int8.is_some() {
                        VulkanTier::TierA
                    } else {
                        dec
                    };
                    let pre_fp16 = if hw_coop_fp16.is_some() {
                        VulkanTier::TierA
                    } else {
                        dec
                    };
                    let pre_bf16 = if hw_coop_bf16.is_some() || hw_coop_int8.is_some() {
                        VulkanTier::TierA
                    } else {
                        dec
                    };
                    (dec, pre_int, pre_fp16, pre_bf16)
                }
                Some(VulkanTier::TierA) => {
                    if hw_coop_int8.is_none() && hw_coop_fp16.is_none() && hw_coop_bf16.is_none() {
                        return Err(format!(
                            "LSI4_VULKAN_FORCE_TIER=a requested, but '{}' has no supported VK_KHR_cooperative_matrix shapes",
                            caps.device_name
                        ));
                    }
                    let dec = if hw_intdot {
                        VulkanTier::TierB
                    } else {
                        VulkanTier::TierC
                    };
                    (
                        dec,
                        if hw_coop_int8.is_some() {
                            VulkanTier::TierA
                        } else {
                            dec
                        },
                        if hw_coop_fp16.is_some() {
                            VulkanTier::TierA
                        } else {
                            dec
                        },
                        if hw_coop_bf16.is_some() || hw_coop_int8.is_some() {
                            VulkanTier::TierA
                        } else {
                            dec
                        },
                    )
                }
                Some(VulkanTier::TierB) => {
                    if !hw_intdot {
                        return Err(format!(
                            "LSI4_VULKAN_FORCE_TIER=b requested, but '{}' lacks accelerated 4x8 integer dot product",
                            caps.device_name
                        ));
                    }
                    (
                        VulkanTier::TierB,
                        VulkanTier::TierB,
                        VulkanTier::TierB,
                        VulkanTier::TierB,
                    )
                }
                Some(VulkanTier::TierC) => (
                    VulkanTier::TierC,
                    VulkanTier::TierC,
                    VulkanTier::TierC,
                    VulkanTier::TierC,
                ),
            };

        let hw_full_storage = caps.storage_8bit
            && caps.storage_16bit
            && caps.shader_int8
            && caps.shader_int16
            && caps.shader_int64
            && caps.buffer_device_address;

        let storage_profile = match overrides.force_storage {
            None => {
                if hw_full_storage {
                    VulkanStorageProfile::Full
                } else {
                    VulkanStorageProfile::Core13
                }
            }
            Some(VulkanStorageProfile::Full) => {
                if !hw_full_storage {
                    return Err(format!(
                        "LSI4_VULKAN_FORCE_STORAGE=full requested, but '{}' lacks full 8b/16b/i64/BDA storage features",
                        caps.device_name
                    ));
                }
                VulkanStorageProfile::Full
            }
            Some(VulkanStorageProfile::Core13) => VulkanStorageProfile::Core13,
        };

        let mut storage_flags = 0u32;
        if storage_profile == VulkanStorageProfile::Full {
            if caps.storage_8bit && caps.shader_int8 {
                storage_flags |= VULKAN_STORAGE_FLAG_8BIT;
            }
            if caps.storage_16bit && caps.shader_int16 {
                storage_flags |= VULKAN_STORAGE_FLAG_16BIT;
            }
            if caps.shader_int64 {
                storage_flags |= VULKAN_STORAGE_FLAG_INT64;
            }
            if caps.buffer_device_address {
                storage_flags |= VULKAN_STORAGE_FLAG_BDA;
            }
            if caps.shader_float16 {
                storage_flags |= VULKAN_STORAGE_FLAG_FLOAT16;
            }
            if caps.shader_bfloat16_type {
                storage_flags |= VULKAN_STORAGE_FLAG_BFLOAT16;
            }
        }

        // Verify required compute-stage subgroup operations (`Basic | Arithmetic | Ballot | Shuffle`)
        // before launching SPIR-V shaders that rely on `OpGroupNonUniform*`.
        if (caps.subgroup_supported_stages & VK_SHADER_STAGE_COMPUTE_BIT) == 0
            || (caps.subgroup_supported_operations & VK_SUBGROUP_REQUIRED_OPS_MASK)
                != VK_SUBGROUP_REQUIRED_OPS_MASK
        {
            return Err(format!(
                "Vulkan device '{}' lacks required compute subgroup operations (stages=0x{:x}, ops=0x{:x}, need_ops=0x{:x})",
                caps.device_name,
                caps.subgroup_supported_stages,
                caps.subgroup_supported_operations,
                VK_SUBGROUP_REQUIRED_OPS_MASK
            ));
        }

        let can_pin_subgroup = caps.subgroup_size_control && caps.subgroup_required_compute_stage;
        let target_subgroup_size = if let Some(req) = overrides.force_subgroup_size {
            if (can_pin_subgroup
                && req >= caps.min_subgroup_size
                && req <= caps.max_subgroup_size)
                || req == caps.default_subgroup_size
            {
                req
            } else {
                return Err(format!(
                    "LSI4_VULKAN_SUBGROUP_SIZE={} unsupported on '{}' (default={}, range=[{}, {}], control={})",
                    req,
                    caps.device_name,
                    caps.default_subgroup_size,
                    caps.min_subgroup_size,
                    caps.max_subgroup_size,
                    can_pin_subgroup
                ));
            }
        } else if can_pin_subgroup
            && caps.min_subgroup_size <= 32
            && caps.max_subgroup_size >= 32
        {
            // Pin subgroup size to 32 when supported (for example Mesa RADV GFX1201, which
            // defaults to 64 with min=32, max=64) so Wave32 CoopMat and 16-row V3LT tiles
            // map 1:1 with zero cross-half lane waste.
            32
        } else if caps.default_subgroup_size >= 8 {
            caps.default_subgroup_size
        } else if can_pin_subgroup && caps.max_subgroup_size >= 8 {
            // Raise sub-8-lane default (e.g., 4-lane Mali/lavapipe) to >= 8 only when the ICD
            // explicitly supports pinning `requiredSubgroupSize >= 8`.
            8u32.max(caps.min_subgroup_size)
        } else {
            return Err(format!(
                "Vulkan device '{}' has subgroup_size={} (< 8) and cannot pin subgroup_size >= 8 (min={}, max={}, control={}); BitLock shaders require subgroup_size >= 8",
                caps.device_name,
                caps.default_subgroup_size,
                caps.min_subgroup_size,
                caps.max_subgroup_size,
                can_pin_subgroup
            ));
        };
        // Whenever `VK_EXT_subgroup_size_control` (`requiredSubgroupSize`) is available and
        // `target_subgroup_size` lies within `[minSubgroupSize, maxSubgroupSize]`, ALWAYS pin
        // `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` (even when equal to
        // `default_subgroup_size`) so `gl_SubgroupSize == target_subgroup_size == SPEC_SUBGROUP_SIZE`
        // (`constant_id = 3`) holds deterministically across every compute shader.
        let require_subgroup_size_control = can_pin_subgroup
            && target_subgroup_size >= caps.min_subgroup_size
            && target_subgroup_size <= caps.max_subgroup_size;

        let hw_max_wg_x = caps
            .max_compute_work_group_invocations
            .min(caps.max_compute_work_group_size[0]);
        let default_local_size_x = if let Some(req_wg) = overrides.force_local_size_x {
            if !matches!(req_wg, 64 | 128 | 256) {
                return Err(format!(
                    "unsupported LSI4_VULKAN_LOCAL_SIZE_X={} (expected 64, 128, or 256)",
                    req_wg
                ));
            }
            if req_wg > caps.max_compute_work_group_invocations
                || req_wg > caps.max_compute_work_group_size[0]
            {
                return Err(format!(
                    "LSI4_VULKAN_LOCAL_SIZE_X={} exceeds '{}' hardware workgroup limits (max_invocations={}, max_size_x={})",
                    req_wg,
                    caps.device_name,
                    caps.max_compute_work_group_invocations,
                    caps.max_compute_work_group_size[0]
                ));
            }
            if req_wg < target_subgroup_size || (req_wg % target_subgroup_size) != 0 {
                return Err(format!(
                    "LSI4_VULKAN_LOCAL_SIZE_X={} is incompatible with target_subgroup_size={} on '{}'",
                    req_wg, target_subgroup_size, caps.device_name
                ));
            }
            req_wg
        } else {
            let preferred_cap = match storage_profile {
                VulkanStorageProfile::Full => 256u32,
                VulkanStorageProfile::Core13 => 128u32,
            };
            let eff_max = hw_max_wg_x.min(preferred_cap);
            if eff_max >= 256 {
                256
            } else if eff_max >= 128 {
                128
            } else if eff_max >= 64 {
                64
            } else {
                return Err(format!(
                    "Vulkan device '{}' max compute workgroup x ({}, max_invocations={}, max_size_x={}) is below minimum 64",
                    caps.device_name,
                    hw_max_wg_x,
                    caps.max_compute_work_group_invocations,
                    caps.max_compute_work_group_size[0]
                ));
            }
        };

        let max_shared_mem_bytes = if caps.max_compute_shared_memory_size >= 32_768
            && prefill_int_tier == VulkanTier::TierA
        {
            32_768
        } else {
            16_384.min(caps.max_compute_shared_memory_size)
        };

        let bf16_two_plane_coop_sint8_shape = if storage_profile == VulkanStorageProfile::Full
            && prefill_int_tier == VulkanTier::TierA
            && caps.cooperative_matrix
            && caps.coop_mat_compute_stage
            && target_subgroup_size >= 16
            && target_subgroup_size <= 64
        {
            INT8_PRIORITY.iter().find_map(|&(m, n, k)| {
                caps.coop_mat_shapes.iter().copied().find(|s| {
                    s.m == m
                        && s.n == n
                        && s.k == k
                        && s.a_type == VK_COMPONENT_TYPE_SINT8_KHR
                        && s.b_type == VK_COMPONENT_TYPE_SINT8_KHR
                        && s.c_type == VK_COMPONENT_TYPE_SINT32_KHR
                        && s.result_type == VK_COMPONENT_TYPE_SINT32_KHR
                        && s.m.saturating_mul(s.n) <= 8 * target_subgroup_size
                })
            })
        } else {
            None
        };

        Ok(Self {
            decode_tier,
            prefill_int_tier,
            prefill_fp16_tier,
            prefill_bf16_tier,
            storage_profile,
            storage_flags,
            target_subgroup_size,
            require_subgroup_size_control,
            default_local_size_x,
            max_shared_mem_bytes,
            coop_int8_shape: if prefill_int_tier == VulkanTier::TierA {
                hw_coop_int8
            } else {
                None
            },
            bf16_two_plane_coop_sint8_shape,
            coop_fp16_shape: if prefill_fp16_tier == VulkanTier::TierA {
                hw_coop_fp16
            } else {
                None
            },
            coop_bf16_shape: if prefill_bf16_tier == VulkanTier::TierA {
                hw_coop_bf16
            } else {
                None
            },
            use_push_descriptors: caps.push_descriptor && caps.max_push_descriptors >= 8,
            use_bda: storage_profile == VulkanStorageProfile::Full && caps.buffer_device_address,
        })
    }

    /// Format a concise one-line summary of the active Vulkan device profile for diagnostics.
    pub fn summary_string(&self, caps: &VulkanDeviceCaps) -> String {
        let fmt_shape = |opt: Option<CoopMatShape>| -> String {
            match opt {
                Some(s) => format!("{}x{}x{}", s.m, s.n, s.k),
                None => "none".to_string(),
            }
        };
        format!(
            "Vulkan {}.{}.{} | {} | decode={} prefill(int={},fp16={},bf16={}) | {} | wg={} sg={}(pin={}) | cm(i8={},f16={},bf16={}) | push_desc={} bda={} dmabuf={} host_ext={}",
            vk_api_version_major(caps.api_version),
            vk_api_version_minor(caps.api_version),
            vk_api_version_patch(caps.api_version),
            caps.device_name,
            self.decode_tier.as_str(),
            self.prefill_int_tier.as_str(),
            self.prefill_fp16_tier.as_str(),
            self.prefill_bf16_tier.as_str(),
            self.storage_profile.as_str(),
            self.default_local_size_x,
            self.target_subgroup_size,
            self.require_subgroup_size_control,
            fmt_shape(self.coop_int8_shape),
            fmt_shape(self.coop_fp16_shape),
            fmt_shape(self.coop_bf16_shape),
            self.use_push_descriptors,
            self.use_bda,
            caps.external_memory_dma_buf && caps.external_memory_fd,
            caps.external_memory_host,
        )
    }

    /// Return `true` when `Tier A` `SINT8 × SINT8 -> SINT32` `VK_KHR_cooperative_matrix` shaders
    /// may execute (`Full` storage profile, `target_subgroup_size >= 32` for `32`-lane subgroup
    /// `CoopMat` staging/shuffles, and symmetric `SINT8 × SINT8` matrix operands).
    ///
    /// Used by: `VulkanBackend::profile_can_use_tier_a_int8` and `VulkanBackend::can_use_tier_a_int8`.
    /// Calls: None.
    #[inline]
    pub fn can_use_tier_a_int8(&self) -> bool {
        self.storage_profile == VulkanStorageProfile::Full
            && self.prefill_int_tier == VulkanTier::TierA
            && self.target_subgroup_size >= 32
            && self.coop_int8_shape.is_some_and(|sh| {
                sh.a_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && sh.b_type == VK_COMPONENT_TYPE_SINT8_KHR
            })
    }

    /// Return `true` when `BF16` two-plane (`subfmt 32`) `Tier A` `SINT8 × SINT8 + SINT32 -> SINT32`
    /// `VK_KHR_cooperative_matrix` shaders may execute (`Profile_Full`, `target_subgroup_size >= 16`,
    /// `max_shared_mem_bytes >= 16_384`, and `sh.m * sh.n <= 8 * target_subgroup_size`).
    ///
    /// Used by: `VulkanExecProfile::bf16_two_plane_coop_wg_subgrid` and `BF16` two-plane `Tier A` launchers.
    /// Calls: None.
    #[inline]
    pub fn can_use_bf16_two_plane_tier_a_sint8(&self) -> bool {
        self.storage_profile == VulkanStorageProfile::Full
            && self.prefill_int_tier == VulkanTier::TierA
            && self.target_subgroup_size >= 16
            && self.max_shared_mem_bytes >= 16_384
            && self.bf16_two_plane_coop_sint8_shape.is_some_and(|sh| {
                sh.a_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && sh.b_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && sh.c_type == VK_COMPONENT_TYPE_SINT32_KHR
                    && sh.result_type == VK_COMPONENT_TYPE_SINT32_KHR
                    && sh.m.saturating_mul(sh.n) <= 8 * self.target_subgroup_size
            })
    }

    /// Return `(shape, wg_mrows, wg_ncols)` matching frozen `gpu_vulkan/gemm/gemm_bf16_two_plane_sint8_coop.comp`
    /// lines `82–86` (`WG_MSUB`, `WG_NSUB`) when `can_use_bf16_two_plane_tier_a_sint8()` holds.
    ///
    /// Used by: `BF16` two-plane (`subfmt 32`) `Tier A` `CoopMat` launchers (`gemm_bf16_two_plane_dense_coop`,
    /// `funnel_pass3_bf16_two_plane_draft_coop`, `gemv_passthrough_native_bf16_two_plane_coop`).
    /// Calls: `Self::can_use_bf16_two_plane_tier_a_sint8`.
    #[inline]
    pub fn bf16_two_plane_coop_wg_subgrid(&self) -> Option<(VulkanCoopMatShape, u32, u32)> {
        if !self.can_use_bf16_two_plane_tier_a_sint8() {
            return None;
        }
        let sh = self.bf16_two_plane_coop_sint8_shape?;
        let nsg = (self.default_local_size_x / self.target_subgroup_size.max(1)).max(1);
        let wg_msub = if nsg == 16 {
            4
        } else if nsg >= 4 {
            2
        } else {
            1
        };
        let wg_nsub = if nsg == 16 || nsg == 8 {
            4
        } else if nsg >= 2 {
            2
        } else {
            1
        };
        Some((sh, wg_msub * sh.m, wg_nsub * sh.n))
    }

    /// Return `(shape, wg_mrows, wg_ncols, local_size_x)` matching Lean
    /// `rdna4_gfx1201_crossover_and_70tok_s_roofline_exact` (`L12598`): selects `local_size_x = 128`
    /// (`[32 x 32]` `2x2` subgrid, `9,728 B` SPIR-V LDS) for small batches `4 <= n_tokens <= 32`
    /// on `SG == 32` `16x16` shapes to avoid `50%` idle subgroups, and `default_local_size_x`
    /// (`256`, `[32 x 64]` `2x4` subgrid) for `n_tokens >= 33`.
    ///
    /// Used by: `BF16` two-plane (`subfmt 32`) `Tier A` `CoopMat` launchers in `launchers.rs`.
    /// Calls: `Self::can_use_bf16_two_plane_tier_a_sint8`, `Self::bf16_two_plane_coop_wg_subgrid`.
    #[inline]
    pub fn bf16_two_plane_coop_wg_subgrid_for_n(&self, n_tokens: u32) -> Option<(VulkanCoopMatShape, u32, u32, u32)> {
        let (sh, wg_mrows, wg_ncols) = self.bf16_two_plane_coop_wg_subgrid()?;
        if n_tokens <= 32
            && self.default_local_size_x == 256
            && self.target_subgroup_size == 32
            && sh.m == 16
            && sh.n == 16
        {
            // NSG = 128 / 32 = 4 -> WG_MSUB = 2, WG_NSUB = 2 -> (32, 32)
            Some((sh, 2 * sh.m, 2 * sh.n, 128))
        } else {
            Some((sh, wg_mrows, wg_ncols, self.default_local_size_x))
        }
    }

    /// Return `(shape, wg_mrows, wg_ncols, local_size_x)` for `gemm_bf16_two_plane_sint8_coop_moe.comp`
    /// (`WG_NCOLS = 16` matching `moe_bucket_routes` `16`-route work tiles 1:1 across all `5` HW
    /// SINT8 shapes, `WG_MROWS <= 64`, `LDS <= 14,784 B <= 16,384 B`, certified in
    /// `Bf16TwoPlanePrefillAndMoeCoopMat.lean::bf16_two_plane_moe_grouped_coopmat_worklist_lds_cold_and_roofline_exact`).
    #[inline]
    pub fn bf16_two_plane_moe_coop_wg_subgrid(&self) -> Option<(VulkanCoopMatShape, u32, u32, u32)> {
        if !self.can_use_bf16_two_plane_tier_a_sint8() {
            return None;
        }
        let sh = self.bf16_two_plane_coop_sint8_shape?;
        let sg = self.target_subgroup_size.max(1);
        let wg_nsub = if sh.n == 16 { 1u32 } else { 2u32 };
        let max_msub = if sh.m == 16 { 4u32 } else { 8u32 };
        let max_active_threads = (max_msub * wg_nsub).saturating_mul(sg);
        let coop_lx = self
            .default_local_size_x
            .min(max_active_threads)
            .max(sg.saturating_mul(wg_nsub));
        let nsg = (coop_lx / sg).max(1);
        let raw_msub = nsg / wg_nsub;
        let wg_msub = raw_msub.min(max_msub).max(1);
        Some((sh, wg_msub * sh.m, wg_nsub * sh.n, coop_lx))
    }
}

fn device_type_score(device_type: u32) -> i32 {
    match device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 300,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 200,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 100,
        VK_PHYSICAL_DEVICE_TYPE_CPU => 50,
        _ => 10,
    }
}

fn select_compute_queue_family(
    inst: &VkInstanceTable,
    phys: VkPhysicalDevice,
) -> Result<(u32, bool, u32), String> {
    let mut count = 0u32;
    unsafe {
        (inst.get_physical_device_queue_family_properties)(phys, &mut count, ptr::null_mut());
    }
    if count == 0 {
        return Err("Vulkan physical device exposes 0 queue families".to_string());
    }
    let mut families = vec![VkQueueFamilyProperties::default(); count as usize];
    unsafe {
        (inst.get_physical_device_queue_family_properties)(phys, &mut count, families.as_mut_ptr());
    }

    // Prefer dedicated async compute queue with timestamp support; fall back to any compute queue.
    let mut best: Option<(i32, u32, bool, u32)> = None;
    for (idx, q) in families.iter().enumerate() {
        if q.queue_count == 0 || (q.queue_flags & VK_QUEUE_COMPUTE_BIT) == 0 {
            continue;
        }
        let dedicated = (q.queue_flags & VK_QUEUE_GRAPHICS_BIT) == 0;
        let has_ts = q.timestamp_valid_bits > 0;
        let score = (if dedicated { 10 } else { 0 }) + (if has_ts { 100 } else { 0 });
        if best.map_or(true, |(bs, _, _, _)| score > bs) {
            best = Some((score, idx as u32, dedicated, q.timestamp_valid_bits));
        }
    }

    best.map(|(_, idx, ded, ts)| (idx, ded, ts))
        .ok_or_else(|| "Vulkan physical device has no VK_QUEUE_COMPUTE_BIT queue family".to_string())
}

fn resolve_memory_types(
    mem_props: &VkPhysicalDeviceMemoryProperties,
) -> Result<VulkanMemoryTypes, String> {
    let type_count = (mem_props.memory_type_count as usize).min(VK_MAX_MEMORY_TYPES);
    let heap_count = (mem_props.memory_heap_count as usize).min(VK_MAX_MEMORY_HEAPS);

    // 1. Optimal DEVICE_LOCAL memory type: prefer pure DEVICE_LOCAL (dedicated VRAM) on discrete
    //    GPUs, or DEVICE_LOCAL | HOST_VISIBLE on unified-memory / ReBAR devices.
    let mut dev_local: Option<u32> = None;
    for i in 0..type_count {
        let f = mem_props.memory_types[i].property_flags;
        if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0
            && (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) == 0
        {
            dev_local = Some(i as u32);
            break;
        }
    }
    if dev_local.is_none() {
        for i in 0..type_count {
            let f = mem_props.memory_types[i].property_flags;
            if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) != 0 {
                dev_local = Some(i as u32);
                break;
            }
        }
    }
    let device_local_type_index = dev_local.ok_or_else(|| {
        "Vulkan physical device exposes no VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT type".to_string()
    })?;

    // 2. HOST_VISIBLE | HOST_COHERENT (preferring HOST_CACHED for Plane-B & fast D2H readbacks).
    let mut host_coherent: Option<u32> = None;
    for i in 0..type_count {
        let f = mem_props.memory_types[i].property_flags;
        let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT
            | VK_MEMORY_PROPERTY_HOST_CACHED_BIT;
        if (f & want) == want {
            host_coherent = Some(i as u32);
            break;
        }
    }
    if host_coherent.is_none() {
        for i in 0..type_count {
            let f = mem_props.memory_types[i].property_flags;
            let want = VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
            if (f & want) == want {
                host_coherent = Some(i as u32);
                break;
            }
        }
    }
    let host_visible_coherent_type_index = host_coherent.ok_or_else(|| {
        "Vulkan physical device exposes no HOST_VISIBLE | HOST_COHERENT memory type".to_string()
    })?;

    // 3. Fast host upload type: prefer ReBAR DEVICE_LOCAL | HOST_VISIBLE | HOST_COHERENT if
    //    backed by a heap >= 256 MiB, else host_visible_coherent_type_index.
    let mut host_upload = host_visible_coherent_type_index;
    for i in 0..type_count {
        let mt = mem_props.memory_types[i];
        let want = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT
            | VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT
            | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT;
        if (mt.property_flags & want) == want {
            let hidx = mt.heap_index as usize;
            if hidx < heap_count && mem_props.memory_heaps[hidx].size >= 256 * 1024 * 1024 {
                host_upload = i as u32;
                break;
            }
        }
    }

    let dev_heap_idx = mem_props.memory_types[device_local_type_index as usize].heap_index;
    let dev_heap_bytes = if (dev_heap_idx as usize) < heap_count {
        mem_props.memory_heaps[dev_heap_idx as usize].size
    } else {
        0
    };
    let dev_is_host = (mem_props.memory_types[device_local_type_index as usize].property_flags
        & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)
        != 0;

    Ok(VulkanMemoryTypes {
        device_local_type_index,
        host_visible_coherent_type_index,
        host_upload_type_index: host_upload,
        device_local_is_host_visible: dev_is_host,
        device_local_heap_index: dev_heap_idx,
        device_local_heap_bytes: dev_heap_bytes,
        memory_type_count: mem_props.memory_type_count,
        memory_types: mem_props.memory_types,
        memory_heap_count: mem_props.memory_heap_count,
        memory_heaps: mem_props.memory_heaps,
    })
}

fn enumerate_device_extensions(
    inst: &VkInstanceTable,
    phys: VkPhysicalDevice,
) -> Result<HashSet<String>, String> {
    let mut count = 0u32;
    vk_check(
        unsafe {
            (inst.enumerate_device_extension_properties)(
                phys,
                ptr::null(),
                &mut count,
                ptr::null_mut(),
            )
        },
        "vkEnumerateDeviceExtensionProperties(count)",
    )?;
    let mut props = vec![VkExtensionProperties::default(); count as usize];
    if count > 0 {
        vk_check(
            unsafe {
                (inst.enumerate_device_extension_properties)(
                    phys,
                    ptr::null(),
                    &mut count,
                    props.as_mut_ptr(),
                )
            },
            "vkEnumerateDeviceExtensionProperties(list)",
        )?;
    }
    Ok(props.iter().map(VkExtensionProperties::name_str).collect())
}

/// Probe every relevant Vulkan `1.3` + KHR/EXT feature, limit, subgroup range, and cooperative
/// matrix shape on physical device `phys`.
///
/// Used by: `select_and_create_device`.
/// Calls: `vkGetPhysicalDeviceProperties2`, `vkGetPhysicalDeviceFeatures2`,
/// `vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR`, and `vkGetPhysicalDeviceMemoryProperties`.
pub fn probe_physical_device_caps(
    inst: &VkInstanceTable,
    phys: VkPhysicalDevice,
    device_index: usize,
) -> Result<VulkanDeviceCaps, String> {
    let avail_exts = enumerate_device_extensions(inst, phys)?;
    let has_ext = |name: &str| avail_exts.contains(name);

    let has_coop_ext = has_ext(EXT_KHR_COOPERATIVE_MATRIX);
    let has_bf16_ext = has_ext(EXT_KHR_SHADER_BFLOAT16);
    let has_push_desc_ext = has_ext(EXT_KHR_PUSH_DESCRIPTOR);
    let has_mem_budget_ext = has_ext(EXT_EXT_MEMORY_BUDGET);
    let has_ext_mem_host = has_ext(EXT_EXT_EXTERNAL_MEMORY_HOST);
    let has_ext_mem_dmabuf = has_ext(EXT_EXT_EXTERNAL_MEMORY_DMA_BUF);
    let has_ext_mem_fd = has_ext(EXT_KHR_EXTERNAL_MEMORY_FD);
    let has_ext_sem_fd = has_ext(EXT_KHR_EXTERNAL_SEMAPHORE_FD);
    let has_portability_subset = has_ext(EXT_KHR_PORTABILITY_SUBSET);

    // Query base properties first to confirm API version >= 1.3.
    let mut base_props = VkPhysicalDeviceProperties::default();
    unsafe {
        (inst.get_physical_device_properties)(phys, &mut base_props);
    }
    if base_props.api_version < VK_API_VERSION_1_3 {
        return Err(format!(
            "Vulkan device '{}' API version {}.{}.{} < 1.3.0",
            base_props.device_name_str(),
            vk_api_version_major(base_props.api_version),
            vk_api_version_minor(base_props.api_version),
            vk_api_version_patch(base_props.api_version)
        ));
    }

    // Build chained VkPhysicalDeviceProperties2 query.
    let mut subgroup_props = VkPhysicalDeviceSubgroupProperties::default();
    let mut sg_ctrl_props = VkPhysicalDeviceSubgroupSizeControlProperties::default();
    let mut intdot_props = VkPhysicalDeviceShaderIntegerDotProductProperties::default();
    let mut coop_props = VkPhysicalDeviceCooperativeMatrixPropertiesKHR::default();
    let mut push_desc_props = VkPhysicalDevicePushDescriptorPropertiesKHR::default();
    let mut ext_host_props = VkPhysicalDeviceExternalMemoryHostPropertiesEXT::default();

    let mut head_pnext: *mut c_void = ptr::null_mut();
    subgroup_props.p_next = head_pnext;
    head_pnext = (&mut subgroup_props as *mut _) as *mut c_void;
    sg_ctrl_props.p_next = head_pnext;
    head_pnext = (&mut sg_ctrl_props as *mut _) as *mut c_void;
    intdot_props.p_next = head_pnext;
    head_pnext = (&mut intdot_props as *mut _) as *mut c_void;
    if has_coop_ext {
        coop_props.p_next = head_pnext;
        head_pnext = (&mut coop_props as *mut _) as *mut c_void;
    }
    if has_push_desc_ext {
        push_desc_props.p_next = head_pnext;
        head_pnext = (&mut push_desc_props as *mut _) as *mut c_void;
    }
    if has_ext_mem_host {
        ext_host_props.p_next = head_pnext;
        head_pnext = (&mut ext_host_props as *mut _) as *mut c_void;
    }
    let mut props2 = VkPhysicalDeviceProperties2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2,
        p_next: head_pnext,
        properties: VkPhysicalDeviceProperties::default(),
    };
    unsafe {
        (inst.get_physical_device_properties2)(phys, &mut props2);
    }

    // Build chained VkPhysicalDeviceFeatures2 query using small, ABI-verified structs.
    let mut f_8bit = VkPhysicalDevice8BitStorageFeatures::default();
    let mut f_16bit = VkPhysicalDevice16BitStorageFeatures::default();
    let mut f_fp16_i8 = VkPhysicalDeviceShaderFloat16Int8Features::default();
    let mut f_bda = VkPhysicalDeviceBufferDeviceAddressFeatures::default();
    let mut f_timeline = VkPhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut f_sync2 = VkPhysicalDeviceSynchronization2Features::default();
    let mut f_sg_ctrl = VkPhysicalDeviceSubgroupSizeControlFeatures::default();
    let mut f_intdot = VkPhysicalDeviceShaderIntegerDotProductFeatures::default();
    let mut f_coop = VkPhysicalDeviceCooperativeMatrixFeaturesKHR::default();
    let mut f_bf16 = VkPhysicalDeviceShaderBfloat16FeaturesKHR::default();

    let mut feat_pnext: *mut c_void = ptr::null_mut();
    f_8bit.p_next = feat_pnext;
    feat_pnext = (&mut f_8bit as *mut _) as *mut c_void;
    f_16bit.p_next = feat_pnext;
    feat_pnext = (&mut f_16bit as *mut _) as *mut c_void;
    f_fp16_i8.p_next = feat_pnext;
    feat_pnext = (&mut f_fp16_i8 as *mut _) as *mut c_void;
    f_bda.p_next = feat_pnext;
    feat_pnext = (&mut f_bda as *mut _) as *mut c_void;
    f_timeline.p_next = feat_pnext;
    feat_pnext = (&mut f_timeline as *mut _) as *mut c_void;
    f_sync2.p_next = feat_pnext;
    feat_pnext = (&mut f_sync2 as *mut _) as *mut c_void;
    f_sg_ctrl.p_next = feat_pnext;
    feat_pnext = (&mut f_sg_ctrl as *mut _) as *mut c_void;
    f_intdot.p_next = feat_pnext;
    feat_pnext = (&mut f_intdot as *mut _) as *mut c_void;
    if has_coop_ext {
        f_coop.p_next = feat_pnext;
        feat_pnext = (&mut f_coop as *mut _) as *mut c_void;
    }
    if has_bf16_ext {
        f_bf16.p_next = feat_pnext;
        feat_pnext = (&mut f_bf16 as *mut _) as *mut c_void;
    }
    let mut feats2 = VkPhysicalDeviceFeatures2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2,
        p_next: feat_pnext,
        features: VkPhysicalDeviceFeatures::default(),
    };
    unsafe {
        (inst.get_physical_device_features2)(phys, &mut feats2);
    }

    // Enumerate VK_KHR_cooperative_matrix subgroup-scope non-saturating shapes.
    let mut coop_mat_shapes: Vec<CoopMatShape> = Vec::new();
    if has_coop_ext && f_coop.cooperative_matrix != 0 {
        if let Some(get_cm) = inst.get_physical_device_cooperative_matrix_properties_khr {
            let mut cm_count = 0u32;
            let rc = unsafe { get_cm(phys, &mut cm_count, ptr::null_mut()) };
            if rc == VK_SUCCESS && cm_count > 0 {
                let mut raw = vec![VkCooperativeMatrixPropertiesKHR::default(); cm_count as usize];
                let rc2 = unsafe { get_cm(phys, &mut cm_count, raw.as_mut_ptr()) };
                if rc2 == VK_SUCCESS {
                    for p in raw {
                        if p.scope == VK_SCOPE_SUBGROUP_KHR && p.saturating_accumulation == VK_FALSE
                        {
                            coop_mat_shapes.push(CoopMatShape {
                                m: p.m_size,
                                n: p.n_size,
                                k: p.k_size,
                                a_type: p.a_type,
                                b_type: p.b_type,
                                c_type: p.c_type,
                                result_type: p.result_type,
                            });
                        }
                    }
                }
            }
        }
    }

    let (compute_queue_family_index, compute_queue_dedicated, timestamp_valid_bits) =
        select_compute_queue_family(inst, phys)?;

    let mut mem_props = VkPhysicalDeviceMemoryProperties::default();
    unsafe {
        (inst.get_physical_device_memory_properties)(phys, &mut mem_props);
    }
    let memory_types = resolve_memory_types(&mem_props)?;

    // Collect optional extensions to enable on VkDeviceCreateInfo.
    let mut enabled_extensions = Vec::new();
    if has_portability_subset {
        enabled_extensions.push(EXT_KHR_PORTABILITY_SUBSET.to_string());
    }
    if has_coop_ext && f_coop.cooperative_matrix != 0 {
        enabled_extensions.push(EXT_KHR_COOPERATIVE_MATRIX.to_string());
    }
    if has_bf16_ext
        && (f_bf16.shader_bfloat16_type != 0
            || f_bf16.shader_bfloat16_dot_product != 0
            || f_bf16.shader_bfloat16_cooperative_matrix != 0)
    {
        enabled_extensions.push(EXT_KHR_SHADER_BFLOAT16.to_string());
    }
    if has_push_desc_ext {
        enabled_extensions.push(EXT_KHR_PUSH_DESCRIPTOR.to_string());
    }
    if has_mem_budget_ext {
        enabled_extensions.push(EXT_EXT_MEMORY_BUDGET.to_string());
    }
    if has_ext_mem_host {
        enabled_extensions.push(EXT_EXT_EXTERNAL_MEMORY_HOST.to_string());
    }
    if has_ext_mem_fd {
        enabled_extensions.push(EXT_KHR_EXTERNAL_MEMORY_FD.to_string());
    }
    if has_ext_mem_dmabuf && has_ext_mem_fd {
        enabled_extensions.push(EXT_EXT_EXTERNAL_MEMORY_DMA_BUF.to_string());
    }
    if has_ext_sem_fd {
        enabled_extensions.push(EXT_KHR_EXTERNAL_SEMAPHORE_FD.to_string());
    }

    let p = &props2.properties;
    Ok(VulkanDeviceCaps {
        device_index,
        device_name: p.device_name_str(),
        vendor_id: p.vendor_id,
        device_id: p.device_id,
        device_type: p.device_type,
        api_version: p.api_version,
        driver_version: p.driver_version,
        compute_queue_family_index,
        compute_queue_dedicated,
        timestamp_valid_bits,
        timestamp_period_ns: p.limits.timestamp_period,
        max_push_constants_size: p.limits.max_push_constants_size,
        max_compute_shared_memory_size: p.limits.max_compute_shared_memory_size,
        max_compute_work_group_invocations: p.limits.max_compute_work_group_invocations,
        max_compute_work_group_size: p.limits.max_compute_work_group_size,
        max_compute_work_group_count: p.limits.max_compute_work_group_count,
        min_storage_buffer_offset_alignment: p.limits.min_storage_buffer_offset_alignment,
        default_subgroup_size: subgroup_props.subgroup_size.max(1),
        min_subgroup_size: if sg_ctrl_props.min_subgroup_size > 0 {
            sg_ctrl_props.min_subgroup_size
        } else {
            subgroup_props.subgroup_size.max(1)
        },
        max_subgroup_size: if sg_ctrl_props.max_subgroup_size > 0 {
            sg_ctrl_props.max_subgroup_size
        } else {
            subgroup_props.subgroup_size.max(1)
        },
        subgroup_supported_stages: subgroup_props.supported_stages,
        subgroup_supported_operations: subgroup_props.supported_operations,
        subgroup_size_control: f_sg_ctrl.subgroup_size_control != 0,
        compute_full_subgroups: f_sg_ctrl.compute_full_subgroups != 0,
        subgroup_required_compute_stage: (sg_ctrl_props.required_subgroup_size_stages
            & VK_SHADER_STAGE_COMPUTE_BIT)
            != 0,
        shader_int8: f_fp16_i8.shader_int8 != 0,
        shader_int16: feats2.features.shader_int16 != 0,
        shader_int64: feats2.features.shader_int64 != 0,
        shader_float16: f_fp16_i8.shader_float16 != 0,
        storage_8bit: f_8bit.storage_buffer_8bit_access != 0,
        storage_16bit: f_16bit.storage_buffer_16bit_access != 0,
        buffer_device_address: f_bda.buffer_device_address != 0,
        timeline_semaphore: f_timeline.timeline_semaphore != 0,
        synchronization2: f_sync2.synchronization2 != 0,
        push_descriptor: has_push_desc_ext && push_desc_props.max_push_descriptors > 0,
        max_push_descriptors: push_desc_props.max_push_descriptors,
        integer_dot_product: f_intdot.shader_integer_dot_product != 0,
        dot_4x8_signed_accel: intdot_props.integer_dot_product_4x8bit_packed_signed_accelerated
            != 0,
        dot_4x8_mixed_accel: intdot_props
            .integer_dot_product_4x8bit_packed_mixed_signedness_accelerated
            != 0,
        dot_4x8_unsigned_accel: intdot_props.integer_dot_product_4x8bit_packed_unsigned_accelerated
            != 0,
        cooperative_matrix: has_coop_ext && f_coop.cooperative_matrix != 0,
        coop_mat_compute_stage: (coop_props.cooperative_matrix_supported_stages
            & VK_SHADER_STAGE_COMPUTE_BIT)
            != 0,
        coop_mat_shapes,
        shader_bfloat16_type: has_bf16_ext && f_bf16.shader_bfloat16_type != 0,
        shader_bfloat16_dot: has_bf16_ext && f_bf16.shader_bfloat16_dot_product != 0,
        shader_bfloat16_coop_mat: has_bf16_ext && f_bf16.shader_bfloat16_cooperative_matrix != 0,
        memory_budget: has_mem_budget_ext,
        external_memory_host: has_ext_mem_host
            && ext_host_props.min_imported_host_pointer_alignment > 0,
        min_imported_host_pointer_alignment: ext_host_props.min_imported_host_pointer_alignment,
        external_memory_dma_buf: has_ext_mem_dmabuf,
        external_memory_fd: has_ext_mem_fd,
        external_semaphore_fd: has_ext_sem_fd,
        portability_subset: has_portability_subset,
        enabled_extensions,
        memory_types,
    })
}

/// Select the best Vulkan `1.3+` physical device (honoring `LSI4_VULKAN_DEVICE`), probe its
/// capabilities, construct its logical `VkDevice` + compute `VkQueue`, and build `VulkanExecProfile`.
///
/// Used by: `VulkanBackend::new`.
/// Calls: `select_and_create_device_with_overrides`.
pub fn select_and_create_device(
    inst: &Arc<VkInstanceTable>,
) -> Result<
    (
        VkPhysicalDevice,
        Arc<VkDeviceTable>,
        VkQueue,
        VulkanDeviceCaps,
        VulkanExecProfile,
    ),
    String,
> {
    let overrides = VulkanProfileOverrides::from_env()?;
    select_and_create_device_with_overrides(inst, overrides)
}

/// Select the best Vulkan `1.3+` physical device and build its logical `VkDevice` using explicit
/// `VulkanProfileOverrides` for deterministic cross-profile and subgroup-size verification.
///
/// Used by: `select_and_create_device`, `VulkanBackend::new_with_overrides`.
/// Calls: `vkEnumeratePhysicalDevices`, `probe_physical_device_caps`, `vkCreateDevice`,
/// `VkDeviceTable::load`, and `VulkanExecProfile::from_caps_with_overrides`.
pub fn select_and_create_device_with_overrides(
    inst: &Arc<VkInstanceTable>,
    overrides: VulkanProfileOverrides,
) -> Result<
    (
        VkPhysicalDevice,
        Arc<VkDeviceTable>,
        VkQueue,
        VulkanDeviceCaps,
        VulkanExecProfile,
    ),
    String,
> {
    let mut count = 0u32;
    vk_check(
        unsafe { (inst.enumerate_physical_devices)(inst.instance, &mut count, ptr::null_mut()) },
        "vkEnumeratePhysicalDevices(count)",
    )?;
    if count == 0 {
        return Err("no Vulkan physical devices available".to_string());
    }
    let mut devices = vec![ptr::null_mut(); count as usize];
    vk_check(
        unsafe {
            (inst.enumerate_physical_devices)(inst.instance, &mut count, devices.as_mut_ptr())
        },
        "vkEnumeratePhysicalDevices(list)",
    )?;

    let env_filter = std::env::var("LSI4_VULKAN_DEVICE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());

    let mut probed: Vec<(VkPhysicalDevice, VulkanDeviceCaps)> = Vec::new();
    let mut probe_errs: Vec<String> = Vec::new();
    for (idx, &phys) in devices.iter().enumerate() {
        match probe_physical_device_caps(inst, phys, idx) {
            Ok(caps) => probed.push((phys, caps)),
            Err(e) => probe_errs.push(format!("GPU{}: {}", idx, e)),
        }
    }
    if probed.is_empty() {
        return Err(format!(
            "no compatible Vulkan 1.3+ compute device found ({})",
            probe_errs.join("; ")
        ));
    }

    let (phys, caps) = if let Some(filter) = env_filter {
        if let Ok(req_idx) = filter.parse::<usize>() {
            probed
                .into_iter()
                .find(|(_, c)| c.device_index == req_idx)
                .ok_or_else(|| {
                    format!("LSI4_VULKAN_DEVICE={} did not match any Vulkan 1.3+ device", req_idx)
                })?
        } else {
            let needle = filter.to_ascii_lowercase();
            probed
                .into_iter()
                .find(|(_, c)| c.device_name.to_ascii_lowercase().contains(&needle))
                .ok_or_else(|| {
                    format!(
                        "LSI4_VULKAN_DEVICE='{}' did not match any Vulkan 1.3+ device name",
                        filter
                    )
                })?
        }
    } else {
        probed
            .into_iter()
            .max_by_key(|(_, c)| {
                let mut score = device_type_score(c.device_type);
                if c.cooperative_matrix {
                    score += 30;
                }
                if c.integer_dot_product && c.dot_4x8_signed_accel {
                    score += 20;
                }
                if c.buffer_device_address {
                    score += 10;
                }
                (score, c.memory_types.device_local_heap_bytes)
            })
            .unwrap()
    };

    if !caps.timeline_semaphore || !caps.synchronization2 {
        return Err(format!(
            "Vulkan device '{}' missing mandatory Vulkan 1.3 timelineSemaphore ({}) or synchronization2 ({})",
            caps.device_name, caps.timeline_semaphore, caps.synchronization2
        ));
    }

    let profile = VulkanExecProfile::from_caps_with_overrides(&caps, overrides)?;

    // Enable probed core + extension features on the logical device.
    let mut base_features = VkPhysicalDeviceFeatures::default();
    base_features.shader_int16 = if caps.shader_int16 { VK_TRUE } else { VK_FALSE };
    base_features.shader_int64 = if caps.shader_int64 { VK_TRUE } else { VK_FALSE };

    let mut f_8bit = VkPhysicalDevice8BitStorageFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_8BIT_STORAGE_FEATURES,
        p_next: ptr::null_mut(),
        storage_buffer_8bit_access: if caps.storage_8bit { VK_TRUE } else { VK_FALSE },
        uniform_and_storage_buffer_8bit_access: VK_FALSE,
        storage_push_constant8: VK_FALSE,
    };
    let mut f_16bit = VkPhysicalDevice16BitStorageFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_16BIT_STORAGE_FEATURES,
        p_next: ptr::null_mut(),
        storage_buffer_16bit_access: if caps.storage_16bit { VK_TRUE } else { VK_FALSE },
        uniform_and_storage_buffer_16bit_access: VK_FALSE,
        storage_push_constant16: VK_FALSE,
        storage_input_output16: VK_FALSE,
    };
    let mut f_fp16_i8 = VkPhysicalDeviceShaderFloat16Int8Features {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_FLOAT16_INT8_FEATURES,
        p_next: ptr::null_mut(),
        shader_float16: if caps.shader_float16 { VK_TRUE } else { VK_FALSE },
        shader_int8: if caps.shader_int8 { VK_TRUE } else { VK_FALSE },
    };
    let mut f_bda = VkPhysicalDeviceBufferDeviceAddressFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_BUFFER_DEVICE_ADDRESS_FEATURES,
        p_next: ptr::null_mut(),
        buffer_device_address: if caps.buffer_device_address {
            VK_TRUE
        } else {
            VK_FALSE
        },
        buffer_device_address_capture_replay: VK_FALSE,
        buffer_device_address_multi_device: VK_FALSE,
    };
    let mut f_timeline = VkPhysicalDeviceTimelineSemaphoreFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_TIMELINE_SEMAPHORE_FEATURES,
        p_next: ptr::null_mut(),
        timeline_semaphore: VK_TRUE,
    };
    let mut f_sync2 = VkPhysicalDeviceSynchronization2Features {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SYNCHRONIZATION_2_FEATURES,
        p_next: ptr::null_mut(),
        synchronization2: VK_TRUE,
    };
    let mut f_sg_ctrl = VkPhysicalDeviceSubgroupSizeControlFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SUBGROUP_SIZE_CONTROL_FEATURES,
        p_next: ptr::null_mut(),
        subgroup_size_control: if caps.subgroup_size_control {
            VK_TRUE
        } else {
            VK_FALSE
        },
        compute_full_subgroups: if caps.compute_full_subgroups {
            VK_TRUE
        } else {
            VK_FALSE
        },
    };
    let mut f_intdot = VkPhysicalDeviceShaderIntegerDotProductFeatures {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_INTEGER_DOT_PRODUCT_FEATURES,
        p_next: ptr::null_mut(),
        shader_integer_dot_product: if caps.integer_dot_product {
            VK_TRUE
        } else {
            VK_FALSE
        },
    };
    let mut f_coop = VkPhysicalDeviceCooperativeMatrixFeaturesKHR {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_COOPERATIVE_MATRIX_FEATURES_KHR,
        p_next: ptr::null_mut(),
        cooperative_matrix: if caps.cooperative_matrix {
            VK_TRUE
        } else {
            VK_FALSE
        },
        cooperative_matrix_robust_buffer_access: VK_FALSE,
    };
    let mut f_bf16 = VkPhysicalDeviceShaderBfloat16FeaturesKHR {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_BFLOAT16_FEATURES_KHR,
        p_next: ptr::null_mut(),
        shader_bfloat16_type: if caps.shader_bfloat16_type {
            VK_TRUE
        } else {
            VK_FALSE
        },
        shader_bfloat16_dot_product: if caps.shader_bfloat16_dot {
            VK_TRUE
        } else {
            VK_FALSE
        },
        shader_bfloat16_cooperative_matrix: if caps.shader_bfloat16_coop_mat {
            VK_TRUE
        } else {
            VK_FALSE
        },
    };

    let mut pnext: *mut c_void = ptr::null_mut();
    f_8bit.p_next = pnext;
    pnext = (&mut f_8bit as *mut _) as *mut c_void;
    f_16bit.p_next = pnext;
    pnext = (&mut f_16bit as *mut _) as *mut c_void;
    f_fp16_i8.p_next = pnext;
    pnext = (&mut f_fp16_i8 as *mut _) as *mut c_void;
    f_bda.p_next = pnext;
    pnext = (&mut f_bda as *mut _) as *mut c_void;
    f_timeline.p_next = pnext;
    pnext = (&mut f_timeline as *mut _) as *mut c_void;
    f_sync2.p_next = pnext;
    pnext = (&mut f_sync2 as *mut _) as *mut c_void;
    f_sg_ctrl.p_next = pnext;
    pnext = (&mut f_sg_ctrl as *mut _) as *mut c_void;
    f_intdot.p_next = pnext;
    pnext = (&mut f_intdot as *mut _) as *mut c_void;
    if caps.cooperative_matrix {
        f_coop.p_next = pnext;
        pnext = (&mut f_coop as *mut _) as *mut c_void;
    }
    if caps.shader_bfloat16_type || caps.shader_bfloat16_dot || caps.shader_bfloat16_coop_mat {
        f_bf16.p_next = pnext;
        pnext = (&mut f_bf16 as *mut _) as *mut c_void;
    }

    let ext_cstrings: Vec<CString> = caps
        .enabled_extensions
        .iter()
        .map(|s| CString::new(s.as_str()).unwrap())
        .collect();
    let ext_ptrs: Vec<*const c_char> = ext_cstrings.iter().map(|s| s.as_ptr()).collect();

    let queue_priority = 1.0f32;
    let queue_info = VkDeviceQueueCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        p_next: ptr::null(),
        flags: 0,
        queue_family_index: caps.compute_queue_family_index,
        queue_count: 1,
        p_queue_priorities: &queue_priority,
    };
    let dev_info = VkDeviceCreateInfo {
        s_type: VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        p_next: pnext as *const c_void,
        flags: 0,
        queue_create_info_count: 1,
        p_queue_create_infos: &queue_info,
        enabled_layer_count: 0,
        pp_enabled_layer_names: ptr::null(),
        enabled_extension_count: ext_ptrs.len() as u32,
        pp_enabled_extension_names: if ext_ptrs.is_empty() {
            ptr::null()
        } else {
            ext_ptrs.as_ptr()
        },
        p_enabled_features: &base_features,
    };

    let mut raw_device: VkDevice = ptr::null_mut();
    vk_check(
        unsafe { (inst.create_device)(phys, &dev_info, ptr::null(), &mut raw_device) },
        "vkCreateDevice",
    )?;
    if raw_device.is_null() {
        return Err("vkCreateDevice returned null VkDevice".to_string());
    }

    let device = VkDeviceTable::load(Arc::clone(inst), raw_device)?;
    let mut queue: VkQueue = ptr::null_mut();
    unsafe {
        (device.get_device_queue)(device.device, caps.compute_queue_family_index, 0, &mut queue);
    }
    if queue.is_null() {
        return Err("vkGetDeviceQueue returned null VkQueue".to_string());
    }

    Ok((phys, device, queue, caps, profile))
}

/// Query live `(free_bytes, total_bytes)` on the physical device's primary `DEVICE_LOCAL` heap.
///
/// Uses `VK_EXT_memory_budget` (`VkPhysicalDeviceMemoryBudgetPropertiesEXT`) when supported,
/// falling back to `(heap_bytes, heap_bytes)` when the extension is absent.
///
/// Used by: `VulkanBackend::mem_info` and `crate::runtime::pointer_and_aux::detect_vram_max_bytes`.
/// Calls: `vkGetPhysicalDeviceMemoryProperties2`.
pub fn query_mem_info(
    inst: &VkInstanceTable,
    phys: VkPhysicalDevice,
    caps: &VulkanDeviceCaps,
) -> Result<(usize, usize), String> {
    let heap_idx = caps.memory_types.device_local_heap_index as usize;
    let total = caps.memory_types.device_local_heap_bytes;
    if total == 0 || heap_idx >= VK_MAX_MEMORY_HEAPS {
        return Err("Vulkan device reports 0-byte DEVICE_LOCAL heap".to_string());
    }
    if !caps.memory_budget {
        return Ok((total as usize, total as usize));
    }

    let mut budget = VkPhysicalDeviceMemoryBudgetPropertiesEXT::default();
    let mut mem_props2 = VkPhysicalDeviceMemoryProperties2 {
        s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_MEMORY_PROPERTIES_2,
        p_next: (&mut budget as *mut _) as *mut c_void,
        memory_properties: VkPhysicalDeviceMemoryProperties::default(),
    };
    unsafe {
        (inst.get_physical_device_memory_properties2)(phys, &mut mem_props2);
    }

    let heap_budget = budget.heap_budget[heap_idx].min(total);
    let heap_usage = budget.heap_usage[heap_idx];
    let free = if heap_budget > 0 {
        heap_budget.saturating_sub(heap_usage)
    } else {
        total.saturating_sub(heap_usage)
    };
    Ok((free as usize, total as usize))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_full_caps() -> VulkanDeviceCaps {
        VulkanDeviceCaps {
            device_index: 0,
            device_name: "Synthetic Vulkan 1.3 GPU".to_string(),
            vendor_id: 0x1002,
            device_id: 0x7550,
            device_type: VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
            api_version: (1u32 << 22) | (3u32 << 12),
            driver_version: 1,
            compute_queue_family_index: 0,
            compute_queue_dedicated: true,
            timestamp_valid_bits: 64,
            timestamp_period_ns: 10.0,
            max_push_constants_size: 128,
            max_compute_shared_memory_size: 65_536,
            max_compute_work_group_invocations: 1024,
            max_compute_work_group_size: [1024, 1024, 64],
            max_compute_work_group_count: [65_535, 65_535, 65_535],
            min_storage_buffer_offset_alignment: 16,
            default_subgroup_size: 32,
            min_subgroup_size: 32,
            max_subgroup_size: 64,
            subgroup_supported_stages: VK_SHADER_STAGE_COMPUTE_BIT,
            subgroup_supported_operations: VK_SUBGROUP_REQUIRED_OPS_MASK,
            subgroup_size_control: true,
            compute_full_subgroups: true,
            subgroup_required_compute_stage: true,
            shader_int8: true,
            shader_int16: true,
            shader_int64: true,
            shader_float16: true,
            storage_8bit: true,
            storage_16bit: true,
            buffer_device_address: true,
            timeline_semaphore: true,
            synchronization2: true,
            push_descriptor: true,
            max_push_descriptors: 32,
            integer_dot_product: true,
            dot_4x8_signed_accel: true,
            dot_4x8_mixed_accel: true,
            dot_4x8_unsigned_accel: true,
            cooperative_matrix: true,
            coop_mat_compute_stage: true,
            coop_mat_shapes: Vec::new(),
            shader_bfloat16_type: false,
            shader_bfloat16_dot: false,
            shader_bfloat16_coop_mat: false,
            memory_budget: true,
            external_memory_host: false,
            min_imported_host_pointer_alignment: 4096,
            external_memory_dma_buf: false,
            external_memory_fd: false,
            external_semaphore_fd: false,
            portability_subset: false,
            enabled_extensions: Vec::new(),
            memory_types: VulkanMemoryTypes {
                device_local_type_index: 0,
                host_visible_coherent_type_index: 1,
                host_upload_type_index: 1,
                device_local_is_host_visible: false,
                device_local_heap_index: 0,
                device_local_heap_bytes: 16 * 1024 * 1024 * 1024,
                memory_type_count: 2,
                memory_types: [VkMemoryType::default(); VK_MAX_MEMORY_TYPES],
                memory_heap_count: 1,
                memory_heaps: [VkMemoryHeap::default(); VK_MAX_MEMORY_HEAPS],
            },
        }
    }

    #[test]
    fn test_coop_bf16_requires_shader_bfloat16_type() {
        let mut caps = synthetic_full_caps();
        caps.coop_mat_shapes.push(CoopMatShape {
            m: 16,
            n: 16,
            k: 16,
            a_type: VK_COMPONENT_TYPE_BFLOAT16_KHR,
            b_type: VK_COMPONENT_TYPE_BFLOAT16_KHR,
            c_type: VK_COMPONENT_TYPE_FLOAT32_KHR,
            result_type: VK_COMPONENT_TYPE_FLOAT32_KHR,
        });
        caps.shader_bfloat16_coop_mat = true;
        caps.shader_bfloat16_type = false;

        let prof_no_type =
            VulkanExecProfile::from_caps_with_overrides(&caps, VulkanProfileOverrides::default())
                .expect("profile must build without shader_bfloat16_type");
        assert_eq!(prof_no_type.coop_bf16_shape, None);
        assert_eq!(prof_no_type.prefill_bf16_tier, VulkanTier::TierB);
        assert_eq!(prof_no_type.storage_flags & VULKAN_STORAGE_FLAG_BFLOAT16, 0);

        caps.shader_bfloat16_type = true;
        let prof_with_type =
            VulkanExecProfile::from_caps_with_overrides(&caps, VulkanProfileOverrides::default())
                .expect("profile must build with shader_bfloat16_type");
        assert!(prof_with_type.coop_bf16_shape.is_some());
        assert_eq!(prof_with_type.prefill_bf16_tier, VulkanTier::TierA);
        assert_ne!(
            prof_with_type.storage_flags & VULKAN_STORAGE_FLAG_BFLOAT16,
            0
        );
    }

    #[test]
    fn test_coop_int8_rejects_sint8_uint8_only_and_subgroup_under_32() {
        let mut caps_mixed_only = synthetic_full_caps();
        caps_mixed_only.coop_mat_shapes.push(CoopMatShape {
            m: 16,
            n: 16,
            k: 32,
            a_type: VK_COMPONENT_TYPE_SINT8_KHR,
            b_type: VK_COMPONENT_TYPE_UINT8_KHR,
            c_type: VK_COMPONENT_TYPE_SINT32_KHR,
            result_type: VK_COMPONENT_TYPE_SINT32_KHR,
        });
        let prof_mixed = VulkanExecProfile::from_caps_with_overrides(
            &caps_mixed_only,
            VulkanProfileOverrides::default(),
        )
        .expect("SINT8 x UINT8-only device must fall back cleanly to Tier B");
        assert_eq!(prof_mixed.coop_int8_shape, None);
        assert_eq!(prof_mixed.prefill_int_tier, VulkanTier::TierB);
        assert!(!prof_mixed.can_use_tier_a_int8());

        // Symmetric SINT8 x SINT8 with SG = 16 (e.g. Intel Xe / Mali) disables 32-lane Tier A INT8 CoopMat.
        let mut caps_sg16 = synthetic_full_caps();
        caps_sg16.default_subgroup_size = 16;
        caps_sg16.min_subgroup_size = 8;
        caps_sg16.max_subgroup_size = 16;
        caps_sg16.coop_mat_shapes.push(CoopMatShape {
            m: 8,
            n: 16,
            k: 32,
            a_type: VK_COMPONENT_TYPE_SINT8_KHR,
            b_type: VK_COMPONENT_TYPE_SINT8_KHR,
            c_type: VK_COMPONENT_TYPE_SINT32_KHR,
            result_type: VK_COMPONENT_TYPE_SINT32_KHR,
        });
        let prof_sg16 =
            VulkanExecProfile::from_caps_with_overrides(&caps_sg16, VulkanProfileOverrides::default())
                .expect("SG=16 profile must build");
        assert_eq!(prof_sg16.target_subgroup_size, 16);
        assert!(prof_sg16.coop_int8_shape.is_some());
        assert!(!prof_sg16.can_use_tier_a_int8());

        // Same SINT8 x SINT8 shape when SG = 32 is supported enables Tier A INT8 CoopMat.
        caps_sg16.max_subgroup_size = 32;
        let prof_sg32 =
            VulkanExecProfile::from_caps_with_overrides(&caps_sg16, VulkanProfileOverrides::default())
                .expect("SG=32 profile must build");
        assert_eq!(prof_sg32.target_subgroup_size, 32);
        assert!(prof_sg32.can_use_tier_a_int8());
    }

    #[test]
    fn test_subgroup_under_8_rejected_or_pinned_and_ops_validated() {
        // Unpinnable SG=4 device (e.g., Mali Bifrost or SSE2 lavapipe) must fail cleanly instead of clamping.
        let mut caps_sg4 = synthetic_full_caps();
        caps_sg4.default_subgroup_size = 4;
        caps_sg4.min_subgroup_size = 4;
        caps_sg4.max_subgroup_size = 4;
        caps_sg4.subgroup_size_control = false;
        let err = VulkanExecProfile::from_caps_with_overrides(
            &caps_sg4,
            VulkanProfileOverrides::default(),
        )
        .expect_err("SG=4 without subgroupSizeControl >= 8 must be rejected");
        assert!(err.contains("subgroup_size >= 8"), "unexpected error: {}", err);

        // When subgroupSizeControl can pin >= 8, raise cleanly to 8.
        let mut caps_sg4_pinnable = caps_sg4.clone();
        caps_sg4_pinnable.subgroup_size_control = true;
        caps_sg4_pinnable.subgroup_required_compute_stage = true;
        caps_sg4_pinnable.max_subgroup_size = 8;
        let prof_sg8 = VulkanExecProfile::from_caps_with_overrides(
            &caps_sg4_pinnable,
            VulkanProfileOverrides::default(),
        )
        .expect("SG=4 with subgroupSizeControl max=8 should pin to 8");
        assert_eq!(prof_sg8.target_subgroup_size, 8);
        assert!(prof_sg8.require_subgroup_size_control);

        // Missing compute-stage subgroup shuffle operation must be rejected cleanly.
        let mut caps_no_shuffle = synthetic_full_caps();
        caps_no_shuffle.subgroup_supported_operations &= !VK_SUBGROUP_FEATURE_SHUFFLE_BIT;
        let err_ops = VulkanExecProfile::from_caps_with_overrides(
            &caps_no_shuffle,
            VulkanProfileOverrides::default(),
        )
        .expect_err("device missing SHUFFLE subgroup ops must be rejected");
        assert!(
            err_ops.contains("required compute subgroup operations"),
            "unexpected error: {}",
            err_ops
        );

        // SG=128 override (e.g. Qualcomm Adreno) is accepted and disables BF16 two-plane CoopMat (requires <= 64).
        let mut caps_sg128 = synthetic_full_caps();
        caps_sg128.default_subgroup_size = 128;
        caps_sg128.min_subgroup_size = 64;
        caps_sg128.max_subgroup_size = 128;
        caps_sg128.coop_mat_shapes.push(CoopMatShape {
            m: 16,
            n: 16,
            k: 32,
            a_type: VK_COMPONENT_TYPE_SINT8_KHR,
            b_type: VK_COMPONENT_TYPE_SINT8_KHR,
            c_type: VK_COMPONENT_TYPE_SINT32_KHR,
            result_type: VK_COMPONENT_TYPE_SINT32_KHR,
        });
        let prof_sg128 = VulkanExecProfile::from_caps_with_overrides(
            &caps_sg128,
            VulkanProfileOverrides {
                force_subgroup_size: Some(128),
                ..VulkanProfileOverrides::default()
            },
        )
        .expect("SG=128 override should be accepted");
        assert_eq!(prof_sg128.target_subgroup_size, 128);
        assert_eq!(prof_sg128.bf16_two_plane_coop_sint8_shape, None);
    }
}
