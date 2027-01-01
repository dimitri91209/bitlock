// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Deterministic 3-tier `VulkanExecProfile` construction, `VK_KHR_cooperative_matrix` shape
//! ranking, subgroup-size control, and workgroup sizing (`Core Rule 16`)
//! (`engine/src/backends/vulkan/device_caps/execution_profile.rs`).
//!
//! Used by: `device_creation_and_memory`, `crate::backends::vulkan::{pipeline_cache, mod}`,
//! and `crate::next_gen_runtime`.
//! Calls: `super::types_and_overrides`, `crate::backends::vulkan::loader`.

use super::device_creation_and_memory::auto_default_compute_units_for_device_type;
use super::types_and_overrides::*;
use crate::backends::vulkan::loader::*;
use crate::next_gen_runtime::abi::FormatId;

/// Immutable, deterministic Vulkan execution profile constructed once at device initialization.
///
/// Exactness: Routes single-token decode (`N <= 3`), prefill (`N >= 4`), storage accessors,
/// cooperative matrix `(M, N, K)` specialization constants, and subgroup-size control without
/// hardcoding any single vendor's wavefront width or matrix tile dimensions.
///
/// Used by: `VulkanPipelineCache`, `crate::next_gen_runtime`, and diagnostic verification harnesses.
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
    /// Portable GPU Compute Unit / SM / shader-core count queried at startup or overridden via
    /// `BITLOCK_VK_NUM_CUS` (`H5`).
    pub detected_compute_units: u32,
    /// `true` when 8-bit & 16-bit storage + integer arithmetic are available for `next_gen/**`
    /// shaders independent of `shaderInt64` and `bufferDeviceAddress` (`H2`).
    pub supports_nextgen_full_storage: bool,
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
    /// `BITLOCK_VULKAN_SUBGROUP_SIZE`.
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
                            "BITLOCK_VULKAN_FORCE_TIER=a requested, but '{}' has no supported VK_KHR_cooperative_matrix shapes",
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
                            "BITLOCK_VULKAN_FORCE_TIER=b requested, but '{}' lacks accelerated 4x8 integer dot product",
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

        let hw_nextgen_full_storage =
            caps.storage_8bit && caps.storage_16bit && caps.shader_int8 && caps.shader_int16;
        let hw_full_storage =
            hw_nextgen_full_storage && caps.shader_int64 && caps.buffer_device_address;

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
                        "BITLOCK_VULKAN_FORCE_STORAGE=full requested, but '{}' lacks full 8b/16b/i64/BDA storage features",
                        caps.device_name
                    ));
                }
                VulkanStorageProfile::Full
            }
            Some(VulkanStorageProfile::Core13) => VulkanStorageProfile::Core13,
        };

        let supports_nextgen_full_storage = match overrides.force_storage {
            Some(VulkanStorageProfile::Core13) => false,
            _ => hw_nextgen_full_storage,
        };

        let mut storage_flags = 0u32;
        if supports_nextgen_full_storage {
            if caps.storage_8bit && caps.shader_int8 {
                storage_flags |= VULKAN_STORAGE_FLAG_8BIT;
            }
            if caps.storage_16bit && caps.shader_int16 {
                storage_flags |= VULKAN_STORAGE_FLAG_16BIT;
            }
            if caps.shader_float16 {
                storage_flags |= VULKAN_STORAGE_FLAG_FLOAT16;
            }
            if caps.shader_bfloat16_type {
                storage_flags |= VULKAN_STORAGE_FLAG_BFLOAT16;
            }
        }
        if storage_profile == VulkanStorageProfile::Full {
            if caps.shader_int64 {
                storage_flags |= VULKAN_STORAGE_FLAG_INT64;
            }
            if caps.buffer_device_address {
                storage_flags |= VULKAN_STORAGE_FLAG_BDA;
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
                    "BITLOCK_VULKAN_SUBGROUP_SIZE={} unsupported on '{}' (default={}, range=[{}, {}], control={})",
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
                    "unsupported BITLOCK_VULKAN_LOCAL_SIZE_X={} (expected 64, 128, or 256)",
                    req_wg
                ));
            }
            if req_wg > caps.max_compute_work_group_invocations
                || req_wg > caps.max_compute_work_group_size[0]
            {
                return Err(format!(
                    "BITLOCK_VULKAN_LOCAL_SIZE_X={} exceeds '{}' hardware workgroup limits (max_invocations={}, max_size_x={})",
                    req_wg,
                    caps.device_name,
                    caps.max_compute_work_group_invocations,
                    caps.max_compute_work_group_size[0]
                ));
            }
            if req_wg < target_subgroup_size || (req_wg % target_subgroup_size) != 0 {
                return Err(format!(
                    "BITLOCK_VULKAN_LOCAL_SIZE_X={} is incompatible with target_subgroup_size={} on '{}'",
                    req_wg, target_subgroup_size, caps.device_name
                ));
            }
            req_wg
        } else {
            let preferred_cap = match storage_profile {
                VulkanStorageProfile::Full => 256u32,
                VulkanStorageProfile::Core13 => {
                    if caps.max_compute_work_group_invocations >= 256
                        && caps.max_compute_shared_memory_size >= 16_384
                    {
                        256u32
                    } else {
                        128u32
                    }
                }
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

        let bf16_two_plane_coop_sint8_shape = if supports_nextgen_full_storage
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

        let detected_compute_units = parse_env_compute_units_override()?
            .unwrap_or_else(|| {
                if caps.detected_compute_units > 0 {
                    caps.detected_compute_units
                } else {
                    auto_default_compute_units_for_device_type(caps.device_type)
                }
            })
            .clamp(
                1,
                crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS,
            );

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
            detected_compute_units,
            supports_nextgen_full_storage,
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
            "Vulkan {}.{}.{} | {} | cus={} | decode={} prefill(int={},fp16={},bf16={}) | {}(ng_full={}) | wg={} sg={}(pin={}) | cm(i8={},f16={},bf16={}) | push_desc={} bda={} dmabuf={} host_ext={}",
            vk_api_version_major(caps.api_version),
            vk_api_version_minor(caps.api_version),
            vk_api_version_patch(caps.api_version),
            caps.device_name,
            self.detected_compute_units,
            self.decode_tier.as_str(),
            self.prefill_int_tier.as_str(),
            self.prefill_fp16_tier.as_str(),
            self.prefill_bf16_tier.as_str(),
            self.storage_profile.as_str(),
            self.supports_nextgen_full_storage,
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
    /// may execute (`supports_nextgen_full_storage`, `target_subgroup_size in {16, 32, 64}` per `H1`
    /// unlocking Intel Arc Xe/Xe2 `SG = 16`, and symmetric `SINT8 × SINT8` matrix operands).
    ///
    /// Used by: `crate::next_gen_runtime` Tier-A `CoopMat` dispatch gating.
    /// Calls: None.
    #[inline]
    pub fn can_use_tier_a_int8(&self) -> bool {
        self.supports_nextgen_full_storage
            && self.prefill_int_tier == VulkanTier::TierA
            && self.target_subgroup_size >= 16
            && self.target_subgroup_size <= 64
            && self.coop_int8_shape.is_some_and(|sh| {
                sh.a_type == VK_COMPONENT_TYPE_SINT8_KHR
                    && sh.b_type == VK_COMPONENT_TYPE_SINT8_KHR
            })
    }

    /// Return `true` when Tier B (`OpSDot`) or Tier C (`Core 1.3`) register-tiled multi-token
    /// Verify satisfies the self-speculative decode roofline (`T_verify_bc(N=4) < 4 * T_direct_bc(N=1)`)
    /// for `format_id` (`H3`).
    ///
    /// Dense `Nvfp4E2M1Delta4Scales` is formally proved `DirectOnly` (`nvfp4_self_spec_byte_regression_k2_k3`)
    /// and returns `false`; `Passthrough` and `Bf16ChainedPopcount12OctDirect` have no split-draft path.
    ///
    /// Used by: `crate::next_gen_runtime::transformer_runner`.
    /// Calls: None.
    #[inline]
    pub fn supports_tier_bc_register_tiled_speculative(&self, format_id: FormatId) -> bool {
        if self.target_subgroup_size < 8 || self.max_shared_mem_bytes < 8_192 {
            return false;
        }
        matches!(
            format_id,
            FormatId::Bf16SubtractiveSevenOctave
                | FormatId::Fp16SubtractiveFourOctave
                | FormatId::Fp32SevenOctaveSplitDraft
                | FormatId::Fp8E4M3SevenOctaveSplitDraft
                | FormatId::Int8Centered7BitSwarTile
                | FormatId::GptqInt4SplitThreeBitCore
        )
    }

    /// Return `true` when `BF16` two-plane (`subfmt 32`) `Tier A` `SINT8 × SINT8 + SINT32 -> SINT32`
    /// `VK_KHR_cooperative_matrix` shaders may execute (`supports_nextgen_full_storage`,
    /// `target_subgroup_size >= 16`, `max_shared_mem_bytes >= 16_384`, and `sh.m * sh.n <= 8 * target_subgroup_size`).
    ///
    /// Used by: `VulkanExecProfile::bf16_two_plane_coop_wg_subgrid` and Tier-A capability checks.
    /// Calls: None.
    #[inline]
    pub fn can_use_bf16_two_plane_tier_a_sint8(&self) -> bool {
        self.supports_nextgen_full_storage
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
    /// Used by: Tier-A `CoopMat` workgroup subgrid sizing helpers.,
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
    /// Used by: Tier-A `CoopMat` MoE workgroup subgrid sizing helpers.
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

