// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for `VulkanExecProfile` cooperative-matrix shape filtering, subgroup-size
//! validation, and override handling (`engine/src/backends/vulkan/device_caps/tests.rs`).
//!
//! Used by: `cargo test --lib --offline -- --skip backends::cpu`.
//! Calls: `super::*`, `crate::backends::vulkan::loader`.

use crate::backends::vulkan::loader::*;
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
        max_storage_buffer_range: 128 * 1024 * 1024,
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
        detected_compute_units: 64,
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
fn test_coop_int8_accepts_sg16_and_rejects_sint8_uint8_only_or_sg8() {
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

    // H1: Symmetric SINT8 x SINT8 with SG = 16 (Intel Arc Xe/Xe2) enables Tier A INT8 CoopMat.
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
    assert!(prof_sg16.can_use_tier_a_int8());

    // SG = 8 still rejects Tier A INT8 CoopMat cleanly.
    let prof_sg8 = VulkanExecProfile::from_caps_with_overrides(
        &caps_sg16,
        VulkanProfileOverrides {
            force_subgroup_size: Some(8),
            ..VulkanProfileOverrides::default()
        },
    )
    .expect("SG=8 profile must build");
    assert_eq!(prof_sg8.target_subgroup_size, 8);
    assert!(!prof_sg8.can_use_tier_a_int8());

    // Same SINT8 x SINT8 shape when SG = 32 is supported enables Tier A INT8 CoopMat.
    caps_sg16.max_subgroup_size = 32;
    let prof_sg32 =
        VulkanExecProfile::from_caps_with_overrides(&caps_sg16, VulkanProfileOverrides::default())
            .expect("SG=32 profile must build");
    assert_eq!(prof_sg32.target_subgroup_size, 32);
    assert!(prof_sg32.can_use_tier_a_int8());
}

#[test]
fn test_h2_nextgen_full_storage_decoupled_from_int64_and_bda() {
    // Apple Silicon / MoltenVK-like caps: 8-bit/16-bit storage without shader_int64 or BDA.
    let mut caps = synthetic_full_caps();
    caps.shader_int64 = false;
    caps.buffer_device_address = false;
    caps.max_compute_work_group_invocations = 256;
    caps.max_compute_work_group_size = [256, 256, 64];
    caps.max_compute_shared_memory_size = 16_384;
    caps.coop_mat_shapes.push(CoopMatShape {
        m: 16,
        n: 16,
        k: 16,
        a_type: VK_COMPONENT_TYPE_SINT8_KHR,
        b_type: VK_COMPONENT_TYPE_SINT8_KHR,
        c_type: VK_COMPONENT_TYPE_SINT32_KHR,
        result_type: VK_COMPONENT_TYPE_SINT32_KHR,
    });

    let prof =
        VulkanExecProfile::from_caps_with_overrides(&caps, VulkanProfileOverrides::default())
            .expect("profile must build without shader_int64/BDA");
    assert_eq!(prof.storage_profile, VulkanStorageProfile::Core13);
    assert!(prof.supports_nextgen_full_storage);
    assert_eq!(prof.default_local_size_x, 256);
    assert!(prof.can_use_tier_a_int8());
    assert_ne!(prof.storage_flags & VULKAN_STORAGE_FLAG_8BIT, 0);
    assert_ne!(prof.storage_flags & VULKAN_STORAGE_FLAG_16BIT, 0);
    assert_eq!(prof.storage_flags & VULKAN_STORAGE_FLAG_INT64, 0);
    assert_eq!(prof.storage_flags & VULKAN_STORAGE_FLAG_BDA, 0);

    // Explicit Core13 override disables supports_nextgen_full_storage and clears storage_flags.
    let prof_forced_c13 = VulkanExecProfile::from_caps_with_overrides(
        &caps,
        VulkanProfileOverrides {
            force_storage: Some(VulkanStorageProfile::Core13),
            ..VulkanProfileOverrides::default()
        },
    )
    .expect("forced Core13 profile must build");
    assert!(!prof_forced_c13.supports_nextgen_full_storage);
    assert_eq!(prof_forced_c13.storage_flags, 0);
    assert!(!prof_forced_c13.can_use_tier_a_int8());

    // Low shared memory (< 16 KB) on Core13 keeps default_local_size_x = 128.
    caps.max_compute_shared_memory_size = 8_192;
    let prof_low_lds =
        VulkanExecProfile::from_caps_with_overrides(&caps, VulkanProfileOverrides::default())
            .expect("low LDS profile must build");
    assert_eq!(prof_low_lds.default_local_size_x, 128);
}

#[test]
fn test_h3_tier_bc_register_tiled_speculative_and_h5_compute_units() {
    use crate::next_gen_runtime::abi::FormatId;
    let mut caps = synthetic_full_caps();
    caps.cooperative_matrix = false;
    caps.detected_compute_units = 40;
    let prof = VulkanExecProfile::from_caps_with_overrides(
        &caps,
        VulkanProfileOverrides::default(),
    )
    .expect("Tier B profile must build");
    assert_eq!(prof.detected_compute_units, 40);
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::Bf16SubtractiveSevenOctave));
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::Fp16SubtractiveFourOctave));
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::Fp32SevenOctaveSplitDraft));
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::Fp8E4M3SevenOctaveSplitDraft));
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::Int8Centered7BitSwarTile));
    assert!(prof.supports_tier_bc_register_tiled_speculative(FormatId::GptqInt4SplitThreeBitCore));
    assert!(!prof.supports_tier_bc_register_tiled_speculative(FormatId::Nvfp4E2M1Delta4Scales));
    assert!(!prof.supports_tier_bc_register_tiled_speculative(FormatId::Passthrough));
    assert!(!prof.supports_tier_bc_register_tiled_speculative(FormatId::Bf16ChainedPopcount12OctDirect));

    let mut caps_fallback = caps.clone();
    caps_fallback.detected_compute_units = 0;
    caps_fallback.device_type = VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU;
    let prof_fallback = VulkanExecProfile::from_caps_with_overrides(
        &caps_fallback,
        VulkanProfileOverrides::default(),
    )
    .expect("integrated fallback profile must build");
    assert_eq!(
        prof_fallback.detected_compute_units,
        crate::common::hardware_specs::DEFAULT_INTEGRATED_COMPUTE_UNITS
    );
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
