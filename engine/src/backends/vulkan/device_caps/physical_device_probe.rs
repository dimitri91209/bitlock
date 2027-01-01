// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Physical device capability probing: compute queue-family selection, `VkMemoryType` resolution,
//! device extension enumeration, feature/property `pNext` queries, and cooperative-matrix shape
//! discovery (`engine/src/backends/vulkan/device_caps/physical_device_probe.rs`).
//!
//! Used by: `device_creation_and_memory` and `crate::backends::vulkan::device_caps`.
//! Calls: `super::types_and_overrides`, `crate::backends::vulkan::loader`.

use super::device_creation_and_memory::auto_default_compute_units_for_device_type;
use super::types_and_overrides::*;
use crate::backends::vulkan::loader::*;
use std::collections::HashSet;
use std::ffi::c_void;
use std::ptr;

const EXT_AMD_SHADER_CORE_PROPERTIES: &str = "VK_AMD_shader_core_properties";
const EXT_AMD_SHADER_CORE_PROPERTIES2: &str = "VK_AMD_shader_core_properties2";
const EXT_NV_SHADER_SM_BUILTINS: &str = "VK_NV_shader_sm_builtins";
const EXT_ARM_SHADER_CORE_BUILTINS: &str = "VK_ARM_shader_core_builtins";

const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD: i32 = 1_000_185_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD: i32 = 1_000_227_000;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV: i32 = 1_000_154_001;
const VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM: i32 = 1_000_497_001;

#[repr(C)]
struct VkPhysicalDeviceShaderCoreProperties2AMD {
    s_type: i32,
    p_next: *mut c_void,
    shader_core_features: u32,
    active_compute_unit_count: u32,
}

impl Default for VkPhysicalDeviceShaderCoreProperties2AMD {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_2_AMD,
            p_next: ptr::null_mut(),
            shader_core_features: 0,
            active_compute_unit_count: 0,
        }
    }
}

#[repr(C)]
struct VkPhysicalDeviceShaderCorePropertiesAMD {
    s_type: i32,
    p_next: *mut c_void,
    shader_engine_count: u32,
    shader_arrays_per_engine_count: u32,
    compute_units_per_shader_array: u32,
    simd_per_compute_unit: u32,
    wavefronts_per_simd: u32,
    wavefront_size: u32,
    sgprs_per_simd: u32,
    min_sgpr_allocation: u32,
    max_sgpr_allocation: u32,
    sgpr_allocation_granularity: u32,
    vgprs_per_simd: u32,
    min_vgpr_allocation: u32,
    max_vgpr_allocation: u32,
    vgpr_allocation_granularity: u32,
}

impl Default for VkPhysicalDeviceShaderCorePropertiesAMD {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_PROPERTIES_AMD,
            p_next: ptr::null_mut(),
            shader_engine_count: 0,
            shader_arrays_per_engine_count: 0,
            compute_units_per_shader_array: 0,
            simd_per_compute_unit: 0,
            wavefronts_per_simd: 0,
            wavefront_size: 0,
            sgprs_per_simd: 0,
            min_sgpr_allocation: 0,
            max_sgpr_allocation: 0,
            sgpr_allocation_granularity: 0,
            vgprs_per_simd: 0,
            min_vgpr_allocation: 0,
            max_vgpr_allocation: 0,
            vgpr_allocation_granularity: 0,
        }
    }
}

#[repr(C)]
struct VkPhysicalDeviceShaderSMBuiltinsPropertiesNV {
    s_type: i32,
    p_next: *mut c_void,
    shader_sm_count: u32,
    shader_warps_per_sm: u32,
}

impl Default for VkPhysicalDeviceShaderSMBuiltinsPropertiesNV {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_SM_BUILTINS_PROPERTIES_NV,
            p_next: ptr::null_mut(),
            shader_sm_count: 0,
            shader_warps_per_sm: 0,
        }
    }
}

#[repr(C)]
struct VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM {
    s_type: i32,
    p_next: *mut c_void,
    shader_core_mask: u64,
    shader_core_count: u32,
    shader_warps_per_core: u32,
}

impl Default for VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM {
    fn default() -> Self {
        Self {
            s_type: VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_SHADER_CORE_BUILTINS_PROPERTIES_ARM,
            p_next: ptr::null_mut(),
            shader_core_mask: 0,
            shader_core_count: 0,
            shader_warps_per_core: 0,
        }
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
    let has_amd_core_props = has_ext(EXT_AMD_SHADER_CORE_PROPERTIES);
    let has_amd_core_props2 = has_ext(EXT_AMD_SHADER_CORE_PROPERTIES2);
    let has_nv_sm_builtins = has_ext(EXT_NV_SHADER_SM_BUILTINS);
    let has_arm_core_builtins = has_ext(EXT_ARM_SHADER_CORE_BUILTINS);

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
    let mut amd_core_props = VkPhysicalDeviceShaderCorePropertiesAMD::default();
    let mut amd_core_props2 = VkPhysicalDeviceShaderCoreProperties2AMD::default();
    let mut nv_sm_props = VkPhysicalDeviceShaderSMBuiltinsPropertiesNV::default();
    let mut arm_core_props = VkPhysicalDeviceShaderCoreBuiltinsPropertiesARM::default();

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
    if has_amd_core_props {
        amd_core_props.p_next = head_pnext;
        head_pnext = (&mut amd_core_props as *mut _) as *mut c_void;
    }
    if has_amd_core_props2 {
        amd_core_props2.p_next = head_pnext;
        head_pnext = (&mut amd_core_props2 as *mut _) as *mut c_void;
    }
    if has_nv_sm_builtins {
        nv_sm_props.p_next = head_pnext;
        head_pnext = (&mut nv_sm_props as *mut _) as *mut c_void;
    }
    if has_arm_core_builtins {
        arm_core_props.p_next = head_pnext;
        head_pnext = (&mut arm_core_props as *mut _) as *mut c_void;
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
    let detected_compute_units = if has_amd_core_props2 && amd_core_props2.active_compute_unit_count > 0
    {
        amd_core_props2.active_compute_unit_count
    } else if has_amd_core_props {
        let amd_cus = amd_core_props
            .shader_engine_count
            .saturating_mul(amd_core_props.shader_arrays_per_engine_count)
            .saturating_mul(amd_core_props.compute_units_per_shader_array);
        if amd_cus > 0 {
            amd_cus
        } else {
            auto_default_compute_units_for_device_type(p.device_type)
        }
    } else if has_nv_sm_builtins && nv_sm_props.shader_sm_count > 0 {
        nv_sm_props.shader_sm_count
    } else if has_arm_core_builtins && arm_core_props.shader_core_count > 0 {
        arm_core_props.shader_core_count
    } else {
        auto_default_compute_units_for_device_type(p.device_type)
    }
    .clamp(
        1,
        crate::common::hardware_specs::MAX_CONFIGURABLE_COMPUTE_UNITS,
    );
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
        max_storage_buffer_range: p.limits.max_storage_buffer_range,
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
        detected_compute_units,
        enabled_extensions,
        memory_types,
    })
}

