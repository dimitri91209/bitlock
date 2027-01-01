// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Physical device ranking, logical `VkDevice` + compute `VkQueue` creation, `VK_EXT_memory_budget`
//! memory queries (`query_mem_info`), and lightweight VRAM probing (`probe_default_vram_bytes`)
//! (`engine/src/backends/vulkan/device_caps/device_creation_and_memory.rs`).
//!
//! Used by: `crate::next_gen_runtime::vulkan_context`, `crate::cli`, and `crate::backends::vulkan::device_caps`.
//! Calls: `super::{types_and_overrides, execution_profile, physical_device_probe}`,
//! `crate::backends::vulkan::loader`.

use super::execution_profile::*;
use super::physical_device_probe::*;
use super::types_and_overrides::*;
use crate::backends::vulkan::loader::*;
use std::ffi::{c_char, c_void, CString};
use std::ptr;
use std::sync::Arc;

fn device_type_score(device_type: u32) -> i32 {
    match device_type {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU => 300,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU => 200,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU => 100,
        VK_PHYSICAL_DEVICE_TYPE_CPU => 50,
        _ => 10,
    }
}

/// Select the best Vulkan `1.3+` physical device (honoring `BITLOCK_VULKAN_DEVICE`), probe its
/// capabilities, construct its logical `VkDevice` + compute `VkQueue`, and build `VulkanExecProfile`.
///
/// Used by: `crate::next_gen_runtime::vulkan_context`.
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
/// Used by: `select_and_create_device` and `crate::next_gen_runtime::vulkan_context`.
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

    let env_filter = std::env::var("BITLOCK_VULKAN_DEVICE")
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
                    format!("BITLOCK_VULKAN_DEVICE={} did not match any Vulkan 1.3+ device", req_idx)
                })?
        } else {
            let needle = filter.to_ascii_lowercase();
            probed
                .into_iter()
                .find(|(_, c)| c.device_name.to_ascii_lowercase().contains(&needle))
                .ok_or_else(|| {
                    format!(
                        "BITLOCK_VULKAN_DEVICE='{}' did not match any Vulkan 1.3+ device name",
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
/// Used by: `probe_default_vram_bytes` and `crate::next_gen_runtime::vulkan_context`.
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

/// Return the default auto-estimated Compute Unit count for a Vulkan `VkPhysicalDeviceType`
/// (`16` for integrated GPUs, `64` otherwise).
///
/// Used by: `probe_default_gpu_compute_unit_info` and
/// `crate::next_gen_runtime::vulkan_context::NextGenVulkanContext::auto_default_compute_units`.
/// Calls: None (constant selection).
#[inline]
pub const fn auto_default_compute_units_for_device_type(device_type: u32) -> u32 {
    if device_type == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU {
        crate::common::hardware_specs::DEFAULT_INTEGRATED_COMPUTE_UNITS
    } else {
        crate::common::hardware_specs::DEFAULT_DISCRETE_COMPUTE_UNITS
    }
}

/// Lightweight physical-device probe selecting the default Vulkan `1.3+` compute GPU
/// (honoring `BITLOCK_VULKAN_DEVICE`) without creating a `VkDevice`, allocator, or shader cache.
///
/// Used by: `probe_default_vram_bytes` and `probe_default_gpu_compute_unit_info`.
/// Calls: `VkInstanceTable::create`, `vkEnumeratePhysicalDevices`, `probe_physical_device_caps`.
fn probe_default_physical_device_caps() -> Result<(Arc<VkInstanceTable>, VkPhysicalDevice, VulkanDeviceCaps), String> {
    let inst = VkInstanceTable::create()?;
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
    let env_filter = std::env::var("BITLOCK_VULKAN_DEVICE")
        .ok()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty());
    let mut probed: Vec<(VkPhysicalDevice, VulkanDeviceCaps)> = Vec::new();
    for (idx, &phys) in devices.iter().enumerate() {
        if let Ok(caps) = probe_physical_device_caps(&inst, phys, idx) {
            probed.push((phys, caps));
        }
    }
    if probed.is_empty() {
        return Err("no compatible Vulkan 1.3+ compute device found".to_string());
    }
    let (phys, caps) = if let Some(filter) = env_filter {
        if let Ok(req_idx) = filter.parse::<usize>() {
            probed
                .into_iter()
                .find(|(_, c)| c.device_index == req_idx)
                .ok_or_else(|| format!("BITLOCK_VULKAN_DEVICE={} did not match", req_idx))?
        } else {
            let needle = filter.to_ascii_lowercase();
            probed
                .into_iter()
                .find(|(_, c)| c.device_name.to_ascii_lowercase().contains(&needle))
                .ok_or_else(|| format!("BITLOCK_VULKAN_DEVICE='{}' did not match", filter))?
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
    Ok((inst, phys, caps))
}

/// Lightweight physical-device VRAM query (`(free_bytes, total_bytes)`) using only
/// `VkInstanceTable::create` + `probe_physical_device_caps` + `query_mem_info` (no `VkDevice`,
/// no allocator, no shader cache).
///
/// Used by: `crate::cli::commands_serve::probe_gpu_vram_bytes`.
/// Calls: `probe_default_physical_device_caps`, `query_mem_info`.
pub fn probe_default_vram_bytes() -> Result<(u64, u64), String> {
    let (inst, phys, caps) = probe_default_physical_device_caps()?;
    let (free, total) = query_mem_info(&inst, phys, &caps)?;
    Ok((free as u64, total as u64))
}

/// Lightweight physical-device query returning `(gpu_name, auto_compute_units)` for the default
/// Vulkan `1.3+` compute device without creating a `VkDevice`, falling back to
/// `("Vulkan GPU", DEFAULT_DISCRETE_COMPUTE_UNITS)` if no Vulkan device is present.
///
/// Used by: `crate::cli::serve`, `crate::serve`, and `crate::next_gen_runtime::vulkan_context`.
/// Calls: `probe_default_physical_device_caps`, `auto_default_compute_units_for_device_type`.
pub fn probe_default_gpu_compute_unit_info() -> (String, u32) {
    let env_override = parse_env_compute_units_override().ok().flatten();
    match probe_default_physical_device_caps() {
        Ok((_, _, caps)) => {
            let auto_cus = env_override.unwrap_or_else(|| {
                if caps.detected_compute_units > 0 {
                    caps.detected_compute_units
                } else {
                    auto_default_compute_units_for_device_type(caps.device_type)
                }
            });
            let name = if caps.device_name.trim().is_empty() {
                "Vulkan GPU".to_string()
            } else {
                caps.device_name
            };
            (name, auto_cus)
        }
        Err(_) => (
            "Vulkan GPU".to_string(),
            env_override.unwrap_or(crate::common::hardware_specs::DEFAULT_DISCRETE_COMPUTE_UNITS),
        ),
    }
}

