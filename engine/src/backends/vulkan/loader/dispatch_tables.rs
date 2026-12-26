// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dynamic `libloading` Vulkan ICD loader (`VkEntryTable`), instance dispatch table
//! (`VkInstanceTable`), and logical device dispatch table (`VkDeviceTable`) with RAII `Drop`
//! (`engine/src/backends/vulkan/loader/dispatch_tables.rs`).
//!
//! Used by: `device_caps`, `allocator`, `pipeline_cache`, `command_graph`, and `crate::next_gen_runtime`.
//! Calls: `libloading::Library`, `vkGetInstanceProcAddr`, `vkGetDeviceProcAddr`, and sibling ABI modules.

#![allow(dead_code)]

use super::constants_and_flags::*;
use super::device_capability_structs::*;
use super::function_pointers::*;
use super::handles_and_results::*;
use libloading::Library;
use std::ffi::{c_char, CString};
use std::ptr;
use std::sync::Arc;

// =============================================================================
// 5. Dynamic Loader (`VkEntryTable`), `VkInstanceTable`, and `VkDeviceTable`
// =============================================================================

/// Platform candidate shared-library names for dynamic Vulkan ICD loader discovery.
fn vulkan_library_candidates() -> &'static [&'static str] {
    #[cfg(target_os = "linux")]
    {
        &["libvulkan.so.1", "libvulkan.so"]
    }
    #[cfg(target_os = "windows")]
    {
        &["vulkan-1.dll"]
    }
    #[cfg(target_os = "macos")]
    {
        &[
            "libvulkan.1.dylib",
            "libvulkan.dylib",
            "libMoltenVK.dylib",
            "/opt/homebrew/lib/libvulkan.1.dylib",
            "/opt/homebrew/lib/libMoltenVK.dylib",
            "/usr/local/lib/libvulkan.1.dylib",
            "/usr/local/lib/libMoltenVK.dylib",
        ]
    }
    #[cfg(not(any(target_os = "linux", target_os = "windows", target_os = "macos")))]
    {
        &["libvulkan.so.1", "libvulkan.so"]
    }
}

unsafe fn load_instance_proc<T>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &str,
) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{}'", name))?;
    let raw = get_proc(instance, cname.as_ptr())
        .ok_or_else(|| format!("vkGetInstanceProcAddr failed to resolve '{}'", name))?;
    Ok(std::mem::transmute_copy(&raw))
}

unsafe fn load_instance_proc_opt<T>(
    get_proc: PfnVkGetInstanceProcAddr,
    instance: VkInstance,
    name: &str,
) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let raw = get_proc(instance, cname.as_ptr())?;
    Some(std::mem::transmute_copy(&raw))
}

unsafe fn load_device_proc<T>(
    get_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &str,
) -> Result<T, String> {
    let cname = CString::new(name).map_err(|_| format!("invalid symbol name '{}'", name))?;
    let raw = get_proc(device, cname.as_ptr())
        .ok_or_else(|| format!("vkGetDeviceProcAddr failed to resolve '{}'", name))?;
    Ok(std::mem::transmute_copy(&raw))
}

unsafe fn load_device_proc_opt<T>(
    get_proc: PfnVkGetDeviceProcAddr,
    device: VkDevice,
    name: &str,
) -> Option<T> {
    let cname = CString::new(name).ok()?;
    let raw = get_proc(device, cname.as_ptr())?;
    Some(std::mem::transmute_copy(&raw))
}

/// Dynamically loaded Vulkan ICD loader (`libvulkan`) entry function table.
///
/// Exactness: Retains `_lib: Library` inside an `Arc` owned transitively by `VkInstanceTable` and
/// `VkDeviceTable`, ensuring the shared library stays mapped until every Vulkan object is destroyed.
///
/// Used by: `VkInstanceTable::create` and `crate::next_gen_runtime::vulkan_context`.
/// Calls: `libloading::Library::new`, `vkGetInstanceProcAddr`.
pub struct VkEntryTable {
    _lib: Library,
    pub lib_path: String,
    pub get_instance_proc_addr: PfnVkGetInstanceProcAddr,
    pub enumerate_instance_version: Option<PfnVkEnumerateInstanceVersion>,
    pub enumerate_instance_extension_properties: PfnVkEnumerateInstanceExtensionProperties,
    pub create_instance: PfnVkCreateInstance,
}

unsafe impl Send for VkEntryTable {}
unsafe impl Sync for VkEntryTable {}

impl VkEntryTable {
    /// Dynamically open the system Vulkan loader library (`libvulkan.so.1` / `vulkan-1.dll` /
    /// `libMoltenVK.dylib`) and resolve entry-level dispatch functions.
    ///
    /// Returns a clean `Err` if no Vulkan loader or ICD is installed on the host.
    ///
    /// Used by: `VkInstanceTable::create`.
    /// Calls: `libloading::Library::new`, `vkGetInstanceProcAddr`.
    pub fn load() -> Result<Arc<Self>, String> {
        let mut last_err = String::new();
        let mut loaded: Option<(Library, String)> = None;

        if let Ok(env_path) = std::env::var("BITLOCK_VULKAN_LIB") {
            let trimmed = env_path.trim();
            if !trimmed.is_empty() {
                match unsafe { Library::new(trimmed) } {
                    Ok(lib) => loaded = Some((lib, trimmed.to_string())),
                    Err(e) => last_err = format!("BITLOCK_VULKAN_LIB='{}': {}", trimmed, e),
                }
            }
        }

        if loaded.is_none() {
            #[allow(unused_mut)]
            let mut dyn_candidates: Vec<String> = vulkan_library_candidates()
                .iter()
                .map(|s| (*s).to_string())
                .collect();
            #[cfg(target_os = "macos")]
            if let Ok(sdk) = std::env::var("VULKAN_SDK") {
                let sdk = sdk.trim();
                if !sdk.is_empty() {
                    dyn_candidates.push(format!("{}/macOS/lib/libvulkan.1.dylib", sdk));
                    dyn_candidates.push(format!("{}/macOS/lib/libMoltenVK.dylib", sdk));
                    dyn_candidates.push(format!("{}/lib/libvulkan.1.dylib", sdk));
                    dyn_candidates.push(format!("{}/lib/libMoltenVK.dylib", sdk));
                }
            }
            for cand in &dyn_candidates {
                match unsafe { Library::new(cand) } {
                    Ok(lib) => {
                        loaded = Some((lib, cand.clone()));
                        break;
                    }
                    Err(e) => {
                        if !last_err.is_empty() {
                            last_err.push_str("; ");
                        }
                        last_err.push_str(&format!("{}: {}", cand, e));
                    }
                }
            }
        }

        let (lib, lib_path) = loaded
            .ok_or_else(|| format!("unable to load dynamic Vulkan loader ({})", last_err))?;

        let get_instance_proc_addr: PfnVkGetInstanceProcAddr = unsafe {
            *lib.get::<PfnVkGetInstanceProcAddr>(b"vkGetInstanceProcAddr\0")
                .map_err(|e| format!("{} missing vkGetInstanceProcAddr: {}", lib_path, e))?
        };

        let enumerate_instance_version = unsafe {
            load_instance_proc_opt(
                get_instance_proc_addr,
                ptr::null_mut(),
                "vkEnumerateInstanceVersion",
            )
        };
        let enumerate_instance_extension_properties = unsafe {
            load_instance_proc(
                get_instance_proc_addr,
                ptr::null_mut(),
                "vkEnumerateInstanceExtensionProperties",
            )?
        };
        let create_instance = unsafe {
            load_instance_proc(get_instance_proc_addr, ptr::null_mut(), "vkCreateInstance")?
        };

        Ok(Arc::new(Self {
            _lib: lib,
            lib_path,
            get_instance_proc_addr,
            enumerate_instance_version,
            enumerate_instance_extension_properties,
            create_instance,
        }))
    }

    /// Query the highest Vulkan instance API version supported by the loader (`1.0` if absent).
    pub fn instance_api_version(&self) -> u32 {
        if let Some(f) = self.enumerate_instance_version {
            let mut v = VK_API_VERSION_1_0;
            let rc = unsafe { f(&mut v) };
            if rc == VK_SUCCESS {
                return v;
            }
        }
        VK_API_VERSION_1_0
    }

    /// Enumerate all available Vulkan instance extension names.
    pub fn enumerate_instance_extensions(&self) -> Result<Vec<String>, String> {
        let mut count = 0u32;
        vk_check(
            unsafe {
                (self.enumerate_instance_extension_properties)(
                    ptr::null(),
                    &mut count,
                    ptr::null_mut(),
                )
            },
            "vkEnumerateInstanceExtensionProperties(count)",
        )?;
        let mut props = vec![VkExtensionProperties::default(); count as usize];
        if count > 0 {
            vk_check(
                unsafe {
                    (self.enumerate_instance_extension_properties)(
                        ptr::null(),
                        &mut count,
                        props.as_mut_ptr(),
                    )
                },
                "vkEnumerateInstanceExtensionProperties(list)",
            )?;
        }
        Ok(props.iter().map(VkExtensionProperties::name_str).collect())
    }
}

/// Owned Vulkan `VkInstance` and instance-level function dispatch table.
///
/// Exactness: Automatically destroys `VkInstance` on `Drop` only after all child `VkDeviceTable`
/// handles have been released via `Arc`.
///
/// Used by: `device_caps`, `VkDeviceTable`, and `crate::next_gen_runtime::vulkan_context`.
/// Calls: `VkEntryTable` and `vkGetInstanceProcAddr`.
pub struct VkInstanceTable {
    pub entry: Arc<VkEntryTable>,
    pub instance: VkInstance,
    pub instance_version: u32,
    pub portability_enabled: bool,
    pub destroy_instance: PfnVkDestroyInstance,
    pub enumerate_physical_devices: PfnVkEnumeratePhysicalDevices,
    pub get_physical_device_properties: PfnVkGetPhysicalDeviceProperties,
    pub get_physical_device_properties2: PfnVkGetPhysicalDeviceProperties2,
    pub get_physical_device_features: PfnVkGetPhysicalDeviceFeatures,
    pub get_physical_device_features2: PfnVkGetPhysicalDeviceFeatures2,
    pub get_physical_device_memory_properties: PfnVkGetPhysicalDeviceMemoryProperties,
    pub get_physical_device_memory_properties2: PfnVkGetPhysicalDeviceMemoryProperties2,
    pub get_physical_device_queue_family_properties: PfnVkGetPhysicalDeviceQueueFamilyProperties,
    pub enumerate_device_extension_properties: PfnVkEnumerateDeviceExtensionProperties,
    pub get_physical_device_cooperative_matrix_properties_khr:
        Option<PfnVkGetPhysicalDeviceCooperativeMatrixPropertiesKHR>,
    pub create_device: PfnVkCreateDevice,
    pub get_device_proc_addr: PfnVkGetDeviceProcAddr,
}

unsafe impl Send for VkInstanceTable {}
unsafe impl Sync for VkInstanceTable {}

impl VkInstanceTable {
    /// Create a Vulkan `1.3` compute `VkInstance`, auto-enabling `VK_KHR_portability_enumeration`
    /// when advertised by the host loader (required for macOS / MoltenVK portability ICDs).
    ///
    /// Used by: `crate::next_gen_runtime::vulkan_context` and `probe_default_vram_bytes`.
    /// Calls: `VkEntryTable::load`, `vkCreateInstance`, `vkGetInstanceProcAddr`.
    pub fn create() -> Result<Arc<Self>, String> {
        let entry = VkEntryTable::load()?;
        let instance_version = entry.instance_api_version();
        if instance_version < VK_API_VERSION_1_3 {
            return Err(format!(
                "Vulkan loader version {}.{}.{} is below required Vulkan 1.3.0",
                vk_api_version_major(instance_version),
                vk_api_version_minor(instance_version),
                vk_api_version_patch(instance_version)
            ));
        }

        let avail_exts = entry.enumerate_instance_extensions()?;
        let has_portability = avail_exts
            .iter()
            .any(|e| e == EXT_KHR_PORTABILITY_ENUMERATION);

        let mut ext_cstrings: Vec<CString> = Vec::new();
        let mut flags: VkFlags = 0;
        if has_portability {
            ext_cstrings.push(CString::new(EXT_KHR_PORTABILITY_ENUMERATION).unwrap());
            flags |= VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR;
        }
        let ext_ptrs: Vec<*const c_char> = ext_cstrings.iter().map(|s| s.as_ptr()).collect();

        let app_name = CString::new("bitlock").unwrap();
        let engine_name = CString::new("bitlock-vulkan-1.3").unwrap();
        let app_info = VkApplicationInfo {
            s_type: VK_STRUCTURE_TYPE_APPLICATION_INFO,
            p_next: ptr::null(),
            p_application_name: app_name.as_ptr(),
            application_version: vk_make_api_version(0, 0, 3, 0),
            p_engine_name: engine_name.as_ptr(),
            engine_version: vk_make_api_version(0, 0, 3, 0),
            api_version: VK_API_VERSION_1_3,
        };
        let create_info = VkInstanceCreateInfo {
            s_type: VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
            p_next: ptr::null(),
            flags,
            p_application_info: &app_info,
            enabled_layer_count: 0,
            pp_enabled_layer_names: ptr::null(),
            enabled_extension_count: ext_ptrs.len() as u32,
            pp_enabled_extension_names: if ext_ptrs.is_empty() {
                ptr::null()
            } else {
                ext_ptrs.as_ptr()
            },
        };

        let mut instance: VkInstance = ptr::null_mut();
        vk_check(
            unsafe { (entry.create_instance)(&create_info, ptr::null(), &mut instance) },
            "vkCreateInstance(1.3)",
        )?;
        if instance.is_null() {
            return Err("vkCreateInstance succeeded but returned null VkInstance".to_string());
        }

        let gipa = entry.get_instance_proc_addr;
        let destroy_instance: PfnVkDestroyInstance =
            unsafe { load_instance_proc(gipa, instance, "vkDestroyInstance")? };

        let init_table = || -> Result<Self, String> {
            unsafe {
                Ok(Self {
                    entry: Arc::clone(&entry),
                    instance,
                    instance_version,
                    portability_enabled: has_portability,
                    destroy_instance,
                    enumerate_physical_devices: load_instance_proc(
                        gipa,
                        instance,
                        "vkEnumeratePhysicalDevices",
                    )?,
                    get_physical_device_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceProperties",
                    )?,
                    get_physical_device_properties2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceProperties2",
                    )?,
                    get_physical_device_features: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceFeatures",
                    )?,
                    get_physical_device_features2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceFeatures2",
                    )?,
                    get_physical_device_memory_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceMemoryProperties",
                    )?,
                    get_physical_device_memory_properties2: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceMemoryProperties2",
                    )?,
                    get_physical_device_queue_family_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceQueueFamilyProperties",
                    )?,
                    enumerate_device_extension_properties: load_instance_proc(
                        gipa,
                        instance,
                        "vkEnumerateDeviceExtensionProperties",
                    )?,
                    get_physical_device_cooperative_matrix_properties_khr: load_instance_proc_opt(
                        gipa,
                        instance,
                        "vkGetPhysicalDeviceCooperativeMatrixPropertiesKHR",
                    ),
                    create_device: load_instance_proc(gipa, instance, "vkCreateDevice")?,
                    get_device_proc_addr: load_instance_proc(
                        gipa,
                        instance,
                        "vkGetDeviceProcAddr",
                    )?,
                })
            }
        };

        match init_table() {
            Ok(tbl) => Ok(Arc::new(tbl)),
            Err(e) => {
                unsafe { (destroy_instance)(instance, ptr::null()) };
                Err(e)
            }
        }
    }
}

impl Drop for VkInstanceTable {
    fn drop(&mut self) {
        if !self.instance.is_null() {
            unsafe {
                (self.destroy_instance)(self.instance, ptr::null());
            }
        }
    }
}

/// Owned logical `VkDevice` and device-level Vulkan `1.3+` function dispatch table.
///
/// Exactness: Calls `vkDeviceWaitIdle` before `vkDestroyDevice` on `Drop`, and retains an `Arc`
/// to `VkInstanceTable` so the instance and loader library outlive every device handle.
///
/// Used by: `device_caps`, `allocator`, `pipeline_cache`, `command_graph`, and `crate::next_gen_runtime`.
/// Calls: `vkGetDeviceProcAddr`.
pub struct VkDeviceTable {
    pub instance: Arc<VkInstanceTable>,
    pub device: VkDevice,
    pub destroy_device: PfnVkDestroyDevice,
    pub get_device_queue: PfnVkGetDeviceQueue,
    pub device_wait_idle: PfnVkDeviceWaitIdle,
    pub queue_wait_idle: PfnVkQueueWaitIdle,
    pub queue_submit2: PfnVkQueueSubmit2,
    pub create_buffer: PfnVkCreateBuffer,
    pub destroy_buffer: PfnVkDestroyBuffer,
    pub get_buffer_memory_requirements: PfnVkGetBufferMemoryRequirements,
    pub allocate_memory: PfnVkAllocateMemory,
    pub free_memory: PfnVkFreeMemory,
    pub bind_buffer_memory: PfnVkBindBufferMemory,
    pub map_memory: PfnVkMapMemory,
    pub unmap_memory: PfnVkUnmapMemory,
    pub flush_mapped_memory_ranges: PfnVkFlushMappedMemoryRanges,
    pub invalidate_mapped_memory_ranges: PfnVkInvalidateMappedMemoryRanges,
    pub get_buffer_device_address: Option<PfnVkGetBufferDeviceAddress>,
    pub create_command_pool: PfnVkCreateCommandPool,
    pub destroy_command_pool: PfnVkDestroyCommandPool,
    pub reset_command_pool: PfnVkResetCommandPool,
    pub allocate_command_buffers: PfnVkAllocateCommandBuffers,
    pub free_command_buffers: PfnVkFreeCommandBuffers,
    pub begin_command_buffer: PfnVkBeginCommandBuffer,
    pub end_command_buffer: PfnVkEndCommandBuffer,
    pub reset_command_buffer: PfnVkResetCommandBuffer,
    pub cmd_copy_buffer: PfnVkCmdCopyBuffer,
    pub cmd_fill_buffer: PfnVkCmdFillBuffer,
    pub cmd_pipeline_barrier2: PfnVkCmdPipelineBarrier2,
    pub cmd_bind_pipeline: PfnVkCmdBindPipeline,
    pub cmd_bind_descriptor_sets: PfnVkCmdBindDescriptorSets,
    pub cmd_push_constants: PfnVkCmdPushConstants,
    pub cmd_dispatch: PfnVkCmdDispatch,
    pub cmd_dispatch_indirect: PfnVkCmdDispatchIndirect,
    pub cmd_reset_query_pool: PfnVkCmdResetQueryPool,
    pub cmd_write_timestamp2: PfnVkCmdWriteTimestamp2,
    pub create_fence: PfnVkCreateFence,
    pub destroy_fence: PfnVkDestroyFence,
    pub wait_for_fences: PfnVkWaitForFences,
    pub reset_fences: PfnVkResetFences,
    pub create_semaphore: PfnVkCreateSemaphore,
    pub destroy_semaphore: PfnVkDestroySemaphore,
    pub get_semaphore_counter_value: PfnVkGetSemaphoreCounterValue,
    pub wait_semaphores: PfnVkWaitSemaphores,
    pub signal_semaphore: PfnVkSignalSemaphore,
    pub create_query_pool: PfnVkCreateQueryPool,
    pub destroy_query_pool: PfnVkDestroyQueryPool,
    pub get_query_pool_results: PfnVkGetQueryPoolResults,
    pub create_shader_module: PfnVkCreateShaderModule,
    pub destroy_shader_module: PfnVkDestroyShaderModule,
    pub create_pipeline_cache: PfnVkCreatePipelineCache,
    pub destroy_pipeline_cache: PfnVkDestroyPipelineCache,
    pub get_pipeline_cache_data: PfnVkGetPipelineCacheData,
    pub create_descriptor_set_layout: PfnVkCreateDescriptorSetLayout,
    pub destroy_descriptor_set_layout: PfnVkDestroyDescriptorSetLayout,
    pub create_pipeline_layout: PfnVkCreatePipelineLayout,
    pub destroy_pipeline_layout: PfnVkDestroyPipelineLayout,
    pub create_compute_pipelines: PfnVkCreateComputePipelines,
    pub destroy_pipeline: PfnVkDestroyPipeline,
    pub create_descriptor_pool: PfnVkCreateDescriptorPool,
    pub destroy_descriptor_pool: PfnVkDestroyDescriptorPool,
    pub reset_descriptor_pool: PfnVkResetDescriptorPool,
    pub allocate_descriptor_sets: PfnVkAllocateDescriptorSets,
    pub update_descriptor_sets: PfnVkUpdateDescriptorSets,
    pub cmd_push_descriptor_set_khr: Option<PfnVkCmdPushDescriptorSetKHR>,
    pub get_memory_fd_properties_khr: Option<PfnVkGetMemoryFdPropertiesKHR>,
    pub get_memory_host_pointer_properties_ext: Option<PfnVkGetMemoryHostPointerPropertiesEXT>,
    pub import_semaphore_fd_khr: Option<PfnVkImportSemaphoreFdKHR>,
    pub get_semaphore_fd_khr: Option<PfnVkGetSemaphoreFdKHR>,
}

unsafe impl Send for VkDeviceTable {}
unsafe impl Sync for VkDeviceTable {}

impl VkDeviceTable {
    /// Load all required Vulkan `1.3` and optional KHR/EXT device dispatch pointers for `device`.
    ///
    /// Used by: `device_caps::create_logical_device`.
    /// Calls: `vkGetDeviceProcAddr`.
    pub fn load(instance: Arc<VkInstanceTable>, device: VkDevice) -> Result<Arc<Self>, String> {
        let gdpa = instance.get_device_proc_addr;
        let destroy_device: PfnVkDestroyDevice =
            unsafe { load_device_proc(gdpa, device, "vkDestroyDevice")? };

        let build = || -> Result<Self, String> {
            unsafe {
                let get_buffer_device_address =
                    load_device_proc_opt(gdpa, device, "vkGetBufferDeviceAddress")
                        .or_else(|| load_device_proc_opt(gdpa, device, "vkGetBufferDeviceAddressKHR"));
                Ok(Self {
                    instance: Arc::clone(&instance),
                    device,
                    destroy_device,
                    get_device_queue: load_device_proc(gdpa, device, "vkGetDeviceQueue")?,
                    device_wait_idle: load_device_proc(gdpa, device, "vkDeviceWaitIdle")?,
                    queue_wait_idle: load_device_proc(gdpa, device, "vkQueueWaitIdle")?,
                    queue_submit2: load_device_proc(gdpa, device, "vkQueueSubmit2")?,
                    create_buffer: load_device_proc(gdpa, device, "vkCreateBuffer")?,
                    destroy_buffer: load_device_proc(gdpa, device, "vkDestroyBuffer")?,
                    get_buffer_memory_requirements: load_device_proc(
                        gdpa,
                        device,
                        "vkGetBufferMemoryRequirements",
                    )?,
                    allocate_memory: load_device_proc(gdpa, device, "vkAllocateMemory")?,
                    free_memory: load_device_proc(gdpa, device, "vkFreeMemory")?,
                    bind_buffer_memory: load_device_proc(gdpa, device, "vkBindBufferMemory")?,
                    map_memory: load_device_proc(gdpa, device, "vkMapMemory")?,
                    unmap_memory: load_device_proc(gdpa, device, "vkUnmapMemory")?,
                    flush_mapped_memory_ranges: load_device_proc(
                        gdpa,
                        device,
                        "vkFlushMappedMemoryRanges",
                    )?,
                    invalidate_mapped_memory_ranges: load_device_proc(
                        gdpa,
                        device,
                        "vkInvalidateMappedMemoryRanges",
                    )?,
                    get_buffer_device_address,
                    create_command_pool: load_device_proc(gdpa, device, "vkCreateCommandPool")?,
                    destroy_command_pool: load_device_proc(gdpa, device, "vkDestroyCommandPool")?,
                    reset_command_pool: load_device_proc(gdpa, device, "vkResetCommandPool")?,
                    allocate_command_buffers: load_device_proc(
                        gdpa,
                        device,
                        "vkAllocateCommandBuffers",
                    )?,
                    free_command_buffers: load_device_proc(gdpa, device, "vkFreeCommandBuffers")?,
                    begin_command_buffer: load_device_proc(gdpa, device, "vkBeginCommandBuffer")?,
                    end_command_buffer: load_device_proc(gdpa, device, "vkEndCommandBuffer")?,
                    reset_command_buffer: load_device_proc(gdpa, device, "vkResetCommandBuffer")?,
                    cmd_copy_buffer: load_device_proc(gdpa, device, "vkCmdCopyBuffer")?,
                    cmd_fill_buffer: load_device_proc(gdpa, device, "vkCmdFillBuffer")?,
                    cmd_pipeline_barrier2: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdPipelineBarrier2",
                    )?,
                    cmd_bind_pipeline: load_device_proc(gdpa, device, "vkCmdBindPipeline")?,
                    cmd_bind_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdBindDescriptorSets",
                    )?,
                    cmd_push_constants: load_device_proc(gdpa, device, "vkCmdPushConstants")?,
                    cmd_dispatch: load_device_proc(gdpa, device, "vkCmdDispatch")?,
                    cmd_dispatch_indirect: load_device_proc(
                        gdpa,
                        device,
                        "vkCmdDispatchIndirect",
                    )?,
                    cmd_reset_query_pool: load_device_proc(gdpa, device, "vkCmdResetQueryPool")?,
                    cmd_write_timestamp2: load_device_proc(gdpa, device, "vkCmdWriteTimestamp2")?,
                    create_fence: load_device_proc(gdpa, device, "vkCreateFence")?,
                    destroy_fence: load_device_proc(gdpa, device, "vkDestroyFence")?,
                    wait_for_fences: load_device_proc(gdpa, device, "vkWaitForFences")?,
                    reset_fences: load_device_proc(gdpa, device, "vkResetFences")?,
                    create_semaphore: load_device_proc(gdpa, device, "vkCreateSemaphore")?,
                    destroy_semaphore: load_device_proc(gdpa, device, "vkDestroySemaphore")?,
                    get_semaphore_counter_value: load_device_proc(
                        gdpa,
                        device,
                        "vkGetSemaphoreCounterValue",
                    )?,
                    wait_semaphores: load_device_proc(gdpa, device, "vkWaitSemaphores")?,
                    signal_semaphore: load_device_proc(gdpa, device, "vkSignalSemaphore")?,
                    create_query_pool: load_device_proc(gdpa, device, "vkCreateQueryPool")?,
                    destroy_query_pool: load_device_proc(gdpa, device, "vkDestroyQueryPool")?,
                    get_query_pool_results: load_device_proc(
                        gdpa,
                        device,
                        "vkGetQueryPoolResults",
                    )?,
                    create_shader_module: load_device_proc(gdpa, device, "vkCreateShaderModule")?,
                    destroy_shader_module: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyShaderModule",
                    )?,
                    create_pipeline_cache: load_device_proc(
                        gdpa,
                        device,
                        "vkCreatePipelineCache",
                    )?,
                    destroy_pipeline_cache: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyPipelineCache",
                    )?,
                    get_pipeline_cache_data: load_device_proc(
                        gdpa,
                        device,
                        "vkGetPipelineCacheData",
                    )?,
                    create_descriptor_set_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateDescriptorSetLayout",
                    )?,
                    destroy_descriptor_set_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyDescriptorSetLayout",
                    )?,
                    create_pipeline_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkCreatePipelineLayout",
                    )?,
                    destroy_pipeline_layout: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyPipelineLayout",
                    )?,
                    create_compute_pipelines: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateComputePipelines",
                    )?,
                    destroy_pipeline: load_device_proc(gdpa, device, "vkDestroyPipeline")?,
                    create_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkCreateDescriptorPool",
                    )?,
                    destroy_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkDestroyDescriptorPool",
                    )?,
                    reset_descriptor_pool: load_device_proc(
                        gdpa,
                        device,
                        "vkResetDescriptorPool",
                    )?,
                    allocate_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkAllocateDescriptorSets",
                    )?,
                    update_descriptor_sets: load_device_proc(
                        gdpa,
                        device,
                        "vkUpdateDescriptorSets",
                    )?,
                    cmd_push_descriptor_set_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkCmdPushDescriptorSetKHR",
                    ),
                    get_memory_fd_properties_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetMemoryFdPropertiesKHR",
                    ),
                    get_memory_host_pointer_properties_ext: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetMemoryHostPointerPropertiesEXT",
                    ),
                    import_semaphore_fd_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkImportSemaphoreFdKHR",
                    ),
                    get_semaphore_fd_khr: load_device_proc_opt(
                        gdpa,
                        device,
                        "vkGetSemaphoreFdKHR",
                    ),
                })
            }
        };

        match build() {
            Ok(tbl) => Ok(Arc::new(tbl)),
            Err(e) => {
                unsafe { (destroy_device)(device, ptr::null()) };
                Err(e)
            }
        }
    }
}

impl Drop for VkDeviceTable {
    fn drop(&mut self) {
        if !self.device.is_null() {
            unsafe {
                let _ = (self.device_wait_idle)(self.device);
                (self.destroy_device)(self.device, ptr::null());
            }
        }
    }
}
