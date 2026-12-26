// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! SPIR-V `1.6` shader loader, specialization-constant binder, persistent `VkPipelineCache`,
//! subgroup-size control, and push-descriptor / descriptor-pool management
//! (`engine/src/backends/vulkan/pipeline_cache.rs`).
//!
//! Stage 4 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: validates `.spv` binaries
//! (magic word `0x07230203`, 4-byte word alignment), binds dynamic cooperative-matrix and subgroup
//! specialization constants (`SPEC_CM_M`, `SPEC_CM_N`, `SPEC_CM_K`, `SPEC_SUBGROUP_SIZE`,
//! `SPEC_STORAGE_FLAGS`, `SPEC_LOCAL_SIZE_X`), pins `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
//! when `VK_EXT_subgroup_size_control` is active (defaulting to `32` on RADV `GFX1201`), enforces
//! the cross-vendor `<= 128 B` push-constant limit, and caches compiled `VkPipeline` objects backed
//! by a serializable `VkPipelineCache`.
//!
//! Used by: `crate::backends::vulkan::{command_graph, launchers, mod}`.
//! Calls: `crate::backends::vulkan::{loader, device_caps}`.

#![allow(dead_code)]

use crate::backends::vulkan::device_caps::{
    VulkanDeviceCaps, VulkanExecProfile, VulkanStorageProfile,
};
use crate::backends::vulkan::loader::*;
use std::collections::HashMap;
use std::ffi::{c_void, CString};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex, RwLock};

/// Cross-vendor Vulkan `1.3` minimum guaranteed push-constant block ceiling (`128 B`).
pub const VULKAN_MAX_PORTABLE_PUSH_CONSTANTS: u32 = 128;

/// Official SPIR-V magic word (`0x07230203`).
pub const SPIRV_MAGIC_WORD: u32 = 0x0723_0203;

// Canonical specialization constant IDs shared with `gpu_vulkan/include/common_types.glsl`.
pub const SPEC_ID_CM_M: u32 = 0;
pub const SPEC_ID_CM_N: u32 = 1;
pub const SPEC_ID_CM_K: u32 = 2;
pub const SPEC_ID_SUBGROUP_SIZE: u32 = 3;
pub const SPEC_ID_STORAGE_FLAGS: u32 = 4;
pub const SPEC_ID_LOCAL_SIZE_X: u32 = 5;

/// Specialization constant vector injected into a compiled SPIR-V compute pipeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct VulkanSpecConstants {
    pub cm_m: u32,
    pub cm_n: u32,
    pub cm_k: u32,
    pub subgroup_size: u32,
    pub storage_flags: u32,
    pub local_size_x: u32,
}

impl VulkanSpecConstants {
    /// Derive default specialization constants from the probed `VulkanExecProfile`.
    pub fn from_profile(profile: &VulkanExecProfile) -> Self {
        let (cm_m, cm_n, cm_k) = profile
            .coop_int8_shape
            .map(|s| (s.m, s.n, s.k))
            .unwrap_or((16, 16, 16));
        Self {
            cm_m,
            cm_n,
            cm_k,
            subgroup_size: profile.target_subgroup_size,
            storage_flags: profile.storage_flags,
            local_size_x: profile.default_local_size_x,
        }
    }

    /// Override `SPEC_ID_LOCAL_SIZE_X` (`constant_id = 5`) for algorithm-fixed workgroup shaders
    /// while preserving all other profile specialization constants (`constant_id = 0..4`).
    #[inline]
    pub const fn with_local_size_x(mut self, local_size_x: u32) -> Self {
        self.local_size_x = local_size_x;
        self
    }

    #[inline]
    pub fn as_words(&self) -> [u32; 6] {
        [
            self.cm_m,
            self.cm_n,
            self.cm_k,
            self.subgroup_size,
            self.storage_flags,
            self.local_size_x,
        ]
    }
}

/// Unique cache lookup key for a compiled Vulkan compute pipeline.
#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct FastPipelineKey {
    shader_len: u8,
    shader_bytes: [u8; 55],
    storage_binding_count: u16,
    push_constant_bytes: u16,
    spec_words: [u32; 6],
    bind_spec_constants: bool,
    pin_subgroup_size: u32,
}

impl FastPipelineKey {
    fn try_new(
        entrypoint: &str,
        suffix: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        spec: &VulkanSpecConstants,
        bind_spec_constants: bool,
        pin_subgroup_size: Option<u32>,
    ) -> Option<Self> {
        let ep_b = entrypoint.as_bytes();
        let sf_b = suffix.as_bytes();
        let tot = ep_b.len().checked_add(1)?.checked_add(sf_b.len())?;
        if tot > 55
            || storage_binding_count > u16::MAX as u32
            || push_constant_bytes > u16::MAX as u32
        {
            return None;
        }
        let mut shader_bytes = [0u8; 55];
        shader_bytes[..ep_b.len()].copy_from_slice(ep_b);
        shader_bytes[ep_b.len()] = b'_';
        shader_bytes[ep_b.len() + 1..tot].copy_from_slice(sf_b);
        Some(Self {
            shader_len: tot as u8,
            shader_bytes,
            storage_binding_count: storage_binding_count as u16,
            push_constant_bytes: push_constant_bytes as u16,
            spec_words: spec.as_words(),
            bind_spec_constants,
            pin_subgroup_size: pin_subgroup_size.unwrap_or(0),
        })
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Hash)]
pub struct VulkanPipelineKey {
    pub shader_id: String,
    pub entry_point: String,
    pub spec: VulkanSpecConstants,
    pub storage_binding_count: u32,
    pub push_constant_bytes: u32,
    pub bind_spec_constants: bool,
    pub pin_subgroup_size: Option<u32>,
}

/// Owned Vulkan compute pipeline, layout, and descriptor-set layout.
pub struct VulkanComputePipeline {
    device: Arc<VkDeviceTable>,
    pub pipeline: VkPipeline,
    pub pipeline_layout: VkPipelineLayout,
    pub descriptor_set_layout: VkDescriptorSetLayout,
    pub storage_binding_count: u32,
    pub push_constant_bytes: u32,
    pub uses_push_descriptors: bool,
}

/// Canonical alias for [`VulkanComputePipeline`] used in indirect-dispatch signatures.
pub type CachedComputePipeline = VulkanComputePipeline;

unsafe impl Send for VulkanComputePipeline {}
unsafe impl Sync for VulkanComputePipeline {}

impl Drop for VulkanComputePipeline {
    fn drop(&mut self) {
        unsafe {
            if self.pipeline != VK_NULL_HANDLE {
                (self.device.destroy_pipeline)(self.device.device, self.pipeline, ptr::null());
            }
            if self.pipeline_layout != VK_NULL_HANDLE {
                (self.device.destroy_pipeline_layout)(
                    self.device.device,
                    self.pipeline_layout,
                    ptr::null(),
                );
            }
            if self.descriptor_set_layout != VK_NULL_HANDLE {
                (self.device.destroy_descriptor_set_layout)(
                    self.device.device,
                    self.descriptor_set_layout,
                    ptr::null(),
                );
            }
        }
    }
}

/// Growable ring of `VkDescriptorPool`s for devices without `VK_KHR_push_descriptor`
/// (e.g., Core13 / MoltenVK / Adreno / Mali) or pipelines whose binding count exceeds
/// `max_push_descriptors`. Automatically chains additional pools if a single graph exceeds
/// `max_sets` dispatches (`VK_ERROR_OUT_OF_POOL_MEMORY` / `VK_ERROR_FRAGMENTED_POOL`).
pub struct VulkanDescriptorRing {
    device: Arc<VkDeviceTable>,
    pools: Mutex<Vec<VkDescriptorPool>>,
    max_sets: u32,
    storage_descriptors_per_set: u32,
}

unsafe impl Send for VulkanDescriptorRing {}
unsafe impl Sync for VulkanDescriptorRing {}

impl VulkanDescriptorRing {
    fn create_pool(
        device: &VkDeviceTable,
        max_sets: u32,
        storage_descriptors_per_set: u32,
    ) -> Result<VkDescriptorPool, String> {
        let pool_size = VkDescriptorPoolSize {
            descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            descriptor_count: max_sets.saturating_mul(storage_descriptors_per_set.max(1)),
        };
        let info = VkDescriptorPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            max_sets: max_sets.max(1),
            pool_size_count: 1,
            p_pool_sizes: &pool_size,
        };
        let mut pool: VkDescriptorPool = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.create_descriptor_pool)(device.device, &info, ptr::null(), &mut pool) },
            "vkCreateDescriptorPool",
        )?;
        Ok(pool)
    }

    /// Allocate an initial descriptor pool capable of serving `max_sets` storage-buffer descriptor sets.
    pub fn new(
        device: Arc<VkDeviceTable>,
        max_sets: u32,
        storage_descriptors_per_set: u32,
    ) -> Result<Self, String> {
        let storage_descriptors_per_set = storage_descriptors_per_set.max(1);
        let max_sets = max_sets.max(1);
        let pool = Self::create_pool(&device, max_sets, storage_descriptors_per_set)?;
        Ok(Self {
            device,
            pools: Mutex::new(vec![pool]),
            max_sets,
            storage_descriptors_per_set,
        })
    }

    /// Allocate one `VkDescriptorSet` matching `layout` and update all storage-buffer bindings.
    /// Chains a fresh `VkDescriptorPool` automatically if the active pool is exhausted.
    pub fn allocate_and_update_storage_set(
        &self,
        layout: VkDescriptorSetLayout,
        buffers: &[(VkBuffer, u64, u64)],
    ) -> Result<VkDescriptorSet, String> {
        let set = {
            let mut pools = self.pools.lock().unwrap();
            let active_pool = *pools
                .last()
                .ok_or_else(|| "VulkanDescriptorRing has no active descriptor pool".to_string())?;
            let mut alloc_info = VkDescriptorSetAllocateInfo {
                s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                p_next: ptr::null(),
                descriptor_pool: active_pool,
                descriptor_set_count: 1,
                p_set_layouts: &layout,
            };
            let mut set: VkDescriptorSet = VK_NULL_HANDLE;
            let rc = unsafe {
                (self.device.allocate_descriptor_sets)(self.device.device, &alloc_info, &mut set)
            };
            if rc == VK_ERROR_OUT_OF_POOL_MEMORY || rc == VK_ERROR_FRAGMENTED_POOL {
                let per_set = self
                    .storage_descriptors_per_set
                    .max(buffers.len().max(1) as u32);
                let new_pool = Self::create_pool(&self.device, self.max_sets, per_set)?;
                pools.push(new_pool);
                alloc_info.descriptor_pool = new_pool;
                vk_check(
                    unsafe {
                        (self.device.allocate_descriptor_sets)(
                            self.device.device,
                            &alloc_info,
                            &mut set,
                        )
                    },
                    "vkAllocateDescriptorSets(overflow_pool)",
                )?;
            } else {
                vk_check(rc, "vkAllocateDescriptorSets")?;
            }
            set
        };

        if !buffers.is_empty() {
            let infos: Vec<VkDescriptorBufferInfo> = buffers
                .iter()
                .map(|&(buffer, offset, range)| VkDescriptorBufferInfo {
                    buffer,
                    offset,
                    range,
                })
                .collect();
            let writes: Vec<VkWriteDescriptorSet> = infos
                .iter()
                .enumerate()
                .map(|(idx, info)| VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: set,
                    dst_binding: idx as u32,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: info as *const VkDescriptorBufferInfo,
                    p_texel_buffer_view: ptr::null(),
                })
                .collect();
            unsafe {
                (self.device.update_descriptor_sets)(
                    self.device.device,
                    writes.len() as u32,
                    writes.as_ptr(),
                    0,
                    ptr::null(),
                );
            }
        }
        Ok(set)
    }

    /// Reset all chained descriptor pools once prior GPU submissions have completed.
    pub fn reset(&self) -> Result<(), String> {
        let mut pools = self.pools.lock().unwrap();
        for &pool in pools.iter() {
            vk_check(
                unsafe { (self.device.reset_descriptor_pool)(self.device.device, pool, 0) },
                "vkResetDescriptorPool",
            )?;
        }
        // Keep only the first pool active for next graph recording (destroying overflow pools
        // avoids unbounded retention after an unusually long prefill while keeping 1st pool warm).
        while pools.len() > 1 {
            if let Some(extra) = pools.pop() {
                if extra != VK_NULL_HANDLE {
                    unsafe {
                        (self.device.destroy_descriptor_pool)(
                            self.device.device,
                            extra,
                            ptr::null(),
                        );
                    }
                }
            }
        }
        Ok(())
    }

    pub fn max_sets(&self) -> u32 {
        self.max_sets
    }
}

impl Drop for VulkanDescriptorRing {
    fn drop(&mut self) {
        if let Ok(pools) = self.pools.get_mut() {
            for &pool in pools.iter() {
                if pool != VK_NULL_HANDLE {
                    unsafe {
                        (self.device.destroy_descriptor_pool)(
                            self.device.device,
                            pool,
                            ptr::null(),
                        );
                    }
                }
            }
            pools.clear();
        }
    }
}

/// Persistent Vulkan `VkPipelineCache` and compiled compute-pipeline registry.
///
/// Exactness: Compiles `.spv` compute modules once per unique `(shader_id, spec, bindings, push_bytes)`,
/// enforces `<= 128 B` push-constant portability, binds `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo`
/// when requested, and supports persistent pipeline-cache binary serialization.
///
/// Used by: `VulkanBackend` and Phases V.2–V.5 shader dispatchers.
/// Calls: `vkCreatePipelineCache`, `vkCreateShaderModule`, `vkCreateComputePipelines`, `vkGetPipelineCacheData`.
pub struct VulkanPipelineCache {
    device: Arc<VkDeviceTable>,
    caps: VulkanDeviceCaps,
    profile: VulkanExecProfile,
    vk_cache: VkPipelineCache,
    pipelines: Mutex<HashMap<VulkanPipelineKey, Arc<VulkanComputePipeline>>>,
    fast_pipelines: RwLock<HashMap<FastPipelineKey, Arc<VulkanComputePipeline>>>,
}

unsafe impl Send for VulkanPipelineCache {}
unsafe impl Sync for VulkanPipelineCache {}

impl VulkanPipelineCache {
    /// Create a new `VulkanPipelineCache`, optionally seeded with serialized `initial_data`.
    pub fn new(
        device: Arc<VkDeviceTable>,
        caps: VulkanDeviceCaps,
        profile: VulkanExecProfile,
        initial_data: Option<&[u8]>,
    ) -> Result<Arc<Self>, String> {
        let info = VkPipelineCacheCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_CACHE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            initial_data_size: initial_data.map_or(0, |d| d.len()),
            p_initial_data: initial_data
                .filter(|d| !d.is_empty())
                .map_or(ptr::null(), |d| d.as_ptr() as *const c_void),
        };
        let mut vk_cache: VkPipelineCache = VK_NULL_HANDLE;
        vk_check(
            unsafe { (device.create_pipeline_cache)(device.device, &info, ptr::null(), &mut vk_cache) },
            "vkCreatePipelineCache",
        )?;
        Ok(Arc::new(Self {
            device,
            caps,
            profile,
            vk_cache,
            pipelines: Mutex::new(HashMap::new()),
            fast_pipelines: RwLock::new(HashMap::new()),
        }))
    }

    /// Validate raw SPIR-V binary bytes and convert them into an aligned `Vec<u32>`.
    pub fn validate_spv_bytes(spv_bytes: &[u8]) -> Result<Vec<u32>, String> {
        if spv_bytes.len() < 20 || (spv_bytes.len() % 4) != 0 {
            return Err(format!(
                "invalid SPIR-V binary length {} (must be >= 20 and multiple of 4)",
                spv_bytes.len()
            ));
        }
        let words: Vec<u32> = spv_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        if words[0] != SPIRV_MAGIC_WORD {
            return Err(format!(
                "invalid SPIR-V magic 0x{:08x} (expected 0x{:08x})",
                words[0], SPIRV_MAGIC_WORD
            ));
        }
        Ok(words)
    }

    /// Load and validate a `.spv` file from disk.
    pub fn load_spv_file(path: &Path) -> Result<Vec<u32>, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("failed to read SPIR-V file '{}': {}", path.display(), e))?;
        Self::validate_spv_bytes(&bytes)
    }

    /// Resolve the `gpu_vulkan/bin/` directory containing precompiled SPIR-V `1.6` binaries.
    ///
    /// Checks `BITLOCK_VULKAN_BIN_DIR`, then executable-relative paths (`<exe_dir>/gpu_vulkan/bin`,
    /// `<exe_dir>/../gpu_vulkan/bin`, `<exe_dir>/../share/bitlock/gpu_vulkan/bin`,
    /// `<exe_dir>/../../gpu_vulkan/bin`), then `<repo_root>/gpu_vulkan/bin` relative to
    /// `CARGO_MANIFEST_DIR`, then `./gpu_vulkan/bin` relative to the current working directory.
    pub fn resolve_vulkan_bin_dir() -> Result<PathBuf, String> {
        if let Ok(env_dir) = std::env::var("BITLOCK_VULKAN_BIN_DIR") {
            let p = PathBuf::from(env_dir.trim());
            if p.is_dir() {
                return Ok(p);
            }
        }
        if let Ok(exe) = std::env::current_exe() {
            if let Some(exe_dir) = exe.parent() {
                for rel in [
                    PathBuf::from("gpu_vulkan").join("bin"),
                    PathBuf::from("..").join("gpu_vulkan").join("bin"),
                    PathBuf::from("..")
                        .join("share")
                        .join("bitlock")
                        .join("gpu_vulkan")
                        .join("bin"),
                    PathBuf::from("..").join("..").join("gpu_vulkan").join("bin"),
                    PathBuf::from("..")
                        .join("..")
                        .join("..")
                        .join("gpu_vulkan")
                        .join("bin"),
                ] {
                    let cand = exe_dir.join(rel);
                    if cand.is_dir() {
                        return Ok(cand);
                    }
                }
            }
        }
        if let Some(repo_root) = Path::new(env!("CARGO_MANIFEST_DIR")).parent() {
            let p = repo_root.join("gpu_vulkan").join("bin");
            if p.is_dir() {
                return Ok(p);
            }
        }
        let cwd_p = PathBuf::from("gpu_vulkan").join("bin");
        if cwd_p.is_dir() {
            return Ok(cwd_p);
        }
        Err("could not locate gpu_vulkan/bin directory (set BITLOCK_VULKAN_BIN_DIR or run gpu_vulkan/build_and_audit.py)".to_string())
    }

    /// Resolve `<entrypoint>_<suffix>.spv` via `BITLOCK_VULKAN_BIN_DIR` override first, then
    /// the unified `gpu_vulkan/shader_manifest.json`, then legacy `gpu_vulkan/bin/` fallback.
    pub fn resolve_entrypoint_spv_path(entrypoint: &str, suffix: &str) -> Result<PathBuf, String> {
        let stem = format!("{entrypoint}_{suffix}");
        if let Ok(env_dir) = std::env::var("BITLOCK_VULKAN_BIN_DIR") {
            let p = PathBuf::from(env_dir.trim()).join(format!("{stem}.spv"));
            if p.is_file() {
                return Ok(p);
            }
        }
        if let Ok(manifest) = crate::backends::vulkan::shader_manifest::ShaderManifest::global() {
            if let Some(path) = manifest.resolve_shader_path(&stem) {
                if path.is_file() {
                    return Ok(path.to_path_buf());
                }
            }
        }
        let bin_dir = Self::resolve_vulkan_bin_dir()?;
        Ok(bin_dir.join(format!("{stem}.spv")))
    }

    /// Return `true` when the compiled SPIR-V binary for `<entrypoint>_<active_suffix>` exists
    /// in the unified shader manifest (or `BITLOCK_VULKAN_BIN_DIR` override).
    pub fn has_entrypoint(&self, entrypoint: &str) -> bool {
        let suffix = self.storage_profile_suffix();
        let stem = format!("{entrypoint}_{suffix}");
        if let Ok(env_dir) = std::env::var("BITLOCK_VULKAN_BIN_DIR") {
            let p = PathBuf::from(env_dir.trim()).join(format!("{stem}.spv"));
            if p.is_file() {
                return true;
            }
        }
        if let Ok(manifest) = crate::backends::vulkan::shader_manifest::ShaderManifest::global() {
            return manifest.has_shader(&stem);
        }
        Self::resolve_vulkan_bin_dir()
            .map(|dir| dir.join(format!("{stem}.spv")).is_file())
            .unwrap_or(false)
    }

    /// Return the active storage-profile suffix (`"full"` or `"core13"`) matching `manifest.json`.
    #[inline]
    pub fn storage_profile_suffix(&self) -> &'static str {
        match self.profile.storage_profile {
            VulkanStorageProfile::Full => "full",
            VulkanStorageProfile::Core13 => "core13",
        }
    }

    /// Load, validate, compile, and cache a named precompiled SPIR-V `1.6` entrypoint for the
    /// active `VulkanExecProfile` (`<entrypoint>_full.spv` or `<entrypoint>_core13.spv`).
    ///
    /// Universally binds all `6` specialization constants (`constant_id = 0..5`:
    /// `(cm_m, cm_n, cm_k, subgroup_size, storage_flags, local_size_x)`) via `VkSpecializationInfo`
    /// and pins `VkPipelineShaderStageRequiredSubgroupSizeCreateInfo` when
    /// `profile.require_subgroup_size_control` is active.
    pub fn load_entrypoint_pipeline(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        _bind_spec_constants: bool,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let suffix = self.storage_profile_suffix();
        let spec = VulkanSpecConstants::from_profile(&self.profile);
        self.load_entrypoint_pipeline_ex(
            entrypoint,
            suffix,
            storage_binding_count,
            push_constant_bytes,
            Some(spec),
        )
    }

    /// Load, validate, compile, and cache a named precompiled SPIR-V `1.6` entrypoint with an
    /// algorithm-fixed `local_size_x` (`constant_id = 5`) while still binding all `6`
    /// specialization constants (`constant_id = 0..5`) from `self.profile`.
    pub fn load_entrypoint_pipeline_fixed_wg(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        local_size_x: u32,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let suffix = self.storage_profile_suffix();
        let spec = VulkanSpecConstants::from_profile(&self.profile).with_local_size_x(local_size_x);
        self.load_entrypoint_pipeline_ex(
            entrypoint,
            suffix,
            storage_binding_count,
            push_constant_bytes,
            Some(spec),
        )
    }

    /// Load, validate, compile, and cache a named precompiled SPIR-V `1.6` entrypoint with an
    /// explicit storage suffix (`"full"` or `"core13"`) and optional `VulkanSpecConstants`
    /// override (e.g., per-dtype `CoopMatShape` `(SPEC_CM_M, SPEC_CM_N, SPEC_CM_K)` for Tier A or
    /// algorithm-fixed `local_size_x`). Always binds `VkSpecializationInfo` (`constant_id = 0..5`).
    pub fn load_entrypoint_pipeline_ex(
        &self,
        entrypoint: &str,
        suffix: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        spec_override: Option<VulkanSpecConstants>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let pin_subgroup_size = if self.profile.require_subgroup_size_control {
            Some(self.profile.target_subgroup_size)
        } else {
            None
        };
        let (spec, bind_spec_constants) = match spec_override {
            Some(s) => (s, true),
            None => (VulkanSpecConstants::from_profile(&self.profile), true),
        };
        let fkey = FastPipelineKey::try_new(
            entrypoint,
            suffix,
            storage_binding_count,
            push_constant_bytes,
            &spec,
            bind_spec_constants,
            pin_subgroup_size,
        );
        if let Some(fk) = fkey {
            let guard = self.fast_pipelines.read().unwrap();
            if let Some(hit) = guard.get(&fk) {
                return Ok(Arc::clone(hit));
            }
        }
        let shader_id = format!("{}_{}", entrypoint, suffix);
        let key = VulkanPipelineKey {
            shader_id: shader_id.clone(),
            entry_point: "main".to_string(),
            spec,
            storage_binding_count,
            push_constant_bytes,
            bind_spec_constants,
            pin_subgroup_size,
        };
        {
            let guard = self.pipelines.lock().unwrap();
            if let Some(hit) = guard.get(&key) {
                if let Some(fk) = fkey {
                    self.fast_pipelines
                        .write()
                        .unwrap()
                        .insert(fk, Arc::clone(hit));
                }
                return Ok(Arc::clone(hit));
            }
        }
        let spv_path = Self::resolve_entrypoint_spv_path(entrypoint, suffix)?;
        let spv_words = Self::load_spv_file(&spv_path)?;
        let pipe = self.get_or_create_pipeline_words(key, &spv_words)?;
        if let Some(fk) = fkey {
            self.fast_pipelines
                .write()
                .unwrap()
                .insert(fk, Arc::clone(&pipe));
        }
        Ok(pipe)
    }

    /// Compile or retrieve a cached `VulkanComputePipeline` from SPIR-V `u32` words.
    pub fn get_or_create_pipeline_words(
        &self,
        key: VulkanPipelineKey,
        spv_words: &[u32],
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        if spv_words.len() < 5 || spv_words[0] != SPIRV_MAGIC_WORD {
            return Err("invalid SPIR-V word buffer (missing 0x07230203 magic)".to_string());
        }
        if key.push_constant_bytes > VULKAN_MAX_PORTABLE_PUSH_CONSTANTS
            || key.push_constant_bytes > self.caps.max_push_constants_size
        {
            return Err(format!(
                "push_constant_bytes={} exceeds portable/device limit ({} / {})",
                key.push_constant_bytes,
                VULKAN_MAX_PORTABLE_PUSH_CONSTANTS,
                self.caps.max_push_constants_size
            ));
        }

        {
            let guard = self.pipelines.lock().unwrap();
            if let Some(hit) = guard.get(&key) {
                return Ok(Arc::clone(hit));
            }
        }

        let dev = &self.device;
        let mod_info = VkShaderModuleCreateInfo {
            s_type: VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            code_size: spv_words.len() * 4,
            p_code: spv_words.as_ptr(),
        };
        let mut shader_module: VkShaderModule = VK_NULL_HANDLE;
        vk_check(
            unsafe {
                (dev.create_shader_module)(dev.device, &mod_info, ptr::null(), &mut shader_module)
            },
            "vkCreateShaderModule",
        )?;

        let build_result = self.build_pipeline_from_module(&key, shader_module);
        unsafe {
            (dev.destroy_shader_module)(dev.device, shader_module, ptr::null());
        }
        let pipe = Arc::new(build_result?);
        self.pipelines
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&pipe));
        Ok(pipe)
    }

    /// Compile or retrieve a cached `VulkanComputePipeline` from raw SPIR-V bytes.
    pub fn get_or_create_pipeline_bytes(
        &self,
        key: VulkanPipelineKey,
        spv_bytes: &[u8],
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let words = Self::validate_spv_bytes(spv_bytes)?;
        self.get_or_create_pipeline_words(key, &words)
    }

    fn build_pipeline_from_module(
        &self,
        key: &VulkanPipelineKey,
        shader_module: VkShaderModule,
    ) -> Result<VulkanComputePipeline, String> {
        let dev = &self.device;
        let uses_push_descriptors = self.profile.use_push_descriptors
            && dev.cmd_push_descriptor_set_khr.is_some()
            && key.storage_binding_count <= self.caps.max_push_descriptors;

        let bindings: Vec<VkDescriptorSetLayoutBinding> = (0..key.storage_binding_count)
            .map(|b| VkDescriptorSetLayoutBinding {
                binding: b,
                descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
                p_immutable_samplers: ptr::null(),
            })
            .collect();

        let dsl_info = VkDescriptorSetLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: if uses_push_descriptors {
                VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR
            } else {
                0
            },
            binding_count: bindings.len() as u32,
            p_bindings: if bindings.is_empty() {
                ptr::null()
            } else {
                bindings.as_ptr()
            },
        };
        let mut descriptor_set_layout: VkDescriptorSetLayout = VK_NULL_HANDLE;
        vk_check(
            unsafe {
                (dev.create_descriptor_set_layout)(
                    dev.device,
                    &dsl_info,
                    ptr::null(),
                    &mut descriptor_set_layout,
                )
            },
            "vkCreateDescriptorSetLayout",
        )?;

        let pc_range = VkPushConstantRange {
            stage_flags: VK_SHADER_STAGE_COMPUTE_BIT,
            offset: 0,
            size: key.push_constant_bytes,
        };
        let pl_info = VkPipelineLayoutCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            set_layout_count: if key.storage_binding_count > 0 { 1 } else { 0 },
            p_set_layouts: if key.storage_binding_count > 0 {
                &descriptor_set_layout
            } else {
                ptr::null()
            },
            push_constant_range_count: if key.push_constant_bytes > 0 { 1 } else { 0 },
            p_push_constant_ranges: if key.push_constant_bytes > 0 {
                &pc_range
            } else {
                ptr::null()
            },
        };
        let mut pipeline_layout: VkPipelineLayout = VK_NULL_HANDLE;
        if let Err(e) = vk_check(
            unsafe {
                (dev.create_pipeline_layout)(dev.device, &pl_info, ptr::null(), &mut pipeline_layout)
            },
            "vkCreatePipelineLayout",
        ) {
            unsafe {
                (dev.destroy_descriptor_set_layout)(dev.device, descriptor_set_layout, ptr::null());
            }
            return Err(e);
        }

        let entry_cstr = CString::new(key.entry_point.as_str())
            .map_err(|_| format!("invalid entry point '{}'", key.entry_point))?;

        let spec_words = key.spec.as_words();
        let spec_entries = [
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_CM_M,
                offset: 0,
                size: 4,
            },
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_CM_N,
                offset: 4,
                size: 4,
            },
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_CM_K,
                offset: 8,
                size: 4,
            },
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_SUBGROUP_SIZE,
                offset: 12,
                size: 4,
            },
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_STORAGE_FLAGS,
                offset: 16,
                size: 4,
            },
            VkSpecializationMapEntry {
                constant_id: SPEC_ID_LOCAL_SIZE_X,
                offset: 20,
                size: 4,
            },
        ];
        let spec_info = VkSpecializationInfo {
            map_entry_count: spec_entries.len() as u32,
            p_map_entries: spec_entries.as_ptr(),
            data_size: std::mem::size_of_val(&spec_words),
            p_data: spec_words.as_ptr() as *const c_void,
        };

        let mut req_sg_info = VkPipelineShaderStageRequiredSubgroupSizeCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO,
            p_next: ptr::null_mut(),
            required_subgroup_size: key
                .pin_subgroup_size
                .unwrap_or(self.profile.target_subgroup_size),
        };
        let pin_sg = key.pin_subgroup_size.is_some()
            && self.caps.subgroup_size_control
            && self.caps.subgroup_required_compute_stage;
        let stage_pnext = if pin_sg {
            (&mut req_sg_info as *mut _) as *const c_void
        } else {
            ptr::null()
        };
        let req_sg = req_sg_info.required_subgroup_size.max(1);
        let stage_flags = if pin_sg
            && self.caps.compute_full_subgroups
            && (!key.bind_spec_constants || (key.spec.local_size_x % req_sg) == 0)
        {
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT
        } else {
            0
        };

        let stage = VkPipelineShaderStageCreateInfo {
            s_type: VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
            p_next: stage_pnext,
            flags: stage_flags,
            stage: VK_SHADER_STAGE_COMPUTE_BIT,
            module: shader_module,
            p_name: entry_cstr.as_ptr(),
            p_specialization_info: if key.bind_spec_constants {
                &spec_info
            } else {
                ptr::null()
            },
        };

        let cp_info = VkComputePipelineCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            p_next: ptr::null(),
            flags: 0,
            stage,
            layout: pipeline_layout,
            base_pipeline_handle: VK_NULL_HANDLE,
            base_pipeline_index: -1,
        };

        let mut pipeline: VkPipeline = VK_NULL_HANDLE;
        if let Err(e) = vk_check(
            unsafe {
                (dev.create_compute_pipelines)(
                    dev.device,
                    self.vk_cache,
                    1,
                    &cp_info,
                    ptr::null(),
                    &mut pipeline,
                )
            },
            "vkCreateComputePipelines",
        ) {
            unsafe {
                (dev.destroy_pipeline_layout)(dev.device, pipeline_layout, ptr::null());
                (dev.destroy_descriptor_set_layout)(dev.device, descriptor_set_layout, ptr::null());
            }
            return Err(e);
        }

        Ok(VulkanComputePipeline {
            device: Arc::clone(dev),
            pipeline,
            pipeline_layout,
            descriptor_set_layout,
            storage_binding_count: key.storage_binding_count,
            push_constant_bytes: key.push_constant_bytes,
            uses_push_descriptors,
        })
    }

    /// Serialize the driver's persistent `VkPipelineCache` binary blob for cross-run reuse.
    pub fn serialize_cache_bytes(&self) -> Result<Vec<u8>, String> {
        let mut len: usize = 0;
        vk_check(
            unsafe {
                (self.device.get_pipeline_cache_data)(
                    self.device.device,
                    self.vk_cache,
                    &mut len,
                    ptr::null_mut(),
                )
            },
            "vkGetPipelineCacheData(size)",
        )?;
        let mut out = vec![0u8; len];
        if len > 0 {
            vk_check(
                unsafe {
                    (self.device.get_pipeline_cache_data)(
                        self.device.device,
                        self.vk_cache,
                        &mut len,
                        out.as_mut_ptr() as *mut c_void,
                    )
                },
                "vkGetPipelineCacheData(data)",
            )?;
            out.truncate(len);
        }
        Ok(out)
    }
}

impl Drop for VulkanPipelineCache {
    fn drop(&mut self) {
        self.fast_pipelines.write().unwrap().clear();
        self.pipelines.lock().unwrap().clear();
        if self.vk_cache != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_pipeline_cache)(self.device.device, self.vk_cache, ptr::null());
            }
        }
    }
}
