// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Minimal, vendor-neutral Vulkan `1.3+` compute context, pipeline loader, command-buffer
//! recorder, and timeline-semaphore submission engine (`engine/src/next_gen_runtime/vulkan_context.rs`).
//!
//! Built directly on `crate::backends::vulkan::{loader, device_caps, allocator, pipeline_cache,
//! command_graph}` with `0` legacy launcher dependencies. Enforces `Core Rule 16`
//! (`SpecId 0..5` + `require_subgroup_size_control`) and `ZERO_TO_ONE_SPEC.md` §6.2–§6.3
//! (`Layouts A–D`, `112 B` `MatrixPushConstants`).
//!
//! Used by: `crate::next_gen_runtime::{buffer_arena, dispatch_matrix, embed_and_lm_head,
//!          speculative_burst, transformer_runner}`.
//! Calls: `crate::backends::vulkan::{loader, device_caps, allocator, pipeline_cache, command_graph}`.

use crate::backends::vulkan::allocator::{VulkanDeviceBuffer, VulkanSlabAllocator};
use crate::backends::vulkan::command_graph::VulkanTimelineSemaphore;
use crate::backends::vulkan::device_caps::{
    select_and_create_device, VulkanDeviceCaps, VulkanExecProfile,
};
pub use crate::backends::vulkan::device_caps::probe_default_gpu_compute_unit_info;
use crate::backends::vulkan::loader::*;
use crate::backends::vulkan::pipeline_cache::{
    VulkanComputePipeline, VulkanDescriptorRing, VulkanPipelineCache, VulkanPipelineKey,
    VulkanSpecConstants,
};
use crate::next_gen_runtime::abi::{
    nextgen_spec_constants_from_profile, MatrixPushConstants, NextGenLayoutKind,
    NEXTGEN_TENSOR_ALIGN_BYTES,
};
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::{Arc, Mutex};

/// Descriptor buffer binding slice `(VkBuffer, byte_offset, byte_range)`.
#[derive(Clone, Copy, Debug)]
pub struct BufferBinding {
    pub buffer: VkBuffer,
    pub offset: u64,
    pub range: u64,
}

impl BufferBinding {
    #[inline]
    pub fn whole(buf: &VulkanDeviceBuffer) -> Self {
        Self {
            buffer: buf.raw_buffer(),
            offset: 0,
            range: VK_WHOLE_SIZE,
        }
    }

    #[inline]
    pub fn slice(buf: &VulkanDeviceBuffer, offset: u64, range: u64) -> Self {
        Self {
            buffer: buf.raw_buffer(),
            offset,
            range,
        }
    }
}

/// Reference-counted Vulkan `VkCommandPool` owner so `vkDestroyCommandPool` can NEVER run
/// before every `RecordedCommandGraph` allocated from it has freed its `VkCommandBuffer`.
pub struct OwnedCommandPool {
    device: Arc<VkDeviceTable>,
    pub pool: VkCommandPool,
}

impl Drop for OwnedCommandPool {
    fn drop(&mut self) {
        if self.pool != VK_NULL_HANDLE {
            unsafe {
                (self.device.destroy_command_pool)(
                    self.device.device,
                    self.pool,
                    ptr::null(),
                );
            }
        }
    }
}

/// Reusable recorded Vulkan compute command buffer (`VkCommandBuffer`) owned by a command pool.
pub struct RecordedCommandGraph {
    device: Arc<VkDeviceTable>,
    command_pool: Arc<OwnedCommandPool>,
    pub cmd_buf: VkCommandBuffer,
    pub dispatch_count: u32,
}

unsafe impl Send for RecordedCommandGraph {}
unsafe impl Sync for RecordedCommandGraph {}

impl Drop for RecordedCommandGraph {
    fn drop(&mut self) {
        if !self.cmd_buf.is_null() {
            unsafe {
                (self.device.free_command_buffers)(
                    self.device.device,
                    self.command_pool.pool,
                    1,
                    &self.cmd_buf,
                );
            }
        }
    }
}

/// Align a requested compute workgroup width `local_size_x` to an exact non-zero multiple of
/// `subgroup_size` within `[max(64, sg), min(256, max_inv, max_size_x)]` (`§5.1.1` Adreno `Wave128`
/// `VUID-02756` and `<= 32` subgroups/WG LDS guard).
#[inline]
pub const fn align_workgroup_local_size_x(
    requested_local_size_x: u32,
    subgroup_size: u32,
    max_compute_work_group_invocations: u32,
    max_compute_work_group_size_x: u32,
) -> u32 {
    let sg = if subgroup_size < 8 { 8 } else { subgroup_size };
    let hw_min = if max_compute_work_group_invocations < max_compute_work_group_size_x {
        max_compute_work_group_invocations
    } else {
        max_compute_work_group_size_x
    };
    let hw_capped = if hw_min > 256 { 256 } else { hw_min };
    let hw_cap = if hw_capped < sg { sg } else { hw_capped };
    let min_floor = if sg > 64 { sg } else { 64 };
    let clamped_lo = if requested_local_size_x < min_floor {
        min_floor
    } else {
        requested_local_size_x
    };
    let raw_lx = if clamped_lo > hw_cap {
        hw_cap
    } else {
        clamped_lo
    };
    let groups = raw_lx / sg;
    let non_zero_groups = if groups == 0 { 1 } else { groups };
    non_zero_groups * sg
}

/// Align a requested `backbone/` compute workgroup width `local_size_x` to an exact non-zero
/// multiple of `subgroup_size` within `[max(64, sg), min(1024, sg * 32, max_inv, max_size_x)]`.
/// Preserves the `<= 32` subgroups/WG LDS guard across all subgroup widths (`sg = 8 -> <= 256`,
/// `sg = 16 -> <= 512`, `sg >= 32 -> <= 1024`) while allowing `1024`-thread `RMSNorm` (`D >= 2048`)
/// and `512`-thread `pv_split4`/`pv_split8` GQA attention dispatches on capable GPUs (`Core Rule 16`).
#[inline]
pub const fn align_backbone_workgroup_local_size_x(
    requested_local_size_x: u32,
    subgroup_size: u32,
    max_compute_work_group_invocations: u32,
    max_compute_work_group_size_x: u32,
) -> u32 {
    let sg = if subgroup_size < 8 { 8 } else { subgroup_size };
    let hw_min = if max_compute_work_group_invocations < max_compute_work_group_size_x {
        max_compute_work_group_invocations
    } else {
        max_compute_work_group_size_x
    };
    let sg_32_cap = sg.saturating_mul(32);
    let max_backbone_cap = if sg_32_cap < 1024 { sg_32_cap } else { 1024 };
    let hw_capped = if hw_min > max_backbone_cap {
        max_backbone_cap
    } else {
        hw_min
    };
    let hw_cap = if hw_capped < sg { sg } else { hw_capped };
    let min_floor = if sg > 64 { sg } else { 64 };
    let clamped_lo = if requested_local_size_x < min_floor {
        min_floor
    } else {
        requested_local_size_x
    };
    let raw_lx = if clamped_lo > hw_cap {
        hw_cap
    } else {
        clamped_lo
    };
    let groups = raw_lx / sg;
    let non_zero_groups = if groups == 0 { 1 } else { groups };
    non_zero_groups * sg
}

/// Core Vulkan `1.3+` compute runtime context for next-generation lossless execution.
pub struct NextGenVulkanContext {
    _instance: Arc<VkInstanceTable>,
    pub physical_device: VkPhysicalDevice,
    pub device: Arc<VkDeviceTable>,
    pub queue: VkQueue,
    pub queue_mutex: Mutex<()>,
    pub caps: VulkanDeviceCaps,
    pub profile: VulkanExecProfile,
    pub base_spec: VulkanSpecConstants,
    pub allocator: Arc<VulkanSlabAllocator>,
    pub pipeline_cache: Arc<VulkanPipelineCache>,
    fast_pipeline_cache: Mutex<HashMap<VulkanPipelineKey, Arc<VulkanComputePipeline>>>,
    pub descriptor_ring: Arc<VulkanDescriptorRing>,
    pub timeline: Arc<VulkanTimelineSemaphore>,
    pub command_pool: Arc<OwnedCommandPool>,
    pub dummy_ssbo: VulkanDeviceBuffer,
    pub spv_dir: PathBuf,
}

unsafe impl Send for NextGenVulkanContext {}
unsafe impl Sync for NextGenVulkanContext {}

impl Drop for NextGenVulkanContext {
    fn drop(&mut self) {
        unsafe {
            let _ = (self.device.queue_wait_idle)(self.queue);
        }
    }
}

impl NextGenVulkanContext {
    /// Initialize a clean Vulkan `1.3+` compute context and resolve the `gpu_vulkan/next_gen/bf16/bin`
    /// `.spv` directory (`BITLOCK_NEXTGEN_SPV_DIR` override supported).
    pub fn new() -> Result<Arc<Self>, String> {
        let instance = VkInstanceTable::create()?;
        let (physical_device, device, queue, caps, profile) = select_and_create_device(&instance)?;
        let base_spec = nextgen_spec_constants_from_profile(&profile);

        let allocator = VulkanSlabAllocator::new(
            Arc::clone(&device),
            caps.clone(),
            profile.use_bda,
            caps.memory_types.device_local_heap_bytes,
        );
        let pipeline_cache = VulkanPipelineCache::new(
            Arc::clone(&device),
            caps.clone(),
            profile.clone(),
            None,
        )?;
        let descriptor_ring = Arc::new(VulkanDescriptorRing::new(Arc::clone(&device), 32768, 18)?);
        let timeline = VulkanTimelineSemaphore::new(Arc::clone(&device), 0)?;

        let pool_info = VkCommandPoolCreateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
            p_next: ptr::null(),
            flags: VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT,
            queue_family_index: caps.compute_queue_family_index,
        };
        let mut command_pool: VkCommandPool = VK_NULL_HANDLE;
        let res = unsafe {
            (device.create_command_pool)(device.device, &pool_info, ptr::null(), &mut command_pool)
        };
        if res != VK_SUCCESS {
            return Err(format!("vkCreateCommandPool failed with VkResult {res}"));
        }
        let command_pool = Arc::new(OwnedCommandPool {
            device: Arc::clone(&device),
            pool: command_pool,
        });

        // 256 B zero-initialized dummy SSBO for absent optional bindings (Layouts A-D).
        let dummy_ssbo = allocator.alloc_device_buffer(NEXTGEN_TENSOR_ALIGN_BYTES)?;
        let spv_dir = Self::resolve_nextgen_spv_dir();

        let ctx = Arc::new(Self {
            _instance: instance,
            physical_device,
            device,
            queue,
            queue_mutex: Mutex::new(()),
            caps,
            profile,
            base_spec,
            allocator,
            pipeline_cache,
            fast_pipeline_cache: Mutex::new(HashMap::new()),
            descriptor_ring,
            timeline,
            command_pool,
            dummy_ssbo,
            spv_dir,
        });

        // Zero-initialize dummy_ssbo once at startup.
        let zeros = [0u8; NEXTGEN_TENSOR_ALIGN_BYTES];
        ctx.upload_into_device(&ctx.dummy_ssbo, 0, &zeros)?;
        Ok(ctx)
    }

    /// Resolve the compiled next-gen SPIR-V directory (`gpu_vulkan/next_gen/bf16/bin`).
    pub fn resolve_nextgen_spv_dir() -> PathBuf {
        if let Ok(env_dir) = std::env::var("BITLOCK_NEXTGEN_SPV_DIR") {
            let p = PathBuf::from(env_dir);
            if p.is_dir() {
                return p;
            }
        }
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let repo_candidate = manifest_dir
            .parent()
            .unwrap_or(manifest_dir.as_path())
            .join("gpu_vulkan")
            .join("next_gen")
            .join("bf16")
            .join("bin");
        if repo_candidate.is_dir() {
            return repo_candidate;
        }
        PathBuf::from("gpu_vulkan/next_gen/bf16/bin")
    }

    #[inline]
    pub fn dummy_binding(&self) -> BufferBinding {
        BufferBinding::whole(&self.dummy_ssbo)
    }

    /// Probed GPU Compute Unit / SM / shader-core count from `VulkanExecProfile` (`H5`).
    ///
    /// Used by: `estimated_compute_units`.
    /// Calls: None.
    #[inline]
    pub fn auto_default_compute_units(&self) -> u32 {
        self.profile.detected_compute_units
    }

    /// Effective GPU Compute Unit count for Split-K and workgroup planners, honoring the canonical
    /// runtime atomic override -> `BITLOCK_COMPUTE_UNITS` -> `BITLOCK_VULKAN_CU_COUNT` ->
    /// `auto_default_compute_units()` precedence chain.
    ///
    /// Used by: `crate::next_gen_runtime::{dispatch_matrix, fp8_seven_octave, int8_split_draft,
    ///          model_families, nvfp4_e2m1_delta4_scales, subtractive_seven_octave}`.
    /// Calls: `crate::common::hardware_specs::effective_vulkan_compute_units`,
    ///        `Self::auto_default_compute_units`.
    #[inline]
    pub fn estimated_compute_units(&self) -> u32 {
        crate::common::hardware_specs::effective_vulkan_compute_units(
            self.auto_default_compute_units(),
        )
    }

    fn build_nextgen_pipeline_key(
        &self,
        shader_id: &str,
        layout_kind: NextGenLayoutKind,
        local_size_x_override: Option<u32>,
    ) -> VulkanPipelineKey {
        let aligned_lx = align_workgroup_local_size_x(
            local_size_x_override.unwrap_or(self.base_spec.local_size_x),
            self.base_spec.subgroup_size,
            self.caps.max_compute_work_group_invocations,
            self.caps.max_compute_work_group_size[0],
        );
        let spec = self.base_spec.with_local_size_x(aligned_lx);
        let pin_sg = if self.profile.require_subgroup_size_control {
            Some(spec.subgroup_size)
        } else {
            None
        };
        VulkanPipelineKey {
            shader_id: shader_id.to_string(),
            entry_point: "main".to_string(),
            spec,
            storage_binding_count: layout_kind.binding_count(),
            push_constant_bytes: core::mem::size_of::<MatrixPushConstants>() as u32,
            bind_spec_constants: true,
            pin_subgroup_size: pin_sg,
        }
    }

    /// Load (or fetch from cache) a next-generation compute pipeline by stem via `BITLOCK_NEXTGEN_SPV_DIR`
    /// override first, then the unified `gpu_vulkan/shader_manifest.json`, then `<spv_dir>/<shader_name>.spv`.
    pub fn load_pipeline(
        &self,
        shader_name: &str,
        layout_kind: NextGenLayoutKind,
        local_size_x_override: Option<u32>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let key = self.build_nextgen_pipeline_key(shader_name, layout_kind, local_size_x_override);
        if let Some(cached) = self.fast_pipeline_cache.lock().unwrap().get(&key).cloned() {
            return Ok(cached);
        }
        let filename = format!("{shader_name}.spv");
        if let Ok(env_dir) = std::env::var("BITLOCK_NEXTGEN_SPV_DIR") {
            let env_path = PathBuf::from(env_dir.trim()).join(&filename);
            if env_path.is_file() {
                return self.load_pipeline_from_path(
                    shader_name,
                    &env_path,
                    layout_kind,
                    local_size_x_override,
                );
            }
        }
        if let Ok(manifest) = crate::backends::vulkan::shader_manifest::ShaderManifest::global() {
            if let Some(manifest_path) = manifest.resolve_shader_path(shader_name) {
                if manifest_path.is_file() {
                    return self.load_pipeline_from_path(
                        shader_name,
                        manifest_path,
                        layout_kind,
                        local_size_x_override,
                    );
                }
            }
        }
        let primary_path = self.spv_dir.join(&filename);
        self.load_pipeline_from_path(shader_name, &primary_path, layout_kind, local_size_x_override)
    }

    /// Load (or fetch from cache) a compute pipeline from an explicit `.spv` file path.
    pub fn load_pipeline_from_path(
        &self,
        shader_id: &str,
        spv_path: &Path,
        layout_kind: NextGenLayoutKind,
        local_size_x_override: Option<u32>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let key = self.build_nextgen_pipeline_key(shader_id, layout_kind, local_size_x_override);
        if let Some(cached) = self.fast_pipeline_cache.lock().unwrap().get(&key).cloned() {
            return Ok(cached);
        }
        let spv_bytes = std::fs::read(spv_path)
            .map_err(|e| format!("failed to read SPIR-V {}: {e}", spv_path.display()))?;
        let pipeline = self
            .pipeline_cache
            .get_or_create_pipeline_bytes(key.clone(), &spv_bytes)?;
        self.fast_pipeline_cache
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    /// Load a RADV-verified `StickyAccI64` backbone/conv shader from `gpu_vulkan/bin/<name>_{full,core13}.spv`
    /// using the canonical legacy `VulkanSpecConstants::from_profile(&self.profile)`.
    pub fn load_backbone_pipeline(
        &self,
        shader_name: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        self.load_backbone_pipeline_wg(shader_name, storage_binding_count, push_constant_bytes, None)
    }

    pub fn load_backbone_pipeline_wg(
        &self,
        shader_name: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        local_size_x_override: Option<u32>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let suffix = self.pipeline_cache.storage_profile_suffix();
        let mut spec = VulkanSpecConstants::from_profile(&self.profile);
        spec.local_size_x = align_backbone_workgroup_local_size_x(
            local_size_x_override.unwrap_or(spec.local_size_x),
            spec.subgroup_size,
            self.caps.max_compute_work_group_invocations,
            self.caps.max_compute_work_group_size[0],
        );
        let pin_sg = if self.profile.require_subgroup_size_control {
            Some(spec.subgroup_size)
        } else {
            None
        };
        let key = VulkanPipelineKey {
            shader_id: format!("backbone_{shader_name}_{suffix}_lx{}", spec.local_size_x),
            entry_point: "main".to_string(),
            spec,
            storage_binding_count,
            push_constant_bytes,
            bind_spec_constants: true,
            pin_subgroup_size: pin_sg,
        };
        if let Some(cached) = self.fast_pipeline_cache.lock().unwrap().get(&key).cloned() {
            return Ok(cached);
        }
        let spv_path = VulkanPipelineCache::resolve_entrypoint_spv_path(shader_name, suffix)?;
        let spv_bytes = std::fs::read(&spv_path)
            .map_err(|e| format!("failed to read backbone SPIR-V {}: {e}", spv_path.display()))?;
        let pipeline = self
            .pipeline_cache
            .get_or_create_pipeline_bytes(key.clone(), &spv_bytes)?;
        self.fast_pipeline_cache
            .lock()
            .unwrap()
            .insert(key, Arc::clone(&pipeline));
        Ok(pipeline)
    }

    /// Allocate a dedicated descriptor ring (e.g. for static startup-cached burst command graphs
    /// so transient eager/prefill dispatches never wrap or overwrite cached graph descriptor sets).
    pub fn create_descriptor_ring(&self, max_sets: u32) -> Result<Arc<VulkanDescriptorRing>, String> {
        Ok(Arc::new(VulkanDescriptorRing::new(
            Arc::clone(&self.device),
            max_sets.max(256),
            18,
        )?))
    }

    /// Allocate a primary `VkCommandBuffer` and begin recording (`simultaneous_use = true` for
    /// static reusable graphs like the `4`-graph speculative burst bank).
    pub fn begin_recording(&self, one_time: bool) -> Result<NextGenCommandRecorder<'_>, String> {
        self.begin_recording_with_ring(one_time, None)
    }

    /// Allocate a primary `VkCommandBuffer` using an optional dedicated descriptor ring.
    pub fn begin_recording_with_ring(
        &self,
        one_time: bool,
        custom_ring: Option<Arc<VulkanDescriptorRing>>,
    ) -> Result<NextGenCommandRecorder<'_>, String> {
        let alloc_info = VkCommandBufferAllocateInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
            p_next: ptr::null(),
            command_pool: self.command_pool.pool,
            level: VK_COMMAND_BUFFER_LEVEL_PRIMARY,
            command_buffer_count: 1,
        };
        let mut cmd_buf: VkCommandBuffer = ptr::null_mut();
        let res = unsafe {
            (self.device.allocate_command_buffers)(self.device.device, &alloc_info, &mut cmd_buf)
        };
        if res != VK_SUCCESS {
            return Err(format!("vkAllocateCommandBuffers failed: {res}"));
        }
        let begin_info = VkCommandBufferBeginInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO,
            p_next: ptr::null(),
            flags: if one_time {
                VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT
            } else {
                VK_COMMAND_BUFFER_USAGE_SIMULTANEOUS_USE_BIT
            },
            p_inheritance_info: ptr::null(),
        };
        let bres = unsafe { (self.device.begin_command_buffer)(cmd_buf, &begin_info) };
        if bres != VK_SUCCESS {
            unsafe {
                (self.device.free_command_buffers)(
                    self.device.device,
                    self.command_pool.pool,
                    1,
                    &cmd_buf,
                );
            }
            return Err(format!("vkBeginCommandBuffer failed: {bres}"));
        }
        Ok(NextGenCommandRecorder {
            ctx: self,
            custom_ring,
            cmd_buf,
            dispatch_count: 0,
            finished: false,
        })
    }

    /// Submit a recorded command graph on the compute queue and return its timeline signal value.
    pub fn submit_async(&self, graph: &RecordedCommandGraph) -> Result<u64, String> {
        self.submit_async_after(graph, None)
    }

    /// Submit a recorded command graph asynchronously, optionally chaining a GPU-side timeline wait
    /// on `wait_val` (`VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT`) so 2-deep pipelined submissions execute
    /// strictly in order on the GPU with zero CPU-GPU round-trip bubble and zero data races.
    pub fn submit_async_after(
        &self,
        graph: &RecordedCommandGraph,
        wait_val: Option<u64>,
    ) -> Result<u64, String> {
        let _guard = self.queue_mutex.lock().unwrap();
        let signal_val = self.timeline.reserve_next_signal_value();
        let sem = self.timeline.raw_semaphore();
        let wait_info = VkSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            p_next: ptr::null(),
            semaphore: sem,
            value: wait_val.unwrap_or(0),
            stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            device_index: 0,
        };
        let signal_info = VkSemaphoreSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO,
            p_next: ptr::null(),
            semaphore: sem,
            value: signal_val,
            stage_mask: VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
            device_index: 0,
        };
        let cmd_info = VkCommandBufferSubmitInfo {
            s_type: VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO,
            p_next: ptr::null(),
            command_buffer: graph.cmd_buf,
            device_mask: 0,
        };
        let submit_info = VkSubmitInfo2 {
            s_type: VK_STRUCTURE_TYPE_SUBMIT_INFO_2,
            p_next: ptr::null(),
            flags: 0,
            wait_semaphore_info_count: if wait_val.is_some() { 1 } else { 0 },
            p_wait_semaphore_infos: if wait_val.is_some() {
                &wait_info
            } else {
                ptr::null()
            },
            command_buffer_info_count: 1,
            p_command_buffer_infos: &cmd_info,
            signal_semaphore_info_count: 1,
            p_signal_semaphore_infos: &signal_info,
        };
        let res = unsafe {
            (self.device.queue_submit2)(self.queue, 1, &submit_info, VK_NULL_HANDLE)
        };
        if res != VK_SUCCESS {
            return Err(format!("vkQueueSubmit failed: {res}"));
        }
        Ok(signal_val)
    }

    /// Wait for a previously submitted timeline value to complete on the GPU.
    pub fn wait_timeline(&self, value: u64) -> Result<(), String> {
        self.timeline.wait(value, u64::MAX)
    }

    /// Submit a recorded graph and block until completion.
    pub fn submit_and_wait(&self, graph: &RecordedCommandGraph) -> Result<(), String> {
        let val = self.submit_async(graph)?;
        self.wait_timeline(val)
    }

    /// Allocate a `DEVICE_LOCAL` buffer, preferring a persistently mapped coherent buffer on
    /// unified-memory GPUs (`device_local_is_host_visible == true`, `H4`) so host uploads bypass
    /// staging allocations, command buffers, and `vkQueueWaitIdle`.
    pub fn alloc_device_or_uma_buffer(
        &self,
        logical_bytes: usize,
    ) -> Result<VulkanDeviceBuffer, String> {
        if self.caps.memory_types.device_local_is_host_visible {
            self.allocator.alloc_host_visible_buffer(logical_bytes)
        } else {
            self.allocator.alloc_device_buffer(logical_bytes)
        }
    }

    /// Upload host bytes into a mutable `VulkanDeviceBuffer` at `dst_offset`.
    ///
    /// Fast path (`H4`): When `dst` is persistently host-mapped (`HOST_VISIBLE | HOST_COHERENT`,
    /// e.g. Apple Silicon / Strix Halo / Intel iGPU / Android UMA), performs a direct coherent
    /// `memcpy` with `0` staging allocation, `0` command buffer, and `0` `vkQueueWaitIdle`.
    /// Falls back to staged `vkCmdCopyBuffer` on discrete non-host-visible VRAM.
    pub fn upload_into_device_mut(
        &self,
        dst: &mut VulkanDeviceBuffer,
        dst_offset: u64,
        src_bytes: &[u8],
    ) -> Result<(), String> {
        if src_bytes.is_empty() {
            return Ok(());
        }
        if let Some(mapped) = dst.as_mapped_slice_mut() {
            let start = usize::try_from(dst_offset)
                .map_err(|_| format!("upload_into_device_mut dst_offset overflow: {dst_offset}"))?;
            let end = start.checked_add(src_bytes.len()).ok_or_else(|| {
                format!(
                    "upload_into_device_mut range overflow: offset={start} len={}",
                    src_bytes.len()
                )
            })?;
            if end > mapped.len() {
                return Err(format!(
                    "upload_into_device_mut out of bounds: end={end} > mapped_len={}",
                    mapped.len()
                ));
            }
            mapped[start..end].copy_from_slice(src_bytes);
            return Ok(());
        }
        self.upload_into_device(dst, dst_offset, src_bytes)
    }

    /// Upload host bytes into an existing `DEVICE_LOCAL` buffer at `dst_offset`.
    pub fn upload_into_device(
        &self,
        dst: &VulkanDeviceBuffer,
        dst_offset: u64,
        src_bytes: &[u8],
    ) -> Result<(), String> {
        if src_bytes.is_empty() {
            return Ok(());
        }
        let mut staging = self.allocator.alloc_host_visible_buffer(src_bytes.len())?;
        staging.write_host_bytes(src_bytes)?;
        let mut rec = self.begin_recording(true)?;
        rec.copy_buffer(
            staging.raw_buffer(),
            dst.raw_buffer(),
            0,
            dst_offset,
            src_bytes.len() as u64,
        );
        let graph = rec.finish()?;
        self.submit_and_wait(&graph)
    }

    /// Allocate a new `DEVICE_LOCAL` buffer and upload `src_bytes` into it (`H4` zero-staging
    /// direct `memcpy` on unified-memory GPUs where `device_local_is_host_visible == true`).
    pub fn alloc_and_upload_device(&self, src_bytes: &[u8]) -> Result<VulkanDeviceBuffer, String> {
        let alloc_len = src_bytes.len().max(NEXTGEN_TENSOR_ALIGN_BYTES);
        if self.caps.memory_types.device_local_is_host_visible {
            let mut dev_buf = self.allocator.alloc_host_visible_buffer(alloc_len)?;
            self.upload_into_device_mut(&mut dev_buf, 0, src_bytes)?;
            return Ok(dev_buf);
        }
        let dev_buf = self.allocator.alloc_device_buffer(alloc_len)?;
        self.upload_into_device(&dev_buf, 0, src_bytes)?;
        Ok(dev_buf)
    }

    /// Download `byte_len` bytes from a `DEVICE_LOCAL` buffer back to host memory (for L2 exactness
    /// tests and final token readback only — never for weight D2H).
    pub fn download_from_device(
        &self,
        src: &VulkanDeviceBuffer,
        src_offset: u64,
        byte_len: usize,
    ) -> Result<Vec<u8>, String> {
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        let staging = self.allocator.alloc_host_visible_buffer(byte_len)?;
        let mut rec = self.begin_recording(true)?;
        rec.copy_buffer(
            src.raw_buffer(),
            staging.raw_buffer(),
            src_offset,
            0,
            byte_len as u64,
        );
        let graph = rec.finish()?;
        self.submit_and_wait(&graph)?;
        let mapped = staging
            .as_mapped_slice()
            .ok_or_else(|| "staging buffer is not host-mapped".to_string())?;
        Ok(mapped[..byte_len].to_vec())
    }
}

/// Active Vulkan compute command-buffer recorder.
pub struct NextGenCommandRecorder<'a> {
    ctx: &'a NextGenVulkanContext,
    custom_ring: Option<Arc<VulkanDescriptorRing>>,
    cmd_buf: VkCommandBuffer,
    dispatch_count: u32,
    finished: bool,
}

impl<'a> Drop for NextGenCommandRecorder<'a> {
    fn drop(&mut self) {
        if !self.finished && !self.cmd_buf.is_null() {
            unsafe {
                (self.ctx.device.free_command_buffers)(
                    self.ctx.device.device,
                    self.ctx.command_pool.pool,
                    1,
                    &self.cmd_buf,
                );
            }
        }
    }
}

impl<'a> NextGenCommandRecorder<'a> {
    /// Record a `vkCmdCopyBuffer` transfer.
    pub fn copy_buffer(
        &mut self,
        src: VkBuffer,
        dst: VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) {
        let region = VkBufferCopy {
            src_offset,
            dst_offset,
            size,
        };
        unsafe {
            (self.ctx.device.cmd_copy_buffer)(self.cmd_buf, src, dst, 1, &region);
        }
    }

    /// Record a `vkCmdFillBuffer` transfer (`dst_offset` and `size` must be multiples of 4 bytes).
    pub fn fill_buffer_u32(&mut self, dst: VkBuffer, dst_offset: u64, size: u64, data: u32) {
        unsafe {
            (self.ctx.device.cmd_fill_buffer)(self.cmd_buf, dst, dst_offset, size, data);
        }
    }

    /// Record a compute-to-compute memory barrier (`vkCmdPipelineBarrier2`).
    pub fn compute_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            src_access_mask: VK_ACCESS_2_SHADER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a transfer-to-transfer+compute memory barrier (`vkCmdPipelineBarrier2`) so a full-buffer
    /// `vkCmdFillBuffer` zero-clear completes before subsequent sparse `vkCmdFillBuffer` / `vkCmdCopyBuffer`
    /// writes or compute shader reads on the same buffer (`0` WAW hazards).
    pub fn transfer_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT
                | VK_ACCESS_2_TRANSFER_WRITE_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a transfer-to-compute+indirect memory barrier (`vkCmdPipelineBarrier2`) after
    /// `vkCmdCopyBuffer` so compute shaders and `vkCmdDispatchIndirect` observe the copied bytes
    /// (e.g. `draft_pos_buf[0]`, `Moe3dFused` split).
    pub fn transfer_to_compute_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            src_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            dst_access_mask: VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT
                | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a compute-to-transfer + compute memory barrier (`vkCmdPipelineBarrier2`) before
    /// `vkCmdCopyBuffer` reads compute shader outputs (e.g. `SpecControlState` -> `host_shadow`).
    pub fn compute_to_transfer_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            src_access_mask: VK_ACCESS_2_SHADER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_TRANSFER_READ_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a compute-to-indirect + compute memory barrier (`vkCmdPipelineBarrier2`)
    /// before `vkCmdDispatchIndirect` reads GPU-written dispatch dimensions.
    pub fn compute_to_indirect_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            src_access_mask: VK_ACCESS_2_SHADER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a combined compute+indirect-read to compute memory barrier (`vkCmdPipelineBarrier2`)
    /// after `epilogue_bf16_subtractive_nonfinite_ieee754_core13` so both compute writes and
    /// `vkCmdDispatchIndirect` reads complete before subsequent compute dispatches.
    pub fn compute_and_indirect_read_to_compute_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            src_access_mask: VK_ACCESS_2_SHADER_WRITE_BIT
                | VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_SHADER_READ_BIT | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a lightweight indirect-read to transfer-write WAR execution/memory barrier
    /// (`vkCmdPipelineBarrier2`) with `src_access_mask = 0` (`0` `SHADER_WRITE_BIT` -> zero RDNA 4
    /// `GL2` L2 cache flush) before `vkCmdFillBuffer` populates `grid_x`/`grid_y` of indirect
    /// dispatch slots whose `.z` was written by `Stage A`.
    pub fn indirect_read_to_transfer_write_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT,
            src_access_mask: 0,
            dst_stage_mask: VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            dst_access_mask: VK_ACCESS_2_TRANSFER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Record a combined compute+transfer to indirect+compute memory barrier
    /// (`vkCmdPipelineBarrier2`) so `Pass 1 (pair = 0)` partial writes and
    /// `fill_buffer_u32`/`copy_buffer` indirect command setups synchronize in one barrier
    /// before `vkCmdDispatchIndirect`.
    pub fn compute_and_transfer_to_indirect_barrier(&mut self) {
        let mem_barrier = VkMemoryBarrier2 {
            s_type: VK_STRUCTURE_TYPE_MEMORY_BARRIER_2,
            p_next: ptr::null(),
            src_stage_mask: VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT
                | VK_PIPELINE_STAGE_2_TRANSFER_BIT,
            src_access_mask: VK_ACCESS_2_SHADER_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
            dst_stage_mask: VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT
                | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
            dst_access_mask: VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT
                | VK_ACCESS_2_SHADER_READ_BIT
                | VK_ACCESS_2_SHADER_WRITE_BIT,
        };
        let dep_info = VkDependencyInfo {
            s_type: VK_STRUCTURE_TYPE_DEPENDENCY_INFO,
            p_next: ptr::null(),
            dependency_flags: 0,
            memory_barrier_count: 1,
            p_memory_barriers: &mem_barrier,
            buffer_memory_barrier_count: 0,
            p_buffer_memory_barriers: ptr::null(),
            image_memory_barrier_count: 0,
            p_image_memory_barriers: ptr::null(),
        };
        unsafe {
            (self.ctx.device.cmd_pipeline_barrier2)(self.cmd_buf, &dep_info);
        }
    }

    /// Bind a pipeline, SSBO bindings, `112 B` push constants, and record `vkCmdDispatchIndirect`.
    pub fn dispatch_indirect(
        &mut self,
        pipeline: &VulkanComputePipeline,
        bindings: &[BufferBinding],
        push_constants: &MatrixPushConstants,
        indirect_buf: VkBuffer,
        indirect_offset: u64,
    ) -> Result<(), String> {
        self.dispatch_indirect_raw_pc(
            pipeline,
            bindings,
            push_constants.as_bytes(),
            indirect_buf,
            indirect_offset,
        )
    }

    /// Bind a pipeline, up to `32` push-descriptor SSBO bindings (or descriptor-ring fallback),
    /// arbitrary push-constant bytes (`<= 128 B`), and record `vkCmdDispatchIndirect`.
    pub fn dispatch_indirect_raw_pc(
        &mut self,
        pipeline: &VulkanComputePipeline,
        bindings: &[BufferBinding],
        pc_bytes: &[u8],
        indirect_buf: VkBuffer,
        indirect_offset: u64,
    ) -> Result<(), String> {
        self.bind_pipeline_descriptors_and_pc(pipeline, bindings, pc_bytes)?;
        unsafe {
            (self.ctx.device.cmd_dispatch_indirect)(self.cmd_buf, indirect_buf, indirect_offset);
        }
        self.dispatch_count += 1;
        Ok(())
    }

    /// Bind a pipeline, SSBO descriptor bindings (`Layouts A–D`), `112 B` push constants, and
    /// record `vkCmdDispatch(group_x, group_y, group_z)`.
    pub fn dispatch(
        &mut self,
        pipeline: &VulkanComputePipeline,
        bindings: &[BufferBinding],
        push_constants: &MatrixPushConstants,
        group_x: u32,
        group_y: u32,
        group_z: u32,
    ) -> Result<(), String> {
        self.dispatch_raw_pc(
            pipeline,
            bindings,
            push_constants.as_bytes(),
            group_x,
            group_y,
            group_z,
        )
    }

    /// Bind a pipeline, up to `32` push-descriptor SSBO bindings (or descriptor-ring fallback),
    /// arbitrary push-constant bytes (`<= 128 B`), and record `vkCmdDispatch(group_x, group_y, group_z)`.
    pub fn dispatch_raw_pc(
        &mut self,
        pipeline: &VulkanComputePipeline,
        bindings: &[BufferBinding],
        pc_bytes: &[u8],
        group_x: u32,
        group_y: u32,
        group_z: u32,
    ) -> Result<(), String> {
        self.bind_pipeline_descriptors_and_pc(pipeline, bindings, pc_bytes)?;
        unsafe {
            (self.ctx.device.cmd_dispatch)(self.cmd_buf, group_x, group_y, group_z);
        }
        self.dispatch_count += 1;
        Ok(())
    }

    fn bind_pipeline_descriptors_and_pc(
        &mut self,
        pipeline: &VulkanComputePipeline,
        bindings: &[BufferBinding],
        pc_bytes: &[u8],
    ) -> Result<(), String> {
        if bindings.len() != pipeline.storage_binding_count as usize {
            return Err(format!(
                "binding count mismatch: provided {}, pipeline expects {}",
                bindings.len(),
                pipeline.storage_binding_count
            ));
        }
        unsafe {
            (self.ctx.device.cmd_bind_pipeline)(
                self.cmd_buf,
                VK_PIPELINE_BIND_POINT_COMPUTE,
                pipeline.pipeline,
            );
            const MAX_STACK_PUSH_BINDINGS: usize = 32;
            if pipeline.uses_push_descriptors && bindings.len() <= MAX_STACK_PUSH_BINDINGS {
                let push_fn = self.ctx.device.cmd_push_descriptor_set_khr.ok_or_else(|| {
                    "pipeline uses push descriptors but vkCmdPushDescriptorSetKHR is null"
                        .to_string()
                })?;
                let mut buf_infos = [VkDescriptorBufferInfo {
                    buffer: VK_NULL_HANDLE,
                    offset: 0,
                    range: 0,
                }; MAX_STACK_PUSH_BINDINGS];
                let mut writes = [VkWriteDescriptorSet {
                    s_type: VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET,
                    p_next: ptr::null(),
                    dst_set: VK_NULL_HANDLE,
                    dst_binding: 0,
                    dst_array_element: 0,
                    descriptor_count: 1,
                    descriptor_type: VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
                    p_image_info: ptr::null(),
                    p_buffer_info: ptr::null(),
                    p_texel_buffer_view: ptr::null(),
                }; MAX_STACK_PUSH_BINDINGS];
                for (i, b) in bindings.iter().enumerate() {
                    buf_infos[i] = VkDescriptorBufferInfo {
                        buffer: b.buffer,
                        offset: b.offset,
                        range: b.range,
                    };
                    writes[i].dst_binding = i as u32;
                    writes[i].p_buffer_info = &buf_infos[i];
                }
                push_fn(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline.pipeline_layout,
                    0,
                    bindings.len() as u32,
                    writes.as_ptr(),
                );
            } else if pipeline.uses_push_descriptors {
                return Err(format!(
                    "push-descriptor binding count {} exceeds stack limit {}",
                    bindings.len(),
                    MAX_STACK_PUSH_BINDINGS
                ));
            } else {
                let raw_tuples: Vec<(VkBuffer, u64, u64)> = bindings
                    .iter()
                    .map(|b| (b.buffer, b.offset, b.range))
                    .collect();
                let ring = self
                    .custom_ring
                    .as_deref()
                    .unwrap_or(&self.ctx.descriptor_ring);
                let desc_set = ring.allocate_and_update_storage_set(
                    pipeline.descriptor_set_layout,
                    &raw_tuples,
                )?;
                (self.ctx.device.cmd_bind_descriptor_sets)(
                    self.cmd_buf,
                    VK_PIPELINE_BIND_POINT_COMPUTE,
                    pipeline.pipeline_layout,
                    0,
                    1,
                    &desc_set,
                    0,
                    ptr::null(),
                );
            }
            if !pc_bytes.is_empty() {
                (self.ctx.device.cmd_push_constants)(
                    self.cmd_buf,
                    pipeline.pipeline_layout,
                    VK_SHADER_STAGE_COMPUTE_BIT,
                    0,
                    pc_bytes.len() as u32,
                    pc_bytes.as_ptr().cast(),
                );
            }
        }
        Ok(())
    }

    /// Finalize recording and return an owned reusable `RecordedCommandGraph`.
    pub fn finish(mut self) -> Result<RecordedCommandGraph, String> {
        let res = unsafe { (self.ctx.device.end_command_buffer)(self.cmd_buf) };
        if res != VK_SUCCESS {
            return Err(format!("vkEndCommandBuffer failed: {res}"));
        }
        self.finished = true;
        Ok(RecordedCommandGraph {
            device: Arc::clone(&self.ctx.device),
            command_pool: Arc::clone(&self.ctx.command_pool),
            cmd_buf: self.cmd_buf,
            dispatch_count: self.dispatch_count,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{align_backbone_workgroup_local_size_x, align_workgroup_local_size_x};

    #[test]
    fn test_align_backbone_workgroup_local_size_x_caps_at_32_subgroups_and_1024() {
        assert_eq!(align_backbone_workgroup_local_size_x(1024, 32, 1024, 1024), 1024);
        assert_eq!(align_backbone_workgroup_local_size_x(512, 32, 1024, 1024), 512);
        assert_eq!(align_backbone_workgroup_local_size_x(1024, 16, 1024, 1024), 512);
        assert_eq!(align_backbone_workgroup_local_size_x(512, 8, 1024, 1024), 256);
        assert_eq!(align_backbone_workgroup_local_size_x(512, 32, 256, 256), 256);
        assert_eq!(align_backbone_workgroup_local_size_x(1024, 64, 1024, 1024), 1024);
    }

    #[test]
    fn test_align_workgroup_local_size_x_adreno_wave128_and_all_sg_widths() {
        // Adreno Wave128: `Some(64)` promotes to `128`, `Some(256)` stays `256`, `max_inv = 128` -> `128`.
        assert_eq!(align_workgroup_local_size_x(64, 128, 1024, 1024), 128);
        assert_eq!(align_workgroup_local_size_x(192, 128, 1024, 1024), 128);
        assert_eq!(align_workgroup_local_size_x(256, 128, 1024, 1024), 256);
        assert_eq!(align_workgroup_local_size_x(256, 128, 128, 128), 128);
        // All standard subgroup widths {8, 16, 32, 64, 128} stay non-zero exact multiples <= 256 and <= 32 subgroups.
        for sg in [8u32, 16, 32, 64, 128] {
            for req in [32u32, 64, 96, 128, 192, 256, 512] {
                for hw_cap in [128u32, 256, 1024] {
                    let aligned = align_workgroup_local_size_x(req, sg, hw_cap, hw_cap);
                    assert_eq!(aligned % sg, 0, "sg={sg} req={req} hw={hw_cap}");
                    assert!(aligned >= sg && aligned <= 256, "sg={sg} req={req} hw={hw_cap} got={aligned}");
                    assert!(aligned / sg <= 32, "subgroups exceeded 32: sg={sg} aligned={aligned}");
                }
            }
        }
    }
}
