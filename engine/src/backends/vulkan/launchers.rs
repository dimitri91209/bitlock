// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Modular Vulkan `1.3+` compute backend facade, host buffer transfer helpers, `GpuVerifyBackend`
//! trait adapter, and live hardware unit tests (`engine/src/backends/vulkan/launchers.rs`).
//!
//! Stage 6 of the vendor-neutral Vulkan `1.3+` compute backend pipeline: composes `loader`,
//! `device_caps`, `allocator`, `pipeline_cache`, and `command_graph` into a single thread-safe
//! `VulkanBackend` handle mirroring `crate::backends::hip::HipBackend`. Provides zero-`wgpu`
//! device initialization, live VRAM `mem_info()`, slab-backed buffer upload/readback, persistent
//! host-mapped `Plane-B` creation, zero-copy DMA-BUF foreign pointer import, reusable compute
//! command graphs, hardware GPU timestamp queries, and clean runtime launcher entrypoints ready
//! for Phase V.2–V.5 SPIR-V `1.6` compute shaders.
//!
//! Used by: `crate::backends::vulkan::mod`, `crate::gpu_vulkan`, `crate::runtime`, and `crate::verification`.
//! Calls: `crate::backends::vulkan::{loader, device_caps, allocator, pipeline_cache, command_graph}`
//! and `crate::backends::traits::GpuVerifyBackend`.

#![allow(dead_code)]

use crate::backends::traits::{
    validate_native_bf16_upload_dims, validate_nvfp4_upload_dims,
    validate_tcas_full_bf16_upload_dims, validate_tcas_plane_a_upload_dims, BackboneBufSlice,
    GpuBackboneBackend, GpuLaunchTiming, GpuVerifyBackend,
};
use crate::backends::vulkan::allocator::{
    VulkanDeviceBuffer, VulkanForeignBufferCache, VulkanImportedDmabuf, VulkanMappedHostBuffer,
    VulkanNativeBf16Weights, VulkanNvfp4Weights, VulkanSlabAllocator, VulkanStreamWorkspace,
    VulkanTcasFullBf16Weights, VulkanTcasPlaneAWeights,
};
use crate::backends::vulkan::command_graph::{
    enqueue_hip_captured_host_node, query_foreign_hip_device_ptr, query_hip_stream_capture_status,
    sync_foreign_hip_stream, try_enqueue_hip_eager_host_bridge, HipExtSemSubmitOutcome,
    VulkanCapturedHostNode, VulkanCommandGraph, VulkanCommandGraphRing, VulkanCommandGraphSlot,
    VulkanExternalSemaphore, VulkanHipSemaphoreRing, VulkanTimelineSemaphore,
    VulkanTimestampQueryPool, HIP_STREAM_CAPTURE_STATUS_ACTIVE,
};
use crate::backends::vulkan::device_caps::{
    query_mem_info, select_and_create_device_with_overrides, CoopMatShape, VulkanDeviceCaps,
    VulkanExecProfile, VulkanProfileOverrides, VulkanStorageProfile, VulkanTier,
};
use crate::backends::vulkan::loader::*;
use crate::backends::vulkan::pipeline_cache::{
    VulkanComputePipeline, VulkanPipelineCache, VulkanPipelineKey, VulkanSpecConstants,
};
use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
use crate::codec::{GpuDequantBuffersBf16, GpuDequantBuffersF32, GpuGemmBuffers};
use crate::common::dtypes::{
    LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F64, LSI4_DTYPE_I4_PACKED,
    LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
};
use crate::common::gpu_abi_layout::{
    compute_recip_u32, Lsi4Conv3dParams, Lsi4ConvTransposeParams,
};
use bytemuck::{Pod, Zeroable};
use std::any::Any;
use std::collections::HashMap;
use std::ffi::c_void;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

/// Canonical type alias mapping `VulkanLaunchTiming` to `GpuLaunchTiming`.
pub type VulkanLaunchTiming = GpuLaunchTiming;

/// Select Policy (A) integer activation slice tier (`0 = W8A8 1-limb INT8`, `1 = BFP16 2-limb`,
/// `2 = BFP24 3-limb`) and accumulator width (`false = StickyAccI64`, `true = StickySuperAccI128`
/// strictly for `FP32`).
///
/// Used by: Runtime tier dispatchers and re-exported by `crate::backends::vulkan`.
/// Calls: None.
#[inline]
pub fn select_vulkan_policy_a_tiers(
    native_dtype: u8,
    act_dtype: u8,
    out_dtype: u8,
    strict_bitwise: bool,
    has_nonzero_qzeros: bool,
    is_rotated: bool,
    input_scale_unit: bool,
) -> (u32, bool) {
    let use_fp32_u128 = native_dtype == LSI4_DTYPE_F32;
    let act_prec_tier = if !is_rotated
        && input_scale_unit
        && matches!(
            act_dtype,
            LSI4_DTYPE_I8 | LSI4_DTYPE_NVFP4 | LSI4_DTYPE_I4_PACKED | LSI4_DTYPE_U4_PACKED
        ) {
        0
    } else if act_dtype == LSI4_DTYPE_F16
        || act_dtype == LSI4_DTYPE_F32
        || native_dtype == LSI4_DTYPE_F32
        || out_dtype == LSI4_DTYPE_F32
        || strict_bitwise
        || has_nonzero_qzeros
    {
        2
    } else {
        1
    };
    (act_prec_tier, use_fp32_u128)
}

/// Descriptor for a single pre-swizzled `[16 x 64]` tile plane inside a batched Vulkan command pass.
#[derive(Clone, Copy, Debug)]
pub struct VulkanSwizzledPlaneDispatch {
    pub plane_byte_offset: u32,
    pub plane_byte_len: u32,
    pub elem_dtype: u8,
    pub is_h64: bool,
    pub outlier_dir_off: u32,
    pub outlier_dir_count: u32,
    pub outlier_strips_off: u32,
}

// ============================================================================
// Canonical Vulkan Grouped MoE Descriptor Layout (matches gpu_vulkan/common/moe_common.glsl)
// ============================================================================

pub const VK_MOE_PROJ_WORDS: usize = 32;
pub const VK_MOE_EXPERT_WORDS: usize = 96;

pub const VK_MOE_W_PLANES_LO: usize = 0;
pub const VK_MOE_W_MC_PLAN_LO: usize = 2;
pub const VK_MOE_W_TILE_DIR_LO: usize = 4;
pub const VK_MOE_W_SCALE_LO: usize = 6;
pub const VK_MOE_W_QZEROS_LO: usize = 8;
pub const VK_MOE_W_G_IDX_LO: usize = 10;
pub const VK_MOE_W_CSR_RO_LO: usize = 12;
pub const VK_MOE_W_CSR_CK_LO: usize = 14;
pub const VK_MOE_W_CSR_CV_LO: usize = 16;
pub const VK_MOE_W_BIAS_LO: usize = 18;
pub const VK_MOE_W_ROW_OFFSET: usize = 20;
pub const VK_MOE_W_M_TOTAL_ROWS: usize = 21;
pub const VK_MOE_W_K_COLS: usize = 22;
pub const VK_MOE_W_PS_SIG32: usize = 23;
pub const VK_MOE_W_PS_EXP_FLAGS: usize = 24;
pub const VK_MOE_W_S2_BITS: usize = 25;
pub const VK_MOE_W_DTYPES_PK: usize = 26;
pub const VK_MOE_W_SCALE_CFG: usize = 27;
pub const VK_MOE_W_GROUP_SIZE_PK: usize = 28;
pub const VK_MOE_W_SCALE_COLS: usize = 29;
pub const VK_MOE_W_PLANES_BYTES: usize = 30;
pub const VK_MOE_W_PROJ_FLAGS: usize = 31;

pub const VK_MOE_AUX_TILE_DIR: u32 = 1u32 << 0;
pub const VK_MOE_AUX_SCALE: u32 = 1u32 << 1;
pub const VK_MOE_AUX_QZEROS: u32 = 1u32 << 2;
pub const VK_MOE_AUX_G_IDX: u32 = 1u32 << 3;
pub const VK_MOE_AUX_CSR: u32 = 1u32 << 4;
pub const VK_MOE_AUX_BIAS: u32 = 1u32 << 5;
pub const VK_MOE_AUX_PASSTHROUGH: u32 = 1u32 << 6;
pub const VK_MOE_AUX_STRICT: u32 = 1u32 << 7;

pub const VK_MOE_PROJ_FLAG_ACTIVE: u32 = 1u32 << 0;
pub const VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU: u32 = 1u32 << 1;
pub const VK_MOE_PROJ_FLAG_IS_PASSTHROUGH: u32 = 1u32 << 2;
pub const VK_MOE_PROJ_FLAG_GPTQ_K_MAJOR: u32 = 1u32 << 3;

pub const VK_MOE_DTYPE_TORCH_STAGE_RNE: u32 = 1u32 << 8;
pub const VK_MOE_DTYPE_TORCH_N1: u32 = 1u32 << 10;

pub const VK_MOE_DOWN_INDEX_BY_TOK: u32 = 1u32 << 0;
pub const VK_MOE_DOWN_DIRECT_WRITE_Y: u32 = 1u32 << 1;
pub const VK_MOE_DOWN_HAS_DOWN_SCALE: u32 = 1u32 << 2;
pub const VK_MOE_DOWN_OUT_F32_DIRECT: u32 = 1u32 << 3;

/// Number of `u32` words (`52 * 4 = 208 B`) per `64`-column integer `BFP24` activation slice
/// record (`[b2[16], b1[16], b0[16], emax | (hb0<<8) | (inx<<9), pad3]`) for `subfmt 31`
/// (`TILE_SUBFMT_BF16_INT_PEEL`), matching `LSI4_PEEL_ACT_WORDS_PER_BLK64`.
pub const VK_BF16_PEEL_ACT_WORDS_PER_BLK64: usize = 52;

/// Maximum token chunk width (`n_chunk <= 16`) per cache-staged `subfmt 31` single-pass fused
/// Verify dispatch, keeping `x_slice_buf` resident inside L2 / Infinity Cache (`0` `acc_i64_buf`).
pub const VK_BF16_PEEL_MAX_N_CHUNK: u32 = 16;

/// Compute shader family for Vulkan grouped `MoE` Launch 2 (`gate + up + SwiGLU`) and Launch 3 (`down`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum VulkanMoeFamily {
    /// Fast IEEE-754 `BF16` unpack + `CoopMat` / `N=1` dot (`0` `u128`).
    Bf16Fast,
    /// Fast IEEE-754 `FP16` unpack + `CoopMat` / `N=1` dot (`0` `u128`).
    Fp16Fast,
    /// Pre-quantized integer (`INT8` / `FP8` / `NVFP4` / `GPTQ` / `AWQ`) in `StickyAccI64` (`0` `u128`).
    IntQuant,
    /// Strict bitwise exact dyadic `BF16`/`FP16` in `StickyAccI64` (`0` `u128`).
    StrictI64,
    /// Isolated `FP32` or sub-64 companion exact path in `StickySuperAccI128`.
    Fp32U128,
    /// General strict dyadic / `block64` / two-plane `ENC_SPLIT3_BF16` / `H_64` `FP32`/`FP64` path in `StickySuperAccI128`.
    StrictU128,
}

/// 32-word (`128 B`) per-projection descriptor matching `gpu_vulkan/common/moe_common.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VulkanMoeProjDesc {
    pub words: [u32; VK_MOE_PROJ_WORDS],
}

impl VulkanMoeProjDesc {
    /// Write a 64-bit BDA address (`Profile_Full`) or `(word_offset, 1)` slab ref (`Profile_Core13`).
    #[inline]
    pub fn set_ref(&mut self, base_word_idx: usize, lo: u32, hi: u32) {
        self.words[base_word_idx] = lo;
        self.words[base_word_idx + 1] = hi;
    }

    /// Write a 64-bit `VkDeviceAddress` into `(lo, hi)`.
    #[inline]
    pub fn set_bda(&mut self, base_word_idx: usize, addr: u64) {
        self.words[base_word_idx] = addr as u32;
        self.words[base_word_idx + 1] = (addr >> 32) as u32;
    }
}

/// 96-word (`384 B`) per-expert descriptor `[gate, up, down]` matching `gpu_vulkan/common/moe_common.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VulkanMoeExpertEntry {
    pub projs: [VulkanMoeProjDesc; 3],
}

/// Deduplicated packed SSBO slab builder for `Profile_Core13` (`use_bda == false`) MoE tables.
///
/// Packs host slices and GPU buffers/DMA-BUFs into one contiguous `u32`-aligned `VulkanDeviceBuffer`
/// while deduplicating identical `(source_key, byte_len)` buffers (`0` duplicate VRAM copies on
/// fused `3D` `gate_up_proj`) and performing GPU-to-GPU `vkCmdCopyBuffer` copies for `HipDevice`
/// DMA-BUFs (`0` bulk `Plane-A` D2H reads).
pub struct VulkanMoeSlabBuilder {
    total_words: u32,
    dedup: HashMap<(u64, usize), u32>,
    host_chunks: Vec<(u32, Vec<u8>)>,
    gpu_copies: Vec<(u32, VkBuffer, u64, u64)>,
}

impl VulkanMoeSlabBuilder {
    pub fn new() -> Self {
        // Reserve word 0 as a 16-byte zero guard so every valid word offset is >= 4.
        Self {
            total_words: 4,
            dedup: HashMap::new(),
            host_chunks: Vec::new(),
            gpu_copies: Vec::new(),
        }
    }

    /// Register a host byte slice into the slab (deduplicated by `dedup_key` when non-zero),
    /// returning `(word_offset, 1u32)` for valid data or `(0, 0)` when empty.
    pub fn push_host_bytes(&mut self, dedup_key: u64, bytes: &[u8]) -> (u32, u32) {
        if bytes.is_empty() {
            return (0, 0);
        }
        if dedup_key != 0 {
            if let Some(&off) = self.dedup.get(&(dedup_key, bytes.len())) {
                return (off, 1);
            }
        }
        // Align each chunk to 16 bytes (4 u32 words) for clean coalescing.
        let aligned_start = (self.total_words + 3) & !3;
        let words = bytes.len().div_ceil(4).max(1) as u32;
        let mut padded = vec![0u8; (words as usize) * 4];
        padded[..bytes.len()].copy_from_slice(bytes);
        self.host_chunks.push((aligned_start, padded));
        self.total_words = aligned_start + words;
        if dedup_key != 0 {
            self.dedup.insert((dedup_key, bytes.len()), aligned_start);
        }
        (aligned_start, 1)
    }

    /// Register a GPU-resident `VkBuffer` sub-range into the slab (copied on-device via
    /// `vkCmdCopyBuffer`, `0` D2H!), deduplicated by `(dedup_key, size_bytes)`.
    pub fn push_gpu_buffer(
        &mut self,
        dedup_key: u64,
        src_buf: VkBuffer,
        src_offset: u64,
        size_bytes: u64,
    ) -> (u32, u32) {
        if size_bytes == 0 || src_buf == VK_NULL_HANDLE {
            return (0, 0);
        }
        let key_len = size_bytes as usize;
        if dedup_key != 0 {
            if let Some(&off) = self.dedup.get(&(dedup_key, key_len)) {
                return (off, 1);
            }
        }
        let aligned_start = (self.total_words + 3) & !3;
        let words = (size_bytes as usize).div_ceil(4).max(1) as u32;
        self.gpu_copies
            .push((aligned_start, src_buf, src_offset, size_bytes));
        self.total_words = aligned_start + words;
        if dedup_key != 0 {
            self.dedup.insert((dedup_key, key_len), aligned_start);
        }
        (aligned_start, 1)
    }

    /// Materialize the packed `VulkanDeviceBuffer` on `vk` (uploading host chunks and executing
    /// GPU-to-GPU copies for DMA-BUF / device-resident chunks with `0` bulk D2H).
    pub fn finalize(self, vk: &VulkanBackend, label: &str) -> Result<VulkanDeviceBuffer, String> {
        let total_bytes = ((self.total_words as usize) * 4).max(16);
        if !self.host_chunks.is_empty() && self.gpu_copies.is_empty() {
            let mut host_staging = vec![0u8; total_bytes];
            for (word_off, bytes) in &self.host_chunks {
                let b_off = (*word_off as usize) * 4;
                host_staging[b_off..b_off + bytes.len()].copy_from_slice(bytes);
            }
            return vk.create_ro_bytes_padded(label, &host_staging);
        }
        let slab = vk.create_rw_zero_buf(label, total_bytes)?;
        if !self.host_chunks.is_empty() {
            let mut host_staging = vec![0u8; total_bytes];
            for (word_off, bytes) in &self.host_chunks {
                let b_off = (*word_off as usize) * 4;
                host_staging[b_off..b_off + bytes.len()].copy_from_slice(bytes);
            }
            let mut stage = vk.allocator.alloc_host_visible_buffer(total_bytes)?;
            stage.write_host_bytes(&host_staging)?;
            let mut graph = vk.transfer_graph.lock().unwrap();
            graph.begin(false)?;
            for (word_off, bytes) in &self.host_chunks {
                let b_off = (*word_off as u64) * 4;
                graph.cmd_copy_buffer(
                    stage.raw_buffer(),
                    slab.raw_buffer(),
                    b_off,
                    b_off,
                    bytes.len() as u64,
                );
            }
            for &(word_off, src_buf, src_off, sz) in &self.gpu_copies {
                let b_off = (word_off as u64) * 4;
                graph.cmd_copy_buffer(src_buf, slab.raw_buffer(), src_off, b_off, sz);
            }
            graph.cmd_barrier_transfer_to_compute();
            graph.end()?;
            let _ = vk.submit_graph_and_wait(&graph)?;
            drop(stage);
            return Ok(slab);
        }
        if !self.gpu_copies.is_empty() {
            let mut graph = vk.transfer_graph.lock().unwrap();
            graph.begin(false)?;
            for &(word_off, src_buf, src_off, sz) in &self.gpu_copies {
                let b_off = (word_off as u64) * 4;
                graph.cmd_copy_buffer(src_buf, slab.raw_buffer(), src_off, b_off, sz);
            }
            graph.cmd_barrier_transfer_to_compute();
            graph.end()?;
            let _ = vk.submit_graph_and_wait(&graph)?;
        }
        Ok(slab)
    }
}

impl Default for VulkanMoeSlabBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Clean-slate direct `libvulkan` Vulkan `1.3+` compute backend supporting cross-vendor GPUs
/// (AMD RADV/AMDVLK, NVIDIA, Intel Arc/Xe, Qualcomm Adreno, Arm Mali, Apple MoltenVK, lavapipe).
///
/// Exactness: Uses dynamic `libloading` FFI with zero compile-time Vulkan SDK link dependency,
/// slab-backed `256`-byte-aligned device allocations, persistent host-mapped `Plane-B`, DMA-BUF
/// zero-copy foreign buffer import, reusable `VkCommandBuffer` graphs, `VK_KHR_timeline_semaphore`,
/// and `VkQueryPool` hardware GPU timestamps.
///
/// Used by: `crate::runtime`, `crate::verification`, and `crate::gpu_vulkan`.
/// Calls: `VkInstanceTable`, `select_and_create_device`, `VulkanSlabAllocator`,
/// `VulkanPipelineCache`, `VulkanTimelineSemaphore`, `VulkanCommandGraph`.
pub struct VulkanBackend {
    instance: Arc<VkInstanceTable>,
    phys_device: VkPhysicalDevice,
    device: Arc<VkDeviceTable>,
    compute_queue: VkQueue,
    caps: VulkanDeviceCaps,
    profile: VulkanExecProfile,
    allocator: Arc<VulkanSlabAllocator>,
    pipeline_cache: Arc<VulkanPipelineCache>,
    timeline: Arc<VulkanTimelineSemaphore>,
    transfer_graph: Mutex<VulkanCommandGraph>,
    backbone_eager_graph: Mutex<Option<VulkanCommandGraph>>,
    hip_sem_ring: Mutex<VulkanHipSemaphoreRing>,
    queue_lock: Arc<Mutex<()>>,
    dummy_ro_buf: VulkanDeviceBuffer,
    bf16_peel_slice_scratch: Mutex<(Option<(usize, VulkanDeviceBuffer)>, Vec<VulkanDeviceBuffer>)>,
    dmabuf_cache: Arc<VulkanForeignBufferCache>,
    queue_submits: Arc<AtomicU64>,
    dmabuf_d2h_bytes: Arc<AtomicU64>,
    /// Cumulative Vulkan matrix-core / linear / funnel / MoE / conv compute shader dispatches.
    pub telemetry_matrix_core_launches: AtomicU64,
    /// Cumulative Vulkan activation-slicer / `H_64` quantization dispatches.
    pub telemetry_h64_act_quant_launches: AtomicU64,
    /// Cumulative Vulkan stream activation-cache hits.
    pub telemetry_act_cache_hits: AtomicU64,
    /// Cumulative Vulkan `O(1)` embedding gather dispatches.
    pub telemetry_embed_gpu_launches: AtomicU64,
    /// Baseline `timeline.host_wait_count()` snapshot captured at `reset_telemetry()`.
    telemetry_stream_sync_base: AtomicU64,
    /// Pre-bound device-resident Vulkan `MoE` / `Conv` plan cache (`Lsi4MoeExpertsPlan`,
    /// `Lsi4MoeGroupedPlan`, `Lsi4ConvPlan`) keyed by descriptor/pointer hashes (mirrors `HipBackend::moe_plan_cache`).
    pub moe_plan_cache: Mutex<HashMap<u128, Arc<dyn Any + Send + Sync>>>,
}

unsafe impl Send for VulkanBackend {}
unsafe impl Sync for VulkanBackend {}

impl VulkanBackend {
    /// Dynamically load `libvulkan`, probe the highest-scoring Vulkan `1.3+` compute device,
    /// construct its immutable `VulkanExecProfile`, and initialize slab allocator, pipeline cache,
    /// timeline semaphore, and reusable command buffer infrastructure.
    ///
    /// Returns a graceful `Err` when no Vulkan `1.3+` loader or compatible ICD is available.
    pub fn new() -> Result<Self, String> {
        let overrides = VulkanProfileOverrides::from_env()?;
        Self::new_with_overrides(overrides)
    }

    /// Initialize `VulkanBackend` with explicit `VulkanProfileOverrides` (used by cross-profile
    /// and cross-subgroup parity verification suites).
    pub fn new_with_overrides(overrides: VulkanProfileOverrides) -> Result<Self, String> {
        let instance = VkInstanceTable::create()?;
        let (phys_device, device, compute_queue, caps, profile) =
            select_and_create_device_with_overrides(&instance, overrides)?;
        let allocator = VulkanSlabAllocator::new(
            Arc::clone(&device),
            caps.clone(),
            profile.use_bda,
            0,
        );
        let pipeline_cache = VulkanPipelineCache::new(
            Arc::clone(&device),
            caps.clone(),
            profile.clone(),
            None,
        )?;
        let timeline = VulkanTimelineSemaphore::new(Arc::clone(&device), 0)?;
        let transfer_graph = VulkanCommandGraph::new(
            Arc::clone(&device),
            caps.compute_queue_family_index,
            !profile.use_push_descriptors,
        )?;
        let hip_sem_ring =
            VulkanHipSemaphoreRing::new(Arc::clone(&device), Arc::clone(&timeline), 16);
        let mut dummy_staging = allocator.alloc_host_visible_buffer(16)?;
        dummy_staging.write_host_bytes(&[0u8; 16])?;

        Ok(Self {
            instance,
            phys_device,
            device,
            compute_queue,
            caps,
            profile,
            allocator,
            pipeline_cache,
            timeline,
            transfer_graph: Mutex::new(transfer_graph),
            backbone_eager_graph: Mutex::new(None),
            hip_sem_ring: Mutex::new(hip_sem_ring),
            queue_lock: Arc::new(Mutex::new(())),
            dummy_ro_buf: dummy_staging,
            bf16_peel_slice_scratch: Mutex::new((None, Vec::new())),
            dmabuf_cache: Arc::new(VulkanForeignBufferCache::new()),
            queue_submits: Arc::new(AtomicU64::new(0)),
            dmabuf_d2h_bytes: Arc::new(AtomicU64::new(0)),
            telemetry_matrix_core_launches: AtomicU64::new(0),
            telemetry_h64_act_quant_launches: AtomicU64::new(0),
            telemetry_act_cache_hits: AtomicU64::new(0),
            telemetry_embed_gpu_launches: AtomicU64::new(0),
            telemetry_stream_sync_base: AtomicU64::new(0),
            moe_plan_cache: Mutex::new(HashMap::new()),
        })
    }

    /// Query live `(free_bytes, total_bytes)` on the active Vulkan device's primary `DEVICE_LOCAL` heap.
    ///
    /// Used by: `crate::runtime::pointer_and_aux::detect_vram_max_bytes`.
    /// Calls: `device_caps::query_mem_info`.
    pub fn mem_info(&self) -> Result<(usize, usize), String> {
        query_mem_info(&self.instance, self.phys_device, &self.caps)
    }

    /// Access the probed `VulkanDeviceCaps`.
    #[inline]
    pub fn caps(&self) -> &VulkanDeviceCaps {
        &self.caps
    }

    /// Access the active immutable `VulkanExecProfile`.
    #[inline]
    pub fn profile(&self) -> &VulkanExecProfile {
        &self.profile
    }

    /// Return a concise one-line human-readable summary of the active device and execution profile.
    pub fn profile_summary(&self) -> String {
        self.profile.summary_string(&self.caps)
    }

    /// Access the shared `VkDeviceTable`.
    #[inline]
    pub fn device_table(&self) -> &Arc<VkDeviceTable> {
        &self.device
    }

    /// Return the active compute `VkQueue`.
    #[inline]
    pub fn compute_queue(&self) -> VkQueue {
        self.compute_queue
    }

    /// Access the bounded `VulkanSlabAllocator`.
    #[inline]
    pub fn allocator(&self) -> &Arc<VulkanSlabAllocator> {
        &self.allocator
    }

    /// Access the persistent `VulkanPipelineCache`.
    #[inline]
    pub fn pipeline_cache(&self) -> &Arc<VulkanPipelineCache> {
        &self.pipeline_cache
    }

    /// Access the backend's monotonic `VulkanTimelineSemaphore`.
    #[inline]
    pub fn timeline(&self) -> &Arc<VulkanTimelineSemaphore> {
        &self.timeline
    }

    /// Borrow the cached 16-byte zeroed dummy read-only storage buffer for optional bindings.
    #[inline]
    pub fn dummy_ro_buffer(&self) -> &VulkanDeviceBuffer {
        &self.dummy_ro_buf
    }

    /// Return cumulative `VkBuffer` allocations made through this backend's slab allocator.
    #[inline]
    pub fn storage_buffer_alloc_count(&self) -> u64 {
        self.allocator.storage_buffer_alloc_count()
    }

    /// Return cumulative `vkQueueSubmit2` submissions issued by this backend.
    #[inline]
    pub fn queue_submit_count(&self) -> u64 {
        self.queue_submits.load(Ordering::Relaxed)
    }

    /// Return cumulative host blocking `vkWaitSemaphores` calls issued on this backend's timeline.
    #[inline]
    pub fn host_wait_count(&self) -> u64 {
        self.timeline.host_wait_count()
    }

    /// Return cumulative bytes downloaded from imported DMA-BUF device memory to host staging
    /// (`read_dmabuf_slice`), used to certify zero bulk `Plane-A` D2H downloads during `ExactFunnel`
    /// load-time plan binding (`Core Rule 1` / `Re-plan if #3`).
    #[inline]
    pub fn dmabuf_d2h_bytes(&self) -> u64 {
        self.dmabuf_d2h_bytes.load(Ordering::Relaxed)
    }

    /// Reset the cumulative `dmabuf_d2h_bytes` telemetry counter.
    #[inline]
    pub fn reset_dmabuf_d2h_bytes(&self) {
        self.dmabuf_d2h_bytes.store(0, Ordering::Relaxed);
    }

    /// Zero all atomic Vulkan compute-launch and stream-synchronization telemetry counters.
    ///
    /// Used by: `crate::runtime::Lsi4Runtime::reset_telemetry`.
    /// Calls: `VulkanTimelineSemaphore::host_wait_count`.
    #[inline]
    pub fn reset_telemetry(&self) {
        self.telemetry_matrix_core_launches
            .store(0, Ordering::Relaxed);
        self.telemetry_h64_act_quant_launches
            .store(0, Ordering::Relaxed);
        self.telemetry_act_cache_hits.store(0, Ordering::Relaxed);
        self.telemetry_embed_gpu_launches
            .store(0, Ordering::Relaxed);
        self.telemetry_stream_sync_base
            .store(self.timeline.host_wait_count(), Ordering::Relaxed);
        self.dmabuf_d2h_bytes.store(0, Ordering::Relaxed);
    }

    /// Return caller-thread host blocking `vkWaitSemaphores` calls issued since initialization
    /// or `Self::reset_telemetry`.
    ///
    /// Used by: `crate::runtime::Lsi4Runtime::get_telemetry`.
    /// Calls: `VulkanTimelineSemaphore::host_wait_count`.
    #[inline]
    pub fn telemetry_stream_sync_calls(&self) -> u64 {
        self.timeline
            .host_wait_count()
            .saturating_sub(self.telemetry_stream_sync_base.load(Ordering::Relaxed))
    }

    /// Copy a small metadata slice `[rel_off .. rel_off + dst.len())` from an imported foreign
    /// `VulkanImportedDmabuf` (`PtrLocation::HipDevice`) into host slice `dst` via a tiny
    /// host-visible staging buffer (`0` bulk `Plane-A` download), accounting bytes in `dmabuf_d2h_bytes`.
    pub fn read_dmabuf_slice(
        &self,
        dma: &VulkanImportedDmabuf,
        rel_off: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let end = rel_off
            .checked_add(dst.len())
            .ok_or_else(|| "read_dmabuf_slice offset overflow".to_string())?;
        if end > dma.byte_len() {
            return Err(format!(
                "read_dmabuf_slice out of bounds: {}..{} > {} B",
                rel_off,
                end,
                dma.byte_len()
            ));
        }
        let staging = self.allocator.alloc_host_visible_buffer(dst.len())?;
        self.copy_buffer_sync(
            dma.raw_buffer(),
            staging.raw_buffer(),
            dma.byte_offset() + (rel_off as u64),
            0,
            dst.len() as u64,
        )?;
        let mapped = staging
            .as_mapped_slice()
            .ok_or_else(|| "read_dmabuf_slice staging buffer unexpectedly unmapped".to_string())?;
        dst.copy_from_slice(&mapped[..dst.len()]);
        self.dmabuf_d2h_bytes
            .fetch_add(dst.len() as u64, Ordering::Relaxed);
        Ok(())
    }

    /// Copy host bytes `src` into `[rel_off .. rel_off + src.len())` of an imported foreign
    /// `VulkanImportedDmabuf` (`PtrLocation::HipDevice`) via a host-visible staging buffer.
    pub fn write_dmabuf_slice(
        &self,
        dma: &VulkanImportedDmabuf,
        rel_off: usize,
        src: &[u8],
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        let end = rel_off
            .checked_add(src.len())
            .ok_or_else(|| "write_dmabuf_slice offset overflow".to_string())?;
        if end > dma.byte_len() {
            return Err(format!(
                "write_dmabuf_slice out of bounds: {}..{} > {} B",
                rel_off,
                end,
                dma.byte_len()
            ));
        }
        let mut staging = self.allocator.alloc_host_visible_buffer(src.len())?;
        staging.write_host_bytes(src)?;
        self.copy_buffer_sync(
            staging.raw_buffer(),
            dma.raw_buffer(),
            0,
            dma.byte_offset() + (rel_off as u64),
            src.len() as u64,
        )?;
        Ok(())
    }

    /// Read `byte_len` bytes from a foreign `PtrLocation::HipDevice` pointer into an owned host
    /// `Vec<u8>` via zero-copy DMA-BUF import + staging readback (`0` link-time ROCm dependency).
    ///
    /// Synchronizes `hip_stream` (when non-null and not capturing) via lazily loaded
    /// `hipStreamSynchronize` before reading so preceding HIP GPU writes are visible.
    pub fn read_hip_device_bytes(
        &self,
        hip_ptr: *const c_void,
        byte_len: usize,
        hip_stream: *mut c_void,
    ) -> Result<Vec<u8>, String> {
        if byte_len == 0 {
            return Ok(Vec::new());
        }
        if hip_ptr.is_null() {
            return Err("read_hip_device_bytes: null pointer".to_string());
        }
        sync_foreign_hip_stream(hip_stream)?;
        let dma = self.import_hip_device_ptr(hip_ptr, byte_len)?;
        let mut out = vec![0u8; byte_len];
        self.read_dmabuf_slice(&dma, 0, &mut out)?;
        Ok(out)
    }

    /// Write host bytes `src` into a foreign `PtrLocation::HipDevice` pointer via zero-copy
    /// DMA-BUF import + staging upload (`0` link-time ROCm dependency).
    ///
    /// Synchronizes `hip_stream` (when non-null and not capturing) via lazily loaded
    /// `hipStreamSynchronize` before writing so preceding HIP GPU accesses finish first.
    pub fn write_hip_device_bytes(
        &self,
        hip_ptr: *mut c_void,
        src: &[u8],
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        if hip_ptr.is_null() {
            return Err("write_hip_device_bytes: null pointer".to_string());
        }
        sync_foreign_hip_stream(hip_stream)?;
        let dma = self.import_hip_device_ptr(hip_ptr as *const c_void, src.len())?;
        self.write_dmabuf_slice(&dma, 0, src)
    }

    /// Probe whether `ptr` is a foreign HIP device or unified/managed GPU pointer via lazily
    /// loaded `hipPointerGetAttributes` (cleanly returns `false` when ROCm is absent).
    #[inline]
    pub fn is_foreign_hip_device_ptr(&self, ptr: *const c_void) -> bool {
        query_foreign_hip_device_ptr(ptr)
    }

    /// Whether Phase V.2–V.5 compiled SPIR-V linear compute shaders are available on disk for this backend.
    #[inline]
    pub fn has_v03_linear_shaders(&self) -> bool {
        VulkanPipelineCache::resolve_vulkan_bin_dir().is_ok()
    }

    /// Whether Phase V.5 compiled SPIR-V `MoE` and `Conv1d`/`2d`/`3d` shaders are available on disk.
    #[inline]
    pub fn has_moe_and_conv_shaders(&self) -> bool {
        let Ok(bin_dir) = VulkanPipelineCache::resolve_vulkan_bin_dir() else {
            return false;
        };
        let suf = if self.profile.use_bda { "full" } else { "core13" };
        bin_dir
            .join(format!("conv3d_im2col_b16_{}.spv", suf))
            .is_file()
            && bin_dir
                .join(format!("moe_bucket_routes_{}.spv", suf))
                .is_file()
            && bin_dir
                .join(format!("moe_combine_rne_{}.spv", suf))
                .is_file()
    }

    /// Allocate a new reusable `VulkanCommandGraph` on this backend's compute queue family.
    pub fn create_reusable_graph(&self) -> Result<VulkanCommandGraph, String> {
        VulkanCommandGraph::new(
            Arc::clone(&self.device),
            self.caps.compute_queue_family_index,
            !self.profile.use_push_descriptors,
        )
    }

    /// Allocate a lazily growing `VulkanCommandGraphRing` (up to `max_slots` in-flight command
    /// buffers) on this backend's compute queue family for zero-host-wait pipelined execution.
    pub fn create_command_graph_ring(&self, max_slots: usize) -> Result<VulkanCommandGraphRing, String> {
        VulkanCommandGraphRing::new(
            Arc::clone(&self.device),
            Arc::clone(&self.timeline),
            self.caps.compute_queue_family_index,
            !self.profile.use_push_descriptors,
            max_slots,
        )
    }

    /// Return whether `hip_stream` is currently actively capturing a HIP/CUDA graph (`status == 1`).
    #[inline]
    pub fn hip_stream_is_capturing(&self, hip_stream: *mut c_void) -> bool {
        query_hip_stream_capture_status(hip_stream) == Some(HIP_STREAM_CAPTURE_STATUS_ACTIVE)
    }

    /// Submit a recorded `VulkanCommandGraphSlot` synchronized with an async HIP/ROCm `hipStream_t`
    /// using the Two-Tier Cross-API Stream Bridge (`0` caller-thread host waits):
    /// - Tier 1: `hipImportExternalSemaphore` (`OPAQUE_FD`) where supported by the driver (one-time
    ///   atomic probe transitions once on `hipErrorNotSupported = 801` with `0` repeated allocations).
    /// - Tier 2: `hipLaunchHostFunc` stream-ordered callback executing `vkQueueSubmit2` +
    ///   `wait_internal` on ROCm's stream worker thread (`0` caller-thread waits).
    /// - Fallback: `submit_graph_and_wait` only if neither `hipImportExternalSemaphore` nor
    ///   `hipLaunchHostFunc` can be resolved.
    pub fn submit_slot_with_hip_stream(
        &self,
        slot: &mut VulkanCommandGraphSlot,
        pending: &Arc<(Mutex<usize>, Condvar)>,
        retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        // Tier 1: GPU-to-GPU external semaphore ring where supported by driver/OS.
        if self.caps.external_semaphore_fd {
            let mut ring = self.hip_sem_ring.lock().unwrap();
            if !ring.is_probed_unsupported() {
                let _qguard = self.queue_lock.lock().unwrap();
                match ring.try_submit_synced_with_hip_stream(
                    self.compute_queue,
                    &slot.graph,
                    hip_stream,
                )? {
                    HipExtSemSubmitOutcome::Submitted(val) => {
                        self.queue_submits.fetch_add(1, Ordering::Relaxed);
                        slot.mark_submitted(val, retained_dmabufs);
                        return Ok(());
                    }
                    HipExtSemSubmitOutcome::Unsupported => {}
                }
            }
        }

        // Tier 2: Stream-ordered `hipLaunchHostFunc` async bridge (`0` caller-thread waits).
        if try_enqueue_hip_eager_host_bridge(
            Arc::clone(&self.device),
            self.compute_queue,
            Arc::clone(&self.queue_lock),
            Arc::clone(&self.timeline),
            Arc::clone(&self.queue_submits),
            slot,
            pending,
            retained_dmabufs,
            hip_stream,
        )? {
            return Ok(());
        }

        // Last-resort synchronous fallback only if `hipLaunchHostFunc` itself is absent.
        let val = self.submit_graph_and_wait(&slot.graph)?;
        slot.mark_submitted(val, Vec::new());
        Ok(())
    }

    /// Capture a reusable `VulkanCommandGraph` (`graph.begin(true)`) into an active HIP/CUDA graph
    /// capture via `hipLaunchHostFunc`, returning the `Arc<VulkanCapturedHostNode>` owner that
    /// replays `vkQueueSubmit2` + `wait_internal` on every `hipGraphLaunch` without re-recording.
    pub fn enqueue_captured_graph_on_hip_stream(
        &self,
        graph: VulkanCommandGraph,
        retained_dmabufs: Vec<Arc<VulkanImportedDmabuf>>,
        hip_stream: *mut c_void,
    ) -> Result<Arc<VulkanCapturedHostNode>, String> {
        enqueue_hip_captured_host_node(
            Arc::clone(&self.device),
            self.compute_queue,
            Arc::clone(&self.queue_lock),
            Arc::clone(&self.timeline),
            Arc::clone(&self.queue_submits),
            graph,
            retained_dmabufs,
            hip_stream,
        )
    }

    /// Allocate a calibrated `VulkanTimestampQueryPool` holding `query_count` 64-bit slots.
    pub fn create_timestamp_pool(&self, query_count: u32) -> Result<VulkanTimestampQueryPool, String> {
        VulkanTimestampQueryPool::new(
            Arc::clone(&self.device),
            query_count,
            self.caps.timestamp_period_ns,
        )
    }

    /// Allocate an exportable/importable `VK_KHR_external_semaphore_fd` binary semaphore.
    pub fn create_external_semaphore(&self, handle_type: VkFlags) -> Result<VulkanExternalSemaphore, String> {
        if !self.caps.external_semaphore_fd {
            return Err("VK_KHR_external_semaphore_fd not supported on this device".to_string());
        }
        VulkanExternalSemaphore::new(Arc::clone(&self.device), handle_type)
    }

    /// Submit a recorded `VulkanCommandGraph` asynchronously on the compute queue using the
    /// monotonic timeline semaphore, returning the target timeline counter value.
    pub fn submit_graph_timeline(
        &self,
        graph: &VulkanCommandGraph,
        wait_value: Option<u64>,
    ) -> Result<u64, String> {
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, wait_value)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        Ok(val)
    }

    /// Submit a recorded `VulkanCommandGraph` asynchronously with optional GPU-to-GPU
    /// `VulkanExternalSemaphore` wait/signal dependencies alongside the monotonic timeline counter
    /// (`0` host blocking syncs for foreign `PtrLocation::HipDevice` DMA-BUF interop).
    pub fn submit_graph_timeline_with_ext(
        &self,
        graph: &VulkanCommandGraph,
        wait_value: Option<u64>,
        ext_wait: Option<&VulkanExternalSemaphore>,
        ext_signal: Option<&VulkanExternalSemaphore>,
    ) -> Result<u64, String> {
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline_with_ext_semaphores(
            self.compute_queue,
            &self.timeline,
            wait_value,
            ext_wait,
            ext_signal,
        )?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        Ok(val)
    }

    /// Submit a recorded `VulkanCommandGraph` and block until its signaled timeline counter completes.
    pub fn submit_graph_and_wait(&self, graph: &VulkanCommandGraph) -> Result<u64, String> {
        let val = self.submit_graph_timeline(graph, None)?;
        self.timeline.wait(val, u64::MAX)?;
        Ok(val)
    }

    /// Create a persistent host-mapped `VulkanMappedHostBuffer` for `LPB7` `Plane-B` (`0` VRAM cost).
    pub fn create_mapped_host_buffer(&self, data: &[u8]) -> Result<VulkanMappedHostBuffer, String> {
        VulkanMappedHostBuffer::from_slice(&self.allocator, data)
    }

    /// Import a foreign `PtrLocation::HipDevice` buffer zero-copy via HSA DMA-BUF export and cache it.
    pub fn import_hip_device_ptr(
        &self,
        hip_ptr: *const c_void,
        byte_len: usize,
    ) -> Result<Arc<VulkanImportedDmabuf>, String> {
        self.dmabuf_cache
            .get_or_import_hip_ptr(&self.allocator, hip_ptr, byte_len)
    }

    /// Always import a fresh zero-copy DMA-BUF view over a persistent weight `PtrLocation::HipDevice`
    /// buffer without reading or inserting into `dmabuf_cache` (`0` stale-pointer aliasing across
    /// sequential model loads).
    pub fn import_hip_device_ptr_fresh(
        &self,
        hip_ptr: *const c_void,
        byte_len: usize,
    ) -> Result<Arc<VulkanImportedDmabuf>, String> {
        self.dmabuf_cache
            .import_hip_ptr_fresh(&self.allocator, hip_ptr, byte_len)
    }

    /// Shared handle to `dmabuf_cache` so persistent Vulkan plans clear transient activation/output
    /// DMA-BUF cache entries on drop (after waiting on in-flight command buffers).
    pub fn dmabuf_cache_arc(&self) -> Arc<VulkanForeignBufferCache> {
        Arc::clone(&self.dmabuf_cache)
    }

    /// Clear cached zero-copy DMA-BUF foreign buffer imports.
    pub fn clear_dmabuf_cache(&self) {
        self.dmabuf_cache.clear();
    }

    /// Compile or retrieve a cached compute pipeline from validated SPIR-V `u32` words.
    pub fn compile_pipeline_words(
        &self,
        shader_id: &str,
        entry_point: &str,
        spv_words: &[u32],
        storage_binding_count: u32,
        push_constant_bytes: u32,
        bind_spec_constants: bool,
        pin_subgroup_size: Option<u32>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let key = VulkanPipelineKey {
            shader_id: shader_id.to_string(),
            entry_point: entry_point.to_string(),
            spec: VulkanSpecConstants::from_profile(&self.profile),
            storage_binding_count,
            push_constant_bytes,
            bind_spec_constants,
            pin_subgroup_size,
        };
        self.pipeline_cache.get_or_create_pipeline_words(key, spv_words)
    }

    /// Allocate a `DEVICE_LOCAL` buffer (`4`-byte padded, `256`-byte aligned) and upload `bytes`.
    pub fn create_ro_bytes_padded(
        &self,
        _label: &str,
        bytes: &[u8],
    ) -> Result<VulkanDeviceBuffer, String> {
        let mut staging = self.allocator.alloc_host_visible_buffer(bytes.len())?;
        staging.write_host_bytes(bytes)?;
        if self.caps.memory_types.device_local_is_host_visible {
            // Unified memory / full ReBAR: host-coherent buffer already resides in unified RAM.
            let dev_buf = self.allocator.alloc_device_buffer(bytes.len())?;
            if let Some(dst) = dev_buf.as_mapped_slice() {
                let _ = dst;
            }
            self.copy_buffer_sync(
                staging.raw_buffer(),
                dev_buf.raw_buffer(),
                0,
                0,
                staging.padded_bytes() as u64,
            )?;
            return Ok(dev_buf);
        }
        let dev_buf = self.allocator.alloc_device_buffer(bytes.len())?;
        self.copy_buffer_sync(
            staging.raw_buffer(),
            dev_buf.raw_buffer(),
            0,
            0,
            staging.padded_bytes() as u64,
        )?;
        Ok(dev_buf)
    }

    /// Allocate a zero-initialized `DEVICE_LOCAL` read-write storage buffer of `byte_len` bytes.
    pub fn create_rw_zero_buf(
        &self,
        _label: &str,
        byte_len: usize,
    ) -> Result<VulkanDeviceBuffer, String> {
        let dev_buf = self.allocator.alloc_device_buffer(byte_len)?;
        let copy_len = dev_buf.padded_bytes() as u64;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_fill_buffer(dev_buf.raw_buffer(), 0, copy_len, 0);
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(dev_buf)
    }

    /// Allocate an uninitialized `DEVICE_LOCAL` read-write scratch storage buffer of `byte_len`
    /// bytes (`0` `vkCmdFillBuffer`, `0` host timeline waits) for scratch buffers that are fully
    /// overwritten by compute shaders before any read.
    pub fn create_rw_uninit_buf(
        &self,
        _label: &str,
        byte_len: usize,
    ) -> Result<VulkanDeviceBuffer, String> {
        self.allocator.alloc_device_buffer(byte_len.max(16))
    }

    /// Allocate a `HOST_VISIBLE | HOST_COHERENT` read-only storage buffer populated directly from
    /// host `bytes` (`0` GPU staging copy, `0` host timeline waits) for small dynamic index tables.
    pub fn create_host_visible_ro_bytes_padded(
        &self,
        _label: &str,
        bytes: &[u8],
    ) -> Result<VulkanDeviceBuffer, String> {
        let mut buf = self.allocator.alloc_host_visible_buffer(bytes.len().max(16))?;
        if !bytes.is_empty() {
            buf.write_host_bytes(bytes)?;
        }
        Ok(buf)
    }

    /// Execute a synchronous device-to-device or staging-to-device buffer copy via timeline semaphore.
    pub fn copy_buffer_sync(
        &self,
        src: VkBuffer,
        dst: VkBuffer,
        src_offset: u64,
        dst_offset: u64,
        size: u64,
    ) -> Result<(), String> {
        if size == 0 {
            return Ok(());
        }
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_copy_buffer(src, dst, src_offset, dst_offset, size);
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(())
    }

    /// Copy bytes from a `VulkanDeviceBuffer` back into host slice `dst`.
    pub fn readback_into<T: Pod>(
        &self,
        src: &VulkanDeviceBuffer,
        dst: &mut [T],
    ) -> Result<(), String> {
        let dst_bytes: &mut [u8] = bytemuck::cast_slice_mut(dst);
        if dst_bytes.is_empty() {
            return Ok(());
        }
        if dst_bytes.len() > src.padded_bytes() {
            return Err(format!(
                "Vulkan readback overflow: dst={} B > src={} B",
                dst_bytes.len(),
                src.padded_bytes()
            ));
        }
        if let Some(mapped) = src.as_mapped_slice() {
            dst_bytes.copy_from_slice(&mapped[..dst_bytes.len()]);
            return Ok(());
        }
        let staging = self.allocator.alloc_host_visible_buffer(dst_bytes.len())?;
        self.copy_buffer_sync(
            src.raw_buffer(),
            staging.raw_buffer(),
            0,
            0,
            dst_bytes.len() as u64,
        )?;
        let mapped = staging
            .as_mapped_slice()
            .ok_or_else(|| "readback staging buffer unexpectedly unmapped".to_string())?;
        dst_bytes.copy_from_slice(&mapped[..dst_bytes.len()]);
        Ok(())
    }

    // =========================================================================
    // Persistent Weight Upload Helpers (Real Vulkan VRAM Transfers)
    // =========================================================================

    pub fn upload_nvfp4_weights(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_s2: f32,
        m: usize,
        k: usize,
    ) -> Result<VulkanNvfp4Weights, String> {
        validate_nvfp4_upload_dims(w_nvfp4_u32, w_scale_e4m3_pk, m, k)?;
        let t0 = Instant::now();
        let b_w = self.create_ro_bytes_padded("vk_nvfp4_w", bytemuck::cast_slice(w_nvfp4_u32))?;
        let b_s = self.create_ro_bytes_padded("vk_nvfp4_s", bytemuck::cast_slice(w_scale_e4m3_pk))?;
        let h2d_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_bytes = b_w.byte_len() + b_s.byte_len();
        Ok(VulkanNvfp4Weights {
            b_w,
            b_s,
            tensor_scale_s2,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms,
        })
    }

    pub fn upload_funnel_plane_a_weights(
        &self,
        w_qhi8_u32: &[u32],
        w_emax_pk: &[u32],
        m: usize,
        k: usize,
    ) -> Result<VulkanTcasPlaneAWeights, String> {
        validate_tcas_plane_a_upload_dims(w_qhi8_u32, w_emax_pk, m, k)?;
        let t0 = Instant::now();
        let b_qhi8 = self.create_ro_bytes_padded("vk_pa_qhi8", bytemuck::cast_slice(w_qhi8_u32))?;
        let b_emax = self.create_ro_bytes_padded("vk_pa_emax", bytemuck::cast_slice(w_emax_pk))?;
        let h2d_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_bytes = b_qhi8.byte_len() + b_emax.byte_len();
        Ok(VulkanTcasPlaneAWeights {
            b_qhi8,
            b_emax,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_full_bf16_weights(
        &self,
        w_qhi8_u32: &[u32],
        w_ulo4_u32: &[u32],
        w_emax_pk: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        k: usize,
    ) -> Result<VulkanTcasFullBf16Weights, String> {
        validate_tcas_full_bf16_upload_dims(
            w_qhi8_u32,
            w_ulo4_u32,
            w_emax_pk,
            row_tail_offsets,
            tail_k_indices,
            tail_sm8_meta,
            row_esc_offsets,
            esc_k_indices,
            esc_raw_hi16,
            m,
            k,
        )?;
        let t0 = Instant::now();
        let b_qhi8 =
            self.create_ro_bytes_padded("vk_full_qhi8", bytemuck::cast_slice(w_qhi8_u32))?;
        let b_ulo4 =
            self.create_ro_bytes_padded("vk_full_ulo4", bytemuck::cast_slice(w_ulo4_u32))?;
        let b_emax =
            self.create_ro_bytes_padded("vk_full_emax", bytemuck::cast_slice(w_emax_pk))?;

        let mut sparse_meta: Vec<u32> = Vec::with_capacity(
            row_tail_offsets.len()
                + tail_k_indices.len()
                + tail_sm8_meta.len()
                + row_esc_offsets.len()
                + esc_k_indices.len()
                + esc_raw_hi16.len()
                + 1,
        );
        sparse_meta.extend_from_slice(row_tail_offsets);
        let tail_k_base = sparse_meta.len() as u32;
        sparse_meta.extend_from_slice(tail_k_indices);
        let tail_sm8_base = sparse_meta.len() as u32;
        sparse_meta.extend_from_slice(tail_sm8_meta);
        let row_esc_base = sparse_meta.len() as u32;
        sparse_meta.extend_from_slice(row_esc_offsets);
        let esc_k_base = sparse_meta.len() as u32;
        sparse_meta.extend_from_slice(esc_k_indices);
        let esc_raw_base = sparse_meta.len() as u32;
        sparse_meta.extend_from_slice(esc_raw_hi16);
        if sparse_meta.is_empty() {
            sparse_meta.push(0);
        }
        let b_sparse_meta =
            self.create_ro_bytes_padded("vk_full_csr", bytemuck::cast_slice(&sparse_meta))?;
        let h2d_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_bytes =
            b_qhi8.byte_len() + b_ulo4.byte_len() + b_emax.byte_len() + b_sparse_meta.byte_len();
        Ok(VulkanTcasFullBf16Weights {
            b_qhi8,
            b_ulo4,
            b_emax,
            b_sparse_meta,
            tail_k_base,
            tail_sm8_base,
            row_esc_base,
            esc_k_base,
            esc_raw_base,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms,
        })
    }

    pub fn upload_native_bf16_weights(
        &self,
        w_bf16_pairs: &[u32],
        m: usize,
        k: usize,
    ) -> Result<VulkanNativeBf16Weights, String> {
        validate_native_bf16_upload_dims(w_bf16_pairs, m, k)?;
        let t0 = Instant::now();
        let b_pairs =
            self.create_ro_bytes_padded("vk_nat_bf16", bytemuck::cast_slice(w_bf16_pairs))?;
        let h2d_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_bytes = b_pairs.byte_len();
        Ok(VulkanNativeBf16Weights {
            b_pairs,
            m: m as u32,
            k: k as u32,
            vram_bytes,
            h2d_ms,
        })
    }

    // =========================================================================
    // Phase V.2–V.5 Compute Shader Dispatch Hooks (Clean Host ABI)
    // =========================================================================

    /// Convert a `VulkanDeviceBuffer` into a `(VkBuffer, offset, range)` descriptor tuple.
    #[inline]
    pub fn buf_binding(buf: &VulkanDeviceBuffer) -> (VkBuffer, u64, u64) {
        (buf.raw_buffer(), 0, buf.padded_bytes() as u64)
    }

    /// Convert a zero-copy `VulkanImportedDmabuf` into a `(VkBuffer, offset, range)` descriptor tuple.
    #[inline]
    pub fn dmabuf_binding(buf: &VulkanImportedDmabuf) -> (VkBuffer, u64, u64) {
        (buf.raw_buffer(), buf.byte_offset(), buf.byte_len() as u64)
    }

    /// Convert a persistent host-mapped `VulkanMappedHostBuffer` (`LPB7` `Plane-B`, `0` VRAM) into
    /// a `(VkBuffer, offset, range)` descriptor tuple.
    #[inline]
    pub fn mapped_host_binding(buf: &VulkanMappedHostBuffer) -> (VkBuffer, u64, u64) {
        (buf.raw_buffer(), 0, buf.padded_bytes() as u64)
    }

    #[inline]
    pub fn compiled_local_size_x(&self) -> u32 {
        self.profile.default_local_size_x
    }

    /// Return `Some(fixed_local_size_x)` for algorithm-fixed workgroup shaders (`64` for
    /// `csr_patch_gemm_f32`; `128` for `[2x2]` 4-subgroup Tier A float `CoopMat` GEMMs), or `None`
    /// for shaders dynamically specialized to `self.profile.default_local_size_x`.
    #[inline]
    fn fixed_entrypoint_local_size_x(entrypoint: &str) -> Option<u32> {
        match entrypoint {
            "csr_patch_gemm_f32" => Some(64),
            "gemm_bf16_fast_tier_a"
            | "gemm_passthrough_bf16_tier_a"
            | "gemm_fp16_fast_tier_a"
            | "gemm_passthrough_fp16_tier_a" => Some(128),
            _ => None,
        }
    }

    /// Whether Tier A `VK_KHR_cooperative_matrix` is active for `BF16` prefill GEMM.
    #[inline]
    pub fn can_use_tier_a_bf16(&self) -> bool {
        self.profile.storage_profile == VulkanStorageProfile::Full
            && self.profile.prefill_bf16_tier == VulkanTier::TierA
            && self.profile.coop_bf16_shape.is_some()
    }

    /// Whether Tier A `VK_KHR_cooperative_matrix` is active for `FP16` prefill GEMM.
    #[inline]
    pub fn can_use_tier_a_fp16(&self) -> bool {
        self.profile.storage_profile == VulkanStorageProfile::Full
            && self.profile.prefill_fp16_tier == VulkanTier::TierA
            && self.profile.coop_fp16_shape.is_some()
    }

    /// Whether Tier A `VK_KHR_cooperative_matrix` is active for `INT8` prefill GEMM.
    #[inline]
    pub fn can_use_tier_a_int8(&self) -> bool {
        self.profile.storage_profile == VulkanStorageProfile::Full
            && self.profile.prefill_int_tier == VulkanTier::TierA
            && self.profile.coop_int8_shape.is_some()
    }

    /// Whether Tier B `OpSDot` / `OpSUDot` packed integer dot product is active for decode.
    #[inline]
    pub fn use_int_dot_decode(&self) -> bool {
        matches!(self.profile.decode_tier, VulkanTier::TierA | VulkanTier::TierB)
    }

    /// Whether Tier B `OpSDot` / `OpSUDot` packed integer dot product is active for prefill.
    #[inline]
    pub fn use_int_dot_prefill(&self) -> bool {
        matches!(
            self.profile.prefill_int_tier,
            VulkanTier::TierA | VulkanTier::TierB
        )
    }

    /// Whether desktop Wave32 explicit-subgroup `ExactFunnel` `Pass-1` (`subfmt 7 + N = 1`) fast shader is active.
    #[inline]
    pub(crate) fn can_use_sub7_funnel_n1_fast(&self) -> bool {
        self.profile.storage_profile == VulkanStorageProfile::Full
            && self.profile.require_subgroup_size_control
            && self.profile.target_subgroup_size == 32
            && self.use_int_dot_decode()
    }

    /// Whether desktop Wave32 explicit-subgroup `ExactFunnel` `Pass-3` (`subfmt 7 + LPB7` `W16`) fast shader is active.
    #[inline]
    pub(crate) fn can_use_sub7_funnel_p3_w16(&self) -> bool {
        self.profile.storage_profile == VulkanStorageProfile::Full
            && self.profile.require_subgroup_size_control
            && self.profile.target_subgroup_size == 32
    }

    #[inline]
    pub(crate) fn record_compute_telemetry(&self, entrypoint: &str) {
        if entrypoint.starts_with("embed_gather") {
            self.telemetry_embed_gpu_launches
                .fetch_add(1, Ordering::Relaxed);
        } else if entrypoint == "activation_integer_slicer"
            || entrypoint == "moe_swiglu_slice_i64"
        {
            self.telemetry_h64_act_quant_launches
                .fetch_add(1, Ordering::Relaxed);
        } else {
            self.telemetry_matrix_core_launches
                .fetch_add(1, Ordering::Relaxed);
        }
    }

    /// Load a cached Phase V.3 linear pipeline without incrementing per-dispatch telemetry
    /// (for zero-overhead pre-caching during plan binding).
    pub(crate) fn load_linear_pipeline_no_telemetry(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        coop_shape: Option<CoopMatShape>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let fixed_wg = Self::fixed_entrypoint_local_size_x(entrypoint);
        if let Some(sh) = coop_shape {
            let mut spec = VulkanSpecConstants::from_profile(&self.profile);
            spec.cm_m = sh.m;
            spec.cm_n = sh.n;
            spec.cm_k = sh.k;
            if let Some(fx) = fixed_wg {
                spec = spec.with_local_size_x(fx);
            }
            self.pipeline_cache.load_entrypoint_pipeline_ex(
                entrypoint,
                "full",
                storage_binding_count,
                push_constant_bytes,
                Some(spec),
            )
        } else if let Some(fx) = fixed_wg {
            self.pipeline_cache.load_entrypoint_pipeline_fixed_wg(
                entrypoint,
                storage_binding_count,
                push_constant_bytes,
                fx,
            )
        } else {
            self.pipeline_cache.load_entrypoint_pipeline(
                entrypoint,
                storage_binding_count,
                push_constant_bytes,
                true,
            )
        }
    }

    /// Load a cached `gemv_bf16_*` pipeline specialized via `SPEC_ID_STORAGE_FLAGS` bits `16..17`
    /// so Vulkan drivers JIT dead-code-eliminate the unused `fdot2` or `StickyAccI64` path.
    fn load_linear_pipeline_bf16_gemv(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        call_flags: u32,
        draft_plane_a: bool,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        use crate::common::gpu_abi_layout::{LSI4_MC_CALL_PLANE_A_DRAFT, LSI4_MC_CALL_TORCH_STAGE_RNE};
        let extra_flag = if draft_plane_a
            || (call_flags & (LSI4_MC_CALL_TORCH_STAGE_RNE | LSI4_MC_CALL_PLANE_A_DRAFT)) != 0
        {
            1u32 << 17
        } else {
            1u32 << 16
        };
        let mut spec = VulkanSpecConstants::from_profile(&self.profile);
        spec.storage_flags |= extra_flag;
        if let Some(fx) = Self::fixed_entrypoint_local_size_x(entrypoint) {
            spec = spec.with_local_size_x(fx);
        }
        let suffix = if matches!(self.profile.storage_profile, VulkanStorageProfile::Full) {
            "full"
        } else {
            "core13"
        };
        let pipe = self.pipeline_cache.load_entrypoint_pipeline_ex(
            entrypoint,
            suffix,
            storage_binding_count,
            push_constant_bytes,
            Some(spec),
        )?;
        self.record_compute_telemetry(entrypoint);
        Ok(pipe)
    }

    /// Load a cached Phase V.3 linear pipeline, binding explicit cooperative-matrix `(M, N, K)`
    /// specialization constants when `coop_shape.is_some()`.
    pub fn load_linear_pipeline(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        coop_shape: Option<CoopMatShape>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let pipe = self.load_linear_pipeline_no_telemetry(
            entrypoint,
            storage_binding_count,
            push_constant_bytes,
            coop_shape,
        )?;
        self.record_compute_telemetry(entrypoint);
        Ok(pipe)
    }

    fn dispatch_linear_sync(
        &self,
        entrypoint: &str,
        coop_shape: Option<CoopMatShape>,
        buffers: &[(VkBuffer, u64, u64)],
        push_bytes: &[u8],
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> Result<(), String> {
        if group_count_x == 0 || group_count_y == 0 || group_count_z == 0 {
            return Ok(());
        }
        let pipe = self.load_linear_pipeline(
            entrypoint,
            buffers.len() as u32,
            push_bytes.len() as u32,
            coop_shape,
        )?;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_dispatch_compute(
            &pipe,
            buffers,
            push_bytes,
            group_count_x,
            group_count_y,
            group_count_z,
        )?;
        graph.cmd_barrier_compute_rw();
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(())
    }

    /// Dispatch one precompiled SPIR-V `1.6` compute entrypoint synchronously via timeline semaphore.
    ///
    /// Used by: All Phase V.2 Stage 1 / Stage 4 launchers.
    /// Calls: `VulkanPipelineCache::load_entrypoint_pipeline`, `VulkanCommandGraph::cmd_dispatch_compute`.
    fn dispatch_compute_sync(
        &self,
        entrypoint: &str,
        buffers: &[(VkBuffer, u64, u64)],
        push_bytes: &[u8],
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> Result<(), String> {
        if group_count_x == 0 || group_count_y == 0 || group_count_z == 0 {
            return Ok(());
        }
        let pipe = if let Some(fx) = Self::fixed_entrypoint_local_size_x(entrypoint) {
            self.pipeline_cache.load_entrypoint_pipeline_fixed_wg(
                entrypoint,
                buffers.len() as u32,
                push_bytes.len() as u32,
                fx,
            )?
        } else {
            self.pipeline_cache.load_entrypoint_pipeline(
                entrypoint,
                buffers.len() as u32,
                push_bytes.len() as u32,
                true,
            )?
        };
        self.record_compute_telemetry(entrypoint);
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_dispatch_compute(
            &pipe,
            buffers,
            push_bytes,
            group_count_x,
            group_count_y,
            group_count_z,
        )?;
        graph.cmd_barrier_compute_rw();
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(())
    }

    /// Dispatch one precompiled SPIR-V `1.6` compute entrypoint timed with hardware `VkQueryPool`
    /// timestamps, returning GPU elapsed milliseconds.
    fn dispatch_compute_timed(
        &self,
        entrypoint: &str,
        buffers: &[(VkBuffer, u64, u64)],
        push_bytes: &[u8],
        group_count_x: u32,
        group_count_y: u32,
        group_count_z: u32,
    ) -> Result<f64, String> {
        if group_count_x == 0 || group_count_y == 0 || group_count_z == 0 {
            return Ok(0.0);
        }
        let pipe = if let Some(fx) = Self::fixed_entrypoint_local_size_x(entrypoint) {
            self.pipeline_cache.load_entrypoint_pipeline_fixed_wg(
                entrypoint,
                buffers.len() as u32,
                push_bytes.len() as u32,
                fx,
            )?
        } else {
            self.pipeline_cache.load_entrypoint_pipeline(
                entrypoint,
                buffers.len() as u32,
                push_bytes.len() as u32,
                true,
            )?
        };
        self.record_compute_telemetry(entrypoint);
        let ts_pool = self.create_timestamp_pool(2)?;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_reset_timestamps(&ts_pool, 0, 2);
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        graph.cmd_dispatch_compute(
            &pipe,
            buffers,
            push_bytes,
            group_count_x,
            group_count_y,
            group_count_z,
        )?;
        graph.cmd_barrier_compute_rw();
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        ts_pool.read_elapsed_ms(0, 1)
    }

    fn shader_pending_err(&self, stage: &str) -> String {
        format!(
            "Vulkan SPIR-V compute pipeline '{}' is not yet loaded (scheduled for Phases V.3–V.5; active device: {})",
            stage,
            self.profile_summary()
        )
    }

    /// Stage 1 standalone pure-integer `H_64` / Kronecker `C_4 x C_4` activation transform writing
    /// IEEE-754 `FP32` bit patterns via single-step integer RNE (`activation_transform_f32`).
    ///
    /// Used by: `crate::runtime` and Phase V.2–V.6 parity verification.
    /// Calls: `dispatch_compute_sync("activation_transform_f32", ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn v03_h64_act_transform_f32(
        &self,
        b_x: &VulkanDeviceBuffer,
        b_sm: Option<&VulkanDeviceBuffer>,
        sign_seed_u64: u64,
        b_out: &VulkanDeviceBuffer,
        n: u32,
        k: u32,
        k_stride: u32,
        act_d: u32,
        transform_kind: u32,
    ) -> Result<(), String> {
        if n == 0 || k == 0 {
            return Ok(());
        }
        let blks_per_wg = (self.compiled_local_size_x() / 64).max(1);
        let num_b64 = k.div_ceil(64);
        let gx = num_b64.div_ceil(blks_per_wg);
        let push_words: [u32; 8] = [
            sign_seed_u64 as u32,
            (sign_seed_u64 >> 32) as u32,
            n,
            k,
            k_stride,
            act_d,
            transform_kind,
            u32::from(b_sm.is_some()),
        ];
        let bindings = [
            Self::buf_binding(b_x),
            Self::buf_binding(b_sm.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out),
        ];
        self.dispatch_compute_sync(
            "activation_transform_f32",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            n,
            1,
        )
    }

    /// Stage 1 dual-output pure-integer online orthogonal rotation (`H_64` / Kronecker `C_4 x C_4`)
    /// and dtype-matched (`INT8` / `BFP16` / `BFP24`) 112-word activation tile slicer
    /// (`activation_integer_slicer`).
    ///
    /// Used by: Phase V.2–V.5 linear/MoE activation slicing pipelines.
    /// Calls: `dispatch_compute_sync("activation_integer_slicer", ...)`.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_h64_quant_act_tiles(
        &self,
        b_x: &VulkanDeviceBuffer,
        b_perm_k: Option<&VulkanDeviceBuffer>,
        b_sign_mask: Option<&VulkanDeviceBuffer>,
        sign_seed_u64: u64,
        b_out_nat: Option<&VulkanDeviceBuffer>,
        b_out_h64: Option<&VulkanDeviceBuffer>,
        b_out_x_f32: Option<&VulkanDeviceBuffer>,
        input_scale_inv: f32,
        n_tokens: u32,
        k: u32,
        act_dtype: u32,
        transform_kind: u32,
    ) -> Result<(), String> {
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        let blks_per_wg = (self.compiled_local_size_x() / 64).max(1);
        let num_b64 = k.div_ceil(64);
        let gx = num_b64.div_ceil(blks_per_wg);
        let io_flags = u32::from(b_perm_k.is_some())
            | (u32::from(b_sign_mask.is_some()) << 1)
            | (u32::from(b_out_nat.is_some()) << 2)
            | (u32::from(b_out_h64.is_some()) << 3)
            | (u32::from(b_out_x_f32.is_some()) << 4);
        let push_words: [u32; 8] = [
            sign_seed_u64 as u32,
            (sign_seed_u64 >> 32) as u32,
            input_scale_inv.to_bits(),
            n_tokens,
            k,
            act_dtype,
            transform_kind,
            io_flags,
        ];
        let bindings = [
            Self::buf_binding(b_x),
            Self::buf_binding(b_perm_k.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_sign_mask.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out_nat.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out_h64.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out_x_f32.unwrap_or(&self.dummy_ro_buf)),
        ];
        self.dispatch_compute_sync(
            "activation_integer_slicer",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            n_tokens,
            1,
        )
    }

    /// Record Stage 1 pure-integer online orthogonal rotation (`H_64` / Kronecker `C_4 x C_4`)
    /// and dtype-matched (`INT8` / `BFP16` / `BFP24`) 112-word activation tile slicer
    /// (`activation_integer_slicer`) directly into `graph` (`0` host syncs).
    ///
    /// Used by: `VulkanLinearPlan::record_dispatch_strided` and `moe_executor` `H_64` pipelines.
    /// Calls: `load_linear_pipeline("activation_integer_slicer", 6, 32, None)` and `cmd_dispatch_compute`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_h64_quant_act_tiles(
        &self,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_perm_k: Option<(VkBuffer, u64, u64)>,
        b_sign_mask: Option<(VkBuffer, u64, u64)>,
        sign_seed_u64: u64,
        b_out_nat: Option<(VkBuffer, u64, u64)>,
        b_out_h64: Option<(VkBuffer, u64, u64)>,
        b_out_x_f32: Option<(VkBuffer, u64, u64)>,
        input_scale_inv: f32,
        n_tokens: u32,
        k: u32,
        act_dtype: u32,
        transform_kind: u32,
    ) -> Result<(), String> {
        if n_tokens == 0 || k == 0 {
            return Ok(());
        }
        let blks_per_wg = (self.compiled_local_size_x() / 64).max(1);
        let num_b64 = k.div_ceil(64);
        let gx = num_b64.div_ceil(blks_per_wg);
        let io_flags = u32::from(b_perm_k.is_some())
            | (u32::from(b_sign_mask.is_some()) << 1)
            | (u32::from(b_out_nat.is_some()) << 2)
            | (u32::from(b_out_h64.is_some()) << 3)
            | (u32::from(b_out_x_f32.is_some()) << 4);
        let push_words: [u32; 8] = [
            sign_seed_u64 as u32,
            (sign_seed_u64 >> 32) as u32,
            input_scale_inv.to_bits(),
            n_tokens,
            k,
            act_dtype,
            transform_kind,
            io_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_x,
            b_perm_k.unwrap_or(dummy),
            b_sign_mask.unwrap_or(dummy),
            b_out_nat.unwrap_or(dummy),
            b_out_h64.unwrap_or(dummy),
            b_out_x_f32.unwrap_or(dummy),
        ];
        let pipe = self.load_linear_pipeline("activation_integer_slicer", 6, 32, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            n_tokens,
            1,
        )
    }

    /// Stage 4 associative pure-integer Split-K reduction over `16 B` `StickySplitKPartI64`
    /// partials with 56-bit post-scale, optional per-row companion scale, optional bias /
    /// accumulate-mode merge, and single final RNE output cast (`splitk_reduce_sticky_i64`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_splitk_reduce_sticky_i64(
        &self,
        b_c_part: &VulkanDeviceBuffer,
        b_row_sc: Option<&VulkanDeviceBuffer>,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_out: &VulkanDeviceBuffer,
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        split_k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        row_sc_dtype: u32,
    ) -> Result<(), String> {
        let total = m.saturating_mul(n);
        if total == 0 {
            return Ok(());
        }
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let work_items = if out_dtype == LSI4_DTYPE_F32 as u32 {
            total
        } else {
            total.div_ceil(2)
        };
        let gx = work_items.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            split_k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            row_sc_dtype,
            u32::from(b_row_sc.is_some()),
        ];
        let bindings = [
            Self::buf_binding(b_c_part),
            Self::buf_binding(b_row_sc.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_bias.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out),
        ];
        self.dispatch_compute_sync(
            "splitk_reduce_sticky_i64",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )
    }

    /// Stage 4 isolated `128`-bit associative pure-integer Split-K reduction over `32 B`
    /// `StickySplitKPartU128` partials (including mixed `i64_fam_mask` slots) with 56-bit
    /// post-scale, optional per-row companion scale, optional bias / accumulate-mode merge, and
    /// single final RNE output cast (`splitk_reduce_sticky_u128`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_splitk_reduce_sticky_u128(
        &self,
        b_c_part: &VulkanDeviceBuffer,
        b_row_sc: Option<&VulkanDeviceBuffer>,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_out: &VulkanDeviceBuffer,
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        split_k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        row_sc_dtype: u32,
    ) -> Result<(), String> {
        let total = m.saturating_mul(n);
        if total == 0 {
            return Ok(());
        }
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let work_items = if out_dtype == LSI4_DTYPE_F32 as u32 {
            total
        } else {
            total.div_ceil(2)
        };
        let gx = work_items.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            split_k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            row_sc_dtype,
            u32::from(b_row_sc.is_some()),
        ];
        let bindings = [
            Self::buf_binding(b_c_part),
            Self::buf_binding(b_row_sc.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_bias.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out),
        ];
        self.dispatch_compute_sync(
            "splitk_reduce_sticky_u128",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )
    }

    /// Stage 4 general `FP32`/`i32` accumulator -> typed `BF16`/`FP16`/`FP32` pure-integer
    /// single-step RNE epilogue (`epilogue_f32_to_out`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_epilogue_f32_to_out(
        &self,
        b_c: &VulkanDeviceBuffer,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_out: &VulkanDeviceBuffer,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        bias_dtype: u32,
        out_dtype: u32,
        c_is_row_major: u32,
    ) -> Result<(), String> {
        let total = m.saturating_mul(n);
        if total == 0 {
            return Ok(());
        }
        let eff_bias_dtype = if b_bias.is_some() { bias_dtype } else { 0 };
        let work_items = if out_dtype == LSI4_DTYPE_F32 as u32 {
            total
        } else {
            total.div_ceil(2)
        };
        let gx = work_items.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 6] = [
            post_scale_f32.to_bits(),
            m,
            n,
            eff_bias_dtype,
            out_dtype,
            c_is_row_major,
        ];
        let bindings = [
            Self::buf_binding(b_c),
            Self::buf_binding(b_bias.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out),
        ];
        self.dispatch_compute_sync(
            "epilogue_f32_to_out",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )
    }

    /// Stage 4 pure-integer raw weight / activation dequantizer (`dequantize=True`,
    /// `dequant_raw_to_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dequant_raw_to_f32(
        &self,
        b_w: &VulkanDeviceBuffer,
        b_scale: Option<&VulkanDeviceBuffer>,
        b_aux0: Option<&VulkanDeviceBuffer>,
        b_g_idx: Option<&VulkanDeviceBuffer>,
        b_block_tiers: Option<&VulkanDeviceBuffer>,
        b_out_f32: &VulkanDeviceBuffer,
        tensor_scale_s2: f32,
        row_offset: u32,
        rows: u32,
        m_total: u32,
        cols: u32,
        dtypes_packed: u32,
        scale_cfg: u32,
        group_size: u32,
        scale_cols: u32,
    ) -> Result<(), String> {
        if rows == 0 || cols == 0 {
            return Ok(());
        }
        let gx = cols.div_ceil(self.compiled_local_size_x());
        let ptr_flags = u32::from(b_scale.is_some())
            | (u32::from(b_aux0.is_some()) << 1)
            | (u32::from(b_g_idx.is_some()) << 2)
            | (u32::from(b_block_tiers.is_some()) << 3);
        let push_words: [u32; 10] = [
            tensor_scale_s2.to_bits(),
            row_offset,
            rows,
            m_total,
            cols,
            dtypes_packed,
            scale_cfg,
            group_size,
            scale_cols,
            ptr_flags,
        ];
        let bindings = [
            Self::buf_binding(b_w),
            Self::buf_binding(b_scale.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_aux0.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_g_idx.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_block_tiers.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out_f32),
        ];
        self.dispatch_compute_sync(
            "dequant_raw_to_f32",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            rows,
            1,
        )
    }

    /// Stage 4 subgroup-size-agnostic pure-integer `NAT_CSR` outlier patch GEMM
    /// (`csr_patch_gemm_f32`), matching AMD RDNA 4 Wave32 pairwise tree bit-for-bit.
    #[allow(clippy::too_many_arguments)]
    pub fn launch_csr_patch_gemm_f32(
        &self,
        b_row_offsets: &VulkanDeviceBuffer,
        b_col_k_indices: &VulkanDeviceBuffer,
        b_vals_f32: &VulkanDeviceBuffer,
        b_x: &VulkanDeviceBuffer,
        b_c_out: &VulkanDeviceBuffer,
        m: u32,
        n: u32,
        k: u32,
        x_dtype: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 {
            return Ok(());
        }
        let push_words: [u32; 4] = [m, n, k, x_dtype];
        let bindings = [
            Self::buf_binding(b_row_offsets),
            Self::buf_binding(b_col_k_indices),
            Self::buf_binding(b_vals_f32),
            Self::buf_binding(b_x),
            Self::buf_binding(b_c_out),
        ];
        self.dispatch_compute_sync(
            "csr_patch_gemm_f32",
            &bindings,
            bytemuck::cast_slice(&push_words),
            n,
            m,
            1,
        )
    }

    /// Stage 4 explicit `dequantize=True` pure-integer swizzled `[16 x 64]` tile decoder
    /// (`dequant_swizzled_tile_to_f32`).
    #[allow(clippy::too_many_arguments)]
    pub fn launch_dequant_swizzled_tile_to_f32(
        &self,
        b_planes: &VulkanDeviceBuffer,
        b_mc_plan: &VulkanDeviceBuffer,
        b_tile_dir: Option<&VulkanDeviceBuffer>,
        b_out_f32: &VulkanDeviceBuffer,
        planes_len: u32,
        m: u32,
        k: u32,
        row_start: u32,
        row_count: u32,
        native_dtype: u32,
    ) -> Result<(), String> {
        if row_count == 0 || k == 0 {
            return Ok(());
        }
        let gx = k.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 8] = [
            planes_len,
            m,
            k,
            row_start,
            row_count,
            native_dtype,
            u32::from(b_tile_dir.is_some()),
            0,
        ];
        let bindings = [
            Self::buf_binding(b_planes),
            Self::buf_binding(b_mc_plan),
            Self::buf_binding(b_tile_dir.unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(b_out_f32),
        ];
        self.dispatch_compute_sync(
            "dequant_swizzled_tile_to_f32",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            row_count,
            1,
        )
    }

    // =========================================================================
    // Phase V.3 Linear GEMV (N <= 4) & GEMM (N >= 4) Recorders & Launchers
    // =========================================================================

    /// Record fast swizzled `BF16` decode `GEMV` (`N = 1..4`) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_bf16_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if n <= 1 {
            "gemv_bf16_fast_n1"
        } else if n <= 4 {
            "gemv_bf16_fast_n4"
        } else {
            "gemv_bf16_fast_n8"
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2);
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline_bf16_gemv(entrypoint, 9, 36, call_flags, false)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record stripped 5-binding `1,088 B`-shmem uniform `BF16` `subfmt 26` (`8+4`) decode `GEMV`
    /// (`N = 1` draft/exact or `N <= 5` verification) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_bf16_sub26_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_override: Option<&VulkanComputePipeline>,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        draft_plane_a: bool,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if draft_plane_a && n <= 1 {
            "gemv_bf16_sub26_draft_n1"
        } else if n <= 1 {
            "gemv_bf16_sub26_exact_n1"
        } else {
            "gemv_bf16_sub26_exact_n5"
        };
        let aux_flags = u32::from(b_bias.is_some()) << 2;
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        if let Some(p) = pipe_override {
            return graph.cmd_dispatch_compute(
                p,
                &bindings,
                bytemuck::cast_slice(&push_words),
                1,
                m.div_ceil(16),
                1,
            );
        }
        let pipe =
            self.load_linear_pipeline_bf16_gemv(entrypoint, 5, 36, call_flags, draft_plane_a && n <= 1)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record stripped 5-binding `1,088 B`-shmem uniform separated-mantissa shifted `2`-bit octave
    /// `BF16` (`subfmt 30`) exact decode `GEMV` (`N = 1` or `2 <= N <= 5`) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_bf16_sub30_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if n <= 1 {
            "gemv_bf16_sub30_exact_n1"
        } else {
            "gemv_bf16_sub30_exact_n5"
        };
        let aux_flags = u32::from(b_bias.is_some()) << 2;
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline_bf16_gemv(entrypoint, 5, 36, call_flags, false)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Ensure the Graph-safe persistent L2/Infinity-Cache intermediate scratch buffer
    /// (`bf16_peel_slice_scratch` holding `208 B` `BFP24` + `act_tail_mask64` activation slice
    /// records shared across sibling `q/k/v` and `gate/up` projections with `0` inter-projection
    /// barriers and `0` `acc_i64_buf` scratch) is sized to at least the high-water mark for
    /// `(k, n_cap)` (`0` `vkCmdFillBuffer`, `0` host syncs, and `0` allocations during
    /// `VulkanCommandGraph` capture/replay once pre-warmed at plan-bind time).
    ///
    /// Used by: `crate::runtime::plan_binder::Lsi4Runtime::try_build_vulkan_linear_plan_ex` and
    /// `Self::record_gemv_bf16_int_peel`.
    /// Calls: `Self::create_rw_uninit_buf` and `Self::buf_binding`.
    pub fn ensure_bf16_peel_scratch(
        &self,
        _m: u32,
        k: u32,
        n_cap: u32,
    ) -> Result<(VkBuffer, u64, u64), String> {
        let eff_n = (n_cap.clamp(1, VK_BF16_PEEL_MAX_N_CHUNK).max(8)) as usize;
        let slice_bytes = eff_n
            .saturating_mul((k.div_ceil(64) as usize).max(1))
            .saturating_mul(VK_BF16_PEEL_ACT_WORDS_PER_BLK64 * 4)
            .max(256);
        let mut guard = self.bf16_peel_slice_scratch.lock().unwrap();
        if guard.0.as_ref().is_none_or(|(cap, _)| *cap < slice_bytes) {
            let buf = self.create_rw_uninit_buf("vk_bf16_peel_slice", slice_bytes)?;
            if let Some((_, old_buf)) = guard.0.replace((slice_bytes, buf)) {
                guard.1.push(old_buf);
            }
        }
        let (_, ref slice_buf) = *guard.0.as_ref().unwrap();
        Ok(Self::buf_binding(slice_buf))
    }

    /// Record stripped `5`-binding (`32 B` push, `0` `OpTypeFloat`, `0` `K`-loop workgroup barriers)
    /// single-token `N = 1` pure-integer `GEMV` (`gemv_int8_sub7_n1_tier_{b,c}`) for uniform
    /// `subfmt 7 + EXP8_16` (`exp_bias = 141`) or `subfmt 31` `Plane-A` draft (`exp_bias = 133`).
    ///
    /// Used by: `Self::record_gemv_bf16_int_peel` (`draft_plane_a && n <= 1`) and
    /// `crate::runtime::plan_binder::VulkanLinearPlan::record_dispatch_strided_ex` (`can_uni_sub7_n1`).
    /// Calls: `Self::load_linear_pipeline` and `VulkanCommandGraph::cmd_dispatch_compute`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_int8_sub7_n1(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if self.use_int_dot_decode() {
            "gemv_int8_sub7_n1_tier_b"
        } else {
            "gemv_int8_sub7_n1_tier_c"
        };
        let eff_call_flags = (call_flags & !8u32) | (u32::from(b_bias.is_some()) << 3);
        let push_words: [u32; 8] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            eff_call_flags,
            out_row_stride,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 5, 32, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            m.div_ceil(16),
            1,
            1,
        )
    }

    /// Record pure-integer (`0 OpTypeFloat`, `0 u128`, `0 acc_i64_buf`) two-plane `BF16`
    /// (`TILE_SUBFMT_BF16_INT_PEEL = 31`, `va_slices = 4`, Lean `Primary Theorem 15`)
    /// compute dispatches into `graph`:
    /// - `draft_plane_a && n <= 1`: stripped `5`-binding `gemv_int8_sub7_n1_tier_{b,c}` (`8.125 bpw`
    ///   `Plane-A` `qA` + `EXP8_16`, `0` `Plane-B` reads, `32 B` push).
    /// - Otherwise (`!draft_plane_a` or `n >= 2`): cache-staged `n_chunk <= 16` loop composing
    ///   Stage 1 `bf16_int_peel_act_slice` (`208 B` L2-resident `BFP24` + `act_tail_mask64` records,
    ///   deduplicated across back-to-back sibling projections `q/k/v` and `gate/up` sharing
    ///   `(b_x, k, n_chunk, tok_off)`) -> single-pass fused Verify (`6` bindings, `36 B` push,
    ///   `gemm_bf16_int_peel_dense_tier_a` `BM = 16, N_TILE = 16` `SINT8` `CoopMat` when
    ///   `n_chunk >= 2 && can_use_tier_a_int8()`, else `gemv_bf16_int_peel_dense_tier_{b,c}`
    ///   `N_TILE = 8`, writing directly to each sibling's disjoint output buffer with `0`
    ///   inter-projection barriers and `0` Stage 3 epilogue launches).
    ///
    /// Used by: `crate::runtime::plan_binder::VulkanLinearPlan::record_dispatch_strided_ex`.
    /// Calls: `Self::record_gemv_int8_sub7_n1`, `Self::ensure_bf16_peel_scratch`,
    /// `Self::load_linear_pipeline`, `VulkanCommandGraph::cmd_barrier_compute_rw_keep_peel_slice`,
    /// and `VulkanCommandGraph::cmd_dispatch_compute_peel_internal`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_bf16_int_peel(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        draft_plane_a: bool,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        graph.invalidate_peel_slice_if_buf(b_out.0 as usize);
        if n <= 1 && draft_plane_a {
            return self.record_gemv_int8_sub7_n1(
                graph,
                b_planes,
                b_mc_plan,
                b_x,
                b_bias,
                b_out,
                ps_sig32,
                ps_exp_flags,
                m,
                n,
                k,
                dtypes_packed,
                call_flags,
                out_row_stride,
            );
        }

        let b_slice = self.ensure_bf16_peel_scratch(m, k, n.min(VK_BF16_PEEL_MAX_N_CHUNK))?;
        let blks_per_wg = (self.compiled_local_size_x() / 32).max(1);
        let dense_ep = if self.use_int_dot_decode() {
            "gemv_bf16_int_peel_dense_tier_b"
        } else {
            "gemv_bf16_int_peel_dense_tier_c"
        };
        let can_coop_dense = self.can_use_tier_a_int8();
        let pipe_slice =
            self.load_linear_pipeline_no_telemetry("bf16_int_peel_act_slice", 2, 16, None)?;
        let pipe_dense_coop = if n >= 2 && can_coop_dense {
            Some(self.load_linear_pipeline(
                "gemm_bf16_int_peel_dense_tier_a",
                6,
                36,
                self.profile.coop_int8_shape,
            )?)
        } else {
            None
        };
        let rem_chunk = n % VK_BF16_PEEL_MAX_N_CHUNK;
        let need_gemv_tail = pipe_dense_coop.is_none() || rem_chunk == 1;
        let pipe_dense_gemv = if pipe_dense_coop.is_none() {
            Some(self.load_linear_pipeline(dense_ep, 6, 36, None)?)
        } else if need_gemv_tail {
            Some(self.load_linear_pipeline_no_telemetry(dense_ep, 6, 36, None)?)
        } else {
            None
        };

        let eff_call_flags = (call_flags & !8u32) | (u32::from(b_bias.is_some()) << 3);
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let grid_m = m.div_ceil(16);
        let grid_slice_x = k.div_ceil(64).div_ceil(blks_per_wg);
        let slice_bindings = [b_x, b_slice];
        let dense_bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_slice,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let can_dedup_slice = n <= VK_BF16_PEEL_MAX_N_CHUNK && b_out.0 != b_x.0;

        let mut tok_off = 0u32;
        while tok_off < n {
            let n_chunk = (n - tok_off).min(VK_BF16_PEEL_MAX_N_CHUNK);
            let slice_key = (
                b_x.0 as usize,
                b_slice.0 as usize,
                b_x.1,
                k,
                n_chunk,
                tok_off,
            );
            if !(can_dedup_slice && graph.check_peel_slice_cached(slice_key)) {
                if graph.peel_slice_in_use() {
                    graph.cmd_barrier_compute_rw_keep_peel_slice();
                }
                let slice_push: [u32; 4] = [n_chunk, k, tok_off, 0];
                graph.cmd_dispatch_compute_peel_internal(
                    &pipe_slice,
                    &slice_bindings,
                    bytemuck::cast_slice(&slice_push),
                    grid_slice_x,
                    n_chunk,
                    1,
                )?;
                graph.cmd_barrier_compute_rw_keep_peel_slice();
                graph.set_peel_slice_cached(if can_dedup_slice {
                    Some(slice_key)
                } else {
                    None
                });
            }
            graph.mark_peel_slice_in_use();

            let dense_push: [u32; 9] = [
                ps_sig32,
                ps_exp_flags,
                m,
                n_chunk,
                k,
                tok_off,
                dtypes_packed,
                eff_call_flags,
                out_row_stride,
            ];
            if let (true, Some(p_coop)) = (n_chunk >= 2, pipe_dense_coop.as_ref()) {
                graph.cmd_dispatch_compute_peel_internal(
                    p_coop,
                    &dense_bindings,
                    bytemuck::cast_slice(&dense_push),
                    grid_m,
                    n_chunk.div_ceil(16),
                    1,
                )?;
            } else {
                graph.cmd_dispatch_compute_peel_internal(
                    pipe_dense_gemv.as_ref().unwrap(),
                    &dense_bindings,
                    bytemuck::cast_slice(&dense_push),
                    grid_m,
                    n_chunk.div_ceil(8),
                    1,
                )?;
            }
            tok_off += n_chunk;
        }
        Ok(())
    }

    /// Record stripped 5-binding `1,088 B`-shmem uniform post-lift tapered `BF16` (`subfmt 29`
    /// `9`-bit or `subfmt 28` `10`-bit) `N = 1` decode `GEMV` into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_bf16_tapered_n1(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        tapered_subfmt: u8,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if tapered_subfmt == 29 {
            "gemv_bf16_tapered9_n1"
        } else {
            "gemv_bf16_tapered10_n1"
        };
        let aux_flags = u32::from(b_bias.is_some()) << 2;
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 5, 36, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record Stage 4 associative pure-integer Split-K reduction over `16 B` `StickySplitKPartI64`
    /// partials into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_splitk_reduce_sticky_i64(
        &self,
        graph: &mut VulkanCommandGraph,
        b_c_part: (VkBuffer, u64, u64),
        b_row_sc: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        split_k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        row_sc_dtype: u32,
    ) -> Result<(), String> {
        let total = m.saturating_mul(n);
        if total == 0 {
            return Ok(());
        }
        let out_dtype = (dtypes_packed >> 8) & 0xFF;
        let clean_dtypes = (dtypes_packed & 0x00FF_FFFF)
            & if b_bias.is_some() {
                0xFFFF_FFFF
            } else {
                !(0xFFu32 << 16)
            };
        let work_items = if out_dtype == LSI4_DTYPE_F32 as u32 {
            total
        } else {
            total.div_ceil(2)
        };
        let gx = work_items.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            split_k,
            clean_dtypes,
            call_flags,
            out_row_stride,
            row_sc_dtype,
            u32::from(b_row_sc.is_some()),
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_c_part,
            b_row_sc.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline("splitk_reduce_sticky_i64", 4, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )
    }

    /// Record fast swizzled `FP16` decode `GEMV` (`N = 1..4`) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_fp16_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        fp16_inline_pc: Option<(u32, &[u32; 13])>,
    ) -> Result<(), String> {
        self.record_gemv_fp16_fast_ex(
            graph,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_x,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            fp16_inline_pc,
            false,
        )
    }

    /// Record fast swizzled `FP16` decode `GEMV` (`N = 1..4`) into `graph` (`0` host syncs),
    /// optionally enabling load-time tile-partitioned `FP16` CSR metadata (`aux_flags bit 4`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_fp16_fast_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        fp16_inline_pc: Option<(u32, &[u32; 13])>,
        tile_packed_csr: bool,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let packed_csr_f16 = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_none();
        let has_csr =
            packed_csr_f16 || (b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some());
        let sg32_guaranteed = self.profile.target_subgroup_size == 32
            && ((self.profile.require_subgroup_size_control
                && self.caps.subgroup_size_control
                && self.caps.subgroup_required_compute_stage)
                || (self.caps.min_subgroup_size == 32 && self.caps.max_subgroup_size == 32));
        let unit_ps = ps_sig32 == 0x8000_0000
            && (ps_exp_flags as i16) == 1
            && (((ps_exp_flags >> 16) as u16) & !crate::common::LSI4_POST_SCALE_FLAG_POW2) == 0;
        let no_acc = (call_flags & crate::common::MC_CALL_ACCUMULATE) == 0;
        let use_tier_a_n1 = n <= 1
            && self.can_use_tier_a_fp16()
            && sg32_guaranteed
            && (k & 63) == 0
            && (dtypes_packed & 0xFF) == (LSI4_DTYPE_F16 as u32)
            && (!has_csr || packed_csr_f16)
            && unit_ps
            && no_acc;
        let use_sub23_stripped = use_tier_a_n1
            && b_tile_dir.is_none()
            && matches!(fp16_inline_pc, Some((0, _)))
            && (!has_csr || (packed_csr_f16 && tile_packed_csr));
        let entrypoint = if use_sub23_stripped {
            "gemv_fp16_fast_sub23_n1_tier_a"
        } else if use_tier_a_n1 {
            "gemv_fp16_fast_n1_tier_a"
        } else if n <= 1 {
            "gemv_fp16_fast_n1"
        } else {
            "gemv_fp16_fast_n4"
        };
        let mut aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2)
            | (u32::from(packed_csr_f16) << 3)
            | if use_tier_a_n1 && packed_csr_f16 && tile_packed_csr {
                0x10u32
            } else {
                0u32
            };
        let mut push_words = [0u32; 22];
        if use_tier_a_n1 {
            if let Some((b1_cnt, inline_w)) = fp16_inline_pc {
                aux_flags |= 0x100u32 | ((b1_cnt & 0x1Fu32) << 9);
                push_words[9..22].copy_from_slice(inline_w);
            }
        }
        push_words[0] = ps_sig32;
        push_words[1] = ps_exp_flags;
        push_words[2] = m;
        push_words[3] = n;
        push_words[4] = k;
        push_words[5] = dtypes_packed;
        push_words[6] = call_flags;
        push_words[7] = out_row_stride;
        push_words[8] = aux_flags;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let grid_y = m.div_ceil(16);
        if use_sub23_stripped {
            let pipe = self.load_linear_pipeline(entrypoint, 6, 48, None)?;
            let bindings_sub23 = [
                b_planes,
                b_x,
                b_csr_ro.unwrap_or(dummy),
                b_csr_col.unwrap_or(dummy),
                b_bias.unwrap_or(dummy),
                b_out,
            ];
            return graph.cmd_dispatch_compute(
                &pipe,
                &bindings_sub23,
                bytemuck::cast_slice(&push_words[..12]),
                1,
                grid_y,
                1,
            );
        }
        if use_tier_a_n1 {
            let pipe = self.load_linear_pipeline(entrypoint, 8, 88, None)?;
            let bindings_tier_a = [
                b_planes,
                b_mc_plan,
                b_x,
                b_csr_ro.unwrap_or(dummy),
                b_csr_col.unwrap_or(dummy),
                b_bias.unwrap_or(dummy),
                b_out,
                b_tile_dir.unwrap_or(dummy),
            ];
            return graph.cmd_dispatch_compute(
                &pipe,
                &bindings_tier_a,
                bytemuck::cast_slice(&push_words[..22]),
                1,
                grid_y,
                1,
            );
        }
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 9, 36, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words[..9]),
            1,
            grid_y,
            1,
        )
    }

    /// Record native `T7 Passthrough` `GEMV` across all `7` input dtypes into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_passthrough_native(
        &self,
        graph: &mut VulkanCommandGraph,
        b_w: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        act_dtype: u32,
        out_dtype: u32,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        out_row_stride: u32,
        bias_dtype: u32,
        call_flags: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let aux_flags = u32::from(b_scale.is_some())
            | (u32::from(b_qzeros.is_some()) << 1)
            | (u32::from(b_g_idx.is_some()) << 2)
            | (u32::from(b_bias.is_some()) << 3);
        let push_words: [u32; 16] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            w_dtype,
            act_dtype,
            out_dtype,
            scale_cfg,
            group_size_pk,
            scale_cols,
            out_row_stride,
            aux_flags,
            bias_dtype,
            call_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_w,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline("gemv_passthrough_native", 7, 64, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gemv_pq_12_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        tier_b_ep: &str,
        tier_c_ep: &str,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if self.use_int_dot_decode() {
            tier_b_ep
        } else {
            tier_c_ep
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(b_scale.is_some()) << 1)
            | (u32::from(b_g_idx.is_some()) << 3)
            | (u32::from(has_csr) << 4)
            | (u32::from(b_bias.is_some()) << 5)
            | (u32::from(b_x_h64.is_some()) << 6);
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
            b_x_h64.unwrap_or(dummy),
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 12, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_gemv_pq_13_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        tier_b_ep: &str,
        tier_c_ep: &str,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if self.use_int_dot_decode() {
            tier_b_ep
        } else {
            tier_c_ep
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(b_scale.is_some()) << 1)
            | (u32::from(b_qzeros.is_some()) << 2)
            | (u32::from(b_g_idx.is_some()) << 3)
            | (u32::from(has_csr) << 4)
            | (u32::from(b_bias.is_some()) << 5)
            | (u32::from(b_x_h64.is_some()) << 6);
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
            b_x_h64.unwrap_or(dummy),
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 13, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record pre-quantized swizzled `FP8 E4M3` `GEMV` (Tier B `OpSDot` or Tier C),
    /// binding 12 buffers (`qzeros_buf` omitted).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_fp8_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_fp8_fast_ex(
            graph,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_x,
            None,
            b_scale,
            b_g_idx,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `FP8 E4M3` `GEMV` with optional Stage-1 `H_64` sliced
    /// activation tiles (`b_x_h64`), binding 12 buffers (`0..11`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_fp8_fast_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_pq_12_ex(
            graph,
            "gemv_fp8_swiz_tier_b",
            "gemv_fp8_swiz_tier_c",
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_x,
            b_x_h64,
            b_scale,
            b_g_idx,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `W8A8 INT8` & integer-unpack `GEMV` (Tier B/C, 13 bindings).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_int8_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_int8_fast_ex(
            graph, b_planes, b_mc_plan, b_tile_dir, b_x, None, b_scale, b_qzeros, b_g_idx,
            b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
            tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `W8A8 INT8` `GEMV` with optional `b_x_h64` (13 bindings).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_int8_fast_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_pq_13_ex(
            graph, "gemv_int8_swiz_tier_b", "gemv_int8_swiz_tier_c", b_planes, b_mc_plan,
            b_tile_dir, b_x, b_x_h64, b_scale, b_qzeros, b_g_idx, b_csr_ro, b_csr_col, b_csr_val,
            b_bias, b_out, ps_sig32, ps_exp_flags, tensor_scale_s2, m, n, k, dtypes_packed,
            call_flags, out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `GPTQ` / `AWQ` `INT4` `GEMV` (Tier B/C, 13 bindings).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_gptq_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_gptq_fast_ex(
            graph, b_planes, b_mc_plan, b_tile_dir, b_x, None, b_scale, b_qzeros, b_g_idx,
            b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
            tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `GPTQ` / `AWQ` `INT4` `GEMV` with optional `b_x_h64` (13 bindings).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_gptq_fast_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_pq_13_ex(
            graph, "gemv_gptq_swiz_tier_b", "gemv_gptq_swiz_tier_c", b_planes, b_mc_plan,
            b_tile_dir, b_x, b_x_h64, b_scale, b_qzeros, b_g_idx, b_csr_ro, b_csr_col, b_csr_val,
            b_bias, b_out, ps_sig32, ps_exp_flags, tensor_scale_s2, m, n, k, dtypes_packed,
            call_flags, out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `NVFP4` `GEMV` (Tier B/C, 12 bindings, `qzeros_buf` omitted).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_nvfp4_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_nvfp4_fast_ex(
            graph, b_planes, b_mc_plan, b_tile_dir, b_x, None, b_scale, b_g_idx, b_csr_ro,
            b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags, tensor_scale_s2, m, n,
            k, dtypes_packed, call_flags, out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `NVFP4` `GEMV` with optional `b_x_h64` (12 bindings, `0..11`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_nvfp4_fast_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_pq_12_ex(
            graph, "gemv_nvfp4_swiz_tier_b", "gemv_nvfp4_swiz_tier_c", b_planes, b_mc_plan,
            b_tile_dir, b_x, b_x_h64, b_scale, b_g_idx, b_csr_ro, b_csr_col, b_csr_val, b_bias,
            b_out, ps_sig32, ps_exp_flags, tensor_scale_s2, m, n, k, dtypes_packed, call_flags,
            out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `GEMV` (`NVFP4`/`GPTQ`/`W8A8`, Tier B `OpSDot` or Tier C).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_prequant_swiz(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_prequant_swiz_ex(
            graph,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_x,
            None,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
        )
    }

    /// Record pre-quantized swizzled `GEMV` with optional Stage-1 `H_64` sliced activation tiles (`b_x_h64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_prequant_swiz_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        match ((dtypes_packed >> 24) & 0xFF) as u8 {
            crate::common::dtypes::LSI4_DTYPE_F8_E4M3 => self.record_gemv_fp8_fast_ex(
                graph, b_planes, b_mc_plan, b_tile_dir, b_x, b_x_h64, b_scale, b_g_idx,
                b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
                tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
            ),
            crate::common::dtypes::LSI4_DTYPE_NVFP4 => self.record_gemv_nvfp4_fast_ex(
                graph, b_planes, b_mc_plan, b_tile_dir, b_x, b_x_h64, b_scale, b_g_idx,
                b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
                tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
            ),
            crate::common::dtypes::LSI4_DTYPE_U4_PACKED
            | crate::common::dtypes::LSI4_DTYPE_I4_PACKED
            | crate::common::dtypes::LSI4_DTYPE_NF4 => self.record_gemv_gptq_fast_ex(
                graph, b_planes, b_mc_plan, b_tile_dir, b_x, b_x_h64, b_scale, b_qzeros, b_g_idx,
                b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
                tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
            ),
            _ => self.record_gemv_int8_fast_ex(
                graph, b_planes, b_mc_plan, b_tile_dir, b_x, b_x_h64, b_scale, b_qzeros, b_g_idx,
                b_csr_ro, b_csr_col, b_csr_val, b_bias, b_out, ps_sig32, ps_exp_flags,
                tensor_scale_s2, m, n, k, dtypes_packed, call_flags, out_row_stride,
            ),
        }
        /* Disabled: swizzled MODE == 0 split into gemv_{fp8,int8,gptq,nvfp4}_fast.comp
        let entrypoint = if self.use_int_dot_decode() {
            "gemv_prequant_swiz_tier_b"
        } else {
            "gemv_prequant_swiz_tier_c"
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(b_scale.is_some()) << 1)
            | (u32::from(b_qzeros.is_some()) << 2)
            | (u32::from(b_g_idx.is_some()) << 3)
            | (u32::from(has_csr) << 4)
            | (u32::from(b_bias.is_some()) << 5)
            | (u32::from(b_x_h64.is_some()) << 6);
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
            b_x_h64.unwrap_or(dummy),
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 13, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
        */
    }

    /// Record pre-quantized raw `T7 Passthrough` `GEMV` (`NVFP4`/`GPTQ`/`W8A8`/`FP8`, Tier B/C).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_prequant_raw(
        &self,
        graph: &mut VulkanCommandGraph,
        b_w: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        act_dtype: u32,
        out_dtype: u32,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        out_row_stride: u32,
        bias_dtype: u32,
        call_flags: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if self.use_int_dot_decode() {
            "gemv_prequant_raw_tier_b"
        } else {
            "gemv_prequant_raw_tier_c"
        };
        let aux_flags = u32::from(b_scale.is_some())
            | (u32::from(b_qzeros.is_some()) << 1)
            | (u32::from(b_g_idx.is_some()) << 2)
            | (u32::from(b_bias.is_some()) << 3);
        let push_words: [u32; 16] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            w_dtype,
            act_dtype,
            out_dtype,
            scale_cfg,
            group_size_pk,
            scale_cols,
            out_row_stride,
            aux_flags,
            bias_dtype,
            call_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_w,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_x,
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 7, 64, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record pure-integer strict `GEMV` (`StickyAccI64` for `BF16`/`FP16` or isolated
    /// `StickySuperAccI128` for `FP32`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_strict(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemv_strict_ex(
            graph,
            use_fp32_u128,
            is_raw_passthrough,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            None,
            b_x,
            None,
            None,
            None,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
        )
    }

    /// Record pure-integer strict `GEMV` with optional `Plane-B` and companion (`scale`/`qzeros`/`g_idx`) bindings.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemv_strict_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_plane_b: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if use_fp32_u128 {
            "gemv_strict_fp32_u128"
        } else {
            "gemv_strict_bf16_fp16"
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2)
            | (u32::from(is_raw_passthrough) << 3)
            | (u32::from(b_scale.is_some()) << 4)
            | (u32::from(b_qzeros.is_some()) << 5)
            | (u32::from(b_g_idx.is_some()) << 6)
            | (u32::from(b_plane_b.is_some()) << 7);
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan.unwrap_or(dummy),
            b_tile_dir.unwrap_or(dummy),
            b_plane_b.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 13, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            1,
            m.div_ceil(16),
            1,
        )
    }

    /// Record fast swizzled `BF16` prefill `GEMM` (`N >= 4`) across Tier A `CoopMat` or portable Tier B/C.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_bf16_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if self.can_use_tier_a_bf16() {
            ("gemm_bf16_fast_tier_a", self.profile.coop_bf16_shape)
        } else {
            ("gemm_bf16_fast_portable", None)
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2);
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 9, 36, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record native `T7 Passthrough` `BF16` prefill `GEMM` (`N >= 4`) across Tier A or portable Tier B/C.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_passthrough_bf16(
        &self,
        graph: &mut VulkanCommandGraph,
        b_w: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if self.can_use_tier_a_bf16() {
            ("gemm_passthrough_bf16_tier_a", self.profile.coop_bf16_shape)
        } else {
            ("gemm_passthrough_bf16_portable", None)
        };
        let aux_flags = u32::from(b_bias.is_some()) << 2;
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [b_w, b_x, b_bias.unwrap_or(dummy), b_out];
        let pipe = self.load_linear_pipeline(entrypoint, 4, 36, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record fast swizzled `FP16` prefill `GEMM` (`N >= 4`) across Tier A `CoopMat` or portable Tier B/C.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_fp16_fast(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if self.can_use_tier_a_fp16() {
            ("gemm_fp16_fast_tier_a", self.profile.coop_fp16_shape)
        } else {
            ("gemm_fp16_fast_portable", None)
        };
        let packed_csr_f16 = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_none();
        let has_csr =
            packed_csr_f16 || (b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some());
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2)
            | (u32::from(packed_csr_f16) << 3);
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 9, 36, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record native `T7 Passthrough` `FP16` prefill `GEMM` (`N >= 4`) across Tier A or portable Tier B/C.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_passthrough_fp16(
        &self,
        graph: &mut VulkanCommandGraph,
        b_w: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if self.can_use_tier_a_fp16() {
            ("gemm_passthrough_fp16_tier_a", self.profile.coop_fp16_shape)
        } else {
            ("gemm_passthrough_fp16_portable", None)
        };
        let aux_flags = u32::from(b_bias.is_some()) << 2;
        let push_words: [u32; 9] = [
            ps_sig32,
            ps_exp_flags,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [b_w, b_x, b_bias.unwrap_or(dummy), b_out];
        let pipe = self.load_linear_pipeline(entrypoint, 4, 36, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record direct integer prefill `GEMM` (`NVFP4`, `GPTQ`, `W8A8`, `FP8`, or sub-`64` companion)
    /// across Tier A `INT8` `CoopMat`, Tier B `OpSDot`, Tier C SWAR, or isolated `StickySuperAccI128`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_direct_int(
        &self,
        graph: &mut VulkanCommandGraph,
        use_u128_companion: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
    ) -> Result<(), String> {
        self.record_gemm_direct_int_ex(
            graph,
            use_u128_companion,
            is_raw_passthrough,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_x,
            None,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            scale_cfg,
            group_size_pk,
            scale_cols,
        )
    }

    /// Record direct integer prefill `GEMM` with optional Stage-1 `H_64` sliced activation tiles (`b_x_h64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_direct_int_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        use_u128_companion: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_x_h64: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if use_u128_companion {
            ("gemm_direct_int_u128", None)
        } else if self.can_use_tier_a_int8() {
            ("gemm_direct_int_tier_a", self.profile.coop_int8_shape)
        } else if self.use_int_dot_prefill() {
            ("gemm_direct_int_tier_b", None)
        } else {
            ("gemm_direct_int_tier_c", None)
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(b_scale.is_some()) << 1)
            | (u32::from(b_qzeros.is_some()) << 2)
            | (u32::from(b_g_idx.is_some()) << 3)
            | (u32::from(has_csr) << 4)
            | (u32::from(b_bias.is_some()) << 5)
            | (u32::from(is_raw_passthrough) << 6)
            | (u32::from(b_x_h64.is_some()) << 7);
        let push_words: [u32; 13] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
            scale_cfg,
            group_size_pk,
            scale_cols,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan.unwrap_or(dummy),
            b_tile_dir.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
            b_x_h64.unwrap_or(dummy),
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 13, 52, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record pure-integer strict dyadic `GEMM` (`StickyAccI64` for `BF16`/`FP16` or isolated
    /// `StickySuperAccI128` for `FP32`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_dyadic_strict(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_gemm_dyadic_strict_ex(
            graph,
            use_fp32_u128,
            is_raw_passthrough,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            None,
            b_x,
            None,
            None,
            None,
            b_csr_ro,
            b_csr_col,
            b_csr_val,
            b_bias,
            b_out,
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2,
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
        )
    }

    /// Record pure-integer strict dyadic `GEMM` with optional `Plane-B` and companion (`scale`/`qzeros`/`g_idx`) bindings.
    #[allow(clippy::too_many_arguments)]
    pub fn record_gemm_dyadic_strict_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        is_raw_passthrough: bool,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: Option<(VkBuffer, u64, u64)>,
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_plane_b: Option<(VkBuffer, u64, u64)>,
        b_x: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_col: Option<(VkBuffer, u64, u64)>,
        b_csr_val: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        ps_sig32: u32,
        ps_exp_flags: u32,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        call_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if use_fp32_u128 {
            "gemm_dyadic_strict_fp32_u128"
        } else {
            "gemm_dyadic_strict_bf16_fp16"
        };
        let has_csr = b_csr_ro.is_some() && b_csr_col.is_some() && b_csr_val.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(has_csr) << 1)
            | (u32::from(b_bias.is_some()) << 2)
            | (u32::from(is_raw_passthrough) << 3)
            | (u32::from(b_scale.is_some()) << 4)
            | (u32::from(b_qzeros.is_some()) << 5)
            | (u32::from(b_g_idx.is_some()) << 6)
            | (u32::from(b_plane_b.is_some()) << 7);
        let push_words: [u32; 10] = [
            ps_sig32,
            ps_exp_flags,
            tensor_scale_s2.to_bits(),
            m,
            n,
            k,
            dtypes_packed,
            call_flags,
            out_row_stride,
            aux_flags,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan.unwrap_or(dummy),
            b_tile_dir.unwrap_or(dummy),
            b_plane_b.unwrap_or(dummy),
            b_x,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_col.unwrap_or(dummy),
            b_csr_val.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 13, 40, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(16),
            m.div_ceil(16),
            1,
        )
    }

    /// Optional pure-integer load-time `[16 x 64]` linear tile staging (`stage_tile_to_linear`).
    pub fn launch_stage_tile_to_linear(
        &self,
        b_src: &VulkanDeviceBuffer,
        b_dst: &VulkanDeviceBuffer,
        m: u32,
        k: u32,
        elem_bytes: u32,
        direction: u32,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let m_pad = m.div_ceil(16) * 16;
        let k_pad = k.div_ceil(64) * 64;
        let total_words = (m_pad * k_pad * elem_bytes).div_ceil(4);
        let gx = total_words.div_ceil(self.compiled_local_size_x());
        let push_words: [u32; 4] = [m, k, elem_bytes, direction];
        let bindings = [Self::buf_binding(b_src), Self::buf_binding(b_dst)];
        self.dispatch_compute_sync(
            "stage_tile_to_linear",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )
    }

    // =========================================================================
    // Phase V.4 Two-Plane `LPB7` `ExactFunnel` & `O(1)` Embed Gather Recorders
    // =========================================================================

    /// Record `O(1)` `RawPassthrough` embedding gather (`embed_gather_raw`) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_embed_gather_raw(
        &self,
        graph: &mut VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        b_raw_w: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_embed_gather_raw_chunk(
            graph,
            b_ids,
            b_raw_w,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_bias,
            b_out,
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            gidx_g16,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            0,
            0,
        )
    }

    /// Record `O(1)` `RawPassthrough` embedding gather for row slice `[row_offset .. row_offset + v_rows)`
    /// of a `total_v_rows` multi-chunk vocabulary (`0, 0` for single-chunk).
    #[allow(clippy::too_many_arguments)]
    pub fn record_embed_gather_raw_chunk(
        &self,
        graph: &mut VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        b_raw_w: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        self.record_embed_gather_raw_chunk_with_pipe(
            graph,
            None,
            b_ids,
            b_raw_w,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_bias,
            b_out,
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            gidx_g16,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            row_offset,
            total_v_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_embed_gather_raw_chunk_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_ids: (VkBuffer, u64, u64),
        b_raw_w: (VkBuffer, u64, u64),
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        if v_rows == 0 || k_cols == 0 || n_tokens == 0 {
            return Ok(());
        }
        let aux_flags = u32::from(b_scale.is_some())
            | (u32::from(b_qzeros.is_some()) << 1)
            | (u32::from(b_g_idx.is_some()) << 2)
            | (u32::from(b_bias.is_some()) << 3)
            | (u32::from(gidx_g16) << 4);
        let push_words: [u32; 13] = [
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            aux_flags,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            row_offset,
            total_v_rows,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_ids,
            b_raw_w,
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let out_dt = ((dtypes_packed >> 8) & 0xFF) as u8;
        let k_work = if out_dt == LSI4_DTYPE_F32 || (out_row_stride & 1) != 0 || (k_cols & 1) != 0 {
            k_cols
        } else {
            k_cols / 2
        };
        let gx = k_work.div_ceil(self.compiled_local_size_x());
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("embed_gather_raw");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("embed_gather_raw", 7, 52, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        }
    }

    /// Record `O(1)` compressed Version 0.3 swizzled (+ optional `LPB7` `Plane-B`, `CSR`, `H_64`/`K_16`)
    /// embedding gather (`embed_gather_v3`) into `graph` (`0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_embed_gather_v3(
        &self,
        graph: &mut VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_plane_b: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_ck: Option<(VkBuffer, u64, u64)>,
        b_csr_cv: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
        transform_kind: u32,
        sign_seed_u64: u64,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        self.record_embed_gather_v3_chunk(
            graph,
            b_ids,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_plane_b,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_csr_ro,
            b_csr_ck,
            b_csr_cv,
            b_bias,
            b_out,
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            gidx_g16,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            transform_kind,
            sign_seed_u64,
            plane_b_byte_len,
            0,
            0,
        )
    }

    /// Record `O(1)` compressed Version 0.3 embedding gather (`embed_gather_v3`) for row slice
    /// `[row_offset .. row_offset + v_rows)` of a `total_v_rows` multi-chunk vocabulary.
    #[allow(clippy::too_many_arguments)]
    pub fn record_embed_gather_v3_chunk(
        &self,
        graph: &mut VulkanCommandGraph,
        b_ids: (VkBuffer, u64, u64),
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_plane_b: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_ck: Option<(VkBuffer, u64, u64)>,
        b_csr_cv: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
        transform_kind: u32,
        sign_seed_u64: u64,
        plane_b_byte_len: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        self.record_embed_gather_v3_chunk_with_pipe(
            graph,
            None,
            b_ids,
            b_planes,
            b_mc_plan,
            b_tile_dir,
            b_plane_b,
            b_scale,
            b_qzeros,
            b_g_idx,
            b_csr_ro,
            b_csr_ck,
            b_csr_cv,
            b_bias,
            b_out,
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            gidx_g16,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            transform_kind,
            sign_seed_u64,
            plane_b_byte_len,
            row_offset,
            total_v_rows,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_embed_gather_v3_chunk_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_ids: (VkBuffer, u64, u64),
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_tile_dir: Option<(VkBuffer, u64, u64)>,
        b_plane_b: Option<(VkBuffer, u64, u64)>,
        b_scale: Option<(VkBuffer, u64, u64)>,
        b_qzeros: Option<(VkBuffer, u64, u64)>,
        b_g_idx: Option<(VkBuffer, u64, u64)>,
        b_csr_ro: Option<(VkBuffer, u64, u64)>,
        b_csr_ck: Option<(VkBuffer, u64, u64)>,
        b_csr_cv: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        gidx_g16: bool,
        scale_cfg: u32,
        group_size_pk: u32,
        scale_cols: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        out_row_stride: u32,
        transform_kind: u32,
        sign_seed_u64: u64,
        plane_b_byte_len: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        if v_rows == 0 || k_cols == 0 || n_tokens == 0 {
            return Ok(());
        }
        let has_csr = b_csr_ro.is_some() && b_csr_ck.is_some() && b_csr_cv.is_some();
        let aux_flags = u32::from(b_tile_dir.is_some())
            | (u32::from(b_plane_b.is_some() && plane_b_byte_len >= 16) << 1)
            | (u32::from(b_scale.is_some()) << 2)
            | (u32::from(b_qzeros.is_some()) << 3)
            | (u32::from(b_g_idx.is_some()) << 4)
            | (u32::from(has_csr) << 5)
            | (u32::from(b_bias.is_some()) << 6)
            | (u32::from(gidx_g16) << 7);
        let push_words: [u32; 17] = [
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            aux_flags,
            scale_cfg,
            group_size_pk,
            scale_cols,
            tot_sig32,
            tot_exp_flags,
            out_row_stride,
            transform_kind,
            (sign_seed_u64 & 0xFFFF_FFFF) as u32,
            (sign_seed_u64 >> 32) as u32,
            plane_b_byte_len,
            row_offset,
            total_v_rows,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_ids,
            b_planes,
            b_mc_plan,
            b_tile_dir.unwrap_or(dummy),
            b_plane_b.unwrap_or(dummy),
            b_scale.unwrap_or(dummy),
            b_qzeros.unwrap_or(dummy),
            b_g_idx.unwrap_or(dummy),
            b_csr_ro.unwrap_or(dummy),
            b_csr_ck.unwrap_or(dummy),
            b_csr_cv.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let num_b64 = k_cols.div_ceil(64);
        let blks_per_wg = (self.compiled_local_size_x() / 64).max(1);
        let gx = num_b64.div_ceil(blks_per_wg);
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("embed_gather_v3");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("embed_gather_v3", 13, 68, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        }
    }

    /// Record stripped 4-binding `O(1)` unit-scale pure `block64` `CLZ_KB1` embedding gather
    /// (`embed_gather_block64_fast`) for row slice `[row_offset .. row_offset + v_rows)`.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_embed_gather_block64_fast_chunk(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_ids: (VkBuffer, u64, u64),
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        v_rows: u32,
        k_cols: u32,
        n_tokens: u32,
        dtypes_packed: u32,
        out_row_stride: u32,
        row_offset: u32,
        total_v_rows: u32,
    ) -> Result<(), String> {
        if v_rows == 0 || k_cols == 0 || n_tokens == 0 {
            return Ok(());
        }
        let push_words: [u32; 7] = [
            v_rows,
            k_cols,
            n_tokens,
            dtypes_packed,
            out_row_stride,
            row_offset,
            total_v_rows,
        ];
        let bindings = [b_ids, b_planes, b_mc_plan, b_out];
        let num_b64 = k_cols.div_ceil(64);
        let blks_per_wg = (self.compiled_local_size_x() / 64).max(1);
        let gx = num_b64.div_ceil(blks_per_wg);
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("embed_gather_block64_fast");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("embed_gather_block64_fast", 4, 28, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                gx,
                n_tokens,
                1,
            )
        }
    }

    /// Record stripped 5-binding desktop Wave32 `ExactFunnel` `Pass-1` `subfmt 7 + EXP8_16` `N = 1`
    /// screening (`funnel_pass1_sub7_n1_tier_b`, `16 B` PC, `1,568 B` shmem).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass1_sub7_n1(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_scores: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        m: u32,
        k: u32,
        dtypes_packed: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let push_words: [u32; 4] = [m, k, dtypes_packed, out_row_stride];
        let bindings = [b_planes, b_mc_plan, b_x, b_scores, b_out];
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("funnel_pass1_sub7_n1_tier_b");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                1,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("funnel_pass1_sub7_n1_tier_b", 5, 16, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                1,
                1,
            )
        }
    }

    /// Record stripped 5-binding batched (`N <= 16` Tier A `SINT8 CoopMat` or `N <= 8` Tier B/C)
    /// `ExactFunnel` `Pass-1` `subfmt 7 + EXP8_16` single-read `Plane-A` screening
    /// (`funnel_pass1_sub7_batch_tier_{a,b,c}`, `20 B` PC, `<= 16,384 B` shmem, `0` `OpTypeFloat`).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass1_sub7_batch(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_scores: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let use_tier_a = n >= 4 && self.can_use_tier_a_int8();
        let (ep, coop_shape, gy) = if use_tier_a {
            (
                "funnel_pass1_sub7_batch_tier_a",
                self.profile.coop_int8_shape,
                n.div_ceil(16),
            )
        } else if self.use_int_dot_decode() {
            ("funnel_pass1_sub7_batch_tier_b", None, n.div_ceil(8))
        } else {
            ("funnel_pass1_sub7_batch_tier_c", None, n.div_ceil(8))
        };
        let push_words: [u32; 5] = [m, n, k, dtypes_packed, out_row_stride];
        let bindings = [b_planes, b_mc_plan, b_x, b_scores, b_out];
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry(ep);
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                gy,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline(ep, 5, 20, coop_shape)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                gy,
                1,
            )
        }
    }

    /// Record `ExactFunnel` `Pass-1` coarse `subfmt 7` `Plane-A` screening for single-token `N = 1`
    /// (`funnel_pass1_n1_{tier_b,tier_c}`, `0` `u128`, `0` float ops, `StickyAccI64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass1_n1(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_scores: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        s2_sig32: u32,
        s2_exp_flags: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        bias_inv_ps_bits: u32,
        m: u32,
        k: u32,
        dtypes_packed: u32,
        accumulate: bool,
        out_row_stride: u32,
    ) -> Result<(), String> {
        self.record_funnel_pass1_n1_with_pipe(
            graph,
            None,
            b_planes,
            b_mc_plan,
            b_x,
            b_row_scale,
            b_bias,
            b_scores,
            b_out,
            s2_sig32,
            s2_exp_flags,
            tot_sig32,
            tot_exp_flags,
            bias_inv_ps_bits,
            m,
            k,
            dtypes_packed,
            accumulate,
            out_row_stride,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass1_n1_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_scores: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        s2_sig32: u32,
        s2_exp_flags: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        bias_inv_ps_bits: u32,
        m: u32,
        k: u32,
        dtypes_packed: u32,
        accumulate: bool,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || k == 0 {
            return Ok(());
        }
        let entrypoint = if self.use_int_dot_decode() {
            "funnel_pass1_n1_tier_b"
        } else {
            "funnel_pass1_n1_tier_c"
        };
        let aux_flags = u32::from(b_row_scale.is_some())
            | (u32::from(b_bias.is_some()) << 1)
            | (u32::from(accumulate) << 2);
        let push_words: [u32; 11] = [
            s2_sig32,
            s2_exp_flags,
            tot_sig32,
            tot_exp_flags,
            bias_inv_ps_bits,
            m,
            1,
            k,
            dtypes_packed,
            aux_flags,
            out_row_stride,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_row_scale.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_scores,
            b_out,
        ];
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry(entrypoint);
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                1,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline(entrypoint, 7, 44, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                m.div_ceil(16),
                1,
                1,
            )
        }
    }

    /// Record `ExactFunnel` `Pass-1` batched `subfmt 7` `Plane-A` screening for `N >= 1`
    /// (`funnel_pass1_batched_{tier_a,tier_b,tier_c}`, `0` `u128`, `0` float ops, `StickyAccI64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass1_batched(
        &self,
        graph: &mut VulkanCommandGraph,
        b_planes: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_scores: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        s2_sig32: u32,
        s2_exp_flags: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        bias_inv_ps_bits: u32,
        m: u32,
        n: u32,
        k: u32,
        dtypes_packed: u32,
        accumulate: bool,
        out_row_stride: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = if self.can_use_tier_a_int8() {
            ("funnel_pass1_batched_tier_a", self.profile.coop_int8_shape)
        } else if self.use_int_dot_prefill() {
            ("funnel_pass1_batched_tier_b", None)
        } else {
            ("funnel_pass1_batched_tier_c", None)
        };
        let aux_flags = u32::from(b_row_scale.is_some())
            | (u32::from(b_bias.is_some()) << 1)
            | (u32::from(accumulate) << 2);
        let push_words: [u32; 11] = [
            s2_sig32,
            s2_exp_flags,
            tot_sig32,
            tot_exp_flags,
            bias_inv_ps_bits,
            m,
            n,
            k,
            dtypes_packed,
            aux_flags,
            out_row_stride,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_mc_plan,
            b_x,
            b_row_scale.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_scores,
            b_out,
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 7, 44, coop_shape)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            n.div_ceil(32),
            m.div_ceil(32),
            1,
        )
    }

    /// Record `ExactFunnel` `Pass-2A` certified L2 norm, lower-bound max reduction, and
    /// self-resetting acquire-release atomic arrival counter (`0` `vkCmdFillBuffer`, `0` `u128`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass2_norm_max(
        &self,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_scores: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_wg_partials: (VkBuffer, u64, u64),
        b_wg_counter: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        k: u32,
        act_dtype: u32,
        inv_ps_abs_bits: u32,
    ) -> Result<(), String> {
        self.record_funnel_pass2_norm_max_with_pipe(
            graph,
            None,
            b_x,
            b_scores,
            b_row_err,
            b_wg_partials,
            b_wg_counter,
            b_x_norm,
            b_max_lb,
            b_n_surv,
            m,
            n,
            k,
            act_dtype,
            inv_ps_abs_bits,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass2_norm_max_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_x: (VkBuffer, u64, u64),
        b_scores: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_wg_partials: (VkBuffer, u64, u64),
        b_wg_counter: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        k: u32,
        act_dtype: u32,
        inv_ps_abs_bits: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let g_wgs = m.div_ceil(1024).clamp(1, 64);
        let push_words: [u32; 5] = [m, n, k, act_dtype, inv_ps_abs_bits];
        let bindings = [
            b_x,
            b_scores,
            b_row_err,
            b_wg_partials,
            b_wg_counter,
            b_x_norm,
            b_max_lb,
            b_n_surv,
        ];
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("funnel_pass2_norm_max");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                g_wgs,
                n,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("funnel_pass2_norm_max", 8, 20, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                g_wgs,
                n,
                1,
            )
        }
    }

    /// Record `ExactFunnel` `Pass-2B` pure-integer survivor filtering and subgroup-agnostic ballot
    /// compaction (`funnel_pass2_mark_surv`, `0` `u128`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass2_mark_surv(
        &self,
        graph: &mut VulkanCommandGraph,
        b_scores: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        surv_cap: u32,
    ) -> Result<(), String> {
        self.record_funnel_pass2_mark_surv_with_pipe(
            graph,
            None,
            b_scores,
            b_row_err,
            b_x_norm,
            b_max_lb,
            b_surv_idx,
            b_n_surv,
            m,
            n,
            surv_cap,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass2_mark_surv_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_scores: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        surv_cap: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || surv_cap == 0 {
            return Ok(());
        }
        let g_wgs = m.div_ceil(1024).clamp(1, 64);
        let push_words: [u32; 3] = [m, n, surv_cap];
        let bindings = [
            b_scores,
            b_row_err,
            b_x_norm,
            b_max_lb,
            b_surv_idx,
            b_n_surv,
        ];
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("funnel_pass2_mark_surv");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                g_wgs,
                n,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("funnel_pass2_mark_surv", 6, 12, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                g_wgs,
                n,
                1,
            )
        }
    }

    /// Record `ExactFunnel` `Pass-3` pure-integer `LPB7` replay (`0` `OpTypeFloat`;
    /// `StickyAccI64` / `0` `u128` for `BF16`/`FP16`/`FP8` vs isolated `StickySuperAccI128` strictly for `FP32`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass3_exact(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        tot_sig32: u32,
        tot_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        dtypes_packed: u32,
        row_sc_dt: u32,
        accumulate: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        self.record_funnel_pass3_exact_ex(
            graph,
            use_fp32_u128,
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_x,
            b_surv_idx,
            b_n_surv,
            b_row_scale,
            b_bias,
            b_out,
            tot_sig32,
            tot_exp_flags,
            m,
            n,
            k,
            surv_cap,
            dtypes_packed,
            row_sc_dt,
            accumulate,
            false,
            out_row_stride,
            plane_b_byte_len,
        )
    }

    /// Record `ExactFunnel` `Pass-3` pure-integer `LPB7` replay in either survivor mode
    /// (`dense_all_rows = false`, `EmbedOrTiedLmHead`) or single-launch Dense `Pass-3`
    /// (`dense_all_rows = true`, `LinearWeight2D` across all `[0..M)` rows with `0` `Pass-1`/`2`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_funnel_pass3_exact_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        tot_sig32: u32,
        tot_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        dtypes_packed: u32,
        row_sc_dt: u32,
        accumulate: bool,
        dense_all_rows: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        self.record_funnel_pass3_exact_ex_with_pipe(
            graph,
            None,
            use_fp32_u128,
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_x,
            b_surv_idx,
            b_n_surv,
            b_row_scale,
            b_bias,
            b_out,
            tot_sig32,
            tot_exp_flags,
            m,
            n,
            k,
            surv_cap,
            dtypes_packed,
            row_sc_dt,
            accumulate,
            dense_all_rows,
            out_row_stride,
            plane_b_byte_len,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass3_exact_ex_with_pipe(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        use_fp32_u128: bool,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        tot_sig32: u32,
        tot_exp_flags: u32,
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        dtypes_packed: u32,
        row_sc_dt: u32,
        accumulate: bool,
        dense_all_rows: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 || (!dense_all_rows && surv_cap == 0) {
            return Ok(());
        }
        let entrypoint = if use_fp32_u128 {
            "funnel_pass3_fp32_u128"
        } else {
            "funnel_pass3_i64"
        };
        let aux_flags = u32::from(b_row_scale.is_some())
            | (u32::from(b_bias.is_some()) << 1)
            | (u32::from(accumulate) << 2)
            | (u32::from(dense_all_rows) << 3)
            | ((row_sc_dt & 0xFF) << 8);
        let push_words: [u32; 10] = [
            tot_sig32,
            tot_exp_flags,
            m,
            n,
            k,
            surv_cap,
            dtypes_packed,
            aux_flags,
            out_row_stride,
            plane_b_byte_len,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_x,
            b_surv_idx,
            b_n_surv,
            b_row_scale.unwrap_or(dummy),
            b_bias.unwrap_or(dummy),
            b_out,
        ];
        let grid_x = (if dense_all_rows { m } else { surv_cap }).clamp(1, 512);
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry(entrypoint);
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                grid_x,
                n,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline(entrypoint, 9, 40, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                grid_x,
                n,
                1,
            )
        }
    }

    /// Record stripped 7-binding desktop Wave32 `ExactFunnel` `Pass-3` `subfmt 7 + LPB7` `W16`
    /// replay (`funnel_pass3_sub7_w16_i64`, `0` `OpTypeFloat`, `32 B` PC, `1,380 B` shmem).
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_funnel_pass3_sub7_w16_i64(
        &self,
        graph: &mut VulkanCommandGraph,
        pipe_opt: Option<&VulkanComputePipeline>,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        act_dtype: u8,
        out_dtype: u8,
        native_dtype: u8,
        dense_all_rows: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 || (!dense_all_rows && surv_cap == 0) {
            return Ok(());
        }
        let dtypes_packed = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((native_dtype as u32) << 16);
        let aux_flags = u32::from(dense_all_rows) << 3;
        let push_words: [u32; 8] = [
            m,
            n,
            k,
            surv_cap,
            dtypes_packed,
            aux_flags,
            out_row_stride,
            plane_b_byte_len,
        ];
        let bindings = [
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_x,
            b_surv_idx,
            b_n_surv,
            b_out,
        ];
        let grid_x = (if dense_all_rows { m } else { surv_cap }).clamp(1, 512);
        if let Some(pipe) = pipe_opt {
            self.record_compute_telemetry("funnel_pass3_sub7_w16_i64");
            graph.cmd_dispatch_compute(
                pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                grid_x,
                n,
                1,
            )
        } else {
            let pipe = self.load_linear_pipeline("funnel_pass3_sub7_w16_i64", 7, 32, None)?;
            graph.cmd_dispatch_compute(
                &pipe,
                &bindings,
                bytemuck::cast_slice(&push_words),
                grid_x,
                n,
                1,
            )
        }
    }

    /// Record the complete 3-pass `ExactFunnel` pipeline (`Pass-1 -> Pass-2A -> Pass-2B -> Pass-3`)
    /// into a reusable `VulkanCommandGraph` with **`0` `vkCmdFillBuffer` calls** and **`0` host syncs**.
    #[allow(clippy::too_many_arguments)]
    pub fn record_exact_funnel_pipeline(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_scores: (VkBuffer, u64, u64),
        b_wg_partials: (VkBuffer, u64, u64),
        b_wg_counter: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        s2_sig32: u32,
        s2_exp_flags: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        bias_inv_ps_bits: u32,
        inv_ps_abs_bits: u32,
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        act_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        native_dtype: u8,
        row_sc_dtype: u8,
        accumulate: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        self.record_exact_funnel_pipeline_role(
            graph,
            use_fp32_u128,
            true,
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_row_err,
            b_x,
            b_row_scale,
            b_bias,
            b_scores,
            b_wg_partials,
            b_wg_counter,
            b_x_norm,
            b_max_lb,
            b_surv_idx,
            b_n_surv,
            b_out,
            s2_sig32,
            s2_exp_flags,
            tot_sig32,
            tot_exp_flags,
            bias_inv_ps_bits,
            inv_ps_abs_bits,
            m,
            n,
            k,
            surv_cap,
            act_dtype,
            out_dtype,
            bias_dtype,
            native_dtype,
            row_sc_dtype,
            accumulate,
            out_row_stride,
            plane_b_byte_len,
        )
    }

    /// Record either 3-pass Cauchy-Schwarz `ExactFunnel` (`is_vocab_head = true`) or single-launch
    /// Dense `Pass-3` `ExactFunnel` (`is_vocab_head = false`, skipping `Pass-1` & `Pass-2` on `LinearWeight2D`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_exact_funnel_pipeline_role(
        &self,
        graph: &mut VulkanCommandGraph,
        use_fp32_u128: bool,
        is_vocab_head: bool,
        b_planes: (VkBuffer, u64, u64),
        b_plane_b: (VkBuffer, u64, u64),
        b_mc_plan: (VkBuffer, u64, u64),
        b_row_err: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_row_scale: Option<(VkBuffer, u64, u64)>,
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_scores: (VkBuffer, u64, u64),
        b_wg_partials: (VkBuffer, u64, u64),
        b_wg_counter: (VkBuffer, u64, u64),
        b_x_norm: (VkBuffer, u64, u64),
        b_max_lb: (VkBuffer, u64, u64),
        b_surv_idx: (VkBuffer, u64, u64),
        b_n_surv: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        s2_sig32: u32,
        s2_exp_flags: u32,
        tot_sig32: u32,
        tot_exp_flags: u32,
        bias_inv_ps_bits: u32,
        inv_ps_abs_bits: u32,
        m: u32,
        n: u32,
        k: u32,
        surv_cap: u32,
        act_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        native_dtype: u8,
        row_sc_dtype: u8,
        accumulate: bool,
        out_row_stride: u32,
        plane_b_byte_len: u32,
    ) -> Result<(), String> {
        let p1_dtypes_pk = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((bias_dtype as u32) << 16)
            | ((row_sc_dtype as u32) << 24);
        let p3_dtypes_pk = (act_dtype as u32)
            | ((out_dtype as u32) << 8)
            | ((bias_dtype as u32) << 16)
            | ((native_dtype as u32) << 24);
        let use_fp32_u128_eff =
            use_fp32_u128 || matches!(native_dtype, LSI4_DTYPE_F32 | LSI4_DTYPE_F64);
        if !is_vocab_head {
            return self.record_funnel_pass3_exact_ex(
                graph,
                use_fp32_u128_eff,
                b_planes,
                b_plane_b,
                b_mc_plan,
                b_x,
                b_surv_idx,
                b_n_surv,
                b_row_scale,
                b_bias,
                b_out,
                tot_sig32,
                tot_exp_flags,
                m,
                n,
                k,
                surv_cap,
                p3_dtypes_pk,
                row_sc_dtype as u32,
                accumulate,
                true,
                out_row_stride,
                plane_b_byte_len,
            );
        }
        if n <= 1 {
            self.record_funnel_pass1_n1(
                graph,
                b_planes,
                b_mc_plan,
                b_x,
                b_row_scale,
                b_bias,
                b_scores,
                b_out,
                s2_sig32,
                s2_exp_flags,
                tot_sig32,
                tot_exp_flags,
                bias_inv_ps_bits,
                m,
                k,
                p1_dtypes_pk,
                accumulate,
                out_row_stride,
            )?;
        } else {
            self.record_funnel_pass1_batched(
                graph,
                b_planes,
                b_mc_plan,
                b_x,
                b_row_scale,
                b_bias,
                b_scores,
                b_out,
                s2_sig32,
                s2_exp_flags,
                tot_sig32,
                tot_exp_flags,
                bias_inv_ps_bits,
                m,
                n,
                k,
                p1_dtypes_pk,
                accumulate,
                out_row_stride,
            )?;
        }
        graph.cmd_barrier_compute_rw();
        self.record_funnel_pass2_norm_max(
            graph,
            b_x,
            b_scores,
            b_row_err,
            b_wg_partials,
            b_wg_counter,
            b_x_norm,
            b_max_lb,
            b_n_surv,
            m,
            n,
            k,
            act_dtype as u32,
            inv_ps_abs_bits,
        )?;
        graph.cmd_barrier_compute_rw();
        self.record_funnel_pass2_mark_surv(
            graph,
            b_scores,
            b_row_err,
            b_x_norm,
            b_max_lb,
            b_surv_idx,
            b_n_surv,
            m,
            n,
            surv_cap,
        )?;
        graph.cmd_barrier_compute_rw();
        self.record_funnel_pass3_exact_ex(
            graph,
            use_fp32_u128_eff,
            b_planes,
            b_plane_b,
            b_mc_plan,
            b_x,
            b_surv_idx,
            b_n_surv,
            b_row_scale,
            b_bias,
            b_out,
            tot_sig32,
            tot_exp_flags,
            m,
            n,
            k,
            surv_cap,
            p3_dtypes_pk,
            row_sc_dtype as u32,
            accumulate,
            false,
            out_row_stride,
            plane_b_byte_len,
        )
    }

    // ========================================================================
    // Phase V.5: Pure-Integer Conv1d/2d/3d & 4-Launch Grouped 2D/3D MoE Recorders
    // ========================================================================

    /// Load a MoE compute pipeline selecting `"full"` (`LSI4_VK_USE_BDA=1`, `6` bindings) when
    /// `self.profile.use_bda` is active, or `"core13"` (`LSI4_VK_USE_BDA=0`, `7` bindings) otherwise.
    fn load_moe_pipeline(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
        coop_shape: Option<CoopMatShape>,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        let suffix = if self.profile.use_bda { "full" } else { "core13" };
        let mut spec = VulkanSpecConstants::from_profile(&self.profile);
        if let Some(fx) = Self::fixed_entrypoint_local_size_x(entrypoint) {
            spec = spec.with_local_size_x(fx);
        }
        let pipe = if let Some(sh) = coop_shape {
            spec.cm_m = sh.m;
            spec.cm_n = sh.n;
            spec.cm_k = sh.k;
            self.pipeline_cache.load_entrypoint_pipeline_ex(
                entrypoint,
                "full",
                storage_binding_count,
                push_constant_bytes,
                Some(spec),
            )?
        } else {
            self.pipeline_cache.load_entrypoint_pipeline_ex(
                entrypoint,
                suffix,
                storage_binding_count,
                push_constant_bytes,
                Some(spec),
            )?
        };
        self.record_compute_telemetry(entrypoint);
        Ok(pipe)
    }

    /// Record pure-integer zero-float `Conv1d`/`2d`/`3d` `im2col` (`conv3d_im2col_{b16,b32}.comp`)
    /// into `graph` (`120 B` push constants, `0` `OpTypeFloat`, `umulExtended` exact divmod).
    #[allow(clippy::too_many_arguments)]
    pub fn record_conv3d_im2col(
        &self,
        graph: &mut VulkanCommandGraph,
        is_b32: bool,
        b_x: (VkBuffer, u64, u64),
        b_col: (VkBuffer, u64, u64),
        p: &Lsi4Conv3dParams,
    ) -> Result<(), String> {
        let bs_total = p.batch_size.saturating_mul(p.s_out);
        if bs_total == 0 || p.k_patch == 0 || p.g == 0 {
            return Ok(());
        }
        let entrypoint = if is_b32 {
            "conv3d_im2col_b32"
        } else {
            "conv3d_im2col_b16"
        };
        let push_words: [u32; 30] = [
            p.batch_size,
            p.g,
            p.c_in_g,
            p.d_in,
            p.h_in,
            p.w_in,
            p.stride_d,
            p.stride_h,
            p.stride_w,
            p.pad_d,
            p.pad_h,
            p.pad_w,
            p.dil_d,
            p.dil_h,
            p.dil_w,
            p.w_out,
            p.out_hw,
            p.s_out,
            p.k_w,
            p.k_hw,
            p.k_dhw,
            p.k_patch,
            p.in_hw,
            p.in_dhw,
            p.recip_w_out,
            p.recip_out_hw,
            p.recip_s_out,
            p.recip_k_w,
            p.recip_k_hw,
            p.recip_k_dhw,
        ];
        let rows_per_wg: u32 = (self.compiled_local_size_x() / 32).max(1);
        let gx = p.k_patch.div_ceil(32);
        let gy = bs_total.div_ceil(rows_per_wg);
        let gz = p.g;
        let pipe = self.load_linear_pipeline(entrypoint, 2, 120, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_x, b_col],
            bytemuck::cast_slice(&push_words),
            gx,
            gy,
            gz,
        )
    }

    /// Record pure-integer zero-float bank-conflict-free `[32][33]` `NHWC -> NCHW` transpose
    /// (`conv_nhwc_to_nchw_{b16,b32}.comp`) into `graph` (`20 B` push constants, `0` `OpTypeFloat`).
    pub fn record_conv_nhwc_to_nchw(
        &self,
        graph: &mut VulkanCommandGraph,
        is_b32: bool,
        b_src: (VkBuffer, u64, u64),
        b_dst: (VkBuffer, u64, u64),
        p: &Lsi4ConvTransposeParams,
    ) -> Result<(), String> {
        let bg = p.b.saturating_mul(p.g);
        if bg == 0 || p.m_g == 0 || p.s_out == 0 {
            return Ok(());
        }
        let entrypoint = if is_b32 {
            "conv_nhwc_to_nchw_b32"
        } else {
            "conv_nhwc_to_nchw_b16"
        };
        let push_words: [u32; 5] = [p.b, p.g, p.s_out, p.m_g, compute_recip_u32(p.b.max(1))];
        let gx = p.m_g.div_ceil(32);
        let gy = p.s_out.div_ceil(32);
        let gz = bg;
        let pipe = self.load_linear_pipeline(entrypoint, 2, 20, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_src, b_dst],
            bytemuck::cast_slice(&push_words),
            gx,
            gy,
            gz,
        )
    }

    /// Compute tight mathematically exact upper bound on active 16-route worklist tiles for
    /// `num_experts` experts and `total_routes = n_tokens * top_k` routes.
    #[inline]
    pub fn moe_max_active_tiles(num_experts: u32, total_routes: u32) -> u32 {
        total_routes
            .min(num_experts.saturating_add(total_routes / 16))
            .max(1)
    }

    /// Record Launch 1 (`moe_bucket_routes`): device-side token-to-expert bucketing & active tile
    /// compaction with self-resetting atomic counters (`0` host syncs, `0` `vkCmdFillBuffer`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_bucket_routes(
        &self,
        graph: &mut VulkanCommandGraph,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_expert_counts: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
    ) -> Result<(), String> {
        if num_experts == 0 || n_tokens == 0 || top_k == 0 {
            return Ok(());
        }
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let has_weights = u32::from(b_expert_weights.is_some());
        let push_words: [u32; 5] = [
            num_experts,
            n_tokens,
            top_k,
            has_weights,
            compute_recip_u32(top_k.max(1)),
        ];
        let bindings = [
            b_expert_ids,
            b_expert_weights.unwrap_or(dummy),
            b_expert_counts,
            b_sorted_routes,
            b_worklist,
            b_counters,
        ];
        let pipe = self.load_linear_pipeline("moe_bucket_routes", 6, 20, None)?;
        graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), 1, 1, 1)
    }

    /// Record standalone SwiGLU intermediate slicer (`moe_swiglu_slice_i64`) over `StickySplitKPartI64`
    /// gate/up buffers (used when external pre-computed gate/up partials are combined into `inter_buf`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_swiglu_slice_i64(
        &self,
        graph: &mut VulkanCommandGraph,
        b_gate_sticky: (VkBuffer, u64, u64),
        b_up_sticky: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_inter_out: (VkBuffer, u64, u64),
        inter_dim: u32,
        inter_dtype_flags: u32,
        down_scale_inv_bits: u32,
        flags: u32,
        max_active_tiles: u32,
    ) -> Result<(), String> {
        if inter_dim == 0 || max_active_tiles == 0 {
            return Ok(());
        }
        let wg_x: u32 = self.compiled_local_size_x();
        let push_words: [u32; 4] = [inter_dim, inter_dtype_flags, down_scale_inv_bits, flags];
        let bindings = [b_gate_sticky, b_up_sticky, b_worklist, b_counters, b_inter_out];
        let pipe = self.load_linear_pipeline("moe_swiglu_slice_i64", 5, 16, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            inter_dim.div_ceil(wg_x),
            1,
            max_active_tiles,
        )
    }

    /// Select the `(entrypoint, coop_shape)` for Launch 2 (`is_down == false`) or Launch 3
    /// (`is_down == true`) based on `VulkanMoeFamily`, `use_n1`, `uni_fast`, and the active
    /// `VulkanExecProfile`.
    fn select_moe_compute_entrypoint(
        &self,
        family: VulkanMoeFamily,
        use_n1: bool,
        is_down: bool,
        uni_fast: bool,
    ) -> (&'static str, Option<CoopMatShape>) {
        let use_bda = self.profile.use_bda;
        let is_16x16x16 = |opt: Option<CoopMatShape>| {
            opt.filter(|s| s.m == 16 && s.n == 16 && s.k == 16)
        };
        match (family, use_n1, is_down, uni_fast) {
            (VulkanMoeFamily::Bf16Fast, true, false, true) => ("moe_bf16_gate_up_n1", None),
            (VulkanMoeFamily::Bf16Fast, true, false, false) => ("moe_bf16_gate_up_n1_generic", None),
            (VulkanMoeFamily::Bf16Fast, true, true, true) => ("moe_bf16_down_n1", None),
            (VulkanMoeFamily::Bf16Fast, true, true, false) => ("moe_bf16_down_n1_generic", None),
            (VulkanMoeFamily::Bf16Fast, false, false, _) => {
                if use_bda && self.profile.prefill_bf16_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_bf16_shape) {
                        return ("moe_bf16_gate_up_tier_a", Some(sh));
                    }
                }
                ("moe_bf16_gate_up_portable", None)
            }
            (VulkanMoeFamily::Bf16Fast, false, true, _) => {
                if use_bda && self.profile.prefill_bf16_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_bf16_shape) {
                        return ("moe_bf16_down_tier_a", Some(sh));
                    }
                }
                ("moe_bf16_down_portable", None)
            }
            (VulkanMoeFamily::Fp16Fast, true, false, true) => ("moe_fp16_gate_up_n1", None),
            (VulkanMoeFamily::Fp16Fast, true, false, false) => ("moe_fp16_gate_up_n1_generic", None),
            (VulkanMoeFamily::Fp16Fast, true, true, true) => ("moe_fp16_down_n1", None),
            (VulkanMoeFamily::Fp16Fast, true, true, false) => ("moe_fp16_down_n1_generic", None),
            (VulkanMoeFamily::Fp16Fast, false, false, _) => {
                if use_bda && self.profile.prefill_fp16_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_fp16_shape) {
                        return ("moe_fp16_gate_up_tier_a", Some(sh));
                    }
                }
                ("moe_fp16_gate_up_portable", None)
            }
            (VulkanMoeFamily::Fp16Fast, false, true, _) => {
                if use_bda && self.profile.prefill_fp16_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_fp16_shape) {
                        return ("moe_fp16_down_tier_a", Some(sh));
                    }
                }
                ("moe_fp16_down_portable", None)
            }
            (VulkanMoeFamily::IntQuant, true, false, _) => {
                if self.profile.decode_tier == VulkanTier::TierC {
                    ("moe_int_dot_gate_up_tier_c", None)
                } else {
                    ("moe_int_dot_gate_up_tier_b", None)
                }
            }
            (VulkanMoeFamily::IntQuant, true, true, _) => {
                if self.profile.decode_tier == VulkanTier::TierC {
                    ("moe_int_dot_down_tier_c", None)
                } else {
                    ("moe_int_dot_down_tier_b", None)
                }
            }
            (VulkanMoeFamily::IntQuant, false, false, _) => {
                if use_bda && self.profile.prefill_int_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_int8_shape) {
                        return ("moe_int_gate_up_tier_a", Some(sh));
                    }
                }
                if self.profile.prefill_int_tier == VulkanTier::TierC
                    || self.profile.decode_tier == VulkanTier::TierC
                {
                    ("moe_int_gate_up_tier_c", None)
                } else {
                    ("moe_int_gate_up_tier_b", None)
                }
            }
            (VulkanMoeFamily::IntQuant, false, true, _) => {
                if use_bda && self.profile.prefill_int_tier == VulkanTier::TierA {
                    if let Some(sh) = is_16x16x16(self.profile.coop_int8_shape) {
                        return ("moe_int_down_tier_a", Some(sh));
                    }
                }
                if self.profile.prefill_int_tier == VulkanTier::TierC
                    || self.profile.decode_tier == VulkanTier::TierC
                {
                    ("moe_int_down_tier_c", None)
                } else {
                    ("moe_int_down_tier_b", None)
                }
            }
            (VulkanMoeFamily::StrictI64, _, false, _) => ("moe_strict_gate_up_i64", None),
            (VulkanMoeFamily::StrictI64, _, true, _) => ("moe_strict_down_i64", None),
            (VulkanMoeFamily::StrictU128, _, false, _) => ("moe_strict_gate_up_u128", None),
            (VulkanMoeFamily::StrictU128, _, true, _) => ("moe_strict_down_u128", None),
            (VulkanMoeFamily::Fp32U128, true, false, _) => ("moe_fp32_dot_gate_up", None),
            (VulkanMoeFamily::Fp32U128, true, true, _) => ("moe_fp32_dot_down", None),
            (VulkanMoeFamily::Fp32U128, false, false, _) => ("moe_strict_gate_up_u128", None),
            (VulkanMoeFamily::Fp32U128, false, true, _) => ("moe_strict_down_u128", None),
        }
    }

    /// Record Launch 2 (fused `gate + up + hazard-free SwiGLU -> inter_buf`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_gate_up_swiglu(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_act: (VkBuffer, u64, u64),
        b_inter_out: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        inter_dim: u32,
        hidden_dim: u32,
        act_dtype: u32,
        inter_dtype_flags: u32,
        down_scale_bits: u32,
        max_active_tiles: u32,
    ) -> Result<(), String> {
        self.record_moe_gate_up_swiglu_ex(
            graph,
            family,
            use_n1,
            uni_fast,
            b_exp_table,
            b_worklist,
            b_counters,
            b_sorted_routes,
            b_act,
            None,
            b_inter_out,
            b_slab_opt,
            inter_dim,
            hidden_dim,
            act_dtype,
            inter_dtype_flags,
            down_scale_bits,
            max_active_tiles,
        )
    }

    /// Record Launch 2 (fused `gate + up + hazard-free SwiGLU -> inter_buf`) with optional Stage-1
    /// `H_64` sliced activation tiles (`b_act_h64_opt`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_gate_up_swiglu_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_act: (VkBuffer, u64, u64),
        b_act_h64_opt: Option<(VkBuffer, u64, u64)>,
        b_inter_out: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        inter_dim: u32,
        hidden_dim: u32,
        act_dtype: u32,
        inter_dtype_flags: u32,
        down_scale_bits: u32,
        max_active_tiles: u32,
    ) -> Result<(), String> {
        if inter_dim == 0 || hidden_dim == 0 || max_active_tiles == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = self.select_moe_compute_entrypoint(family, use_n1, false, uni_fast);
        let is_int_quant = family == VulkanMoeFamily::IntQuant;
        let call_flags = if is_int_quant && b_act_h64_opt.is_some() {
            1u32 << 4
        } else {
            0u32
        };
        let push_words: [u32; 6] = [
            inter_dim,
            hidden_dim,
            act_dtype,
            inter_dtype_flags,
            down_scale_bits,
            call_flags,
        ];
        let gx = inter_dim.div_ceil(16);
        let gz = max_active_tiles;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        if self.profile.use_bda {
            if is_int_quant {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_inter_out,
                    b_act_h64_opt.unwrap_or(dummy),
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 7, 24, coop_shape)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            } else {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_inter_out,
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 6, 24, coop_shape)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            }
        } else {
            let slab = b_slab_opt.unwrap_or(dummy);
            if is_int_quant {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_inter_out,
                    slab,
                    b_act_h64_opt.unwrap_or(dummy),
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 8, 24, None)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            } else {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_inter_out,
                    slab,
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 7, 24, None)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            }
        }
    }

    /// Record Launch 3 (grouped `down_proj` or single-projection grouped MoE -> `route_sticky_buf` or
    /// direct `y_out` when `VK_MOE_DOWN_DIRECT_WRITE_Y` is set) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_down(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_act: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        out_dim: u32,
        k_dim: u32,
        act_dtype: u32,
        out_dtype_flags: u32,
        call_flags: u32,
        max_active_tiles: u32,
    ) -> Result<(), String> {
        self.record_moe_down_ex(
            graph,
            family,
            use_n1,
            uni_fast,
            b_exp_table,
            b_worklist,
            b_counters,
            b_sorted_routes,
            b_act,
            None,
            b_out,
            b_slab_opt,
            out_dim,
            k_dim,
            act_dtype,
            out_dtype_flags,
            call_flags,
            max_active_tiles,
        )
    }

    /// Record Launch 3 (`down_proj` or single-projection grouped MoE) with optional Stage-1 `H_64`
    /// sliced activation tiles (`b_act_h64_opt`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_down_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_act: (VkBuffer, u64, u64),
        b_act_h64_opt: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        out_dim: u32,
        k_dim: u32,
        act_dtype: u32,
        out_dtype_flags: u32,
        call_flags: u32,
        max_active_tiles: u32,
    ) -> Result<(), String> {
        if out_dim == 0 || k_dim == 0 || max_active_tiles == 0 {
            return Ok(());
        }
        let (entrypoint, coop_shape) = self.select_moe_compute_entrypoint(family, use_n1, true, uni_fast);
        let is_int_quant = family == VulkanMoeFamily::IntQuant;
        let eff_call_flags = call_flags
            | if is_int_quant && b_act_h64_opt.is_some() {
                1u32 << 4
            } else {
                0u32
            };
        let push_words: [u32; 6] = [
            out_dim,
            k_dim,
            act_dtype,
            out_dtype_flags,
            0x3F80_0000u32,
            eff_call_flags,
        ];
        let gx = out_dim.div_ceil(16);
        let gz = max_active_tiles;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        if self.profile.use_bda {
            if is_int_quant {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_out,
                    b_act_h64_opt.unwrap_or(dummy),
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 7, 24, coop_shape)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            } else {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_out,
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 6, 24, coop_shape)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            }
        } else {
            let slab = b_slab_opt.unwrap_or(dummy);
            if is_int_quant {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_out,
                    slab,
                    b_act_h64_opt.unwrap_or(dummy),
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 8, 24, None)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            } else {
                let bindings = [
                    b_exp_table,
                    b_worklist,
                    b_counters,
                    b_sorted_routes,
                    b_act,
                    b_out,
                    slab,
                ];
                let pipe = self.load_moe_pipeline(entrypoint, 7, 24, None)?;
                graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, 1, gz)
            }
        }
    }

    /// Record Launch 4 (`moe_combine_rne`): pure-integer exact weighted combine across `top_k`
    /// routed experts (`StickyAccI32` for `BF16`/`FP16` `top_k <= 8` `TORCH_STAGE_RNE`, `StickyAccI64`
    /// general, `0` `u128`, deterministic smallest-expert-index tie-breaking).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_combine_rne(
        &self,
        graph: &mut VulkanCommandGraph,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_route_sticky: (VkBuffer, u64, u64),
        b_y_out: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        out_dim: u32,
        out_dtype_flags: u32,
    ) -> Result<(), String> {
        if n_tokens == 0 || out_dim == 0 || top_k == 0 {
            return Ok(());
        }
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let has_weights = u32::from(b_expert_weights.is_some());
        let push_words: [u32; 6] = [
            num_experts,
            n_tokens,
            top_k,
            out_dim,
            out_dtype_flags,
            has_weights,
        ];
        let bindings = [
            b_expert_ids,
            b_expert_weights.unwrap_or(dummy),
            b_route_sticky,
            b_y_out,
        ];
        let wg_x: u32 = self.compiled_local_size_x();
        let is_f32_out = (out_dtype_flags & 0xFF) == LSI4_DTYPE_F32 as u32;
        let elems_per_tok = if is_f32_out {
            out_dim
        } else {
            out_dim.div_ceil(2)
        };
        let gx = elems_per_tok.div_ceil(wg_x);
        let pipe = self.load_linear_pipeline("moe_combine_rne", 4, 24, None)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            n_tokens,
            1,
        )
    }

    /// Record the complete 4-launch grouped `MoE` `SwiGLU` pipeline (`Launch 1 -> Launch 2 ->
    /// Launch 3 -> Launch 4`) into one reusable `VulkanCommandGraph` (`0` `vkCmdFillBuffer`, `0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_4launch_pipeline(
        &self,
        graph: &mut VulkanCommandGraph,
        gu_family: VulkanMoeFamily,
        down_family: VulkanMoeFamily,
        use_n1: bool,
        gu_uni_fast: bool,
        down_uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_expert_counts: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_inter: (VkBuffer, u64, u64),
        b_route_sticky: (VkBuffer, u64, u64),
        b_y_out: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        inter_dim: u32,
        hidden_dim: u32,
        act_dtype: u8,
        inter_dtype_flags: u32,
        out_dtype_flags: u32,
        down_scale_bits: u32,
    ) -> Result<(), String> {
        self.record_moe_4launch_pipeline_ex(
            graph,
            gu_family,
            down_family,
            use_n1,
            gu_uni_fast,
            down_uni_fast,
            b_exp_table,
            b_slab_opt,
            b_expert_ids,
            b_expert_weights,
            b_expert_counts,
            b_sorted_routes,
            b_worklist,
            b_counters,
            b_x,
            None,
            b_inter,
            None,
            b_route_sticky,
            b_y_out,
            num_experts,
            n_tokens,
            top_k,
            inter_dim,
            hidden_dim,
            act_dtype,
            inter_dtype_flags,
            out_dtype_flags,
            down_scale_bits,
        )
    }

    /// Record the complete 4-launch grouped `MoE` `SwiGLU` pipeline with optional Stage-1 `H_64`
    /// activation slicing (`gu_h64 = Some((b_gu_h64, b_gu_sm, seed, tkind))`,
    /// `down_h64 = Some((b_down_h64, b_down_sm, seed, tkind))`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_4launch_pipeline_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        gu_family: VulkanMoeFamily,
        down_family: VulkanMoeFamily,
        use_n1: bool,
        gu_uni_fast: bool,
        down_uni_fast: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_expert_counts: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        gu_h64: Option<((VkBuffer, u64, u64), Option<(VkBuffer, u64, u64)>, u64, u32)>,
        b_inter: (VkBuffer, u64, u64),
        down_h64: Option<((VkBuffer, u64, u64), Option<(VkBuffer, u64, u64)>, u64, u32)>,
        b_route_sticky: (VkBuffer, u64, u64),
        b_y_out: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        inter_dim: u32,
        hidden_dim: u32,
        act_dtype: u8,
        inter_dtype_flags: u32,
        out_dtype_flags: u32,
        down_scale_bits: u32,
    ) -> Result<(), String> {
        let total_routes = n_tokens.saturating_mul(top_k);
        let max_tiles = Self::moe_max_active_tiles(num_experts, total_routes);
        let scale_unit = down_scale_bits == 0x3F80_0000u32 || down_scale_bits == 0;
        let down_act_dt = if (inter_dtype_flags & 0xFF) == LSI4_DTYPE_F32 as u32 || !scale_unit {
            LSI4_DTYPE_F32 as u32
        } else {
            inter_dtype_flags & 0xFF
        };

        // Launch 1: self-resetting token-to-expert bucketing + worklist compaction.
        self.record_moe_bucket_routes(
            graph,
            b_expert_ids,
            b_expert_weights,
            b_expert_counts,
            b_sorted_routes,
            b_worklist,
            b_counters,
            num_experts,
            n_tokens,
            top_k,
        )?;
        let b_gu_h64_opt = if let Some((b_h64, b_sm, seed, tkind)) = gu_h64 {
            self.record_h64_quant_act_tiles(
                graph,
                b_x,
                None,
                b_sm,
                seed,
                None,
                Some(b_h64),
                None,
                1.0,
                n_tokens,
                hidden_dim,
                act_dtype as u32,
                tkind,
            )?;
            Some(b_h64)
        } else {
            None
        };
        graph.cmd_barrier_compute_rw();

        // Launch 2: fused gate + up + hazard-free SwiGLU -> inter_buf.
        self.record_moe_gate_up_swiglu_ex(
            graph,
            gu_family,
            use_n1,
            gu_uni_fast,
            b_exp_table,
            b_worklist,
            b_counters,
            b_sorted_routes,
            b_x,
            b_gu_h64_opt,
            b_inter,
            b_slab_opt,
            inter_dim,
            hidden_dim,
            act_dtype as u32,
            inter_dtype_flags,
            down_scale_bits,
            max_tiles,
        )?;
        graph.cmd_barrier_compute_rw();

        let b_down_h64_opt = if let Some((b_h64, b_sm, seed, tkind)) = down_h64 {
            self.record_h64_quant_act_tiles(
                graph,
                b_inter,
                None,
                b_sm,
                seed,
                None,
                Some(b_h64),
                None,
                1.0,
                total_routes,
                inter_dim,
                down_act_dt,
                tkind,
            )?;
            graph.cmd_barrier_compute_rw();
            Some(b_h64)
        } else {
            None
        };

        // Launch 3: grouped down_proj -> route_sticky_buf (`16 B` `StickySplitKPartI64` per route).
        self.record_moe_down_ex(
            graph,
            down_family,
            use_n1,
            down_uni_fast,
            b_exp_table,
            b_worklist,
            b_counters,
            b_sorted_routes,
            b_inter,
            b_down_h64_opt,
            b_route_sticky,
            b_slab_opt,
            hidden_dim,
            inter_dim,
            down_act_dt,
            out_dtype_flags,
            0,
            max_tiles,
        )?;
        graph.cmd_barrier_compute_rw();

        // Launch 4: exact pure-integer weighted combine -> y_out (`0` u128, handles masked routes).
        self.record_moe_combine_rne(
            graph,
            b_expert_ids,
            b_expert_weights,
            b_route_sticky,
            b_y_out,
            num_experts,
            n_tokens,
            top_k,
            hidden_dim,
            out_dtype_flags,
        )
    }

    /// Record single-projection grouped `MoE` (or grouped `Conv` `groups > 1` with `direct_y = true`)
    /// into one reusable `VulkanCommandGraph` (`0` `vkCmdFillBuffer`, `0` host syncs).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_grouped_pipeline(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        down_uni_fast: bool,
        direct_y: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_expert_counts: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        b_route_sticky: (VkBuffer, u64, u64),
        b_y_out: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        m_rows: u32,
        k_cols: u32,
        act_dtype: u8,
        out_dtype_flags: u32,
    ) -> Result<(), String> {
        self.record_moe_grouped_pipeline_ex(
            graph,
            family,
            use_n1,
            down_uni_fast,
            direct_y,
            b_exp_table,
            b_slab_opt,
            b_expert_ids,
            b_expert_weights,
            b_expert_counts,
            b_sorted_routes,
            b_worklist,
            b_counters,
            b_x,
            None,
            b_route_sticky,
            b_y_out,
            num_experts,
            n_tokens,
            top_k,
            m_rows,
            k_cols,
            act_dtype,
            out_dtype_flags,
        )
    }

    /// Record single-projection grouped `MoE` with optional Stage-1 `H_64` activation slicing (`act_h64`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_grouped_pipeline_ex(
        &self,
        graph: &mut VulkanCommandGraph,
        family: VulkanMoeFamily,
        use_n1: bool,
        down_uni_fast: bool,
        direct_y: bool,
        b_exp_table: (VkBuffer, u64, u64),
        b_slab_opt: Option<(VkBuffer, u64, u64)>,
        b_expert_ids: (VkBuffer, u64, u64),
        b_expert_weights: Option<(VkBuffer, u64, u64)>,
        b_expert_counts: (VkBuffer, u64, u64),
        b_sorted_routes: (VkBuffer, u64, u64),
        b_worklist: (VkBuffer, u64, u64),
        b_counters: (VkBuffer, u64, u64),
        b_x: (VkBuffer, u64, u64),
        act_h64: Option<((VkBuffer, u64, u64), Option<(VkBuffer, u64, u64)>, u64, u32)>,
        b_route_sticky: (VkBuffer, u64, u64),
        b_y_out: (VkBuffer, u64, u64),
        num_experts: u32,
        n_tokens: u32,
        top_k: u32,
        m_rows: u32,
        k_cols: u32,
        act_dtype: u8,
        out_dtype_flags: u32,
    ) -> Result<(), String> {
        let total_routes = n_tokens.saturating_mul(top_k);
        let max_tiles = Self::moe_max_active_tiles(num_experts, total_routes);

        // Launch 1: self-resetting token-to-expert bucketing + worklist compaction.
        self.record_moe_bucket_routes(
            graph,
            b_expert_ids,
            b_expert_weights,
            b_expert_counts,
            b_sorted_routes,
            b_worklist,
            b_counters,
            num_experts,
            n_tokens,
            top_k,
        )?;
        let b_act_h64_opt = if let Some((b_h64, b_sm, seed, tkind)) = act_h64 {
            self.record_h64_quant_act_tiles(
                graph,
                b_x,
                None,
                b_sm,
                seed,
                None,
                Some(b_h64),
                None,
                1.0,
                n_tokens,
                k_cols,
                act_dtype as u32,
                tkind,
            )?;
            Some(b_h64)
        } else {
            None
        };
        graph.cmd_barrier_compute_rw();

        // Launch 2: single grouped projection stored in slot 2 (`down`) of the expert table,
        // indexing activations directly by `tok_idx` (`VK_MOE_DOWN_INDEX_BY_TOK`).
        let call_flags = VK_MOE_DOWN_INDEX_BY_TOK
            | if direct_y {
                VK_MOE_DOWN_DIRECT_WRITE_Y
            } else {
                0
            };
        self.record_moe_down_ex(
            graph,
            family,
            use_n1,
            down_uni_fast,
            b_exp_table,
            b_worklist,
            b_counters,
            b_sorted_routes,
            b_x,
            b_act_h64_opt,
            if direct_y { b_y_out } else { b_route_sticky },
            b_slab_opt,
            m_rows,
            k_cols,
            act_dtype as u32,
            out_dtype_flags,
            call_flags,
            max_tiles,
        )?;
        if !direct_y {
            graph.cmd_barrier_compute_rw();
            self.record_moe_combine_rne(
                graph,
                b_expert_ids,
                b_expert_weights,
                b_route_sticky,
                b_y_out,
                num_experts,
                n_tokens,
                top_k,
                m_rows,
                out_dtype_flags,
            )?;
        }
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v03_any_float_gemm_f32(
        &self,
        b_w: &VulkanDeviceBuffer,
        b_s: Option<&VulkanDeviceBuffer>,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_x: &VulkanDeviceBuffer,
        b_c: &VulkanDeviceBuffer,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        act_dtype: u32,
        scale_dtype: u32,
        scale_mode: u32,
        group_size: u32,
        scale_cols: u32,
        bias_dtype: u32,
        accumulate: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ps_sig32, ps_ef) = encode_runtime_int_post_scale_sig32(tensor_scale_s2, 1.0);
        // LSI4_MC_CALL_WRITE_ROWMAJOR_TYPED = (1 << 1); LSI4_MC_CALL_ACCUMULATE = (1 << 0)
        let call_flags = (1u32 << 1) | u32::from(accumulate != 0);
        let dtypes_packed = (act_dtype & 0xFF)
            | ((LSI4_DTYPE_F32 as u32) << 8)
            | ((bias_dtype & 0xFF) << 16)
            | ((w_dtype & 0xFF) << 24);
        let scale_cfg = (scale_dtype & 0xFF) | ((scale_mode & 0xFF) << 16);
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        if n <= 4 && b_s.is_none() && w_dtype != LSI4_DTYPE_F32 as u32 {
            self.record_gemv_passthrough_native(
                &mut graph,
                Self::buf_binding(b_w),
                None,
                None,
                None,
                Self::buf_binding(b_x),
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                tensor_scale_s2,
                m,
                n,
                k,
                w_dtype,
                act_dtype,
                LSI4_DTYPE_F32 as u32,
                scale_cfg,
                group_size,
                scale_cols,
                m,
                bias_dtype,
                call_flags,
            )?;
        } else if w_dtype == LSI4_DTYPE_BF16 as u32 && b_s.is_none() {
            self.record_gemm_passthrough_bf16(
                &mut graph,
                Self::buf_binding(b_w),
                Self::buf_binding(b_x),
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                m,
                n,
                k,
                dtypes_packed,
                call_flags,
                m,
            )?;
        } else if w_dtype == LSI4_DTYPE_F16 as u32 && b_s.is_none() {
            self.record_gemm_passthrough_fp16(
                &mut graph,
                Self::buf_binding(b_w),
                Self::buf_binding(b_x),
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                m,
                n,
                k,
                dtypes_packed,
                call_flags,
                m,
            )?;
        } else if w_dtype == LSI4_DTYPE_F32 as u32 && b_s.is_none() {
            if n <= 4 {
                self.record_gemv_strict(
                    &mut graph,
                    true,
                    true,
                    Self::buf_binding(b_w),
                    None,
                    None,
                    Self::buf_binding(b_x),
                    None,
                    None,
                    None,
                    b_bias.map(Self::buf_binding),
                    Self::buf_binding(b_c),
                    ps_sig32,
                    ps_ef,
                    tensor_scale_s2,
                    m,
                    n,
                    k,
                    dtypes_packed,
                    call_flags,
                    m,
                )?;
            } else {
                self.record_gemm_dyadic_strict(
                    &mut graph,
                    true,
                    true,
                    Self::buf_binding(b_w),
                    None,
                    None,
                    Self::buf_binding(b_x),
                    None,
                    None,
                    None,
                    b_bias.map(Self::buf_binding),
                    Self::buf_binding(b_c),
                    ps_sig32,
                    ps_ef,
                    tensor_scale_s2,
                    m,
                    n,
                    k,
                    dtypes_packed,
                    call_flags,
                    m,
                )?;
            }
        } else if n <= 4 {
            self.record_gemv_passthrough_native(
                &mut graph,
                Self::buf_binding(b_w),
                b_s.map(Self::buf_binding),
                None,
                None,
                Self::buf_binding(b_x),
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                tensor_scale_s2,
                m,
                n,
                k,
                w_dtype,
                act_dtype,
                LSI4_DTYPE_F32 as u32,
                scale_cfg,
                group_size,
                scale_cols,
                m,
                bias_dtype,
                call_flags,
            )?;
        } else {
            self.record_gemm_direct_int(
                &mut graph,
                false,
                true,
                Self::buf_binding(b_w),
                None,
                None,
                Self::buf_binding(b_x),
                b_s.map(Self::buf_binding),
                None,
                None,
                None,
                None,
                None,
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                tensor_scale_s2,
                m,
                n,
                k,
                dtypes_packed,
                call_flags,
                m,
                scale_cfg,
                group_size,
                scale_cols,
            )?;
        }
        graph.cmd_barrier_compute_rw();
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v03_any_int_fp4_gemm_f32(
        &self,
        b_w: &VulkanDeviceBuffer,
        b_s: Option<&VulkanDeviceBuffer>,
        b_z: Option<&VulkanDeviceBuffer>,
        b_g: Option<&VulkanDeviceBuffer>,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_x: &VulkanDeviceBuffer,
        b_c: &VulkanDeviceBuffer,
        tensor_scale_s2: f32,
        m: u32,
        n: u32,
        k: u32,
        w_dtype: u32,
        act_dtype: u32,
        scale_dtype: u32,
        zero_dtype: u32,
        scale_mode: u32,
        group_size: u32,
        scale_cols: u32,
        bias_dtype: u32,
        accumulate: u32,
    ) -> Result<(), String> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(());
        }
        let (ps_sig32, ps_ef) = encode_runtime_int_post_scale_sig32(tensor_scale_s2, 1.0);
        let call_flags = (1u32 << 1) | u32::from(accumulate != 0);
        let dtypes_packed = (act_dtype & 0xFF)
            | ((LSI4_DTYPE_F32 as u32) << 8)
            | ((bias_dtype & 0xFF) << 16)
            | ((w_dtype & 0xFF) << 24);
        let scale_cfg =
            (scale_dtype & 0xFF) | ((zero_dtype & 0xFF) << 8) | ((scale_mode & 0xFF) << 16);
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        if n <= 4 {
            self.record_gemv_prequant_raw(
                &mut graph,
                Self::buf_binding(b_w),
                b_s.map(Self::buf_binding),
                b_z.map(Self::buf_binding),
                b_g.map(Self::buf_binding),
                Self::buf_binding(b_x),
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                tensor_scale_s2,
                m,
                n,
                k,
                w_dtype,
                act_dtype,
                LSI4_DTYPE_F32 as u32,
                scale_cfg,
                group_size,
                scale_cols,
                m,
                bias_dtype,
                call_flags,
            )?;
        } else {
            self.record_gemm_direct_int(
                &mut graph,
                false,
                true,
                Self::buf_binding(b_w),
                None,
                None,
                Self::buf_binding(b_x),
                b_s.map(Self::buf_binding),
                b_z.map(Self::buf_binding),
                b_g.map(Self::buf_binding),
                None,
                None,
                None,
                b_bias.map(Self::buf_binding),
                Self::buf_binding(b_c),
                ps_sig32,
                ps_ef,
                tensor_scale_s2,
                m,
                n,
                k,
                dtypes_packed,
                call_flags,
                m,
                scale_cfg,
                group_size,
                scale_cols,
            )?;
        }
        graph.cmd_barrier_compute_rw();
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v03_any_t1_sparse_int4_gemm_f32(
        &self,
        _b_ms: &VulkanDeviceBuffer,
        _b_nb: &VulkanDeviceBuffer,
        _b_sc: Option<&VulkanDeviceBuffer>,
        _b_bt: Option<&VulkanDeviceBuffer>,
        _b_x: &VulkanDeviceBuffer,
        _b_c: &VulkanDeviceBuffer,
        _tensor_scale_s2: f32,
        _m: u32,
        _n: u32,
        _k: u32,
        _act_dtype: u32,
        _scale_dtype: u32,
        _active_tier: u32,
        _accumulate: u32,
    ) -> Result<(), String> {
        Err(self.shader_pending_err("unswizzled T1 block64 fallback (use precompiled swizzled V3LT plan)"))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v03_any_dual_int4_gemm_f32(
        &self,
        _b_hi: &VulkanDeviceBuffer,
        _b_lo: Option<&VulkanDeviceBuffer>,
        _b_sc: Option<&VulkanDeviceBuffer>,
        _b_bt: Option<&VulkanDeviceBuffer>,
        _b_x: &VulkanDeviceBuffer,
        _b_c: &VulkanDeviceBuffer,
        _tensor_scale_s2: f32,
        _m: u32,
        _n: u32,
        _k: u32,
        _act_dtype: u32,
        _scale_dtype: u32,
        _variant: u32,
        _active_tier: u32,
        _accumulate: u32,
    ) -> Result<(), String> {
        Err(self.shader_pending_err("unswizzled dual-INT4 block64 fallback (use precompiled swizzled V3LT plan)"))
    }

    /// Execute and `VkQueryPool`-time a `gemm_verify_suite_tier_{b,c}` verification op (`op_kind 0..7`).
    #[allow(clippy::too_many_arguments)]
    fn run_verify_gemm_op(
        &self,
        op_kind: u32,
        w0: &VulkanDeviceBuffer,
        w1: Option<&VulkanDeviceBuffer>,
        w2: Option<&VulkanDeviceBuffer>,
        meta: Option<&VulkanDeviceBuffer>,
        x_bytes: &[u8],
        m: u32,
        n: u32,
        k: u32,
        act_scale_exp: i32,
        aux: [u32; 5],
        num_passes: u32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        let t_h2d = Instant::now();
        let d_x = self.create_ro_bytes_padded("vk_ver_x", x_bytes)?;
        let out_elems = (m as usize) * (n as usize);
        let d_out = self.create_rw_zero_buf("vk_ver_out", (out_elems * 4).max(16))?;
        let h2d_ms = t_h2d.elapsed().as_secs_f64() * 1000.0;

        let entrypoint = if self.use_int_dot_prefill() {
            "gemm_verify_suite_tier_b"
        } else {
            "gemm_verify_suite_tier_c"
        };
        let push_words: [u32; 11] = [
            op_kind,
            m,
            n,
            k,
            act_scale_exp as u32,
            aux[0],
            aux[1],
            aux[2],
            aux[3],
            aux[4],
            num_passes,
        ];
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let bindings = [
            Self::buf_binding(w0),
            w1.map(Self::buf_binding).unwrap_or(dummy),
            w2.map(Self::buf_binding).unwrap_or(dummy),
            meta.map(Self::buf_binding).unwrap_or(dummy),
            Self::buf_binding(&d_x),
            Self::buf_binding(&d_out),
        ];
        let pipe = self.load_linear_pipeline(entrypoint, 6, 44, None)?;
        let gx = n;
        let gy = m.div_ceil(self.compiled_local_size_x());
        let timed_iters = iters.max(1);
        let ts_pool = self.create_timestamp_pool(2)?;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        for _ in 0..warmup {
            graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, gy, 1)?;
            graph.cmd_barrier_compute_rw();
        }
        graph.cmd_reset_timestamps(&ts_pool, 0, 2);
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        for _ in 0..timed_iters {
            graph.cmd_dispatch_compute(&pipe, &bindings, bytemuck::cast_slice(&push_words), gx, gy, 1)?;
            graph.cmd_barrier_compute_rw();
        }
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait(val, u64::MAX)?;
        let total_ms = ts_pool.read_elapsed_ms(0, 1)?;
        let kernel_ms = total_ms / (timed_iters as f64);

        let t_d2h = Instant::now();
        let mut out = vec![0.0f32; out_elems];
        self.readback_into(&d_out, &mut out)?;
        let d2h_ms = t_d2h.elapsed().as_secs_f64() * 1000.0;
        Ok((
            out,
            GpuLaunchTiming {
                h2d_ms,
                kernel_ms,
                d2h_ms,
            },
        ))
    }

    #[allow(clippy::too_many_arguments)]
    pub fn v03_epilogue_f32_to_out(
        &self,
        b_c: &VulkanDeviceBuffer,
        b_bias: Option<&VulkanDeviceBuffer>,
        b_out: &VulkanDeviceBuffer,
        post_scale_f32: f32,
        m: u32,
        n: u32,
        bias_dtype: u32,
        out_dtype: u32,
        transpose_out: bool,
    ) -> Result<(), String> {
        self.launch_epilogue_f32_to_out(
            b_c,
            b_bias,
            b_out,
            post_scale_f32,
            m,
            n,
            bias_dtype,
            out_dtype,
            u32::from(transpose_out),
        )
    }

    // ========================================================================
    // Phase V.55A: Vendor-Neutral Vulkan 1.3 Backbone Shader Dispatch Helpers
    // ========================================================================

    #[inline]
    fn backbone_local_size_x(&self) -> u32 {
        self.profile.default_local_size_x
    }

    /// Load a cached vendor-neutral Vulkan `1.3` backbone compute pipeline (`gpu_vulkan/backbone/*.comp`)
    /// matching the active storage profile (`full` or `core13`), subgroup-size control, and dynamic
    /// `local_size_x` specialization constant.
    ///
    /// Used by: `record_backbone_*` helpers in this module and Phase V.55B pure-Vulkan runner.
    /// Calls: `VulkanPipelineCache::load_entrypoint_pipeline`.
    pub fn load_backbone_pipeline(
        &self,
        entrypoint: &str,
        storage_binding_count: u32,
        push_constant_bytes: u32,
    ) -> Result<Arc<VulkanComputePipeline>, String> {
        self.pipeline_cache.load_entrypoint_pipeline(
            entrypoint,
            storage_binding_count,
            push_constant_bytes,
            true,
        )
    }

    /// Record `backbone_rmsnorm` (`gpu_vulkan/backbone/norm_ops.comp`, `MODE=0`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_rmsnorm(
        &self,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_w: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        if n_rows == 0 || d_cols == 0 {
            return Ok(());
        }
        let dtypes_pk = (in_dtype as u32) | ((w_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let push_words: [u32; 6] = [n_rows, d_cols, dtypes_pk, flags, eps.to_bits(), row_stride];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline("backbone_rmsnorm", 3, push_bytes.len() as u32)?;
        graph.cmd_dispatch_compute(&pipe, &[b_x, b_w, b_out], push_bytes, n_rows, 1, 1)
    }

    /// Record fused in-place residual `add2` + `RMSNorm` (`backbone_add2_rmsnorm`,
    /// `gpu_vulkan/backbone/norm_ops.comp`, `MODE=2`) into `graph` (`4` bindings, `24 B` push).
    ///
    /// Computes exact `h = residual_inout + delta` (`StickyAccI32` for matching `BF16`/`FP16`,
    /// `StickyAccI64` for `F32`, `0` double-rounding), writes `h` back in-place to
    /// `b_residual_inout`, and normalizes `h` into `b_out` in one launch (`0` inter-op barrier).
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_add2_rmsnorm(
        &self,
        graph: &mut VulkanCommandGraph,
        b_residual_inout: (VkBuffer, u64, u64),
        b_delta: (VkBuffer, u64, u64),
        b_weight: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        if n_rows == 0 || d_cols == 0 {
            return Ok(());
        }
        let dtypes_pk = (in_dtype as u32) | ((w_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let push_words: [u32; 6] = [n_rows, d_cols, dtypes_pk, flags, eps.to_bits(), row_stride];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe =
            self.load_backbone_pipeline("backbone_add2_rmsnorm", 4, push_bytes.len() as u32)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_residual_inout, b_delta, b_weight, b_out],
            push_bytes,
            n_rows,
            1,
            1,
        )
    }

    /// Record `backbone_layernorm` (`gpu_vulkan/backbone/norm_ops.comp`, `MODE=1`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_layernorm(
        &self,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_w: (VkBuffer, u64, u64),
        b_bias: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        if n_rows == 0 || d_cols == 0 {
            return Ok(());
        }
        let has_bias = b_bias.is_some();
        let dtypes_pk = (in_dtype as u32)
            | ((w_dtype as u32) << 8)
            | ((out_dtype as u32) << 16)
            | ((bias_dtype as u32) << 24);
        let flags = u32::from(has_bias);
        let push_words: [u32; 6] = [n_rows, d_cols, dtypes_pk, flags, eps.to_bits(), row_stride];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline("backbone_layernorm", 4, push_bytes.len() as u32)?;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_x, b_w, b_bias.unwrap_or(dummy), b_out],
            push_bytes,
            n_rows,
            1,
            1,
        )
    }

    /// Record `rope_split_qkv_cache` (`gpu_vulkan/backbone/rope_and_kv_cache.comp`, `MODE=0`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_rope_split_qkv_cache(
        &self,
        graph: &mut VulkanCommandGraph,
        b_q_in: (VkBuffer, u64, u64),
        b_k_in: (VkBuffer, u64, u64),
        b_v_in: (VkBuffer, u64, u64),
        b_seq_pos: (VkBuffer, u64, u64),
        b_q_out: (VkBuffer, u64, u64),
        b_k_cache: (VkBuffer, u64, u64),
        b_v_cache: (VkBuffer, u64, u64),
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        if n_tokens == 0 || head_dim == 0 || (n_q_heads + n_kv_heads) == 0 {
            return Ok(());
        }
        let dtypes_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let push_words: [u32; 11] = [
            n_tokens,
            n_q_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            max_seq_len,
            dtypes_pk,
            flags,
            rope_theta.to_bits(),
            freq_scale.to_bits(),
            pos_override,
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe =
            self.load_backbone_pipeline("rope_split_qkv_cache", 7, push_bytes.len() as u32)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_q_in, b_k_in, b_v_in, b_seq_pos, b_q_out, b_k_cache, b_v_cache],
            push_bytes,
            n_tokens,
            n_q_heads + n_kv_heads,
            1,
        )
    }

    /// Record `rope_gptneox_interleaved_qkv_cache` (`gpu_vulkan/backbone/rope_and_kv_cache.comp`,
    /// `MODE=1`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_rope_gptneox_qkv_cache(
        &self,
        graph: &mut VulkanCommandGraph,
        b_qkv_in: (VkBuffer, u64, u64),
        b_seq_pos: (VkBuffer, u64, u64),
        b_q_out: (VkBuffer, u64, u64),
        b_k_cache: (VkBuffer, u64, u64),
        b_v_cache: (VkBuffer, u64, u64),
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        if n_tokens == 0 || n_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let dtypes_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let push_words: [u32; 10] = [
            n_tokens,
            n_heads,
            head_dim,
            rotary_dim,
            max_seq_len,
            dtypes_pk,
            flags,
            rope_theta.to_bits(),
            freq_scale.to_bits(),
            pos_override,
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline(
            "rope_gptneox_interleaved_qkv_cache",
            5,
            push_bytes.len() as u32,
        )?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_qkv_in, b_seq_pos, b_q_out, b_k_cache, b_v_cache],
            push_bytes,
            n_tokens,
            n_heads,
            1,
        )
    }

    /// Record `attn_decode_n1_gqa` (`gpu_vulkan/backbone/attention_ops.comp`, `MODE=0`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_attn_decode_n1_gqa(
        &self,
        graph: &mut VulkanCommandGraph,
        b_q: (VkBuffer, u64, u64),
        b_k_cache: (VkBuffer, u64, u64),
        b_v_cache: (VkBuffer, u64, u64),
        b_seq_pos: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        kv_len_override: u32,
    ) -> Result<(), String> {
        if n_q_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let dtypes_pk = (q_dtype as u32) | ((kv_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let push_words: [u32; 8] = [
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            dtypes_pk,
            flags,
            scale.to_bits(),
            kv_len_override,
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline("attn_decode_n1_gqa", 5, push_bytes.len() as u32)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_q, b_k_cache, b_v_cache, b_seq_pos, b_out],
            push_bytes,
            n_q_heads,
            1,
            1,
        )
    }

    /// Record `attn_batched_gqa_or_bi` (`gpu_vulkan/backbone/attention_ops.comp`, `MODE=1`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_attn_batched(
        &self,
        graph: &mut VulkanCommandGraph,
        b_q: (VkBuffer, u64, u64),
        b_k: (VkBuffer, u64, u64),
        b_v: (VkBuffer, u64, u64),
        b_seq_pos: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        n_q: u32,
        n_kv: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        if n_q == 0 || n_q_heads == 0 || n_kv_heads == 0 || head_dim == 0 {
            return Ok(());
        }
        let dtypes_pk = (q_dtype as u32) | ((kv_dtype as u32) << 8) | ((out_dtype as u32) << 16);
        let push_words: [u32; 10] = [
            n_q,
            n_kv,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            dtypes_pk,
            flags,
            scale.to_bits(),
            pos_override,
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe =
            self.load_backbone_pipeline("attn_batched_gqa_or_bi", 5, push_bytes.len() as u32)?;
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_q, b_k, b_v, b_seq_pos, b_out],
            push_bytes,
            n_q,
            n_q_heads,
            1,
        )
    }

    /// Record `elem_swiglu_mul` (`gpu_vulkan/backbone/elementwise_and_router.comp`, `MODE=0`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_elem_swiglu_mul(
        &self,
        graph: &mut VulkanCommandGraph,
        b_gate: (VkBuffer, u64, u64),
        b_up: (VkBuffer, u64, u64),
        b_shared_gate: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        total_elems: u32,
        row_width: u32,
        in_dtype: u8,
        out_dtype: u8,
        shared_gate_dtype: u8,
    ) -> Result<(), String> {
        self.record_backbone_elem_swiglu_mul_with_flags(
            graph,
            b_gate,
            b_up,
            b_shared_gate,
            b_out,
            total_elems,
            row_width,
            in_dtype,
            out_dtype,
            shared_gate_dtype,
            u32::from(b_shared_gate.is_some()),
        )
    }

    /// Record `elem_swiglu_mul` with explicit `flags` (`bit0=has_shared_gate`, `bit1=silu_only`,
    /// `bit2=mul_sigmoid_only`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_elem_swiglu_mul_with_flags(
        &self,
        graph: &mut VulkanCommandGraph,
        b_gate: (VkBuffer, u64, u64),
        b_up: (VkBuffer, u64, u64),
        b_shared_gate: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        total_elems: u32,
        row_width: u32,
        in_dtype: u8,
        out_dtype: u8,
        shared_gate_dtype: u8,
        flags: u32,
    ) -> Result<(), String> {
        if total_elems == 0 {
            return Ok(());
        }
        let dtypes_pk =
            (in_dtype as u32) | ((out_dtype as u32) << 8) | ((shared_gate_dtype as u32) << 16);
        let push_words: [u32; 4] = [total_elems, row_width, dtypes_pk, flags];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline("elem_swiglu_mul", 4, push_bytes.len() as u32)?;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let gx = total_elems.div_ceil(self.backbone_local_size_x());
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_gate, b_up, b_shared_gate.unwrap_or(dummy), b_out],
            push_bytes,
            gx,
            1,
            1,
        )
    }

    /// Record `elem_gelu` (`gpu_vulkan/backbone/elementwise_and_router.comp`, `MODE=1`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_elem_gelu(
        &self,
        graph: &mut VulkanCommandGraph,
        b_x: (VkBuffer, u64, u64),
        b_out: (VkBuffer, u64, u64),
        total_elems: u32,
        in_dtype: u8,
        out_dtype: u8,
        tanh_approx: bool,
    ) -> Result<(), String> {
        if total_elems == 0 {
            return Ok(());
        }
        let dtypes_pk = (in_dtype as u32) | ((out_dtype as u32) << 8);
        let push_words: [u32; 3] = [total_elems, dtypes_pk, u32::from(tanh_approx)];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline("elem_gelu", 2, push_bytes.len() as u32)?;
        let gx = total_elems.div_ceil(self.backbone_local_size_x());
        graph.cmd_dispatch_compute(&pipe, &[b_x, b_out], push_bytes, gx, 1, 1)
    }

    /// Record `elem_residual_and_fusion` (`gpu_vulkan/backbone/elementwise_and_router.comp`,
    /// `MODE=2`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_elem_residual_and_fusion(
        &self,
        graph: &mut VulkanCommandGraph,
        b_a: (VkBuffer, u64, u64),
        b_b: Option<(VkBuffer, u64, u64)>,
        b_c: Option<(VkBuffer, u64, u64)>,
        b_out: (VkBuffer, u64, u64),
        op_kind: u32,
        count: u32,
        dim0: u32,
        dim1: u32,
        dim2: u32,
        dtypes_packed: u32,
        flags: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        if count == 0 {
            return Ok(());
        }
        let push_words: [u32; 11] = [
            op_kind,
            count,
            dim0,
            dim1,
            dim2,
            dtypes_packed,
            flags,
            param0,
            param1,
            alpha.to_bits(),
            beta.to_bits(),
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline(
            "elem_residual_and_fusion",
            4,
            push_bytes.len() as u32,
        )?;
        let dummy = Self::buf_binding(&self.dummy_ro_buf);
        let gx = count.div_ceil(self.backbone_local_size_x());
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_a, b_b.unwrap_or(dummy), b_c.unwrap_or(dummy), b_out],
            push_bytes,
            gx,
            1,
            1,
        )
    }

    /// Record `moe_topk_router_and_argmax` (`gpu_vulkan/backbone/elementwise_and_router.comp`,
    /// `MODE=3`) into `graph`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_backbone_moe_router_or_argmax(
        &self,
        graph: &mut VulkanCommandGraph,
        b_logits: (VkBuffer, u64, u64),
        b_out_ids: (VkBuffer, u64, u64),
        b_out_vals_or_gen: (VkBuffer, u64, u64),
        b_state: (VkBuffer, u64, u64),
        op_kind: u32,
        n_or_pos_inc: u32,
        dim: u32,
        top_k: u32,
        logits_dtype: u8,
        flags: u32,
        logits_offset_elems: u32,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        if dim == 0 || (op_kind == 0 && (n_or_pos_inc == 0 || top_k == 0)) {
            return Ok(());
        }
        let push_words: [u32; 8] = [
            op_kind,
            n_or_pos_inc,
            dim,
            top_k,
            logits_dtype as u32,
            flags,
            logits_offset_elems,
            max_gen_tokens,
        ];
        let push_bytes: &[u8] = bytemuck::cast_slice(&push_words);
        let pipe = self.load_backbone_pipeline(
            "moe_topk_router_and_argmax",
            4,
            push_bytes.len() as u32,
        )?;
        let gx = if op_kind == 0 { n_or_pos_inc } else { 1 };
        graph.cmd_dispatch_compute(
            &pipe,
            &[b_logits, b_out_ids, b_out_vals_or_gen, b_state],
            push_bytes,
            gx,
            1,
            1,
        )
    }

    /// Convert a `BackboneBufSlice` into a Vulkan `(VkBuffer, offset, range)` descriptor binding.
    #[inline]
    pub fn slice_to_vk_binding(s: BackboneBufSlice) -> (VkBuffer, u64, u64) {
        (s.raw_handle, s.byte_offset, s.byte_len.max(4))
    }

    /// Overwrite `[byte_offset .. byte_offset + data.len())` inside a `VulkanDeviceBuffer` from host bytes
    /// using an internal timeline wait (`0` caller-thread operator sync telemetry).
    pub fn write_device_buf_offset(
        &self,
        dst: &VulkanDeviceBuffer,
        byte_offset: u64,
        data: &[u8],
    ) -> Result<(), String> {
        if data.is_empty() {
            return Ok(());
        }
        let mut staging = self.allocator.alloc_host_visible_buffer(data.len())?;
        staging.write_host_bytes(data)?;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_copy_buffer(
            staging.raw_buffer(),
            dst.raw_buffer(),
            0,
            byte_offset,
            data.len() as u64,
        );
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait_internal(val, u64::MAX)?;
        Ok(())
    }

    /// Read `[byte_offset .. byte_offset + dst.len())` from a `VulkanDeviceBuffer` into host bytes
    /// using an internal timeline wait (`0` caller-thread operator sync telemetry).
    pub fn read_device_buf_offset(
        &self,
        src: &VulkanDeviceBuffer,
        byte_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), String> {
        if dst.is_empty() {
            return Ok(());
        }
        let staging = self.allocator.alloc_host_visible_buffer(dst.len())?;
        let mut graph = self.transfer_graph.lock().unwrap();
        graph.begin(false)?;
        graph.cmd_copy_buffer(
            src.raw_buffer(),
            staging.raw_buffer(),
            byte_offset,
            0,
            dst.len() as u64,
        );
        graph.end()?;
        let _qguard = self.queue_lock.lock().unwrap();
        let val = graph.submit_timeline(self.compute_queue, &self.timeline, None)?;
        self.queue_submits.fetch_add(1, Ordering::Relaxed);
        drop(_qguard);
        drop(graph);
        self.timeline.wait_internal(val, u64::MAX)?;
        let mapped = staging
            .as_mapped_slice()
            .ok_or_else(|| "staging buffer not host mapped".to_string())?;
        dst.copy_from_slice(&mapped[..dst.len()]);
        Ok(())
    }
}

impl GpuBackboneBackend for VulkanBackend {
    type Buffer = VulkanDeviceBuffer;
    type Recorder = VulkanCommandGraph;
    type Graph = VulkanCommandGraph;

    #[inline]
    fn backbone_backend_code(&self) -> u32 {
        crate::common::gpu_abi_layout::LSI4_BACKEND_VULKAN as u32
    }

    fn alloc_zero_buf(&self, label: &str, bytes: usize) -> Result<Self::Buffer, String> {
        self.create_rw_zero_buf(label, bytes.max(16))
    }

    fn upload_bytes_buf(&self, label: &str, data: &[u8]) -> Result<Self::Buffer, String> {
        if data.is_empty() {
            self.create_rw_zero_buf(label, 16)
        } else {
            self.create_ro_bytes_padded(label, data)
        }
    }

    fn write_buf(&self, dst: &Self::Buffer, byte_offset: u64, data: &[u8]) -> Result<(), String> {
        self.write_device_buf_offset(dst, byte_offset, data)
    }

    fn read_buf(&self, src: &Self::Buffer, byte_offset: u64, dst: &mut [u8]) -> Result<(), String> {
        self.read_device_buf_offset(src, byte_offset, dst)
    }

    #[inline]
    fn buf_slice(&self, buf: &Self::Buffer) -> BackboneBufSlice {
        let (handle, off, len) = Self::buf_binding(buf);
        BackboneBufSlice {
            raw_handle: handle,
            byte_offset: off,
            byte_len: len,
        }
    }

    fn record_copy_buf(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        bytes: u64,
    ) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        rec.cmd_barrier_compute_to_transfer();
        rec.cmd_copy_buffer(
            src.raw_handle,
            dst.raw_handle,
            src.byte_offset,
            dst.byte_offset,
            bytes,
        );
        rec.cmd_barrier_transfer_to_compute();
        Ok(())
    }

    #[inline]
    fn record_barrier(&self, rec: &mut Self::Recorder) {
        rec.cmd_barrier_compute_rw();
    }

    fn begin_eager(&self) -> Result<Self::Recorder, String> {
        let mut graph = match self.backbone_eager_graph.lock().unwrap().take() {
            Some(g) => g,
            None => self.create_reusable_graph()?,
        };
        graph.begin(false)?;
        Ok(graph)
    }

    fn submit_eager_and_wait(&self, mut rec: Self::Recorder) -> Result<(), String> {
        rec.end()?;
        let val = self.submit_graph_timeline(&rec, None)?;
        self.timeline.wait_internal(val, u64::MAX)?;
        let mut slot = self.backbone_eager_graph.lock().unwrap();
        if slot.is_none() {
            *slot = Some(rec);
        }
        Ok(())
    }

    fn begin_graph_capture(&self) -> Result<Self::Recorder, String> {
        let mut graph = self.create_reusable_graph()?;
        graph.begin_reusable_simultaneous()?;
        Ok(graph)
    }

    fn end_graph_capture(&self, mut rec: Self::Recorder) -> Result<Self::Graph, String> {
        rec.end()?;
        Ok(rec)
    }

    fn replay_graph_steps(&self, graph: &Self::Graph, steps: u32) -> Result<(), String> {
        if steps == 0 {
            return Ok(());
        }
        let mut last_val: Option<u64> = None;
        for _ in 0..steps {
            let sig = self.submit_graph_timeline(graph, last_val)?;
            last_val = Some(sig);
        }
        if let Some(final_val) = last_val {
            self.timeline.wait_internal(final_val, u64::MAX)?;
        }
        Ok(())
    }

    fn record_rmsnorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        self.record_backbone_rmsnorm(
            rec,
            Self::slice_to_vk_binding(x),
            Self::slice_to_vk_binding(w),
            Self::slice_to_vk_binding(out),
            n_rows,
            d_cols,
            in_dtype,
            w_dtype,
            out_dtype,
            flags,
            eps,
            row_stride,
        )
    }

    fn record_layernorm(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        w: BackboneBufSlice,
        bias: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        bias_dtype: u8,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        self.record_backbone_layernorm(
            rec,
            Self::slice_to_vk_binding(x),
            Self::slice_to_vk_binding(w),
            bias.map(Self::slice_to_vk_binding),
            Self::slice_to_vk_binding(out),
            n_rows,
            d_cols,
            in_dtype,
            w_dtype,
            out_dtype,
            bias_dtype,
            eps,
            row_stride,
        )
    }

    fn record_rope_split_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        q_in: BackboneBufSlice,
        k_in: BackboneBufSlice,
        v_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        self.record_backbone_rope_split_qkv_cache(
            rec,
            Self::slice_to_vk_binding(q_in),
            Self::slice_to_vk_binding(k_in),
            Self::slice_to_vk_binding(v_in),
            Self::slice_to_vk_binding(seq_pos),
            Self::slice_to_vk_binding(q_out),
            Self::slice_to_vk_binding(k_cache),
            Self::slice_to_vk_binding(v_cache),
            n_tokens,
            n_q_heads,
            n_kv_heads,
            head_dim,
            rotary_dim,
            max_seq_len,
            in_dtype,
            out_dtype,
            flags,
            rope_theta,
            freq_scale,
            pos_override,
        )
    }

    fn record_rope_gptneox_qkv_cache(
        &self,
        rec: &mut Self::Recorder,
        qkv_in: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        q_out: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        n_tokens: u32,
        n_heads: u32,
        head_dim: u32,
        rotary_dim: u32,
        max_seq_len: u32,
        in_dtype: u8,
        out_dtype: u8,
        flags: u32,
        rope_theta: f32,
        freq_scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        self.record_backbone_rope_gptneox_qkv_cache(
            rec,
            Self::slice_to_vk_binding(qkv_in),
            Self::slice_to_vk_binding(seq_pos),
            Self::slice_to_vk_binding(q_out),
            Self::slice_to_vk_binding(k_cache),
            Self::slice_to_vk_binding(v_cache),
            n_tokens,
            n_heads,
            head_dim,
            rotary_dim,
            max_seq_len,
            in_dtype,
            out_dtype,
            flags,
            rope_theta,
            freq_scale,
            pos_override,
        )
    }

    fn record_attn_decode_n1_gqa(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k_cache: BackboneBufSlice,
        v_cache: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        kv_len_override: u32,
    ) -> Result<(), String> {
        self.record_backbone_attn_decode_n1_gqa(
            rec,
            Self::slice_to_vk_binding(q),
            Self::slice_to_vk_binding(k_cache),
            Self::slice_to_vk_binding(v_cache),
            Self::slice_to_vk_binding(seq_pos),
            Self::slice_to_vk_binding(out),
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            q_dtype,
            kv_dtype,
            out_dtype,
            flags,
            scale,
            kv_len_override,
        )
    }

    fn record_attn_batched(
        &self,
        rec: &mut Self::Recorder,
        q: BackboneBufSlice,
        k: BackboneBufSlice,
        v: BackboneBufSlice,
        seq_pos: BackboneBufSlice,
        out: BackboneBufSlice,
        n_q: u32,
        n_kv: u32,
        n_q_heads: u32,
        n_kv_heads: u32,
        head_dim: u32,
        max_seq_len: u32,
        q_dtype: u8,
        kv_dtype: u8,
        out_dtype: u8,
        flags: u32,
        scale: f32,
        pos_override: u32,
    ) -> Result<(), String> {
        self.record_backbone_attn_batched(
            rec,
            Self::slice_to_vk_binding(q),
            Self::slice_to_vk_binding(k),
            Self::slice_to_vk_binding(v),
            Self::slice_to_vk_binding(seq_pos),
            Self::slice_to_vk_binding(out),
            n_q,
            n_kv,
            n_q_heads,
            n_kv_heads,
            head_dim,
            max_seq_len,
            q_dtype,
            kv_dtype,
            out_dtype,
            flags,
            scale,
            pos_override,
        )
    }

    fn record_elem_swiglu_mul(
        &self,
        rec: &mut Self::Recorder,
        gate: BackboneBufSlice,
        up: BackboneBufSlice,
        shared_gate: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        total_elems: u32,
        row_width: u32,
        in_dtype: u8,
        out_dtype: u8,
        shared_gate_dtype: u8,
        flags: u32,
    ) -> Result<(), String> {
        self.record_backbone_elem_swiglu_mul_with_flags(
            rec,
            Self::slice_to_vk_binding(gate),
            Self::slice_to_vk_binding(up),
            shared_gate.map(Self::slice_to_vk_binding),
            Self::slice_to_vk_binding(out),
            total_elems,
            row_width,
            in_dtype,
            out_dtype,
            shared_gate_dtype,
            flags,
        )
    }

    fn record_elem_gelu(
        &self,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        out: BackboneBufSlice,
        total_elems: u32,
        in_dtype: u8,
        out_dtype: u8,
        tanh_approx: bool,
    ) -> Result<(), String> {
        self.record_backbone_elem_gelu(
            rec,
            Self::slice_to_vk_binding(x),
            Self::slice_to_vk_binding(out),
            total_elems,
            in_dtype,
            out_dtype,
            tanh_approx,
        )
    }

    fn record_elem_residual_and_fusion(
        &self,
        rec: &mut Self::Recorder,
        a: BackboneBufSlice,
        b: Option<BackboneBufSlice>,
        c: Option<BackboneBufSlice>,
        out: BackboneBufSlice,
        op_kind: u32,
        count: u32,
        dim0: u32,
        dim1: u32,
        dim2: u32,
        dtypes_packed: u32,
        flags: u32,
        param0: u32,
        param1: u32,
        alpha: f32,
        beta: f32,
    ) -> Result<(), String> {
        self.record_backbone_elem_residual_and_fusion(
            rec,
            Self::slice_to_vk_binding(a),
            b.map(Self::slice_to_vk_binding),
            c.map(Self::slice_to_vk_binding),
            Self::slice_to_vk_binding(out),
            op_kind,
            count,
            dim0,
            dim1,
            dim2,
            dtypes_packed,
            flags,
            param0,
            param1,
            alpha,
            beta,
        )
    }

    fn record_moe_router_or_argmax(
        &self,
        rec: &mut Self::Recorder,
        logits: BackboneBufSlice,
        out_ids: BackboneBufSlice,
        out_vals_or_gen: BackboneBufSlice,
        state: BackboneBufSlice,
        op_kind: u32,
        n_or_pos_inc: u32,
        dim: u32,
        top_k: u32,
        logits_dtype: u8,
        flags: u32,
        logits_offset_elems: u32,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        self.record_backbone_moe_router_or_argmax(
            rec,
            Self::slice_to_vk_binding(logits),
            Self::slice_to_vk_binding(out_ids),
            Self::slice_to_vk_binding(out_vals_or_gen),
            Self::slice_to_vk_binding(state),
            op_kind,
            n_or_pos_inc,
            dim,
            top_k,
            logits_dtype,
            flags,
            logits_offset_elems,
            max_gen_tokens,
        )
    }
}

impl GpuVerifyBackend for VulkanBackend {
    type Workspace = VulkanStreamWorkspace;
    type Nvfp4Weights = VulkanNvfp4Weights;
    type TcasPlaneAWeights = VulkanTcasPlaneAWeights;
    type TcasFullBf16Weights = VulkanTcasFullBf16Weights;
    type NativeBf16Weights = VulkanNativeBf16Weights;

    fn backend_id(&self) -> &'static str {
        "vulkan"
    }

    fn device_label(&self) -> String {
        self.caps.device_name.clone()
    }

    fn driver_or_arch_info(&self) -> String {
        self.profile_summary()
    }

    fn create_bench_workspace(&self) -> Result<Self::Workspace, String> {
        Ok(VulkanStreamWorkspace::new())
    }

    fn dequant_bf16_verify(&self, bufs: &GpuDequantBuffersBf16) -> Result<(Vec<u16>, f64), String> {
        if bufs.num_pairs == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let d_p_off = self.create_ro_bytes_padded(
            "vk_dq_bf16_poff",
            bytemuck::cast_slice(&bufs.block_pass_offsets),
        )?;
        let d_p_hdr = if bufs.pass_headers.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_bf16_phdr",
                bytemuck::cast_slice(&bufs.pass_headers),
            )?)
        };
        let d_p_slc = if bufs.pass_slices.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_bf16_pslc",
                bytemuck::cast_slice(&bufs.pass_slices),
            )?)
        };
        let d_e_off = self.create_ro_bytes_padded(
            "vk_dq_bf16_eoff",
            bytemuck::cast_slice(&bufs.block_esc_offsets),
        )?;
        let d_e_ent = if bufs.esc_entries.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_bf16_eent",
                bytemuck::cast_slice(&bufs.esc_entries),
            )?)
        };
        let d_out = self.create_rw_zero_buf("vk_dq_bf16_out", (bufs.num_pairs as usize) * 4)?;
        let gx = bufs.num_pairs.div_ceil(self.compiled_local_size_x());
        let push_words = [bufs.num_pairs];
        let bindings = [
            Self::buf_binding(&d_p_off),
            Self::buf_binding(d_p_hdr.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(d_p_slc.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(&d_e_off),
            Self::buf_binding(d_e_ent.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(&d_out),
        ];
        let elapsed_ms = self.dispatch_compute_timed(
            "dequant_clz_bf16",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )?;
        let mut pairs_u32 = vec![0u32; bufs.num_pairs as usize];
        self.readback_into(&d_out, &mut pairs_u32)?;
        let mut out_u16 = Vec::with_capacity((bufs.num_pairs as usize) * 2);
        for w in pairs_u32 {
            out_u16.push((w & 0xFFFF) as u16);
            out_u16.push((w >> 16) as u16);
        }
        Ok((out_u16, elapsed_ms))
    }

    fn dequant_f32_verify(&self, bufs: &GpuDequantBuffersF32) -> Result<(Vec<u32>, f64), String> {
        if bufs.num_elems == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let d_p_off = self.create_ro_bytes_padded(
            "vk_dq_f32_poff",
            bytemuck::cast_slice(&bufs.block_pass_offsets),
        )?;
        let d_p_hdr = if bufs.pass_headers.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_f32_phdr",
                bytemuck::cast_slice(&bufs.pass_headers),
            )?)
        };
        let d_p_slc = if bufs.pass_slices.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_f32_pslc",
                bytemuck::cast_slice(&bufs.pass_slices),
            )?)
        };
        let d_e_off = self.create_ro_bytes_padded(
            "vk_dq_f32_eoff",
            bytemuck::cast_slice(&bufs.block_esc_offsets),
        )?;
        let d_e_idx = if bufs.esc_indices.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_f32_eidx",
                bytemuck::cast_slice(&bufs.esc_indices),
            )?)
        };
        let d_e_raw = if bufs.esc_raw_bits.is_empty() {
            None
        } else {
            Some(self.create_ro_bytes_padded(
                "vk_dq_f32_eraw",
                bytemuck::cast_slice(&bufs.esc_raw_bits),
            )?)
        };
        let d_out = self.create_rw_zero_buf("vk_dq_f32_out", (bufs.num_elems as usize) * 4)?;
        let gx = bufs.num_elems.div_ceil(self.compiled_local_size_x());
        let push_words = [bufs.num_elems];
        let bindings = [
            Self::buf_binding(&d_p_off),
            Self::buf_binding(d_p_hdr.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(d_p_slc.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(&d_e_off),
            Self::buf_binding(d_e_idx.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(d_e_raw.as_ref().unwrap_or(&self.dummy_ro_buf)),
            Self::buf_binding(&d_out),
        ];
        let elapsed_ms = self.dispatch_compute_timed(
            "dequant_clz_f32",
            &bindings,
            bytemuck::cast_slice(&push_words),
            gx,
            1,
            1,
        )?;
        let mut out_u32 = vec![0u32; bufs.num_elems as usize];
        self.readback_into(&d_out, &mut out_u32)?;
        Ok((out_u32, elapsed_ms))
    }

    fn gemm_baost4_verify(
        &self,
        bufs: &GpuGemmBuffers,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
    ) -> Result<(Vec<f32>, f64), String> {
        let d_tpo = self.create_ro_bytes_padded(
            "vk_ver_tpo",
            bytemuck::cast_slice(&bufs.tile_pass_offsets),
        )?;
        let mut ms_exp: Vec<u32> =
            Vec::with_capacity(bufs.tp_modes_sels.len() + bufs.tp_exp_shifts.len() + 1);
        ms_exp.extend_from_slice(&bufs.tp_modes_sels);
        let exp_base = ms_exp.len() as u32;
        for &e in &bufs.tp_exp_shifts {
            ms_exp.push(e as u32);
        }
        if ms_exp.is_empty() {
            ms_exp.push(0);
        }
        let d_ms_exp =
            self.create_ro_bytes_padded("vk_ver_ms_exp", bytemuck::cast_slice(&ms_exp))?;
        let d_slices = if bufs.tp_slices.is_empty() {
            None
        } else {
            Some(
                self.create_ro_bytes_padded(
                    "vk_ver_slices",
                    bytemuck::cast_slice(&bufs.tp_slices),
                )?,
            )
        };
        let mut esc_meta: Vec<u32> = Vec::with_capacity(
            bufs.row_esc_offsets.len() + bufs.esc_k_indices.len() + bufs.esc_w_f32.len() + 1,
        );
        esc_meta.extend_from_slice(&bufs.row_esc_offsets);
        let esc_k_base = esc_meta.len() as u32;
        esc_meta.extend_from_slice(&bufs.esc_k_indices);
        let esc_w_base = esc_meta.len() as u32;
        for &w in &bufs.esc_w_f32 {
            esc_meta.push(w.to_bits());
        }
        if esc_meta.is_empty() {
            esc_meta.push(0);
        }
        let d_meta =
            self.create_ro_bytes_padded("vk_ver_esc", bytemuck::cast_slice(&esc_meta))?;
        let (out, timing) = self.run_verify_gemm_op(
            0,
            &d_tpo,
            Some(&d_ms_exp),
            d_slices.as_ref(),
            Some(&d_meta),
            bytemuck::cast_slice(x_packed_colmajor),
            bufs.m,
            n as u32,
            bufs.k,
            act_scale_exp,
            [exp_base, esc_k_base, esc_w_base, 0, 0],
            bufs.n_slices,
            0,
            1,
        )?;
        Ok((out, timing.kernel_ms))
    }

    fn upload_nvfp4(
        &self,
        w_nvfp4_u32: &[u32],
        w_scale_e4m3_pk: &[u32],
        tensor_scale_s2: f32,
        m: usize,
        k: usize,
    ) -> Result<Self::Nvfp4Weights, String> {
        self.upload_nvfp4_weights(w_nvfp4_u32, w_scale_e4m3_pk, tensor_scale_s2, m, k)
    }

    fn upload_tcas_plane_a(
        &self,
        w_qhi8_u32: &[u32],
        w_emax_pk: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::TcasPlaneAWeights, String> {
        self.upload_funnel_plane_a_weights(w_qhi8_u32, w_emax_pk, m, k)
    }

    fn upload_tcas_full_bf16(
        &self,
        w_qhi8_u32: &[u32],
        w_ulo4_u32: &[u32],
        w_emax_pk: &[u32],
        row_tail_offsets: &[u32],
        tail_k_indices: &[u32],
        tail_sm8_meta: &[u32],
        row_esc_offsets: &[u32],
        esc_k_indices: &[u32],
        esc_raw_hi16: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::TcasFullBf16Weights, String> {
        self.upload_full_bf16_weights(
            w_qhi8_u32,
            w_ulo4_u32,
            w_emax_pk,
            row_tail_offsets,
            tail_k_indices,
            tail_sm8_meta,
            row_esc_offsets,
            esc_k_indices,
            esc_raw_hi16,
            m,
            k,
        )
    }

    fn upload_native_bf16(
        &self,
        w_bf16_pairs: &[u32],
        m: usize,
        k: usize,
    ) -> Result<Self::NativeBf16Weights, String> {
        self.upload_native_bf16_weights(w_bf16_pairs, m, k)
    }

    fn bench_nvfp4_inreg_gemm_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            4,
            &w.b_w,
            Some(&w.b_s),
            None,
            None,
            bytemuck::cast_slice(x_packed_colmajor),
            w.m,
            n as u32,
            w.k,
            act_scale_exp,
            [w.tensor_scale_s2.to_bits(), 0, 0, 0, 0],
            0,
            warmup,
            iters,
        )
    }

    fn bench_nvfp4_inreg_gemv_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::Nvfp4Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            5,
            &w.b_w,
            Some(&w.b_s),
            None,
            None,
            bytemuck::cast_slice(x_f32),
            w.m,
            1,
            w.k,
            0,
            [w.tensor_scale_s2.to_bits(), 0, 0, 0, 0],
            0,
            warmup,
            iters,
        )
    }

    fn bench_tcas_plane_a_gemm_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::TcasPlaneAWeights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            1,
            &w.b_qhi8,
            Some(&w.b_emax),
            None,
            None,
            bytemuck::cast_slice(x_packed_colmajor),
            w.m,
            n as u32,
            w.k,
            act_scale_exp,
            [0; 5],
            0,
            warmup,
            iters,
        )
    }

    fn bench_tcas_funnel_gemv_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::TcasPlaneAWeights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            2,
            &w.b_qhi8,
            Some(&w.b_emax),
            None,
            None,
            bytemuck::cast_slice(x_f32),
            w.m,
            1,
            w.k,
            0,
            [0; 5],
            0,
            warmup,
            iters,
        )
    }

    fn bench_tcas_full_bf16_gemm_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::TcasFullBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            3,
            &w.b_qhi8,
            Some(&w.b_ulo4),
            Some(&w.b_emax),
            Some(&w.b_sparse_meta),
            bytemuck::cast_slice(x_packed_colmajor),
            w.m,
            n as u32,
            w.k,
            act_scale_exp,
            [
                w.tail_k_base,
                w.tail_sm8_base,
                w.row_esc_base,
                w.esc_k_base,
                w.esc_raw_base,
            ],
            0,
            warmup,
            iters,
        )
    }

    fn bench_native_bf16_gemv_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_f32: &[f32],
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            7,
            &w.b_pairs,
            None,
            None,
            None,
            bytemuck::cast_slice(x_f32),
            w.m,
            1,
            w.k,
            0,
            [0; 5],
            0,
            warmup,
            iters,
        )
    }

    fn bench_native_bf16_gemm_with_ws(
        &self,
        _ws: &mut Self::Workspace,
        w: &Self::NativeBf16Weights,
        x_packed_colmajor: &[u32],
        n: usize,
        act_scale_exp: i32,
        warmup: usize,
        iters: usize,
    ) -> Result<(Vec<f32>, GpuLaunchTiming), String> {
        self.run_verify_gemm_op(
            6,
            &w.b_pairs,
            None,
            None,
            None,
            bytemuck::cast_slice(x_packed_colmajor),
            w.m,
            n as u32,
            w.k,
            act_scale_exp,
            [0; 5],
            0,
            warmup,
            iters,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backends::vulkan::allocator::VULKAN_BUFFER_ALIGN;
    use crate::backends::vulkan::device_caps::{
        VulkanEnvOverrides, VulkanProfileOverrides, VulkanStorageProfile, VulkanTier,
    };
    use crate::backends::vulkan::pipeline_cache::SPIRV_MAGIC_WORD;
    use crate::runtime::pointer_and_aux::detect_vram_max_bytes;

    /// Construct a minimal spec-valid SPIR-V `1.6` no-op compute shader with `LocalSize(lx, 1, 1)`.
    fn minimal_spirv16_noop_compute(local_size_x: u32) -> Vec<u32> {
        vec![
            SPIRV_MAGIC_WORD,
            0x0001_0600, // SPIR-V 1.6
            0,           // Generator
            6,           // Bound (IDs 1..5)
            0,           // Schema
            (2 << 16) | 17,
            1, // OpCapability Shader
            (3 << 16) | 14,
            0,
            1, // OpMemoryModel Logical GLSL450
            (5 << 16) | 15,
            5,
            4,
            0x6E69_616D, // "main"
            0x0000_0000, // NUL terminator word
            (6 << 16) | 16,
            4,
            17, // OpExecutionMode %4 LocalSize
            local_size_x,
            1,
            1,
            (2 << 16) | 19,
            1, // %1 = OpTypeVoid
            (3 << 16) | 33,
            2,
            1, // %2 = OpTypeFunction %1
            (5 << 16) | 54,
            1,
            4,
            0,
            2, // %4 = OpFunction %1 None %2
            (2 << 16) | 248,
            5, // %5 = OpLabel
            (1 << 16) | 253, // OpReturn
            (1 << 16) | 56,  // OpFunctionEnd
        ]
    }

    #[test]
    fn test_vulkan_live_device_caps_and_exec_profile() {
        let vk = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available on host");
        let caps = vk.caps();
        let prof = vk.profile();
        eprintln!("[vulkan_phase_v1] {}", vk.profile_summary());

        assert!(caps.api_version >= VK_API_VERSION_1_3);
        assert!(caps.max_push_constants_size >= 128);
        assert!(caps.max_compute_shared_memory_size >= 16_384);
        assert!(caps.max_compute_work_group_invocations >= 128);
        assert!(caps.timeline_semaphore);
        assert!(caps.synchronization2);
        assert!(caps.timestamp_period_ns > 0.0);

        if caps.subgroup_size_control
            && caps.subgroup_required_compute_stage
            && caps.min_subgroup_size <= 32
            && caps.max_subgroup_size >= 32
        {
            let expected_sg = std::env::var("LSI4_VULKAN_SUBGROUP_SIZE")
                .ok()
                .and_then(|s| s.trim().parse::<u32>().ok())
                .unwrap_or(32);
            assert_eq!(prof.target_subgroup_size, expected_sg);
            assert!(prof.require_subgroup_size_control);
        }

        let (free_b, total_b) = vk.mem_info().expect("mem_info failed");
        assert!(total_b > 0);
        assert!(free_b > 0 && free_b <= total_b);

        // Verify detect_vram_max_bytes wires VulkanBackend::mem_info() -> 85% free VRAM.
        let budgeted = detect_vram_max_bytes(0, None, Some(&vk));
        let expected = (((free_b / 100) * 85) as u64).max(32 * 1024 * 1024);
        assert!(
            budgeted.abs_diff(expected) <= 64 * 1024 * 1024,
            "Vulkan VRAM budget mismatch: got {} vs expected ~{}",
            budgeted,
            expected
        );

        // Verify deterministic override matrix on the probed capabilities.
        let forced_c = VulkanExecProfile::from_caps_with_overrides(
            caps,
            VulkanProfileOverrides {
                force_tier: Some(VulkanTier::TierC),
                force_storage: Some(VulkanStorageProfile::Core13),
                force_subgroup_size: None,
                force_local_size_x: None,
            },
        )
        .expect("forced Tier C + Core13 must succeed on every Vulkan 1.3 GPU");
        assert_eq!(forced_c.decode_tier, VulkanTier::TierC);
        assert_eq!(forced_c.prefill_int_tier, VulkanTier::TierC);
        assert_eq!(forced_c.storage_profile, VulkanStorageProfile::Core13);
        assert_eq!(forced_c.storage_flags, 0);
        assert!(!forced_c.use_bda);

        // Verify subgroup size is ALWAYS pinned via `require_subgroup_size_control = true`
        // whenever `subgroupSizeControl` is supported — even when equal to `default_subgroup_size`.
        if caps.subgroup_size_control
            && caps.subgroup_required_compute_stage
            && caps.default_subgroup_size >= caps.min_subgroup_size
            && caps.default_subgroup_size <= caps.max_subgroup_size
            && matches!(caps.default_subgroup_size, 8 | 16 | 32 | 64)
        {
            let pinned_def = VulkanExecProfile::from_caps_with_overrides(
                caps,
                VulkanEnvOverrides {
                    force_subgroup_size: Some(caps.default_subgroup_size),
                    ..Default::default()
                },
            )
            .expect("forcing default_subgroup_size must succeed");
            assert_eq!(pinned_def.target_subgroup_size, caps.default_subgroup_size);
            assert!(
                pinned_def.require_subgroup_size_control,
                "require_subgroup_size_control must be true even when target == default_subgroup_size"
            );
        }

        // Verify dynamic `default_local_size_x` adaptation to hardware limits and overrides.
        let forced_wg64 = VulkanExecProfile::from_caps_with_overrides(
            caps,
            VulkanEnvOverrides {
                force_storage: Some(VulkanStorageProfile::Core13),
                force_local_size_x: Some(64),
                ..Default::default()
            },
        )
        .expect("force_local_size_x=64 on Core13 must succeed");
        assert_eq!(forced_wg64.default_local_size_x, 64);
        assert_eq!(
            VulkanSpecConstants::from_profile(&forced_wg64)
                .with_local_size_x(128)
                .local_size_x,
            128
        );
        let mut constrained_caps = caps.clone();
        constrained_caps.max_compute_work_group_invocations = 128;
        constrained_caps.max_compute_work_group_size[0] = 128;
        let auto_capped = VulkanExecProfile::from_caps_with_overrides(
            &constrained_caps,
            VulkanEnvOverrides::default(),
        )
        .expect("hardware-constrained 128-invocation device profile must adapt cleanly");
        assert_eq!(auto_capped.default_local_size_x, 128);
        assert!(VulkanExecProfile::from_caps_with_overrides(
            &constrained_caps,
            VulkanEnvOverrides {
                force_local_size_x: Some(256),
                ..Default::default()
            },
        )
        .is_err());

        // Verify fixed-workgroup entrypoint table vs dynamic entrypoints.
        assert_eq!(
            VulkanBackend::fixed_entrypoint_local_size_x("csr_patch_gemm_f32"),
            Some(64)
        );
        for ep in [
            "gemm_bf16_fast_tier_a",
            "gemm_passthrough_bf16_tier_a",
            "gemm_fp16_fast_tier_a",
            "gemm_passthrough_fp16_tier_a",
        ] {
            assert_eq!(VulkanBackend::fixed_entrypoint_local_size_x(ep), Some(128));
        }
        for ep in [
            "bf16_int_peel_act_slice",
            "gemm_bf16_int_peel_dense_tier_a",
            "gemv_bf16_int_peel_dense_tier_b",
            "gemv_bf16_int_peel_dense_tier_c",
            "gemv_int8_sub7_n1_tier_b",
            "gemv_int8_sub7_n1_tier_c",
            "funnel_pass1_sub7_batch_tier_a",
            "backbone_add2_rmsnorm",
        ] {
            assert_eq!(VulkanBackend::fixed_entrypoint_local_size_x(ep), None);
        }
    }

    #[test]
    fn test_vulkan_slab_allocator_and_mapped_host_plane_b_roundtrip() {
        let vk = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available");
        let n_words = 16_384usize;
        let src_words: Vec<u32> = (0..n_words)
            .map(|i| (i as u32).wrapping_mul(0x9E37_79B9) ^ 0xA5A5_5A5A)
            .collect();
        let src_bytes: &[u8] = bytemuck::cast_slice(&src_words);

        // 1. Slab-backed DEVICE_LOCAL upload + alignment + readback.
        let b1 = vk
            .create_ro_bytes_padded("test_b1", src_bytes)
            .expect("create_ro_bytes_padded b1");
        let b2 = vk
            .create_rw_zero_buf("test_b2", src_bytes.len())
            .expect("create_rw_zero_buf b2");
        assert_eq!(b1.memory_offset() % VULKAN_BUFFER_ALIGN, 0);
        assert_eq!(b2.memory_offset() % VULKAN_BUFFER_ALIGN, 0);
        if vk.profile().use_bda {
            assert_ne!(b1.device_address(), 0);
            assert_ne!(b2.device_address(), 0);
        }

        vk.copy_buffer_sync(
            b1.raw_buffer(),
            b2.raw_buffer(),
            0,
            0,
            src_bytes.len() as u64,
        )
        .expect("copy b1->b2");
        let mut out_words = vec![0u32; n_words];
        vk.readback_into(&b2, &mut out_words)
            .expect("readback b2");
        assert_eq!(out_words, src_words);

        // 2. Persistent HOST_VISIBLE | HOST_COHERENT VulkanMappedHostBuffer (LPB7 Plane-B).
        let vram_before_plane_b = vk.allocator().vram_allocated_bytes();
        let plane_b = vk
            .create_mapped_host_buffer(src_bytes)
            .expect("create_mapped_host_buffer");
        assert_eq!(
            vk.allocator().vram_allocated_bytes(),
            vram_before_plane_b,
            "VulkanMappedHostBuffer must consume 0 DEVICE_LOCAL VRAM slab bytes"
        );
        assert_eq!(plane_b.as_slice(), src_bytes);

        let b_dst = vk
            .create_rw_zero_buf("test_plane_b_dst", src_bytes.len())
            .expect("alloc b_dst");
        vk.copy_buffer_sync(
            plane_b.raw_buffer(),
            b_dst.raw_buffer(),
            0,
            0,
            src_bytes.len() as u64,
        )
        .expect("GPU copy from mapped host Plane-B -> VRAM");
        let mut out_plane_b = vec![0u32; n_words];
        vk.readback_into(&b_dst, &mut out_plane_b)
            .expect("readback plane_b dst");
        assert_eq!(out_plane_b, src_words);
    }

    #[test]
    fn test_vulkan_reusable_command_graph_timeline_timestamps_and_spirv_pipeline() {
        let vk = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available");
        let payload: Vec<u32> = (0..4096u32).map(|x| x.wrapping_mul(17) ^ 0x1357_9BDF).collect();
        let src = vk
            .create_ro_bytes_padded("graph_src", bytemuck::cast_slice(&payload))
            .expect("src");
        let dst = vk
            .create_rw_zero_buf("graph_dst", payload.len() * 4)
            .expect("dst");

        let local_x = vk.profile().target_subgroup_size.max(32);
        let spv = minimal_spirv16_noop_compute(local_x);
        let pin_sg = if vk.profile().require_subgroup_size_control {
            Some(vk.profile().target_subgroup_size)
        } else {
            None
        };
        let pipe = vk
            .compile_pipeline_words("phase_v1_smoke_noop", "main", &spv, 0, 0, false, pin_sg)
            .expect("compile minimal SPIR-V 1.6 compute pipeline");
        let cache_blob = vk
            .pipeline_cache()
            .serialize_cache_bytes()
            .expect("vkGetPipelineCacheData");
        assert!(!cache_blob.is_empty());

        let ts_pool = vk
            .create_timestamp_pool(4)
            .expect("create VkQueryPool(TIMESTAMP)");
        let mut graph = vk
            .create_reusable_graph()
            .expect("create reusable VkCommandGraph");

        // Record ONCE in reusable mode (no ONE_TIME_SUBMIT_BIT).
        graph.begin(true).expect("begin reusable");
        graph.cmd_reset_timestamps(&ts_pool, 0, 2);
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, 0);
        graph.cmd_copy_buffer(
            src.raw_buffer(),
            dst.raw_buffer(),
            0,
            0,
            (payload.len() * 4) as u64,
        );
        graph.cmd_barrier_transfer_to_compute();
        graph
            .cmd_dispatch_compute(&pipe, &[], &[], 4, 1, 1)
            .expect("cmd_dispatch_compute");
        graph.cmd_barrier_compute_rw();
        graph.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, 1);
        graph.end().expect("end reusable");
        assert_eq!(graph.recorded_dispatches(), 1);

        // Replay the same recorded VkCommandBuffer 5 consecutive times via timeline semaphore.
        let mut last_sig = vk.timeline().last_reserved_value();
        for replay in 0..5u64 {
            let wait_opt = if replay == 0 { None } else { Some(last_sig) };
            let sig = vk
                .submit_graph_timeline(&graph, wait_opt)
                .expect("submit_graph_timeline");
            assert!(sig > last_sig);
            last_sig = sig;
        }
        vk.timeline().wait(last_sig, u64::MAX).expect("wait timeline");
        assert!(vk.timeline().completed_value().expect("counter") >= last_sig);

        let ticks = ts_pool.read_ticks(0, 2).expect("read timestamp ticks");
        assert!(ticks[1] >= ticks[0], "GPU timestamps must be non-decreasing");
        let elapsed_ms = ts_pool.read_elapsed_ms(0, 1).expect("read_elapsed_ms");
        assert!(elapsed_ms.is_finite() && elapsed_ms >= 0.0);

        let mut readback = vec![0u32; payload.len()];
        vk.readback_into(&dst, &mut readback)
            .expect("readback graph dst");
        assert_eq!(readback, payload);
    }

    #[test]
    fn test_vulkan_zero_copy_dmabuf_hip_interop() {
        let vk = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available");
        if !vk.caps().external_memory_dma_buf || !vk.caps().external_memory_fd {
            return;
        }
        let Ok(hip) = crate::backends::hip::HipBackend::new() else {
            return;
        };
        let n_words = 1024usize;
        let pattern: Vec<u32> = (0..n_words)
            .map(|i| (i as u32).wrapping_mul(0x0101_0101) ^ 0xCAFE_BABE)
            .collect();
        let (hip_buf, _h2d_ms) =
            crate::backends::hip::HipBuffer::upload(&hip, &pattern).expect("HIP upload");
        hip.device_synchronize().expect("HIP sync");

        let imported = vk
            .import_hip_device_ptr(hip_buf.as_raw_ptr() as *const c_void, hip_buf.byte_len())
            .expect("zero-copy HSA DMA-BUF import into Vulkan failed");
        let imported_cached = vk
            .import_hip_device_ptr(hip_buf.as_raw_ptr() as *const c_void, hip_buf.byte_len())
            .expect("cached DMA-BUF import lookup failed");
        assert!(
            Arc::ptr_eq(&imported, &imported_cached),
            "DMA-BUF foreign buffer cache must reuse identical Arc on repeated lookups"
        );

        let dst = vk
            .create_rw_zero_buf("dmabuf_verify_dst", hip_buf.byte_len())
            .expect("alloc dmabuf verify dst");
        vk.copy_buffer_sync(
            imported.raw_buffer(),
            dst.raw_buffer(),
            imported.byte_offset(),
            0,
            hip_buf.byte_len() as u64,
        )
        .expect("GPU copy from DMA-BUF imported HIP buffer -> Vulkan buffer");

        let mut got = vec![0u32; n_words];
        vk.readback_into(&dst, &mut got)
            .expect("readback dmabuf verify dst");
        assert_eq!(got, pattern, "zero-copy HIP->Vulkan DMA-BUF contents mismatch");
        vk.clear_dmabuf_cache();
    }

    /// Build the 4-configuration Phase V.2 verification matrix:
    /// `(Full, sg=32)`, `(Full, sg=64)`, `(Core13, sg=32)`, `(Core13, sg=64)` (skipping any
    /// subgroup width unsupported by the local ICD).
    fn phase_v2_matrix_backends() -> Vec<(String, VulkanBackend)> {
        let base = VulkanBackend::new().expect("Vulkan 1.3+ ICD must be available");
        let min_sg = base.caps().min_subgroup_size;
        let max_sg = base.caps().max_subgroup_size;
        let mut sg_list: Vec<Option<u32>> = Vec::new();
        for sg in [32u32, 64u32] {
            if base.caps().subgroup_size_control
                && base.caps().subgroup_required_compute_stage
                && sg >= min_sg
                && sg <= max_sg
            {
                sg_list.push(Some(sg));
            }
        }
        if sg_list.is_empty() {
            sg_list.push(None);
        }
        drop(base);

        let mut out = Vec::new();
        for storage in [VulkanStorageProfile::Full, VulkanStorageProfile::Core13] {
            for &sg_opt in &sg_list {
                let ov = VulkanProfileOverrides {
                    force_tier: None,
                    force_storage: Some(storage),
                    force_subgroup_size: sg_opt,
                    force_local_size_x: None,
                };
                let vk = VulkanBackend::new_with_overrides(ov)
                    .expect("VulkanBackend::new_with_overrides must succeed");
                let label = format!("{}_sg{}", storage.as_str(), vk.profile().target_subgroup_size);
                out.push((label, vk));
            }
        }
        out
    }

    fn cpu_splitmix64_sign_flip(seed: u64, k_idx: u32) -> bool {
        if seed == 0 {
            return false;
        }
        let blk = (k_idx >> 6) as u64;
        let mut z = seed ^ blk.wrapping_mul(0x9E37_79B9_7F4A_7C15u64);
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9u64);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EBu64);
        z ^= z >> 31;
        ((z >> (k_idx & 63)) & 1) != 0
    }

    fn cpu_h64_f64_exact(block: &[f64; 64]) -> [f64; 64] {
        let mut v = *block;
        let mut d = 32usize;
        while d >= 1 {
            let mut next = [0.0f64; 64];
            for i in 0..64 {
                let p = v[i ^ d];
                next[i] = if (i & d) == 0 { v[i] + p } else { p - v[i] };
            }
            v = next;
            d >>= 1;
        }
        for x in &mut v {
            *x *= 0.125f64;
        }
        v
    }

    fn cpu_k16_c4x4_f64_exact(block: &[f64; 64]) -> [f64; 64] {
        let mut v = *block;
        for st in 0..2usize {
            let sh = st * 2;
            let grp_mask = 3usize << sh;
            let mut next = [0.0f64; 64];
            for i in 0..64 {
                let j = (i >> sh) & 3;
                let neg_i = (i & !grp_mask) | (((j + 3) & 3) << sh);
                let s = v[i] + v[i ^ (1 << sh)] + v[i ^ (2 << sh)] + v[i ^ (3 << sh)];
                next[i] = s - 2.0 * v[neg_i];
            }
            v = next;
        }
        for x in &mut v {
            *x *= 0.25f64;
        }
        v
    }

    fn cpu_f32_to_bf16_rne(x: f32) -> u16 {
        let b = x.to_bits();
        if (b & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((b >> 16) as u16) | 0x0040;
        }
        let lsb = (b >> 16) & 1;
        let rb = b.wrapping_add(0x7FFF + lsb);
        (rb >> 16) as u16
    }

    fn cpu_f32_to_f16_rne(x: f32) -> u16 {
        let b = x.to_bits();
        let sign = ((b >> 16) & 0x8000) as u16;
        let mag = b & 0x7FFF_FFFF;
        if mag >= 0x7F80_0000 {
            return sign | if mag > 0x7F80_0000 { 0x7E00 } else { 0x7C00 };
        }
        let exp = ((mag >> 23) as i32) - 127 + 15;
        let frac = mag & 0x007F_FFFF;
        if exp >= 31 {
            return sign | 0x7C00;
        }
        if exp <= 0 {
            if exp < -10 {
                return sign;
            }
            let m = 0x0080_0000u32 | frac;
            let sh = (14 - exp) as u32;
            let q = m >> sh;
            let rem = m & ((1u32 << sh) - 1);
            let half = 1u32 << (sh - 1);
            let r = q + u32::from(rem > half || (rem == half && (q & 1) != 0));
            return sign | (r as u16);
        }
        let q = ((exp as u32) << 10) | (frac >> 13);
        let rem = frac & 0x1FFF;
        let r = q + u32::from(rem > 0x1000 || (rem == 0x1000 && (q & 1) != 0));
        sign | (r as u16)
    }

    fn cpu_f16_to_f32(h: u16) -> f32 {
        let sign = ((h & 0x8000) as u32) << 16;
        let exp = ((h >> 10) & 0x1F) as u32;
        let frac = (h & 0x03FF) as u32;
        let bits = if exp == 0 {
            if frac == 0 {
                sign
            } else {
                let lz = frac.leading_zeros() - 21;
                let e = 127 - 14 - lz;
                let m = ((frac << lz) & 0x03FF) << 13;
                sign | (e << 23) | m
            }
        } else if exp == 31 {
            sign | 0x7F80_0000 | (frac << 13)
        } else {
            sign | ((exp + 112) << 23) | (frac << 13)
        };
        f32::from_bits(bits)
    }

    fn cpu_encode_post_scale_sig32(scale: f32) -> (u32, u32) {
        let b = scale.to_bits();
        let neg = (b >> 31) & 1;
        let mag = b & 0x7FFF_FFFF;
        if mag == 0 {
            return (0, (1u32 | (neg << 1)) << 16);
        }
        if mag >= 0x7F80_0000 {
            let f = if mag > 0x7F80_0000 { 1u32 << 9 } else { 1u32 << 8 };
            return (0, (f | (neg << 1)) << 16);
        }
        let eraw = mag >> 23;
        let frac = mag & 0x007F_FFFF;
        let (sig24, exp2) = if eraw == 0 {
            let lz = frac.leading_zeros() - 8;
            (frac << lz, -126 - (lz as i32) + 1)
        } else {
            (0x0080_0000u32 | frac, (eraw as i32) - 127 + 1)
        };
        let sig32 = sig24 << 8;
        let flags_hi = neg << 1;
        let exp_flags = ((exp2 as i16) as u16 as u32) | ((flags_hi & 0xFFFF) << 16);
        (sig32, exp_flags)
    }

    fn cpu_make_sticky_i64_part(acc: i64, exp2: i32, nonfin: u32) -> [u32; 4] {
        let u = acc as u64;
        [u as u32, (u >> 32) as u32, exp2 as u32, nonfin]
    }

    fn cpu_make_sticky_u128_part(hi: u64, lo: u64, exp2: i32, sign: u32, nonfin: u32) -> [u32; 8] {
        [
            hi as u32,
            (hi >> 32) as u32,
            lo as u32,
            (lo >> 32) as u32,
            exp2 as u32,
            sign & 1,
            nonfin,
            0,
        ]
    }

    #[test]
    fn test_vulkan_phase_v2_activation_slicer_h64_k16_bfp_and_int8_parity() {
        let backends = phase_v2_matrix_backends();
        let n_tokens = 3u32;
        let k = 192u32;
        let num_b64 = k.div_ceil(64);
        let tile_stride = 112usize;
        let seed: u64 = 0xD1B5_4A32_D192_ED03u64;

        // 1. BF16 activations (exact in f64) tested under H_64 (kind=1) and Kronecker C_4 x C_4 (kind=2)
        let mut x_bf16_u16 = Vec::with_capacity((n_tokens * k) as usize);
        let mut x_f64 = Vec::with_capacity((n_tokens * k) as usize);
        for tok in 0..n_tokens {
            for col in 0..k {
                let raw = (((tok * 197 + col * 37) % 101) as f32 - 50.0f32) * 0.125f32
                    + if col % 29 == 0 { 16.0f32 } else { 0.0f32 };
                let h = cpu_f32_to_bf16_rne(raw);
                x_bf16_u16.push(h);
                x_f64.push(f32::from_bits((h as u32) << 16) as f64);
            }
        }
        let x_bf16_bytes: &[u8] = bytemuck::cast_slice(&x_bf16_u16);

        // 2. INT8 discrete activations (exact W8A8 tier=0)
        let x_i8: Vec<i8> = (0..(n_tokens * k) as usize)
            .map(|i| (((i * 29 + 7) % 251) as i32 - 125) as i8)
            .collect();
        let x_i8_bytes: &[u8] = bytemuck::cast_slice(&x_i8);

        for (tk_name, transform_kind) in [("H64", 1u32), ("K16_C4x4", 2u32)] {
            // Compute exact CPU rotated FP32 bits reference.
            let mut ref_rot_bits = vec![0u32; (n_tokens * num_b64 * 64) as usize];
            for tok in 0..n_tokens {
                for blk in 0..num_b64 {
                    let mut arr = [0.0f64; 64];
                    for lane in 0..64u32 {
                        let col = blk * 64 + lane;
                        if col < k {
                            let mut v = x_f64[(tok * k + col) as usize];
                            if v != 0.0 && cpu_splitmix64_sign_flip(seed, col) {
                                v = -v;
                            }
                            arr[lane as usize] = v;
                        }
                    }
                    let rot = if transform_kind == 1 {
                        cpu_h64_f64_exact(&arr)
                    } else {
                        cpu_k16_c4x4_f64_exact(&arr)
                    };
                    for lane in 0..64u32 {
                        ref_rot_bits[(tok * num_b64 * 64 + blk * 64 + lane) as usize] =
                            (rot[lane as usize] as f32).to_bits();
                    }
                }
            }

            let mut baseline_nat_tiles: Option<Vec<u32>> = None;
            let mut baseline_h64_tiles: Option<Vec<u32>> = None;
            let mut baseline_i8_tiles: Option<Vec<u32>> = None;

            for (label, vk) in &backends {
                let d_x = vk.create_ro_bytes_padded("v2_x_bf16", x_bf16_bytes).expect("d_x");
                let d_xf32_standalone = vk
                    .create_rw_zero_buf("v2_xf32_standalone", (n_tokens * num_b64 * 64 * 4) as usize)
                    .expect("d_xf32_standalone");
                vk.v03_h64_act_transform_f32(
                    &d_x,
                    None,
                    seed,
                    &d_xf32_standalone,
                    n_tokens,
                    k,
                    num_b64 * 64,
                    crate::common::dtypes::LSI4_DTYPE_BF16 as u32,
                    transform_kind,
                )
                .expect("v03_h64_act_transform_f32");
                let mut got_standalone = vec![0u32; (n_tokens * num_b64 * 64) as usize];
                vk.readback_into(&d_xf32_standalone, &mut got_standalone)
                    .expect("readback standalone");
                assert_eq!(
                    got_standalone, ref_rot_bits,
                    "[{}][{}] activation_transform_f32 mismatch vs exact CPU",
                    label, tk_name
                );

                // Dual-output slicer (BFP24 default for BF16 + rotated + out_x_f32)
                let tile_words = (n_tokens * num_b64) as usize * tile_stride;
                let d_nat = vk.create_rw_zero_buf("v2_nat", tile_words * 4).expect("d_nat");
                let d_h64 = vk.create_rw_zero_buf("v2_h64", tile_words * 4).expect("d_h64");
                let d_xf32 = vk
                    .create_rw_zero_buf("v2_xf32", (n_tokens * num_b64 * 64 * 4) as usize)
                    .expect("d_xf32");
                // Request both IU8 + IU4 views and k16_anchor=1 on natural tiles.
                let tk_full = transform_kind | (1u32 << 8) | (3u32 << 9) | (3u32 << 11);
                vk.launch_h64_quant_act_tiles(
                    &d_x,
                    None,
                    None,
                    seed,
                    Some(&d_nat),
                    Some(&d_h64),
                    Some(&d_xf32),
                    1.0f32,
                    n_tokens,
                    k,
                    crate::common::dtypes::LSI4_DTYPE_BF16 as u32,
                    tk_full,
                )
                .expect("launch_h64_quant_act_tiles");

                let mut got_nat = vec![0u32; tile_words];
                let mut got_h64 = vec![0u32; tile_words];
                let mut got_xf32 = vec![0u32; (n_tokens * num_b64 * 64) as usize];
                vk.readback_into(&d_nat, &mut got_nat).expect("rb nat");
                vk.readback_into(&d_h64, &mut got_h64).expect("rb h64");
                vk.readback_into(&d_xf32, &mut got_xf32).expect("rb xf32");
                assert_eq!(
                    got_xf32, ref_rot_bits,
                    "[{}][{}] slicer out_x_f32 mismatch vs exact CPU",
                    label, tk_name
                );

                // Verify INT8 direct W8A8 tier=0 slicing & exact sum_x16[0..3].
                let d_xi8 = vk.create_ro_bytes_padded("v2_x_i8", x_i8_bytes).expect("d_xi8");
                let d_i8_nat = vk.create_rw_zero_buf("v2_i8_nat", tile_words * 4).expect("d_i8_nat");
                vk.launch_h64_quant_act_tiles(
                    &d_xi8,
                    None,
                    None,
                    0,
                    Some(&d_i8_nat),
                    None,
                    None,
                    1.0f32,
                    n_tokens,
                    k,
                    LSI4_DTYPE_I8 as u32,
                    0, // natural NONE
                )
                .expect("launch_h64_quant_act_tiles INT8");
                let mut got_i8 = vec![0u32; tile_words];
                vk.readback_into(&d_i8_nat, &mut got_i8).expect("rb i8");
                for tok in 0..n_tokens {
                    for blk in 0..num_b64 {
                        let rec = &got_i8[((tok * num_b64 + blk) as usize) * tile_stride..];
                        for q in 0..4usize {
                            let expected_sum: i32 = (0..16usize)
                                .map(|j| x_i8[(tok * k + blk * 64) as usize + q * 16 + j] as i32)
                                .sum();
                            assert_eq!(
                                rec[100 + q] as i32, expected_sum,
                                "[{}][{}] INT8 sum_x16 mismatch tok={} blk={} q={}",
                                label, tk_name, tok, blk, q
                            );
                        }
                    }
                }

                if let Some(ref base_nat) = baseline_nat_tiles {
                    assert_eq!(
                        &got_nat, base_nat,
                        "[{}][{}] nat tiles diverged across storage/subgroup matrix!",
                        label, tk_name
                    );
                    assert_eq!(
                        &got_h64,
                        baseline_h64_tiles.as_ref().unwrap(),
                        "[{}][{}] h64 tiles diverged across storage/subgroup matrix!",
                        label,
                        tk_name
                    );
                    assert_eq!(
                        &got_i8,
                        baseline_i8_tiles.as_ref().unwrap(),
                        "[{}][{}] INT8 tiles diverged across storage/subgroup matrix!",
                        label,
                        tk_name
                    );
                } else {
                    baseline_nat_tiles = Some(got_nat);
                    baseline_h64_tiles = Some(got_h64);
                    baseline_i8_tiles = Some(got_i8);
                }
            }

            // Live cross-check against AMD RDNA 4 HIP slicer when available on host.
            if let Ok(hip) = crate::backends::hip::HipBackend::new() {
                let (h_x, _) =
                    crate::backends::hip::HipBuffer::upload(&hip, &x_bf16_u16).expect("hip x");
                let tile_words = (n_tokens * num_b64) as usize * tile_stride;
                let h_nat = crate::backends::hip::HipBuffer::<u32>::alloc(&hip, tile_words)
                    .expect("hip nat");
                let h_h64 = crate::backends::hip::HipBuffer::<u32>::alloc(&hip, tile_words)
                    .expect("hip h64");
                let h_xf32 = crate::backends::hip::HipBuffer::<u32>::alloc(
                    &hip,
                    (n_tokens * num_b64 * 64) as usize,
                )
                .expect("hip xf32");
                let tk_full = transform_kind | (1u32 << 8) | (3u32 << 9) | (3u32 << 11);
                hip.launch_h64_quant_act_tiles(
                    h_x.as_raw_ptr() as *const c_void,
                    std::ptr::null(),
                    std::ptr::null(),
                    seed,
                    h_nat.as_raw_ptr() as *mut c_void,
                    h_h64.as_raw_ptr() as *mut c_void,
                    h_xf32.as_raw_ptr() as *mut c_void,
                    1.0f32,
                    n_tokens,
                    k,
                    crate::common::dtypes::LSI4_DTYPE_BF16 as u32,
                    tk_full,
                    std::ptr::null_mut(),
                )
                .expect("HIP launch_h64_quant_act_tiles");
                hip.device_synchronize().expect("hip sync");
                let mut hip_nat = vec![0u32; tile_words];
                let mut hip_h64 = vec![0u32; tile_words];
                let mut hip_xf32 = vec![0u32; (n_tokens * num_b64 * 64) as usize];
                h_nat.download(&mut hip_nat).expect("dl hip nat");
                h_h64.download(&mut hip_h64).expect("dl hip h64");
                h_xf32.download(&mut hip_xf32).expect("dl hip xf32");
                assert_eq!(
                    baseline_nat_tiles.as_ref().unwrap(),
                    &hip_nat,
                    "[{}] Vulkan nat tiles != live RDNA 4 HIP nat tiles",
                    tk_name
                );
                assert_eq!(
                    baseline_h64_tiles.as_ref().unwrap(),
                    &hip_h64,
                    "[{}] Vulkan h64 tiles != live RDNA 4 HIP h64 tiles",
                    tk_name
                );
                assert_eq!(
                    ref_rot_bits, hip_xf32,
                    "[{}] Vulkan/CPU out_x_f32 != live RDNA 4 HIP out_x_f32",
                    tk_name
                );
            }
        }
    }

    #[test]
    fn test_vulkan_phase_v2_splitk_sticky_i64_and_u128_associativity_and_rne_parity() {
        let backends = phase_v2_matrix_backends();
        let m = 17u32; // odd M exercises atomic 16-bit tail store!
        let n = 3u32;
        let total = (m * n) as usize;
        let post_scale = 0.375f32; // exact dyadic 3 * 2^-3
        let (ps_sig32, ps_exp_flags) = cpu_encode_post_scale_sig32(post_scale);
        let row_scales: Vec<f32> = (0..m)
            .map(|r| if r % 5 == 0 { -0.5f32 } else { 0.25f32 * ((r % 4) + 1) as f32 })
            .collect();
        let bias_f32: Vec<f32> = (0..m)
            .map(|r| ((r as i32) - 8) as f32 * 0.0625f32)
            .collect();

        // Build exact integer values val[elem] * 2^-6 whose sum splits identically across split_k = 1, 4, 8.
        let exact_ints: Vec<i64> = (0..total)
            .map(|i| {
                if i == 0 {
                    0
                } else if i == 1 {
                    (1i64 << 28) + 3
                } else if i == 2 {
                    -((1i64 << 27) + 5)
                } else {
                    (((i as i64) * 997 - 25000) << 3) + ((i as i64) & 7)
                }
            })
            .collect();

        // Exact f64 reference for every output dtype (values are exact dyadics representable in f64).
        let mut ref_f32_bits = vec![0u32; total];
        let mut ref_bf16_u16 = vec![0u16; total];
        let mut ref_f16_u16 = vec![0u16; total];
        for tok in 0..n as usize {
            for rm in 0..m as usize {
                let idx = tok * (m as usize) + rm;
                let exact_v = (exact_ints[idx] as f64) * 2.0f64.powi(-6)
                    * (post_scale as f64)
                    * (row_scales[rm] as f64)
                    + (bias_f32[rm] as f64);
                let as_f32 = exact_v as f32;
                ref_f32_bits[idx] = as_f32.to_bits();
                ref_bf16_u16[idx] = cpu_f32_to_bf16_rne(as_f32);
                ref_f16_u16[idx] = cpu_f32_to_f16_rne(as_f32);
            }
        }

        for (label, vk) in &backends {
            let d_rsc = vk
                .create_ro_bytes_padded("v2_rsc", bytemuck::cast_slice(&row_scales))
                .expect("d_rsc");
            let d_bias = vk
                .create_ro_bytes_padded("v2_bias", bytemuck::cast_slice(&bias_f32))
                .expect("d_bias");

            for &split_k in &[1u32, 4u32, 8u32] {
                let mut parts_i64: Vec<u32> = Vec::with_capacity((split_k as usize) * total * 4);
                let mut parts_u128: Vec<u32> = Vec::with_capacity((split_k as usize) * total * 8);
                for kz in 0..split_k {
                    for &val in &exact_ints {
                        // Partition val deterministically across split_k chunks with positive+negative cancellation!
                        let chunk = if split_k == 1 {
                            val
                        } else if kz + 1 == split_k {
                            let mut rem = val;
                            for p in 0..(split_k - 1) {
                                let piece = if p % 2 == 0 {
                                    (val / (split_k as i64)) + 1024 * ((p as i64) + 1)
                                } else {
                                    (val / (split_k as i64)) - 1024 * (p as i64)
                                };
                                rem -= piece;
                            }
                            rem
                        } else if kz % 2 == 0 {
                            (val / (split_k as i64)) + 1024 * ((kz as i64) + 1)
                        } else {
                            (val / (split_k as i64)) - 1024 * (kz as i64)
                        };
                        parts_i64.extend_from_slice(&cpu_make_sticky_i64_part(chunk, -6, 0));
                        let sgn = u32::from(chunk < 0);
                        let mag = chunk.unsigned_abs();
                        parts_u128.extend_from_slice(&cpu_make_sticky_u128_part(0, mag, -6, sgn, 0));
                    }
                }
                let d_part_i64 = vk
                    .create_ro_bytes_padded("v2_pi64", bytemuck::cast_slice(&parts_i64))
                    .expect("d_part_i64");
                let d_part_u128 = vk
                    .create_ro_bytes_padded("v2_pu128", bytemuck::cast_slice(&parts_u128))
                    .expect("d_part_u128");

                // Test FP32, BF16, FP16 outputs on BOTH StickySplitKPartI64 and StickySplitKPartU128.
                for &(out_dt, is_16b) in &[
                    (LSI4_DTYPE_F32 as u32, false),
                    (crate::common::dtypes::LSI4_DTYPE_BF16 as u32, true),
                    (LSI4_DTYPE_F16 as u32, true),
                ] {
                    let dtypes_pk =
                        (out_dt << 8) | ((LSI4_DTYPE_F32 as u32) << 16);
                    let out_bytes = if is_16b { total * 2 + 4 } else { total * 4 };
                    let d_out_i64 = vk.create_rw_zero_buf("v2_out_i64", out_bytes).expect("out_i64");
                    let d_out_u128 = vk.create_rw_zero_buf("v2_out_u128", out_bytes).expect("out_u128");

                    vk.launch_splitk_reduce_sticky_i64(
                        &d_part_i64,
                        Some(&d_rsc),
                        Some(&d_bias),
                        &d_out_i64,
                        ps_sig32,
                        ps_exp_flags,
                        m,
                        n,
                        split_k,
                        dtypes_pk,
                        0,
                        0,
                        LSI4_DTYPE_F32 as u32,
                    )
                    .expect("launch_splitk_reduce_sticky_i64");

                    vk.launch_splitk_reduce_sticky_u128(
                        &d_part_u128,
                        Some(&d_rsc),
                        Some(&d_bias),
                        &d_out_u128,
                        ps_sig32,
                        ps_exp_flags,
                        m,
                        n,
                        split_k,
                        dtypes_pk,
                        0,
                        0,
                        LSI4_DTYPE_F32 as u32,
                    )
                    .expect("launch_splitk_reduce_sticky_u128");

                    if !is_16b {
                        let mut g64 = vec![0u32; total];
                        let mut g128 = vec![0u32; total];
                        vk.readback_into(&d_out_i64, &mut g64).expect("rb g64");
                        vk.readback_into(&d_out_u128, &mut g128).expect("rb g128");
                        assert_eq!(g64, ref_f32_bits, "[{}] i64 split_k={} FP32 mismatch", label, split_k);
                        assert_eq!(g128, ref_f32_bits, "[{}] u128 split_k={} FP32 mismatch", label, split_k);
                    } else {
                        let mut g64 = vec![0u16; total];
                        let mut g128 = vec![0u16; total];
                        vk.readback_into(&d_out_i64, &mut g64).expect("rb g64 16b");
                        vk.readback_into(&d_out_u128, &mut g128).expect("rb g128 16b");
                        let exp = if out_dt == LSI4_DTYPE_F16 as u32 {
                            &ref_f16_u16
                        } else {
                            &ref_bf16_u16
                        };
                        assert_eq!(&g64, exp, "[{}] i64 split_k={} dt={} mismatch", label, split_k, out_dt);
                        assert_eq!(&g128, exp, "[{}] u128 split_k={} dt={} mismatch", label, split_k, out_dt);
                    }
                }
            }

            // Verify Lean Theorem 7 (vulkan_sticky_i64_and_u128_merge_no_overflow_exact) boundaries
            // across both Profile_Full (native i64/u64) and Profile_Core13 (emulated uvec2):
            // (a) StickySplitKPartI64 msb=61, d=1, shr_ovf=2:
            //     (2^62 - 1, exp2=1) + (3, exp2=0) = 2^63 + 1 -> exact +2^63 (0x5F000000 f32, never negative)
            //     and negative mirror -> exact -2^63 (0xDF000000 f32).
            let (u_sig32, u_ef) = cpu_encode_post_scale_sig32(1.0f32);
            let i64_ovf_parts: Vec<u32> = [
                // kz = 0: elem 0 = +(2^62 - 1) * 2^1, elem 1 = -(2^62 - 1) * 2^1
                cpu_make_sticky_i64_part((1i64 << 62) - 1, 1, 0),
                cpu_make_sticky_i64_part(-((1i64 << 62) - 1), 1, 0),
                // kz = 1: elem 0 = +3 * 2^0, elem 1 = -3 * 2^0
                cpu_make_sticky_i64_part(3, 0, 0),
                cpu_make_sticky_i64_part(-3, 0, 0),
            ]
            .concat();
            let d_i64_ovf = vk
                .create_ro_bytes_padded("v2_i64_ovf_bnd", bytemuck::cast_slice(&i64_ovf_parts))
                .expect("d_i64_ovf");
            let d_i64_ovf_out = vk
                .create_rw_zero_buf("v2_i64_ovf_out", 16)
                .expect("d_i64_ovf_out");
            vk.launch_splitk_reduce_sticky_i64(
                &d_i64_ovf,
                None,
                None,
                &d_i64_ovf_out,
                u_sig32,
                u_ef,
                2,
                1,
                2,
                (LSI4_DTYPE_F32 as u32) << 8,
                0,
                0,
                0,
            )
            .expect("launch_splitk_reduce_sticky_i64 msb=61 boundary");
            let mut got_i64_ovf = [0u32; 2];
            vk.readback_into(&d_i64_ovf_out, &mut got_i64_ovf)
                .expect("rb i64_ovf");
            assert_eq!(
                got_i64_ovf[0],
                0x5F00_0000u32,
                "[{}] StickyAccI64 msb=61 (2^62-1,1)+(3,0) must produce exact +2^63 (0x5F000000), got {:#010x}",
                label,
                got_i64_ovf[0]
            );
            assert_eq!(
                got_i64_ovf[1],
                0xDF00_0000u32,
                "[{}] StickyAccI64 msb=61 (-(2^62-1),1)+(-3,0) must produce exact -2^63 (0xDF000000), got {:#010x}",
                label,
                got_i64_ovf[1]
            );

            // (b) StickySplitKPartI64 msb=61, d=1 zero false-sticky-carry witness:
            //     ((2^62 - 1, 1) + (1, 0)) sticky-shifts to (2^62 - 1, 1) (never 2^62!), so adding
            //     (-(2^62 - 1), 1) cancels to exact 0.0f32 (0x00000000).
            let i64_no_fsc_parts: Vec<u32> = [
                cpu_make_sticky_i64_part((1i64 << 62) - 1, 1, 0),
                cpu_make_sticky_i64_part(1, 0, 0),
                cpu_make_sticky_i64_part(-((1i64 << 62) - 1), 1, 0),
            ]
            .concat();
            let d_i64_fsc = vk
                .create_ro_bytes_padded("v2_i64_fsc_bnd", bytemuck::cast_slice(&i64_no_fsc_parts))
                .expect("d_i64_fsc");
            let d_i64_fsc_out = vk
                .create_rw_zero_buf("v2_i64_fsc_out", 16)
                .expect("d_i64_fsc_out");
            vk.launch_splitk_reduce_sticky_i64(
                &d_i64_fsc,
                None,
                None,
                &d_i64_fsc_out,
                u_sig32,
                u_ef,
                1,
                1,
                3,
                (LSI4_DTYPE_F32 as u32) << 8,
                0,
                0,
                0,
            )
            .expect("launch_splitk_reduce_sticky_i64 zero-false-sticky-carry");
            let mut got_i64_fsc = [0u32; 1];
            vk.readback_into(&d_i64_fsc_out, &mut got_i64_fsc)
                .expect("rb i64_fsc");
            assert_eq!(
                got_i64_fsc[0],
                0x0000_0000u32,
                "[{}] StickyAccI64 msb=61 zero false-sticky-carry witness must yield 0.0f32, got {:#010x}",
                label,
                got_i64_fsc[0]
            );

            // (c) StickySplitKPartU128 msb=125, shr_ovf=2 direct + chained rh < 2^62 closure:
            //     1) Direct 2-part: (hi=2^62-1, lo=u64::MAX, exp2=1) + (0, 3, exp2=0) = 2^127 + 1 -> +2^127 (0x7F000000).
            //     2) Chained 4-part: (2^126-1)*2^-99 + 3*2^-100 + (2^126-1)*2^-100 + (2^126-1)*2^-100
            //        = 2^28 - 2^-100 -> exact +2^28 (0x4D800000). Without shr_ovf=2 closure, step 1 leaks
            //        rh = 2^62 (msb=126) and step 3 wraps ah mod 2^64.
            let u128_ovf2_parts: Vec<u32> = [
                cpu_make_sticky_u128_part((1u64 << 62) - 1, u64::MAX, 1, 0, 0),
                cpu_make_sticky_u128_part(0, 3, 0, 0, 0),
            ]
            .concat();
            let d_u128_ovf2 = vk
                .create_ro_bytes_padded("v2_u128_ovf2", bytemuck::cast_slice(&u128_ovf2_parts))
                .expect("d_u128_ovf2");
            let d_u128_ovf2_out = vk
                .create_rw_zero_buf("v2_u128_ovf2_out", 16)
                .expect("d_u128_ovf2_out");
            vk.launch_splitk_reduce_sticky_u128(
                &d_u128_ovf2,
                None,
                None,
                &d_u128_ovf2_out,
                u_sig32,
                u_ef,
                1,
                1,
                2,
                (LSI4_DTYPE_F32 as u32) << 8,
                0,
                0,
                0,
            )
            .expect("launch_splitk_reduce_sticky_u128 msb=125 2-part");
            let mut got_u128_ovf2 = [0u32; 1];
            vk.readback_into(&d_u128_ovf2_out, &mut got_u128_ovf2)
                .expect("rb u128_ovf2");
            assert_eq!(
                got_u128_ovf2[0],
                0x7F00_0000u32,
                "[{}] StickySuperAccI128 msb=125 2-part shr_ovf=2 must yield exact +2^127 (0x7F000000), got {:#010x}",
                label,
                got_u128_ovf2[0]
            );

            let u128_chain_parts: Vec<u32> = [
                cpu_make_sticky_u128_part((1u64 << 62) - 1, u64::MAX, -99, 0, 0),
                cpu_make_sticky_u128_part(0, 3, -100, 0, 0),
                cpu_make_sticky_u128_part((1u64 << 62) - 1, u64::MAX, -100, 0, 0),
                cpu_make_sticky_u128_part((1u64 << 62) - 1, u64::MAX, -100, 0, 0),
            ]
            .concat();
            let d_u128_chain = vk
                .create_ro_bytes_padded("v2_u128_chain", bytemuck::cast_slice(&u128_chain_parts))
                .expect("d_u128_chain");
            let d_u128_chain_out = vk
                .create_rw_zero_buf("v2_u128_chain_out", 16)
                .expect("d_u128_chain_out");
            vk.launch_splitk_reduce_sticky_u128(
                &d_u128_chain,
                None,
                None,
                &d_u128_chain_out,
                u_sig32,
                u_ef,
                1,
                1,
                4,
                (LSI4_DTYPE_F32 as u32) << 8,
                0,
                0,
                0,
            )
            .expect("launch_splitk_reduce_sticky_u128 msb=125 4-part closure");
            let mut got_u128_chain = [0u32; 1];
            vk.readback_into(&d_u128_chain_out, &mut got_u128_chain)
                .expect("rb u128_chain");
            assert_eq!(
                got_u128_chain[0],
                (2.0f32).powi(28).to_bits(),
                "[{}] StickySuperAccI128 msb=125 4-part shr_ovf=2 closure must yield exact +2^28 (0x4D800000), got {:#010x}",
                label,
                got_u128_chain[0]
            );

            // Verify 128-bit huge-exponent-span cancellation (exceeding 62 bits!) where u128 stays exact.
            // (+2^90) + (-2^90) + 1.5 -> exact 1.5f32!
            let huge_parts: Vec<u32> = [
                cpu_make_sticky_u128_part(1u64 << 26, 0, 0, 0, 0), // +2^90
                cpu_make_sticky_u128_part(0, 3, -1, 0, 0),         // +1.5
                cpu_make_sticky_u128_part(1u64 << 26, 0, 0, 1, 0), // -2^90
            ]
            .concat();
            let d_huge = vk
                .create_ro_bytes_padded("v2_huge_u128", bytemuck::cast_slice(&huge_parts))
                .expect("d_huge");
            let d_huge_out = vk.create_rw_zero_buf("v2_huge_out", 16).expect("d_huge_out");
            vk.launch_splitk_reduce_sticky_u128(
                &d_huge,
                None,
                None,
                &d_huge_out,
                u_sig32,
                u_ef,
                1,
                1,
                3,
                (LSI4_DTYPE_F32 as u32) << 8,
                0,
                0,
                0,
            )
            .expect("launch_splitk_reduce_sticky_u128 huge cancel");
            let mut got_huge = [0u32; 1];
            vk.readback_into(&d_huge_out, &mut got_huge).expect("rb huge");
            assert_eq!(
                got_huge[0],
                1.5f32.to_bits(),
                "[{}] StickySuperAccI128 90-bit cancellation must recover exact 1.5f32",
                label
            );

            // Verify v03_epilogue_f32_to_out (row-major FP32 -> BF16 with post_scale + bias).
            let c_in: Vec<f32> = (0..total).map(|i| (i as f32) * 0.5f32 - 12.25f32).collect();
            let d_c = vk
                .create_ro_bytes_padded("v2_ep_c", bytemuck::cast_slice(&c_in))
                .expect("d_c");
            let d_ep_out = vk.create_rw_zero_buf("v2_ep_out", total * 2 + 4).expect("d_ep_out");
            vk.v03_epilogue_f32_to_out(
                &d_c,
                Some(&d_bias),
                &d_ep_out,
                0.5f32,
                m,
                n,
                LSI4_DTYPE_F32 as u32,
                crate::common::dtypes::LSI4_DTYPE_BF16 as u32,
                true,
            )
            .expect("v03_epilogue_f32_to_out");
            let mut got_ep = vec![0u16; total];
            vk.readback_into(&d_ep_out, &mut got_ep).expect("rb ep");
            for tok in 0..n as usize {
                for rm in 0..m as usize {
                    let idx = tok * (m as usize) + rm;
                    let exp = cpu_f32_to_bf16_rne(((c_in[idx] as f64) * 0.5 + (bias_f32[rm] as f64)) as f32);
                    assert_eq!(got_ep[idx], exp, "[{}] epilogue_f32_to_out mismatch idx={}", label, idx);
                }
            }
        }
    }

    #[test]
    fn test_vulkan_phase_v2_dequant_clz_raw_swizzled_and_csr_patch_parity() {
        let backends = phase_v2_matrix_backends();

        // 1. Real CLZ octave BF16 & FP32 lossless roundtrip fixtures
        let raw_bf16: Vec<u16> = (0..4096usize)
            .map(|i| {
                if i % 37 == 0 {
                    0u16
                } else if i % 53 == 0 {
                    0x8000u16
                } else if i % 71 == 0 {
                    0x0007u16 // subnormal BF16
                } else {
                    let v = (((i * 73) % 1001) as f32 - 500.0f32) * 0.015625f32;
                    cpu_f32_to_bf16_rne(v)
                }
            })
            .collect();
        let bf16_bufs = crate::codec::pack_bf16_for_gpu_dequant(&raw_bf16);

        let raw_f32: Vec<u32> = (0..2048usize)
            .map(|i| {
                if i % 29 == 0 {
                    0u32
                } else if i % 43 == 0 {
                    0x0000_0005u32 // subnormal FP32
                } else {
                    ((((i * 131) % 2003) as f32 - 1000.0f32) * 0.00390625f32).to_bits()
                }
            })
            .collect();
        let f32_bufs = crate::codec::pack_f32_for_gpu_dequant(&raw_f32);

        // 2. Raw dequant fixture: NVFP4 + UE4M3 blk16 scale + tensor_scale_s2
        let dq_rows = 8u32;
        let dq_cols = 64u32;
        let e2m1_lut: [f32; 16] = [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ];
        let mut w_nvfp4_words = vec![0u32; (dq_rows * dq_cols / 8) as usize];
        let mut sc_e4m3_bytes = vec![0u8; (dq_rows * (dq_cols / 16)) as usize];
        let mut ref_nvfp4_f32 = vec![0u32; (dq_rows * dq_cols) as usize];
        let s2 = 0.25f32;
        for b in 0..sc_e4m3_bytes.len() {
            // Valid normal positive E4M3 codes (exp in 4..10, mant in 0..7)
            let e = ((b % 6) + 4) as u8;
            let m_bits = (b % 8) as u8;
            sc_e4m3_bytes[b] = (e << 3) | m_bits;
        }
        for r in 0..dq_rows {
            for c in 0..dq_cols {
                let idx = (r * dq_cols + c) as usize;
                let nib = ((r * 7 + c * 3) & 0xF) as u32;
                w_nvfp4_words[idx >> 3] |= nib << ((idx & 7) * 4);
                let blk = (r * (dq_cols / 16) + (c >> 4)) as usize;
                let sb = sc_e4m3_bytes[blk];
                let e = ((sb >> 3) & 0xF) as i32;
                let mf = (sb & 0x7) as f32;
                let sc_val = (1.0f32 + mf / 8.0f32) * 2.0f32.powi(e - 7);
                let eff_sc = s2 * sc_val;
                ref_nvfp4_f32[idx] = (e2m1_lut[nib as usize] * eff_sc).to_bits();
            }
        }

        // 3. NAT_CSR patch GEMM fixture (M=19, N=3, K=256, 96 entries/row exercising 64-lane tree!)
        let csr_m = 19u32;
        let csr_n = 3u32;
        let csr_k = 256u32;
        let mut row_offsets = Vec::with_capacity(csr_m as usize + 1);
        let mut col_k = Vec::new();
        let mut vals_f32 = Vec::new();
        row_offsets.push(0u32);
        for r in 0..csr_m {
            for j in 0..96u32 {
                let kc = (r * 13 + j * 2) % csr_k;
                let v = (((r * 11 + j * 5) % 41) as f32 - 20.0f32) * 0.125f32;
                col_k.push(kc);
                vals_f32.push(v);
            }
            row_offsets.push(col_k.len() as u32);
        }
        let x_csr_f16: Vec<u16> = (0..(csr_n * csr_k) as usize)
            .map(|i| cpu_f32_to_f16_rne((((i * 19) % 31) as f32 - 15.0f32) * 0.25f32))
            .collect();
        let c_init: Vec<f32> = (0..(csr_n * csr_m) as usize)
            .map(|i| (i as f32) * 0.5f32 - 4.0f32)
            .collect();

        // Exact Wave32 pairwise binary tree reference matching csr_patch_gemm_f32 bit-for-bit.
        let mut ref_csr_out = vec![0u32; (csr_n * csr_m) as usize];
        for col_n in 0..csr_n as usize {
            for row_m in 0..csr_m as usize {
                let beg = row_offsets[row_m] as usize;
                let end = row_offsets[row_m + 1] as usize;
                let mut lanes = [0.0f32; 64];
                for lane in 0..64usize {
                    let mut acc = 0.0f32;
                    let mut idx = beg + lane;
                    while idx < end {
                        let xv = cpu_f16_to_f32(x_csr_f16[col_n * (csr_k as usize) + (col_k[idx] as usize)]);
                        acc += vals_f32[idx] * xv;
                        idx += 64;
                    }
                    lanes[lane] = acc;
                }
                let mut off = 16usize;
                while off >= 1 {
                    let prev = lanes;
                    for lane in 0..64usize {
                        lanes[lane] = prev[lane] + prev[lane ^ off];
                    }
                    off >>= 1;
                }
                let wg_sum = lanes[0] + lanes[32];
                let dst = col_n * (csr_m as usize) + row_m;
                ref_csr_out[dst] = (c_init[dst] + wg_sum).to_bits();
            }
        }

        // 4. Swizzled tile decode fixture (subfmt 22 BF16 direct, 1 tile = [16 x 64])
        let sw_m = 16u32;
        let sw_k = 64u32;
        // Layout for subfmt=22, scale_fmt=5, va_slices=5 (1024 B sm_hi + 256 B c2 = 1280 B),
        // sc_stride=16 B, aux_stride=128 B (aux_stride_units=2).
        let mut planes_bytes = vec![0u8; 1600];
        let sc_rel = 1280u32;
        let aux_rel = 1312u32;
        let mut ref_sw_f32 = vec![0u32; (sw_m * sw_k) as usize];
        for r in 0..16u32 {
            let e_top = 127u32 + (r & 3);
            planes_bytes[(sc_rel + r) as usize] = e_top as u8;
            for j in 0..64u32 {
                let g = j >> 4;
                let g_pair = g >> 1;
                let sub = g & 1;
                let jb = j & 7;
                let tlane8 = (((j >> 3) & 1) << 4) | r;
                let bo_iu8 = g * 256 + tlane8 * 8 + jb;
                let sign = (r ^ j) & 1;
                let de_sub = (r + j) % 7; // 0..6 -> non-zero
                let mant = (r * 7 + j) & 0x7F;
                planes_bytes[bo_iu8 as usize] = ((sign << 7) | mant) as u8;
                // Write 2 low bits of de_sub into cw at va_off + 1024 + tlane8*8 + g_pair*4
                let cw_off = (1024 + tlane8 * 8 + g_pair * 4) as usize;
                let mut cw = u32::from_le_bytes(planes_bytes[cw_off..cw_off + 4].try_into().unwrap());
                cw |= (de_sub & 3) << (sub * 16 + jb * 2);
                planes_bytes[cw_off..cw_off + 4].copy_from_slice(&cw.to_le_bytes());
                // Write high bit of de_sub into aux at aux_rel + tlane8*4
                let hw_off = (aux_rel + tlane8 * 4) as usize;
                let mut hw = u32::from_le_bytes(planes_bytes[hw_off..hw_off + 4].try_into().unwrap());
                hw |= ((de_sub >> 2) & 1) << (g * 8 + jb);
                planes_bytes[hw_off..hw_off + 4].copy_from_slice(&hw.to_le_bytes());

                let bf16_bits = (sign << 15) | (((e_top - de_sub) & 0xFF) << 7) | mant;
                ref_sw_f32[(r * sw_k + j) as usize] = bf16_bits << 16;
            }
        }
        let mut mc_plan = vec![0u32; 32 + 8];
        mc_plan[27] = 1; // LSI4_MC_WORD_BUCKET_COUNT = 27
        let bbase = 32usize;
        mc_plan[bbase + 0] = 0; // plane_off
        mc_plan[bbase + 1] = 0; // va_rel_off
        mc_plan[bbase + 2] = sc_rel; // sc_rel_off
        mc_plan[bbase + 3] = aux_rel; // aux_rel_off
        mc_plan[bbase + 4] = 22u32 | (5u32 << 8) | (5u32 << 16) | (2u32 << 24); // subfmt=22, sc_fmt=5, va_slices=5, aux=2*64
        mc_plan[bbase + 5] = crate::common::dtypes::LSI4_DTYPE_BF16 as u32;

        for (label, vk) in &backends {
            // 1a. CLZ BF16
            let (got_bf16, bf16_ms) = vk.dequant_bf16_verify(&bf16_bufs).expect("dequant_bf16_verify");
            assert_eq!(got_bf16, raw_bf16, "[{}] CLZ BF16 dequant mismatch", label);
            assert!(bf16_ms.is_finite() && bf16_ms >= 0.0);

            // 1b. CLZ FP32
            let (got_f32, f32_ms) = vk.dequant_f32_verify(&f32_bufs).expect("dequant_f32_verify");
            assert_eq!(got_f32, raw_f32, "[{}] CLZ FP32 dequant mismatch", label);
            assert!(f32_ms.is_finite() && f32_ms >= 0.0);

            // 2. Raw NVFP4 + UE4M3 dequant
            let d_w = vk
                .create_ro_bytes_padded("v2_nvfp4_w", bytemuck::cast_slice(&w_nvfp4_words))
                .expect("d_w");
            let d_sc = vk.create_ro_bytes_padded("v2_nvfp4_sc", &sc_e4m3_bytes).expect("d_sc");
            let d_out = vk
                .create_rw_zero_buf("v2_nvfp4_out", (dq_rows * dq_cols * 4) as usize)
                .expect("d_out");
            let dtypes_pk = (LSI4_DTYPE_NVFP4 as u32)
                | ((crate::common::dtypes::LSI4_DTYPE_UE4M3 as u32) << 8)
                | (1u32 << 24); // op_mode=1
            let scale_cfg = 3u32; // LSI4_GPU_COMP_SCALE_PER_BLK16
            vk.launch_dequant_raw_to_f32(
                &d_w,
                Some(&d_sc),
                None,
                None,
                None,
                &d_out,
                s2,
                0,
                dq_rows,
                dq_rows,
                dq_cols,
                dtypes_pk,
                scale_cfg,
                16,
                dq_cols / 16,
            )
            .expect("launch_dequant_raw_to_f32");
            let mut got_nvfp4 = vec![0u32; (dq_rows * dq_cols) as usize];
            vk.readback_into(&d_out, &mut got_nvfp4).expect("rb nvfp4");
            assert_eq!(got_nvfp4, ref_nvfp4_f32, "[{}] dequant_raw_to_f32 NVFP4 mismatch", label);

            // 3. NAT_CSR patch GEMM
            let d_ro = vk.create_ro_bytes_padded("v2_csr_ro", bytemuck::cast_slice(&row_offsets)).expect("d_ro");
            let d_ck = vk.create_ro_bytes_padded("v2_csr_ck", bytemuck::cast_slice(&col_k)).expect("d_ck");
            let d_vl = vk.create_ro_bytes_padded("v2_csr_vl", bytemuck::cast_slice(&vals_f32)).expect("d_vl");
            let d_xc = vk.create_ro_bytes_padded("v2_csr_x", bytemuck::cast_slice(&x_csr_f16)).expect("d_xc");
            let d_co = vk.create_ro_bytes_padded("v2_csr_c", bytemuck::cast_slice(&c_init)).expect("d_co");
            vk.launch_csr_patch_gemm_f32(
                &d_ro,
                &d_ck,
                &d_vl,
                &d_xc,
                &d_co,
                csr_m,
                csr_n,
                csr_k,
                LSI4_DTYPE_F16 as u32,
            )
            .expect("launch_csr_patch_gemm_f32");
            let mut got_csr = vec![0u32; (csr_n * csr_m) as usize];
            vk.readback_into(&d_co, &mut got_csr).expect("rb csr");
            assert_eq!(got_csr, ref_csr_out, "[{}] csr_patch_gemm_f32 mismatch", label);

            // 4. Swizzled tile decode (subfmt 22 BF16)
            let d_pl = vk.create_ro_bytes_padded("v2_sw_pl", &planes_bytes).expect("d_pl");
            let d_mc = vk.create_ro_bytes_padded("v2_sw_mc", bytemuck::cast_slice(&mc_plan)).expect("d_mc");
            let d_so = vk.create_rw_zero_buf("v2_sw_out", (sw_m * sw_k * 4) as usize).expect("d_so");
            vk.launch_dequant_swizzled_tile_to_f32(
                &d_pl,
                &d_mc,
                None,
                &d_so,
                planes_bytes.len() as u32,
                sw_m,
                sw_k,
                0,
                sw_m,
                crate::common::dtypes::LSI4_DTYPE_BF16 as u32,
            )
            .expect("launch_dequant_swizzled_tile_to_f32");
            let mut got_sw = vec![0u32; (sw_m * sw_k) as usize];
            vk.readback_into(&d_so, &mut got_sw).expect("rb sw");
            assert_eq!(got_sw, ref_sw_f32, "[{}] dequant_swizzled_tile_to_f32 subfmt=22 mismatch", label);
        }
    }

    #[test]
    fn test_vulkan_phase_v3_linear_parity_and_tier_storage_subgroup_matrix() {
        use crate::codec::{encode_tcas_v3, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{
            DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
            LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
        };
        use crate::common::gpu_abi_layout::{
            parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
            AccuracyMode, TensorRole, LSI4_BACKEND_VULKAN, MC_BUCKET_STRIDE_WORDS,
            MC_BUCKET_WORD_AUX_OFFSET, MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET,
            MC_BUCKET_WORD_SCALE_OFFSET, MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT,
            MC_BUCKET_WORD_VA_OFFSET, MC_PLAN_HEADER_WORDS, MC_WORD_COMP_CFG0,
            MC_WORD_GROUP_SIZE_PACKED, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS,
            MC_WORD_PLANES_BYTE_LEN, MC_WORD_SCALE_COLS, MC_WORD_STATIC_FLAGS,
            PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
            PLANE_FLAG_SWIZZLED_EV_OD, PLANE_ID_GPU_EXEC_META, PLANE_TIER_BIAS,
            PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_W_SUM,
        };
        use crate::common::prng::splitmix64_next;
        use crate::runtime::{Lsi4Runtime, Lsi4RuntimeOpts};

        let Ok(base_vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.3 linear parity: no Vulkan 1.3+ device available");
            return;
        };
        assert!(base_vk.has_v03_linear_shaders(), "Phase V.3 SPIR-V binaries missing");

        // 1. stage_tile_to_linear bit-exact round-trip check (direction=0 then direction=1).
        {
            let m = 32u32;
            let k = 128u32;
            let mut rng = 0x57A6_E001_u64;
            let src_u16: Vec<u16> = (0..(m * k) as usize)
                .map(|_| (splitmix64_next(&mut rng) & 0xFFFF) as u16)
                .collect();
            let b_src = base_vk
                .create_ro_bytes_padded("v3_stage_src", bytemuck::cast_slice(&src_u16))
                .expect("b_src");
            let b_mid = base_vk
                .create_rw_zero_buf("v3_stage_mid", src_u16.len() * 2)
                .expect("b_mid");
            let b_dst = base_vk
                .create_rw_zero_buf("v3_stage_dst", src_u16.len() * 2)
                .expect("b_dst");
            base_vk
                .launch_stage_tile_to_linear(&b_src, &b_mid, m, k, 2, 0)
                .expect("stage fwd");
            base_vk
                .launch_stage_tile_to_linear(&b_mid, &b_dst, m, k, 2, 1)
                .expect("stage inv");
            let mut got = vec![0u16; src_u16.len()];
            base_vk.readback_into(&b_dst, &mut got).expect("rb stage");
            assert_eq!(got, src_u16, "stage_tile_to_linear round-trip mismatch");
        }

        // 2. Build all 7 input dtypes (64x128) encoded via canonical encode_tcas_v3.
        let m = 64u32;
        let k = 128u32;
        let mut rng = 0x7D77_BEEF_1234_5678u64;

        let bf16_raw: Vec<u16> = (0..(m * k) as usize)
            .map(|_| {
                let r = splitmix64_next(&mut rng);
                let s = ((r >> 3) & 1) as u16;
                let e = 124u16 + (((r >> 8) as u16) & 3);
                let mt = ((r >> 16) as u16) & 0x7F;
                (s << 15) | (e << 7) | mt
            })
            .collect();
        let fp16_raw: Vec<u16> = (0..(m * k) as usize)
            .map(|_| {
                let r = splitmix64_next(&mut rng);
                let s = ((r >> 3) & 1) as u16;
                let e = 12u16 + (((r >> 8) as u16) & 3);
                let mt = ((r >> 16) as u16) & 0x3FF;
                (s << 15) | (e << 10) | mt
            })
            .collect();
        let fp8_raw: Vec<u8> = (0..(m * k) as usize)
            .map(|_| {
                let r = splitmix64_next(&mut rng);
                let s = ((r >> 3) & 1) as u8;
                let e = 6u8 + (((r >> 8) as u8) & 3);
                let mt = ((r >> 16) as u8) & 0x7;
                (s << 7) | (e << 3) | mt
            })
            .collect();
        let i8_raw: Vec<u8> = (0..(m * k) as usize)
            .map(|_| (((splitmix64_next(&mut rng) % 15) as i8) - 7) as u8)
            .collect();
        let mut u4_raw = vec![0u8; (m * k / 2) as usize];
        let mut nvfp4_raw = vec![0u8; (m * k / 2) as usize];
        for q in 0..((m * k / 4) as usize) {
            let r = splitmix64_next(&mut rng);
            let l0 = (r & 1) as usize;
            let l1 = 2 + (((r >> 2) & 1) as usize);
            let mut gq = [0u8; 4];
            gq[l0] = (1 + ((r >> 4) % 7)) as u8;
            gq[l1] = (1 + ((r >> 12) % 7)) as u8;
            u4_raw[q * 2] = (gq[0] & 0xF) | ((gq[1] & 0xF) << 4);
            u4_raw[q * 2 + 1] = (gq[2] & 0xF) | ((gq[3] & 0xF) << 4);
            let mut nq = [0u8; 4];
            nq[l0] = (1 + ((r >> 4) % 7)) as u8;
            nq[l1] = (1 + ((r >> 12) % 7)) as u8;
            nvfp4_raw[q * 2] = (nq[0] & 0xF) | ((nq[1] & 0xF) << 4);
            nvfp4_raw[q * 2 + 1] = (nq[2] & 0xF) | ((nq[3] & 0xF) << 4);
        }
        let fp32_raw: Vec<u32> = (0..(m * k) as usize)
            .map(|_| {
                let r = splitmix64_next(&mut rng);
                let s = ((r >> 3) & 1) as u32;
                let e = 124u32 + (((r >> 8) as u32) & 3);
                let mt = ((r >> 16) as u32) & 0x007F_FFFF;
                (s << 31) | (e << 23) | mt
            })
            .collect();

        // Exact integer-valued activations so BF16/FP16/FP32/Int8 paths have deterministic exact dots.
        let x_bf16_n16: Vec<u16> = (0..(16 * k as usize))
            .map(|i| {
                let v = ((i % 7) as i32 - 3) as f32 * 0.25;
                (v.to_bits() >> 16) as u16
            })
            .collect();
        let x_fp16_n16: Vec<u16> = (0..(16 * k as usize))
            .map(|i| {
                let v = ((i % 7) as i32 - 3) as f32 * 0.25;
                crate::common::float_formats::f32_to_f16_bits_rne_safe(v)
            })
            .collect();
        let x_fp32_n16: Vec<f32> = (0..(16 * k as usize))
            .map(|i| ((i % 7) as i32 - 3) as f32 * 0.25)
            .collect();

        let dtype_cases: Vec<(&str, DtypeCode, u8, u8, u8, Vec<u8>, Vec<u8>)> = vec![
            (
                "BF16",
                DtypeCode::BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                bytemuck::cast_slice(&bf16_raw).to_vec(),
                bytemuck::cast_slice(&x_bf16_n16).to_vec(),
            ),
            (
                "FP16",
                DtypeCode::F16,
                LSI4_DTYPE_F16,
                LSI4_DTYPE_F16,
                LSI4_DTYPE_F16,
                bytemuck::cast_slice(&fp16_raw).to_vec(),
                bytemuck::cast_slice(&x_fp16_n16).to_vec(),
            ),
            (
                "FP8_E4M3",
                DtypeCode::F8E4M3,
                LSI4_DTYPE_F8_E4M3,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                fp8_raw,
                bytemuck::cast_slice(&x_bf16_n16).to_vec(),
            ),
            (
                "W8A8_INT8",
                DtypeCode::I8,
                LSI4_DTYPE_I8,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                i8_raw,
                bytemuck::cast_slice(&x_bf16_n16).to_vec(),
            ),
            (
                "GPTQ_INT4",
                DtypeCode::U4,
                LSI4_DTYPE_U4_PACKED,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                u4_raw,
                bytemuck::cast_slice(&x_bf16_n16).to_vec(),
            ),
            (
                "NVFP4",
                DtypeCode::Nvfp4,
                LSI4_DTYPE_NVFP4,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                nvfp4_raw,
                bytemuck::cast_slice(&x_bf16_n16).to_vec(),
            ),
            (
                "FP32",
                DtypeCode::F32,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                LSI4_DTYPE_F32,
                bytemuck::cast_slice(&fp32_raw).to_vec(),
                bytemuck::cast_slice(&x_fp32_n16).to_vec(),
            ),
        ];

        // 3. Test precompiled Lsi4LinearPlan via Lsi4Runtime(LSI4_BACKEND_VULKAN) across all 7 dtypes (N=1 & N=16).
        let rt_opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_VULKAN,
            ..Default::default()
        };
        let rt = Lsi4Runtime::new(Some(&rt_opts)).expect("Lsi4Runtime(Vulkan)");

        let mut encoded_cases = Vec::new();
        for (name, dc, w_dt, a_dt, o_dt, raw, x_all) in &dtype_cases {
            let spec = TcasV3EncodeSpec {
                native_dtype: *dc,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                m_rows: m,
                k_cols: k,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                bitwise_strict: *dc == DtypeCode::F32,
                ..Default::default()
            };
            let enc = encode_tcas_v3(&spec, raw).expect("encode_tcas_v3");
            assert!(
                enc.payload.len() < raw.len(),
                "{}: encoded {} >= native {}",
                name,
                enc.payload.len(),
                raw.len()
            );

            let plan_bl = rt
                .create_linear_plan(
                    &enc.desc,
                    enc.payload.as_ptr() as *const c_void,
                    enc.payload.len(),
                    None,
                    0,
                    0,
                )
                .expect("create_linear_plan BitLock");
            let mut desc_raw = enc.desc;
            desc_raw.flags |= crate::common::gpu_abi_layout::DESC_FLAG_IS_PASSTHROUGH;
            desc_raw.planes_byte_len = raw.len() as u64;
            let plan_nat = rt
                .create_linear_plan(
                    &desc_raw,
                    raw.as_ptr() as *const c_void,
                    raw.len(),
                    None,
                    0,
                    0,
                )
                .expect("create_linear_plan Native");

            for &n_tok in &[1u32, 16u32] {
                let x_len = crate::common::dtypes::dtype_byte_len(*a_dt, (n_tok * k) as usize);
                let y_len = crate::common::dtypes::dtype_byte_len(*o_dt, (n_tok * m) as usize);
                let mut y_bl = vec![0u8; y_len];
                let mut y_nat = vec![0u8; y_len];
                rt.exec_linear_plan_with_mem(
                    &plan_bl,
                    x_all[..x_len].as_ptr() as *const c_void,
                    y_bl.as_mut_ptr() as *mut c_void,
                    *a_dt,
                    *o_dt,
                    n_tok,
                    0,
                    std::ptr::null_mut(),
                )
                .expect("exec BitLock plan");
                rt.exec_linear_plan_with_mem(
                    &plan_nat,
                    x_all[..x_len].as_ptr() as *const c_void,
                    y_nat.as_mut_ptr() as *mut c_void,
                    *a_dt,
                    *o_dt,
                    n_tok,
                    0,
                    std::ptr::null_mut(),
                )
                .expect("exec Native plan");
                if y_bl != y_nat {
                    eprintln!(
                        "DEBUG {} N={}: enc.desc(flags={:#x} s2={} ps={} var={}) desc_raw(flags={:#x})",
                        name, n_tok, enc.desc.flags, enc.desc.tensor_scale_s2, enc.desc.post_scale_f32, enc.desc.encoding_variant, desc_raw.flags
                    );
                }
                assert_eq!(
                    y_bl, y_nat,
                    "Lsi4LinearPlan BitLock vs Native mismatch for {} N={}",
                    name, n_tok
                );
            }
            // Also verify zero-copy foreign HipDevice DMA-BUF + zero-host-wait GPU-to-GPU
            // external semaphore handoff on an async non-blocking HIP stream (`0` intermediate syncs!).
            if *dc == DtypeCode::BF16 {
                if let Ok(hip) = crate::backends::hip::HipBackend::new() {
                    let hip_stream = hip
                        .stream_create_nonblocking()
                        .expect("hip stream_create_nonblocking");
                    assert!(
                        !hip_stream.is_null(),
                        "expected non-null non-blocking hipStream_t"
                    );
                    let flags_hip = crate::common::gpu_abi_layout::LSI4_MEM_HIP_DATA_HOST_DESC;
                    let mut host_refs: Vec<(u32, Vec<u8>)> = Vec::new();
                    for &n_tok in &[1u32, 16u32] {
                        let x_len =
                            crate::common::dtypes::dtype_byte_len(*a_dt, (n_tok * k) as usize);
                        let y_len =
                            crate::common::dtypes::dtype_byte_len(*o_dt, (n_tok * m) as usize);
                        let mut y_host = vec![0u8; y_len];
                        rt.exec_linear_plan_with_mem(
                            &plan_bl,
                            x_all[..x_len].as_ptr() as *const c_void,
                            y_host.as_mut_ptr() as *mut c_void,
                            *a_dt,
                            *o_dt,
                            n_tok,
                            0,
                            std::ptr::null_mut(),
                        )
                        .expect("exec host ref");
                        host_refs.push((n_tok, y_host));
                    }

                    // Prepare poisoned GPU buffers + valid source buffers synchronously before timing
                    // the zero-host-wait async stream chain.
                    let x1_len = crate::common::dtypes::dtype_byte_len(*a_dt, k as usize);
                    let y1_len = crate::common::dtypes::dtype_byte_len(*o_dt, m as usize);
                    let x16_len = crate::common::dtypes::dtype_byte_len(*a_dt, (16 * k) as usize);
                    let y16_len = crate::common::dtypes::dtype_byte_len(*o_dt, (16 * m) as usize);

                    let d_x1_src = hip.upload_bytes(&x_all[..x1_len]).expect("hip x1_src");
                    let d_x1 = hip.upload_bytes(&vec![0x7Fu8; x1_len]).expect("hip x1 poison");
                    let d_y1 = hip.upload_bytes(&vec![0x5Au8; y1_len]).expect("hip y1 poison");
                    let d_x16_src = hip.upload_bytes(&x_all[..x16_len]).expect("hip x16_src");
                    let d_x16 = hip
                        .upload_bytes(&vec![0x7Fu8; x16_len])
                        .expect("hip x16 poison");
                    let d_y16 = hip
                        .upload_bytes(&vec![0x5Au8; y16_len])
                        .expect("hip y16 poison");
                    let mut y1_hip = vec![0xAAu8; y1_len];
                    let mut y16_hip = vec![0xAAu8; y16_len];

                    // Enqueue back-to-back async HIP producer -> Vulkan DMA-BUF linear -> async HIP D2H
                    // for BOTH N=1 and N=16 on `hip_stream` with ZERO intermediate syncs and ZERO
                    // Vulkan host timeline waits!
                    let vk_waits_before = rt.vulkan_host_wait_count();

                    hip.memset_zero_async(d_x1.as_raw_ptr(), x1_len, hip_stream)
                        .expect("hip memset x1");
                    hip.copy_d2d_async(
                        d_x1.as_raw_ptr(),
                        d_x1_src.as_raw_ptr() as *const c_void,
                        x1_len,
                        hip_stream,
                    )
                    .expect("hip copy_d2d x1");
                    rt.exec_linear_plan_with_mem(
                        &plan_bl,
                        d_x1.as_raw_ptr() as *const c_void,
                        d_y1.as_raw_ptr(),
                        *a_dt,
                        *o_dt,
                        1,
                        flags_hip,
                        hip_stream,
                    )
                    .expect("exec async HipDevice DMA-BUF plan N=1");
                    hip.download_bytes_async(
                        &mut y1_hip,
                        d_y1.as_raw_ptr() as *const c_void,
                        hip_stream,
                    )
                    .expect("hip async D2H y1");

                    hip.memset_zero_async(d_x16.as_raw_ptr(), x16_len, hip_stream)
                        .expect("hip memset x16");
                    hip.copy_d2d_async(
                        d_x16.as_raw_ptr(),
                        d_x16_src.as_raw_ptr() as *const c_void,
                        x16_len,
                        hip_stream,
                    )
                    .expect("hip copy_d2d x16");
                    rt.exec_linear_plan_with_mem(
                        &plan_bl,
                        d_x16.as_raw_ptr() as *const c_void,
                        d_y16.as_raw_ptr(),
                        *a_dt,
                        *o_dt,
                        16,
                        flags_hip,
                        hip_stream,
                    )
                    .expect("exec async HipDevice DMA-BUF plan N=16");
                    hip.download_bytes_async(
                        &mut y16_hip,
                        d_y16.as_raw_ptr() as *const c_void,
                        hip_stream,
                    )
                    .expect("hip async D2H y16");

                    let vk_waits_after = rt.vulkan_host_wait_count();
                    assert_eq!(
                        vk_waits_after, vk_waits_before,
                        "expected 0 Vulkan host timeline waits on async HipDevice DMA-BUF path (got {})",
                        vk_waits_after - vk_waits_before
                    );

                    // Synchronize `hip_stream` ONCE at the end of the pipelined chain.
                    hip.stream_synchronize(hip_stream)
                        .expect("hip stream_synchronize");

                    assert_eq!(
                        y1_hip, host_refs[0].1,
                        "Vulkan async HIP stream DMA-BUF mismatch for BF16 N=1"
                    );
                    assert_eq!(
                        y16_hip, host_refs[1].1,
                        "Vulkan async HIP stream DMA-BUF mismatch for BF16 N=16"
                    );
                    let hip_interop_tested = true;

                    // Also test HIP graph capture + 2x replay (`hipStreamBeginCapture` ->
                    // `exec_linear_plan_with_mem` -> `hipStreamEndCapture` -> `hipGraphInstantiate`
                    // -> 2x `hipGraphLaunch`) reusing the captured `VulkanCommandGraph` (`0` host waits).
                    let mut hip_capture_tested = false;
                    #[cfg(target_os = "linux")]
                    {
                        type HipBeginCaptureFn =
                            unsafe extern "C" fn(*mut c_void, std::ffi::c_int) -> std::ffi::c_int;
                        type HipEndCaptureFn =
                            unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> std::ffi::c_int;
                        type HipGraphInstantiateFn = unsafe extern "C" fn(
                            *mut *mut c_void,
                            *mut c_void,
                            *mut *mut c_void,
                            *mut std::ffi::c_char,
                            usize,
                        ) -> std::ffi::c_int;
                        type HipGraphLaunchFn =
                            unsafe extern "C" fn(*mut c_void, *mut c_void) -> std::ffi::c_int;
                        type HipGraphDestroyFn =
                            unsafe extern "C" fn(*mut c_void) -> std::ffi::c_int;

                        let hip_lib_path = std::fs::read_to_string("/proc/self/maps")
                            .ok()
                            .and_then(|maps| {
                                maps.lines().find_map(|line| {
                                    let p = line.split_whitespace().last()?;
                                    (p.contains("libamdhip64.so") && std::path::Path::new(p).is_file())
                                        .then(|| p.to_string())
                                })
                            });
                        if let Some(lib_path) = hip_lib_path {
                            if let Ok(lib) = unsafe { libloading::Library::new(&lib_path) } {
                                let syms = unsafe {
                                    (
                                        lib.get::<HipBeginCaptureFn>(b"hipStreamBeginCapture\0").ok().map(|s| *s),
                                        lib.get::<HipEndCaptureFn>(b"hipStreamEndCapture\0").ok().map(|s| *s),
                                        lib.get::<HipGraphInstantiateFn>(b"hipGraphInstantiate\0").ok().map(|s| *s),
                                        lib.get::<HipGraphLaunchFn>(b"hipGraphLaunch\0").ok().map(|s| *s),
                                        lib.get::<HipGraphDestroyFn>(b"hipGraphExecDestroy\0").ok().map(|s| *s),
                                        lib.get::<HipGraphDestroyFn>(b"hipGraphDestroy\0").ok().map(|s| *s),
                                    )
                                };
                                if let (
                                    Some(begin_cap),
                                    Some(end_cap),
                                    Some(inst_fn),
                                    Some(launch_fn),
                                    Some(exec_destroy),
                                    Some(graph_destroy),
                                ) = syms
                                {
                                    let d_y1_cap_out = hip
                                        .upload_bytes(&vec![0xCCu8; y1_len])
                                        .expect("hip y1_cap_out");
                                    assert_eq!(
                                        unsafe { begin_cap(hip_stream, 0) },
                                        0,
                                        "hipStreamBeginCapture failed"
                                    );
                                    hip.copy_d2d_async(
                                        d_x1.as_raw_ptr(),
                                        d_x1_src.as_raw_ptr() as *const c_void,
                                        x1_len,
                                        hip_stream,
                                    )
                                    .expect("captured copy_d2d x1");
                                    rt.exec_linear_plan_with_mem(
                                        &plan_bl,
                                        d_x1.as_raw_ptr() as *const c_void,
                                        d_y1.as_raw_ptr(),
                                        *a_dt,
                                        *o_dt,
                                        1,
                                        flags_hip,
                                        hip_stream,
                                    )
                                    .expect("captured exec_linear_plan_with_mem");
                                    hip.copy_d2d_async(
                                        d_y1_cap_out.as_raw_ptr(),
                                        d_y1.as_raw_ptr() as *const c_void,
                                        y1_len,
                                        hip_stream,
                                    )
                                    .expect("captured copy_d2d y1_out");
                                    let mut hip_graph: *mut c_void = std::ptr::null_mut();
                                    assert_eq!(
                                        unsafe { end_cap(hip_stream, &mut hip_graph) },
                                        0,
                                        "hipStreamEndCapture failed"
                                    );
                                    assert!(!hip_graph.is_null(), "captured hip_graph is null");
                                    let mut hip_graph_exec: *mut c_void = std::ptr::null_mut();
                                    assert_eq!(
                                        unsafe {
                                            inst_fn(
                                                &mut hip_graph_exec,
                                                hip_graph,
                                                std::ptr::null_mut(),
                                                std::ptr::null_mut(),
                                                0,
                                            )
                                        },
                                        0,
                                        "hipGraphInstantiate failed"
                                    );
                                    assert!(!hip_graph_exec.is_null(), "hip_graph_exec is null");

                                    for rep in 0..2usize {
                                        let poison_x = vec![0x7Fu8; x1_len];
                                        let poison_y = vec![0x5Au8; y1_len];
                                        let poison_out = vec![0xCCu8; y1_len];
                                        hip.upload_bytes_async(
                                            d_x1.as_raw_ptr(),
                                            &poison_x,
                                            std::ptr::null_mut(),
                                        )
                                        .expect("poison x1");
                                        hip.upload_bytes_async(
                                            d_y1.as_raw_ptr(),
                                            &poison_y,
                                            std::ptr::null_mut(),
                                        )
                                        .expect("poison y1");
                                        hip.upload_bytes_async(
                                            d_y1_cap_out.as_raw_ptr(),
                                            &poison_out,
                                            std::ptr::null_mut(),
                                        )
                                        .expect("poison y1_out");
                                        hip.stream_synchronize(std::ptr::null_mut())
                                            .expect("sync poison");

                                        let mut y1_cap = vec![0xEEu8; y1_len];
                                        let cap_waits_before = rt.vulkan_host_wait_count();
                                        assert_eq!(
                                            unsafe { launch_fn(hip_graph_exec, hip_stream) },
                                            0,
                                            "hipGraphLaunch replay {} failed",
                                            rep
                                        );
                                        hip.download_bytes_async(
                                            &mut y1_cap,
                                            d_y1_cap_out.as_raw_ptr() as *const c_void,
                                            hip_stream,
                                        )
                                        .expect("hip async D2H y1_cap");
                                        assert_eq!(
                                            rt.vulkan_host_wait_count(),
                                            cap_waits_before,
                                            "expected 0 Vulkan host waits on captured HIP graph replay {}",
                                            rep
                                        );
                                        hip.stream_synchronize(hip_stream)
                                            .expect("sync captured replay");
                                        assert_eq!(
                                            y1_cap, host_refs[0].1,
                                            "Vulkan captured HIP graph replay {} mismatch for BF16 N=1",
                                            rep
                                        );
                                    }

                                    unsafe {
                                        let _ = exec_destroy(hip_graph_exec);
                                        let _ = graph_destroy(hip_graph);
                                    }
                                    hip_capture_tested = true;
                                }
                            }
                        }
                    }

                    hip.stream_destroy(hip_stream).expect("hip stream_destroy");
                    assert!(hip_interop_tested, "HipDevice DMA-BUF async interop must execute");
                    eprintln!(
                        "Phase V.3 foreign HipDevice DMA-BUF + async HIP stream bridge PASS (hip_interop_tested={}, hip_capture_tested={}, N=1 & N=16 eager + 2x hipGraphLaunch replay, 0 caller-thread Vulkan host waits)",
                        hip_interop_tested, hip_capture_tested
                    );
                }
            }
            encoded_cases.push((*name, *w_dt, *a_dt, *o_dt, enc, x_all.clone()));
        }

        // 4. Tier x Storage x Subgroup x Dynamic `local_size_x` 0-ULP parity matrix on live hardware:
        //    LSI4_VULKAN_FORCE_TIER={a,b,c} x LSI4_VULKAN_FORCE_STORAGE={full,core13} x
        //    LSI4_VULKAN_SUBGROUP_SIZE={32,64} x LSI4_VULKAN_LOCAL_SIZE_X={auto,128 on Full}
        let mut matrix_cfgs: Vec<(&str, VulkanProfileOverrides)> = vec![
            (
                "TierA_Full_SG32",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierA),
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(32),
                    force_local_size_x: None,
                },
            ),
            (
                "TierA_Full_SG32_WG128",
                VulkanEnvOverrides {
                    force_tier: Some(VulkanTier::TierA),
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(32),
                    force_local_size_x: Some(128),
                },
            ),
            (
                "TierB_Full_SG32",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierB),
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(32),
                    force_local_size_x: None,
                },
            ),
            (
                "TierC_Full_SG32",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierC),
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(32),
                    force_local_size_x: None,
                },
            ),
            (
                "TierB_Core13_SG32",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierB),
                    force_storage: Some(VulkanStorageProfile::Core13),
                    force_subgroup_size: Some(32),
                    force_local_size_x: None,
                },
            ),
            (
                "TierC_Core13_SG32",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierC),
                    force_storage: Some(VulkanStorageProfile::Core13),
                    force_subgroup_size: Some(32),
                    force_local_size_x: None,
                },
            ),
        ];
        if base_vk.caps().max_subgroup_size >= 64 && base_vk.caps().subgroup_size_control {
            matrix_cfgs.push((
                "TierA_Full_SG64",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierA),
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(64),
                    force_local_size_x: None,
                },
            ));
            matrix_cfgs.push((
                "TierB_Core13_SG64",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierB),
                    force_storage: Some(VulkanStorageProfile::Core13),
                    force_subgroup_size: Some(64),
                    force_local_size_x: None,
                },
            ));
            matrix_cfgs.push((
                "TierC_Core13_SG64",
                VulkanProfileOverrides {
                    force_tier: Some(VulkanTier::TierC),
                    force_storage: Some(VulkanStorageProfile::Core13),
                    force_subgroup_size: Some(64),
                    force_local_size_x: None,
                },
            ));
        }

        let mut baseline_outputs: Vec<(String, Vec<u8>)> = Vec::new();
        for (cfg_idx, (cfg_label, ov)) in matrix_cfgs.iter().enumerate() {
            let vk = match VulkanBackend::new_with_overrides(*ov) {
                Ok(v) => v,
                Err(e) => {
                    eprintln!("SKIP matrix config {}: {}", cfg_label, e);
                    continue;
                }
            };
            if let Some(req_wg) = ov.force_local_size_x {
                assert_eq!(vk.profile().default_local_size_x, req_wg);
                assert_eq!(vk.compiled_local_size_x(), req_wg);
                assert_eq!(vk.backbone_local_size_x(), req_wg);
                assert_eq!(
                    VulkanSpecConstants::from_profile(vk.profile()).local_size_x,
                    req_wg
                );
            }
            if ov.force_storage == Some(VulkanStorageProfile::Full) {
                assert_eq!(vk.pipeline_cache().storage_profile_suffix(), "full");
            }
            let mut cur_outputs: Vec<(String, Vec<u8>)> = Vec::new();
            let (ps_sig, ps_ef) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
            let call_flags = 1u32 << 1;

            for (name, w_dt, a_dt, o_dt, enc, x_all) in &encoded_cases {
                let (_, entries) =
                    parse_v3_payload_directory_slice(&enc.payload).expect("parse v3");
                let mut bkts = Vec::new();
                let mut swiz_cnt = 0u32;
                for e in entries {
                    if e.tier_id == PLANE_ID_GPU_EXEC_META
                        || e.tier_id == PLANE_TIER_ROW_ENVELOPE
                        || e.tier_id == PLANE_TIER_BIAS
                        || e.tier_id == PLANE_TIER_W_SUM
                        || (e.plane_flags
                            & (PLANE_FLAG_PLANE_B
                                | PLANE_FLAG_H64
                                | PLANE_FLAG_CSR_PATCH
                                | PLANE_FLAG_SIDEBAND))
                            != 0
                    {
                        continue;
                    }
                    if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                        let pslice = v3_plane_slice(&enc.payload, e).expect("pslice");
                        let shdr = parse_swizzled_tile_plane_header(pslice).expect("shdr");
                        let cfg4 = (shdr.subfmt as u32)
                            | ((shdr.scale_fmt as u32) << 8)
                            | ((shdr.va_slices as u32) << 16)
                            | ((shdr.aux_stride_64 as u32) << 24);
                        let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                        bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                        bkt[MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
                        bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                        bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                        bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                        bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                        bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                        bkts.extend_from_slice(&bkt);
                        swiz_cnt += 1;
                    }
                }
                let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + bkts.len()];
                mc_words[MC_WORD_PLANES_BYTE_LEN] = enc.payload.len() as u32;
                mc_words[MC_WORD_COMP_CFG0] = 0;
                mc_words[MC_WORD_GROUP_SIZE_PACKED] = 0;
                mc_words[MC_WORD_SCALE_COLS] = 0;
                mc_words[MC_WORD_STATIC_FLAGS] = 0;
                mc_words[MC_WORD_NUM_BUCKETS] = swiz_cnt;
                mc_words[MC_WORD_NATIVE_DTYPE] = *w_dt as u32;
                mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&bkts);

                let d_pl = vk.create_ro_bytes_padded("m_pl", &enc.payload).expect("d_pl");
                let d_mc = vk
                    .create_ro_bytes_padded("m_mc", bytemuck::cast_slice(&mc_words))
                    .expect("d_mc");
                let dtypes_pk = (*a_dt as u32) | ((*o_dt as u32) << 8) | ((*w_dt as u32) << 24);

                for &n_tok in &[1u32, 16u32] {
                    let x_len = crate::common::dtypes::dtype_byte_len(*a_dt, (n_tok * k) as usize);
                    let y_len = crate::common::dtypes::dtype_byte_len(*o_dt, (n_tok * m) as usize);
                    let d_x = vk.create_ro_bytes_padded("m_x", &x_all[..x_len]).expect("d_x");
                    let d_y = vk.create_rw_zero_buf("m_y", y_len).expect("d_y");
                    let mut g = vk.create_reusable_graph().expect("graph");
                    g.begin(false).expect("begin");
                    let pb = VulkanBackend::buf_binding(&d_pl);
                    let mb = VulkanBackend::buf_binding(&d_mc);
                    let xb = VulkanBackend::buf_binding(&d_x);
                    let yb = VulkanBackend::buf_binding(&d_y);
                    match (*w_dt, n_tok <= 4) {
                        (LSI4_DTYPE_BF16, true) => vk.record_gemv_bf16_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, yb, ps_sig, ps_ef,
                            m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_BF16, false) => vk.record_gemm_bf16_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, yb, ps_sig, ps_ef,
                            m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_F16, true) => vk.record_gemv_fp16_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, yb, ps_sig, ps_ef,
                            m, n_tok, k, dtypes_pk, call_flags, m, None,
                        ),
                        (LSI4_DTYPE_F16, false) => vk.record_gemm_fp16_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, yb, ps_sig, ps_ef,
                            m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_F32, true) => vk.record_gemv_strict(
                            &mut g, true, false, pb, Some(mb), None, xb, None, None, None, None,
                            yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_F32, false) => vk.record_gemm_dyadic_strict(
                            &mut g, true, false, pb, Some(mb), None, xb, None, None, None, None,
                            yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_F8_E4M3, true) => vk.record_gemv_fp8_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, None, None, yb,
                            ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_I8, true) => vk.record_gemv_int8_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, None, None, None,
                            yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_U4_PACKED, true) => vk.record_gemv_gptq_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, None, None, None,
                            yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (LSI4_DTYPE_NVFP4, true) => vk.record_gemv_nvfp4_fast(
                            &mut g, pb, mb, None, xb, None, None, None, None, None, None, yb,
                            ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (_, true) => vk.record_gemv_prequant_swiz(
                            &mut g, pb, mb, None, xb, None, None, None, None, None, None, None,
                            yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk, call_flags, m,
                        ),
                        (_, false) => vk.record_gemm_direct_int(
                            &mut g, false, false, pb, Some(mb), None, xb, None, None, None, None,
                            None, None, None, yb, ps_sig, ps_ef, 1.0, m, n_tok, k, dtypes_pk,
                            call_flags, m, 0, 0, 0,
                        ),
                    }
                    .expect("record matrix");
                    g.cmd_barrier_compute_rw();
                    g.end().expect("end");
                    vk.submit_graph_and_wait(&g).expect("submit");
                    let mut out = vec![0u8; y_len];
                    vk.readback_into(&d_y, &mut out).expect("rb");
                    cur_outputs.push((format!("{}_N{}", name, n_tok), out));
                }
            }
            if cfg_idx == 0 {
                baseline_outputs = cur_outputs;
            } else {
                for ((k_ref, v_ref), (k_cur, v_cur)) in
                    baseline_outputs.iter().zip(cur_outputs.iter())
                {
                    assert_eq!(k_ref, k_cur);
                    assert_eq!(
                        v_cur, v_ref,
                        "0-ULP cross-tier/storage/subgroup mismatch: {} vs TierA_Full_SG32 on {}",
                        cfg_label, k_ref
                    );
                }
            }
        }

        // 5. Subformat 31 (`TILE_SUBFMT_BF16_INT_PEEL = 31`) cross-tier/storage/subgroup + GQA
        //    sibling (`q[128,256] -> k[64,256] -> v[64,256]`) `act_slice` dedup & 4-slot ring parity.
        {
            let k_p = 256u32;
            let make_sub31_weights = |m_p: u32, seed: u64| -> Vec<u16> {
                let mut rstate = seed;
                let mut w = vec![0u16; (m_p * k_p) as usize];
                for r in 0..m_p as usize {
                    for c in 0..k_p as usize {
                        let rv = splitmix64_next(&mut rstate);
                        let s = ((rv >> 3) & 1) as u16;
                        // Mix in-window octaves, sentinel (s=0, sm_hi4=0, de=7), and de >= 8 escapes
                        // (forcing both inline and multi-patch overflow lanes).
                        let v16 = if c % 29 == 0 {
                            0u16
                        } else if c % 13 == 1 {
                            (s << 15) | (108u16 << 7) | ((rv as u16) & 0x7F)
                        } else if c % 31 == 2 {
                            (120u16 << 7) | ((rv as u16) & 0x0F)
                        } else {
                            let e = 124u16 + (((rv >> 8) as u16) % 4);
                            (s << 15) | (e << 7) | (((rv >> 16) as u16) & 0x7F)
                        };
                        w[r * (k_p as usize) + c] = v16;
                    }
                }
                w
            };
            let w_q = make_sub31_weights(128, 0x31A0_0001_CAFE_BEEFu64);
            let w_k = make_sub31_weights(64, 0x31A0_0002_CAFE_BEEFu64);
            let w_v = make_sub31_weights(64, 0x31A0_0003_CAFE_BEEFu64);

            let build_sub31_mc = |m_p: u32,
                                  w: &[u16]|
             -> (
                crate::common::gpu_abi_layout::TensorRuntimeDesc,
                Vec<u8>,
                Vec<u32>,
            ) {
                let spec = TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::LinearWeight2D,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    m_rows: m_p,
                    k_cols: k_p,
                    num_experts: 1,
                    disabled_dtypes: DisabledDtypesMask::default(),
                    ..Default::default()
                };
                let enc = encode_tcas_v3(&spec, bytemuck::cast_slice(w)).expect("encode sub31");
                let (_, entries) =
                    parse_v3_payload_directory_slice(&enc.payload).expect("parse sub31");
                let mut bkts = Vec::new();
                let mut swiz_cnt = 0u32;
                for e in entries {
                    if e.tier_id == PLANE_ID_GPU_EXEC_META
                        || e.tier_id == PLANE_TIER_ROW_ENVELOPE
                        || e.tier_id == PLANE_TIER_BIAS
                        || e.tier_id == PLANE_TIER_W_SUM
                        || (e.plane_flags
                            & (PLANE_FLAG_PLANE_B
                                | PLANE_FLAG_H64
                                | PLANE_FLAG_CSR_PATCH
                                | PLANE_FLAG_SIDEBAND))
                            != 0
                    {
                        continue;
                    }
                    if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                        let pslice = v3_plane_slice(&enc.payload, e).expect("sub31 pslice");
                        let shdr = parse_swizzled_tile_plane_header(pslice).expect("sub31 shdr");
                        assert_eq!(shdr.subfmt, 31, "expected TILE_SUBFMT_BF16_INT_PEEL = 31");
                        assert_eq!(shdr.va_slices, 4, "expected subfmt 31 va_slices == 4");
                        assert_eq!(shdr.aux_stride_64, 0);
                        let cfg4 = (shdr.subfmt as u32)
                            | ((shdr.scale_fmt as u32) << 8)
                            | ((shdr.va_slices as u32) << 16)
                            | ((shdr.aux_stride_64 as u32) << 24);
                        let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                        bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                        bkt[MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
                        bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                        bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                        bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                        bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                        bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                        bkts.extend_from_slice(&bkt);
                        swiz_cnt += 1;
                    }
                }
                assert_eq!(swiz_cnt, 1);
                let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + bkts.len()];
                mc_words[MC_WORD_PLANES_BYTE_LEN] = enc.payload.len() as u32;
                mc_words[MC_WORD_NUM_BUCKETS] = swiz_cnt;
                mc_words[MC_WORD_NATIVE_DTYPE] = LSI4_DTYPE_BF16 as u32;
                mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&bkts);
                (enc.desc, enc.payload, mc_words)
            };

            let (desc_q, pl_q, mc_q) = build_sub31_mc(128, &w_q);
            let (desc_k, pl_k, mc_k) = build_sub31_mc(64, &w_k);
            let (desc_v, pl_v, mc_v) = build_sub31_mc(64, &w_v);

            let n_max = 19usize;
            let mut xr = 0x9988_7766_5544_3322u64;
            let mut x_peel = vec![0u16; n_max * (k_p as usize)];
            for t in 0..n_max {
                for c in 0..(k_p as usize) {
                    let rv = splitmix64_next(&mut xr);
                    let s = ((rv >> 5) & 1) as u16;
                    // Inject SwiGLU-style 16..35-octave `LSI4_PEEL_META_ACT_TAIL` columns across
                    // both half16=0 and half16=1, Plane-B patch columns (`c % 13 == 1`), subnormals,
                    // second [4][8][16] pass (`t = 5, 7`), and second n_chunk (`t = 17`).
                    if t == 3 && c == 68 {
                        // Subnormal BF16 activation alongside O(1) peak in block 1.
                        x_peel[t * (k_p as usize) + c] = (s << 15) | 0x003Du16;
                        continue;
                    }
                    let e = if (t == 0 && (c == 1 || c == 14))
                        || (t == 2 && c == 131)
                        || (t == 3 && c == 66)
                        || (t == 5 && (c == 195 || c == 205))
                        || (t == 7 && (c == 14 || c == 27))
                        || (t == 17 && c == 140)
                    {
                        // 16..35 octaves below block emax (~130..132).
                        96u16 + (((rv >> 12) as u16) % 18)
                    } else if (t == 0 && c == 3)
                        || (t == 3 && c == 67)
                        || (t == 5 && c == 196)
                        || (t == 7 && c == 5)
                    {
                        132u16
                    } else {
                        121u16 + (((rv >> 10) as u16) % 10)
                    };
                    x_peel[t * (k_p as usize) + c] =
                        (s << 15) | (e << 7) | (((rv >> 20) as u16) & 0x7F);
                }
            }

            // Separate N=8 activation buffer containing true non-finite `LSI4_PEEL_META_INX`
            // (+Inf on token 1 block 1, canonical qNaN on token 5 block 2) alongside ACT_TAIL tokens.
            let mut x_peel_inx = x_peel[..(8 * k_p as usize)].to_vec();
            x_peel_inx[1 * (k_p as usize) + 73] = 0x7F80u16; // +Inf
            x_peel_inx[5 * (k_p as usize) + 142] = 0x7FC0u16; // canonical qNaN

            // Compute pure-integer N=1 Native Passthrough (`StickyAccI64`) reference per token.
            let compute_nat_ref_slice =
                |base_desc: crate::common::gpu_abi_layout::TensorRuntimeDesc,
                 m_p: u32,
                 w: &[u16],
                 x_src: &[u16],
                 n_tok: usize|
                 -> Vec<u8> {
                    let mut d_raw = base_desc;
                    d_raw.flags |= crate::common::gpu_abi_layout::DESC_FLAG_IS_PASSTHROUGH;
                    d_raw.planes_byte_len = (w.len() * 2) as u64;
                    let plan_nat = rt
                        .create_linear_plan(
                            &d_raw,
                            w.as_ptr() as *const c_void,
                            w.len() * 2,
                            None,
                            0,
                            0,
                        )
                        .expect("sub31 nat plan");
                    (0..n_tok)
                        .flat_map(|t| {
                            let mut y1 = vec![0u8; (m_p as usize) * 2];
                            rt.exec_linear_plan_with_mem(
                                &plan_nat,
                                x_src[t * (k_p as usize)..(t + 1) * (k_p as usize)].as_ptr()
                                    as *const c_void,
                                y1.as_mut_ptr() as *mut c_void,
                                LSI4_DTYPE_BF16,
                                LSI4_DTYPE_BF16,
                                1,
                                0,
                                std::ptr::null_mut(),
                            )
                            .expect("exec sub31 nat n1");
                            y1
                        })
                        .collect()
                };

            let ref_q1 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 1);
            let ref_k1 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 1);
            let ref_v1 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 1);
            let ref_q2 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 2);
            let ref_k2 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 2);
            let ref_v2 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 2);
            let ref_q3 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 3);
            let ref_k3 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 3);
            let ref_v3 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 3);
            let ref_q4 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 4);
            let ref_k4 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 4);
            let ref_v4 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 4);
            let ref_q6 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 6);
            let ref_k6 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 6);
            let ref_v6 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 6);
            let ref_q8 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 8);
            let ref_k8 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 8);
            let ref_v8 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 8);
            let ref_q16 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 16);
            let ref_k16 = compute_nat_ref_slice(desc_k, 64, &w_k, &x_peel, 16);
            let ref_v16 = compute_nat_ref_slice(desc_v, 64, &w_v, &x_peel, 16);
            let ref_q19 = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel, 19);
            let ref_q8_inx = compute_nat_ref_slice(desc_q, 128, &w_q, &x_peel_inx, 8);
            let w_u80 = make_sub31_weights(80, 0x31A0_0080_CAFE_BEEFu64);
            let (desc_u80, pl_u80, mc_u80) = build_sub31_mc(80, &w_u80);
            let ref_u80_6 = compute_nat_ref_slice(desc_u80, 80, &w_u80, &x_peel, 6);
            let mut sub7_n1_ref: Option<Vec<u8>> = None;

            // Also build a subfmt 7 ExactFunnel Plane-A fixture to verify `funnel_pass1_sub7_batch`
            // N=16 (`funnel_pass1_sub7_batch_tier_a` vs `tier_b`/`tier_c`) and `gemv_int8_sub7_n1`
            // parity across all 8 configs.
            let m_f7 = 2048u32;
            let k_f7 = 256u32;
            let mut f7_rng = 0x7700_F123_ABCD_0008u64;
            let w_f7: Vec<u16> = (0..(m_f7 * k_f7) as usize)
                .map(|_| {
                    let rv = splitmix64_next(&mut f7_rng);
                    let s = ((rv >> 4) & 1) as u16;
                    let e = 122u16 + (((rv >> 9) as u16) % 6);
                    (s << 15) | (e << 7) | (((rv >> 17) as u16) & 0x7F)
                })
                .collect();
            let f7_enc = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    activation_dtype: DtypeCode::BF16 as u8,
                    role: TensorRole::EmbedOrTiedLmHead,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    m_rows: m_f7,
                    k_cols: k_f7,
                    num_experts: 1,
                    disabled_dtypes: DisabledDtypesMask::default(),
                    enable_exact_funnel: true,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_f7),
            )
            .expect("encode funnel sub7");
            let (_, f7_entries) =
                parse_v3_payload_directory_slice(&f7_enc.payload).expect("parse funnel sub7");
            let mut f7_bkts = Vec::new();
            for e in f7_entries {
                if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                {
                    let pslice = v3_plane_slice(&f7_enc.payload, e).expect("f7 pslice");
                    let shdr = parse_swizzled_tile_plane_header(pslice).expect("f7 shdr");
                    assert_eq!(shdr.subfmt, 7);
                    let cfg4 = (shdr.subfmt as u32)
                        | ((shdr.scale_fmt as u32) << 8)
                        | ((shdr.va_slices as u32) << 16)
                        | ((shdr.aux_stride_64 as u32) << 24);
                    let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                    bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                    bkt[MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
                    bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                    bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                    bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                    bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                    bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                    f7_bkts.extend_from_slice(&bkt);
                }
            }
            let mut mc_f7 = vec![0u32; MC_PLAN_HEADER_WORDS + f7_bkts.len()];
            mc_f7[MC_WORD_PLANES_BYTE_LEN] = f7_enc.payload.len() as u32;
            mc_f7[MC_WORD_NUM_BUCKETS] = 1;
            mc_f7[MC_WORD_NATIVE_DTYPE] = LSI4_DTYPE_BF16 as u32;
            mc_f7[MC_PLAN_HEADER_WORDS..].copy_from_slice(&f7_bkts);
            let mut f7_scores_ref: Option<Vec<u8>> = None;
            let mut f7_out_ref: Option<Vec<u8>> = None;

            let mut draft_ref: Option<Vec<u8>> = None;
            let (ps_sig, ps_ef) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
            let dtypes_pk =
                (LSI4_DTYPE_BF16 as u32) | ((LSI4_DTYPE_BF16 as u32) << 8) | ((LSI4_DTYPE_BF16 as u32) << 24);
            let call_flags = 1u32 << 1;

            for (cfg_label, ov) in &matrix_cfgs {
                eprintln!("=== SUB31_CFG_BEGIN: {cfg_label} ===");
                let Ok(vk) = VulkanBackend::new_with_overrides(*ov) else {
                    continue;
                };
                let _ = vk.ensure_bf16_peel_scratch(128, k_p, 16).expect("scratch");
                let d_pl_q = vk.create_ro_bytes_padded("sq_pl", &pl_q).unwrap();
                let d_mc_q = vk.create_ro_bytes_padded("sq_mc", bytemuck::cast_slice(&mc_q)).unwrap();
                let d_pl_k = vk.create_ro_bytes_padded("sk_pl", &pl_k).unwrap();
                let d_mc_k = vk.create_ro_bytes_padded("sk_mc", bytemuck::cast_slice(&mc_k)).unwrap();
                let d_pl_v = vk.create_ro_bytes_padded("sv_pl", &pl_v).unwrap();
                let d_mc_v = vk.create_ro_bytes_padded("sv_mc", bytemuck::cast_slice(&mc_v)).unwrap();
                let d_x = vk.create_ro_bytes_padded("sx", bytemuck::cast_slice(&x_peel)).unwrap();
                let d_x_inx = vk
                    .create_ro_bytes_padded("sx_inx", bytemuck::cast_slice(&x_peel_inx))
                    .unwrap();

                // (a) Draft Plane-A N=1 (`gemv_int8_sub7_n1_tier_{b,c}`) cross-tier/storage/subgroup 0-ULP parity
                {
                    let d_yd = vk.create_rw_zero_buf("syd", 128 * 2).unwrap();
                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_q),
                        VulkanBackend::buf_binding(&d_mc_q),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yd),
                        ps_sig,
                        ps_ef,
                        128,
                        1,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        128,
                        true,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut yd = vec![0u8; 128 * 2];
                    vk.readback_into(&d_yd, &mut yd).unwrap();
                    if let Some(ref d0) = draft_ref {
                        assert_eq!(&yd, d0, "subfmt 31 draft mismatch on {cfg_label}");
                    } else {
                        draft_ref = Some(yd);
                    }
                }

                // (b) Exact sibling q -> k -> v overlap (0 inter-proj barriers!) at N=1, 2, 3, 4, 6, 8 & 16
                for &(n_tok, rq, rk, rv) in &[
                    (1u32, &ref_q1, &ref_k1, &ref_v1),
                    (2u32, &ref_q2, &ref_k2, &ref_v2),
                    (3u32, &ref_q3, &ref_k3, &ref_v3),
                    (4u32, &ref_q4, &ref_k4, &ref_v4),
                    (6u32, &ref_q6, &ref_k6, &ref_v6),
                    (8u32, &ref_q8, &ref_k8, &ref_v8),
                    (16u32, &ref_q16, &ref_k16, &ref_v16),
                ] {
                    let d_yq = vk.create_rw_zero_buf("syq", (n_tok * 128 * 2) as usize).unwrap();
                    let d_yk = vk.create_rw_zero_buf("syk", (n_tok * 64 * 2) as usize).unwrap();
                    let d_yv = vk.create_rw_zero_buf("syv", (n_tok * 64 * 2) as usize).unwrap();
                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    g.cmd_barrier_compute_rw();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_q),
                        VulkanBackend::buf_binding(&d_mc_q),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yq),
                        ps_sig,
                        ps_ef,
                        128,
                        n_tok,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        128,
                        false,
                    )
                    .unwrap();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_k),
                        VulkanBackend::buf_binding(&d_mc_k),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yk),
                        ps_sig,
                        ps_ef,
                        64,
                        n_tok,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        64,
                        false,
                    )
                    .unwrap();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_v),
                        VulkanBackend::buf_binding(&d_mc_v),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yv),
                        ps_sig,
                        ps_ef,
                        64,
                        n_tok,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        64,
                        false,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    // Verify act_slice deduplication across back-to-back sibling projections:
                    // 3 sibling projections = 1 slice + 3 single-pass fused dense = 4 dispatches (`0` inter-proj barriers)!
                    assert_eq!(
                        g.recorded_dispatches(),
                        4,
                        "expected 4 dispatches (act_slice deduped across q/k/v, 0 Stage 3 epilogue) on {cfg_label} N={n_tok}"
                    );
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut yq = vec![0u8; rq.len()];
                    let mut yk = vec![0u8; rk.len()];
                    let mut yv = vec![0u8; rv.len()];
                    vk.readback_into(&d_yq, &mut yq).unwrap();
                    vk.readback_into(&d_yk, &mut yk).unwrap();
                    vk.readback_into(&d_yv, &mut yv).unwrap();
                    assert_eq!(&yq, rq, "subfmt 31 q mismatch on {cfg_label} N={n_tok}");
                    assert_eq!(&yk, rk, "subfmt 31 k mismatch on {cfg_label} N={n_tok}");
                    assert_eq!(&yv, rv, "subfmt 31 v mismatch on {cfg_label} N={n_tok}");
                }

                // (b2) Odd-tile M=80 (80 % 32 == 16) N=6 + uniform `subfmt 7 + EXP8_16` N=1
                //      `gemv_int8_sub7_n1_tier_{b,c}` cross-tier/storage/subgroup 0-ULP parity!
                {
                    let d_pl_u80 = vk.create_ro_bytes_padded("su80_pl", &pl_u80).unwrap();
                    let d_mc_u80 = vk
                        .create_ro_bytes_padded("su80_mc", bytemuck::cast_slice(&mc_u80))
                        .unwrap();
                    let d_yu80 = vk.create_rw_zero_buf("syu80", ref_u80_6.len()).unwrap();
                    let mut gu80 = vk.create_reusable_graph().unwrap();
                    gu80.begin(false).unwrap();
                    vk.record_gemv_bf16_int_peel(
                        &mut gu80,
                        VulkanBackend::buf_binding(&d_pl_u80),
                        VulkanBackend::buf_binding(&d_mc_u80),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yu80),
                        ps_sig,
                        ps_ef,
                        80,
                        6,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        80,
                        false,
                    )
                    .unwrap();
                    gu80.cmd_barrier_compute_rw();
                    gu80.end().unwrap();
                    vk.submit_graph_and_wait(&gu80).unwrap();
                    let mut yu80 = vec![0u8; ref_u80_6.len()];
                    vk.readback_into(&d_yu80, &mut yu80).unwrap();
                    assert_eq!(yu80, ref_u80_6, "subfmt 31 M=80 N=6 mismatch on {cfg_label}");
                }

                // (c) Multi-chunk N=19 (> 16) + non-finite INX N=8 + gemv_int8_sub7_n1 N=1 + funnel_pass1_sub7_batch N=16
                {
                    let d_yq19 = vk.create_rw_zero_buf("syq19", ref_q19.len()).unwrap();
                    let d_yq_inx = vk.create_rw_zero_buf("syq_inx", ref_q8_inx.len()).unwrap();
                    let d_f7_pl = vk.create_ro_bytes_padded("sf7_pl", &f7_enc.payload).unwrap();
                    let d_f7_mc = vk
                        .create_ro_bytes_padded("sf7_mc", bytemuck::cast_slice(&mc_f7))
                        .unwrap();
                    let d_f7_n1 = vk
                        .create_rw_zero_buf("sf7_n1", (m_f7 * 2) as usize)
                        .unwrap();
                    let d_f7_sc = vk
                        .create_rw_zero_buf("sf7_sc", (16 * m_f7 * 4) as usize)
                        .unwrap();
                    let d_f7_out = vk
                        .create_rw_zero_buf("sf7_out", (16 * m_f7 * 2) as usize)
                        .unwrap();

                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_q),
                        VulkanBackend::buf_binding(&d_mc_q),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_yq19),
                        ps_sig,
                        ps_ef,
                        128,
                        19,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        128,
                        false,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&d_pl_q),
                        VulkanBackend::buf_binding(&d_mc_q),
                        VulkanBackend::buf_binding(&d_x_inx),
                        None,
                        VulkanBackend::buf_binding(&d_yq_inx),
                        ps_sig,
                        ps_ef,
                        128,
                        8,
                        k_p,
                        dtypes_pk,
                        call_flags,
                        128,
                        false,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    vk.record_gemv_int8_sub7_n1(
                        &mut g,
                        VulkanBackend::buf_binding(&d_f7_pl),
                        VulkanBackend::buf_binding(&d_f7_mc),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_f7_n1),
                        ps_sig,
                        ps_ef,
                        m_f7,
                        1,
                        k_f7,
                        dtypes_pk,
                        call_flags,
                        m_f7,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    let f7_dt = (LSI4_DTYPE_BF16 as u32) | ((LSI4_DTYPE_BF16 as u32) << 8);
                    vk.record_funnel_pass1_sub7_batch(
                        &mut g,
                        None,
                        VulkanBackend::buf_binding(&d_f7_pl),
                        VulkanBackend::buf_binding(&d_f7_mc),
                        VulkanBackend::buf_binding(&d_x),
                        VulkanBackend::buf_binding(&d_f7_sc),
                        VulkanBackend::buf_binding(&d_f7_out),
                        m_f7,
                        16,
                        k_f7,
                        f7_dt,
                        m_f7,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();

                    let mut yq19 = vec![0u8; ref_q19.len()];
                    let mut yq_inx = vec![0u8; ref_q8_inx.len()];
                    let mut f7_n1 = vec![0u8; (m_f7 * 2) as usize];
                    let mut f7_sc = vec![0u8; (16 * m_f7 * 4) as usize];
                    let mut f7_out = vec![0u8; (16 * m_f7 * 2) as usize];
                    vk.readback_into(&d_yq19, &mut yq19).unwrap();
                    vk.readback_into(&d_yq_inx, &mut yq_inx).unwrap();
                    vk.readback_into(&d_f7_n1, &mut f7_n1).unwrap();
                    vk.readback_into(&d_f7_sc, &mut f7_sc).unwrap();
                    vk.readback_into(&d_f7_out, &mut f7_out).unwrap();
                    assert_eq!(yq19, ref_q19, "subfmt 31 q N=19 mismatch on {cfg_label}");
                    assert_eq!(yq_inx, ref_q8_inx, "subfmt 31 q INX N=8 mismatch on {cfg_label}");
                    if let Some(ref s7_0) = sub7_n1_ref {
                        assert_eq!(
                            &f7_n1, s7_0,
                            "gemv_int8_sub7_n1 N=1 mismatch on {cfg_label}"
                        );
                    } else {
                        sub7_n1_ref = Some(f7_n1);
                    }
                    if let (Some(ref s0), Some(ref o0)) = (&f7_scores_ref, &f7_out_ref) {
                        assert_eq!(&f7_sc, s0, "funnel_pass1_sub7_batch N=16 scores mismatch on {cfg_label}");
                        assert_eq!(&f7_out, o0, "funnel_pass1_sub7_batch N=16 out mismatch on {cfg_label}");
                    } else {
                        f7_scores_ref = Some(f7_sc);
                        f7_out_ref = Some(f7_out);
                    }
                }
            }
            eprintln!("Phase V.68 subfmt 31 single-pass fused (va_slices=4, ACT_TAIL, INX, N=1/2/3/4/6/8/16/19, GQA 4-dispatch dedup) + gemv_int8_sub7_n1 + funnel_pass1_sub7_batch N=16 parity: PASS");
        }
    }

    #[test]
    fn test_vulkan_qwen3_swiglu_stage23_cold_timestamps() {
        use crate::codec::{encode_tcas_v3, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16};
        use crate::common::gpu_abi_layout::{
            parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
            AccuracyMode, TensorRole, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
            MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
            MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_VA_OFFSET,
            MC_PLAN_HEADER_WORDS, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS,
            MC_WORD_PLANES_BYTE_LEN, PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B,
            PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EV_OD, PLANE_ID_GPU_EXEC_META,
            PLANE_TIER_BIAS, PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_W_SUM,
        };
        use crate::common::prng::splitmix64_next;

        if std::env::var("LSI4_RUN_QWEN3_S23_BENCH").ok().as_deref() != Some("1") {
            return;
        }
        let vk = VulkanBackend::new().expect("VulkanBackend::new");
        // Qwen3-8B `down_proj` shape: [4096, 12288], ~1.5% de>=8 patches (~37% active patch lanes)
        // and SwiGLU inter_buf census: 95.9% HB0, 8.905% >15-octave ACT_TAIL blocks!
        let m = 4096u32;
        let k = 12288u32;
        let mut wrng = 0x8B00_D077_2026_3131u64;
        let mut w_raw = vec![0u16; (m * k) as usize];
        for v in &mut w_raw {
            let rv = splitmix64_next(&mut wrng);
            let s = ((rv >> 3) & 1) as u16;
            let u = (rv >> 8) % 1000;
            let e = if u < 15 {
                108u16 + ((rv >> 20) as u16 % 8) // ~1.5% deep escapes -> ~38% active lanes/tile
            } else {
                121u16 + ((rv >> 20) as u16 % 6)
            };
            *v = (s << 15) | (e << 7) | (((rv >> 32) as u16) & 0x7F);
        }
        let enc = encode_tcas_v3(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                activation_dtype: DtypeCode::BF16 as u8,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::OutputReferredBH7,
                m_rows: m,
                k_cols: k,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                ..Default::default()
            },
            bytemuck::cast_slice(&w_raw),
        )
        .expect("encode Qwen3 down_proj mock");
        drop(w_raw);

        let (_, entries) = parse_v3_payload_directory_slice(&enc.payload).unwrap();
        let mut bkts = Vec::new();
        let mut plane_a_bytes = 0usize;
        let mut aux_rb_patch_bytes = 0usize;
        for e in entries {
            if e.tier_id == PLANE_ID_GPU_EXEC_META
                || e.tier_id == PLANE_TIER_ROW_ENVELOPE
                || e.tier_id == PLANE_TIER_BIAS
                || e.tier_id == PLANE_TIER_W_SUM
                || (e.plane_flags
                    & (PLANE_FLAG_PLANE_B
                        | PLANE_FLAG_H64
                        | PLANE_FLAG_CSR_PATCH
                        | PLANE_FLAG_SIDEBAND))
                    != 0
            {
                continue;
            }
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                let pslice = v3_plane_slice(&enc.payload, e).unwrap();
                let shdr = parse_swizzled_tile_plane_header(pslice).unwrap();
                assert_eq!(shdr.subfmt, 31);
                assert_eq!(shdr.va_slices, 4);
                let tc = shdr.tile_count as usize;
                plane_a_bytes = tc * 1040;
                aux_rb_patch_bytes = enc.payload.len().saturating_sub(plane_a_bytes);
                let cfg4 = (shdr.subfmt as u32)
                    | ((shdr.scale_fmt as u32) << 8)
                    | ((shdr.va_slices as u32) << 16)
                    | ((shdr.aux_stride_64 as u32) << 24);
                let mut bkt = [0u32; MC_BUCKET_STRIDE_WORDS];
                bkt[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                bkt[MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
                bkt[MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                bkt[MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                bkt[MC_BUCKET_WORD_SUBFMT_CFG] = cfg4;
                bkt[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                bkt[MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                bkts.extend_from_slice(&bkt);
            }
        }
        let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + bkts.len()];
        mc_words[MC_WORD_PLANES_BYTE_LEN] = enc.payload.len() as u32;
        mc_words[MC_WORD_NUM_BUCKETS] = 1;
        mc_words[MC_WORD_NATIVE_DTYPE] = LSI4_DTYPE_BF16 as u32;
        mc_words[MC_PLAN_HEADER_WORDS..].copy_from_slice(&bkts);

        // 4 distinct weight buffers (~4 x 75 MB = ~300 MB >> 64 MB Infinity Cache) -> Cold GDDR6!
        let ring_pl: Vec<_> = (0..4)
            .map(|i| {
                vk.create_ro_bytes_padded(&format!("q3_pl_{i}"), &enc.payload)
                    .unwrap()
            })
            .collect();
        let d_mc = vk
            .create_ro_bytes_padded("q3_mc", bytemuck::cast_slice(&mc_words))
            .unwrap();

        // Build [16, 12288] SwiGLU activations: 8.91% of 64-col blocks have 16..32-oct tail cols, 96% HB0.
        let num_b64 = (k / 64) as usize;
        let mut xrng = 0x5716_1000_CAFE_0089u64;
        let mut x_swiglu = vec![0u16; 16 * (k as usize)];
        for t in 0..16usize {
            for b in 0..num_b64 {
                let br = splitmix64_next(&mut xrng);
                let is_tail_blk = (br % 1000) < 89; // 8.9% ACT_TAIL blocks!
                let is_hb0_blk = (br % 1000) < 959; // 95.9% HB0 blocks!
                for j in 0..64usize {
                    let cr = splitmix64_next(&mut xrng);
                    let s = ((cr >> 4) & 1) as u16;
                    let e = if j == 0 {
                        128u16
                    } else if is_tail_blk && (j == 13 || (j == 41 && (cr & 1) == 0)) {
                        96u16 + ((cr >> 12) as u16 % 16) // 17..32 octaves below 128
                    } else if is_hb0_blk && j < 12 {
                        116u16 + ((cr >> 12) as u16 % 5) // 8..12 octaves below 128 (HB0)
                    } else {
                        122u16 + ((cr >> 12) as u16 % 7)
                    };
                    x_swiglu[t * (k as usize) + b * 64 + j] =
                        (s << 15) | (e << 7) | (((cr >> 24) as u16) & 0x7F);
                }
            }
        }
        let d_x = vk
            .create_ro_bytes_padded("q3_x", bytemuck::cast_slice(&x_swiglu))
            .unwrap();
        let d_y = vk.create_rw_zero_buf("q3_y", (16 * m * 2) as usize).unwrap();
        let b_slice = vk.ensure_bf16_peel_scratch(m, k, 16).unwrap();
        let dummy = VulkanBackend::buf_binding(&vk.dummy_ro_buf);
        let pipe_slice = vk
            .load_linear_pipeline_no_telemetry("bf16_int_peel_act_slice", 2, 16, None)
            .unwrap();
        let dense_ep = if vk.use_int_dot_decode() {
            "gemv_bf16_int_peel_dense_tier_b"
        } else {
            "gemv_bf16_int_peel_dense_tier_c"
        };
        let pipe_dense_gemv = vk
            .load_linear_pipeline_no_telemetry(dense_ep, 6, 36, None)
            .unwrap();
        let pipe_dense_coop = vk.can_use_tier_a_int8().then(|| {
            vk.load_linear_pipeline_no_telemetry(
                "gemm_bf16_int_peel_dense_tier_a",
                6,
                36,
                vk.profile.coop_int8_shape,
            )
            .unwrap()
        });
        let (ps_sig, ps_ef) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let dtypes_pk =
            (LSI4_DTYPE_BF16 as u32) | ((LSI4_DTYPE_BF16 as u32) << 8) | ((LSI4_DTYPE_BF16 as u32) << 24);
        let call_flags = 1u32 << 1;

        // Ramp RDNA 4 SCLK & GDDR6 MCLK out of idle (~100 ms sustained load across 4-buffer cold ring)
        // before recording `10 ns` VkQueryPool hardware timestamps!
        {
            let mut g_warm = vk.create_reusable_graph().unwrap();
            g_warm.begin(false).unwrap();
            for w_it in 0..32usize {
                vk.record_gemv_bf16_int_peel(
                    &mut g_warm,
                    VulkanBackend::buf_binding(&ring_pl[w_it & 3]),
                    VulkanBackend::buf_binding(&d_mc),
                    VulkanBackend::buf_binding(&d_x),
                    None,
                    VulkanBackend::buf_binding(&d_y),
                    ps_sig,
                    ps_ef,
                    m,
                    16,
                    k,
                    dtypes_pk,
                    call_flags,
                    m,
                    false,
                )
                .unwrap();
                g_warm.cmd_barrier_compute_rw();
            }
            g_warm.end().unwrap();
            for _ in 0..8 {
                vk.submit_graph_and_wait(&g_warm).unwrap();
            }
        }

        let mut bw_failures: Vec<String> = Vec::new();
        for &n_tok in &[1u32, 4u32, 6u32, 8u32, 16u32] {
            let iters = 32usize;
            let ts_pool = vk.create_timestamp_pool((iters * 4) as u32).unwrap();
            // Warmup 8 ring steps
            {
                let mut g = vk.create_reusable_graph().unwrap();
                g.begin(false).unwrap();
                for w_it in 0..8usize {
                    vk.record_gemv_bf16_int_peel(
                        &mut g,
                        VulkanBackend::buf_binding(&ring_pl[w_it & 3]),
                        VulkanBackend::buf_binding(&d_mc),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        VulkanBackend::buf_binding(&d_y),
                        ps_sig,
                        ps_ef,
                        m,
                        n_tok,
                        k,
                        dtypes_pk,
                        call_flags,
                        m,
                        false,
                    )
                    .unwrap();
                    g.cmd_barrier_compute_rw();
                }
                g.end().unwrap();
                vk.submit_graph_and_wait(&g).unwrap();
            }

            let use_coop = n_tok >= 2 && pipe_dense_coop.is_some();
            let mut g = vk.create_reusable_graph().unwrap();
            g.begin(false).unwrap();
            g.cmd_reset_timestamps(&ts_pool, 0, (iters * 4) as u32);
            for it in 0..iters {
                let qbase = (it * 4) as u32;
                let b_pl = VulkanBackend::buf_binding(&ring_pl[it & 3]);
                let b_mc = VulkanBackend::buf_binding(&d_mc);
                let b_x = VulkanBackend::buf_binding(&d_x);
                let b_out = VulkanBackend::buf_binding(&d_y);

                let slice_push: [u32; 4] = [n_tok, k, 0, 0];
                g.cmd_memory_barrier2(
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                );
                g.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qbase);
                g.cmd_dispatch_compute_peel_internal(
                    &pipe_slice,
                    &[b_x, b_slice],
                    bytemuck::cast_slice(&slice_push),
                    k.div_ceil(64)
                        .div_ceil((vk.compiled_local_size_x() / 32).max(1)),
                    n_tok,
                    1,
                )
                .unwrap();
                g.cmd_barrier_compute_rw_keep_peel_slice();
                g.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qbase + 1);
                g.cmd_memory_barrier2(
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_WRITE_BIT,
                    VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT,
                    VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT,
                );

                let dense_push: [u32; 9] =
                    [ps_sig, ps_ef, m, n_tok, k, 0, dtypes_pk, call_flags, m];
                let dense_bindings = [b_pl, b_mc, b_x, b_slice, dummy, b_out];
                g.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_TOP_OF_PIPE_BIT, qbase + 2);
                if use_coop {
                    g.cmd_dispatch_compute_peel_internal(
                        pipe_dense_coop.as_ref().unwrap(),
                        &dense_bindings,
                        bytemuck::cast_slice(&dense_push),
                        m.div_ceil(16),
                        n_tok.div_ceil(16),
                        1,
                    )
                    .unwrap();
                } else {
                    g.cmd_dispatch_compute_peel_internal(
                        &pipe_dense_gemv,
                        &dense_bindings,
                        bytemuck::cast_slice(&dense_push),
                        m.div_ceil(16),
                        n_tok.div_ceil(8),
                        1,
                    )
                    .unwrap();
                }
                g.cmd_barrier_compute_rw();
                g.cmd_write_timestamp(&ts_pool, VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, qbase + 3);
            }
            g.end().unwrap();
            vk.submit_graph_and_wait(&g).unwrap();

            let mut s1_ms = 0.0f64;
            let mut s2_ms = 0.0f64;
            for it in 0..iters {
                let qb = (it * 4) as u32;
                s1_ms += ts_pool.read_elapsed_ms(qb, qb + 1).unwrap();
                s2_ms += ts_pool.read_elapsed_ms(qb + 2, qb + 3).unwrap();
            }
            s1_ms /= iters as f64;
            s2_ms /= iters as f64;
            let s2_gbps = (enc.payload.len() as f64) / (s2_ms * 1e6);
            let s2_36l_ms = s2_ms * 36.0;
            eprintln!(
                "[QWEN3_SWIGLU_COLD_BENCH] N={n_tok} [4096,12288] (8.9% ACT_TAIL, 95.9% HB0, fused_mode={}): \
                 Stage1={:.4} ms | FusedVerify={:.4} ms ({:.1} GB/s, 36x down={:.2} ms, 0 Stage3!) | pa={:.2} MB + rb+patch={:.2} MB",
                if use_coop { "TierA_CoopMat" } else { "TierB_VDot4" },
                s1_ms,
                s2_ms,
                s2_gbps,
                s2_36l_ms,
                (plane_a_bytes as f64) / 1e6,
                (aux_rb_patch_bytes as f64) / 1e6,
            );
            let min_gbps = match n_tok {
                4 => 140.0,
                6 => 105.0,
                8 => 95.0,
                16 => 55.0,
                _ => 120.0,
            };
            if use_coop && matches!(n_tok, 4 | 6 | 8 | 16) && s2_gbps < min_gbps {
                bw_failures.push(format!("N={n_tok}: {s2_gbps:.1} GB/s < {min_gbps:.1} GB/s"));
            }
        }
        assert!(
            bw_failures.is_empty(),
            "expected Fused Verify Tier A Cold-GDDR6 bandwidth >= {{140,105,95,55}} GB/s at N={{4,6,8,16}}, failures: {}",
            bw_failures.join(", ")
        );
    }

    #[test]
    fn test_vulkan_phase_v3_gpu_verify_linear_parity() {
        use crate::backends::cpu::{
            cpu_baost4_sparse_int4_gemm, cpu_native_bf16_gemm_f32, cpu_native_bf16_gemv_f32,
            cpu_nvfp4_inreg_gemm_f32, cpu_nvfp4_inreg_gemv_f32, cpu_tcas_full_bf16_gemm_f32,
            cpu_tcas_funnel_gemv_f32, cpu_tcas_plane_a_gemm_f32,
        };
        use crate::codec::{
            pack_activations_i8_colmajor, pack_direct_nvfp4_matrix, pack_matrix_for_gpu_gemm,
            pack_native_bf16_pairs, pack_tcas_full_bf16_for_gpu_gemm, pack_tcas_funnel_matrix_u32,
        };
        use crate::common::dtypes::FloatFormat;
        use crate::common::prng::splitmix64_next;

        let Ok(vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.3 GpuVerifyBackend parity: no Vulkan device");
            return;
        };
        let mut ws = vk.create_bench_workspace().expect("ws");
        let (m, n, k) = (64usize, 16usize, 64usize);
        let act_exp = -6i32;
        let mut rng = 0x1234_5678_9ABC_DEF0u64;

        let mut w_bf16 = vec![0u32; m * k];
        for v in &mut w_bf16 {
            let r = splitmix64_next(&mut rng);
            let s = ((r >> 3) & 1) as u32;
            let e = 122u32 + (((r >> 8) as u32) & 3);
            let mt = ((r >> 16) as u32) & 0x7F;
            *v = (s << 15) | (e << 7) | mt;
        }
        let mut x_i8 = vec![0i8; k * n];
        for v in &mut x_i8 {
            *v = ((splitmix64_next(&mut rng) % 121) as i32 - 60) as i8;
        }
        let x_col = pack_activations_i8_colmajor(&x_i8, k, n);
        let x_f32: Vec<f32> = (0..k).map(|i| (x_i8[i * n] as f32) * 0.015625).collect();

        // 1. gemm_baost4_verify
        let gemm_bufs = pack_matrix_for_gpu_gemm(FloatFormat::BF16, &w_bf16, m, k, act_exp);
        let ref_b4 = cpu_baost4_sparse_int4_gemm(&gemm_bufs, &x_col, n, act_exp);
        let (got_b4, _) = vk
            .gemm_baost4_verify(&gemm_bufs, &x_col, n, act_exp)
            .expect("gemm_baost4_verify");
        for (i, (&g, &r)) in got_b4.iter().zip(ref_b4.iter()).enumerate() {
            assert!(
                (g - r).abs() <= 1e-4,
                "gemm_baost4_verify mismatch at {}: got={} ref={}",
                i,
                g,
                r
            );
        }

        // 2. Native BF16 GEMV & GEMM
        let nat_pairs = pack_native_bf16_pairs(&w_bf16);
        let w_nat = vk.upload_native_bf16(&nat_pairs, m, k).expect("up nat");
        let ref_nv = cpu_native_bf16_gemv_f32(&nat_pairs, &x_f32, m, k);
        let (got_nv, _) = vk
            .bench_native_bf16_gemv_with_ws(&mut ws, &w_nat, &x_f32, 1, 2)
            .expect("nat gemv");
        for (i, (&g, &r)) in got_nv.iter().zip(ref_nv.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "native_bf16_gemv mismatch at {}: {} vs {}", i, g, r);
        }
        let ref_nm = cpu_native_bf16_gemm_f32(&nat_pairs, &x_col, m, n, k, act_exp);
        let (got_nm, _) = vk
            .bench_native_bf16_gemm_with_ws(&mut ws, &w_nat, &x_col, n, act_exp, 1, 2)
            .expect("nat gemm");
        for (i, (&g, &r)) in got_nm.iter().zip(ref_nm.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "native_bf16_gemm mismatch at {}: {} vs {}", i, g, r);
        }

        // 3. Plane-A GEMM & Funnel GEMV
        let funnel = pack_tcas_funnel_matrix_u32(FloatFormat::BF16, &w_bf16, m, k);
        let w_pa = vk
            .upload_tcas_plane_a(&funnel.w_qhi8_u32, &funnel.w_emax_pk, m, k)
            .expect("up pa");
        let ref_pag = cpu_tcas_plane_a_gemm_f32(&funnel, &x_col, n, act_exp);
        let (got_pag, _) = vk
            .bench_tcas_plane_a_gemm_with_ws(&mut ws, &w_pa, &x_col, n, act_exp, 1, 2)
            .expect("pa gemm");
        for (i, (&g, &r)) in got_pag.iter().zip(ref_pag.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "plane_a_gemm mismatch at {}: {} vs {}", i, g, r);
        }
        let ref_pav = cpu_tcas_funnel_gemv_f32(&funnel, &x_f32);
        let (got_pav, _) = vk
            .bench_tcas_funnel_gemv_with_ws(&mut ws, &w_pa, &x_f32, 1, 2)
            .expect("pa gemv");
        for (i, (&g, &r)) in got_pav.iter().zip(ref_pav.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "funnel_gemv mismatch at {}: {} vs {}", i, g, r);
        }

        // 4. Full-cascade BF16 GEMM
        let full_bufs = pack_tcas_full_bf16_for_gpu_gemm(&w_bf16, m, k);
        let w_full = vk
            .upload_tcas_full_bf16(
                &full_bufs.w_qhi8_u32,
                &full_bufs.w_ulo4_u32,
                &full_bufs.w_emax_pk,
                &full_bufs.row_tail_offsets,
                &full_bufs.tail_k_indices,
                &full_bufs.tail_sm8_meta,
                &full_bufs.row_esc_offsets,
                &full_bufs.esc_k_indices,
                &full_bufs.esc_raw_hi16,
                m,
                k,
            )
            .expect("up full");
        let ref_full = cpu_tcas_full_bf16_gemm_f32(&full_bufs, &x_col, n, act_exp);
        let (got_full, _) = vk
            .bench_tcas_full_bf16_gemm_with_ws(&mut ws, &w_full, &x_col, n, act_exp, 1, 2)
            .expect("full gemm");
        for (i, (&g, &r)) in got_full.iter().zip(ref_full.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "full_bf16_gemm mismatch at {}: {} vs {}", i, g, r);
        }

        // 5. NVFP4 GEMV & GEMM
        let nv_packed: Vec<u8> = (0..(m * k / 2))
            .map(|_| (splitmix64_next(&mut rng) & 0xFF) as u8)
            .collect();
        let nv_scales: Vec<u8> = (0..(m * k / 16))
            .map(|_| (0x28 + (splitmix64_next(&mut rng) & 0x1F)) as u8)
            .collect();
        let nv = pack_direct_nvfp4_matrix(&nv_packed, &nv_scales, 0.75, m, k);
        let w_nv = vk
            .upload_nvfp4(&nv.w_nvfp4_u32, &nv.w_scale_e4m3_pk, nv.tensor_scale_s2, m, k)
            .expect("up nvfp4");
        let ref_nvv = cpu_nvfp4_inreg_gemv_f32(&nv, &x_f32);
        let (got_nvv, _) = vk
            .bench_nvfp4_inreg_gemv_with_ws(&mut ws, &w_nv, &x_f32, 1, 2)
            .expect("nvfp4 gemv");
        for (i, (&g, &r)) in got_nvv.iter().zip(ref_nvv.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "nvfp4_gemv mismatch at {}: {} vs {}", i, g, r);
        }
        let ref_nvm = cpu_nvfp4_inreg_gemm_f32(&nv, &x_col, n, act_exp);
        let (got_nvm, _) = vk
            .bench_nvfp4_inreg_gemm_with_ws(&mut ws, &w_nv, &x_col, n, act_exp, 1, 2)
            .expect("nvfp4 gemm");
        for (i, (&g, &r)) in got_nvm.iter().zip(ref_nvm.iter()).enumerate() {
            assert!((g - r).abs() <= 1e-4, "nvfp4_gemm mismatch at {}: {} vs {}", i, g, r);
        }
    }

    #[test]
    fn test_vulkan_phase_v3_cold_l3_29_shape_gate() {
        let Ok(vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.3 Cold-L3 29-shape gate: no Vulkan device");
            return;
        };
        let report = crate::verification::backend_bench_runner::run_vulkan_cold_l3_29_shape_gate(&vk)
            .expect("run_vulkan_cold_l3_29_shape_gate");
        eprintln!(
            "=== Vulkan Phase V.3 Cold-L3 Gate ({}) | warmup={:.1}ms | ring>={}MiB | windows={} ===",
            report.device_summary,
            report.warmup_ms,
            report.eviction_ring_min_bytes / (1024 * 1024),
            report.paired_windows
        );
        eprintln!(
            "{:>2} | {:<32} | {:>9} | {:>9} | {:>6} | {:>8} | {:>8} | {:>6} | {:>9} | {}",
            "#", "Shape", "BitLockB", "NativeB", "Save%", "BL_us", "Nat_us", "Spdup", "MaxErr", "Pass"
        );
        for r in &report.rows {
            eprintln!(
                "{:>2} | {:<32} | {:>9} | {:>9} | {:>5.1}% | {:>8.1} | {:>8.1} | {:>5.2}x | {:>9.2e} | {}",
                r.index,
                r.family,
                r.stored_bytes,
                r.native_bytes,
                r.bytes_saving_pct,
                r.bitlock_us,
                r.native_us,
                r.speedup,
                r.max_abs_err,
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        eprintln!(
            "Quantized shapes passed: {}/{} | FP32 exactness passed: {}/{}",
            report.quantized_shapes_passed,
            report.quantized_shapes_total,
            report.fp32_shapes_passed,
            report.fp32_shapes_total
        );
        assert!(
            report.all_passed,
            "Cold-L3 29-shape gate failed ({}/{} quantized, {}/{} FP32)",
            report.quantized_shapes_passed,
            report.quantized_shapes_total,
            report.fp32_shapes_passed,
            report.fp32_shapes_total
        );
    }

    #[test]
    fn test_vulkan_phase_v4_exact_funnel_100_replays_zero_fill_buffer() {
        use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
        use crate::common::splitmix64_next;
        use crate::common::gpu_abi_layout::{
            parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
            TensorRole, ENC_SPLIT3_BF16, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
            MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
            MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_VA_OFFSET,
            MC_PLAN_HEADER_WORDS, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS,
            MC_WORD_PLANES_BYTE_LEN, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
            PLANE_FLAG_SWIZZLED_EV_OD, PLANE_ID_GPU_EXEC_META,
        };

        let Ok(vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.4 100-replay test: no Vulkan device");
            return;
        };

        let m = 2048usize;
        let k = 256usize;
        let surv_cap = 512u32;

        for &(label, dt_code, dt_u8) in &[
            ("BF16", DtypeCode::BF16, LSI4_DTYPE_BF16),
            ("FP16", DtypeCode::F16, LSI4_DTYPE_F16),
            ("FP32", DtypeCode::F32, LSI4_DTYPE_F32),
        ] {
            let mut rng = 0x4444_1234_5678_9ABC ^ (dt_u8 as u64 * 0x9E37_79B9_7F4A_7C15);
            let mut w_f64 = vec![0.0f64; m * k];
            let raw_bytes: Vec<u8> = match dt_u8 {
                LSI4_DTYPE_F32 => {
                    let mut w = vec![0u32; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 777 { 0u32 } else { ((v >> 2) & 1) as u32 };
                            let e = if r == 777 { 126u32 } else { 122u32 + (((v >> 8) as u32) % 3) };
                            let mt = ((v >> 16) as u32) & 0x7F_FFFF;
                            let bits = (s << 31) | (e << 23) | mt;
                            w[r * k + c] = bits;
                            w_f64[r * k + c] = f32::from_bits(bits) as f64;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
                LSI4_DTYPE_F16 => {
                    let mut w = vec![0u16; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 777 { 0u16 } else { ((v >> 2) & 1) as u16 };
                            let e = if r == 777 { 14u16 } else { 10u16 + (((v >> 8) as u16) % 3) };
                            let mt = ((v >> 16) as u16) & 0x3FF;
                            let bits = (s << 15) | (e << 10) | mt;
                            w[r * k + c] = bits;
                            w_f64[r * k + c] = crate::common::float_formats::f16_bits_to_f32(bits) as f64;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
                _ => {
                    let mut w = vec![0u16; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 777 { 0u16 } else { ((v >> 2) & 1) as u16 };
                            let e = if r == 777 { 126u16 } else { 122u16 + (((v >> 8) as u16) % 3) };
                            let mt = ((v >> 16) as u16) & 0x7F;
                            let bits = (s << 15) | (e << 7) | mt;
                            w[r * k + c] = bits;
                            w_f64[r * k + c] = f32::from_bits((bits as u32) << 16) as f64;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
            };

            let spec = TcasV3EncodeSpec {
                native_dtype: dt_code,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                m_rows: m as u32,
                k_cols: k as u32,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                enable_exact_funnel: true,
                ..Default::default()
            };
            let enc = encode_tcas_v3(&spec, &raw_bytes).expect("encode funnel");
            assert!(
                enc.payload.len() < raw_bytes.len(),
                "{}: stored {} >= native {}",
                label,
                enc.payload.len(),
                raw_bytes.len()
            );
            let (_, entries) = parse_v3_payload_directory_slice(&enc.payload).unwrap();
            let pa_ent = entries
                .iter()
                .find(|e| {
                    (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                        && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                })
                .unwrap();
            let pb_ent = entries
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16)
                .unwrap();
            let b_off = pb_ent.offset_u32 as usize;
            let pa_prefix = &enc.payload[..b_off];
            let pb_slice = v3_plane_slice(&enc.payload, pb_ent).unwrap();
            let shdr = parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, pa_ent).unwrap())
                .unwrap();
            let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
            mc_words[MC_WORD_PLANES_BYTE_LEN] = b_off as u32;
            mc_words[MC_WORD_NUM_BUCKETS] = 1;
            mc_words[MC_WORD_NATIVE_DTYPE] = dt_u8 as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
                | ((shdr.scale_fmt as u32) << 8)
                | ((shdr.va_slices as u32) << 16)
                | ((shdr.aux_stride_64 as u32) << 24);
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] = pa_ent.elem_dtype as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;

            let me = entries
                .iter()
                .find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META)
                .unwrap();
            let ms = v3_plane_slice(&enc.payload, me).unwrap();
            let (_, mh, mslice) =
                crate::codec::parse_gpu_exec_meta_slice(me.offset_u32 as usize, ms).unwrap();
            let re_off = mh.row_err_off_u32 as usize;
            let row_err_f32: Vec<f32> = (0..m)
                .map(|r| crate::common::binary_io::read_f32_le(&mslice[re_off..], r))
                .collect();

            let d_pa = vk.create_ro_bytes_padded("t100_pa", pa_prefix).unwrap();
            let pb_host = vk.create_mapped_host_buffer(pb_slice).unwrap();
            let d_mc = vk
                .create_ro_bytes_padded("t100_mc", bytemuck::cast_slice(&mc_words))
                .unwrap();
            let d_re = vk
                .create_ro_bytes_padded("t100_re", bytemuck::cast_slice(&row_err_f32))
                .unwrap();
            let x_elem_bytes = if dt_u8 == LSI4_DTYPE_F32 { 4 } else { 2 };
            let mut d_x_host = vk
                .allocator()
                .alloc_host_visible_buffer(k * x_elem_bytes)
                .unwrap();
            let d_scores = vk.create_rw_zero_buf("t100_sc", m * 4).unwrap();
            let d_part = vk.create_rw_zero_buf("t100_pt", 64 * 4).unwrap();
            let d_cnt = vk.create_rw_zero_buf("t100_ct", 16).unwrap();
            let d_xn = vk.create_rw_zero_buf("t100_xn", 16).unwrap();
            let d_mlb = vk.create_rw_zero_buf("t100_lb", 16).unwrap();
            let d_sidx = vk.create_rw_zero_buf("t100_si", (surv_cap as usize) * 4).unwrap();
            let d_nsurv = vk.create_rw_zero_buf("t100_ns", 16).unwrap();
            let d_y = vk.create_rw_zero_buf("t100_y", m * x_elem_bytes).unwrap();
            let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);

            // Record ONE reusable VkCommandBuffer graph (0 vkCmdFillBuffer calls!).
            let mut graph = vk.create_reusable_graph().unwrap();
            graph.begin(true).unwrap();
            vk.record_exact_funnel_pipeline(
                &mut graph,
                dt_u8 == LSI4_DTYPE_F32,
                VulkanBackend::buf_binding(&d_pa),
                VulkanBackend::mapped_host_binding(&pb_host),
                VulkanBackend::buf_binding(&d_mc),
                VulkanBackend::buf_binding(&d_re),
                VulkanBackend::buf_binding(&d_x_host),
                None,
                None,
                VulkanBackend::buf_binding(&d_scores),
                VulkanBackend::buf_binding(&d_part),
                VulkanBackend::buf_binding(&d_cnt),
                VulkanBackend::buf_binding(&d_xn),
                VulkanBackend::buf_binding(&d_mlb),
                VulkanBackend::buf_binding(&d_sidx),
                VulkanBackend::buf_binding(&d_nsurv),
                VulkanBackend::buf_binding(&d_y),
                ps_s,
                ps_e,
                ps_s,
                ps_e,
                0x3F80_0000u32,
                0x3F80_0000u32,
                m as u32,
                1,
                k as u32,
                surv_cap,
                dt_u8,
                dt_u8,
                0,
                dt_u8,
                0,
                false,
                m as u32,
                pb_slice.len() as u32,
            )
            .unwrap();
            graph.end().unwrap();
            assert_eq!(
                graph.recorded_fill_buffers(),
                0,
                "{}: reusable ExactFunnel graph must have 0 vkCmdFillBuffer calls",
                label
            );

            // Replay the EXACT SAME VkCommandBuffer 105 consecutive times with changing inputs!
            for rep in 0..105usize {
                let mut x_f64 = vec![0.0f64; k];
                let xb: Vec<u8> = match dt_u8 {
                    LSI4_DTYPE_F32 => {
                        let mut x = vec![0f32; k];
                        for (c, slot) in x.iter_mut().enumerate() {
                            let val = 0.25 + (((rep * 13 + c) % 31) as f32) * 0.015625;
                            *slot = val;
                            x_f64[c] = val as f64;
                        }
                        bytemuck::cast_slice(&x).to_vec()
                    }
                    LSI4_DTYPE_F16 => {
                        let mut x = vec![0u16; k];
                        for (c, slot) in x.iter_mut().enumerate() {
                            let val = 0.25 + (((rep * 13 + c) % 31) as f32) * 0.015625;
                            let h = crate::common::float_formats::f32_to_f16_bits_rne_safe(val);
                            *slot = h;
                            x_f64[c] = crate::common::float_formats::f16_bits_to_f32(h) as f64;
                        }
                        bytemuck::cast_slice(&x).to_vec()
                    }
                    _ => {
                        let mut x = vec![0u16; k];
                        for (c, slot) in x.iter_mut().enumerate() {
                            let val = 0.25 + (((rep * 13 + c) % 31) as f32) * 0.015625;
                            let b = crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(val);
                            *slot = b;
                            x_f64[c] = f32::from_bits((b as u32) << 16) as f64;
                        }
                        bytemuck::cast_slice(&x).to_vec()
                    }
                };
                d_x_host.write_host_bytes(&xb).unwrap();
                vk.submit_graph_and_wait(&graph).unwrap();

                // Verify counter self-reset to 0 and exact argmax on sampled + final replays.
                if rep < 5 || rep == 50 || rep >= 102 {
                    let mut cnt = [0u32; 1];
                    let mut ns = [0u32; 1];
                    vk.readback_into(&d_cnt, &mut cnt).unwrap();
                    vk.readback_into(&d_nsurv, &mut ns).unwrap();
                    assert_eq!(
                        cnt[0], 0,
                        "{} replay {}: wg_done_counter corrupted ({})",
                        label, rep, cnt[0]
                    );
                    assert!(ns[0] >= 1 && ns[0] < (m as u32), "{} replay {}: bad n_surv={}", label, rep, ns[0]);

                    let mut y_bytes = vec![0u8; m * x_elem_bytes];
                    vk.readback_into(&d_y, &mut y_bytes).unwrap();
                    let y_gpu: Vec<f32> = match dt_u8 {
                        LSI4_DTYPE_F32 => bytemuck::cast_slice::<u8, f32>(&y_bytes).to_vec(),
                        LSI4_DTYPE_F16 => bytemuck::cast_slice::<u8, u16>(&y_bytes)
                            .iter()
                            .map(|&h| crate::common::float_formats::f16_bits_to_f32(h))
                            .collect(),
                        _ => bytemuck::cast_slice::<u8, u16>(&y_bytes)
                            .iter()
                            .map(|&b| f32::from_bits((b as u32) << 16))
                            .collect(),
                    };

                    // CPU exact oracle argmax
                    let mut best_ref_r = 0usize;
                    let mut best_ref_v = f64::NEG_INFINITY;
                    for r in 0..m {
                        let mut acc = 0.0f64;
                        for c in 0..k {
                            acc += w_f64[r * k + c] * x_f64[c];
                        }
                        if acc > best_ref_v {
                            best_ref_v = acc;
                            best_ref_r = r;
                        }
                    }
                    let mut best_gpu_r = 0usize;
                    let mut best_gpu_v = f32::NEG_INFINITY;
                    for (r, &v) in y_gpu.iter().enumerate() {
                        if v > best_gpu_v {
                            best_gpu_v = v;
                            best_gpu_r = r;
                        }
                    }
                    assert_eq!(
                        best_gpu_r, best_ref_r,
                        "{} replay {}: top-1 flip (gpu={} vs ref={})",
                        label, rep, best_gpu_r, best_ref_r
                    );
                    // Verify winning row was NOT pruned (exact surviving logit bit-exact to CPU f64 RNE).
                    let ref_enc = match dt_u8 {
                        LSI4_DTYPE_F32 => (best_ref_v as f32).to_bits(),
                        LSI4_DTYPE_F16 => {
                            crate::common::float_formats::f32_to_f16_bits_rne_safe(best_ref_v as f32) as u32
                        }
                        _ => {
                            crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(best_ref_v as f32) as u32
                        }
                    };
                    let gpu_enc = match dt_u8 {
                        LSI4_DTYPE_F32 => y_gpu[best_ref_r].to_bits(),
                        _ => bytemuck::cast_slice::<u8, u16>(&y_bytes)[best_ref_r] as u32,
                    };
                    assert_eq!(
                        gpu_enc, ref_enc,
                        "{} replay {}: winning row {} bit mismatch (gpu=0x{:x} vs ref=0x{:x})",
                        label, rep, best_ref_r, gpu_enc, ref_enc
                    );
                }
            }
        }
    }

    #[test]
    fn test_vulkan_phase_v4_create_linear_plan_with_plane_b_zero_d2h_and_hip_graph() {
        use crate::backends::hip::{HipBackend, HipBuffer};
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16};
        use crate::common::gpu_abi_layout::{
            Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc, LSI4_BACKEND_VULKAN,
            LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST,
        };
        use crate::common::splitmix64_next;
        use crate::runtime::Lsi4Runtime;

        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let Ok(rt) = Lsi4Runtime::new(Some(&opts)) else {
            eprintln!("SKIP Phase V.4 zero-D2H test: no Vulkan runtime");
            return;
        };
        let Some(vk) = rt.vulkan.as_ref() else {
            return;
        };

        let m = 2048usize;
        let k = 512usize;
        let mut rng = 0xCAFE_BEEF_9988_7766u64;
        let mut w_u16 = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let v = splitmix64_next(&mut rng);
                let s = if r == 1337 { 0u16 } else { ((v >> 1) & 1) as u16 };
                let e = if r == 1337 { 126u16 } else { 122u16 + (((v >> 8) as u16) % 3) };
                let mt = ((v >> 16) as u16) & 0x7F;
                w_u16[r * k + c] = (s << 15) | (e << 7) | mt;
            }
        }
        let raw_bytes = bytemuck::cast_slice(&w_u16).to_vec();
        let spec = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask::default(),
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc = encode_tcas_v3(&spec, &raw_bytes).unwrap();
        let mut desc = TensorRuntimeDesc::default();
        desc.m_rows = m as u32;
        desc.k_cols = k as u32;
        desc.native_dtype = LSI4_DTYPE_BF16;
        desc.role = TensorRole::EmbedOrTiedLmHead as u8;
        desc.planes_byte_len = enc.payload.len() as u64;
        desc.tensor_scale_s2 = 1.0;
        desc.post_scale_f32 = 1.0;

        let (b_off, b_len) = rt
            .query_v3_plane_b_split(&desc, &enc.payload)
            .expect("query_v3_plane_b_split must be enabled on LSI4_BACKEND_VULKAN");
        assert!(b_off > 0 && b_len > 16 && b_off + b_len <= enc.payload.len());

        let x_u16: Vec<u16> = (0..k)
            .map(|c| {
                crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(
                    0.25 + ((c % 17) as f32) * 0.015625,
                )
            })
            .collect();
        let x_bytes: Vec<u8> = bytemuck::cast_slice(&x_u16).to_vec();

        // 1. Host prefix + Host Plane-B split binding
        let plan_host = rt
            .create_linear_plan_with_plane_b(
                &desc,
                enc.payload.as_ptr() as *const c_void,
                b_off,
                None,
                enc.payload[b_off..b_off + b_len].as_ptr() as *const c_void,
                b_len,
                b_off,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .expect("host split create_linear_plan_with_plane_b");
        let mut y_host = vec![0u16; m];
        let mut n_surv = 0u64;
        rt.exec_lm_head_funnel_plan_with_mem(
            &plan_host,
            x_bytes.as_ptr() as *const c_void,
            y_host.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
            Some(&mut n_surv),
        )
        .expect("exec_lm_head_funnel_plan host");
        assert!(n_surv >= 1 && n_surv < (m as u64));
        let top1_host = y_host
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| {
                f32::from_bits((**a as u32) << 16)
                    .partial_cmp(&f32::from_bits((**b as u32) << 16))
                    .unwrap()
            })
            .unwrap()
            .0;
        assert_eq!(top1_host, 1337);

        // 2. Live foreign HipDevice Plane-A prefix + Host Plane-B + HIP Graph replay (0 bulk D2H, 0 caller waits!)
        let Ok(hip) = HipBackend::new() else {
            eprintln!("SKIP foreign HipDevice DMA-BUF sub-check: no HIP backend");
            return;
        };
        let (dev_pa, _) = HipBuffer::upload_raw(&hip.api_arc(), &enc.payload[..b_off]).unwrap();
        let (dev_x, _) = HipBuffer::upload_raw(&hip.api_arc(), &x_bytes).unwrap();
        let dev_y = hip.alloc_bytes(m * 2).unwrap();
        hip.device_synchronize().unwrap();

        vk.reset_dmabuf_d2h_bytes();
        let plan_dev = rt
            .create_linear_plan_with_plane_b(
                &desc,
                dev_pa.as_raw_ptr() as *const c_void,
                b_off,
                None,
                enc.payload[b_off..b_off + b_len].as_ptr() as *const c_void,
                b_len,
                b_off,
                LSI4_MEM_ALL_HIP_DEVICE,
                0,
            )
            .expect("HipDevice split create_linear_plan_with_plane_b");
        let d2h_bytes = vk.dmabuf_d2h_bytes();
        eprintln!(
            "Phase V.4 Zero-D2H check: Plane-A prefix={} B, metadata D2H={} B ({:.2}%)",
            b_off,
            d2h_bytes,
            (d2h_bytes as f64 / b_off as f64) * 100.0
        );
        assert!(
            d2h_bytes <= 16_384,
            "Bulk Plane-A D2H detected! downloaded {} B vs prefix {} B",
            d2h_bytes,
            b_off
        );

        let mut stream: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (hip.api_arc().stream_create_with_flags.unwrap())(&mut stream, 1),
                0
            );
        }
        let waits_before = vk.host_wait_count();
        rt.exec_lm_head_funnel_plan_with_mem(
            &plan_dev,
            dev_x.as_raw_ptr() as *const c_void,
            dev_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
            None,
        )
        .expect("eager foreign HipDevice funnel launch");
        assert_eq!(
            vk.host_wait_count(),
            waits_before,
            "eager foreign HipDevice funnel launch must perform 0 caller-thread host waits"
        );
        hip.stream_synchronize(stream).unwrap();
        let mut y_dev_out = vec![0u16; m];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_dev_out),
            dev_y.as_raw_ptr(),
            stream,
        )
        .unwrap();
        hip.stream_synchronize(stream).unwrap();
        assert_eq!(y_dev_out[1337], y_host[1337]);

        // Live hipStreamBeginCapture -> hipGraphLaunch replay (0 caller-thread waits!).
        #[cfg(target_os = "linux")]
        {
            type HipBeginCaptureFn =
                unsafe extern "C" fn(*mut c_void, std::ffi::c_int) -> std::ffi::c_int;
            type HipEndCaptureFn =
                unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> std::ffi::c_int;
            type HipGraphInstantiateFn = unsafe extern "C" fn(
                *mut *mut c_void,
                *mut c_void,
                *mut *mut c_void,
                *mut std::ffi::c_char,
                usize,
            ) -> std::ffi::c_int;
            type HipGraphLaunchFn =
                unsafe extern "C" fn(*mut c_void, *mut c_void) -> std::ffi::c_int;
            type HipGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> std::ffi::c_int;

            let hip_lib_path = std::fs::read_to_string("/proc/self/maps").ok().and_then(|maps| {
                maps.lines().find_map(|line| {
                    let p = line.split_whitespace().last()?;
                    (p.contains("libamdhip64.so") && std::path::Path::new(p).is_file())
                        .then(|| p.to_string())
                })
            });
            let lib_path = hip_lib_path.expect("libamdhip64.so loaded in /proc/self/maps");
            let lib = unsafe { libloading::Library::new(&lib_path) }.expect("open libamdhip64");
            let (begin_cap, end_cap, inst_fn, launch_fn, exec_destroy, graph_destroy) = unsafe {
                (
                    *lib.get::<HipBeginCaptureFn>(b"hipStreamBeginCapture\0").unwrap(),
                    *lib.get::<HipEndCaptureFn>(b"hipStreamEndCapture\0").unwrap(),
                    *lib.get::<HipGraphInstantiateFn>(b"hipGraphInstantiate\0").unwrap(),
                    *lib.get::<HipGraphLaunchFn>(b"hipGraphLaunch\0").unwrap(),
                    *lib.get::<HipGraphDestroyFn>(b"hipGraphExecDestroy\0").unwrap(),
                    *lib.get::<HipGraphDestroyFn>(b"hipGraphDestroy\0").unwrap(),
                )
            };
            hip.memset_zero_async(dev_y.as_raw_ptr(), m * 2, stream).unwrap();
            hip.stream_synchronize(stream).unwrap();

            let waits_cap_before = vk.host_wait_count();
            assert_eq!(unsafe { begin_cap(stream, 0) }, 0);
            rt.exec_lm_head_funnel_plan_with_mem(
                &plan_dev,
                dev_x.as_raw_ptr() as *const c_void,
                dev_y.as_raw_ptr(),
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                LSI4_MEM_ALL_HIP_DEVICE,
                stream,
                None,
            )
            .expect("captured foreign HipDevice funnel launch");
            let mut hip_graph: *mut c_void = std::ptr::null_mut();
            let mut hip_exec: *mut c_void = std::ptr::null_mut();
            unsafe {
                assert_eq!(end_cap(stream, &mut hip_graph), 0);
                assert_eq!(
                    inst_fn(
                        &mut hip_exec,
                        hip_graph,
                        std::ptr::null_mut(),
                        std::ptr::null_mut(),
                        0
                    ),
                    0
                );
                for _ in 0..3 {
                    assert_eq!(launch_fn(hip_exec, stream), 0);
                }
            }
            assert_eq!(
                vk.host_wait_count(),
                waits_cap_before,
                "captured hipGraphLaunch replay must perform 0 caller-thread host waits"
            );
            hip.stream_synchronize(stream).unwrap();
            let mut y_cap_out = vec![0u16; m];
            hip.download_bytes_async(
                bytemuck::cast_slice_mut(&mut y_cap_out),
                dev_y.as_raw_ptr(),
                stream,
            )
            .unwrap();
            hip.stream_synchronize(stream).unwrap();
            assert_eq!(y_cap_out[1337], y_host[1337]);
            unsafe {
                let _ = exec_destroy(hip_exec);
                let _ = graph_destroy(hip_graph);
            }
        }
        unsafe {
            if let Some(destroy_fn) = hip.api_arc().stream_destroy {
                let _ = destroy_fn(stream);
            }
        }
    }

    #[test]
    fn test_vulkan_phase_v4_hip_device_zero_plane_a_d2h_and_dispatch() {
        use crate::backends::hip::{HipBackend, HipBuffer};
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_I32};
        use crate::common::gpu_abi_layout::{
            parse_v3_payload_directory_slice, Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc,
            LSI4_BACKEND_VULKAN, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST, PLANE_FLAG_PLANE_B,
            PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EV_OD,
        };
        use crate::common::splitmix64_next;
        use crate::runtime::Lsi4Runtime;

        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let Ok(rt) = Lsi4Runtime::new(Some(&opts)) else {
            eprintln!("SKIP Phase V.4 HipDevice zero-Plane-A-D2H test: no Vulkan runtime");
            return;
        };
        let Some(vk) = rt.vulkan.as_ref() else {
            return;
        };
        let Ok(hip) = HipBackend::new() else {
            eprintln!("SKIP Phase V.4 HipDevice zero-Plane-A-D2H test: no HIP backend");
            return;
        };

        let m = 2048usize;
        let k = 512usize;
        let mut rng = 0x5150_ABCD_EF01_2345u64;
        let mut w_u16 = vec![0u16; m * k];
        for r in 0..m {
            for c in 0..k {
                let v = splitmix64_next(&mut rng);
                let s = if r == 777 || r == 1337 {
                    0u16
                } else {
                    ((v >> 1) & 1) as u16
                };
                let e = if r == 1337 {
                    126u16
                } else if r == 777 {
                    125u16
                } else {
                    122u16 + (((v >> 8) as u16) % 3)
                };
                let mt = ((v >> 16) as u16) & 0x7F;
                w_u16[r * k + c] = (s << 15) | (e << 7) | mt;
            }
        }
        let raw_bytes = bytemuck::cast_slice(&w_u16).to_vec();

        // Encode two-plane tied embedding / lm_head payload (`subfmt 7` Plane-A + `LPB7` Plane-B).
        let spec_tied = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::EmbedOrTiedLmHead,
            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask::default(),
            enable_exact_funnel: true,
            ..Default::default()
        };
        let enc_tied = encode_tcas_v3(&spec_tied, &raw_bytes).unwrap();
        let (_, tied_entries) = parse_v3_payload_directory_slice(&enc_tied.payload).unwrap();
        let tied_plane_a_bytes: u64 = tied_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
            })
            .map(|e| e.byte_len_u32 as u64)
            .sum();
        assert!(tied_plane_a_bytes > 256_000);

        let mut desc_tied = TensorRuntimeDesc::default();
        desc_tied.m_rows = m as u32;
        desc_tied.k_cols = k as u32;
        desc_tied.native_dtype = LSI4_DTYPE_BF16;
        desc_tied.role = TensorRole::EmbedOrTiedLmHead as u8;
        desc_tied.planes_byte_len = enc_tied.payload.len() as u64;
        desc_tied.tensor_scale_s2 = 1.0;
        desc_tied.post_scale_f32 = 1.0;

        let (b_off, b_len) = rt
            .query_v3_plane_b_split(&desc_tied, &enc_tied.payload)
            .expect("query_v3_plane_b_split on tied payload");
        let tied_plane_b_bytes = b_len as u64;
        assert!(b_off as u64 >= tied_plane_a_bytes && tied_plane_b_bytes > 16);

        // Prepare N=4 activations (`x_n4`) and Host reference outputs (`y_host_n1`, `y_host_n4`).
        let mut x_n4_u16 = vec![0u16; 4 * k];
        for tok in 0..4 {
            for c in 0..k {
                let sign = if tok == 2 && (c & 1) == 1 { -1.0f32 } else { 1.0f32 };
                let val = sign * (0.20 + (((c + tok * 5) % 19) as f32) * 0.015625);
                x_n4_u16[tok * k + c] =
                    crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(val);
            }
        }
        let x_n4_bytes: Vec<u8> = bytemuck::cast_slice(&x_n4_u16).to_vec();
        let x_n1_bytes: Vec<u8> = x_n4_bytes[..k * 2].to_vec();

        // Warm Vulkan slab & build Host reference via create_linear_plan + exec_linear_plan_with_mem.
        let plan_tied_host = rt
            .create_linear_plan(
                &desc_tied,
                enc_tied.payload.as_ptr() as *const c_void,
                enc_tied.payload.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .expect("host create_linear_plan tied");
        assert!(plan_tied_host.is_exact_funnel_vulkan());
        let mut y_host_n1 = vec![0u16; m];
        rt.exec_linear_plan_with_mem(
            &plan_tied_host,
            x_n1_bytes.as_ptr() as *const c_void,
            y_host_n1.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .expect("host exec_linear_plan_with_mem ExactFunnelVulkan N=1");
        let mut y_host_n4 = vec![0u16; 4 * m];
        rt.exec_linear_plan_with_mem(
            &plan_tied_host,
            x_n4_bytes.as_ptr() as *const c_void,
            y_host_n4.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            4,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .expect("host exec_linear_plan_with_mem ExactFunnelVulkan N=4");

        // Create HIP stream and upload unsplit tied payload + activations + token IDs to HipDevice.
        let mut stream: *mut c_void = std::ptr::null_mut();
        unsafe {
            assert_eq!(
                (hip.api_arc().stream_create_with_flags.unwrap())(&mut stream, 1),
                0
            );
        }
        let (dev_tied_full, _) = HipBuffer::upload_raw(&hip.api_arc(), &enc_tied.payload).unwrap();
        let (dev_x_n1, _) = HipBuffer::upload_raw(&hip.api_arc(), &x_n1_bytes).unwrap();
        let (dev_x_n4, _) = HipBuffer::upload_raw(&hip.api_arc(), &x_n4_bytes).unwrap();
        let dev_y_n1 = hip.alloc_bytes(m * 2).unwrap();
        let dev_y_n4 = hip.alloc_bytes(4 * m * 2).unwrap();
        hip.device_synchronize().unwrap();

        // Verify scale sign guard rejects negative/zero/nonfinite scales on ExactFunnelVulkan.
        for &(bad_ps, bad_s2) in &[(-1.0f32, 1.0f32), (0.0, 1.0), (f32::NAN, 1.0), (1.0, 0.0)] {
            let mut bad_desc = desc_tied;
            bad_desc.post_scale_f32 = bad_ps;
            bad_desc.tensor_scale_s2 = bad_s2;
            let bad_plan = rt
                .create_linear_plan(
                    &bad_desc,
                    dev_tied_full.as_raw_ptr() as *const c_void,
                    enc_tied.payload.len(),
                    None,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    0,
                )
                .expect("bad scale create_linear_plan");
            assert!(
                !bad_plan.is_exact_funnel_vulkan(),
                "ExactFunnelVulkan must reject post_scale={} tensor_scale_s2={}",
                bad_ps,
                bad_s2
            );
        }
        assert_eq!(rt.d2h_transfer_bytes(), 0);

        // (a) Unsplit tied-lm_head on HipDevice: create_linear_plan + exec_linear_plan_with_mem (N=1 & N=4).
        vk.reset_dmabuf_d2h_bytes();
        let vram_before_a = vk.allocator().vram_allocated_bytes();
        let plan_tied_dev = rt
            .create_linear_plan(
                &desc_tied,
                dev_tied_full.as_raw_ptr() as *const c_void,
                enc_tied.payload.len(),
                None,
                LSI4_MEM_ALL_HIP_DEVICE,
                0,
            )
            .expect("HipDevice unsplit tied create_linear_plan");
        let dmabuf_d2h_a = vk.dmabuf_d2h_bytes();
        let vram_delta_a = vk
            .allocator()
            .vram_allocated_bytes()
            .saturating_sub(vram_before_a);
        assert!(plan_tied_dev.is_exact_funnel_vulkan());
        assert!(plan_tied_dev.vk_uses_zero_copy_dmabuf_only());
        assert_eq!(rt.d2h_transfer_bytes(), 0, "(a) must perform 0 HIP D2H");
        assert!(
            dmabuf_d2h_a <= tied_plane_b_bytes + 16_384,
            "(a) dmabuf_d2h_bytes={} must exclude Plane-A={} B (Plane-B={} B)",
            dmabuf_d2h_a,
            tied_plane_a_bytes,
            tied_plane_b_bytes
        );
        assert!(
            vram_delta_a < tied_plane_a_bytes,
            "(a) VRAM delta={} must be strictly < Plane-A={}",
            vram_delta_a,
            tied_plane_a_bytes
        );

        let waits_a = vk.host_wait_count();
        rt.exec_linear_plan_with_mem(
            &plan_tied_dev,
            dev_x_n1.as_raw_ptr() as *const c_void,
            dev_y_n1.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .expect("(a) exec_linear_plan_with_mem N=1");
        rt.exec_linear_plan_with_mem(
            &plan_tied_dev,
            dev_x_n4.as_raw_ptr() as *const c_void,
            dev_y_n4.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            4,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .expect("(a) exec_linear_plan_with_mem N=4");
        assert_eq!(
            vk.host_wait_count(),
            waits_a,
            "(a) must perform 0 caller-thread host waits"
        );
        hip.stream_synchronize(stream).unwrap();
        let mut y_dev_n1 = vec![0u16; m];
        let mut y_dev_n4 = vec![0u16; 4 * m];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_dev_n1),
            dev_y_n1.as_raw_ptr(),
            stream,
        )
        .unwrap();
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_dev_n4),
            dev_y_n4.as_raw_ptr(),
            stream,
        )
        .unwrap();
        hip.stream_synchronize(stream).unwrap();
        assert_eq!(y_dev_n1, y_host_n1, "(a) N=1 0-ULP mismatch");
        assert_eq!(y_dev_n4, y_host_n4, "(a) N=4 0-ULP mismatch");

        // (b) Direct exec_lm_head_funnel_desc on unsplit HipDevice payload.
        hip.memset_zero_async(dev_y_n1.as_raw_ptr(), m * 2, stream)
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        vk.reset_dmabuf_d2h_bytes();
        let vram_before_b = vk.allocator().vram_allocated_bytes();
        rt.exec_lm_head_funnel_desc(
            &desc_tied,
            dev_tied_full.as_raw_ptr() as *const c_void,
            enc_tied.payload.len(),
            None,
            dev_x_n1.as_raw_ptr() as *const c_void,
            dev_y_n1.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
            None,
        )
        .expect("(b) exec_lm_head_funnel_desc unsplit HipDevice");
        let dmabuf_d2h_b = vk.dmabuf_d2h_bytes();
        let vram_delta_b = vk
            .allocator()
            .vram_allocated_bytes()
            .saturating_sub(vram_before_b);
        assert_eq!(rt.d2h_transfer_bytes(), 0, "(b) must perform 0 HIP D2H");
        assert!(
            dmabuf_d2h_b <= tied_plane_b_bytes + 16_384,
            "(b) dmabuf_d2h_bytes={} must exclude Plane-A={} B (Plane-B={} B)",
            dmabuf_d2h_b,
            tied_plane_a_bytes,
            tied_plane_b_bytes
        );
        assert!(
            vram_delta_b < tied_plane_a_bytes,
            "(b) VRAM delta={} must be strictly < Plane-A={}",
            vram_delta_b,
            tied_plane_a_bytes
        );
        hip.stream_synchronize(stream).unwrap();
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_dev_n1),
            dev_y_n1.as_raw_ptr(),
            stream,
        )
        .unwrap();
        hip.stream_synchronize(stream).unwrap();
        assert_eq!(y_dev_n1, y_host_n1, "(b) 0-ULP mismatch");

        // (c) Compressed Lsi4EmbedPlan (create_embed_plan + exec_embed_plan_with_mem AND direct
        // exec_embed_desc) on HipDevice with two-plane subfmt 7 + LPB7 embedding table.
        let ids_i32: [i32; 4] = [0, 777, 1337, (m - 1) as i32];
        let (dev_ids, _) =
            HipBuffer::upload_raw(&hip.api_arc(), bytemuck::cast_slice::<i32, u8>(&ids_i32))
                .unwrap();
        let dev_emb_y = hip.alloc_bytes(4 * k * 2).unwrap();
        hip.device_synchronize().unwrap();

        vk.reset_dmabuf_d2h_bytes();
        let vram_before_c = vk.allocator().vram_allocated_bytes();
        let embed_plan = rt
            .create_embed_plan(
                &desc_tied,
                dev_tied_full.as_raw_ptr() as *const c_void,
                enc_tied.payload.len(),
                None,
                LSI4_MEM_ALL_HIP_DEVICE,
            )
            .expect("(c) HipDevice create_embed_plan");
        let dmabuf_d2h_c = vk.dmabuf_d2h_bytes();
        let vram_delta_c = vk
            .allocator()
            .vram_allocated_bytes()
            .saturating_sub(vram_before_c);
        assert!(embed_plan.is_vulkan_embed());
        assert!(embed_plan.vk_uses_zero_copy_dmabuf_only());
        assert_eq!(rt.d2h_transfer_bytes(), 0, "(c) plan must perform 0 HIP D2H");
        assert!(
            dmabuf_d2h_c <= tied_plane_b_bytes + 16_384,
            "(c) plan dmabuf_d2h_bytes={} must exclude Plane-A={} B (Plane-B={} B)",
            dmabuf_d2h_c,
            tied_plane_a_bytes,
            tied_plane_b_bytes
        );
        assert!(
            vram_delta_c < tied_plane_a_bytes,
            "(c) plan VRAM delta={} must be strictly < Plane-A={}",
            vram_delta_c,
            tied_plane_a_bytes
        );

        let waits_c = vk.host_wait_count();
        rt.exec_embed_plan(
            &embed_plan,
            dev_ids.as_raw_ptr() as *const c_void,
            LSI4_DTYPE_I32,
            dev_emb_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            4,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .expect("(c) exec_embed_plan HipDevice");
        assert_eq!(
            vk.host_wait_count(),
            waits_c,
            "(c) plan exec must perform 0 caller-thread host waits"
        );
        hip.stream_synchronize(stream).unwrap();
        let mut emb_out = vec![0u8; 4 * k * 2];
        hip.download_bytes_async(&mut emb_out, dev_emb_y.as_raw_ptr(), stream)
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        for (tok, &tid) in ids_i32.iter().enumerate() {
            let row = tid as usize;
            assert_eq!(
                &emb_out[tok * k * 2..(tok + 1) * k * 2],
                &raw_bytes[row * k * 2..(row + 1) * k * 2],
                "(c) plan embed 0-ULP mismatch tok={}",
                tok
            );
        }

        // Direct exec_embed_desc (exec_embed_desc_with_aux) on HipDevice.
        hip.memset_zero_async(dev_emb_y.as_raw_ptr(), 4 * k * 2, stream)
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        vk.reset_dmabuf_d2h_bytes();
        let vram_before_c2 = vk.allocator().vram_allocated_bytes();
        rt.exec_embed_desc(
            &desc_tied,
            dev_tied_full.as_raw_ptr() as *const c_void,
            enc_tied.payload.len(),
            None,
            dev_ids.as_raw_ptr() as *const c_void,
            LSI4_DTYPE_I32,
            dev_emb_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            4,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .expect("(c) direct exec_embed_desc HipDevice");
        let dmabuf_d2h_c2 = vk.dmabuf_d2h_bytes();
        let vram_delta_c2 = vk
            .allocator()
            .vram_allocated_bytes()
            .saturating_sub(vram_before_c2);
        assert_eq!(
            rt.d2h_transfer_bytes(),
            0,
            "(c) direct exec_embed_desc must perform 0 HIP D2H"
        );
        assert!(
            dmabuf_d2h_c2 <= tied_plane_b_bytes + 16_384,
            "(c) direct dmabuf_d2h_bytes={} must exclude Plane-A={} B",
            dmabuf_d2h_c2,
            tied_plane_a_bytes
        );
        assert!(
            vram_delta_c2 < tied_plane_a_bytes,
            "(c) direct VRAM delta={} must be strictly < Plane-A={}",
            vram_delta_c2,
            tied_plane_a_bytes
        );
        hip.stream_synchronize(stream).unwrap();
        hip.download_bytes_async(&mut emb_out, dev_emb_y.as_raw_ptr(), stream)
            .unwrap();
        hip.stream_synchronize(stream).unwrap();
        for (tok, &tid) in ids_i32.iter().enumerate() {
            let row = tid as usize;
            assert_eq!(
                &emb_out[tok * k * 2..(tok + 1) * k * 2],
                &raw_bytes[row * k * 2..(row + 1) * k * 2],
                "(c) direct embed 0-ULP mismatch tok={}",
                tok
            );
        }

        // (d) Compressed VulkanLinearPlan (BF16 LinearWeight2D) on HipDevice.
        let spec_lin = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: 1,
            disabled_dtypes: DisabledDtypesMask::default(),
            enable_exact_funnel: false,
            ..Default::default()
        };
        let enc_lin = encode_tcas_v3(&spec_lin, &raw_bytes).unwrap();
        let (_, lin_entries) = parse_v3_payload_directory_slice(&enc_lin.payload).unwrap();
        let lin_plane_a_bytes: u64 = lin_entries
            .iter()
            .filter(|e| {
                (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
            })
            .map(|e| e.byte_len_u32 as u64)
            .sum();
        assert!(lin_plane_a_bytes > 256_000);

        let mut desc_lin = TensorRuntimeDesc::default();
        desc_lin.m_rows = m as u32;
        desc_lin.k_cols = k as u32;
        desc_lin.native_dtype = LSI4_DTYPE_BF16;
        desc_lin.role = TensorRole::LinearWeight2D as u8;
        desc_lin.planes_byte_len = enc_lin.payload.len() as u64;
        desc_lin.tensor_scale_s2 = 1.0;
        desc_lin.post_scale_f32 = 1.0;

        let plan_lin_host = rt
            .create_linear_plan(
                &desc_lin,
                enc_lin.payload.as_ptr() as *const c_void,
                enc_lin.payload.len(),
                None,
                LSI4_MEM_ALL_HOST,
                0,
            )
            .expect("(d) host create_linear_plan");
        assert!(plan_lin_host.is_vulkan_linear());
        let mut y_lin_host = vec![0u16; m];
        rt.exec_linear_plan_with_mem(
            &plan_lin_host,
            x_n1_bytes.as_ptr() as *const c_void,
            y_lin_host.as_mut_ptr() as *mut c_void,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HOST,
            std::ptr::null_mut(),
        )
        .expect("(d) host exec_linear_plan_with_mem");

        let (dev_lin_w, _) = HipBuffer::upload_raw(&hip.api_arc(), &enc_lin.payload).unwrap();
        let dev_lin_y = hip.alloc_bytes(m * 2).unwrap();
        hip.device_synchronize().unwrap();

        vk.reset_dmabuf_d2h_bytes();
        let vram_before_d = vk.allocator().vram_allocated_bytes();
        let plan_lin_dev = rt
            .create_linear_plan(
                &desc_lin,
                dev_lin_w.as_raw_ptr() as *const c_void,
                enc_lin.payload.len(),
                None,
                LSI4_MEM_ALL_HIP_DEVICE,
                0,
            )
            .expect("(d) HipDevice create_linear_plan");
        let dmabuf_d2h_d = vk.dmabuf_d2h_bytes();
        let vram_delta_d = vk
            .allocator()
            .vram_allocated_bytes()
            .saturating_sub(vram_before_d);
        assert!(plan_lin_dev.is_vulkan_linear());
        assert!(plan_lin_dev.vk_uses_zero_copy_dmabuf_only());
        assert_eq!(rt.d2h_transfer_bytes(), 0, "(d) must perform 0 HIP D2H");
        assert!(
            dmabuf_d2h_d <= 16_384,
            "(d) dmabuf_d2h_bytes={} must be tiny metadata only (Plane-A={} B)",
            dmabuf_d2h_d,
            lin_plane_a_bytes
        );
        assert!(
            vram_delta_d < lin_plane_a_bytes,
            "(d) VRAM delta={} must be strictly < Plane-A={}",
            vram_delta_d,
            lin_plane_a_bytes
        );

        let waits_d = vk.host_wait_count();
        rt.exec_linear_plan_with_mem(
            &plan_lin_dev,
            dev_x_n1.as_raw_ptr() as *const c_void,
            dev_lin_y.as_raw_ptr(),
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16,
            1,
            LSI4_MEM_ALL_HIP_DEVICE,
            stream,
        )
        .expect("(d) exec_linear_plan_with_mem HipDevice");
        assert_eq!(
            vk.host_wait_count(),
            waits_d,
            "(d) must perform 0 caller-thread host waits"
        );
        hip.stream_synchronize(stream).unwrap();
        let mut y_lin_dev = vec![0u16; m];
        hip.download_bytes_async(
            bytemuck::cast_slice_mut(&mut y_lin_dev),
            dev_lin_y.as_raw_ptr(),
            stream,
        )
        .unwrap();
        hip.stream_synchronize(stream).unwrap();
        assert_eq!(y_lin_dev, y_lin_host, "(d) BF16 linear 0-ULP mismatch");

        eprintln!(
            "Phase V.4 HipDevice Zero-Plane-A-D2H PASS: rt.d2h=0 | (a) tied_funnel d2h={}B/PA={}B/PB={}B vram_delta={}B | (b) desc_funnel d2h={}B | (c) embed_plan d2h={}B direct={}B | (d) bf16_linear d2h={}B/PA={}B vram_delta={}B",
            dmabuf_d2h_a,
            tied_plane_a_bytes,
            tied_plane_b_bytes,
            vram_delta_a,
            dmabuf_d2h_b,
            dmabuf_d2h_c,
            dmabuf_d2h_c2,
            dmabuf_d2h_d,
            lin_plane_a_bytes,
            vram_delta_d
        );

        unsafe {
            if let Some(destroy_fn) = hip.api_arc().stream_destroy {
                let _ = destroy_fn(stream);
            }
        }
    }

    #[test]
    fn test_vulkan_phase_v4_all_7_dtypes_embed_and_funnel_cross_tier_matrix() {
        use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::dtypes::{
            DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32, LSI4_DTYPE_F8_E4M3,
            LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I64, LSI4_DTYPE_I8,
        };
        use crate::common::splitmix64_next;
        use crate::common::gpu_abi_layout::{
            parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
            TensorRole, ENC_SPLIT3_BF16, MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_AUX_OFFSET,
            MC_BUCKET_WORD_ELEM_H64_CFG, MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
            MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT, MC_BUCKET_WORD_VA_OFFSET,
            MC_PLAN_HEADER_WORDS, MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS,
            MC_WORD_PLANES_BYTE_LEN, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
            PLANE_FLAG_SWIZZLED_EV_OD, PLANE_ID_GPU_EXEC_META,
        };

        let configs: &[(Option<VulkanTier>, Option<VulkanStorageProfile>, Option<u32>)] = &[
            (Some(VulkanTier::TierA), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierB), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierB), Some(VulkanStorageProfile::Full), Some(64)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Core13), Some(32)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Core13), Some(64)),
        ];

        // 1. ExactFunnel N=1 and N=8 cross-tier/storage/subgroup 0-ULP parity across BF16/FP16/FP32.
        let m = 1024usize;
        let k = 128usize;
        for &(dt_code, dt_u8) in &[
            (DtypeCode::BF16, LSI4_DTYPE_BF16),
            (DtypeCode::F16, LSI4_DTYPE_F16),
            (DtypeCode::F32, LSI4_DTYPE_F32),
        ] {
            let mut rng = 0xA1B2_C3D4_0000_0000 ^ (dt_u8 as u64);
            let elem_b = if dt_u8 == LSI4_DTYPE_F32 { 4 } else { 2 };
            let raw_bytes: Vec<u8> = match dt_u8 {
                LSI4_DTYPE_F32 => {
                    let mut w = vec![0u32; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 511 { 0u32 } else { ((v >> 2) & 1) as u32 };
                            let e = if r == 511 { 126u32 } else { 122u32 + (((v >> 8) as u32) % 3) };
                            let mt = ((v >> 16) as u32) & 0x7F_FFFF;
                            w[r * k + c] = (s << 31) | (e << 23) | mt;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
                LSI4_DTYPE_F16 => {
                    let mut w = vec![0u16; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 511 { 0u16 } else { ((v >> 2) & 1) as u16 };
                            let e = if r == 511 { 14u16 } else { 10u16 + (((v >> 8) as u16) % 3) };
                            let mt = ((v >> 16) as u16) & 0x3FF;
                            w[r * k + c] = (s << 15) | (e << 10) | mt;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
                _ => {
                    let mut w = vec![0u16; m * k];
                    for r in 0..m {
                        for c in 0..k {
                            let v = splitmix64_next(&mut rng);
                            let s = if r == 511 { 0u16 } else { ((v >> 2) & 1) as u16 };
                            let e = if r == 511 { 126u16 } else { 122u16 + (((v >> 8) as u16) % 3) };
                            let mt = ((v >> 16) as u16) & 0x7F;
                            w[r * k + c] = (s << 15) | (e << 7) | mt;
                        }
                    }
                    bytemuck::cast_slice(&w).to_vec()
                }
            };
            let spec = TcasV3EncodeSpec {
                native_dtype: dt_code,
                role: TensorRole::EmbedOrTiedLmHead,
                accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                m_rows: m as u32,
                k_cols: k as u32,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                enable_exact_funnel: true,
                ..Default::default()
            };
            let enc = encode_tcas_v3(&spec, &raw_bytes).unwrap();
            let (_, entries) = parse_v3_payload_directory_slice(&enc.payload).unwrap();
            let pa_ent = entries
                .iter()
                .find(|e| {
                    (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                        && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                        && (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                })
                .unwrap();
            let pb_ent = entries
                .iter()
                .find(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16)
                .unwrap();
            let b_off = pb_ent.offset_u32 as usize;
            let pa_prefix = &enc.payload[..b_off];
            let pb_slice = v3_plane_slice(&enc.payload, pb_ent).unwrap();
            let shdr =
                parse_swizzled_tile_plane_header(v3_plane_slice(&enc.payload, pa_ent).unwrap())
                    .unwrap();
            let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
            mc_words[MC_WORD_PLANES_BYTE_LEN] = b_off as u32;
            mc_words[MC_WORD_NUM_BUCKETS] = 1;
            mc_words[MC_WORD_NATIVE_DTYPE] = dt_u8 as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
                | ((shdr.scale_fmt as u32) << 8)
                | ((shdr.va_slices as u32) << 16)
                | ((shdr.aux_stride_64 as u32) << 24);
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] = pa_ent.elem_dtype as u32;
            mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
            let me = entries.iter().find(|e| e.tier_id == PLANE_ID_GPU_EXEC_META).unwrap();
            let ms = v3_plane_slice(&enc.payload, me).unwrap();
            let (_, mh, mslice) =
                crate::codec::parse_gpu_exec_meta_slice(me.offset_u32 as usize, ms).unwrap();
            let re_off = mh.row_err_off_u32 as usize;
            let row_err_f32: Vec<f32> = (0..m)
                .map(|r| crate::common::binary_io::read_f32_le(&mslice[re_off..], r))
                .collect();

            for &n_tok in &[1u32, 8u32] {
                let x_bytes: Vec<u8> = match dt_u8 {
                    LSI4_DTYPE_F32 => {
                        let x: Vec<f32> = (0..(n_tok as usize * k))
                            .map(|i| 0.25 + ((i % 23) as f32) * 0.015625)
                            .collect();
                        bytemuck::cast_slice(&x).to_vec()
                    }
                    LSI4_DTYPE_F16 => {
                        let x: Vec<u16> = (0..(n_tok as usize * k))
                            .map(|i| {
                                crate::common::float_formats::f32_to_f16_bits_rne_safe(
                                    0.25 + ((i % 23) as f32) * 0.015625,
                                )
                            })
                            .collect();
                        bytemuck::cast_slice(&x).to_vec()
                    }
                    _ => {
                        let x: Vec<u16> = (0..(n_tok as usize * k))
                            .map(|i| {
                                crate::common::float_formats::f32_to_bf16_bits_rne_nan_safe(
                                    0.25 + ((i % 23) as f32) * 0.015625,
                                )
                            })
                            .collect();
                        bytemuck::cast_slice(&x).to_vec()
                    }
                };

                let mut baseline_y: Option<Vec<u8>> = None;
                for &(tier, storage, sg) in configs {
                    let overrides = VulkanProfileOverrides {
                        force_tier: tier,
                        force_storage: storage,
                        force_subgroup_size: sg,
                        ..Default::default()
                    };
                    let Ok(vk) = VulkanBackend::new_with_overrides(overrides) else {
                        continue;
                    };
                    let d_pa = vk.create_ro_bytes_padded("m_pa", pa_prefix).unwrap();
                    let pb_host = vk.create_mapped_host_buffer(pb_slice).unwrap();
                    let d_mc = vk
                        .create_ro_bytes_padded("m_mc", bytemuck::cast_slice(&mc_words))
                        .unwrap();
                    let d_re = vk
                        .create_ro_bytes_padded("m_re", bytemuck::cast_slice(&row_err_f32))
                        .unwrap();
                    let d_x = vk.create_ro_bytes_padded("m_x", &x_bytes).unwrap();
                    let surv_cap = 256u32;
                    let d_sc = vk.create_rw_zero_buf("m_sc", (n_tok as usize) * m * 4).unwrap();
                    let d_pt = vk.create_rw_zero_buf("m_pt", (n_tok as usize) * 64 * 4).unwrap();
                    let d_ct = vk.create_rw_zero_buf("m_ct", (n_tok as usize) * 4).unwrap();
                    let d_xn = vk.create_rw_zero_buf("m_xn", (n_tok as usize) * 4).unwrap();
                    let d_lb = vk.create_rw_zero_buf("m_lb", (n_tok as usize) * 4).unwrap();
                    let d_si = vk
                        .create_rw_zero_buf("m_si", (n_tok as usize) * (surv_cap as usize) * 4)
                        .unwrap();
                    let d_ns = vk.create_rw_zero_buf("m_ns", (n_tok as usize) * 4).unwrap();
                    let d_y = vk
                        .create_rw_zero_buf("m_y", (n_tok as usize) * m * elem_b)
                        .unwrap();
                    let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    vk.record_exact_funnel_pipeline(
                        &mut g,
                        dt_u8 == LSI4_DTYPE_F32,
                        VulkanBackend::buf_binding(&d_pa),
                        VulkanBackend::mapped_host_binding(&pb_host),
                        VulkanBackend::buf_binding(&d_mc),
                        VulkanBackend::buf_binding(&d_re),
                        VulkanBackend::buf_binding(&d_x),
                        None,
                        None,
                        VulkanBackend::buf_binding(&d_sc),
                        VulkanBackend::buf_binding(&d_pt),
                        VulkanBackend::buf_binding(&d_ct),
                        VulkanBackend::buf_binding(&d_xn),
                        VulkanBackend::buf_binding(&d_lb),
                        VulkanBackend::buf_binding(&d_si),
                        VulkanBackend::buf_binding(&d_ns),
                        VulkanBackend::buf_binding(&d_y),
                        ps_s,
                        ps_e,
                        ps_s,
                        ps_e,
                        0x3F80_0000u32,
                        0x3F80_0000u32,
                        m as u32,
                        n_tok,
                        k as u32,
                        surv_cap,
                        dt_u8,
                        dt_u8,
                        0,
                        dt_u8,
                        0,
                        false,
                        m as u32,
                        pb_slice.len() as u32,
                    )
                    .unwrap();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut got_y = vec![0u8; (n_tok as usize) * m * elem_b];
                    vk.readback_into(&d_y, &mut got_y).unwrap();
                    if let Some(ref base) = baseline_y {
                        assert_eq!(
                            got_y, *base,
                            "0-ULP mismatch across tier={:?} storage={:?} sg={:?} dt={} n={}",
                            tier, storage, sg, dt_u8, n_tok
                        );
                    } else {
                        baseline_y = Some(got_y);
                    }
                }
            }
        }

        // 2. O(1) embed_gather across BF16, FP16, FP32, I8, F8_E4M3, F8_E5M2 (Raw + V3 + LPB7, I32 & I64 IDs).
        let v_rows = 1024usize;
        let emb_k = 128usize;
        let ids_i32: [i32; 4] = [0, 17, 511, 1023];
        let ids_i64: [i64; 4] = [0, 17, 511, 1023];
        for &(tier, storage, sg) in configs {
            let overrides = VulkanProfileOverrides {
                force_tier: tier,
                force_storage: storage,
                force_subgroup_size: sg,
                ..Default::default()
            };
            let Ok(vk) = VulkanBackend::new_with_overrides(overrides) else {
                continue;
            };
            let d_ids32 = vk
                .create_ro_bytes_padded("e_ids32", bytemuck::cast_slice(&ids_i32))
                .unwrap();
            let d_ids64 = vk
                .create_ro_bytes_padded("e_ids64", bytemuck::cast_slice(&ids_i64))
                .unwrap();
            let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);

            for &(raw_dt, out_dt) in &[
                (LSI4_DTYPE_BF16, LSI4_DTYPE_BF16),
                (LSI4_DTYPE_F16, LSI4_DTYPE_F16),
                (LSI4_DTYPE_F32, LSI4_DTYPE_F32),
                (LSI4_DTYPE_I8, LSI4_DTYPE_F32),
                (LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F32),
                (LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_F32),
            ] {
                let mut rng = 0x1122_3344_5566_7788u64 ^ (raw_dt as u64);
                let raw_b: Vec<u8> = match raw_dt {
                    LSI4_DTYPE_F32 => {
                        let w: Vec<u32> = (0..(v_rows * emb_k))
                            .map(|_| {
                                let v = splitmix64_next(&mut rng);
                                (((v >> 2) & 1) as u32) << 31
                                    | (124u32 + (((v >> 8) as u32) & 3)) << 23
                                    | (((v >> 16) as u32) & 0x7F_FFFF)
                            })
                            .collect();
                        bytemuck::cast_slice(&w).to_vec()
                    }
                    LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 => {
                        let w: Vec<u16> = (0..(v_rows * emb_k))
                            .map(|_| {
                                let v = splitmix64_next(&mut rng);
                                if raw_dt == LSI4_DTYPE_BF16 {
                                    ((((v >> 2) & 1) as u16) << 15)
                                        | ((124u16 + (((v >> 8) as u16) & 3)) << 7)
                                        | (((v >> 16) as u16) & 0x7F)
                                } else {
                                    ((((v >> 2) & 1) as u16) << 15)
                                        | ((12u16 + (((v >> 8) as u16) & 3)) << 10)
                                        | (((v >> 16) as u16) & 0x3FF)
                                }
                            })
                            .collect();
                        bytemuck::cast_slice(&w).to_vec()
                    }
                    _ => (0..(v_rows * emb_k))
                        .map(|_| {
                            let v = splitmix64_next(&mut rng);
                            if raw_dt == LSI4_DTYPE_I8 {
                                (((v % 200) as i32) - 100) as u8
                            } else {
                                (((v >> 2) & 1) as u8) << 7
                                    | ((4u8 + (((v >> 8) as u8) & 3)) << 3)
                                    | (((v >> 16) as u8) & 7)
                            }
                        })
                        .collect(),
                };
                let d_w = vk.create_ro_bytes_padded("e_raw_w", &raw_b).unwrap();
                let out_eb = if out_dt == LSI4_DTYPE_F32 { 4 } else { 2 };
                let d_y = vk.create_rw_zero_buf("e_raw_y", 4 * emb_k * out_eb).unwrap();
                let mut g = vk.create_reusable_graph().unwrap();
                let dtp = (raw_dt as u32) | ((out_dt as u32) << 8) | (1u32 << 24);
                g.begin(false).unwrap();
                vk.record_embed_gather_raw(
                    &mut g,
                    VulkanBackend::buf_binding(&d_ids64),
                    VulkanBackend::buf_binding(&d_w),
                    None,
                    None,
                    None,
                    None,
                    VulkanBackend::buf_binding(&d_y),
                    v_rows as u32,
                    emb_k as u32,
                    4,
                    dtp,
                    false,
                    0,
                    0,
                    0,
                    ps_s,
                    ps_e,
                    emb_k as u32,
                )
                .unwrap();
                g.end().unwrap();
                vk.submit_graph_and_wait(&g).unwrap();
                let mut got = vec![0u8; 4 * emb_k * out_eb];
                vk.readback_into(&d_y, &mut got).unwrap();
                for (tok, &tid) in ids_i64.iter().enumerate() {
                    let row = tid as usize;
                    if raw_dt == out_dt {
                        let exp = &raw_b[row * emb_k * out_eb..(row + 1) * emb_k * out_eb];
                        let act = &got[tok * emb_k * out_eb..(tok + 1) * emb_k * out_eb];
                        assert_eq!(act, exp, "embed_gather_raw mismatch dt={} tok={}", raw_dt, tok);
                    } else {
                        let got_f32: &[f32] =
                            bytemuck::cast_slice(&got[tok * emb_k * 4..(tok + 1) * emb_k * 4]);
                        for c in 0..emb_k {
                            let b = raw_b[row * emb_k + c];
                            let exp_f = match raw_dt {
                                LSI4_DTYPE_I8 => (b as i8) as f32,
                                LSI4_DTYPE_F8_E4M3 => {
                                    crate::common::float_formats::f8e4m3_to_f32(b)
                                }
                                _ => crate::common::float_formats::f8e5m2_to_f32(b),
                            };
                            assert_eq!(
                                got_f32[c].to_bits(),
                                exp_f.to_bits(),
                                "embed_gather_raw scalar mismatch dt={} tok={} c={}",
                                raw_dt,
                                tok,
                                c
                            );
                        }
                    }
                }

                // Also verify compressed V3 + LPB7 embed_gather_v3 on BF16 (I32 IDs) with 0-ULP exactness!
                if raw_dt == LSI4_DTYPE_BF16 {
                    let spec = TcasV3EncodeSpec {
                        native_dtype: DtypeCode::BF16,
                        role: TensorRole::EmbedOrTiedLmHead,
                        accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                        m_rows: v_rows as u32,
                        k_cols: emb_k as u32,
                        num_experts: 1,
                        disabled_dtypes: DisabledDtypesMask::default(),
                        enable_exact_funnel: true,
                        ..Default::default()
                    };
                    let enc = encode_tcas_v3(&spec, &raw_b).unwrap();
                    let (_, entries) = parse_v3_payload_directory_slice(&enc.payload).unwrap();
                    let pa_ent = entries
                        .iter()
                        .find(|e| {
                            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                                && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                                && (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0
                        })
                        .unwrap();
                    let pb_ent = entries
                        .iter()
                        .find(|e| {
                            (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && e.encoding == ENC_SPLIT3_BF16
                        })
                        .unwrap();
                    let pb_slice = v3_plane_slice(&enc.payload, pb_ent).unwrap();
                    let shdr = parse_swizzled_tile_plane_header(
                        v3_plane_slice(&enc.payload, pa_ent).unwrap(),
                    )
                    .unwrap();
                    let mut mc_words = vec![0u32; MC_PLAN_HEADER_WORDS + MC_BUCKET_STRIDE_WORDS];
                    mc_words[MC_WORD_PLANES_BYTE_LEN] = enc.payload.len() as u32;
                    mc_words[MC_WORD_NUM_BUCKETS] = 1;
                    mc_words[MC_WORD_NATIVE_DTYPE] = LSI4_DTYPE_BF16 as u32;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_PLANE_OFFSET] = pa_ent.offset_u32;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_VA_OFFSET] = shdr.va_offset;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SCALE_OFFSET] = shdr.scale_offset;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_AUX_OFFSET] = shdr.aux_offset;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_SUBFMT_CFG] = (shdr.subfmt as u32)
                        | ((shdr.scale_fmt as u32) << 8)
                        | ((shdr.va_slices as u32) << 16)
                        | ((shdr.aux_stride_64 as u32) << 24);
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_ELEM_H64_CFG] =
                        pa_ent.elem_dtype as u32;
                    mc_words[MC_PLAN_HEADER_WORDS + MC_BUCKET_WORD_TILE_COUNT] = shdr.tile_count;
                    let d_p = vk.create_ro_bytes_padded("e_v3_p", &enc.payload).unwrap();
                    let d_mc = vk
                        .create_ro_bytes_padded("e_v3_mc", bytemuck::cast_slice(&mc_words))
                        .unwrap();
                    let pb_host = vk.create_mapped_host_buffer(pb_slice).unwrap();
                    let d_y3 = vk.create_rw_zero_buf("e_v3_y", 4 * emb_k * 2).unwrap();
                    let dtp3 = (LSI4_DTYPE_BF16 as u32) | ((LSI4_DTYPE_BF16 as u32) << 8);
                    g.begin(false).unwrap();
                    vk.record_embed_gather_v3(
                        &mut g,
                        VulkanBackend::buf_binding(&d_ids32),
                        VulkanBackend::buf_binding(&d_p),
                        VulkanBackend::buf_binding(&d_mc),
                        None,
                        Some(VulkanBackend::mapped_host_binding(&pb_host)),
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        None,
                        VulkanBackend::buf_binding(&d_y3),
                        v_rows as u32,
                        emb_k as u32,
                        4,
                        dtp3,
                        false,
                        0,
                        0,
                        0,
                        ps_s,
                        ps_e,
                        emb_k as u32,
                        0,
                        0,
                        pb_slice.len() as u32,
                    )
                    .unwrap();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut got3 = vec![0u8; 4 * emb_k * 2];
                    vk.readback_into(&d_y3, &mut got3).unwrap();
                    for (tok, &tid) in ids_i32.iter().enumerate() {
                        let row = tid as usize;
                        let exp = &raw_b[row * emb_k * 2..(row + 1) * emb_k * 2];
                        let act = &got3[tok * emb_k * 2..(tok + 1) * emb_k * 2];
                        assert_eq!(
                            act, exp,
                            "embed_gather_v3 LPB7 mismatch tier={:?} storage={:?} sg={:?} tok={}",
                            tier, storage, sg, tok
                        );
                    }
                }
            }
        }
        let _ = LSI4_DTYPE_I32;
        let _ = LSI4_DTYPE_I64;
    }

    #[test]
    fn test_vulkan_phase_v4_cold_l3_lm_head_gate() {
        let Ok(vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.4 Cold-L3 lm_head gate: no Vulkan device");
            return;
        };
        let report =
            crate::verification::backend_bench_runner::run_vulkan_cold_l3_lm_head_gate(&vk)
                .expect("run_vulkan_cold_l3_lm_head_gate");
        eprintln!(
            "=== Vulkan Phase V.4 Cold-L3 lm_head Gate ({}) | warmup={:.1}ms | ring>={}MiB | windows={} ===",
            report.device_summary,
            report.warmup_ms,
            report.eviction_ring_min_bytes / (1024 * 1024),
            report.paired_windows
        );
        eprintln!(
            "{:>2} | {:<32} | {:>10} | {:>10} | {:>6} | {:>8} | {:>8} | {:>6} | {:>6} | {:>6} | {}",
            "#", "Shape", "BitLockB", "NativeB", "Save%", "BL_us", "Nat_us", "Spdup", "Surv", "Top1", "Pass"
        );
        for r in &report.rows {
            eprintln!(
                "{:>2} | {:<32} | {:>10} | {:>10} | {:>5.1}% | {:>8.1} | {:>8.1} | {:>5.2}x | {:>6} | {:>6} | {}",
                r.index,
                r.family,
                r.stored_bytes,
                r.native_bytes,
                r.bytes_saving_pct,
                r.bitlock_us,
                r.native_us,
                r.speedup,
                r.survivors,
                r.top1_bitlock,
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        assert!(
            report.all_passed,
            "Phase V.4 Cold-L3 lm_head gate failed! See table above."
        );
    }

    // ========================================================================
    // Phase V.5 Tests: 4-Launch Grouped 2D/3D MoE & Zero-Unpack Conv1d/2d/3d
    // ========================================================================

    #[test]
    fn test_vulkan_phase_v5_moe_all_dtypes_2d_3d_cross_tier_matrix() {
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::splitmix64_next;
        use crate::common::dtypes::{
            dtype_byte_len, DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32,
            LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_I8, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U4_PACKED,
        };
        use crate::common::gpu_abi_layout::{
            Lsi4AuxTensors, Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc, DESC_FLAG_HAS_QZEROS,
            DESC_FLAG_HAS_SCALE, DESC_FLAG_IS_PASSTHROUGH, DESC_FLAG_STRICT, LSI4_BACKEND_CPU,
            LSI4_BACKEND_VULKAN, LSI4_MEM_ALL_HOST, LSI4_SCALE_GROUP_WISE, LSI4_SCALE_PER_BLK16,
            LSI4_SCALE_PER_ROW,
        };
        use crate::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime};

        let mut rt_vk_opts = Lsi4RuntimeOpts::default();
        rt_vk_opts.backend_pref = LSI4_BACKEND_VULKAN;
        rt_vk_opts.flags = 1;
        let Ok(rt_vk) = Lsi4Runtime::new(Some(&rt_vk_opts)) else {
            eprintln!("SKIP Phase V.5 MoE matrix: no Vulkan runtime");
            return;
        };
        let mut rt_cpu_opts = Lsi4RuntimeOpts::default();
        rt_cpu_opts.backend_pref = LSI4_BACKEND_CPU;
        rt_cpu_opts.flags = 0;
        let rt_cpu = Lsi4Runtime::new(Some(&rt_cpu_opts)).expect("Lsi4Runtime(CPU)");

        let enc_v3_with_flags =
            |raw: &[u8], rows: usize, cols: usize, dc: DtypeCode, companion_flags: u16| -> (Vec<u8>, u16) {
                let spec = TcasV3EncodeSpec {
                    native_dtype: dc,
                    role: TensorRole::LinearWeight2D,
                    accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                    m_rows: rows as u32,
                    k_cols: cols as u32,
                    num_experts: 1,
                    disabled_dtypes: DisabledDtypesMask::default(),
                    bitwise_strict: dc == DtypeCode::F32,
                    companion_flags,
                    ..Default::default()
                };
                let enc = encode_tcas_v3(&spec, raw).expect("encode_tcas_v3");
                (enc.payload, enc.desc.flags)
            };
        let enc_v3 = |raw: &[u8], rows: usize, cols: usize, dc: DtypeCode| -> Vec<u8> {
            enc_v3_with_flags(raw, rows, cols, dc, 0).0
        };

        let make_desc = |m: usize, k: usize, num_e: usize, dt: u8, role: u8| TensorRuntimeDesc {
            m_rows: m as u32,
            k_cols: k as u32,
            num_experts: num_e as u32,
            native_dtype: dt,
            role,
            tier_mask: 0xFF,
            flags: if dt == LSI4_DTYPE_F32 { DESC_FLAG_STRICT } else { 0 },
            tensor_scale_s2: 1.0,
            post_scale_f32: 1.0,
            input_scale_f32: 1.0,
            ..Default::default()
        };

        let make_f32_bf16 = |n: usize, seed: u64| -> Vec<u16> {
            let mut rng = seed;
            (0..n)
                .map(|_| {
                    let v = splitmix64_next(&mut rng);
                    let s = ((v >> 2) & 1) as u16;
                    let e = 123u16 + (((v >> 8) as u16) % 3);
                    let m = ((v >> 16) as u16) & 0x7F;
                    (s << 15) | (e << 7) | m
                })
                .collect()
        };
        let make_f16 = |n: usize, seed: u64| -> Vec<u16> {
            let mut rng = seed;
            (0..n)
                .map(|_| {
                    let v = splitmix64_next(&mut rng);
                    let s = ((v >> 2) & 1) as u16;
                    let e = 12u16 + (((v >> 8) as u16) % 3);
                    let m = ((v >> 16) as u16) & 0x3FF;
                    (s << 15) | (e << 10) | m
                })
                .collect()
        };
        let make_f32 = |n: usize, seed: u64| -> Vec<f32> {
            let mut rng = seed;
            (0..n)
                .map(|_| {
                    let v = splitmix64_next(&mut rng);
                    let bits = ((((v >> 2) & 1) as u32) << 31)
                        | ((124u32 + (((v >> 8) as u32) & 3)) << 23)
                        | (((v >> 16) as u32) & 0x7F_FFFF);
                    f32::from_bits(bits)
                })
                .collect()
        };

        let u16_float_ulp = |a: u16, b: u16| -> u32 {
            let to_ord = |x: u16| -> i32 {
                if (x & 0x8000) != 0 {
                    -((x & 0x7FFF) as i32)
                } else {
                    (x & 0x7FFF) as i32
                }
            };
            to_ord(a).abs_diff(to_ord(b))
        };

        // --------------------------------------------------------------------
        // Part A: All 7 dtypes end-to-end on Lsi4Runtime(Vulkan) vs Lsi4Runtime(CPU):
        //   - Fused 3D gate_up_proj (`unique_plane_uploads == 2`, 0 duplicate VRAM!)
        //   - Separate stacked 3D
        //   - 2D per-expert triplets & shared_expert (E=1, top_k=1, weights=None)
        //   - Both N=1 dot and N=6 batched
        // --------------------------------------------------------------------
        let num_e = 4usize;
        let inter = 32usize;
        let hidden = 64usize;
        let top_k = 2usize;

        for &n_tok in &[1u32, 6u32] {
            let eids: Vec<i32> = (0..(n_tok as usize * top_k))
                .map(|i| ((i * 3 + 1) % num_e) as i32)
                .collect();
            let ews: Vec<f32> = (0..(n_tok as usize * top_k))
                .map(|i| if (i & 1) == 0 { 0.625f32 } else { 0.375f32 })
                .collect();

            // 1. BF16 Fused 3D gate_up_proj + 2D per-expert + shared_expert
            {
                let gu_raw = make_f32_bf16(num_e * 2 * inter * hidden, 0x1001);
                let dn_raw = make_f32_bf16(num_e * hidden * inter, 0x1002);
                let gu_raw_b: &[u8] = bytemuck::cast_slice(&gu_raw);
                let dn_raw_b: &[u8] = bytemuck::cast_slice(&dn_raw);
                let gu_pl = enc_v3(gu_raw_b, num_e * 2 * inter, hidden, DtypeCode::BF16);
                let dn_pl = enc_v3(dn_raw_b, num_e * hidden, inter, DtypeCode::BF16);
                let x_bf16 = make_f32_bf16((n_tok as usize) * hidden, 0x1003);
                let gu_desc = make_desc(2 * inter, hidden, num_e, LSI4_DTYPE_BF16, TensorRole::MoeExpert3D as u8);
                let dn_desc = make_desc(hidden, inter, num_e, LSI4_DTYPE_BF16, TensorRole::MoeExpert3D as u8);
                let mut gu_pt_desc = gu_desc;
                gu_pt_desc.flags |= DESC_FLAG_IS_PASSTHROUGH;
                gu_pt_desc.planes_byte_len = gu_raw_b.len() as u64;
                let mut dn_pt_desc = dn_desc;
                dn_pt_desc.flags |= DESC_FLAG_IS_PASSTHROUGH;
                dn_pt_desc.planes_byte_len = dn_raw_b.len() as u64;
                let gu_inp = Lsi4MoeProjInput {
                    desc: &gu_desc,
                    planes_ptr: gu_pl.as_ptr() as *const c_void,
                    planes_len: gu_pl.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let dn_inp = Lsi4MoeProjInput {
                    desc: &dn_desc,
                    planes_ptr: dn_pl.as_ptr() as *const c_void,
                    planes_len: dn_pl.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let gu_pt_inp = Lsi4MoeProjInput {
                    desc: &gu_pt_desc,
                    planes_ptr: gu_raw_b.as_ptr() as *const c_void,
                    planes_len: gu_raw_b.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let dn_pt_inp = Lsi4MoeProjInput {
                    desc: &dn_pt_desc,
                    planes_ptr: dn_raw_b.as_ptr() as *const c_void,
                    planes_len: dn_raw_b.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let vk_plan = rt_vk
                    .create_moe_experts_plan_stacked(gu_inp, gu_inp, dn_inp)
                    .expect("Vulkan fused 3D BF16 MoE plan");
                assert!(vk_plan.has_vulkan_plan());
                assert_eq!(
                    vk_plan.vulkan_unique_plane_uploads(),
                    2,
                    "fused 3D gate_up_proj must upload only 2 unique weight buffers (0 duplicate VRAM!)"
                );
                let vk_pt_plan = rt_vk
                    .create_moe_experts_plan_stacked(gu_pt_inp, gu_pt_inp, dn_pt_inp)
                    .expect("Vulkan fused 3D BF16 Passthrough MoE plan");
                let cpu_plan = rt_cpu
                    .create_moe_experts_plan_stacked(gu_inp, gu_inp, dn_inp)
                    .unwrap();

                let mut y_vk = vec![0u16; (n_tok as usize) * hidden];
                let mut y_vk_pt = vec![0u16; (n_tok as usize) * hidden];
                let mut y_cpu = vec![0u16; (n_tok as usize) * hidden];
                rt_vk
                    .exec_moe_experts_plan(
                        &vk_plan,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_vk.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                rt_vk
                    .exec_moe_experts_plan(
                        &vk_pt_plan,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_vk_pt.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                rt_cpu
                    .exec_moe_experts_plan(
                        &cpu_plan,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_cpu.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                assert_eq!(y_vk, y_vk_pt, "BF16 fused 3D MoE compressed vs native Passthrough 0-ULP mismatch n={}", n_tok);
                if n_tok == 1 {
                    assert_eq!(y_vk, y_cpu, "BF16 fused 3D MoE 0-ULP mismatch n=1");
                } else {
                    for i in 0..y_vk.len() {
                        let ulp = u16_float_ulp(y_vk[i], y_cpu[i]);
                        assert!(ulp <= 1, "BF16 fused 3D MoE ULP mismatch at {} n={}: vk={:#x} cpu={:#x} ulp={}", i, n_tok, y_vk[i], y_cpu[i], ulp);
                    }
                }

                // Shared expert (E=1, top_k=1, expert_weights = NULL) & 2D per-expert triplets
                let mut g_payloads = Vec::new();
                let mut u_payloads = Vec::new();
                let mut d_payloads = Vec::new();
                let g2_desc = make_desc(inter, hidden, 1, LSI4_DTYPE_BF16, TensorRole::LinearWeight2D as u8);
                let u2_desc = make_desc(inter, hidden, 1, LSI4_DTYPE_BF16, TensorRole::LinearWeight2D as u8);
                let d2_desc = make_desc(hidden, inter, 1, LSI4_DTYPE_BF16, TensorRole::LinearWeight2D as u8);
                for eid in 0..num_e {
                    let gr = make_f32_bf16(inter * hidden, 0x2000 + eid as u64);
                    let ur = make_f32_bf16(inter * hidden, 0x2100 + eid as u64);
                    let dr = make_f32_bf16(hidden * inter, 0x2200 + eid as u64);
                    g_payloads.push(enc_v3(bytemuck::cast_slice(&gr), inter, hidden, DtypeCode::BF16));
                    u_payloads.push(enc_v3(bytemuck::cast_slice(&ur), inter, hidden, DtypeCode::BF16));
                    d_payloads.push(enc_v3(bytemuck::cast_slice(&dr), hidden, inter, DtypeCode::BF16));
                }
                let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = (0..num_e)
                    .map(|eid| Lsi4MoeExpertTriplet {
                        gate: Lsi4MoeProjInput {
                            desc: &g2_desc,
                            planes_ptr: g_payloads[eid].as_ptr() as *const c_void,
                            planes_len: g_payloads[eid].len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HOST,
                        },
                        up: Lsi4MoeProjInput {
                            desc: &u2_desc,
                            planes_ptr: u_payloads[eid].as_ptr() as *const c_void,
                            planes_len: u_payloads[eid].len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HOST,
                        },
                        down: Lsi4MoeProjInput {
                            desc: &d2_desc,
                            planes_ptr: d_payloads[eid].as_ptr() as *const c_void,
                            planes_len: d_payloads[eid].len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HOST,
                        },
                    })
                    .collect();
                let vk_2d = rt_vk.create_moe_experts_plan_per_expert(&triplets).unwrap();
                let cpu_2d = rt_cpu.create_moe_experts_plan_per_expert(&triplets).unwrap();
                let mut y_vk2 = vec![0u16; (n_tok as usize) * hidden];
                let mut y_cpu2 = vec![0u16; (n_tok as usize) * hidden];
                rt_vk
                    .exec_moe_experts_plan(
                        &vk_2d,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_vk2.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                rt_cpu
                    .exec_moe_experts_plan(
                        &cpu_2d,
                        x_bf16.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ews.as_ptr() as *const c_void,
                        y_cpu2.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k as u32,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                assert_eq!(y_vk2, y_cpu2, "BF16 2D per-expert MoE 0-ULP mismatch n={}", n_tok);

                // shared_expert (1 expert, top_k=1, null weights)
                let sh_eids = vec![0i32; n_tok as usize];
                let vk_sh = rt_vk.create_moe_experts_plan_per_expert(&triplets[..1]).unwrap();
                let cpu_sh = rt_cpu.create_moe_experts_plan_per_expert(&triplets[..1]).unwrap();
                let mut y_vk_sh = vec![0u16; (n_tok as usize) * hidden];
                let mut y_cpu_sh = vec![0u16; (n_tok as usize) * hidden];
                rt_vk
                    .exec_moe_experts_plan(
                        &vk_sh,
                        x_bf16.as_ptr() as *const c_void,
                        sh_eids.as_ptr() as *const c_void,
                        std::ptr::null(),
                        y_vk_sh.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        1,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                rt_cpu
                    .exec_moe_experts_plan(
                        &cpu_sh,
                        x_bf16.as_ptr() as *const c_void,
                        sh_eids.as_ptr() as *const c_void,
                        std::ptr::null(),
                        y_cpu_sh.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        1,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                assert_eq!(y_vk_sh, y_cpu_sh, "BF16 shared_expert MoE 0-ULP mismatch n={}", n_tok);
            }

            // 2. FP16 Separate stacked 3D MoE
            {
                let g_raw = make_f16(num_e * inter * hidden, 0x3001);
                let u_raw = make_f16(num_e * inter * hidden, 0x3002);
                let d_raw = make_f16(num_e * hidden * inter, 0x3003);
                let g_raw_b: &[u8] = bytemuck::cast_slice(&g_raw);
                let u_raw_b: &[u8] = bytemuck::cast_slice(&u_raw);
                let d_raw_b: &[u8] = bytemuck::cast_slice(&d_raw);
                let g_pl = enc_v3(g_raw_b, num_e * inter, hidden, DtypeCode::F16);
                let u_pl = enc_v3(u_raw_b, num_e * inter, hidden, DtypeCode::F16);
                let d_pl = enc_v3(d_raw_b, num_e * hidden, inter, DtypeCode::F16);
                let x_f16 = make_f16((n_tok as usize) * hidden, 0x3004);
                let gd = make_desc(inter, hidden, num_e, LSI4_DTYPE_F16, TensorRole::MoeExpert3D as u8);
                let ud = make_desc(inter, hidden, num_e, LSI4_DTYPE_F16, TensorRole::MoeExpert3D as u8);
                let dd = make_desc(hidden, inter, num_e, LSI4_DTYPE_F16, TensorRole::MoeExpert3D as u8);
                let mut gd_pt = gd;
                gd_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                gd_pt.planes_byte_len = g_raw_b.len() as u64;
                let mut ud_pt = ud;
                ud_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                ud_pt.planes_byte_len = u_raw_b.len() as u64;
                let mut dd_pt = dd;
                dd_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                dd_pt.planes_byte_len = d_raw_b.len() as u64;
                let gi = Lsi4MoeProjInput { desc: &gd, planes_ptr: g_pl.as_ptr() as *const c_void, planes_len: g_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let ui = Lsi4MoeProjInput { desc: &ud, planes_ptr: u_pl.as_ptr() as *const c_void, planes_len: u_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let di = Lsi4MoeProjInput { desc: &dd, planes_ptr: d_pl.as_ptr() as *const c_void, planes_len: d_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let gi_pt = Lsi4MoeProjInput { desc: &gd_pt, planes_ptr: g_raw_b.as_ptr() as *const c_void, planes_len: g_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let ui_pt = Lsi4MoeProjInput { desc: &ud_pt, planes_ptr: u_raw_b.as_ptr() as *const c_void, planes_len: u_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let di_pt = Lsi4MoeProjInput { desc: &dd_pt, planes_ptr: d_raw_b.as_ptr() as *const c_void, planes_len: d_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let vk_p = rt_vk.create_moe_experts_plan_stacked(gi, ui, di).unwrap();
                let vk_pt_p = rt_vk.create_moe_experts_plan_stacked(gi_pt, ui_pt, di_pt).unwrap();
                let cpu_p = rt_cpu.create_moe_experts_plan_stacked(gi, ui, di).unwrap();
                let mut y_vk = vec![0u16; (n_tok as usize) * hidden];
                let mut y_vk_pt = vec![0u16; (n_tok as usize) * hidden];
                let mut y_cpu = vec![0u16; (n_tok as usize) * hidden];
                rt_vk.exec_moe_experts_plan(&vk_p, x_f16.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_vk.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F16, LSI4_DTYPE_F16, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_vk.exec_moe_experts_plan(&vk_pt_p, x_f16.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_vk_pt.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F16, LSI4_DTYPE_F16, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_cpu.exec_moe_experts_plan(&cpu_p, x_f16.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_cpu.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F16, LSI4_DTYPE_F16, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                assert_eq!(y_vk, y_vk_pt, "FP16 stacked 3D MoE compressed vs native Passthrough 0-ULP mismatch n={}", n_tok);
                if n_tok == 1 {
                    assert_eq!(y_vk, y_cpu, "FP16 stacked 3D MoE 0-ULP mismatch n=1");
                } else {
                    for i in 0..y_vk.len() {
                        let ulp = u16_float_ulp(y_vk[i], y_cpu[i]);
                        assert!(ulp <= 1, "FP16 stacked 3D MoE ULP mismatch at {} n={}: vk={:#x} cpu={:#x} ulp={}", i, n_tok, y_vk[i], y_cpu[i], ulp);
                    }
                }
            }

            // 3. FP32 Isolated StickySuperAccI128 Stacked 3D MoE
            {
                let g_raw = make_f32(num_e * inter * hidden, 0x4001);
                let u_raw = make_f32(num_e * inter * hidden, 0x4002);
                let d_raw = make_f32(num_e * hidden * inter, 0x4003);
                let g_pl = enc_v3(bytemuck::cast_slice(&g_raw), num_e * inter, hidden, DtypeCode::F32);
                let u_pl = enc_v3(bytemuck::cast_slice(&u_raw), num_e * inter, hidden, DtypeCode::F32);
                let d_pl = enc_v3(bytemuck::cast_slice(&d_raw), num_e * hidden, inter, DtypeCode::F32);
                let x_f32 = make_f32((n_tok as usize) * hidden, 0x4004);
                let gd = make_desc(inter, hidden, num_e, LSI4_DTYPE_F32, TensorRole::MoeExpert3D as u8);
                let ud = make_desc(inter, hidden, num_e, LSI4_DTYPE_F32, TensorRole::MoeExpert3D as u8);
                let dd = make_desc(hidden, inter, num_e, LSI4_DTYPE_F32, TensorRole::MoeExpert3D as u8);
                let gi = Lsi4MoeProjInput { desc: &gd, planes_ptr: g_pl.as_ptr() as *const c_void, planes_len: g_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let ui = Lsi4MoeProjInput { desc: &ud, planes_ptr: u_pl.as_ptr() as *const c_void, planes_len: u_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let di = Lsi4MoeProjInput { desc: &dd, planes_ptr: d_pl.as_ptr() as *const c_void, planes_len: d_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                // 3a. FP32 Grouped MoE (no SwiGLU transcendental) -> strict 0-ULP StickySuperAccI128 exactness!
                {
                    let vk_gp32 = rt_vk
                        .create_moe_grouped_plan(&gd, g_pl.as_ptr() as *const c_void, g_pl.len(), None, LSI4_MEM_ALL_HOST)
                        .unwrap();
                    let cpu_gp32 = rt_cpu
                        .create_moe_grouped_plan(&gd, g_pl.as_ptr() as *const c_void, g_pl.len(), None, LSI4_MEM_ALL_HOST)
                        .unwrap();
                    let mut yg_vk = vec![0f32; (n_tok as usize) * inter];
                    let mut yg_cpu = vec![0f32; (n_tok as usize) * inter];
                    rt_vk.exec_moe_grouped_plan(&vk_gp32, x_f32.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, yg_vk.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                    rt_cpu.exec_moe_grouped_plan(&cpu_gp32, x_f32.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, yg_cpu.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                    for i in 0..yg_vk.len() {
                        assert_eq!(yg_vk[i].to_bits(), yg_cpu[i].to_bits(), "FP32 grouped MoE 0-ULP mismatch at {} n={}", i, n_tok);
                    }
                }
                // 3b. Exact FP32 StickySuperAccI128 SwiGLU single-rounding witness (`gate >= 24.0` ->
                //     silu(g) == g identically without transcendental expf divergence; top_k=1, ew=1.0
                //     so rt_cpu matches Vulkan's single-rounding StickySuperAccI128 -> FP32 at 0-ULP!).
                {
                    let mut rng_w = 0x4101u64;
                    let g_pos: Vec<f32> = (0..(num_e * inter * hidden))
                        .map(|_| {
                            let v = splitmix64_next(&mut rng_w);
                            f32::from_bits((126u32 << 23) | ((v as u32) & 0x7F_FFFF)) // [0.5, 1.0)
                        })
                        .collect();
                    let x_pos: Vec<f32> = (0..((n_tok as usize) * hidden))
                        .map(|_| {
                            let v = splitmix64_next(&mut rng_w);
                            f32::from_bits((127u32 << 23) | ((v as u32) & 0x7F_FFFF)) // [1.0, 2.0) -> gate >= 32.0 >= 24.0
                        })
                        .collect();
                    let eids_w: Vec<i32> = (0..(n_tok as usize)).map(|t| ((t * 3 + 1) % num_e) as i32).collect();
                    let ews_w: Vec<f32> = vec![1.0f32; n_tok as usize];
                    let g_pos_pl = enc_v3(bytemuck::cast_slice(&g_pos), num_e * inter, hidden, DtypeCode::F32);
                    let gi_pos = Lsi4MoeProjInput { desc: &gd, planes_ptr: g_pos_pl.as_ptr() as *const c_void, planes_len: g_pos_pl.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                    let vk_pw = rt_vk.create_moe_experts_plan_stacked(gi_pos, ui, di).unwrap();
                    let cpu_pw = rt_cpu.create_moe_experts_plan_stacked(gi_pos, ui, di).unwrap();
                    let mut yw_vk = vec![0f32; (n_tok as usize) * hidden];
                    let mut yw_cpu = vec![0f32; (n_tok as usize) * hidden];
                    rt_vk.exec_moe_experts_plan(&vk_pw, x_pos.as_ptr() as *const c_void, eids_w.as_ptr() as *const c_void, ews_w.as_ptr() as *const c_void, yw_vk.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                    rt_cpu.exec_moe_experts_plan(&cpu_pw, x_pos.as_ptr() as *const c_void, eids_w.as_ptr() as *const c_void, ews_w.as_ptr() as *const c_void, yw_cpu.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                    for i in 0..yw_vk.len() {
                        assert_eq!(
                            yw_vk[i].to_bits(),
                            yw_cpu[i].to_bits(),
                            "FP32 StickySuperAccI128 SwiGLU witness (gate>=24) 0-ULP mismatch at {} n={}",
                            i, n_tok
                        );
                    }
                }
                // 3c. Random sub-18 FP32 SwiGLU: strict 0-ULP subfmt-24 vs native Passthrough FP32 on rt_vk,
                //     and <= 4 ULPs vs CPU glibc FP64-backed (-g).exp()+fdiv (0-ULP across all 7 Vulkan tiers in Part B).
                let g_raw_b: &[u8] = bytemuck::cast_slice(&g_raw);
                let u_raw_b: &[u8] = bytemuck::cast_slice(&u_raw);
                let d_raw_b: &[u8] = bytemuck::cast_slice(&d_raw);
                let mut gd_pt = gd;
                gd_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                gd_pt.planes_byte_len = g_raw_b.len() as u64;
                let mut ud_pt = ud;
                ud_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                ud_pt.planes_byte_len = u_raw_b.len() as u64;
                let mut dd_pt = dd;
                dd_pt.flags |= DESC_FLAG_IS_PASSTHROUGH;
                dd_pt.planes_byte_len = d_raw_b.len() as u64;
                let gi_pt = Lsi4MoeProjInput { desc: &gd_pt, planes_ptr: g_raw_b.as_ptr() as *const c_void, planes_len: g_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let ui_pt = Lsi4MoeProjInput { desc: &ud_pt, planes_ptr: u_raw_b.as_ptr() as *const c_void, planes_len: u_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let di_pt = Lsi4MoeProjInput { desc: &dd_pt, planes_ptr: d_raw_b.as_ptr() as *const c_void, planes_len: d_raw_b.len(), aux: None, mem_flags: LSI4_MEM_ALL_HOST };
                let vk_p = rt_vk.create_moe_experts_plan_stacked(gi, ui, di).unwrap();
                let vk_pt_p = rt_vk.create_moe_experts_plan_stacked(gi_pt, ui_pt, di_pt).unwrap();
                let cpu_p = rt_cpu.create_moe_experts_plan_stacked(gi, ui, di).unwrap();
                let mut y_vk = vec![0f32; (n_tok as usize) * hidden];
                let mut y_vk_pt = vec![0f32; (n_tok as usize) * hidden];
                let mut y_cpu = vec![0f32; (n_tok as usize) * hidden];
                rt_vk.exec_moe_experts_plan(&vk_p, x_f32.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_vk.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_vk.exec_moe_experts_plan(&vk_pt_p, x_f32.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_vk_pt.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_cpu.exec_moe_experts_plan(&cpu_p, x_f32.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_cpu.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                for i in 0..y_vk.len() {
                    assert_eq!(
                        y_vk[i].to_bits(),
                        y_vk_pt[i].to_bits(),
                        "FP32 SwiGLU MoE compressed subfmt-24 vs native Passthrough 0-ULP mismatch at {} n={}",
                        i, n_tok
                    );
                    let abs_err = (y_vk[i] - y_cpu[i]).abs();
                    let tol = 1e-5f32.max(y_cpu[i].abs() * 1e-5f32);
                    assert!(
                        abs_err <= tol,
                        "FP32 SwiGLU MoE CPU-f64 ref mismatch at {} n={}: vk={:?} ({:#x}) cpu={:?} ({:#x}) abs_err={:.3e} tol={:.3e}",
                        i, n_tok, y_vk[i], y_vk[i].to_bits(), y_cpu[i], y_cpu[i].to_bits(), abs_err, tol
                    );
                }
            }

            // 4–7. Pre-quantized dtypes: swizzled V3LT INT8 ([-7,7] subfmt 2), FP8 E4M3 (subfmt 25),
            //      2:4 sparse GPTQ INT4 (companion-flagged Passthrough AND swizzled subfmt 1 V3LT),
            //      2:4 sparse NVFP4 (subfmt 1), PLUS Passthrough INT8 ([-60,59] with
            //      companion_flags = DESC_FLAG_HAS_SCALE -> keep_swiz_passthrough == true).
            //      Uses hidden_pq = 128 (2 blk64 tiles) so 2:4 INT4 tile savings exceed fixed
            //      L4GM + W_SUM metadata overhead and exercise multi-blk64 K-reduction.
            let hidden_pq = 128usize;
            for &(dt_name, dt_u8, dc, sc_kind, grp_sz, is_packed4, expect_passthrough, companion_flags) in &[
                ("INT8", LSI4_DTYPE_I8, DtypeCode::I8, LSI4_SCALE_PER_ROW, 0u32, false, false, DESC_FLAG_HAS_SCALE),
                ("INT8_PASSTHROUGH", LSI4_DTYPE_I8, DtypeCode::I8, LSI4_SCALE_PER_ROW, 0u32, false, true, DESC_FLAG_HAS_SCALE),
                ("FP8_E4M3", LSI4_DTYPE_F8_E4M3, DtypeCode::F8E4M3, LSI4_SCALE_PER_ROW, 0u32, false, false, DESC_FLAG_HAS_SCALE),
                ("GPTQ_INT4", LSI4_DTYPE_U4_PACKED, DtypeCode::U4, LSI4_SCALE_GROUP_WISE, 32u32, true, true, DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS),
                ("GPTQ_INT4_SWIZZLED", LSI4_DTYPE_U4_PACKED, DtypeCode::U4, LSI4_SCALE_GROUP_WISE, 32u32, true, false, 0u16),
                ("NVFP4", LSI4_DTYPE_NVFP4, DtypeCode::Nvfp4, LSI4_SCALE_PER_BLK16, 16u32, true, false, DESC_FLAG_HAS_SCALE),
            ] {
                let mut rng = 0x5000u64 + (dt_u8 as u64) * 31 + if expect_passthrough { 7 } else { 0 };
                let total_rows = num_e * inter;
                let raw_bytes: Vec<u8> = if is_packed4 {
                    let mut packed = vec![0u8; total_rows * hidden_pq / 2];
                    for q in 0..(total_rows * hidden_pq / 4) {
                        let r = splitmix64_next(&mut rng);
                        let l0 = (r & 1) as usize;
                        let l1 = 2 + (((r >> 2) & 1) as usize);
                        let mut gq = [0u8; 4];
                        gq[l0] = (1 + ((r >> 4) % 7)) as u8;
                        gq[l1] = (1 + ((r >> 12) % 7)) as u8;
                        packed[q * 2] = (gq[0] & 0xF) | ((gq[1] & 0xF) << 4);
                        packed[q * 2 + 1] = (gq[2] & 0xF) | ((gq[3] & 0xF) << 4);
                    }
                    packed
                } else if dt_u8 == LSI4_DTYPE_I8 && expect_passthrough {
                    (0..(total_rows * hidden_pq))
                        .map(|_| (((splitmix64_next(&mut rng) % 120) as i32) - 60) as i8 as u8)
                        .collect()
                } else if dt_u8 == LSI4_DTYPE_I8 {
                    (0..(total_rows * hidden_pq))
                        .map(|_| (((splitmix64_next(&mut rng) % 15) as i8) - 7) as u8)
                        .collect()
                } else {
                    (0..(total_rows * hidden_pq))
                        .map(|_| {
                            let v = splitmix64_next(&mut rng);
                            ((((v >> 2) & 1) as u8) << 7) | ((4u8 + (((v >> 8) as u8) & 3)) << 3) | (((v >> 16) as u8) & 7)
                        })
                        .collect()
                };
                let (enc_pl, enc_flags) =
                    enc_v3_with_flags(&raw_bytes, total_rows, hidden_pq, dc, companion_flags);
                if expect_passthrough {
                    assert_ne!(
                        enc_flags & DESC_FLAG_IS_PASSTHROUGH,
                        0,
                        "{} expected Passthrough payload (keep_swiz_passthrough)",
                        dt_name
                    );
                } else {
                    assert_eq!(
                        enc_flags & DESC_FLAG_IS_PASSTHROUGH,
                        0,
                        "{} expected compressed swizzled V3LT payload",
                        dt_name
                    );
                }
                let sc_cols = if grp_sz == 0 { 1 } else { hidden_pq / (grp_sz as usize) };
                let scales_f32: Vec<f32> = (0..(total_rows * sc_cols))
                    .map(|i| 0.0625f32 + ((i % 7) as f32) * 0.015625f32)
                    .collect();
                let mut aux = Lsi4AuxTensors::default();
                aux.size_bytes = 96;
                aux.scale_dtype = LSI4_DTYPE_F32;
                aux.scale_kind = sc_kind;
                aux.group_size = grp_sz;
                aux.scale_rows = total_rows as u32;
                aux.scale_cols = sc_cols as u32;
                aux.weight_scale_ptr = scales_f32.as_ptr() as *const c_void;

                let mut desc = make_desc(inter, hidden_pq, num_e, dt_u8, TensorRole::MoeExpert3D as u8);
                desc.flags |= enc_flags;
                desc.planes_byte_len = enc_pl.len() as u64;
                let x_bf16 = make_f32_bf16((n_tok as usize) * hidden_pq, 0x5555);
                let vk_gp = rt_vk
                    .create_moe_grouped_plan(&desc, enc_pl.as_ptr() as *const c_void, enc_pl.len(), Some(&aux), LSI4_MEM_ALL_HOST)
                    .unwrap();
                assert!(vk_gp.has_vulkan_plan(), "Vulkan grouped plan missing for {}", dt_name);
                let cpu_gp = rt_cpu
                    .create_moe_grouped_plan(&desc, enc_pl.as_ptr() as *const c_void, enc_pl.len(), Some(&aux), LSI4_MEM_ALL_HOST)
                    .unwrap();
                let mut y_vk = vec![0u16; (n_tok as usize) * inter];
                let mut y_cpu = vec![0u16; (n_tok as usize) * inter];
                rt_vk.exec_moe_grouped_plan(&vk_gp, x_bf16.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_vk.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_cpu.exec_moe_grouped_plan(&cpu_gp, x_bf16.as_ptr() as *const c_void, eids.as_ptr() as *const c_void, ews.as_ptr() as *const c_void, y_cpu.as_mut_ptr() as *mut c_void, LSI4_DTYPE_BF16, LSI4_DTYPE_BF16, n_tok, top_k as u32, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                assert_eq!(y_vk, y_cpu, "{} grouped MoE 0-ULP mismatch n={}", dt_name, n_tok);
            }
        }

        // --------------------------------------------------------------------
        // Part B: Cross-Tier {A, B, C} x Storage {Full, Core13} x Subgroup {32, 64}
        //   0-ULP bit-exact equivalence on live RADV GFX1201 (both N=1 and N=6!)
        //   Uses hidden_b = 256 (4 blk64 tiles) so multi-wave K-reduction across
        //   Full (WG=256) vs Core13 (WG=128) is exercised across all 7 profiles!
        // --------------------------------------------------------------------
        let hidden_b = 256usize;
        let inter_b = 64usize;
        let configs: &[(Option<VulkanTier>, Option<VulkanStorageProfile>, Option<u32>)] = &[
            (Some(VulkanTier::TierA), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierB), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Full), Some(32)),
            (Some(VulkanTier::TierB), Some(VulkanStorageProfile::Core13), Some(32)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Core13), Some(32)),
            (Some(VulkanTier::TierA), Some(VulkanStorageProfile::Full), Some(64)),
            (Some(VulkanTier::TierC), Some(VulkanStorageProfile::Core13), Some(64)),
        ];
        let gu_bf16_raw = make_f32_bf16(num_e * 2 * inter_b * hidden_b, 0x7001);
        let dn_bf16_raw = make_f32_bf16(num_e * hidden_b * inter_b, 0x7002);
        let gu_f16_raw = make_f16(num_e * 2 * inter_b * hidden_b, 0x7003);
        let dn_f16_raw = make_f16(num_e * hidden_b * inter_b, 0x7004);
        let gu_f32_raw = make_f32(num_e * 2 * inter_b * hidden_b, 0x7005);
        let dn_f32_raw = make_f32(num_e * hidden_b * inter_b, 0x7006);
        let gu_i8_raw: Vec<u8> = (0..(num_e * 2 * inter_b * hidden_b))
            .map(|i| (((i * 37) % 100) as i32 - 50) as i8 as u8)
            .collect();
        let dn_i8_raw: Vec<u8> = (0..(num_e * hidden_b * inter_b))
            .map(|i| (((i * 29) % 100) as i32 - 50) as i8 as u8)
            .collect();

        let x_bf16_6 = make_f32_bf16(6 * hidden_b, 0x7101);
        let x_f16_6 = make_f16(6 * hidden_b, 0x7102);
        let x_f32_6 = make_f32(6 * hidden_b, 0x7103);
        let eids_6: Vec<i32> = (0..(6 * top_k)).map(|i| ((i * 5 + 1) % num_e) as i32).collect();
        let ews_6: Vec<f32> = (0..(6 * top_k)).map(|i| if (i & 1) == 0 { 0.75 } else { 0.25 }).collect();

        let mut pt_fast_outputs: std::collections::BTreeMap<(u8, u32, usize), Vec<u8>> =
            std::collections::BTreeMap::new();
        for &(fam, dt_u8, gu_bytes, dn_bytes, x_bytes) in &[
            (VulkanMoeFamily::Bf16Fast, LSI4_DTYPE_BF16, bytemuck::cast_slice::<u16, u8>(&gu_bf16_raw), bytemuck::cast_slice::<u16, u8>(&dn_bf16_raw), bytemuck::cast_slice::<u16, u8>(&x_bf16_6)),
            (VulkanMoeFamily::Fp16Fast, LSI4_DTYPE_F16, bytemuck::cast_slice::<u16, u8>(&gu_f16_raw), bytemuck::cast_slice::<u16, u8>(&dn_f16_raw), bytemuck::cast_slice::<u16, u8>(&x_f16_6)),
            (VulkanMoeFamily::IntQuant, LSI4_DTYPE_I8, gu_i8_raw.as_slice(), dn_i8_raw.as_slice(), bytemuck::cast_slice::<u16, u8>(&x_bf16_6)),
            (VulkanMoeFamily::StrictI64, LSI4_DTYPE_BF16, bytemuck::cast_slice::<u16, u8>(&gu_bf16_raw), bytemuck::cast_slice::<u16, u8>(&dn_bf16_raw), bytemuck::cast_slice::<u16, u8>(&x_bf16_6)),
            (VulkanMoeFamily::Fp32U128, LSI4_DTYPE_F32, bytemuck::cast_slice::<f32, u8>(&gu_f32_raw), bytemuck::cast_slice::<f32, u8>(&dn_f32_raw), bytemuck::cast_slice::<f32, u8>(&x_f32_6)),
        ] {
            let act_dt = if dt_u8 == LSI4_DTYPE_I8 { LSI4_DTYPE_BF16 } else { dt_u8 };
            let out_dt = act_dt;
            let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
            let is_fast_f16_bf16 = matches!(fam, VulkanMoeFamily::Bf16Fast | VulkanMoeFamily::Fp16Fast);
            for &n_tok in &[1u32, 6u32] {
                let mut baseline: Option<Vec<u8>> = None;
                let mut tier_a_base: Option<Vec<u8>> = None;
                let mut portable_base: Option<Vec<u8>> = None;
                for (cfg_idx, &(tier, storage, sg)) in configs.iter().enumerate() {
                    let Ok(vk) = VulkanBackend::new_with_overrides(VulkanProfileOverrides {
                        force_tier: tier,
                        force_storage: storage,
                        force_subgroup_size: sg,
                        ..Default::default()
                    }) else {
                        continue;
                    };
                    let mut owned_w = Vec::new();
                    let mut slab_b = (!vk.profile().use_bda).then(VulkanMoeSlabBuilder::new);
                    let (gu_ref, dn_ref) = if vk.profile().use_bda {
                        let gb = vk.create_ro_bytes_padded("m_gu", gu_bytes).unwrap();
                        let db = vk.create_ro_bytes_padded("m_dn", dn_bytes).unwrap();
                        let ga = gb.device_address();
                        let da = db.device_address();
                        owned_w.push(gb);
                        owned_w.push(db);
                        ((ga as u32, (ga >> 32) as u32), (da as u32, (da >> 32) as u32))
                    } else {
                        let sb = slab_b.as_mut().unwrap();
                        (sb.push_host_bytes(1, gu_bytes), sb.push_host_bytes(2, dn_bytes))
                    };
                    let slab_buf = slab_b.map(|b| b.finalize(&vk, "m_slab").unwrap());
                    let mut entries = vec![VulkanMoeExpertEntry::default(); num_e];
                    let dtypes_pk = (dt_u8 as u32) | (VK_MOE_AUX_PASSTHROUGH << 24);
                    for (eid, entry) in entries.iter_mut().enumerate() {
                        for (si, ro) in [(0usize, eid * 2 * inter_b), (1usize, eid * 2 * inter_b + inter_b)] {
                            let mut p = VulkanMoeProjDesc::default();
                            p.set_ref(VK_MOE_W_PLANES_LO, gu_ref.0, gu_ref.1);
                            p.words[VK_MOE_W_ROW_OFFSET] = ro as u32;
                            p.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * 2 * inter_b) as u32;
                            p.words[VK_MOE_W_K_COLS] = hidden_b as u32;
                            p.words[VK_MOE_W_PS_SIG32] = ps_s;
                            p.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
                            p.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
                            p.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                            p.words[VK_MOE_W_PLANES_BYTES] = gu_bytes.len() as u32;
                            p.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH;
                            entry.projs[si] = p;
                        }
                        let mut pd = VulkanMoeProjDesc::default();
                        pd.set_ref(VK_MOE_W_PLANES_LO, dn_ref.0, dn_ref.1);
                        pd.words[VK_MOE_W_ROW_OFFSET] = (eid * hidden_b) as u32;
                        pd.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * hidden_b) as u32;
                        pd.words[VK_MOE_W_K_COLS] = inter_b as u32;
                        pd.words[VK_MOE_W_PS_SIG32] = ps_s;
                        pd.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
                        pd.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
                        pd.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                        pd.words[VK_MOE_W_PLANES_BYTES] = dn_bytes.len() as u32;
                        pd.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH;
                        entry.projs[2] = pd;
                    }
                    let d_tab = vk.create_ro_bytes_padded("m_tab", bytemuck::cast_slice(&entries)).unwrap();
                    let x_len = dtype_byte_len(act_dt, (n_tok as usize) * hidden_b);
                    let y_len = dtype_byte_len(out_dt, (n_tok as usize) * hidden_b);
                    let d_x = vk.create_ro_bytes_padded("m_x", &x_bytes[..x_len]).unwrap();
                    let d_eids = vk.create_ro_bytes_padded("m_eids", bytemuck::cast_slice(&eids_6[..(n_tok as usize) * top_k])).unwrap();
                    let d_ews = vk.create_ro_bytes_padded("m_ews", bytemuck::cast_slice(&ews_6[..(n_tok as usize) * top_k])).unwrap();
                    let d_cnts = vk.create_rw_zero_buf("m_cnts", num_e * 8).unwrap();
                    let d_routes = vk.create_rw_zero_buf("m_rt", (n_tok as usize) * top_k * 8).unwrap();
                    let d_wl = vk.create_rw_zero_buf("m_wl", (n_tok as usize) * top_k * 16).unwrap();
                    let d_ct = vk.create_rw_zero_buf("m_ct", 16).unwrap();
                    let d_inter = vk.create_rw_zero_buf("m_inter", (n_tok as usize) * top_k * inter_b * 4).unwrap();
                    let d_sticky = vk.create_rw_zero_buf("m_st", (n_tok as usize) * top_k * hidden_b * 16).unwrap();
                    let d_y = vk.create_rw_zero_buf("m_y", y_len).unwrap();

                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    vk.record_moe_4launch_pipeline(
                        &mut g,
                        fam,
                        fam,
                        n_tok <= 4,
                        false,
                        false,
                        VulkanBackend::buf_binding(&d_tab),
                        slab_buf.as_ref().map(VulkanBackend::buf_binding),
                        VulkanBackend::buf_binding(&d_eids),
                        Some(VulkanBackend::buf_binding(&d_ews)),
                        VulkanBackend::buf_binding(&d_cnts),
                        VulkanBackend::buf_binding(&d_routes),
                        VulkanBackend::buf_binding(&d_wl),
                        VulkanBackend::buf_binding(&d_ct),
                        VulkanBackend::buf_binding(&d_x),
                        VulkanBackend::buf_binding(&d_inter),
                        VulkanBackend::buf_binding(&d_sticky),
                        VulkanBackend::buf_binding(&d_y),
                        num_e as u32,
                        n_tok,
                        top_k as u32,
                        inter_b as u32,
                        hidden_b as u32,
                        act_dt,
                        act_dt as u32,
                        out_dt as u32,
                        0x3F80_0000u32,
                    ).unwrap();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut got = vec![0u8; y_len];
                    vk.readback_into(&d_y, &mut got).unwrap();
                    if is_fast_f16_bf16 {
                        pt_fast_outputs.insert((dt_u8, n_tok, cfg_idx), got.clone());
                    }
                    if is_fast_f16_bf16 && n_tok > 1 {
                        if tier == Some(VulkanTier::TierA) {
                            if let Some(ref base) = tier_a_base {
                                assert_eq!(
                                    got, *base,
                                    "0-ULP Tier A subgroup mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                                    fam, n_tok, tier, storage, sg
                                );
                            } else {
                                tier_a_base = Some(got);
                            }
                        } else if let Some(ref base) = portable_base {
                            assert_eq!(
                                got, *base,
                                "0-ULP Portable cross-tier mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                                fam, n_tok, tier, storage, sg
                            );
                        } else {
                            portable_base = Some(got);
                        }
                    } else if let Some(ref base) = baseline {
                        assert_eq!(
                            got, *base,
                            "0-ULP cross-tier mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                            fam, n_tok, tier, storage, sg
                        );
                    } else {
                        baseline = Some(got);
                    }
                    drop(owned_w);
                }
                if is_fast_f16_bf16 && n_tok > 1 {
                    if let (Some(ta), Some(pb)) = (tier_a_base.as_ref(), portable_base.as_ref()) {
                        let ta_u16: &[u16] = bytemuck::cast_slice(ta);
                        let pb_u16: &[u16] = bytemuck::cast_slice(pb);
                        for i in 0..ta_u16.len() {
                            let ulp = u16_float_ulp(ta_u16[i], pb_u16[i]);
                            assert!(
                                ulp <= 2,
                                "Tier A CoopMat vs Portable ULP mismatch fam={:?} n={} idx={}: ta={:#x} pb={:#x} ulp={}",
                                fam, n_tok, i, ta_u16[i], pb_u16[i], ulp
                            );
                        }
                    }
                }
            }
        }
        // Part B.2: Compressed uniform V3LT subfmt-22 BF16 & subfmt-23 FP16 (Mode 2/3 & Tier A WG=256)
        // across all 7 Tier x Storage x Subgroup profiles at hidden_b = 256 (4 blk64 tiles, N=1 & N=6)!
        for &(fam, dt_u8, dc, gu_raw_bytes, dn_raw_bytes, x_bytes) in &[
            (
                VulkanMoeFamily::Bf16Fast,
                LSI4_DTYPE_BF16,
                DtypeCode::BF16,
                bytemuck::cast_slice::<u16, u8>(&gu_bf16_raw),
                bytemuck::cast_slice::<u16, u8>(&dn_bf16_raw),
                bytemuck::cast_slice::<u16, u8>(&x_bf16_6),
            ),
            (
                VulkanMoeFamily::Fp16Fast,
                LSI4_DTYPE_F16,
                DtypeCode::F16,
                bytemuck::cast_slice::<u16, u8>(&gu_f16_raw),
                bytemuck::cast_slice::<u16, u8>(&dn_f16_raw),
                bytemuck::cast_slice::<u16, u8>(&x_f16_6),
            ),
        ] {
            let gu_v3 = enc_v3(gu_raw_bytes, num_e * 2 * inter_b, hidden_b, dc);
            let dn_v3 = enc_v3(dn_raw_bytes, num_e * hidden_b, inter_b, dc);
            let build_mc = |payload: &[u8]| -> (Vec<u32>, bool) {
                use crate::codec::descriptor_types::{
                    parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice,
                    PLANE_FLAG_SWIZZLED_EV_OD,
                };
                use crate::common::gpu_abi_layout::{
                    MC_BUCKET_STRIDE_WORDS, MC_BUCKET_WORD_ELEM_H64_CFG,
                    MC_BUCKET_WORD_PLANE_OFFSET, MC_BUCKET_WORD_SCALE_OFFSET,
                    MC_BUCKET_WORD_SUBFMT_CFG, MC_BUCKET_WORD_TILE_COUNT,
                    MC_BUCKET_WORD_VA_OFFSET, MC_BUCKET_WORD_AUX_OFFSET, MC_PLAN_HEADER_WORDS,
                    MC_WORD_NATIVE_DTYPE, MC_WORD_NUM_BUCKETS, MC_WORD_PLANES_BYTE_LEN,
                    TILE_SCALE_EXP8_16, TILE_SUBFMT_PRELIM1_BF16_11B, TILE_SUBFMT_PRELIM1_FP16_14B,
                };
                let (_hdr, es) = parse_v3_payload_directory_slice(payload).unwrap();
                let mut bkts = Vec::new();
                let mut nb = 0u32;
                let mut uni = false;
                for &e in es {
                    if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                        let off = e.offset_u32 as usize;
                        let sh = parse_swizzled_tile_plane_header(&payload[off..off + 32]).unwrap();
                        let mut b = [0u32; MC_BUCKET_STRIDE_WORDS];
                        b[MC_BUCKET_WORD_PLANE_OFFSET] = e.offset_u32;
                        b[MC_BUCKET_WORD_VA_OFFSET] = sh.va_offset;
                        b[MC_BUCKET_WORD_SCALE_OFFSET] = sh.scale_offset;
                        b[MC_BUCKET_WORD_AUX_OFFSET] = sh.aux_offset;
                        b[MC_BUCKET_WORD_SUBFMT_CFG] = (sh.subfmt as u32)
                            | ((sh.scale_fmt as u32) << 8)
                            | ((sh.va_slices as u32) << 16)
                            | ((sh.aux_stride_64 as u32) << 24);
                        b[MC_BUCKET_WORD_ELEM_H64_CFG] = e.elem_dtype as u32;
                        b[MC_BUCKET_WORD_TILE_COUNT] = sh.tile_count;
                        bkts.extend_from_slice(&b);
                        nb += 1;
                        uni = sh.scale_fmt == TILE_SCALE_EXP8_16
                            && ((fam == VulkanMoeFamily::Bf16Fast && sh.subfmt == TILE_SUBFMT_PRELIM1_BF16_11B)
                                || (fam == VulkanMoeFamily::Fp16Fast && sh.subfmt == TILE_SUBFMT_PRELIM1_FP16_14B));
                    }
                }
                let mut mc = vec![0u32; MC_PLAN_HEADER_WORDS + bkts.len()];
                mc[MC_WORD_PLANES_BYTE_LEN] = payload.len() as u32;
                mc[MC_WORD_NUM_BUCKETS] = nb;
                mc[MC_WORD_NATIVE_DTYPE] = dt_u8 as u32;
                mc[MC_PLAN_HEADER_WORDS..].copy_from_slice(&bkts);
                (mc, nb == 1 && uni)
            };
            let (gu_mc, gu_uni) = build_mc(&gu_v3);
            let (dn_mc, dn_uni) = build_mc(&dn_v3);
            assert!(gu_uni && dn_uni, "Part B.2 expected uniform subfmt 22/23 for {:?}", fam);
            let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
            for &n_tok in &[1u32, 6u32] {
                let mut baseline: Option<Vec<u8>> = None;
                let mut tier_a_base: Option<Vec<u8>> = None;
                let mut portable_base: Option<Vec<u8>> = None;
                for (cfg_idx, &(tier, storage, sg)) in configs.iter().enumerate() {
                    let Ok(vk) = VulkanBackend::new_with_overrides(VulkanProfileOverrides {
                        force_tier: tier,
                        force_storage: storage,
                        force_subgroup_size: sg,
                        ..Default::default()
                    }) else {
                        continue;
                    };
                    let mut owned_w = Vec::new();
                    let mut slab_b = (!vk.profile().use_bda).then(VulkanMoeSlabBuilder::new);
                    let (gu_ref, gu_mc_ref, dn_ref, dn_mc_ref) = if vk.profile().use_bda {
                        let gb = vk.create_ro_bytes_padded("mc_gu", &gu_v3).unwrap();
                        let gm = vk.create_ro_bytes_padded("mc_gum", bytemuck::cast_slice(&gu_mc)).unwrap();
                        let db = vk.create_ro_bytes_padded("mc_dn", &dn_v3).unwrap();
                        let dm = vk.create_ro_bytes_padded("mc_dnm", bytemuck::cast_slice(&dn_mc)).unwrap();
                        let ga = gb.device_address();
                        let gma = gm.device_address();
                        let da = db.device_address();
                        let dma = dm.device_address();
                        owned_w.extend([gb, gm, db, dm]);
                        (
                            (ga as u32, (ga >> 32) as u32),
                            (gma as u32, (gma >> 32) as u32),
                            (da as u32, (da >> 32) as u32),
                            (dma as u32, (dma >> 32) as u32),
                        )
                    } else {
                        let sb = slab_b.as_mut().unwrap();
                        (
                            sb.push_host_bytes(11, &gu_v3),
                            sb.push_host_bytes(12, bytemuck::cast_slice(&gu_mc)),
                            sb.push_host_bytes(13, &dn_v3),
                            sb.push_host_bytes(14, bytemuck::cast_slice(&dn_mc)),
                        )
                    };
                    let slab_buf = slab_b.map(|b| b.finalize(&vk, "mc_slab").unwrap());
                    let mut entries = vec![VulkanMoeExpertEntry::default(); num_e];
                    let dtypes_pk = dt_u8 as u32;
                    for (eid, entry) in entries.iter_mut().enumerate() {
                        for (si, ro) in [(0usize, eid * 2 * inter_b), (1usize, eid * 2 * inter_b + inter_b)] {
                            let mut p = VulkanMoeProjDesc::default();
                            p.set_ref(VK_MOE_W_PLANES_LO, gu_ref.0, gu_ref.1);
                            p.set_ref(VK_MOE_W_MC_PLAN_LO, gu_mc_ref.0, gu_mc_ref.1);
                            p.words[VK_MOE_W_ROW_OFFSET] = ro as u32;
                            p.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * 2 * inter_b) as u32;
                            p.words[VK_MOE_W_K_COLS] = hidden_b as u32;
                            p.words[VK_MOE_W_PS_SIG32] = ps_s;
                            p.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
                            p.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
                            p.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                            p.words[VK_MOE_W_PLANES_BYTES] = gu_v3.len() as u32;
                            p.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU;
                            entry.projs[si] = p;
                        }
                        let mut pd = VulkanMoeProjDesc::default();
                        pd.set_ref(VK_MOE_W_PLANES_LO, dn_ref.0, dn_ref.1);
                        pd.set_ref(VK_MOE_W_MC_PLAN_LO, dn_mc_ref.0, dn_mc_ref.1);
                        pd.words[VK_MOE_W_ROW_OFFSET] = (eid * hidden_b) as u32;
                        pd.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * hidden_b) as u32;
                        pd.words[VK_MOE_W_K_COLS] = inter_b as u32;
                        pd.words[VK_MOE_W_PS_SIG32] = ps_s;
                        pd.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
                        pd.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
                        pd.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                        pd.words[VK_MOE_W_PLANES_BYTES] = dn_v3.len() as u32;
                        pd.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE;
                        entry.projs[2] = pd;
                    }
                    let d_tab = vk.create_ro_bytes_padded("mc_tab", bytemuck::cast_slice(&entries)).unwrap();
                    let x_len = dtype_byte_len(dt_u8, (n_tok as usize) * hidden_b);
                    let y_len = dtype_byte_len(dt_u8, (n_tok as usize) * hidden_b);
                    let d_x = vk.create_ro_bytes_padded("mc_x", &x_bytes[..x_len]).unwrap();
                    let d_eids = vk.create_ro_bytes_padded("mc_eids", bytemuck::cast_slice(&eids_6[..(n_tok as usize) * top_k])).unwrap();
                    let d_ews = vk.create_ro_bytes_padded("mc_ews", bytemuck::cast_slice(&ews_6[..(n_tok as usize) * top_k])).unwrap();
                    let d_cnts = vk.create_rw_zero_buf("mc_cnts", num_e * 8).unwrap();
                    let d_routes = vk.create_rw_zero_buf("mc_rt", (n_tok as usize) * top_k * 8).unwrap();
                    let d_wl = vk.create_rw_zero_buf("mc_wl", (n_tok as usize) * top_k * 16).unwrap();
                    let d_ct = vk.create_rw_zero_buf("mc_ct", 16).unwrap();
                    let d_inter = vk.create_rw_zero_buf("mc_inter", (n_tok as usize) * top_k * inter_b * 4).unwrap();
                    let d_sticky = vk.create_rw_zero_buf("mc_st", (n_tok as usize) * top_k * hidden_b * 16).unwrap();
                    let d_y = vk.create_rw_zero_buf("mc_y", y_len).unwrap();

                    let mut g = vk.create_reusable_graph().unwrap();
                    g.begin(false).unwrap();
                    vk.record_moe_4launch_pipeline(
                        &mut g,
                        fam,
                        fam,
                        n_tok <= 4,
                        gu_uni,
                        dn_uni,
                        VulkanBackend::buf_binding(&d_tab),
                        slab_buf.as_ref().map(VulkanBackend::buf_binding),
                        VulkanBackend::buf_binding(&d_eids),
                        Some(VulkanBackend::buf_binding(&d_ews)),
                        VulkanBackend::buf_binding(&d_cnts),
                        VulkanBackend::buf_binding(&d_routes),
                        VulkanBackend::buf_binding(&d_wl),
                        VulkanBackend::buf_binding(&d_ct),
                        VulkanBackend::buf_binding(&d_x),
                        VulkanBackend::buf_binding(&d_inter),
                        VulkanBackend::buf_binding(&d_sticky),
                        VulkanBackend::buf_binding(&d_y),
                        num_e as u32,
                        n_tok,
                        top_k as u32,
                        inter_b as u32,
                        hidden_b as u32,
                        dt_u8,
                        dt_u8 as u32,
                        dt_u8 as u32,
                        0x3F80_0000u32,
                    ).unwrap();
                    g.end().unwrap();
                    vk.submit_graph_and_wait(&g).unwrap();
                    let mut got = vec![0u8; y_len];
                    vk.readback_into(&d_y, &mut got).unwrap();
                    // Strict 0-ULP Rule #1 check: compressed subfmt 22/23 == native Passthrough on EVERY profile!
                    let pt_ref = pt_fast_outputs
                        .get(&(dt_u8, n_tok, cfg_idx))
                        .expect("missing Part B Passthrough reference output");
                    assert_eq!(
                        got, *pt_ref,
                        "0-ULP compressed subfmt-22/23 vs native Passthrough mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                        fam, n_tok, tier, storage, sg
                    );
                    if n_tok > 1 {
                        if tier == Some(VulkanTier::TierA) {
                            if let Some(ref base) = tier_a_base {
                                assert_eq!(
                                    got, *base,
                                    "0-ULP compressed V3LT Tier A subgroup mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                                    fam, n_tok, tier, storage, sg
                                );
                            } else {
                                tier_a_base = Some(got);
                            }
                        } else if let Some(ref base) = portable_base {
                            assert_eq!(
                                got, *base,
                                "0-ULP compressed V3LT Portable cross-tier mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                                fam, n_tok, tier, storage, sg
                            );
                        } else {
                            portable_base = Some(got);
                        }
                    } else if let Some(ref base) = baseline {
                        assert_eq!(
                            got, *base,
                            "0-ULP compressed V3LT cross-tier mismatch fam={:?} n={} tier={:?} storage={:?} sg={:?}",
                            fam, n_tok, tier, storage, sg
                        );
                    } else {
                        baseline = Some(got);
                    }
                    drop(owned_w);
                }
                if n_tok > 1 {
                    if let (Some(ta), Some(pb)) = (tier_a_base.as_ref(), portable_base.as_ref()) {
                        let ta_u16: &[u16] = bytemuck::cast_slice(ta);
                        let pb_u16: &[u16] = bytemuck::cast_slice(pb);
                        for i in 0..ta_u16.len() {
                            let ulp = u16_float_ulp(ta_u16[i], pb_u16[i]);
                            assert!(
                                ulp <= 2,
                                "Compressed V3LT Tier A CoopMat vs Portable ULP mismatch fam={:?} n={} idx={}: ta={:#x} pb={:#x} ulp={}",
                                fam, n_tok, i, ta_u16[i], pb_u16[i], ulp
                            );
                        }
                    }
                }
            }
        }
        eprintln!("Phase V.5 MoE 7-dtype 2D/shared/3D + Cross-Tier/Storage/Subgroup Matrix (hidden=256): PASS (0-ULP)");
    }

    #[test]
    fn test_vulkan_phase_v5_moe_30_replays_zero_fill_buffer_and_hip_graph() {
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::splitmix64_next;
        use crate::common::dtypes::{DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F32};
        use crate::common::gpu_abi_layout::{
            Lsi4AuxTensors, Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc,
            LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_INHERIT, LSI4_BACKEND_VULKAN,
            LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST, LSI4_MEM_AUTO, LSI4_SCALE_SCALAR,
        };
        use crate::runtime::c_abi_exports::{
            lsi4_exec_moe_experts, Lsi4MoeExpertTripletC, Lsi4MoeProjInputC,
        };
        use crate::runtime::{Lsi4MoeProjInput, Lsi4Runtime};

        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        opts.flags = 1;
        let Ok(mut rt) = Lsi4Runtime::new(Some(&opts)) else {
            eprintln!("SKIP Phase V.5 MoE 30-replay/HIP-graph test: no Vulkan runtime");
            return;
        };
        let vk = rt.vulkan.as_ref().expect("VulkanBackend");

        let num_e = 4usize;
        let inter = 64usize;
        let hidden = 64usize;
        let top_k = 2usize;
        let mut rng = 0x8877_6655_4433_2211u64;
        let mut gen_bf16 = |n: usize| -> Vec<u16> {
            (0..n)
                .map(|_| {
                    let v = splitmix64_next(&mut rng);
                    ((((v >> 2) & 1) as u16) << 15)
                        | ((123u16 + (((v >> 8) as u16) % 3)) << 7)
                        | (((v >> 16) as u16) & 0x7F)
                })
                .collect()
        };
        let gu_raw = gen_bf16(num_e * 2 * inter * hidden);
        let dn_raw = gen_bf16(num_e * hidden * inter);
        let gu_v3 = encode_tcas_v3(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                m_rows: (num_e * 2 * inter) as u32,
                k_cols: hidden as u32,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                ..Default::default()
            },
            bytemuck::cast_slice(&gu_raw),
        )
        .unwrap();
        let dn_v3 = encode_tcas_v3(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::LinearWeight2D,
                accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                m_rows: (num_e * hidden) as u32,
                k_cols: inter as u32,
                num_experts: 1,
                disabled_dtypes: DisabledDtypesMask::default(),
                ..Default::default()
            },
            bytemuck::cast_slice(&dn_raw),
        )
        .unwrap();

        // 1. 30 consecutive replays of ONE reusable VkCommandBuffer (`0` vkCmdFillBuffer, `counters[2] == 0`).
        let d_gu = vk.create_ro_bytes_padded("r30_gu", bytemuck::cast_slice(&gu_raw)).unwrap();
        let d_dn = vk.create_ro_bytes_padded("r30_dn", bytemuck::cast_slice(&dn_raw)).unwrap();
        let (ps_s, ps_e) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
        let mut entries = vec![VulkanMoeExpertEntry::default(); num_e];
        let dtypes_pk = (LSI4_DTYPE_BF16 as u32) | (VK_MOE_AUX_PASSTHROUGH << 24);
        for (eid, entry) in entries.iter_mut().enumerate() {
            for (si, ro) in [(0usize, eid * 2 * inter), (1usize, eid * 2 * inter + inter)] {
                let mut p = VulkanMoeProjDesc::default();
                p.set_bda(VK_MOE_W_PLANES_LO, d_gu.device_address());
                p.words[VK_MOE_W_ROW_OFFSET] = ro as u32;
                p.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * 2 * inter) as u32;
                p.words[VK_MOE_W_K_COLS] = hidden as u32;
                p.words[VK_MOE_W_PS_SIG32] = ps_s;
                p.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
                p.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
                p.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
                p.words[VK_MOE_W_PLANES_BYTES] = d_gu.byte_len() as u32;
                p.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH;
                entry.projs[si] = p;
            }
            let mut pd = VulkanMoeProjDesc::default();
            pd.set_bda(VK_MOE_W_PLANES_LO, d_dn.device_address());
            pd.words[VK_MOE_W_ROW_OFFSET] = (eid * hidden) as u32;
            pd.words[VK_MOE_W_M_TOTAL_ROWS] = (num_e * hidden) as u32;
            pd.words[VK_MOE_W_K_COLS] = inter as u32;
            pd.words[VK_MOE_W_PS_SIG32] = ps_s;
            pd.words[VK_MOE_W_PS_EXP_FLAGS] = ps_e;
            pd.words[VK_MOE_W_S2_BITS] = 0x3F80_0000u32;
            pd.words[VK_MOE_W_DTYPES_PK] = dtypes_pk;
            pd.words[VK_MOE_W_PLANES_BYTES] = d_dn.byte_len() as u32;
            pd.words[VK_MOE_W_PROJ_FLAGS] = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH;
            entry.projs[2] = pd;
        }
        let d_tab = vk.create_ro_bytes_padded("r30_tab", bytemuck::cast_slice(&entries)).unwrap();
        let x_h = gen_bf16(hidden);
        let eids_h: [i32; 2] = [0, 2];
        let ews_h: [f32; 2] = [0.6, 0.4];
        let d_x = vk.create_ro_bytes_padded("r30_x", bytemuck::cast_slice(&x_h)).unwrap();
        let d_eids = vk.create_ro_bytes_padded("r30_eids", bytemuck::cast_slice(&eids_h)).unwrap();
        let d_ews = vk.create_ro_bytes_padded("r30_ews", bytemuck::cast_slice(&ews_h)).unwrap();
        let d_cnts = vk.create_rw_zero_buf("r30_cnts", num_e * 8).unwrap();
        let d_rt = vk.create_rw_zero_buf("r30_rt", top_k * 8).unwrap();
        let d_wl = vk.create_rw_zero_buf("r30_wl", top_k * 16).unwrap();
        let d_ct = vk.create_rw_zero_buf("r30_ct", 16).unwrap();
        let d_inter = vk.create_rw_zero_buf("r30_inter", top_k * inter * 4).unwrap();
        let d_st = vk.create_rw_zero_buf("r30_st", top_k * hidden * 16).unwrap();
        let d_y = vk.create_rw_zero_buf("r30_y", hidden * 2).unwrap();

        let mut g_reuse = vk.create_reusable_graph().unwrap();
        g_reuse.begin(true).unwrap();
        vk.record_moe_4launch_pipeline(
            &mut g_reuse,
            VulkanMoeFamily::Bf16Fast,
            VulkanMoeFamily::Bf16Fast,
            true,
            false,
            false,
            VulkanBackend::buf_binding(&d_tab),
            None,
            VulkanBackend::buf_binding(&d_eids),
            Some(VulkanBackend::buf_binding(&d_ews)),
            VulkanBackend::buf_binding(&d_cnts),
            VulkanBackend::buf_binding(&d_rt),
            VulkanBackend::buf_binding(&d_wl),
            VulkanBackend::buf_binding(&d_ct),
            VulkanBackend::buf_binding(&d_x),
            VulkanBackend::buf_binding(&d_inter),
            VulkanBackend::buf_binding(&d_st),
            VulkanBackend::buf_binding(&d_y),
            num_e as u32,
            1,
            top_k as u32,
            inter as u32,
            hidden as u32,
            LSI4_DTYPE_BF16,
            LSI4_DTYPE_BF16 as u32,
            LSI4_DTYPE_BF16 as u32,
            0x3F80_0000u32,
        )
        .unwrap();
        g_reuse.end().unwrap();
        assert_eq!(
            g_reuse.recorded_fill_buffers(),
            0,
            "4-launch reusable MoE graph must record 0 vkCmdFillBuffer calls"
        );
        let mut first_y = vec![0u8; hidden * 2];
        for rep in 0..30 {
            vk.submit_graph_and_wait(&g_reuse).unwrap();
            let mut cur_y = vec![0u8; hidden * 2];
            vk.readback_into(&d_y, &mut cur_y).unwrap();
            let mut ctrs = [0u32; 4];
            vk.readback_into(&d_ct, &mut ctrs).unwrap();
            assert_eq!(ctrs[2], 0, "self-resetting arrival counter leaked on replay {}", rep);
            if rep == 0 {
                first_y = cur_y;
            } else {
                assert_eq!(cur_y, first_y, "reusable MoE graph diverged on replay {}", rep);
            }
        }

        // 2. c_abi_exports::lsi4_exec_moe_experts `moe_plan_cache` hit test (`num_triplets = 2`).
        {
            let g0 = gen_bf16(inter * hidden);
            let u0 = gen_bf16(inter * hidden);
            let d0 = gen_bf16(hidden * inter);
            let g1 = gen_bf16(inter * hidden);
            let u1 = gen_bf16(inter * hidden);
            let d1 = gen_bf16(hidden * inter);
            let mk_desc = |m: usize, k: usize| TensorRuntimeDesc {
                m_rows: m as u32,
                k_cols: k as u32,
                num_experts: 1,
                native_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::LinearWeight2D as u8,
                tier_mask: 0xFF,
                tensor_scale_s2: 1.0,
                post_scale_f32: 1.0,
                input_scale_f32: 1.0,
                ..Default::default()
            };
            let gu_d = mk_desc(inter, hidden);
            let dn_d = mk_desc(hidden, inter);
            let mk_proj = |buf: &[u16], d: &TensorRuntimeDesc| Lsi4MoeProjInputC {
                desc: d as *const TensorRuntimeDesc,
                planes_ptr: buf.as_ptr() as *const c_void,
                planes_len: (buf.len() * 2) as u64,
                aux_opt: std::ptr::null(),
                mem_flags: LSI4_MEM_ALL_HOST,
                reserved: 0,
            };
            let trips = [
                Lsi4MoeExpertTripletC {
                    gate: mk_proj(&g0, &gu_d),
                    up: mk_proj(&u0, &gu_d),
                    down: mk_proj(&d0, &dn_d),
                },
                Lsi4MoeExpertTripletC {
                    gate: mk_proj(&g1, &gu_d),
                    up: mk_proj(&u1, &gu_d),
                    down: mk_proj(&d1, &dn_d),
                },
            ];
            let cache_before = rt.vulkan.as_ref().unwrap().moe_plan_cache.lock().unwrap().len();
            let mut y_c1 = vec![0u16; hidden];
            let mut y_c2 = vec![0u16; hidden];
            let eids2: [i32; 2] = [0, 1];
            let rc1 = unsafe {
                lsi4_exec_moe_experts(
                    &mut rt as *mut Lsi4Runtime,
                    trips.as_ptr(),
                    2,
                    x_h.as_ptr() as *const c_void,
                    eids2.as_ptr() as *const c_void,
                    ews_h.as_ptr() as *const c_void,
                    y_c1.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    2,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc1, 0, "lsi4_exec_moe_experts call 1 failed");
            let cache_after1 = rt.vulkan.as_ref().unwrap().moe_plan_cache.lock().unwrap().len();
            assert_eq!(
                cache_after1,
                cache_before + 1,
                "lsi4_exec_moe_experts must populate vk.moe_plan_cache"
            );
            let rc2 = unsafe {
                lsi4_exec_moe_experts(
                    &mut rt as *mut Lsi4Runtime,
                    trips.as_ptr(),
                    2,
                    x_h.as_ptr() as *const c_void,
                    eids2.as_ptr() as *const c_void,
                    ews_h.as_ptr() as *const c_void,
                    y_c2.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    2,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
            };
            assert_eq!(rc2, 0, "lsi4_exec_moe_experts call 2 (cache hit) failed");
            let cache_after2 = rt.vulkan.as_ref().unwrap().moe_plan_cache.lock().unwrap().len();
            assert_eq!(cache_after2, cache_after1, "2nd call must hit vk.moe_plan_cache");
            assert_eq!(y_c1, y_c2, "cached lsi4_exec_moe_experts output mismatch");
        }

        // 3. Live PtrLocation::HipDevice DMA-BUF + `0` bulk Plane-A D2H + `hipGraphLaunch` 3x replay
        //    + HipDevice companion aux (`bias` & scalar `weight_scale` under `LSI4_AUX_MEM_HIP_DEVICE` & `LSI4_MEM_AUTO`)!
        assert!(
            rt.hip.is_none(),
            "LSI4_BACKEND_VULKAN runtime must keep rt.hip == None"
        );
        let hip = crate::backends::hip::HipBackend::new()
            .expect("standalone HipBackend for Phase V.5 HipDevice MoE DMA-BUF/hipGraphLaunch test");
        let hip_moe_executed: bool;
        {
            let vk = rt.vulkan.as_ref().unwrap();
            let (dev_gu, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &gu_v3.payload).unwrap();
            let (dev_dn, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &dn_v3.payload).unwrap();
            let (dev_x, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &x_h).unwrap();
            let (dev_eids, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &eids_h).unwrap();
            let (dev_ews, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &ews_h).unwrap();
            let dev_y = crate::backends::hip::HipBuffer::<u16>::alloc_raw(&hip.api, hidden).unwrap();

            let gu_desc = TensorRuntimeDesc {
                m_rows: (2 * inter) as u32,
                k_cols: hidden as u32,
                num_experts: num_e as u32,
                native_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::MoeExpert3D as u8,
                tier_mask: 0xFF,
                tensor_scale_s2: 1.0,
                post_scale_f32: 1.0,
                input_scale_f32: 1.0,
                ..Default::default()
            };
            let dn_desc = TensorRuntimeDesc {
                m_rows: hidden as u32,
                k_cols: inter as u32,
                num_experts: num_e as u32,
                native_dtype: LSI4_DTYPE_BF16,
                role: TensorRole::MoeExpert3D as u8,
                tier_mask: 0xFF,
                tensor_scale_s2: 1.0,
                post_scale_f32: 1.0,
                input_scale_f32: 1.0,
                ..Default::default()
            };
            let gu_inp_dev = Lsi4MoeProjInput {
                desc: &gu_desc,
                planes_ptr: dev_gu.as_raw_ptr() as *const c_void,
                planes_len: gu_v3.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HIP_DEVICE,
            };
            let dn_inp_dev = Lsi4MoeProjInput {
                desc: &dn_desc,
                planes_ptr: dev_dn.as_raw_ptr() as *const c_void,
                planes_len: dn_v3.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HIP_DEVICE,
            };

            let d2h_before = vk.dmabuf_d2h_bytes();
            let plan_dev = rt
                .create_moe_experts_plan_stacked(gu_inp_dev, gu_inp_dev, dn_inp_dev)
                .expect("HipDevice Vulkan fused 3D MoE plan");
            let d2h_delta = vk.dmabuf_d2h_bytes().saturating_sub(d2h_before);
            assert!(
                plan_dev.has_vulkan_plan() && plan_dev.vulkan_unique_plane_uploads() == 2,
                "HipDevice fused 3D MoE must bind 2 unique DMA-BUFs (0 duplicates)"
            );
            assert!(
                d2h_delta <= 4096,
                "HipDevice MoE plan must perform 0 bulk Plane-A D2H (got {} B vs {} B planes)",
                d2h_delta,
                gu_v3.payload.len() + dn_v3.payload.len()
            );

            let mut stream: *mut c_void = std::ptr::null_mut();
            unsafe {
                assert_eq!(
                    (hip.api_arc().stream_create_with_flags.unwrap())(&mut stream, 1),
                    0
                );
            }
            let waits_before = vk.host_wait_count();
            rt.exec_moe_experts_plan(
                &plan_dev,
                dev_x.as_raw_ptr() as *const c_void,
                dev_eids.as_raw_ptr() as *const c_void,
                dev_ews.as_raw_ptr() as *const c_void,
                dev_y.as_raw_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HIP_DEVICE,
                stream,
            )
            .unwrap();
            assert_eq!(
                vk.host_wait_count(),
                waits_before,
                "HipDevice Vulkan MoE eager dispatch must perform 0 caller-thread host waits"
            );
            hip.stream_synchronize(stream).unwrap();
            let mut y_dev = vec![0u8; hidden * 2];
            hip.download_bytes_async(&mut y_dev, dev_y.as_raw_ptr() as *const c_void, stream)
                .unwrap();
            hip.stream_synchronize(stream).unwrap();
            assert_eq!(y_dev, first_y, "HipDevice DMA-BUF MoE output mismatch");
            let ctrs = plan_dev.vulkan_read_counters(vk).unwrap();
            assert_eq!(ctrs[2], 0, "HipDevice MoE arrival counter must self-reset to 0");

            // Live hipStreamBeginCapture -> hipGraphLaunch 3x replay!
            #[cfg(target_os = "linux")]
            {
                type HipBeginCaptureFn =
                    unsafe extern "C" fn(*mut c_void, std::ffi::c_int) -> std::ffi::c_int;
                type HipEndCaptureFn =
                    unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> std::ffi::c_int;
                type HipGraphInstantiateFn = unsafe extern "C" fn(
                    *mut *mut c_void,
                    *mut c_void,
                    *mut *mut c_void,
                    *mut std::ffi::c_char,
                    usize,
                ) -> std::ffi::c_int;
                type HipGraphLaunchFn =
                    unsafe extern "C" fn(*mut c_void, *mut c_void) -> std::ffi::c_int;
                type HipGraphDestroyFn = unsafe extern "C" fn(*mut c_void) -> std::ffi::c_int;

                let lib_path = std::fs::read_to_string("/proc/self/maps")
                    .ok()
                    .and_then(|maps| {
                        maps.lines().find_map(|line| {
                            let p = line.split_whitespace().last()?;
                            (p.contains("libamdhip64.so") && std::path::Path::new(p).is_file())
                                .then(|| p.to_string())
                        })
                    })
                    .expect("libamdhip64.so must be mapped after standalone HipBackend::new()");
                let lib = unsafe { libloading::Library::new(&lib_path) }.unwrap();
                let (begin_cap, end_cap, inst_fn, launch_fn, exec_destroy, graph_destroy) = unsafe {
                    (
                        *lib.get::<HipBeginCaptureFn>(b"hipStreamBeginCapture\0").unwrap(),
                        *lib.get::<HipEndCaptureFn>(b"hipStreamEndCapture\0").unwrap(),
                        *lib.get::<HipGraphInstantiateFn>(b"hipGraphInstantiate\0").unwrap(),
                        *lib.get::<HipGraphLaunchFn>(b"hipGraphLaunch\0").unwrap(),
                        *lib.get::<HipGraphDestroyFn>(b"hipGraphExecDestroy\0").unwrap(),
                        *lib.get::<HipGraphDestroyFn>(b"hipGraphDestroy\0").unwrap(),
                    )
                };
                hip.memset_zero_async(dev_y.as_raw_ptr() as *mut c_void, hidden * 2, stream).unwrap();
                hip.stream_synchronize(stream).unwrap();
                let waits_cap = vk.host_wait_count();
                assert_eq!(unsafe { begin_cap(stream, 0) }, 0);
                rt.exec_moe_experts_plan(
                    &plan_dev,
                    dev_x.as_raw_ptr() as *const c_void,
                    dev_eids.as_raw_ptr() as *const c_void,
                    dev_ews.as_raw_ptr() as *const c_void,
                    dev_y.as_raw_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    LSI4_MEM_ALL_HIP_DEVICE,
                    stream,
                )
                .unwrap();
                let mut hip_graph: *mut c_void = std::ptr::null_mut();
                let mut hip_exec: *mut c_void = std::ptr::null_mut();
                unsafe {
                    assert_eq!(end_cap(stream, &mut hip_graph), 0);
                    assert_eq!(inst_fn(&mut hip_exec, hip_graph, std::ptr::null_mut(), std::ptr::null_mut(), 0), 0);
                    for _ in 0..3 {
                        assert_eq!(launch_fn(hip_exec, stream), 0);
                    }
                }
                assert_eq!(vk.host_wait_count(), waits_cap, "captured MoE hipGraphLaunch must have 0 caller waits");
                hip.stream_synchronize(stream).unwrap();
                let mut y_cap = vec![0u8; hidden * 2];
                hip.download_bytes_async(&mut y_cap, dev_y.as_raw_ptr() as *const c_void, stream).unwrap();
                hip.stream_synchronize(stream).unwrap();
                assert_eq!(y_cap, first_y, "hipGraphLaunch 3x replay MoE output mismatch");
                unsafe {
                    let _ = exec_destroy(hip_exec);
                    let _ = graph_destroy(hip_graph);
                }
            }

            // HipDevice companion aux (`bias` + scalar `weight_scale`) under BOTH `LSI4_AUX_MEM_HIP_DEVICE`
            // and `LSI4_MEM_AUTO` on `rt` (`rt.hip == None`), verifying 0-ULP parity vs host aux.
            let dn_bias_h = gen_bf16(num_e * hidden);
            let dn_scale_h: [f32; 1] = [1.25f32];
            let (dev_dn_bias, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &dn_bias_h).unwrap();
            let (dev_dn_scale, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &dn_scale_h).unwrap();

            let aux_host = Lsi4AuxTensors {
                size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
                scale_dtype: LSI4_DTYPE_F32,
                scale_kind: LSI4_SCALE_SCALAR,
                bias_dtype: LSI4_DTYPE_BF16,
                scale_rows: 1,
                scale_cols: 1,
                aux_mem_flags: LSI4_AUX_MEM_INHERIT,
                weight_scale_ptr: dn_scale_h.as_ptr() as *const c_void,
                bias_ptr: dn_bias_h.as_ptr() as *const c_void,
                ..Default::default()
            };
            let gu_inp_host = Lsi4MoeProjInput {
                desc: &gu_desc,
                planes_ptr: gu_v3.payload.as_ptr() as *const c_void,
                planes_len: gu_v3.payload.len(),
                aux: None,
                mem_flags: LSI4_MEM_ALL_HOST,
            };
            let dn_inp_host_aux = Lsi4MoeProjInput {
                desc: &dn_desc,
                planes_ptr: dn_v3.payload.as_ptr() as *const c_void,
                planes_len: dn_v3.payload.len(),
                aux: Some(&aux_host),
                mem_flags: LSI4_MEM_ALL_HOST,
            };
            let plan_host_aux = rt
                .create_moe_experts_plan_stacked(gu_inp_host, gu_inp_host, dn_inp_host_aux)
                .expect("host Vulkan MoE plan with bias + scalar scale aux");
            let mut y_host_aux = vec![0u8; hidden * 2];
            rt.exec_moe_experts_plan(
                &plan_host_aux,
                x_h.as_ptr() as *const c_void,
                eids_h.as_ptr() as *const c_void,
                ews_h.as_ptr() as *const c_void,
                y_host_aux.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                top_k as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert_ne!(
                y_host_aux, first_y,
                "MoE bias + scalar scale aux must visibly change output"
            );

            for &(label, proj_mem_flags, aux_mem_flags, exec_mem_flags) in &[
                (
                    "LSI4_AUX_MEM_HIP_DEVICE",
                    LSI4_MEM_ALL_HIP_DEVICE,
                    LSI4_AUX_MEM_HIP_DEVICE,
                    LSI4_MEM_ALL_HIP_DEVICE,
                ),
                (
                    "LSI4_MEM_AUTO",
                    LSI4_MEM_AUTO,
                    LSI4_AUX_MEM_INHERIT,
                    LSI4_MEM_AUTO,
                ),
            ] {
                let aux_dev = Lsi4AuxTensors {
                    size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
                    scale_dtype: LSI4_DTYPE_F32,
                    scale_kind: LSI4_SCALE_SCALAR,
                    bias_dtype: LSI4_DTYPE_BF16,
                    scale_rows: 1,
                    scale_cols: 1,
                    aux_mem_flags,
                    weight_scale_ptr: dev_dn_scale.as_raw_ptr() as *const c_void,
                    bias_ptr: dev_dn_bias.as_raw_ptr() as *const c_void,
                    ..Default::default()
                };
                let gu_inp_case = Lsi4MoeProjInput {
                    desc: &gu_desc,
                    planes_ptr: dev_gu.as_raw_ptr() as *const c_void,
                    planes_len: gu_v3.payload.len(),
                    aux: None,
                    mem_flags: proj_mem_flags,
                };
                let dn_inp_case = Lsi4MoeProjInput {
                    desc: &dn_desc,
                    planes_ptr: dev_dn.as_raw_ptr() as *const c_void,
                    planes_len: dn_v3.payload.len(),
                    aux: Some(&aux_dev),
                    mem_flags: proj_mem_flags,
                };
                let d2h_aux_before = vk.dmabuf_d2h_bytes();
                let plan_dev_aux = rt
                    .create_moe_experts_plan_stacked(gu_inp_case, gu_inp_case, dn_inp_case)
                    .unwrap_or_else(|e| panic!("HipDevice MoE aux ({}) plan failed: {}", label, e));
                let d2h_aux_delta = vk.dmabuf_d2h_bytes().saturating_sub(d2h_aux_before);
                assert!(
                    d2h_aux_delta <= 4096,
                    "HipDevice MoE aux ({}) exceeded D2H budget: {} B",
                    label,
                    d2h_aux_delta
                );
                hip.memset_zero_async(dev_y.as_raw_ptr() as *mut c_void, hidden * 2, stream)
                    .unwrap();
                hip.stream_synchronize(stream).unwrap();
                let waits_aux = vk.host_wait_count();
                rt.exec_moe_experts_plan(
                    &plan_dev_aux,
                    dev_x.as_raw_ptr() as *const c_void,
                    dev_eids.as_raw_ptr() as *const c_void,
                    dev_ews.as_raw_ptr() as *const c_void,
                    dev_y.as_raw_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    1,
                    top_k as u32,
                    exec_mem_flags,
                    stream,
                )
                .unwrap_or_else(|e| panic!("HipDevice MoE aux ({}) exec failed: {}", label, e));
                assert_eq!(
                    vk.host_wait_count(),
                    waits_aux,
                    "HipDevice MoE aux ({}) must have 0 caller waits",
                    label
                );
                hip.stream_synchronize(stream).unwrap();
                let mut y_dev_aux = vec![0u8; hidden * 2];
                hip.download_bytes_async(&mut y_dev_aux, dev_y.as_raw_ptr() as *const c_void, stream)
                    .unwrap();
                hip.stream_synchronize(stream).unwrap();
                assert_eq!(
                    y_dev_aux, y_host_aux,
                    "HipDevice MoE aux ({}) 0-ULP mismatch",
                    label
                );
            }

            hip_moe_executed = true;
            unsafe {
                if let Some(destroy_fn) = hip.api_arc().stream_destroy {
                    let _ = destroy_fn(stream);
                }
            }
        }
        assert!(
            hip_moe_executed,
            "HipDevice MoE DMA-BUF + hipGraphLaunch + HipDevice aux block must execute"
        );
        eprintln!(
            "Phase V.5 MoE 30-replay zero-fill + c_abi_exports cache + HipDevice DMA-BUF/hipGraphLaunch + HipDevice aux: PASS (hip_moe_executed={})",
            hip_moe_executed
        );
    }

    #[test]
    fn test_vulkan_phase_v5_conv1d_2d_3d_parity_and_hip_dmabuf() {
        use crate::codec::{encode_tcas_v3, AccuracyMode, TcasV3EncodeSpec};
        use crate::common::disable_flags::DisabledDtypesMask;
        use crate::common::splitmix64_next;
        use crate::common::dtypes::{
            dtype_byte_len, DtypeCode, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32,
        };
        use crate::common::gpu_abi_layout::{
            Lsi4AuxTensors, Lsi4Conv3dShapeC, Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc,
            DESC_FLAG_STRICT, LSI4_AUX_MEM_HIP_DEVICE, LSI4_AUX_MEM_INHERIT, LSI4_BACKEND_CPU,
            LSI4_BACKEND_VULKAN, LSI4_CONV_PAD_ZERO, LSI4_MEM_ALL_HIP_DEVICE, LSI4_MEM_ALL_HOST,
        };
        use crate::runtime::Lsi4Runtime;

        let mut rt_vk_opts = Lsi4RuntimeOpts::default();
        rt_vk_opts.backend_pref = LSI4_BACKEND_VULKAN;
        rt_vk_opts.flags = 1;
        let Ok(rt_vk) = Lsi4Runtime::new(Some(&rt_vk_opts)) else {
            eprintln!("SKIP Phase V.5 Conv1d/2d/3d parity test: no Vulkan runtime");
            return;
        };
        assert!(
            rt_vk.hip.is_none(),
            "LSI4_BACKEND_VULKAN runtime must keep rt_vk.hip == None"
        );
        let hip = crate::backends::hip::HipBackend::new()
            .expect("standalone HipBackend for Phase V.5 HipDevice Conv DMA-BUF test");
        let mut hip_conv_executed_count = 0usize;
        let mut rt_cpu_opts = Lsi4RuntimeOpts::default();
        rt_cpu_opts.backend_pref = LSI4_BACKEND_CPU;
        rt_cpu_opts.flags = 0;
        let rt_cpu = Lsi4Runtime::new(Some(&rt_cpu_opts)).unwrap();

        let make_vals = |n: usize, dt: u8, seed: u64| -> Vec<u8> {
            let mut rng = seed;
            match dt {
                LSI4_DTYPE_BF16 => {
                    let v: Vec<u16> = (0..n)
                        .map(|_| {
                            let r = splitmix64_next(&mut rng);
                            ((((r >> 2) & 1) as u16) << 15)
                                | ((123u16 + (((r >> 8) as u16) % 3)) << 7)
                                | (((r >> 16) as u16) & 0x7F)
                        })
                        .collect();
                    bytemuck::cast_slice(&v).to_vec()
                }
                LSI4_DTYPE_F16 => {
                    let v: Vec<u16> = (0..n)
                        .map(|_| {
                            let r = splitmix64_next(&mut rng);
                            ((((r >> 2) & 1) as u16) << 15)
                                | ((12u16 + (((r >> 8) as u16) % 3)) << 10)
                                | (((r >> 16) as u16) & 0x3FF)
                        })
                        .collect();
                    bytemuck::cast_slice(&v).to_vec()
                }
                _ => {
                    let v: Vec<f32> = (0..n)
                        .map(|_| {
                            let r = splitmix64_next(&mut rng);
                            let bits = ((((r >> 2) & 1) as u32) << 31)
                                | ((124u32 + (((r >> 8) as u32) & 3)) << 23)
                                | (((r >> 16) as u32) & 0x7F_FFFF);
                            f32::from_bits(bits)
                        })
                        .collect();
                    bytemuck::cast_slice(&v).to_vec()
                }
            }
        };

        struct ConvCase {
            name: &'static str,
            shape: Lsi4Conv3dShapeC,
            compress: bool,
        }
        let cases = [
            // Conv1d groups=1
            ConvCase {
                name: "Conv1d_G1",
                shape: Lsi4Conv3dShapeC {
                    batch_size: 2, in_channels: 32, out_channels: 32, groups: 1,
                    d_in: 1, h_in: 1, w_in: 11, k_d: 1, k_h: 1, k_w: 3,
                    stride_d: 1, stride_h: 1, stride_w: 1, pad_d: 0, pad_h: 0, pad_w: 1,
                    dil_d: 1, dil_h: 1, dil_w: 1, padding_mode: LSI4_CONV_PAD_ZERO,
                },
                compress: true,
            },
            // Conv1d groups=16 (m_g = 16 -> grouped MoE path!)
            ConvCase {
                name: "Conv1d_G16",
                shape: Lsi4Conv3dShapeC {
                    batch_size: 2, in_channels: 256, out_channels: 256, groups: 16,
                    d_in: 1, h_in: 1, w_in: 9, k_d: 1, k_h: 1, k_w: 4,
                    stride_d: 1, stride_h: 1, stride_w: 1, pad_d: 0, pad_h: 0, pad_w: 1,
                    dil_d: 1, dil_h: 1, dil_w: 1, padding_mode: LSI4_CONV_PAD_ZERO,
                },
                compress: true,
            },
            // Conv2d stride/padding/dilation
            ConvCase {
                name: "Conv2d_StridePadDil",
                shape: Lsi4Conv3dShapeC {
                    batch_size: 2, in_channels: 16, out_channels: 32, groups: 1,
                    d_in: 1, h_in: 9, w_in: 10, k_d: 1, k_h: 3, k_w: 3,
                    stride_d: 1, stride_h: 2, stride_w: 1, pad_d: 0, pad_h: 1, pad_w: 2,
                    dil_d: 1, dil_h: 2, dil_w: 1, padding_mode: LSI4_CONV_PAD_ZERO,
                },
                compress: true,
            },
            // Conv2d depthwise [D, 1, K] Passthrough (m_g = 1, m_g % 16 != 0!)
            ConvCase {
                name: "Conv2d_Depthwise_Passthrough",
                shape: Lsi4Conv3dShapeC {
                    batch_size: 2, in_channels: 12, out_channels: 12, groups: 12,
                    d_in: 1, h_in: 7, w_in: 7, k_d: 1, k_h: 3, k_w: 3,
                    stride_d: 1, stride_h: 1, stride_w: 1, pad_d: 0, pad_h: 1, pad_w: 1,
                    dil_d: 1, dil_h: 1, dil_w: 1, padding_mode: LSI4_CONV_PAD_ZERO,
                },
                compress: false,
            },
            // Conv3d video patch_embed (stride == kernel, pad == 0, dil == 1)
            ConvCase {
                name: "Conv3d_VideoPatchEmbed",
                shape: Lsi4Conv3dShapeC {
                    batch_size: 1, in_channels: 3, out_channels: 32, groups: 1,
                    d_in: 4, h_in: 8, w_in: 8, k_d: 2, k_h: 4, k_w: 4,
                    stride_d: 2, stride_h: 4, stride_w: 4, pad_d: 0, pad_h: 0, pad_w: 0,
                    dil_d: 1, dil_h: 1, dil_w: 1, padding_mode: LSI4_CONV_PAD_ZERO,
                },
                compress: true,
            },
        ];

        for &(dt_name, dt_u8, dc) in &[
            ("BF16", LSI4_DTYPE_BF16, DtypeCode::BF16),
            ("FP16", LSI4_DTYPE_F16, DtypeCode::F16),
            ("FP32", LSI4_DTYPE_F32, DtypeCode::F32),
        ] {
            for (ci, case) in cases.iter().enumerate() {
                let s = &case.shape;
                let k_patch = ((s.in_channels / s.groups) * s.k_d * s.k_h * s.k_w) as usize;
                let c_out = s.out_channels as usize;
                let w_raw = make_vals(c_out * k_patch, dt_u8, 0x9000 + (ci as u64) * 97 + dt_u8 as u64);
                let payload = if case.compress {
                    encode_tcas_v3(
                        &TcasV3EncodeSpec {
                            native_dtype: dc,
                            role: TensorRole::LinearWeight2D,
                            accuracy_mode: AccuracyMode::from_u8(1).unwrap(),
                            m_rows: c_out as u32,
                            k_cols: k_patch as u32,
                            num_experts: 1,
                            disabled_dtypes: DisabledDtypesMask::default(),
                            bitwise_strict: dc == DtypeCode::F32,
                            ..Default::default()
                        },
                        &w_raw,
                    )
                    .unwrap()
                    .payload
                } else {
                    w_raw.clone()
                };
                let desc = TensorRuntimeDesc {
                    m_rows: c_out as u32,
                    k_cols: k_patch as u32,
                    num_experts: 1,
                    native_dtype: dt_u8,
                    role: TensorRole::GenericNd as u8,
                    tier_mask: 0xFF,
                    flags: if dt_u8 == LSI4_DTYPE_F32 { DESC_FLAG_STRICT } else { 0 },
                    tensor_scale_s2: 1.0,
                    post_scale_f32: 1.0,
                    input_scale_f32: 1.0,
                    ..Default::default()
                };
                let d_out = (s.d_in + 2 * s.pad_d - s.dil_d * (s.k_d - 1) - 1) / s.stride_d + 1;
                let h_out = (s.h_in + 2 * s.pad_h - s.dil_h * (s.k_h - 1) - 1) / s.stride_h + 1;
                let w_out = (s.w_in + 2 * s.pad_w - s.dil_w * (s.k_w - 1) - 1) / s.stride_w + 1;
                let x_elems = (s.batch_size * s.in_channels * s.d_in * s.h_in * s.w_in) as usize;
                let y_elems = (s.batch_size * s.out_channels * d_out * h_out * w_out) as usize;
                let x_bytes = make_vals(x_elems, dt_u8, 0x9900 + ci as u64);
                let y_len = dtype_byte_len(dt_u8, y_elems);

                let vk_plan = rt_vk
                    .create_conv_plan(&desc, payload.as_ptr() as *const c_void, payload.len(), None, s, LSI4_MEM_ALL_HOST)
                    .unwrap();
                let cpu_plan = rt_cpu
                    .create_conv_plan(&desc, payload.as_ptr() as *const c_void, payload.len(), None, s, LSI4_MEM_ALL_HOST)
                    .unwrap();
                let mut y_vk = vec![0u8; y_len];
                let mut y_cpu = vec![0u8; y_len];
                rt_vk.exec_conv_plan(&vk_plan, x_bytes.as_ptr() as *const c_void, y_vk.as_mut_ptr() as *mut c_void, dt_u8, dt_u8, s.batch_size, s.d_in, s.h_in, s.w_in, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                rt_cpu.exec_conv_plan(&cpu_plan, x_bytes.as_ptr() as *const c_void, y_cpu.as_mut_ptr() as *mut c_void, dt_u8, dt_u8, s.batch_size, s.d_in, s.h_in, s.w_in, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                assert_eq!(y_vk, y_cpu, "Conv 0-ULP mismatch for {} {}", case.name, dt_name);

                // Live HipDevice DMA-BUF + zero bulk D2H + zero caller waits for BF16 Conv1d_G16 & Conv2d_StridePadDil
                // (plus HipDevice bias aux on Conv2d_StridePadDil with rt_vk.hip == None!).
                if dt_u8 == LSI4_DTYPE_BF16 && matches!(case.name, "Conv1d_G16" | "Conv2d_StridePadDil") {
                    let vk = rt_vk.vulkan.as_ref().unwrap();
                    let (dev_w, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &payload).unwrap();
                    let (dev_x, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &x_bytes).unwrap();
                    let dev_y = crate::backends::hip::HipBuffer::<u8>::alloc_raw(&hip.api, y_len).unwrap();
                    let (bias_host_opt, dev_bias_opt, y_expected_dev) = if case.name == "Conv2d_StridePadDil" {
                        let b_h = make_vals(c_out, dt_u8, 0xA5A5_1234);
                        let (db, _) = crate::backends::hip::HipBuffer::upload_raw(&hip.api, &b_h).unwrap();
                        let aux_cpu = Lsi4AuxTensors {
                            size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
                            bias_dtype: dt_u8,
                            aux_mem_flags: LSI4_AUX_MEM_INHERIT,
                            bias_ptr: b_h.as_ptr() as *const c_void,
                            ..Default::default()
                        };
                        let cpu_plan_b = rt_cpu
                            .create_conv_plan(&desc, payload.as_ptr() as *const c_void, payload.len(), Some(&aux_cpu), s, LSI4_MEM_ALL_HOST)
                            .unwrap();
                        let mut y_cpu_b = vec![0u8; y_len];
                        rt_cpu.exec_conv_plan(&cpu_plan_b, x_bytes.as_ptr() as *const c_void, y_cpu_b.as_mut_ptr() as *mut c_void, dt_u8, dt_u8, s.batch_size, s.d_in, s.h_in, s.w_in, LSI4_MEM_ALL_HOST, std::ptr::null_mut()).unwrap();
                        assert_ne!(y_cpu_b, y_cpu, "Conv2d_StridePadDil bias aux must visibly change output");
                        (Some(b_h), Some(db), y_cpu_b)
                    } else {
                        (None, None, y_cpu.clone())
                    };
                    let aux_dev_opt = dev_bias_opt.as_ref().map(|db| Lsi4AuxTensors {
                        size_bytes: std::mem::size_of::<Lsi4AuxTensors>() as u32,
                        bias_dtype: dt_u8,
                        aux_mem_flags: LSI4_AUX_MEM_HIP_DEVICE,
                        bias_ptr: db.as_raw_ptr() as *const c_void,
                        ..Default::default()
                    });
                    let _keep_bias_host = bias_host_opt;
                    let d2h_before = vk.dmabuf_d2h_bytes();
                    let dev_plan = rt_vk
                        .create_conv_plan(&desc, dev_w.as_raw_ptr() as *const c_void, payload.len(), aux_dev_opt.as_ref(), s, LSI4_MEM_ALL_HIP_DEVICE)
                        .unwrap();
                    let d2h_delta = vk.dmabuf_d2h_bytes().saturating_sub(d2h_before);
                    assert!(
                        d2h_delta <= 4096,
                        "HipDevice Conv {} must perform 0 bulk Plane-A D2H (got {} B)",
                        case.name, d2h_delta
                    );
                    let mut stream: *mut c_void = std::ptr::null_mut();
                    unsafe {
                        assert_eq!(
                            (hip.api_arc().stream_create_with_flags.unwrap())(&mut stream, 1),
                            0
                        );
                    }
                    let waits_before = vk.host_wait_count();
                    rt_vk.exec_conv_plan(&dev_plan, dev_x.as_raw_ptr() as *const c_void, dev_y.as_raw_ptr() as *mut c_void, dt_u8, dt_u8, s.batch_size, s.d_in, s.h_in, s.w_in, LSI4_MEM_ALL_HIP_DEVICE, stream).unwrap();
                    assert_eq!(vk.host_wait_count(), waits_before, "HipDevice Conv {} must have 0 caller waits", case.name);
                    hip.stream_synchronize(stream).unwrap();
                    let mut y_dev = vec![0u8; y_len];
                    hip.download_bytes_async(&mut y_dev, dev_y.as_raw_ptr() as *const c_void, stream).unwrap();
                    hip.stream_synchronize(stream).unwrap();
                    assert_eq!(y_dev, y_expected_dev, "HipDevice Conv {} 0-ULP mismatch", case.name);
                    hip_conv_executed_count += 1;
                    unsafe {
                        if let Some(destroy_fn) = hip.api_arc().stream_destroy {
                            let _ = destroy_fn(stream);
                        }
                    }
                }
            }
        }
        assert_eq!(
            hip_conv_executed_count, 2,
            "Phase V.5 Conv HipDevice DMA-BUF block must execute on both Conv1d_G16 and Conv2d_StridePadDil"
        );
        eprintln!(
            "Phase V.5 Conv1d (G=1,G=16) / Conv2d (stride/pad/dil + depthwise Passthrough + HipDevice bias aux) / Conv3d (patch_embed) + HipDevice DMA-BUF: PASS (0-ULP, hip_conv_executed_count={})",
            hip_conv_executed_count
        );
    }

    #[test]
    fn test_vulkan_phase_v5_cold_l3_moe_and_conv_gate() {
        let Ok(vk) = VulkanBackend::new() else {
            eprintln!("SKIP Phase V.5 Cold-L3 MoE & Conv gate: no Vulkan device");
            return;
        };
        let report =
            crate::verification::backend_bench_runner::run_vulkan_cold_l3_moe_and_conv_gate(&vk)
                .expect("run_vulkan_cold_l3_moe_and_conv_gate");
        eprintln!(
            "=== Vulkan Phase V.5 Cold-L3 MoE & Conv Gate ({}) | warmup={:.1}ms | ring>={}MiB | windows={} ===",
            report.device_summary,
            report.warmup_ms,
            report.eviction_ring_min_bytes / (1024 * 1024),
            report.paired_windows
        );
        eprintln!(
            "{:>2} | {:<45} | {:>10} | {:>10} | {:>6} | {:>8} | {:>8} | {:>6} | {:>5} | {}",
            "#", "Shape", "BitLockB", "NativeB", "Save%", "BL_us", "Nat_us", "Spdup", "0ULP", "Pass"
        );
        for r in &report.rows {
            eprintln!(
                "{:>2} | {:<45} | {:>10} | {:>10} | {:>5.1}% | {:>8.1} | {:>8.1} | {:>5.2}x | {:>5} | {}",
                r.index,
                r.name,
                r.stored_bytes,
                r.native_bytes,
                r.bytes_saving_pct,
                r.bitlock_us,
                r.native_us,
                r.speedup,
                if r.zero_ulp_exact { "YES" } else { "NO" },
                if r.passed { "PASS" } else { "FAIL" }
            );
        }
        assert!(
            report.all_passed,
            "Phase V.5 Cold-L3 MoE & Conv gate failed! See table above."
        );
    }

    #[test]
    fn test_vulkan_phase_v55a_backbone_shaders_parity() {
        let profiles: &[(&str, VulkanProfileOverrides)] = &[
            (
                "Profile_Full_sg32",
                VulkanProfileOverrides {
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(32),
                    ..Default::default()
                },
            ),
            (
                "Profile_Core13_sg32",
                VulkanProfileOverrides {
                    force_storage: Some(VulkanStorageProfile::Core13),
                    force_subgroup_size: Some(32),
                    ..Default::default()
                },
            ),
            (
                "Profile_Full_sg64",
                VulkanProfileOverrides {
                    force_storage: Some(VulkanStorageProfile::Full),
                    force_subgroup_size: Some(64),
                    ..Default::default()
                },
            ),
        ];

        let mut tested_profiles = 0usize;
        let mut lcg_state = 0x1234_5678_9ABC_DEF0u64;
        let mut next_f32 = |scale: f32| -> f32 {
            lcg_state = lcg_state
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            let u = ((lcg_state >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 2.0 - 1.0) * scale
        };

        let run_graph = |vk: &VulkanBackend,
                         rec: &mut dyn FnMut(&mut VulkanCommandGraph) -> Result<(), String>|
         -> Result<(), String> {
            let mut graph = vk.create_reusable_graph()?;
            graph.begin(false)?;
            rec(&mut graph)?;
            graph.end()?;
            let _ = vk.submit_graph_and_wait(&graph)?;
            Ok(())
        };

        let read_f32s = |vk: &VulkanBackend, buf: &VulkanDeviceBuffer, n: usize| -> Vec<f32> {
            let mut out = vec![0.0f32; n];
            vk.readback_into(buf, &mut out).unwrap();
            out
        };
        let read_u32s = |vk: &VulkanBackend, buf: &VulkanDeviceBuffer, n: usize| -> Vec<u32> {
            let mut out = vec![0u32; n];
            vk.readback_into(buf, &mut out).unwrap();
            out
        };
        let f32_to_bf16 = |v: f32| -> u16 {
            let u = v.to_bits();
            (((u.wrapping_add(0x7FFFu32).wrapping_add((u >> 16) & 1)) >> 16) & 0xFFFF) as u16
        };
        let bf16_to_f32 = |h: u16| -> f32 { f32::from_bits((h as u32) << 16) };
        let erf_ref = |x: f64| -> f64 {
            let ax = x.abs();
            if ax >= 6.0 {
                return if x < 0.0 { -1.0 } else { 1.0 };
            }
            let t = 1.0 / (1.0 + 0.3275911 * ax);
            let poly = t
                * (0.254829592
                    + t * (-0.284496736
                        + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
            let r = 1.0 - poly * (-ax * ax).exp();
            if x < 0.0 { -r } else { r }
        };

        for &(label, overrides) in profiles {
            let Ok(vk) = VulkanBackend::new_with_overrides(overrides) else {
                eprintln!("SKIP Phase V.55A backbone parity ({}): device/profile unsupported", label);
                continue;
            };
            tested_profiles += 1;

            // 1. RMSNorm (F32 + BF16, hidden [4, 300] non-pow2 + Gemma +1 weight flag)
            {
                let (n, d, eps) = (4usize, 300usize, 1e-5f32);
                let x: Vec<f32> = (0..n * d).map(|_| next_f32(1.5)).collect();
                let w: Vec<f32> = (0..d).map(|_| next_f32(1.0)).collect();
                let bx = vk.create_ro_bytes_padded("bb_rms_x", bytemuck::cast_slice(&x)).unwrap();
                let bw = vk.create_ro_bytes_padded("bb_rms_w", bytemuck::cast_slice(&w)).unwrap();
                let by = vk.create_rw_zero_buf("bb_rms_y", n * d * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_rmsnorm(
                        g,
                        VulkanBackend::buf_binding(&bx),
                        VulkanBackend::buf_binding(&bw),
                        VulkanBackend::buf_binding(&by),
                        n as u32,
                        d as u32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        1, // add_one_weight
                        eps,
                        0,
                    )
                })
                .unwrap();
                let got = read_f32s(&vk, &by, n * d);
                for r in 0..n {
                    let sq: f64 = (0..d).map(|j| (x[r * d + j] as f64).powi(2)).sum();
                    let inv = 1.0 / (sq / (d as f64) + eps as f64).sqrt();
                    for j in 0..d {
                        let exp = (x[r * d + j] as f64) * inv * (w[j] as f64 + 1.0);
                        let err = (got[r * d + j] as f64 - exp).abs();
                        assert!(err < 1e-5, "{label} RMSNorm F32 mismatch at ({r},{j}): err={err}");
                    }
                }
                // BF16 output RNE check (also exercises odd/even wait-free atomic u16 store)
                let x_bf: Vec<u16> = x.iter().map(|&v| f32_to_bf16(v)).collect();
                let w_bf: Vec<u16> = w.iter().map(|&v| f32_to_bf16(v)).collect();
                let bx_bf = vk.create_ro_bytes_padded("bb_rms_xbf", bytemuck::cast_slice(&x_bf)).unwrap();
                let bw_bf = vk.create_ro_bytes_padded("bb_rms_wbf", bytemuck::cast_slice(&w_bf)).unwrap();
                let by_bf = vk.create_rw_zero_buf("bb_rms_ybf", n * d * 2 + 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_rmsnorm(
                        g,
                        VulkanBackend::buf_binding(&bx_bf),
                        VulkanBackend::buf_binding(&bw_bf),
                        VulkanBackend::buf_binding(&by_bf),
                        n as u32,
                        d as u32,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        0,
                        eps,
                        0,
                    )
                })
                .unwrap();
                let mut bf_bytes = vec![0u8; n * d * 2];
                vk.readback_into(&by_bf, &mut bf_bytes).unwrap();
                let got_bf = bytemuck::cast_slice::<u8, u16>(&bf_bytes);
                for r in 0..n {
                    let sq: f64 = (0..d).map(|j| (bf16_to_f32(x_bf[r * d + j]) as f64).powi(2)).sum();
                    let inv = 1.0 / (sq / (d as f64) + eps as f64).sqrt();
                    for j in 0..d {
                        let exp = (bf16_to_f32(x_bf[r * d + j]) as f64) * inv * (bf16_to_f32(w_bf[j]) as f64);
                        let err = (bf16_to_f32(got_bf[r * d + j]) as f64 - exp).abs();
                        assert!(err < 0.02 + 0.01 * exp.abs(), "{label} RMSNorm BF16 mismatch ({r},{j}): err={err}");
                    }
                }
            }

            // 2. LayerNorm (GPTNeoX, [4, 300] with bias)
            {
                let (n, d, eps) = (4usize, 300usize, 1e-5f32);
                let x: Vec<f32> = (0..n * d).map(|_| next_f32(2.0)).collect();
                let w: Vec<f32> = (0..d).map(|_| next_f32(1.0)).collect();
                let b: Vec<f32> = (0..d).map(|_| next_f32(0.5)).collect();
                let bx = vk.create_ro_bytes_padded("bb_ln_x", bytemuck::cast_slice(&x)).unwrap();
                let bw = vk.create_ro_bytes_padded("bb_ln_w", bytemuck::cast_slice(&w)).unwrap();
                let bb = vk.create_ro_bytes_padded("bb_ln_b", bytemuck::cast_slice(&b)).unwrap();
                let by = vk.create_rw_zero_buf("bb_ln_y", n * d * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_layernorm(
                        g,
                        VulkanBackend::buf_binding(&bx),
                        VulkanBackend::buf_binding(&bw),
                        Some(VulkanBackend::buf_binding(&bb)),
                        VulkanBackend::buf_binding(&by),
                        n as u32,
                        d as u32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        LSI4_DTYPE_F32,
                        eps,
                        0,
                    )
                })
                .unwrap();
                let got = read_f32s(&vk, &by, n * d);
                for r in 0..n {
                    let mean: f64 = (0..d).map(|j| x[r * d + j] as f64).sum::<f64>() / (d as f64);
                    let var: f64 = (0..d).map(|j| (x[r * d + j] as f64 - mean).powi(2)).sum::<f64>() / (d as f64);
                    let inv = 1.0 / (var + eps as f64).sqrt();
                    for j in 0..d {
                        let exp = (x[r * d + j] as f64 - mean) * inv * (w[j] as f64) + (b[j] as f64);
                        let err = (got[r * d + j] as f64 - exp).abs();
                        assert!(err < 1e-5, "{label} LayerNorm mismatch ({r},{j}): err={err}");
                    }
                }
            }

            // 3. RoPE Split Q/K/V + StaticCache (GPU seq_pos_buf[0] = 5)
            {
                let (n, hq, hkv, hd, rdim, max_s, pos0) = (3usize, 4usize, 2usize, 64usize, 64usize, 32usize, 5u32);
                let theta = 10000.0f32;
                let q_in: Vec<f32> = (0..n * hq * hd).map(|_| next_f32(1.0)).collect();
                let k_in: Vec<f32> = (0..n * hkv * hd).map(|_| next_f32(1.0)).collect();
                let v_in: Vec<f32> = (0..n * hkv * hd).map(|_| next_f32(1.0)).collect();
                let b_qi = vk.create_ro_bytes_padded("bb_r_qi", bytemuck::cast_slice(&q_in)).unwrap();
                let b_ki = vk.create_ro_bytes_padded("bb_r_ki", bytemuck::cast_slice(&k_in)).unwrap();
                let b_vi = vk.create_ro_bytes_padded("bb_r_vi", bytemuck::cast_slice(&v_in)).unwrap();
                let b_pos = vk.create_ro_bytes_padded("bb_r_pos", bytemuck::cast_slice(&[pos0])).unwrap();
                let b_qo = vk.create_rw_zero_buf("bb_r_qo", n * hq * hd * 4).unwrap();
                let b_kc = vk.create_rw_zero_buf("bb_r_kc", hkv * max_s * hd * 4).unwrap();
                let b_vc = vk.create_rw_zero_buf("bb_r_vc", hkv * max_s * hd * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_rope_split_qkv_cache(
                        g,
                        VulkanBackend::buf_binding(&b_qi),
                        VulkanBackend::buf_binding(&b_ki),
                        VulkanBackend::buf_binding(&b_vi),
                        VulkanBackend::buf_binding(&b_pos),
                        VulkanBackend::buf_binding(&b_qo),
                        VulkanBackend::buf_binding(&b_kc),
                        VulkanBackend::buf_binding(&b_vc),
                        n as u32, hq as u32, hkv as u32, hd as u32, rdim as u32, max_s as u32,
                        LSI4_DTYPE_F32, LSI4_DTYPE_F32, 0, theta, 1.0, 0,
                    )
                }).unwrap();
                let got_q = read_f32s(&vk, &b_qo, n * hq * hd);
                let got_kc = read_f32s(&vk, &b_kc, hkv * max_s * hd);
                let got_vc = read_f32s(&vk, &b_vc, hkv * max_s * hd);
                for t in 0..n {
                    let pos = (pos0 as usize + t) as f64;
                    for h in 0..hq {
                        for i in 0..(rdim / 2) {
                            let inv = (theta as f64).powf(-(2.0 * i as f64) / (rdim as f64));
                            let (s, c) = (pos * inv).sin_cos();
                            let b = (t * hq + h) * hd;
                            let (x1, x2) = (q_in[b + i] as f64, q_in[b + i + rdim / 2] as f64);
                            assert!((got_q[b + i] as f64 - (x1 * c - x2 * s)).abs() < 1e-5, "{label} RoPE Q1");
                            assert!((got_q[b + i + rdim / 2] as f64 - (x2 * c + x1 * s)).abs() < 1e-5, "{label} RoPE Q2");
                        }
                    }
                    for h in 0..hkv {
                        let cb = (h * max_s + pos0 as usize + t) * hd;
                        let ib = (t * hkv + h) * hd;
                        for d in 0..hd {
                            assert!((got_vc[cb + d] - v_in[ib + d]).abs() < 1e-6, "{label} RoPE V copy");
                        }
                        for i in 0..(rdim / 2) {
                            let inv = (theta as f64).powf(-(2.0 * i as f64) / (rdim as f64));
                            let (s, c) = (pos * inv).sin_cos();
                            let (k1, k2) = (k_in[ib + i] as f64, k_in[ib + i + rdim / 2] as f64);
                            assert!((got_kc[cb + i] as f64 - (k1 * c - k2 * s)).abs() < 1e-5, "{label} RoPE K1");
                            assert!((got_kc[cb + i + rdim / 2] as f64 - (k2 * c + k1 * s)).abs() < 1e-5, "{label} RoPE K2");
                        }
                    }
                }
            }

            // 4. RoPE GPTNeoX Interleaved QKV + Partial RoPE (rotary_dim=16, head_dim=64)
            {
                let (n, nh, hd, rdim, max_s, pos0) = (2usize, 4usize, 64usize, 16usize, 16usize, 3u32);
                let theta = 10000.0f32;
                let qkv: Vec<f32> = (0..n * nh * 3 * hd).map(|_| next_f32(1.0)).collect();
                let b_qkv = vk.create_ro_bytes_padded("bb_gn_qkv", bytemuck::cast_slice(&qkv)).unwrap();
                let b_pos = vk.create_ro_bytes_padded("bb_gn_pos", bytemuck::cast_slice(&[pos0])).unwrap();
                let b_qo = vk.create_rw_zero_buf("bb_gn_qo", n * nh * hd * 4).unwrap();
                let b_kc = vk.create_rw_zero_buf("bb_gn_kc", nh * max_s * hd * 4).unwrap();
                let b_vc = vk.create_rw_zero_buf("bb_gn_vc", nh * max_s * hd * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_rope_gptneox_qkv_cache(
                        g,
                        VulkanBackend::buf_binding(&b_qkv),
                        VulkanBackend::buf_binding(&b_pos),
                        VulkanBackend::buf_binding(&b_qo),
                        VulkanBackend::buf_binding(&b_kc),
                        VulkanBackend::buf_binding(&b_vc),
                        n as u32, nh as u32, hd as u32, rdim as u32, max_s as u32,
                        LSI4_DTYPE_F32, LSI4_DTYPE_F32, 0, theta, 1.0, 0,
                    )
                }).unwrap();
                let got_q = read_f32s(&vk, &b_qo, n * nh * hd);
                let got_kc = read_f32s(&vk, &b_kc, nh * max_s * hd);
                let got_vc = read_f32s(&vk, &b_vc, nh * max_s * hd);
                for t in 0..n {
                    let pos = (pos0 as usize + t) as f64;
                    for h in 0..nh {
                        let qb = (t * nh + h) * 3 * hd;
                        let qo = (t * nh + h) * hd;
                        let cb = (h * max_s + pos0 as usize + t) * hd;
                        for i in 0..(rdim / 2) {
                            let inv = (theta as f64).powf(-(2.0 * i as f64) / (rdim as f64));
                            let (s, c) = (pos * inv).sin_cos();
                            let (q1, q2) = (qkv[qb + i] as f64, qkv[qb + i + rdim / 2] as f64);
                            assert!((got_q[qo + i] as f64 - (q1 * c - q2 * s)).abs() < 1e-5, "{label} GPTNeoX Q rot");
                            let (k1, k2) = (qkv[qb + hd + i] as f64, qkv[qb + hd + i + rdim / 2] as f64);
                            assert!((got_kc[cb + i] as f64 - (k1 * c - k2 * s)).abs() < 1e-5, "{label} GPTNeoX K rot");
                        }
                        for d in rdim..hd {
                            assert!((got_q[qo + d] - qkv[qb + d]).abs() < 1e-6, "{label} GPTNeoX Q tail");
                            assert!((got_kc[cb + d] - qkv[qb + hd + d]).abs() < 1e-6, "{label} GPTNeoX K tail");
                        }
                        for d in 0..hd {
                            assert!((got_vc[cb + d] - qkv[qb + 2 * hd + d]).abs() < 1e-6, "{label} GPTNeoX V");
                        }
                    }
                }
            }

            // 5. Attention Decode N=1 Online-Softmax GQA (kv_len=300 > WG=256/128 multi-tile!)
            {
                let (hq, hkv, hd, max_s, seq_pos) = (4usize, 2usize, 64usize, 320usize, 299u32);
                let kv_len = (seq_pos + 1) as usize;
                let scale = 1.0f32 / (hd as f32).sqrt();
                let q: Vec<f32> = (0..hq * hd).map(|_| next_f32(0.8)).collect();
                let kc: Vec<f32> = (0..hkv * max_s * hd).map(|_| next_f32(0.8)).collect();
                let vc: Vec<f32> = (0..hkv * max_s * hd).map(|_| next_f32(0.8)).collect();
                let b_q = vk.create_ro_bytes_padded("bb_ad_q", bytemuck::cast_slice(&q)).unwrap();
                let b_k = vk.create_ro_bytes_padded("bb_ad_k", bytemuck::cast_slice(&kc)).unwrap();
                let b_v = vk.create_ro_bytes_padded("bb_ad_v", bytemuck::cast_slice(&vc)).unwrap();
                let b_pos = vk.create_ro_bytes_padded("bb_ad_p", bytemuck::cast_slice(&[seq_pos])).unwrap();
                let b_o = vk.create_rw_zero_buf("bb_ad_o", hq * hd * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_attn_decode_n1_gqa(
                        g,
                        VulkanBackend::buf_binding(&b_q),
                        VulkanBackend::buf_binding(&b_k),
                        VulkanBackend::buf_binding(&b_v),
                        VulkanBackend::buf_binding(&b_pos),
                        VulkanBackend::buf_binding(&b_o),
                        hq as u32, hkv as u32, hd as u32, max_s as u32,
                        LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, 0, scale, 0,
                    )
                }).unwrap();
                let got = read_f32s(&vk, &b_o, hq * hd);
                for h in 0..hq {
                    let hk = h / (hq / hkv);
                    let mut scores = vec![0.0f64; kv_len];
                    let mut m = f64::NEG_INFINITY;
                    for p in 0..kv_len {
                        let mut dot = 0.0f64;
                        for d in 0..hd {
                            dot += (q[h * hd + d] as f64) * (kc[(hk * max_s + p) * hd + d] as f64);
                        }
                        scores[p] = dot * (scale as f64);
                        m = m.max(scores[p]);
                    }
                    let sum: f64 = scores.iter().map(|&s| (s - m).exp()).sum();
                    for d in 0..hd {
                        let mut acc = 0.0f64;
                        for p in 0..kv_len {
                            acc += ((scores[p] - m).exp() / sum) * (vc[(hk * max_s + p) * hd + d] as f64);
                        }
                        assert!((got[h * hd + d] as f64 - acc).abs() < 1e-5, "{label} Attn N=1 mismatch h={h} d={d}");
                    }
                }
            }

            // 6. Attention Batched: Causal Prefill (StaticCache) + Bidirectional (standalone Q/K/V)
            {
                let (nq, hq, hkv, hd, max_s, base_pos) = (5usize, 4usize, 2usize, 64usize, 32usize, 7u32);
                let scale = 1.0f32 / (hd as f32).sqrt();
                let q: Vec<f32> = (0..nq * hq * hd).map(|_| next_f32(0.7)).collect();
                let kc: Vec<f32> = (0..hkv * max_s * hd).map(|_| next_f32(0.7)).collect();
                let vc: Vec<f32> = (0..hkv * max_s * hd).map(|_| next_f32(0.7)).collect();
                let b_q = vk.create_ro_bytes_padded("bb_ac_q", bytemuck::cast_slice(&q)).unwrap();
                let b_k = vk.create_ro_bytes_padded("bb_ac_k", bytemuck::cast_slice(&kc)).unwrap();
                let b_v = vk.create_ro_bytes_padded("bb_ac_v", bytemuck::cast_slice(&vc)).unwrap();
                let b_pos = vk.create_ro_bytes_padded("bb_ac_p", bytemuck::cast_slice(&[base_pos])).unwrap();
                let b_o = vk.create_rw_zero_buf("bb_ac_o", nq * hq * hd * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_attn_batched(
                        g,
                        VulkanBackend::buf_binding(&b_q),
                        VulkanBackend::buf_binding(&b_k),
                        VulkanBackend::buf_binding(&b_v),
                        VulkanBackend::buf_binding(&b_pos),
                        VulkanBackend::buf_binding(&b_o),
                        nq as u32, max_s as u32, hq as u32, hkv as u32, hd as u32, max_s as u32,
                        LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, 1, scale, 0, // is_causal=1
                    )
                }).unwrap();
                let got = read_f32s(&vk, &b_o, nq * hq * hd);
                for qt in 0..nq {
                    let kv_len = base_pos as usize + qt + 1;
                    for h in 0..hq {
                        let hk = h / (hq / hkv);
                        let mut scores = vec![0.0f64; kv_len];
                        let mut m = f64::NEG_INFINITY;
                        for p in 0..kv_len {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += (q[(qt * hq + h) * hd + d] as f64) * (kc[(hk * max_s + p) * hd + d] as f64);
                            }
                            scores[p] = dot * (scale as f64);
                            m = m.max(scores[p]);
                        }
                        let sum: f64 = scores.iter().map(|&s| (s - m).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for p in 0..kv_len {
                                acc += ((scores[p] - m).exp() / sum) * (vc[(hk * max_s + p) * hd + d] as f64);
                            }
                            assert!((got[(qt * hq + h) * hd + d] as f64 - acc).abs() < 1e-5, "{label} Attn Causal mismatch");
                        }
                    }
                }
                // Bidirectional (is_causal=0, kv_layout_interleaved=1)
                let (ns, nh_b) = (6usize, 4usize);
                let qb: Vec<f32> = (0..ns * nh_b * hd).map(|_| next_f32(0.7)).collect();
                let kb: Vec<f32> = (0..ns * nh_b * hd).map(|_| next_f32(0.7)).collect();
                let vb: Vec<f32> = (0..ns * nh_b * hd).map(|_| next_f32(0.7)).collect();
                let b_qb = vk.create_ro_bytes_padded("bb_ab_q", bytemuck::cast_slice(&qb)).unwrap();
                let b_kb = vk.create_ro_bytes_padded("bb_ab_k", bytemuck::cast_slice(&kb)).unwrap();
                let b_vb = vk.create_ro_bytes_padded("bb_ab_v", bytemuck::cast_slice(&vb)).unwrap();
                let b_ob = vk.create_rw_zero_buf("bb_ab_o", ns * nh_b * hd * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_attn_batched(
                        g,
                        VulkanBackend::buf_binding(&b_qb),
                        VulkanBackend::buf_binding(&b_kb),
                        VulkanBackend::buf_binding(&b_vb),
                        VulkanBackend::buf_binding(&b_pos),
                        VulkanBackend::buf_binding(&b_ob),
                        ns as u32, ns as u32, nh_b as u32, nh_b as u32, hd as u32, ns as u32,
                        LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, 2, scale, 0, // is_causal=0, interleaved=1
                    )
                }).unwrap();
                let got_b = read_f32s(&vk, &b_ob, ns * nh_b * hd);
                for qt in 0..ns {
                    for h in 0..nh_b {
                        let mut scores = vec![0.0f64; ns];
                        let mut m = f64::NEG_INFINITY;
                        for p in 0..ns {
                            let mut dot = 0.0f64;
                            for d in 0..hd {
                                dot += (qb[(qt * nh_b + h) * hd + d] as f64) * (kb[(p * nh_b + h) * hd + d] as f64);
                            }
                            scores[p] = dot * (scale as f64);
                            m = m.max(scores[p]);
                        }
                        let sum: f64 = scores.iter().map(|&s| (s - m).exp()).sum();
                        for d in 0..hd {
                            let mut acc = 0.0f64;
                            for p in 0..ns {
                                acc += ((scores[p] - m).exp() / sum) * (vb[(p * nh_b + h) * hd + d] as f64);
                            }
                            assert!((got_b[(qt * nh_b + h) * hd + d] as f64 - acc).abs() < 1e-5, "{label} Attn Bi mismatch");
                        }
                    }
                }
            }

            // 7. SwiGLU (+ optional shared_gate), GELU (erf & tanh), and Residual/Fusion (all 6 ops)
            {
                let (rows, d) = (4usize, 77usize);
                let tot = rows * d;
                let g_v: Vec<f32> = (0..tot).map(|_| next_f32(3.0)).collect();
                let u_v: Vec<f32> = (0..tot).map(|_| next_f32(2.0)).collect();
                let sg_v: Vec<f32> = (0..rows).map(|_| next_f32(2.0)).collect();
                let bg = vk.create_ro_bytes_padded("bb_sw_g", bytemuck::cast_slice(&g_v)).unwrap();
                let bu = vk.create_ro_bytes_padded("bb_sw_u", bytemuck::cast_slice(&u_v)).unwrap();
                let bsg = vk.create_ro_bytes_padded("bb_sw_sg", bytemuck::cast_slice(&sg_v)).unwrap();
                let bo = vk.create_rw_zero_buf("bb_sw_o", tot * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_swiglu_mul(
                        g,
                        VulkanBackend::buf_binding(&bg),
                        VulkanBackend::buf_binding(&bu),
                        Some(VulkanBackend::buf_binding(&bsg)),
                        VulkanBackend::buf_binding(&bo),
                        tot as u32, d as u32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, LSI4_DTYPE_F32,
                    )
                }).unwrap();
                let got_sw = read_f32s(&vk, &bo, tot);
                for i in 0..tot {
                    let gv = g_v[i] as f64;
                    let sg = sg_v[i / d] as f64;
                    let exp = (gv / (1.0 + (-gv).exp())) * (u_v[i] as f64) * (1.0 / (1.0 + (-sg).exp()));
                    assert!((got_sw[i] as f64 - exp).abs() < 1e-5, "{label} SwiGLU+shared mismatch at {i}");
                }

                // GELU exact erf & tanh approx
                for tanh_approx in [false, true] {
                    run_graph(&vk, &mut |g| {
                        vk.record_backbone_elem_gelu(
                            g,
                            VulkanBackend::buf_binding(&bg),
                            VulkanBackend::buf_binding(&bo),
                            tot as u32, LSI4_DTYPE_F32, LSI4_DTYPE_F32, tanh_approx,
                        )
                    }).unwrap();
                    let got_ge = read_f32s(&vk, &bo, tot);
                    for i in 0..tot {
                        let xv = g_v[i] as f64;
                        let exp = if !tanh_approx {
                            0.5 * xv * (1.0 + erf_ref(xv * std::f64::consts::FRAC_1_SQRT_2))
                        } else {
                            let inner = (2.0 / std::f64::consts::PI).sqrt() * (xv + 0.044715 * xv.powi(3));
                            0.5 * xv * (1.0 + inner.clamp(-15.0, 15.0).tanh())
                        };
                        assert!((got_ge[i] as f64 - exp).abs() < 1e-5, "{label} GELU (tanh={tanh_approx}) mismatch at {i}");
                    }
                }

                // Residual & fusion: add2, add3, scale_add, mean_pool_seq, cls_pos_embed, depthwise_conv1d
                let c_v: Vec<f32> = (0..tot).map(|_| next_f32(1.5)).collect();
                let bc = vk.create_ro_bytes_padded("bb_fu_c", bytemuck::cast_slice(&c_v)).unwrap();
                let dt_all = (LSI4_DTYPE_F32 as u32)
                    | ((LSI4_DTYPE_F32 as u32) << 8)
                    | ((LSI4_DTYPE_F32 as u32) << 16)
                    | ((LSI4_DTYPE_F32 as u32) << 24);
                // add3
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_residual_and_fusion(
                        g, VulkanBackend::buf_binding(&bg), Some(VulkanBackend::buf_binding(&bu)),
                        Some(VulkanBackend::buf_binding(&bc)), VulkanBackend::buf_binding(&bo),
                        1, tot as u32, 0, 0, 0, dt_all, 0, 0, 0, 1.0, 1.0,
                    )
                }).unwrap();
                let got_a3 = read_f32s(&vk, &bo, tot);
                for i in 0..tot {
                    assert!((got_a3[i] - (g_v[i] + u_v[i] + c_v[i])).abs() < 1e-5, "{label} add3");
                }
                // scale_add
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_residual_and_fusion(
                        g, VulkanBackend::buf_binding(&bg), Some(VulkanBackend::buf_binding(&bu)),
                        None, VulkanBackend::buf_binding(&bo),
                        2, tot as u32, 0, 0, 0, dt_all, 0, 0, 0, 0.25, -0.5,
                    )
                }).unwrap();
                let got_sa = read_f32s(&vk, &bo, tot);
                for i in 0..tot {
                    assert!((got_sa[i] - (g_v[i] * 0.25 - u_v[i] * 0.5)).abs() < 1e-5, "{label} scale_add");
                }
                // mean_pool_seq: [B=2, S=2, D=77] -> [2, 77]
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_residual_and_fusion(
                        g, VulkanBackend::buf_binding(&bg), None, None, VulkanBackend::buf_binding(&bo),
                        3, (2 * d) as u32, 2, d as u32, 2, dt_all, 0, 0, 0, 0.0, 0.0,
                    )
                }).unwrap();
                let got_mp = read_f32s(&vk, &bo, 2 * d);
                for b_i in 0..2 {
                    for j in 0..d {
                        let exp = 0.5 * (g_v[(b_i * 2) * d + j] + g_v[(b_i * 2 + 1) * d + j]);
                        assert!((got_mp[b_i * d + j] - exp).abs() < 1e-5, "{label} mean_pool_seq");
                    }
                }
                // cls_pos_embed: S=4, D=77 (t=0 uses c[d], t>0 uses g[(t-1)*D+d], plus pos u[t*D+d])
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_residual_and_fusion(
                        g, VulkanBackend::buf_binding(&bg), Some(VulkanBackend::buf_binding(&bu)),
                        Some(VulkanBackend::buf_binding(&bc)), VulkanBackend::buf_binding(&bo),
                        4, tot as u32, rows as u32, d as u32, 0, dt_all, 0, 0, 0, 0.0, 0.0,
                    )
                }).unwrap();
                let got_cls = read_f32s(&vk, &bo, tot);
                for t in 0..rows {
                    for j in 0..d {
                        let tv = if t == 0 { c_v[j] } else { g_v[(t - 1) * d + j] };
                        assert!((got_cls[t * d + j] - (tv + u_v[t * d + j])).abs() < 1e-5, "{label} cls_pos_embed");
                    }
                }
                // depthwise_conv1d: C=8, L_in=12, K=3, stride=2, pad=1 -> L_out=6
                let (c_dw, lin, ksz, st_dw, pad_dw, lout) = (8usize, 12usize, 3usize, 2usize, 1usize, 6usize);
                let x_dw: Vec<f32> = (0..c_dw * lin).map(|_| next_f32(1.0)).collect();
                let w_dw: Vec<f32> = (0..c_dw * ksz).map(|_| next_f32(1.0)).collect();
                let b_dw: Vec<f32> = (0..c_dw).map(|_| next_f32(0.5)).collect();
                let b_xdw = vk.create_ro_bytes_padded("bb_dw_x", bytemuck::cast_slice(&x_dw)).unwrap();
                let b_wdw = vk.create_ro_bytes_padded("bb_dw_w", bytemuck::cast_slice(&w_dw)).unwrap();
                let b_bdw = vk.create_ro_bytes_padded("bb_dw_b", bytemuck::cast_slice(&b_dw)).unwrap();
                let b_odw = vk.create_rw_zero_buf("bb_dw_o", c_dw * lout * 4).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_elem_residual_and_fusion(
                        g, VulkanBackend::buf_binding(&b_xdw), Some(VulkanBackend::buf_binding(&b_wdw)),
                        Some(VulkanBackend::buf_binding(&b_bdw)), VulkanBackend::buf_binding(&b_odw),
                        5, (c_dw * lout) as u32, c_dw as u32, lin as u32, ksz as u32, dt_all, 1,
                        lout as u32, (st_dw as u32) | ((pad_dw as u32) << 16), 0.0, 0.0,
                    )
                }).unwrap();
                let got_dw = read_f32s(&vk, &b_odw, c_dw * lout);
                for ch in 0..c_dw {
                    for op in 0..lout {
                        let mut acc = b_dw[ch] as f64;
                        for kk in 0..ksz {
                            let ip = (op * st_dw + kk) as isize - pad_dw as isize;
                            if ip >= 0 && (ip as usize) < lin {
                                acc += (x_dw[ch * lin + ip as usize] as f64) * (w_dw[ch * ksz + kk] as f64);
                            }
                        }
                        assert!((got_dw[ch * lout + op] as f64 - acc).abs() < 1e-5, "{label} depthwise_conv1d");
                    }
                }
            }

            // 8. MoE Top-K Router (deterministic (val, min_idx) tie-break + norm_topk_prob)
            //    & Argmax Step (3-step zero-CPU GPU state_buf loop)
            {
                let (n_tok, n_exp, top_k) = (3usize, 64usize, 8usize);
                let mut logits: Vec<f32> = (0..n_tok * n_exp).map(|_| next_f32(2.0)).collect();
                // Inject exact ties on token 0 at indices 7, 19, 41!
                logits[7] = 5.5;
                logits[19] = 5.5;
                logits[41] = 5.5;
                let b_log = vk.create_ro_bytes_padded("bb_rt_l", bytemuck::cast_slice(&logits)).unwrap();
                let b_ids = vk.create_rw_zero_buf("bb_rt_i", n_tok * top_k * 4).unwrap();
                let b_wts = vk.create_rw_zero_buf("bb_rt_w", n_tok * top_k * 4).unwrap();
                let b_st = vk.create_rw_zero_buf("bb_rt_s", 16).unwrap();
                run_graph(&vk, &mut |g| {
                    vk.record_backbone_moe_router_or_argmax(
                        g,
                        VulkanBackend::buf_binding(&b_log),
                        VulkanBackend::buf_binding(&b_ids),
                        VulkanBackend::buf_binding(&b_wts),
                        VulkanBackend::buf_binding(&b_st),
                        0, n_tok as u32, n_exp as u32, top_k as u32, LSI4_DTYPE_F32, 1, 0, 0,
                    )
                }).unwrap();
                let got_ids = read_u32s(&vk, &b_ids, n_tok * top_k);
                let got_wts = read_f32s(&vk, &b_wts, n_tok * top_k);
                // Token 0 top-3 MUST be strictly [7, 19, 41] in ascending min_idx order!
                assert_eq!(&got_ids[0..3], &[7, 19, 41], "{label} MoE router tie-break must pick min_idx");
                for t in 0..n_tok {
                    let row = &logits[t * n_exp..(t + 1) * n_exp];
                    let m = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64;
                    let exps: Vec<f64> = row.iter().map(|&v| ((v as f64) - m).exp()).collect();
                    let s: f64 = exps.iter().sum();
                    let mut pairs: Vec<(usize, f64)> = exps.iter().enumerate().map(|(i, &e)| (i, e / s)).collect();
                    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                    let top_s: f64 = pairs[..top_k].iter().map(|x| x.1).sum();
                    for k in 0..top_k {
                        assert_eq!(got_ids[t * top_k + k] as usize, pairs[k].0, "{label} router id ({t},{k})");
                        let exp_w = pairs[k].1 / top_s;
                        assert!((got_wts[t * top_k + k] as f64 - exp_w).abs() < 1e-5, "{label} router wt ({t},{k})");
                    }
                }

                // Argmax step: 3 consecutive GPU steps with exact ties & auto seq_pos/gen_step increment!
                let vocab = 2048usize;
                let mut v_log: Vec<f32> = (0..3 * vocab).map(|_| next_f32(1.0)).collect();
                // Step 0 tie at 133 and 999 -> must pick 133
                v_log[133] = 9.25;
                v_log[999] = 9.25;
                // Step 1 unique max at 1777
                v_log[vocab + 1777] = 11.5;
                // Step 2 tie at 4 and 2047 -> must pick 4
                v_log[2 * vocab + 4] = 8.0;
                v_log[2 * vocab + 2047] = 8.0;
                let b_vl = vk.create_ro_bytes_padded("bb_ag_l", bytemuck::cast_slice(&v_log)).unwrap();
                let b_nt = vk.create_rw_zero_buf("bb_ag_nt", 16).unwrap();
                let b_gen = vk.create_rw_zero_buf("bb_ag_gen", 32).unwrap();
                let b_state = vk.create_ro_bytes_padded("bb_ag_st_init", bytemuck::cast_slice(&[10u32, 0u32])).unwrap();
                let b_st_rw = vk.create_rw_zero_buf("bb_ag_st", 16).unwrap();
                run_graph(&vk, &mut |g| {
                    g.cmd_copy_buffer(b_state.raw_buffer(), b_st_rw.raw_buffer(), 0, 0, 8);
                    g.cmd_barrier_transfer_to_compute();
                    for step in 0..3u32 {
                        vk.record_backbone_moe_router_or_argmax(
                            g,
                            VulkanBackend::buf_binding(&b_vl),
                            VulkanBackend::buf_binding(&b_nt),
                            VulkanBackend::buf_binding(&b_gen),
                            VulkanBackend::buf_binding(&b_st_rw),
                            1, 1, vocab as u32, 1, LSI4_DTYPE_F32, 2, step * (vocab as u32), 8,
                        )?;
                        g.cmd_barrier_compute_rw();
                    }
                    Ok(())
                }).unwrap();
                assert_eq!(read_u32s(&vk, &b_nt, 1)[0], 4, "{label} next_tok_buf[0] final");
                assert_eq!(&read_u32s(&vk, &b_gen, 3), &[133, 1777, 4], "{label} gen_tokens_buf[0..3]");
                assert_eq!(&read_u32s(&vk, &b_st_rw, 2), &[13, 3], "{label} state_buf [seq_pos, gen_step]");
            }
        }

        assert!(tested_profiles >= 2, "Expected >= 2 Vulkan profiles tested (got {tested_profiles})");
        eprintln!(
            "Phase V.55A Backbone Shaders Parity (10 entrypoints across {tested_profiles} profiles: Full/Core13/sg32/sg64): PASS"
        );
    }

    /// Wave 2 (`Phase V.58`) Zero-D2H In-Place GPU Execution Gate:
    /// Verifies that swizzled `H_64` (`PLANE_FLAG_SWIZZLED_EV_OD | PLANE_FLAG_H64`, including
    /// `0`-`H64_CSR` on fast `PrequantInt`/`IntQuant` AND `H64_CSR` routed to `Strict*`),
    /// `block64` (`ENC_H64_SLICE1_INT4` & `--disable-bf16` `block64`), and two-plane `block64`
    /// `ENC_SPLIT3_BF16` (`Plane-A` + `Plane-B`, both unsplit and split via `query_v3_plane_b_split`
    /// + `create_linear_plan_with_plane_b`) execute `100%` in-place on GPU with `0` CPU re-encode,
    /// `0` bulk `Plane-A` D2H on `PtrLocation::HipDevice`, `weight_vram_bytes <= planes.len() < native_bytes`,
    /// and `0`-ULP exact parity across Linear (`N=1` & `N=8`), MoE (`N=1` & `N=8`), and Embed!
    #[test]
    fn test_vulkan_wave2_zero_d2h_h64_block64_and_split3_across_linear_moe_embed() {
        use crate::backends::hip::{HipBackend, HipBuffer};
        use crate::codec::cascade_selector::encode_v3_h64_grid;
        use crate::codec::descriptor_types::{assemble_v3_payload, PlaneBuild};
        use crate::codec::swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid;
        use crate::codec::{
            block64_rademacher_signs, decode_tcas_v3, encode_tcas_v3,
            f32_to_bf16_bits_rne_nan_safe, inverse_h64_block_exact, parse_v3_payload_directory,
            v3_plane_slice, AccuracyMode, DisabledDtypesMask, DtypeCode, TcasV3EncodeSpec,
            TransformKind, ENC_BLOCK_CSR_PATCH, ENC_H64_SLICE1_INT4, ENC_SPLIT3_BF16,
            PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SWIZZLED_EV_OD,
            PLANE_ID_GPU_EXEC_META,
        };
        use crate::common::dtypes::{LSI4_DTYPE_BF16, LSI4_DTYPE_I32};
        use crate::common::gpu_abi_layout::{
            Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc, DESC_FLAG_STRICT,
            DESC_FLAG_TIED_EMBED_LM_HEAD, LSI4_BACKEND_VULKAN, LSI4_MEM_ALL_HIP_DEVICE,
            LSI4_MEM_ALL_HOST,
        };
        use crate::common::splitmix64_next;
        use crate::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime};

        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let Ok(rt) = Lsi4Runtime::new(Some(&opts)) else {
            eprintln!("SKIP Wave 2 zero-D2H test: no Vulkan runtime");
            return;
        };
        let Some(vk) = rt.vulkan.as_ref() else {
            return;
        };
        let hip_opt = HipBackend::new().ok();

        let (m, k) = (64usize, 128usize);
        let native_bytes = m * k * 2;
        let seed_h64 = 0x1234_5678_9ABC_DEF0u64;

        // 1. Build clean BF16 weights (`sum = 20*7 + 1 = 141 > 127` natural INT8 span, `< 256` exact BF16)
        //    whose H_64 transform lies in [-7, +7] INT4 (`0` H64_CSR -> swizzled H_64 `subfmt 3`).
        let mut raw_h64 = Vec::with_capacity(native_bytes);
        for r in 0..m {
            for blk in 0..(k / 64) {
                let signs = block64_rademacher_signs(seed_h64, blk as u64);
                let mut h_in = [0.0f64; 64];
                for j in 0..20 {
                    h_in[j] = 7.0;
                }
                h_in[(20 + r) % 44 + 20] = if (r & 1) == 0 { 1.0 } else { 3.0 };
                let w_blk = inverse_h64_block_exact(&h_in, signs);
                for &v in &w_blk {
                    let mut b = f32_to_bf16_bits_rne_nan_safe(v as f32);
                    if b == 0x8000 {
                        b = 0;
                    }
                    raw_h64.extend_from_slice(&b.to_le_bytes());
                }
            }
        }

        // 1a. Swizzled H_64 (`0` H64_CSR -> fast PrequantInt / IntQuant).
        let spec_h64_swiz = TcasV3EncodeSpec {
            native_dtype: DtypeCode::BF16,
            role: TensorRole::LinearWeight2D,
            m_rows: m as u32,
            k_cols: k as u32,
            accuracy_mode: AccuracyMode::OutputReferredBH7,
            transform_kind: Some(TransformKind::Wht64Dyadic),
            sign_seed_u64: seed_h64,
            ..Default::default()
        };
        let enc_h64_swiz = encode_v3_swizzled_wave32_grid(
            &spec_h64_swiz,
            AccuracyMode::OutputReferredBH7,
            &raw_h64,
            &raw_h64,
            m,
            k,
        )
        .expect("encode_v3_swizzled_wave32_grid H64");
        assert!(enc_h64_swiz.payload.len() < native_bytes);
        let (hdr_swiz, ents_swiz) = parse_v3_payload_directory(&enc_h64_swiz.payload).unwrap();
        assert!(ents_swiz.iter().any(|e| {
            (e.plane_flags & (PLANE_FLAG_SWIZZLED_EV_OD | PLANE_FLAG_H64))
                == (PLANE_FLAG_SWIZZLED_EV_OD | PLANE_FLAG_H64)
        }));
        let mut dec_chk = Vec::new();
        decode_tcas_v3(&enc_h64_swiz.desc, &enc_h64_swiz.payload, &mut dec_chk).unwrap();
        assert_eq!(dec_chk, raw_h64);

        // 1b. Swizzled H_64 WITH rotated H64_CSR outlier (`(mc_static_flags & HAS_H64_CSR) != 0` -> Strict).
        let (desc_h64_csr, payload_h64_csr, raw_h64_csr) = {
            let mut pb_vec: Vec<PlaneBuild> = ents_swiz
                .iter()
                .filter(|e| e.tier_id != PLANE_ID_GPU_EXEC_META)
                .map(|e| PlaneBuild {
                    tier_id: e.tier_id,
                    plane_flags: e.plane_flags,
                    elem_dtype: e.elem_dtype,
                    encoding: e.encoding,
                    elem_count: e.elem_count,
                    data: v3_plane_slice(&enc_h64_swiz.payload, e).unwrap().to_vec(),
                })
                .collect();
            // Add +16.0 rotated H64_CSR patch at (row=3, col=5): `141 + 16 = 157 < 256` -> 100% exact BF16!
            let mut cdata = Vec::with_capacity(8);
            cdata.extend_from_slice(&((3 * k + 5) as u32).to_le_bytes());
            cdata.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(16.0).to_le_bytes());
            cdata.extend_from_slice(&0u16.to_le_bytes());
            pb_vec.push(PlaneBuild {
                tier_id: 5,
                plane_flags: PLANE_FLAG_CSR_PATCH | PLANE_FLAG_H64,
                elem_dtype: LSI4_DTYPE_BF16,
                encoding: ENC_BLOCK_CSR_PATCH,
                elem_count: 1,
                data: cdata,
            });
            let pay = assemble_v3_payload(hdr_swiz.block_size, hdr_swiz.tag_fmt, pb_vec);
            let mut d = enc_h64_swiz.desc;
            d.planes_byte_len = pay.len() as u64;
            let mut dec = Vec::new();
            decode_tcas_v3(&d, &pay, &mut dec).unwrap();
            assert_ne!(dec, raw_h64);
            (d, pay, dec)
        };
        assert!(payload_h64_csr.len() < native_bytes);

        // 2. Pure `block64` (`ENC_H64_SLICE1_INT4` + `--disable-bf16` non-H64 `block64`).
        let enc_b64_h64 = encode_v3_h64_grid(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::GenericNd,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferredBH7,
                transform_kind: Some(TransformKind::Wht64Dyadic),
                sign_seed_u64: seed_h64,
                ..Default::default()
            },
            AccuracyMode::OutputReferredBH7,
            &raw_h64,
            &raw_h64,
            m,
            k,
            false,
        )
        .expect("encode_v3_h64_grid block64");
        assert!(enc_b64_h64.payload.len() < native_bytes);
        let (_, ents_b64) = parse_v3_payload_directory(&enc_b64_h64.payload).unwrap();
        assert!(ents_b64.iter().all(|e| (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) == 0));
        assert!(ents_b64
            .iter()
            .any(|e| e.encoding == ENC_H64_SLICE1_INT4 && (e.plane_flags & PLANE_FLAG_H64) != 0));

        // 2b. Non-H64 `--disable-bf16` `block64` (`DisabledDtypesMask::BF16` on `GenericNd`).
        let enc_b64_dis = encode_tcas_v3(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::GenericNd,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferredBH7,
                disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::BF16),
                ..Default::default()
            },
            &raw_h64,
        )
        .expect("encode --disable-bf16 block64");
        assert!(enc_b64_dis.payload.len() < native_bytes);

        // 3. Two-plane `block64` `ENC_SPLIT3_BF16` (`tied_embed_lm_head` on `< 1024` rows -> `Plane-A` + `Plane-B`).
        let mut rng = 0xCAFE_BABE_9876_5432u64;
        let mut raw_split3 = Vec::with_capacity(native_bytes);
        for _ in 0..(m * k) {
            let v = splitmix64_next(&mut rng);
            let sgn = (((v >> 3) & 1) as u16) << 15;
            let exp = (121u16 + (((v >> 8) as u16) % 4)) << 7;
            let man = ((v >> 16) as u16) & 0x7F;
            raw_split3.extend_from_slice(&(sgn | exp | man).to_le_bytes());
        }
        let enc_split3 = encode_tcas_v3(
            &TcasV3EncodeSpec {
                native_dtype: DtypeCode::BF16,
                role: TensorRole::EmbedOrTiedLmHead,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::OutputReferredBH7,
                enable_exact_funnel: true,
                tied_embed_lm_head: true,
                ..Default::default()
            },
            &raw_split3,
        )
        .expect("encode two-plane block64 ENC_SPLIT3_BF16");
        assert!(enc_split3.payload.len() < native_bytes);
        let (_, ents_s3) = parse_v3_payload_directory(&enc_split3.payload).unwrap();
        assert!(ents_s3
            .iter()
            .any(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0));
        assert!(ents_s3
            .iter()
            .any(|e| e.encoding == ENC_SPLIT3_BF16 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0));
        dec_chk.clear();
        decode_tcas_v3(&enc_split3.desc, &enc_split3.payload, &mut dec_chk).unwrap();
        assert_eq!(dec_chk, raw_split3);

        // Prepare activations for N=1 and N=8, plus embed token IDs.
        let x_n8_u16: Vec<u16> = (0..(8 * k))
            .map(|i| {
                let v = splitmix64_next(&mut rng);
                let s = if (i & 3) == 1 { -1.0f32 } else { 1.0f32 };
                f32_to_bf16_bits_rne_nan_safe(s * (0.125 + (((v >> 12) % 31) as f32) * 0.03125))
            })
            .collect();
        let x_n8_bytes = bytemuck::cast_slice::<u16, u8>(&x_n8_u16).to_vec();
        let x_n1_bytes = x_n8_bytes[..k * 2].to_vec();
        let tok_ids: [i32; 5] = [0, 3, 17, 42, 63];

        // Helper: exact BF16 reference via StrictBitwise RawPassthrough on Vulkan (`StickyAccI64`).
        let run_raw_linear_ref = |raw_w: &[u8], n_tok: u32, x_b: &[u8]| -> Vec<u16> {
            let mut raw_desc = TensorRuntimeDesc::default();
            raw_desc.m_rows = m as u32;
            raw_desc.k_cols = k as u32;
            raw_desc.native_dtype = LSI4_DTYPE_BF16;
            raw_desc.flags = DESC_FLAG_STRICT;
            raw_desc.planes_byte_len = raw_w.len() as u64;
            raw_desc.tensor_scale_s2 = 1.0;
            raw_desc.post_scale_f32 = 1.0;
            let raw_plan = rt
                .create_linear_plan(
                    &raw_desc,
                    raw_w.as_ptr() as *const c_void,
                    raw_w.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();
            let mut y = vec![0u16; (n_tok as usize) * m];
            rt.exec_linear_plan_with_mem(
                &raw_plan,
                x_b.as_ptr() as *const c_void,
                y.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                n_tok,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            y
        };

        // ---- PART A: Linear (N=1 & N=8) + Embed (`exec_embed_plan`) + Zero-D2H HipDevice Checks ----
        let cases: [(&str, &TensorRuntimeDesc, &[u8], &[u8], bool); 5] = [
            ("swizzled_h64_fast", &enc_h64_swiz.desc, &enc_h64_swiz.payload, &raw_h64, true),
            ("swizzled_h64_csr_strict", &desc_h64_csr, &payload_h64_csr, &raw_h64_csr, false),
            ("block64_h64_int4", &enc_b64_h64.desc, &enc_b64_h64.payload, &raw_h64, false),
            ("block64_disable_bf16", &enc_b64_dis.desc, &enc_b64_dis.payload, &raw_h64, false),
            ("block64_two_plane_split3", &enc_split3.desc, &enc_split3.payload, &raw_split3, false),
        ];

        for &(label, cdesc, payload, raw_w, expect_prequant_int) in &cases {
            let mut desc = *cdesc;
            desc.flags |= DESC_FLAG_STRICT | DESC_FLAG_TIED_EMBED_LM_HEAD;
            if expect_prequant_int {
                desc.flags &= !DESC_FLAG_STRICT;
            }
            let y_ref_n1 = run_raw_linear_ref(raw_w, 1, &x_n1_bytes);
            let y_ref_n8 = run_raw_linear_ref(raw_w, 8, &x_n8_bytes);

            let plan_h = rt
                .create_linear_plan(
                    &desc,
                    payload.as_ptr() as *const c_void,
                    payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap_or_else(|e| panic!("{label} host create_linear_plan failed: {e}"));
            assert!(plan_h.is_vulkan_linear(), "{label} must bind VulkanLinearPlan");
            assert_eq!(
                plan_h.is_vulkan_prequant_int(),
                expect_prequant_int,
                "{label} PrequantInt routing mismatch"
            );

            let mut y_got_n1 = vec![0u16; m];
            rt.exec_linear_plan_with_mem(
                &plan_h,
                x_n1_bytes.as_ptr() as *const c_void,
                y_got_n1.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                1,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert_eq!(y_got_n1, y_ref_n1, "{label} Linear N=1 0-ULP mismatch");

            let mut y_got_n8 = vec![0u16; 8 * m];
            rt.exec_linear_plan_with_mem(
                &plan_h,
                x_n8_bytes.as_ptr() as *const c_void,
                y_got_n8.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                8,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            assert_eq!(y_got_n8, y_ref_n8, "{label} Linear N=8 0-ULP mismatch");

            // Embed gather (`create_embed_plan` + `exec_embed_plan`) exact bit-for-bit check vs raw_w!
            let raw_u16: &[u16] = bytemuck::cast_slice(raw_w);
            let emb_plan_h = rt
                .create_embed_plan(
                    &desc,
                    payload.as_ptr() as *const c_void,
                    payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                )
                .unwrap_or_else(|e| panic!("{label} create_embed_plan failed: {e}"));
            assert!(emb_plan_h.is_vulkan_embed(), "{label} must bind VulkanEmbedPlan");
            let mut y_emb = vec![0u16; tok_ids.len() * k];
            rt.exec_embed_plan(
                &emb_plan_h,
                tok_ids.as_ptr() as *const c_void,
                LSI4_DTYPE_I32,
                y_emb.as_mut_ptr() as *mut c_void,
                LSI4_DTYPE_BF16,
                tok_ids.len() as u32,
                LSI4_MEM_ALL_HOST,
                std::ptr::null_mut(),
            )
            .unwrap();
            for (ti, &rid) in tok_ids.iter().enumerate() {
                let r = rid as usize;
                assert_eq!(
                    &y_emb[ti * k..(ti + 1) * k],
                    &raw_u16[r * k..(r + 1) * k],
                    "{label} Embed row {r} bit-exact mismatch"
                );
            }

            // HipDevice zero-copy DMA-BUF + zero bulk D2H verification (including split Plane-B!).
            if let Some(ref hip) = hip_opt {
                let (dev_w, _) = HipBuffer::upload_raw(&hip.api_arc(), payload).unwrap();
                hip.device_synchronize().unwrap();
                vk.reset_dmabuf_d2h_bytes();
                let d2h_before = rt.d2h_transfer_bytes();
                let vram_before = vk.allocator().vram_allocated_bytes();
                let plan_dev = rt
                    .create_linear_plan(
                        &desc,
                        dev_w.as_raw_ptr() as *const c_void,
                        payload.len(),
                        None,
                        LSI4_MEM_ALL_HIP_DEVICE,
                        0,
                    )
                    .unwrap();
                let dmabuf_d2h = vk.dmabuf_d2h_bytes();
                let vram_delta = vk
                    .allocator()
                    .vram_allocated_bytes()
                    .saturating_sub(vram_before);
                assert!(
                    plan_dev.vk_uses_zero_copy_dmabuf_only(),
                    "{label} HipDevice Linear must use zero-copy dmabuf (`0` planes_buf copy)"
                );
                assert_eq!(
                    rt.d2h_transfer_bytes(),
                    d2h_before,
                    "{label} HipDevice Linear must perform 0 HIP D2H"
                );
                assert!(
                    vram_delta <= payload.len() as u64 && payload.len() < native_bytes,
                    "{label} weight_vram_bytes delta ({vram_delta}) must be <= payload ({}) < native ({native_bytes})",
                    payload.len()
                );
                // Embed zero-copy HipDevice check:
                let emb_dev = rt
                    .create_embed_plan(
                        &desc,
                        dev_w.as_raw_ptr() as *const c_void,
                        payload.len(),
                        None,
                        LSI4_MEM_ALL_HIP_DEVICE,
                    )
                    .unwrap();
                assert!(
                    emb_dev.vk_uses_zero_copy_dmabuf_only(),
                    "{label} HipDevice Embed must use zero-copy dmabuf"
                );
                assert_eq!(rt.d2h_transfer_bytes(), d2h_before);
                let _ = dmabuf_d2h;

                // Split `Plane-B` zero-Plane-A-D2H check on `block64_two_plane_split3`:
                if label == "block64_two_plane_split3" {
                    let (b_off, b_len) = rt
                        .query_v3_plane_b_split(&desc, payload)
                        .expect("query_v3_plane_b_split must succeed on two-plane block64 ENC_SPLIT3_BF16");
                    let (dev_pa, _) = HipBuffer::upload_raw(&hip.api_arc(), &payload[..b_off]).unwrap();
                    hip.device_synchronize().unwrap();
                    vk.reset_dmabuf_d2h_bytes();
                    let mut split_desc = desc;
                    split_desc.planes_byte_len = b_off as u64;
                    let plan_split = rt
                        .create_linear_plan_with_plane_b(
                            &split_desc,
                            dev_pa.as_raw_ptr() as *const c_void,
                            b_off,
                            None,
                            payload[b_off..b_off + b_len].as_ptr() as *const c_void,
                            b_len,
                            b_off,
                            LSI4_MEM_ALL_HIP_DEVICE,
                            0,
                        )
                        .expect("create_linear_plan_with_plane_b on two-plane block64 ENC_SPLIT3_BF16");
                    let split_d2h = vk.dmabuf_d2h_bytes();
                    assert!(plan_split.vk_uses_zero_copy_dmabuf_only());
                    assert!(
                        split_d2h <= 2048,
                        "split Plane-B dmabuf_d2h_bytes ({split_d2h}) must read only directory/meta (<< b_off={b_off})"
                    );
                    let mut y_sp = vec![0u16; 8 * m];
                    rt.exec_linear_plan_with_mem(
                        &plan_split,
                        x_n8_bytes.as_ptr() as *const c_void,
                        y_sp.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        8,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    assert_eq!(y_sp, y_ref_n8, "split Plane-B Linear N=8 0-ULP mismatch");
                }
            }
        }

        // ---- PART B: MoE (`N=1` & `N=8`) In-Place Zero-D2H Execution Across H_64, block64 & ENC_SPLIT3_BF16 ----
        {
            let (inter, hidden, top_k) = (64usize, 128usize, 2u32);
            // Expert 0 & Expert 1 across 3 MoE regimes:
            //   (1) Swizzled H_64 (`0` H64_CSR -> IntQuant),
            //   (2) Pure block64 H_64 (`ENC_H64_SLICE1_INT4` -> StrictI64),
            //   (3) Two-plane block64 `ENC_SPLIT3_BF16` (`PLANE_B_SPLIT == 0` -> StrictI64).
            let enc_dn_swiz = encode_v3_swizzled_wave32_grid(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: hidden as u32,
                    k_cols: inter as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    transform_kind: Some(TransformKind::Wht64Dyadic),
                    sign_seed_u64: seed_h64,
                    ..Default::default()
                },
                AccuracyMode::OutputReferredBH7,
                &raw_h64,
                &raw_h64,
                hidden,
                inter,
            )
            .unwrap();
            let enc_dn_b64 = encode_v3_h64_grid(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::GenericNd,
                    m_rows: hidden as u32,
                    k_cols: inter as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    transform_kind: Some(TransformKind::Wht64Dyadic),
                    sign_seed_u64: seed_h64,
                    ..Default::default()
                },
                AccuracyMode::OutputReferredBH7,
                &raw_h64,
                &raw_h64,
                hidden,
                inter,
                false,
            )
            .unwrap();
            let enc_dn_split3 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::EmbedOrTiedLmHead,
                    m_rows: hidden as u32,
                    k_cols: inter as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    enable_exact_funnel: true,
                    tied_embed_lm_head: true,
                    ..Default::default()
                },
                &raw_split3,
            )
            .unwrap();

            let eids_n8: [i32; 16] = [0, 1, 1, 0, 0, 1, 1, 0, 0, 1, 0, 1, 1, 0, 0, 1];
            let ew_n8: [f32; 16] = [
                0.625, 0.375, 0.5, 0.5, 0.75, 0.25, 0.25, 0.75, 0.5, 0.5, 0.875, 0.125, 0.375,
                0.625, 0.5, 0.5,
            ];

            let moe_cases = [
                (
                    "moe_swizzled_h64_intquant",
                    &enc_h64_swiz.desc,
                    enc_h64_swiz.payload.as_slice(),
                    &enc_dn_swiz.desc,
                    enc_dn_swiz.payload.as_slice(),
                    raw_h64.as_slice(),
                    VulkanMoeFamily::IntQuant,
                    false,
                ),
                (
                    "moe_block64_h64_strict",
                    &enc_b64_h64.desc,
                    enc_b64_h64.payload.as_slice(),
                    &enc_dn_b64.desc,
                    enc_dn_b64.payload.as_slice(),
                    raw_h64.as_slice(),
                    VulkanMoeFamily::StrictI64,
                    true,
                ),
                (
                    "moe_two_plane_split3_strict",
                    &enc_split3.desc,
                    enc_split3.payload.as_slice(),
                    &enc_dn_split3.desc,
                    enc_dn_split3.payload.as_slice(),
                    raw_split3.as_slice(),
                    VulkanMoeFamily::StrictI64,
                    true,
                ),
            ];

            for &(mlabel, gdesc_src, gpay, ddesc_src, dpay, raw_ref, exp_fam, strict_ref) in
                &moe_cases
            {
                let mut g_raw_desc = TensorRuntimeDesc::default();
                g_raw_desc.m_rows = inter as u32;
                g_raw_desc.k_cols = hidden as u32;
                g_raw_desc.native_dtype = LSI4_DTYPE_BF16;
                g_raw_desc.flags = if strict_ref { DESC_FLAG_STRICT } else { 0 };
                g_raw_desc.planes_byte_len = raw_ref.len() as u64;
                g_raw_desc.tensor_scale_s2 = 1.0;
                g_raw_desc.post_scale_f32 = 1.0;

                let mut d_raw_desc = g_raw_desc;
                d_raw_desc.m_rows = hidden as u32;
                d_raw_desc.k_cols = inter as u32;

                let raw_inp_gu = Lsi4MoeProjInput {
                    desc: &g_raw_desc,
                    planes_ptr: raw_ref.as_ptr() as *const c_void,
                    planes_len: raw_ref.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let raw_inp_dn = Lsi4MoeProjInput {
                    desc: &d_raw_desc,
                    planes_ptr: raw_ref.as_ptr() as *const c_void,
                    planes_len: raw_ref.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let raw_trip = Lsi4MoeExpertTriplet {
                    gate: raw_inp_gu,
                    up: raw_inp_gu,
                    down: raw_inp_dn,
                };
                let ref_moe = rt
                    .create_moe_experts_plan_per_expert(&[raw_trip, raw_trip])
                    .unwrap();

                let mut gdesc = *gdesc_src;
                let mut ddesc = *ddesc_src;
                if strict_ref {
                    gdesc.flags |= DESC_FLAG_STRICT;
                    ddesc.flags |= DESC_FLAG_STRICT;
                } else {
                    gdesc.flags &= !DESC_FLAG_STRICT;
                    ddesc.flags &= !DESC_FLAG_STRICT;
                }

                let c_gu = Lsi4MoeProjInput {
                    desc: &gdesc,
                    planes_ptr: gpay.as_ptr() as *const c_void,
                    planes_len: gpay.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let c_dn = Lsi4MoeProjInput {
                    desc: &ddesc,
                    planes_ptr: dpay.as_ptr() as *const c_void,
                    planes_len: dpay.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                };
                let c_trip = Lsi4MoeExpertTriplet {
                    gate: c_gu,
                    up: c_gu,
                    down: c_dn,
                };
                let got_moe = rt
                    .create_moe_experts_plan_per_expert(&[c_trip, c_trip])
                    .unwrap_or_else(|e| panic!("{mlabel} create_moe_experts_plan failed: {e}"));
                assert_eq!(
                    got_moe.vulkan_moe_families(),
                    Some((exp_fam, exp_fam)),
                    "{mlabel} unexpected VulkanMoeFamily"
                );

                for &n_tok in &[1u32, 8u32] {
                    let xb = if n_tok == 1 { &x_n1_bytes } else { &x_n8_bytes };
                    let mut y_ref_m = vec![0u16; (n_tok as usize) * hidden];
                    let mut y_got_m = vec![0u16; (n_tok as usize) * hidden];
                    rt.exec_moe_experts_plan(
                        &ref_moe,
                        xb.as_ptr() as *const c_void,
                        eids_n8.as_ptr() as *const c_void,
                        ew_n8.as_ptr() as *const c_void,
                        y_ref_m.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    rt.exec_moe_experts_plan(
                        &got_moe,
                        xb.as_ptr() as *const c_void,
                        eids_n8.as_ptr() as *const c_void,
                        ew_n8.as_ptr() as *const c_void,
                        y_got_m.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        top_k,
                        LSI4_MEM_ALL_HOST,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    assert_eq!(y_got_m, y_ref_m, "{mlabel} MoE N={n_tok} 0-ULP mismatch");
                    assert_eq!(got_moe.vulkan_read_counters(vk).unwrap()[2], 0);
                }

                // HipDevice zero-D2H MoE plan creation check!
                if let Some(ref hip) = hip_opt {
                    let (dev_gu, _) = HipBuffer::upload_raw(&hip.api_arc(), gpay).unwrap();
                    let (dev_dn, _) = HipBuffer::upload_raw(&hip.api_arc(), dpay).unwrap();
                    hip.device_synchronize().unwrap();
                    vk.reset_dmabuf_d2h_bytes();
                    let d2h_b = rt.d2h_transfer_bytes();
                    let dev_trip = Lsi4MoeExpertTriplet {
                        gate: Lsi4MoeProjInput {
                            desc: &gdesc,
                            planes_ptr: dev_gu.as_raw_ptr() as *const c_void,
                            planes_len: gpay.len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HIP_DEVICE,
                        },
                        up: Lsi4MoeProjInput {
                            desc: &gdesc,
                            planes_ptr: dev_gu.as_raw_ptr() as *const c_void,
                            planes_len: gpay.len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HIP_DEVICE,
                        },
                        down: Lsi4MoeProjInput {
                            desc: &ddesc,
                            planes_ptr: dev_dn.as_raw_ptr() as *const c_void,
                            planes_len: dpay.len(),
                            aux: None,
                            mem_flags: LSI4_MEM_ALL_HIP_DEVICE,
                        },
                    };
                    let dev_moe = rt
                        .create_moe_experts_plan_per_expert(&[dev_trip, dev_trip])
                        .unwrap();
                    assert_eq!(dev_moe.vulkan_moe_families(), Some((exp_fam, exp_fam)));
                    assert_eq!(rt.d2h_transfer_bytes(), d2h_b, "{mlabel} HipDevice MoE 0 HIP D2H");
                    assert!(
                        vk.dmabuf_d2h_bytes() <= 16_384,
                        "{mlabel} HipDevice MoE dmabuf_d2h_bytes={} must read only bounded headers",
                        vk.dmabuf_d2h_bytes()
                    );
                }
            }
        }

        eprintln!(
            "Wave 2 Zero-D2H In-Place GPU Execution (Swizzled H_64 + H64_CSR + block64 + Two-Plane ENC_SPLIT3_BF16 across Linear/MoE/Embed): PASS"
        );
    }

    /// Wave 2 (`Phase V.58`) Synthetic Adversarial Math-Exactness Gate (`< 30s`):
    /// Exercises across `N = 1, 4, 12, 33`:
    ///   1. Multi-tile `+2^20 + 2^-10 - 2^20 = 2^-10` catastrophic cancellation (both inline
    ///      `pre_csr` cancelling `-2^20` inside Tile 0 before `+2^-10` in Tile 1, and `Strict*`
    ///      `StickyAccI64` across 3 tiles).
    ///   2. `FP16` (`subfmt 19`/`23`) and `BF16` (`subfmt 21`/`22`) subnormal base weights paired
    ///      with large `NAT_CSR` outliers (including `FP16` `exp5 = 30` `32768.0`, `T0_ZERO`
    ///      outlier-only tiles, `packed_csr_f16`, and 3-buffer `TIED_EMBED_LM_HEAD`).
    ///   3. Exact `0.5`-ULP RNE midpoint ties (even vs odd LSB) + non-unit `post_scale_f32` +
    ///      `F32` `bias = -2^-24` double-rounding witness (`1 + 2^-7 + 2^-8 - 2^-24` in `BF16`
    ///      and `1 + 2^-10 + 2^-11 - 2^-24` in `FP16`) across `Linear` and `MoE`.
    #[test]
    fn test_vulkan_adversarial_cancellation_subnormal_pre_csr_and_rne_ties_across_n1_4_12_33() {
        use crate::codec::{
            decode_tcas_v3, encode_tcas_v3, f32_to_bf16_bits_rne_nan_safe, AccuracyMode, DtypeCode,
            TcasV3EncodeSpec,
        };
        use crate::common::dtypes::{LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32};
        use crate::common::float_formats::{
            bf16_to_f32, f16_bits_to_f32, f32_to_f16_bits_rne_safe,
        };
        use crate::common::gpu_abi_layout::{
            Lsi4AuxTensors, Lsi4RuntimeOpts, TensorRole, TensorRuntimeDesc, DESC_FLAG_STRICT,
            DESC_FLAG_TIED_EMBED_LM_HEAD, LSI4_BACKEND_VULKAN, LSI4_MEM_ALL_HOST,
            LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE, LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
        };
        use crate::runtime::{Lsi4MoeExpertTriplet, Lsi4MoeProjInput, Lsi4Runtime};

        // Single-step exact IEEE-754 `f64 -> BF16 / FP16` RNE oracle (`0` intermediate `f32` cast).
        let rne_f64_to_u16 = |val: f64, e_bits: u32, p_bits: u32, bias: i32, max_ne: i32| -> u16 {
            let b = val.to_bits();
            let sgn = (((b >> 63) & 1) as u16) << 15;
            let e64 = ((b >> 52) & 0x7FF) as i32;
            let f52 = b & ((1u64 << 52) - 1);
            if e64 == 0 && f52 == 0 {
                return sgn;
            }
            let (mag53, exp2) = if e64 == 0 {
                let lz = f52.leading_zeros() - 11;
                (f52 << lz, -1074 - (lz as i32))
            } else {
                ((1u64 << 52) | f52, e64 - 1075)
            };
            let msb = 63 - mag53.leading_zeros();
            let e_biased = exp2 + (msb as i32) + bias;
            let shr = if e_biased >= 1 {
                (msb as i32) - (p_bits as i32)
            } else {
                (1 - bias - (p_bits as i32)) - exp2
            };
            let q_rne: u32 = if shr <= 0 {
                ((mag53 << (-shr as u32)) as u32) & ((1u32 << (p_bits + 1)) - 1)
            } else if shr < 64 {
                let s = shr as u32;
                let q = mag53 >> s;
                let rem = mag53 & ((1u64 << s) - 1);
                let half = 1u64 << (s - 1);
                let inc = rem > half || (rem == half && (q & 1) != 0);
                (q as u32) + u32::from(inc)
            } else {
                0
            };
            let base_e = if (1..=max_ne).contains(&e_biased) {
                ((e_biased - 1) as u32) << p_bits
            } else {
                0
            };
            let inf_b = ((1u32 << e_bits) - 1) << p_bits;
            let comb = if e_biased > max_ne { inf_b } else { base_e + q_rne };
            sgn | (comb.min(inf_b) as u16)
        };
        let f64_to_bf16_bits_rne = |v: f64| rne_f64_to_u16(v, 8, 7, 127, 254);
        let f64_to_f16_bits_rne = |v: f64| rne_f64_to_u16(v, 5, 10, 15, 30);

        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = LSI4_BACKEND_VULKAN;
        let Ok(rt) = Lsi4Runtime::new(Some(&opts)) else {
            eprintln!("SKIP adversarial math gate: no Vulkan runtime");
            return;
        };
        if rt.vulkan.is_none() {
            return;
        }

        let batch_ns: [u32; 4] = [1, 4, 12, 33];

        // ---- 1. Catastrophic Cancellation (`+2^20 + 2^-10 - 2^20 = 2^-10`) in FP16 & BF16 ----
        {
            let (m, k) = (32usize, 192usize);
            // Activation col 0 = 256.0 (2^8), col 2 = 256.0 (2^8), col 64 = 1.0, col 128 = 256.0 (2^8);
            // weight row r has +4096.0 (2^12) at col 0 (+2^20), subfmt-peeled outlier -4096.0 (-2^12)
            // at col 2 (-2^20) alongside dense 2^-10 background in Tile 0, and +2^-10 at col 64.
            let mut w_f16 = vec![0u16; m * k];
            let mut w_bf16 = vec![0u16; m * k];
            let mut w_strict_bf16 = vec![0u16; m * k];
            let f16_p4096 = f32_to_f16_bits_rne_safe(4096.0);
            let f16_m4096 = f32_to_f16_bits_rne_safe(-4096.0);
            let f16_2m10 = f32_to_f16_bits_rne_safe(0.0009765625);
            let bf16_p4096 = f32_to_bf16_bits_rne_nan_safe(4096.0);
            let bf16_m4096 = f32_to_bf16_bits_rne_nan_safe(-4096.0);
            let bf16_2m10 = f32_to_bf16_bits_rne_nan_safe(0.0009765625);
            for r in 0..m {
                let row_b = r * k;
                // Fill cols 4..60 with tiny 2^-10 (x=0 there) so +-4096.0 (>22 octaves above 2^-10)
                // peel to NAT_CSR while dense tile stays compressed!
                for c in 4..60 {
                    w_f16[row_b + c] = f16_2m10;
                    w_bf16[row_b + c] = bf16_2m10;
                }
                w_f16[row_b + 0] = f16_p4096;
                w_f16[row_b + 2] = f16_m4096;
                w_f16[row_b + 64 + (r & 7)] = f16_2m10;

                w_bf16[row_b + 0] = bf16_p4096;
                w_bf16[row_b + 2] = bf16_m4096;
                w_bf16[row_b + 64 + (r & 7)] = bf16_2m10;

                // Cross-tile StrictBitwise StickyAccI64: +2^20 in Tile 0, +2^-10 in Tile 1, -2^20 in Tile 2!
                w_strict_bf16[row_b + 0] = bf16_p4096;
                w_strict_bf16[row_b + 64 + (r & 7)] = bf16_2m10;
                w_strict_bf16[row_b + 128] = bf16_m4096;
            }

            let enc_f16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_f16),
            )
            .unwrap();
            let enc_bf16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_bf16),
            )
            .unwrap();
            let enc_strict = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::StrictBitwise,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_strict_bf16),
            )
            .unwrap();

            let mut d_f16 = enc_f16.desc;
            d_f16.flags &= !DESC_FLAG_STRICT;
            let plan_f16 = rt
                .create_linear_plan(
                    &d_f16,
                    enc_f16.payload.as_ptr() as *const c_void,
                    enc_f16.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            let mut d_bf16 = enc_bf16.desc;
            d_bf16.flags &= !DESC_FLAG_STRICT;
            let plan_bf16 = rt
                .create_linear_plan(
                    &d_bf16,
                    enc_bf16.payload.as_ptr() as *const c_void,
                    enc_bf16.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
                )
                .unwrap();

            let mut d_strict = enc_strict.desc;
            d_strict.flags |= DESC_FLAG_STRICT;
            let plan_strict = rt
                .create_linear_plan(
                    &d_strict,
                    enc_strict.payload.as_ptr() as *const c_void,
                    enc_strict.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            for &n_tok in &batch_ns {
                let n = n_tok as usize;
                let mut x_f16 = vec![0u16; n * k];
                let mut x_bf16 = vec![0u16; n * k];
                for t in 0..n {
                    let mult = (1 + (t % 4)) as f32; // exact power/small integer {1, 2, 3, 4}
                    x_f16[t * k + 0] = f32_to_f16_bits_rne_safe(256.0 * mult);
                    x_f16[t * k + 2] = f32_to_f16_bits_rne_safe(256.0 * mult);
                    x_f16[t * k + 128] = f32_to_f16_bits_rne_safe(256.0 * mult);
                    for j in 0..8 {
                        x_f16[t * k + 64 + j] = f32_to_f16_bits_rne_safe(mult);
                    }
                    x_bf16[t * k + 0] = f32_to_bf16_bits_rne_nan_safe(256.0 * mult);
                    x_bf16[t * k + 2] = f32_to_bf16_bits_rne_nan_safe(256.0 * mult);
                    x_bf16[t * k + 128] = f32_to_bf16_bits_rne_nan_safe(256.0 * mult);
                    for j in 0..8 {
                        x_bf16[t * k + 64 + j] = f32_to_bf16_bits_rne_nan_safe(mult);
                    }
                }
                let mut y_f16 = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &plan_f16,
                    x_f16.as_ptr() as *const c_void,
                    y_f16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let mut y_bf16 = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &plan_bf16,
                    x_bf16.as_ptr() as *const c_void,
                    y_bf16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let mut y_strict = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &plan_strict,
                    x_bf16.as_ptr() as *const c_void,
                    y_strict.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();

                for t in 0..n {
                    let mult = (1 + (t % 4)) as f32;
                    let exp_f16 = f32_to_f16_bits_rne_safe(0.0009765625 * mult);
                    let exp_bf16 = f32_to_bf16_bits_rne_nan_safe(0.0009765625 * mult);
                    for r in 0..m {
                        assert_eq!(
                            y_f16[t * m + r],
                            exp_f16,
                            "FP16 cancellation N={n_tok} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_f16:04x}",
                            y_f16[t * m + r]
                        );
                        assert_eq!(
                            y_bf16[t * m + r],
                            exp_bf16,
                            "BF16 cancellation N={n_tok} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_bf16:04x}",
                            y_bf16[t * m + r]
                        );
                        assert_eq!(
                            y_strict[t * m + r],
                            exp_bf16,
                            "Strict cross-tile cancellation N={n_tok} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_bf16:04x}",
                            y_strict[t * m + r]
                        );
                    }
                }
            }
        }

        // ---- 2. FP16 (`subfmt 19`/`23`) & BF16 (`subfmt 21`/`22`) Subnormal Base + Large NAT_CSR Outlier ----
        {
            let (m, k) = (32usize, 128usize);
            let mut w_f16 = vec![0u16; m * k];
            let mut w_bf16 = vec![0u16; m * k];
            for r in 0..m {
                for c in 0..k {
                    if r < 16 {
                        // Subnormal + low-exponent rows (`subfmt 19` in FP16, `subfmt 21` `row_ps` in BF16),
                        // except row 7 Tile 1 (`cols 64..127`) which is dense-zero + single large NAT_CSR!
                        if !(r == 7 && c >= 64) {
                            // True FP16 subnormal (exp5=0, mant != 0 -> 2^-24 * mant) & BF16 subnormal (exp8=0, mant != 0)!
                            let m_sub = (1 + ((r * 7 + c * 3) % 63)) as u16;
                            let sgn = if ((r + c) & 3) == 2 { 0x8000u16 } else { 0u16 };
                            let f16_norm_or_sub = if (c & 7) == 0 {
                                sgn | (2u16 << 10) | (m_sub << 2) // low normal 2^-13
                            } else {
                                sgn | m_sub // true FP16 subnormal!
                            };
                            let bf16_norm_or_sub = if (c & 7) == 0 {
                                sgn | (2u16 << 7) | m_sub // low normal 2^-125 (`e_top <= 14`)
                            } else {
                                sgn | m_sub // true BF16 subnormal!
                            };
                            w_f16[r * k + c] = f16_norm_or_sub;
                            w_bf16[r * k + c] = bf16_norm_or_sub;
                        }
                    } else {
                        // Normal `subfmt 23` / `subfmt 22` rows mixed in the same 32-row GEMM workgroup!
                        let sgn = if ((r + c) & 1) == 0 { 0u16 } else { 0x8000u16 };
                        let e_f16 = (13 + ((c + r) % 4)) as u16;
                        let e_bf16 = (125 + ((c + r) % 4)) as u16;
                        w_f16[r * k + c] = sgn | (e_f16 << 10) | (((r * 13 + c * 5) & 0x3FF) as u16);
                        w_bf16[r * k + c] = sgn | (e_bf16 << 7) | (((r * 13 + c * 5) & 0x7F) as u16);
                    }
                }
                // Inject large NAT_CSR outliers (including `exp5 = 30` `32768.0` in FP16!).
                if (r % 3) == 1 {
                    let c_out = (r * 11) % k;
                    w_f16[r * k + c_out] = f32_to_f16_bits_rne_safe(if (r & 1) == 0 { 32768.0 } else { -16384.0 });
                    w_bf16[r * k + c_out] = f32_to_bf16_bits_rne_nan_safe(if (r & 1) == 0 { 32768.0 } else { -16384.0 });
                }
            }
            // Row 7 Tile 1 (`c = 99`): dense T0_ZERO tile with a standalone NAT_CSR outlier!
            w_f16[7 * k + 99] = f32_to_f16_bits_rne_safe(2048.0);
            w_bf16[7 * k + 99] = f32_to_bf16_bits_rne_nan_safe(2048.0);

            let enc_f16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_f16),
            )
            .unwrap();
            let mut dec_f16 = Vec::new();
            decode_tcas_v3(&enc_f16.desc, &enc_f16.payload, &mut dec_f16).unwrap();
            assert_eq!(dec_f16.as_slice(), bytemuck::cast_slice::<u16, u8>(&w_f16));

            let enc_bf16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_bf16),
            )
            .unwrap();
            let mut dec_bf16 = Vec::new();
            decode_tcas_v3(&enc_bf16.desc, &enc_bf16.payload, &mut dec_bf16).unwrap();
            assert_eq!(dec_bf16.as_slice(), bytemuck::cast_slice::<u16, u8>(&w_bf16));

            // Native uncompressed Passthrough plans (same hardware fdot2 / CoopMat pipeline)
            let mut raw_d_f16 = TensorRuntimeDesc::default();
            raw_d_f16.m_rows = m as u32;
            raw_d_f16.k_cols = k as u32;
            raw_d_f16.native_dtype = LSI4_DTYPE_F16;
            raw_d_f16.planes_byte_len = (m * k * 2) as u64;
            raw_d_f16.tensor_scale_s2 = 1.0;
            raw_d_f16.post_scale_f32 = 1.0;
            let pt_f16 = rt
                .create_linear_plan(
                    &raw_d_f16,
                    w_f16.as_ptr() as *const c_void,
                    m * k * 2,
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            let mut raw_d_bf16 = raw_d_f16;
            raw_d_bf16.native_dtype = LSI4_DTYPE_BF16;
            let pt_bf16 = rt
                .create_linear_plan(
                    &raw_d_bf16,
                    w_bf16.as_ptr() as *const c_void,
                    m * k * 2,
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            // Bind compressed FP16 in BOTH packed_csr_f16 (untied) AND 3-buffer (TIED_EMBED_LM_HEAD) modes!
            let mut d_f16_packed = enc_f16.desc;
            d_f16_packed.flags &= !(DESC_FLAG_STRICT | DESC_FLAG_TIED_EMBED_LM_HEAD);
            let plan_f16_packed = rt
                .create_linear_plan(
                    &d_f16_packed,
                    enc_f16.payload.as_ptr() as *const c_void,
                    enc_f16.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            let mut d_f16_tied = d_f16_packed;
            d_f16_tied.flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
            let plan_f16_tied = rt
                .create_linear_plan(
                    &d_f16_tied,
                    enc_f16.payload.as_ptr() as *const c_void,
                    enc_f16.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            let mut d_bf16 = enc_bf16.desc;
            d_bf16.flags &= !DESC_FLAG_STRICT;
            let plan_bf16 = rt
                .create_linear_plan(
                    &d_bf16,
                    enc_bf16.payload.as_ptr() as *const c_void,
                    enc_bf16.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
                )
                .unwrap();

            for &n_tok in &batch_ns {
                let n = n_tok as usize;
                let mut x_f16 = vec![0u16; n * k];
                let mut x_bf16 = vec![0u16; n * k];
                for i in 0..(n * k) {
                    // Scale activations large enough on subnormal cols so subnormal * x produces normal FP16/BF16!
                    let v = (((i * 17 + 5) % 29) as f32 - 14.0) * 64.0;
                    x_f16[i] = f32_to_f16_bits_rne_safe(v);
                    x_bf16[i] = f32_to_bf16_bits_rne_nan_safe(v * 256.0);
                }
                let mut y_ref_f16 = vec![0u16; n * m];
                let mut y_got_f16_pk = vec![0u16; n * m];
                let mut y_got_f16_td = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &pt_f16,
                    x_f16.as_ptr() as *const c_void,
                    y_ref_f16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                rt.exec_linear_plan_with_mem(
                    &plan_f16_packed,
                    x_f16.as_ptr() as *const c_void,
                    y_got_f16_pk.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                rt.exec_linear_plan_with_mem(
                    &plan_f16_tied,
                    x_f16.as_ptr() as *const c_void,
                    y_got_f16_td.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                assert_eq!(y_got_f16_pk, y_ref_f16, "FP16 subnormal+pre_csr (packed) N={n_tok} mismatch");
                assert_eq!(y_got_f16_td, y_ref_f16, "FP16 subnormal+pre_csr (3-buf tied) N={n_tok} mismatch");

                let mut y_ref_bf16 = vec![0u16; n * m];
                let mut y_got_bf16 = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &pt_bf16,
                    x_bf16.as_ptr() as *const c_void,
                    y_ref_bf16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                rt.exec_linear_plan_with_mem(
                    &plan_bf16,
                    x_bf16.as_ptr() as *const c_void,
                    y_got_bf16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                assert_eq!(y_got_bf16, y_ref_bf16, "BF16 subnormal+pre_csr N={n_tok} mismatch");
            }
        }

        // ---- 3. Exact 0.5-ULP RNE Midpoint Ties + F32 Bias Double-Rounding Witness + Post-Scale (Linear & MoE) ----
        {
            let (m, k) = (16usize, 64usize);
            let post_scale = 0.75f32; // exact 3 * 2^-2 -> exercises non-unit (ps_sig32, ps_exp_flags)
            // Construct rows testing:
            //   row 0: BF16/FP16 double-rounding trap `(dot * 0.75) = 1 + 2^-7 + 2^-8` + `bias = -2^-24` -> must round DOWN to 0x3F81!
            //   row 1: exact 0.5-ULP tie on EVEN LSB `1.0 + 2^-8` (`bias = 0`) -> must round DOWN to 0x3F80!
            //   row 2: exact 0.5-ULP tie on ODD LSB `1 + 2^-7 + 2^-8` (`bias = 0`) -> must round UP to 0x3F82!
            //   rows 3..15: mixed exact 0.5-ULP ties + negative ties + non-zero biases!
            let mut w_bf16 = vec![0u16; m * k];
            let mut w_f16 = vec![0u16; m * k];
            let mut bias_bf16_f32 = vec![0.0f32; m];
            let mut bias_f16_f32 = vec![0.0f32; m];

            // With x = [4.0/3.0 is not exact; instead set post_scale = 1.5 (3 * 2^-1) and x = [2.0, ...],
            // or set post_scale = 0.5 (or 1.5 with exact multiples of 2)! Wait: 1.5 * (2/3) isn't dyadic,
            // whereas post_scale = 1.5 (3 * 2^-1) with bias supplying the midpoint offset is 100% dyadic!):
            let ps_nonunit = 1.5f32; // non-power-of-two significand (3 * 2^-1) -> unit_ps == false!
            for r in 0..m {
                // w[r, 0] = 1.0, x[t, 0] = 1.0 -> scaled dot = 1.5 (or 1.5 * mult)
                w_bf16[r * k + 0] = f32_to_bf16_bits_rne_nan_safe(1.0);
                w_bf16[r * k + 1] = f32_to_bf16_bits_rne_nan_safe(0.5); // keep multi-value swizzled tile
                w_f16[r * k + 0] = f32_to_f16_bits_rne_safe(1.0);
                w_f16[r * k + 1] = f32_to_f16_bits_rne_safe(0.5);
                bias_bf16_f32[r] = match r % 4 {
                    // Scaled dot (when x[0]=1, x[1]=0) is 1.5.
                    // Add bias so `1.5 + bias` hits exact midpoint or `-2^-24` below odd midpoint!
                    // Target 0: `2.0 + 2^-6 + 2^-7 - 2^-23` (odd LSB at [2,4): ulp=2^-6, half_ulp=2^-7, fp32_half_ulp=2^-23):
                    //   `1.5 + (0.5 + 2^-6 + 2^-7 - 2^-23)` -> bias = `0.5 + 0.015625 + 0.0078125 - 2^-23` (exact in FP32: 0.5234375 - 2^-23 < 1.0, ulp(0.5)=2^-24 so 2^-23 is EVEN in bias, while 1.5 + bias in FP32 hits exact 0.5-ULP tie and double-rounds UP in FP32->BF16, whereas StickyAccI64 rounds DOWN!)
                    0 => (0.5f64 + 2.0f64.powi(-6) + 2.0f64.powi(-7) - 2.0f64.powi(-23)) as f32,
                    // Target 1: exact 0.5-ULP tie on EVEN LSB `2.0 + 2^-7` -> bias = `0.5 + 2^-7`
                    1 => (0.5f64 + 2.0f64.powi(-7)) as f32,
                    // Target 2: exact 0.5-ULP tie on ODD LSB `2.0 + 2^-6 + 2^-7` -> bias = `0.5 + 2^-6 + 2^-7`
                    2 => (0.5f64 + 2.0f64.powi(-6) + 2.0f64.powi(-7)) as f32,
                    // Target 3: negative odd-LSB double-rounding witness `-(2.0 + 2^-6 + 2^-7 - 2^-23)` -> bias = `-3.5 - 2^-6 - 2^-7 + 2^-23`
                    _ => (-3.5f64 - 2.0f64.powi(-6) - 2.0f64.powi(-7) + 2.0f64.powi(-22)) as f32,
                };
                bias_f16_f32[r] = match r % 4 {
                    0 => (0.5f64 + 2.0f64.powi(-9) + 2.0f64.powi(-10) - 2.0f64.powi(-23)) as f32,
                    1 => (0.5f64 + 2.0f64.powi(-10)) as f32,
                    2 => (0.5f64 + 2.0f64.powi(-9) + 2.0f64.powi(-10)) as f32,
                    _ => (-3.5f64 - 2.0f64.powi(-9) - 2.0f64.powi(-10) + 2.0f64.powi(-22)) as f32,
                };
            }
            let _ = post_scale;

            // Sanity-prove that naive two-step FP32 double-rounding ACTUALLY gets row 0 WRONG!
            let naive_f32_bf16 = f32_to_bf16_bits_rne_nan_safe(1.5f32 + bias_bf16_f32[0]);
            let exact_f64_bf16 = f64_to_bf16_bits_rne(1.5f64 + (bias_bf16_f32[0] as f64));
            assert_ne!(
                naive_f32_bf16, exact_f64_bf16,
                "Row 0 must be a true FP32->BF16 double-rounding trap"
            );
            let naive_f32_f16 = f32_to_f16_bits_rne_safe(1.5f32 + bias_f16_f32[0]);
            let exact_f64_f16 = f64_to_f16_bits_rne(1.5f64 + (bias_f16_f32[0] as f64));
            assert_ne!(
                naive_f32_f16, exact_f64_f16,
                "Row 0 must be a true FP32->FP16 double-rounding trap"
            );

            let enc_bf16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_bf16),
            )
            .unwrap();
            let enc_f16 = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_f16),
            )
            .unwrap();

            let mut d_bf16 = enc_bf16.desc;
            d_bf16.flags &= !DESC_FLAG_STRICT;
            d_bf16.post_scale_f32 = ps_nonunit;
            let mut aux_bf16 = unsafe { std::mem::zeroed::<Lsi4AuxTensors>() };
            aux_bf16.size_bytes = std::mem::size_of::<Lsi4AuxTensors>() as u32;
            aux_bf16.bias_dtype = LSI4_DTYPE_F32;
            aux_bf16.bias_ptr = bias_bf16_f32.as_ptr() as *const c_void;
            let plan_bf16 = rt
                .create_linear_plan(
                    &d_bf16,
                    enc_bf16.payload.as_ptr() as *const c_void,
                    enc_bf16.payload.len(),
                    Some(&aux_bf16),
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            let mut d_f16 = enc_f16.desc;
            d_f16.flags &= !DESC_FLAG_STRICT;
            d_f16.post_scale_f32 = ps_nonunit;
            let mut aux_f16 = unsafe { std::mem::zeroed::<Lsi4AuxTensors>() };
            aux_f16.size_bytes = std::mem::size_of::<Lsi4AuxTensors>() as u32;
            aux_f16.bias_dtype = LSI4_DTYPE_F32;
            aux_f16.bias_ptr = bias_f16_f32.as_ptr() as *const c_void;
            let plan_f16 = rt
                .create_linear_plan(
                    &d_f16,
                    enc_f16.payload.as_ptr() as *const c_void,
                    enc_f16.payload.len(),
                    Some(&aux_f16),
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();

            for &n_tok in &batch_ns {
                let n = n_tok as usize;
                let mut x_bf16 = vec![0u16; n * k];
                let mut x_f16 = vec![0u16; n * k];
                for t in 0..n {
                    let x0 = if (t & 1) == 0 { 1.0f32 } else { 0.5f32 };
                    let x1 = if (t & 2) == 0 { 0.0f32 } else { 1.0f32 };
                    x_bf16[t * k + 0] = f32_to_bf16_bits_rne_nan_safe(x0);
                    x_bf16[t * k + 1] = f32_to_bf16_bits_rne_nan_safe(x1);
                    x_f16[t * k + 0] = f32_to_f16_bits_rne_safe(x0);
                    x_f16[t * k + 1] = f32_to_f16_bits_rne_safe(x1);
                }
                let mut y_bf16 = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &plan_bf16,
                    x_bf16.as_ptr() as *const c_void,
                    y_bf16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_BF16,
                    LSI4_DTYPE_BF16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let mut y_f16 = vec![0u16; n * m];
                rt.exec_linear_plan_with_mem(
                    &plan_f16,
                    x_f16.as_ptr() as *const c_void,
                    y_f16.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    n_tok,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();

                for t in 0..n {
                    let x0 = bf16_to_f32(x_bf16[t * k + 0]) as f64;
                    let x1 = bf16_to_f32(x_bf16[t * k + 1]) as f64;
                    let dot_exact = 1.0 * x0 + 0.5 * x1;
                    for r in 0..m {
                        let exp_b = f64_to_bf16_bits_rne(dot_exact * (ps_nonunit as f64) + (bias_bf16_f32[r] as f64));
                        let exp_h = f64_to_f16_bits_rne(dot_exact * (ps_nonunit as f64) + (bias_f16_f32[r] as f64));
                        assert_eq!(
                            y_bf16[t * m + r],
                            exp_b,
                            "BF16 RNE tie/double-rounding Linear N={n_tok} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_b:04x}",
                            y_bf16[t * m + r]
                        );
                        assert_eq!(
                            y_f16[t * m + r],
                            exp_h,
                            "FP16 RNE tie/double-rounding Linear N={n_tok} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_h:04x}",
                            y_f16[t * m + r]
                        );
                    }
                }
            }

            // Also verify MoE (`Bf16Fast` & `Fp16Fast`, `top_k = 1` direct_y AND `top_k = 2` combine_rne)
            // on the exact same double-rounding witness (`down` projection with `ps_nonunit` + `bias`)!
            // Use `km = 256` (`[256 x 256]` = 64 tiles -> `large_nat_float == true`) with dense 8-octave
            // full-mantissa background in unused columns `c >= 8` (where `x[c] == 0` and `inter[c] == 0`)
            // so encoder deterministically emits `subfmt 22`/`23` (`Bf16Fast` / `Fp16Fast`)!
            let km = 256usize;
            let mut id_gu_bf16 = vec![0u16; km * km];
            let mut id_gu_f16 = vec![0u16; km * km];
            let mut up_bf16 = vec![0u16; km * km];
            let mut up_f16 = vec![0u16; km * km];
            let mut dn_bf16_km = vec![0u16; km * km];
            let mut dn_f16_km = vec![0u16; km * km];
            for r in 0..km {
                for c in 8..km {
                    let e_b = (120 + ((r + c) & 7)) as u16;
                    let e_h = (10 + ((r + c) & 7)) as u16;
                    let mb = ((r * 13 + c * 7 + 1) & 0x7F) as u16;
                    let mh = ((r * 31 + c * 17 + 1) & 0x3FF) as u16;
                    let sgn = if ((r ^ c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                    let vb = sgn | (e_b << 7) | mb;
                    let vh = sgn | (e_h << 10) | mh;
                    id_gu_bf16[r * km + c] = vb;
                    up_bf16[r * km + c] = vb;
                    dn_bf16_km[r * km + c] = vb;
                    id_gu_f16[r * km + c] = vh;
                    up_f16[r * km + c] = vh;
                    dn_f16_km[r * km + c] = vh;
                }
            }
            // SwiGLU(g, u): silu(g) * u; for large g = 32.0 (`g >= 18.0 -> silu(g) == g`), set g = 32.0, u = 1/32 = 0.03125 -> silu(32)*0.03125 == 1.0 exact at `inter[0]`, `0.0` at `inter[1..255]`!
            id_gu_bf16[0] = f32_to_bf16_bits_rne_nan_safe(32.0);
            id_gu_f16[0] = f32_to_f16_bits_rne_safe(32.0);
            up_bf16[0] = f32_to_bf16_bits_rne_nan_safe(0.03125);
            up_f16[0] = f32_to_f16_bits_rne_safe(0.03125);
            for r in 0..m {
                dn_bf16_km[r * km] = w_bf16[r * k];
                dn_f16_km[r * km] = w_f16[r * k];
            }
            let mut bias_bf16_km = vec![0.0f32; km];
            let mut bias_f16_km = vec![0.0f32; km];
            bias_bf16_km[..m].copy_from_slice(&bias_bf16_f32);
            bias_f16_km[..m].copy_from_slice(&bias_f16_f32);

            let enc_g_b = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&id_gu_bf16),
            )
            .unwrap();
            let enc_u_b = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&up_bf16),
            )
            .unwrap();
            let enc_d_b = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&dn_bf16_km),
            )
            .unwrap();

            let enc_g_h = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&id_gu_f16),
            )
            .unwrap();
            let enc_u_h = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&up_f16),
            )
            .unwrap();
            let enc_d_h = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: km as u32,
                    k_cols: km as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&dn_f16_km),
            )
            .unwrap();

            let mut dg_b = enc_g_b.desc;
            let mut du_b = enc_u_b.desc;
            let mut dd_b = enc_d_b.desc;
            dg_b.flags &= !DESC_FLAG_STRICT;
            du_b.flags &= !DESC_FLAG_STRICT;
            dd_b.flags &= !DESC_FLAG_STRICT;
            dd_b.post_scale_f32 = ps_nonunit;
            let mut aux_d_b = aux_bf16;
            aux_d_b.bias_ptr = bias_bf16_km.as_ptr() as *const c_void;
            let trip_b = Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &dg_b,
                    planes_ptr: enc_g_b.payload.as_ptr() as *const c_void,
                    planes_len: enc_g_b.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                up: Lsi4MoeProjInput {
                    desc: &du_b,
                    planes_ptr: enc_u_b.payload.as_ptr() as *const c_void,
                    planes_len: enc_u_b.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                down: Lsi4MoeProjInput {
                    desc: &dd_b,
                    planes_ptr: enc_d_b.payload.as_ptr() as *const c_void,
                    planes_len: enc_d_b.payload.len(),
                    aux: Some(&aux_d_b),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            };
            let moe_b = rt.create_moe_experts_plan_per_expert(&[trip_b, trip_b]).unwrap();
            assert_eq!(
                moe_b.vulkan_moe_families(),
                Some((VulkanMoeFamily::Bf16Fast, VulkanMoeFamily::Bf16Fast))
            );

            let mut dg_h = enc_g_h.desc;
            let mut du_h = enc_u_h.desc;
            let mut dd_h = enc_d_h.desc;
            dg_h.flags &= !DESC_FLAG_STRICT;
            du_h.flags &= !DESC_FLAG_STRICT;
            dd_h.flags &= !DESC_FLAG_STRICT;
            dd_h.post_scale_f32 = ps_nonunit;
            let mut aux_d_h = aux_f16;
            aux_d_h.bias_ptr = bias_f16_km.as_ptr() as *const c_void;
            let trip_h = Lsi4MoeExpertTriplet {
                gate: Lsi4MoeProjInput {
                    desc: &dg_h,
                    planes_ptr: enc_g_h.payload.as_ptr() as *const c_void,
                    planes_len: enc_g_h.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                up: Lsi4MoeProjInput {
                    desc: &du_h,
                    planes_ptr: enc_u_h.payload.as_ptr() as *const c_void,
                    planes_len: enc_u_h.payload.len(),
                    aux: None,
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                down: Lsi4MoeProjInput {
                    desc: &dd_h,
                    planes_ptr: enc_d_h.payload.as_ptr() as *const c_void,
                    planes_len: enc_d_h.payload.len(),
                    aux: Some(&aux_d_h),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            };
            let moe_h = rt.create_moe_experts_plan_per_expert(&[trip_h, trip_h]).unwrap();
            assert_eq!(
                moe_h.vulkan_moe_families(),
                Some((VulkanMoeFamily::Fp16Fast, VulkanMoeFamily::Fp16Fast))
            );

            for &n_tok in &batch_ns {
                let n = n_tok as usize;
                let mut x_b = vec![0u16; n * km];
                let mut x_h = vec![0u16; n * km];
                for t in 0..n {
                    x_b[t * km + 0] = f32_to_bf16_bits_rne_nan_safe(1.0);
                    x_h[t * km + 0] = f32_to_f16_bits_rne_safe(1.0);
                }
                // Test both top_k = 1 (`direct_y`) and top_k = 2 (`StickySplitKPartI64` -> `moe_combine_rne`)!
                for &tk in &[1u32, 2u32] {
                    let eids: Vec<i32> = (0..(n * tk as usize)).map(|i| (i % 2) as i32).collect();
                    let ew: Vec<f32> = if tk == 1 {
                        vec![1.0f32; n]
                    } else {
                        vec![0.5f32; n * 2]
                    };
                    let mut yb = vec![0u16; n * km];
                    rt.exec_moe_experts_plan(
                        &moe_b,
                        x_b.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ew.as_ptr() as *const c_void,
                        yb.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_BF16,
                        LSI4_DTYPE_BF16,
                        n_tok,
                        tk,
                        LSI4_MEM_ALL_HOST | LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    let mut yh = vec![0u16; n * km];
                    rt.exec_moe_experts_plan(
                        &moe_h,
                        x_h.as_ptr() as *const c_void,
                        eids.as_ptr() as *const c_void,
                        ew.as_ptr() as *const c_void,
                        yh.as_mut_ptr() as *mut c_void,
                        LSI4_DTYPE_F16,
                        LSI4_DTYPE_F16,
                        n_tok,
                        tk,
                        LSI4_MEM_ALL_HOST | LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE,
                        std::ptr::null_mut(),
                    )
                    .unwrap();
                    for t in 0..n {
                        for r in 0..m {
                            let exp_b = f64_to_bf16_bits_rne(1.5f64 + (bias_bf16_f32[r] as f64));
                            let exp_h = f64_to_f16_bits_rne(1.5f64 + (bias_f16_f32[r] as f64));
                            let _ = f16_bits_to_f32(exp_h);
                            assert_eq!(
                                yb[t * km + r],
                                exp_b,
                                "MoE Bf16Fast RNE/double-round N={n_tok} top_k={tk} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_b:04x}",
                                yb[t * km + r]
                            );
                            assert_eq!(
                                yh[t * km + r],
                                exp_h,
                                "MoE Fp16Fast RNE/double-round N={n_tok} top_k={tk} tok={t} row={r}: got 0x{:04x}, expected 0x{exp_h:04x}",
                                yh[t * km + r]
                            );
                        }
                    }
                }
            }
        }

        // ---- 5. Single-Launch Self-Resetting Atomic Split-K (`K = 4096, split_k = 4`) Cross-Slice Cancellation & Multi-Replay ----
        {
            let (m, k) = (32usize, 4096usize);
            let mut w_f16 = vec![0u16; m * k];
            for r in 0..m {
                // Populate dense 2^-10 background across Tile 0 (`kz = 0`) and Tile 17 (`kz = 1`, col 1088..1151)
                // so `subfmt 23` peels `+4096.0` at col 2 (`kz = 0`) and `-4096.0` at col 3100 (`kz = 3`) into `NAT_CSR`!
                for c in 0..64 {
                    w_f16[r * k + c] = f32_to_f16_bits_rne_safe(0.0009765625);
                    w_f16[r * k + 3072 + c] = f32_to_f16_bits_rne_safe(0.0009765625);
                }
                w_f16[r * k + 2] = f32_to_f16_bits_rne_safe(4096.0);
                w_f16[r * k + 1088] = f32_to_f16_bits_rne_safe(0.0009765625);
                w_f16[r * k + 3100] = f32_to_f16_bits_rne_safe(-4096.0);
            }
            let enc_sk = encode_tcas_v3(
                &TcasV3EncodeSpec {
                    native_dtype: DtypeCode::F16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferredBH7,
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_f16),
            )
            .unwrap();
            let mut dec_sk = Vec::new();
            decode_tcas_v3(&enc_sk.desc, &enc_sk.payload, &mut dec_sk).unwrap();
            assert_eq!(dec_sk.as_slice(), bytemuck::cast_slice::<u16, u8>(&w_f16));
            let mut desc_sk = enc_sk.desc;
            desc_sk.flags &= !(DESC_FLAG_STRICT | DESC_FLAG_TIED_EMBED_LM_HEAD);
            let plan_sk = rt
                .create_linear_plan(
                    &desc_sk,
                    enc_sk.payload.as_ptr() as *const c_void,
                    enc_sk.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    0,
                )
                .unwrap();
            for rep in 0..8usize {
                let mult = (1 + (rep & 3)) as f32;
                let mut x_sk = vec![0u16; k];
                // +4096 * 256*mult = +2^20*mult in kz=0, +2^-10*mult in kz=1, -4096 * 256*mult = -2^20*mult in kz=3 -> exact +2^-10*mult!
                x_sk[2] = f32_to_f16_bits_rne_safe(256.0 * mult);
                x_sk[1088] = f32_to_f16_bits_rne_safe(mult);
                x_sk[3100] = f32_to_f16_bits_rne_safe(256.0 * mult);
                let mut y_sk = vec![0u16; m];
                rt.exec_linear_plan_with_mem(
                    &plan_sk,
                    x_sk.as_ptr() as *const c_void,
                    y_sk.as_mut_ptr() as *mut c_void,
                    LSI4_DTYPE_F16,
                    LSI4_DTYPE_F16,
                    1,
                    LSI4_MEM_ALL_HOST,
                    std::ptr::null_mut(),
                )
                .unwrap();
                let exp_h = f32_to_f16_bits_rne_safe(0.0009765625 * mult);
                for r in 0..m {
                    assert_eq!(
                        y_sk[r],
                        exp_h,
                        "Split-K=4 atomic StickyAccI64 cancellation replay={rep} row={r}: got 0x{:04x}, expected 0x{exp_h:04x}",
                        y_sk[r]
                    );
                }
            }
        }

        eprintln!(
            "Wave 2 Adversarial Math Gate (+2^20+2^-10-2^20, FP16/BF16 subnormal+pre_csr, Split-K=4 self-reset, 0.5-ULP RNE ties & -2^-24 double-rounding across N=1,4,12,33): PASS"
        );
    }
}
