// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Strata-style dynamic per-layer hot/cold VRAM<->RAM routed-MoE engine for `qwen4_exp`
//! (`Qwen3.8-Flash-Next-NVFP4`) (`engine/src/next_gen_runtime/qwen4_hybrid_moe/`).
//!
//! Organized into single-purpose submodules (`Core Rules 2 & 4`):
//! - `staging_and_swap_worker`: lock-free CPU job scratch, background swap I/O worker, and
//!   Vulkan bounce-ring / foresight copy backend adapters.
//! - `vram_and_ram_loader`: VRAM/RAM budget probing, slab decoding, and `Qwen4HybridMoeState::load`.
//! - `profile_and_swaps`: expert heat profile persistence, doorbell cold polling, and
//!   non-blocking foresight/swap slot draining.
//! - `routed_batch_eval`: overlapped GPU-hot + CPU-cold routed MoE batch execution and
//!   exact `StickyAccI64` combination.
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch`.
//! Calls: `crate::next_gen_runtime::{nvfp4_hybrid_cpu_gpu, nvfp4_e2m1_delta4_scales, vulkan_context}`.

mod profile_and_swaps;
mod routed_batch_eval;
mod staging_and_swap_worker;
mod vram_and_ram_loader;

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::bounce_ring::{BounceRing, BOUNCE_RING_SLOTS};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::cpu_thread_pool::Nvfp4CpuThreadPool;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::disk_expert_source::HostComplementArena;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_batch::DmaBatchStats;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_regime_planner::{
    HybridMoeCostParams, HybridMoeStepPlan,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::doorbell::LayerDoorbell;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::exchange_rotation::ExchangeRotationPool;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_cache::ExpertCache;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_layout::Nvfp4ExpertArenaLayout;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::foresight_swap::ForesightSwapState;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::host_memory_guard::HostMemorySnapshot;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::memory_planner::MemoryPlan;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::runner_integration::ExpertWarmthTracker;
use crate::next_gen_runtime::qwen4_layer_dispatch::Qwen4LayerExpertLocs;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use staging_and_swap_worker::{
    LockFreeJobScratch, PendingSwapEntry, SwapWorkerJob, SwapWorkerResult,
    VulkanBounceStagingAdapter,
};
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::thread;

/// Bytes reserved for `[gate_s2, up_s2, down_s2, pad]` at the tail of each RAM expert slot.
pub(super) const EXPERT_SCALES_TAIL_BYTES: usize = 16;
/// VRAM headroom preserved for KV cache growth, scratch buffers, and desktop (`5 GiB`).
pub(super) const DEFAULT_VRAM_RESERVE_BYTES: u64 = 5u64 * 1024 * 1024 * 1024;
/// Host-RAM ceiling (`66 GiB`) keeping safe headroom inside `MemoryMax=72G` so all `48` layers fit.
pub(super) const MAX_HOST_RAM_COMPLEMENT_BYTES: u64 = 66u64 * 1024 * 1024 * 1024;
/// Maximum speculative verify batch size supported by pre-allocated hybrid MoE scratch buffers.
pub const QWEN4_SPEC_MAX_N: usize = 8;
/// Default maximum cold→VRAM expert swaps per layer per decode step (env: `BITLOCK_QWEN4_MAX_SWAPS_PER_LAYER`).
pub(super) const DEFAULT_MAX_SWAPS_PER_LAYER_PER_STEP: usize = 1;
/// Hard ceiling for swap staging buffer sizing.
pub(super) const SWAP_STAGING_MAX_PER_LAYER: usize = 2;
/// Number of independent `gate_up` row tiles per cold expert (matches Strata: 32 rows/tile for inter=640).
pub(super) const CPU_GU_TILE_COUNT: usize = 20;
/// Number of independent `down` row tiles per cold expert (matches Strata: 80 rows/tile for hidden=2560).
pub(super) const CPU_DOWN_TILE_COUNT: usize = 32;

pub struct Qwen4LayerVramPool {
    pub gate: LoadedNextGenWeight,
    pub up: LoadedNextGenWeight,
    pub down: LoadedNextGenWeight,
    pub gate_eff_off_bytes: u64,
    pub up_eff_off_bytes: u64,
    pub down_eff_off_bytes: u64,
    pub gate_b1_expert_bytes: usize,
    pub gate_b2_expert_bytes: usize,
    pub up_b1_expert_bytes: usize,
    pub up_b2_expert_bytes: usize,
    pub down_b1_expert_bytes: usize,
    pub down_b2_expert_bytes: usize,
    pub slots_per_layer: usize,
    pub slot_to_expert: Vec<i32>,
}

/// Host RAM backing tier for cold expert execution on one decoder layer.
pub enum Qwen4LayerRamBacking {
    /// All `512` experts pre-decoded in host RAM (`HostComplementArena`, zero disk I/O per token).
    RamComplement {
        arena: HostComplementArena,
        layout: Nvfp4ExpertArenaLayout,
        stride_bytes: usize,
    },
    /// Low-RAM fallback: caller invokes disk-backed single-expert decode for cold misses.
    DiskFallback,
}

/// Load-time residency summary (`0` floats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4HybridMoeSummary {
    pub num_layers: usize,
    pub slots_per_layer: usize,
    pub total_vram_slots: usize,
    pub vram_bytes: u64,
    pub ram_complement_layers: usize,
    pub disk_fallback_layers: usize,
    pub ram_bytes: u64,
    pub cpu_threads: usize,
    pub wide_scale_pinned_cpu_experts: usize,
}

/// Per-token dynamic hot/cold cache telemetry (`0` floats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Qwen4MoeStepStats {
    pub vram_hits: u64,
    pub cpu_cold_evals: u64,
    pub swaps_promoted: u64,
    pub disk_fallback_layers: u64,
    pub cold_cpu_us: u64,
    pub hot_wait_us: u64,
    pub swap_us: u64,
}


/// Persistent Strata-style per-layer dynamic VRAM↔RAM hybrid MoE state.
pub struct Qwen4HybridMoeState {
    pub vram_pools: Vec<Option<Qwen4LayerVramPool>>,
    pub ram_backings: Vec<Qwen4LayerRamBacking>,
    pub expert_locs: Vec<Qwen4LayerExpertLocs>,
    pub has_wide_exception: Vec<Vec<bool>>,
    pub expert_cache: ExpertCache,
    pub warmth: ExpertWarmthTracker,
    pub cpu_pool: Nvfp4CpuThreadPool,
    pub hidden_dim: usize,
    pub inter_dim: usize,
    pub num_experts: usize,
    pub top_k: usize,
    pub summary: Qwen4HybridMoeSummary,
    pub step_stats: Qwen4MoeStepStats,

    // Wired Strata control/DMA/memory/profile subsystems (pure integer, `0` floats).
    pub doorbells: Vec<LayerDoorbell>,
    pub doorbell_seq: u32,
    pub dma_batch_stats: DmaBatchStats,
    pub swap_bounce_ring: BounceRing,
    pub foresight: ForesightSwapState,
    pub exchange_pools: Vec<Option<ExchangeRotationPool>>,
    pub cost_params: HybridMoeCostParams,
    pub last_step_plan: Option<HybridMoeStepPlan>,
    pub memory_plan: Option<MemoryPlan>,
    pub host_memory_snapshot: HostMemorySnapshot,
    pub swaps_skipped_busy: u64,
    pub(super) profile_path: Option<PathBuf>,
    pub(super) profile_prior: Vec<(u32, u32)>,
    pub(super) expert_heat: Vec<u64>,
    pub(super) expert_resident_mask: Vec<u8>,

    // Pre-allocated GPU scratch + persistent HOST_VISIBLE coherent staging for `VramHot` (`Core Rule 1`).
    // Eliminates 3 `alloc_host_visible_buffer` + 3 `submit_and_wait` syncs per layer (`144`/tok!).
    pub hot_aux_gu_buf: VulkanDeviceBuffer,
    pub hot_aux_down_buf: VulkanDeviceBuffer,
    pub hot_gate_out_buf: VulkanDeviceBuffer,
    pub hot_up_out_buf: VulkanDeviceBuffer,
    pub hot_act_buf: VulkanDeviceBuffer,
    pub hot_down_out_buf: VulkanDeviceBuffer,
    pub(super) hot_aux_gu_stage: VulkanDeviceBuffer,
    pub(super) hot_aux_down_stage: VulkanDeviceBuffer,
    pub(super) hot_down_out_stage: VulkanDeviceBuffer,

    // Pre-allocated lock-free CPU scratch buffers (`Core Rule 1`, `0` Mutexes, `0` `hq` tile copies).
    job_scratch: Arc<LockFreeJobScratch>,
    pub(super) gu_rows_per_tile: usize,
    pub(super) down_rows_per_tile: usize,
    pub(super) max_swaps_per_layer: usize,
    pub(super) hot_pair_outputs_bf16: Vec<Vec<u16>>,
    pub(super) cold_pair_outputs_bf16: Vec<Vec<u16>>,
    /// `BOUNCE_RING_SLOTS`-deep persistently-mapped staging ring (`0` per-swap heap alloc).
    pub(super) swap_staging_bufs: [VulkanDeviceBuffer; BOUNCE_RING_SLOTS],
    pub(super) swap_staging_cap: usize,
    /// Keeps in-flight `VkCommandBuffer`s alive until `completed_value() >= fence` (reclaimed non-blockingly).
    pending_swaps: [Option<PendingSwapEntry>; BOUNCE_RING_SLOTS],
    /// Per-layer per-local-slot DMA ownership guard (prevents GPU reads while background swap is in flight).
    pub(super) in_flight_slots: Vec<Vec<bool>>,
    /// Per-`(layer, expert_id)` pending swap guard (prevents duplicate queued swaps for the same expert).
    pub(super) pending_expert_mask: Vec<u8>,
    swap_tx: Option<mpsc::SyncSender<SwapWorkerJob>>,
    swap_rx: mpsc::Receiver<SwapWorkerResult>,
    pub(super) swap_thread: Option<thread::JoinHandle<()>>,
    pub(super) next_swap_buf_idx: usize,
    pub(super) ctx_ref: Arc<NextGenVulkanContext>,
}

impl Drop for Qwen4HybridMoeState {
    fn drop(&mut self) {
        if let Some(ref path) = self.profile_path {
            let _ = self.save_profile(path);
        }
        // Shut down the background swap I/O worker cleanly before releasing buffers.
        let _ = self.swap_tx.take();
        if let Some(handle) = self.swap_thread.take() {
            let _ = handle.join();
        }
        let mut adapter = VulkanBounceStagingAdapter {
            ctx: &self.ctx_ref,
            bufs: &self.swap_staging_bufs,
        };
        let _ = self.swap_bounce_ring.release_all(&mut adapter);
        for slot in &mut self.pending_swaps {
            if let Some(entry) = slot.take() {
                let _ = self.ctx_ref.wait_timeline(entry.fence);
            }
        }
    }
}
