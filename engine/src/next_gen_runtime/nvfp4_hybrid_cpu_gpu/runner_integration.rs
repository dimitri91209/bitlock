// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Clean integration bridge wiring `nvfp4_hybrid_cpu_gpu` into
//! `NextGenTransformerRunner` (`engine/src/next_gen_runtime/transformer_runner.rs`).
//!
//! Keeps `transformer_runner.rs` minimal (`Core Rule 2`) and preserves `0` overhead /
//! `0` thread spawns when hybrid mode is disabled or the loaded checkpoint does not
//! contain `NVFP4` (`FormatId::Nvfp4E2M1Delta4Scales`) `3D` MoE slabs.
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `super::{cpu_caps, cpu_thread_pool, expert_cache, gpu_nvfp4_adapter,
//!        hybrid_moe_dispatch, moe_combine_exact, moe_topk}`,
//!        `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    record_moe_3d_bf16_mode, record_moe_3d_bf16_pair_mode, MatrixDispatchScratch,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

use std::sync::Arc;

use super::cache_complement::ExpertSource;
use super::cpu_caps::{resolve_default_threads, Nvfp4CpuCaps};
use super::cpu_thread_pool::Nvfp4CpuThreadPool;
use super::doorbell::{ExpertResidencyHint, LayerDoorbell};
use super::expert_cache::{EvictionPolicy, ExpertCache, ExpertSlotLayout};
use super::expert_layout::Nvfp4ExpertArenaLayout;
use super::gpu_nvfp4_adapter::{
    record_hot_moe_3d_nvfp4, record_hot_moe_3d_pair_nvfp4, Nvfp4GpuDispatchMode,
};
use super::hybrid_moe_dispatch::{
    partition_layer_routes, HybridColdSplitPolicy, LayerRoutePartition,
};
use super::moe_combine_exact::combine_moe_bf16_sticky_i64;
use super::moe_topk::MoERoutePair;
use super::nvfp4_cpu_kernels::{
    down_tile_bf16, gu_tile_bf16, ExpertGlobalScales, Nvfp4ExpertSlices,
};
use super::nvfp4_cpu_quant::{quantize_act_bf16_row, QuantizedActivation};

/// Placeholder aligned blob size used by `ExpertCache` when residency is tracked purely at
/// `(layer, expert)` slot granularity for already-loaded VRAM slabs (`256 B` minimum alignment).
const TRACKING_ONLY_SLOT_BYTES: u64 = 256;

/// Pure-integer `Q16` fast decay multiplier (`45875 / 65536 = 0.699997`, replaces `0.70f`).
pub const WARMTH_DECAY_FAST_Q16: u32 = 45_875;

/// Pure-integer `Q16` slow decay multiplier (`62915 / 65536 = 0.960007`, replaces `0.96f`).
pub const WARMTH_DECAY_SLOW_Q16: u32 = 62_915;

/// Pure-integer `Q16` unit hit increment (`1.0` in `Q16`).
pub const WARMTH_HIT_ONE_Q16: u32 = 65_536;

/// Pure-integer dual-timescale expert warmth tracker (`0` floats, saturation-safe).
///
/// Replaces `r9700`'s `float usage`/`usage_slow` (`0.70f`/`0.96f`) with exact `u32` `Q16`
/// arithmetic and explicit bounds checking on eviction victims (`old_e < num_experts`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertWarmthTracker {
    num_layers: usize,
    num_experts: usize,
    fast_q16: Vec<u32>,
    slow_q16: Vec<u32>,
}

impl ExpertWarmthTracker {
    /// Allocate a zero-initialized tracker for `num_layers x num_experts`.
    pub fn new(num_layers: usize, num_experts: usize) -> Result<Self, String> {
        let total = num_layers
            .checked_mul(num_experts)
            .ok_or_else(|| "ExpertWarmthTracker: table size overflow".to_string())?;
        Ok(Self {
            num_layers,
            num_experts,
            fast_q16: vec![0u32; total],
            slow_q16: vec![0u32; total],
        })
    }

    /// Decay one layer's counters in exact integer `Q16` math (`(u * decay_q16) >> 16`).
    pub fn decay_layer(&mut self, layer_idx: usize) {
        if layer_idx >= self.num_layers {
            return;
        }
        let base = layer_idx * self.num_experts;
        for e in 0..self.num_experts {
            let idx = base + e;
            self.fast_q16[idx] =
                (((self.fast_q16[idx] as u64) * (WARMTH_DECAY_FAST_Q16 as u64)) >> 16) as u32;
            self.slow_q16[idx] =
                (((self.slow_q16[idx] as u64) * (WARMTH_DECAY_SLOW_Q16 as u64)) >> 16) as u32;
        }
    }

    /// Record a routing hit for `(layer_idx, expert_id)` with saturating `Q16` addition.
    pub fn record_hit(&mut self, layer_idx: usize, expert_id: u32) {
        let e = expert_id as usize;
        if layer_idx >= self.num_layers || e >= self.num_experts {
            return;
        }
        let idx = layer_idx * self.num_experts + e;
        self.fast_q16[idx] = self.fast_q16[idx].saturating_add(WARMTH_HIT_ONE_Q16);
        self.slow_q16[idx] = self.slow_q16[idx].saturating_add(WARMTH_HIT_ONE_Q16);
    }

    /// Return `(fast_q16, slow_q16)` for `(layer_idx, expert_id)`, or `(0, 0)` if out of bounds.
    #[inline]
    pub fn warmth_of(&self, layer_idx: usize, expert_id: u32) -> (u32, u32) {
        let e = expert_id as usize;
        if layer_idx >= self.num_layers || e >= self.num_experts {
            return (0, 0);
        }
        let idx = layer_idx * self.num_experts + e;
        (self.fast_q16[idx], self.slow_q16[idx])
    }

    /// Bounds-checked victim slot selection across `resident_experts` (guards against `-1` / OOB).
    pub fn select_coldest_victim(&self, layer_idx: usize, resident_experts: &[i32]) -> Option<(usize, u32)> {
        if layer_idx >= self.num_layers {
            return None;
        }
        let mut best: Option<(u64, usize, u32)> = None;
        for (slot_idx, &old_e) in resident_experts.iter().enumerate() {
            if old_e < 0 || (old_e as usize) >= self.num_experts {
                continue;
            }
            let eid = old_e as u32;
            let (fast, slow) = self.warmth_of(layer_idx, eid);
            let score = ((slow as u64) << 32) | (fast as u64);
            if best.is_none_or(|(b_score, _, _)| score < b_score) {
                best = Some((score, slot_idx, eid));
            }
        }
        best.map(|(_, slot_idx, eid)| (slot_idx, eid))
    }
}

/// Environment-configurable settings for `NVFP4` CPU + GPU hybrid execution.
///
/// Controlled by:
/// - `BITLOCK_NVFP4_HYBRID_CPU_GPU=1` — enable the hybrid adapter & CPU worker pool.
/// - `BITLOCK_NVFP4_COLD_SDMA=0` — force all cold experts onto CPU (default `1` = 3-regime split).
/// - `BITLOCK_NVFP4_HOT_EXPERTS=<N>` — optional per-layer hot expert slot cap (default: all experts hot).
/// - `STRATA_NVFP4_THREADS=<N>` — optional CPU worker thread count override.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Nvfp4HybridRunnerConfig {
    pub enabled: bool,
    pub enable_gpu_cold_sdma: bool,
    pub max_hot_experts_per_layer: Option<usize>,
    pub cpu_threads: Option<usize>,
}

impl Default for Nvfp4HybridRunnerConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            enable_gpu_cold_sdma: true,
            max_hot_experts_per_layer: None,
            cpu_threads: None,
        }
    }
}

impl Nvfp4HybridRunnerConfig {
    /// Parse `Nvfp4HybridRunnerConfig` from OS-agnostic environment variables.
    pub fn from_env() -> Self {
        let enabled = std::env::var("BITLOCK_NVFP4_HYBRID_CPU_GPU").is_ok_and(|v| v == "1");
        let enable_gpu_cold_sdma =
            !std::env::var("BITLOCK_NVFP4_COLD_SDMA").is_ok_and(|v| v == "0");
        let max_hot_experts_per_layer = std::env::var("BITLOCK_NVFP4_HOT_EXPERTS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        let cpu_threads = std::env::var("STRATA_NVFP4_THREADS")
            .ok()
            .and_then(|v| v.parse::<usize>().ok())
            .filter(|&n| n > 0);
        Self {
            enabled,
            enable_gpu_cold_sdma,
            max_hot_experts_per_layer,
            cpu_threads,
        }
    }
}

/// Pure-integer per-layer execution telemetry (`0` floats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Nvfp4HybridLayerStats {
    pub gpu_hot_dispatches: u64,
    pub gpu_hot_assignments: u64,
    pub gpu_cold_sdma_pairs: u64,
    pub cpu_cold_pairs: u64,
    pub last_dispatch_mode: Option<Nvfp4GpuDispatchMode>,
}

/// Persistent hybrid CPU + GPU state owned by `NextGenTransformerRunner`.
pub struct Nvfp4HybridRunnerState {
    pub config: Nvfp4HybridRunnerConfig,
    pub cpu_caps: Nvfp4CpuCaps,
    pub cpu_pool: Nvfp4CpuThreadPool,
    pub expert_cache: ExpertCache,
    pub cold_split_policy: HybridColdSplitPolicy,
    pub num_experts: u32,
    pub hot_experts_per_layer: u32,
    pub layer_stats: Vec<Nvfp4HybridLayerStats>,
}

impl Nvfp4HybridRunnerState {
    /// Initialize from environment variables when `BITLOCK_NVFP4_HYBRID_CPU_GPU=1` and the model
    /// has at least one `NVFP4` (`FormatId::Nvfp4E2M1Delta4Scales`) `3D` MoE slab.
    ///
    /// Returns `Ok(None)` immediately with `0` allocations and `0` thread spawns otherwise.
    pub fn from_env_and_model(
        num_layers: usize,
        num_experts: u32,
        has_nvfp4_moe: bool,
    ) -> Result<Option<Self>, String> {
        Self::from_config_and_model(
            Nvfp4HybridRunnerConfig::from_env(),
            num_layers,
            num_experts,
            has_nvfp4_moe,
        )
    }

    /// Initialize from an explicit `Nvfp4HybridRunnerConfig` (deterministic, test-friendly).
    pub fn from_config_and_model(
        config: Nvfp4HybridRunnerConfig,
        num_layers: usize,
        num_experts: u32,
        has_nvfp4_moe: bool,
    ) -> Result<Option<Self>, String> {
        Self::from_config_model_and_slot_bytes(
            config,
            num_layers,
            num_experts,
            has_nvfp4_moe,
            TRACKING_ONLY_SLOT_BYTES,
        )
    }

    /// Initialize with explicit aligned VRAM `slot_bytes` (e.g., `2,688,000` for Option B
    /// `FormatId 9` slabs or `2,765,056` for raw ModelOpt experts).
    pub fn from_config_model_and_slot_bytes(
        config: Nvfp4HybridRunnerConfig,
        num_layers: usize,
        num_experts: u32,
        has_nvfp4_moe: bool,
        slot_bytes: u64,
    ) -> Result<Option<Self>, String> {
        if !config.enabled || !has_nvfp4_moe || num_layers == 0 || num_experts == 0 {
            return Ok(None);
        }
        let layers_u32 = u32::try_from(num_layers)
            .map_err(|_| "Nvfp4HybridRunnerState: num_layers exceeds u32::MAX".to_string())?;
        let hot_per_layer = config
            .max_hot_experts_per_layer
            .map_or(num_experts, |cap| (cap as u32).min(num_experts))
            .max(1);
        let total_slots = layers_u32
            .checked_mul(hot_per_layer)
            .ok_or_else(|| "Nvfp4HybridRunnerState: total_slots overflow".to_string())?;
        let layout = ExpertSlotLayout::uniform(total_slots, slot_bytes.max(TRACKING_ONLY_SLOT_BYTES))?;
        let mut expert_cache = ExpertCache::new(
            layers_u32,
            num_experts,
            layout,
            true,
            EvictionPolicy::Clock,
        )?;
        // Seed initial hot residency `[0..hot_per_layer)` deterministically per layer.
        for layer in 0..layers_u32 {
            for expert in 0..hot_per_layer {
                let _ = expert_cache.admit(layer, expert);
            }
        }
        let cpu_caps = Nvfp4CpuCaps::detect();
        let thread_count = config
            .cpu_threads
            .unwrap_or_else(|| resolve_default_threads(cpu_caps.default_threads, None));
        let cpu_pool = Nvfp4CpuThreadPool::new(thread_count);
        let cold_split_policy = HybridColdSplitPolicy {
            enable_gpu_cold_sdma: config.enable_gpu_cold_sdma,
            ..HybridColdSplitPolicy::default()
        };
        Ok(Some(Self {
            config,
            cpu_caps,
            cpu_pool,
            expert_cache,
            cold_split_policy,
            num_experts,
            hot_experts_per_layer: hot_per_layer,
            layer_stats: vec![Nvfp4HybridLayerStats::default(); num_layers],
        }))
    }

    /// Returns `true` when at least one expert per layer is marked cold (outside GPU VRAM cap).
    #[inline]
    pub fn has_cpu_offloaded_experts(&self) -> bool {
        self.hot_experts_per_layer < self.num_experts
    }

    /// Compute the deterministic 3-tier partition (`GpuHot` / `GpuColdSdma` / `CpuCold`) for
    /// a layer's routed pairs using live `ExpertCache` residency and `cold_split_policy`.
    pub fn partition_routes_for_layer(
        &self,
        layer_idx: usize,
        routes: &[MoERoutePair],
        num_tokens: usize,
    ) -> LayerRoutePartition {
        let layer_u32 = layer_idx as u32;
        partition_layer_routes(
            routes,
            num_tokens,
            self.cold_split_policy,
            &|expert_id| self.expert_cache.slot_of(layer_u32, expert_id).is_some(),
            None,
        )
    }

    /// Execute the live `CpuCold` expert subset on `self.cpu_pool` backed by any [`ExpertSource`]
    /// (e.g., [`super::disk_expert_source::DiskBackedExpertSource`]), signaled via [`LayerDoorbell`]
    /// and producing exact single-step `RNE` `BF16` pair outputs (`StickyAccI64`, `0` float sums).
    ///
    /// Writes `pair_outputs_bf16[pair_idx][0..layout.hidden_dim]` for every `CpuCold` pair in
    /// `partition`, and records `cpu_cold_pairs` telemetry.
    #[allow(clippy::too_many_arguments)]
    pub fn execute_cpu_cold_pairs_bf16(
        &mut self,
        layer_idx: usize,
        layout: &Nvfp4ExpertArenaLayout,
        expert_source: &dyn ExpertSource,
        expert_scales: &[ExpertGlobalScales],
        doorbell: &LayerDoorbell,
        tokens_bf16: &[u16],
        routes: &[MoERoutePair],
        partition: &LayerRoutePartition,
        pair_outputs_bf16: &mut [Vec<u16>],
    ) -> Result<usize, String> {
        let cpu_indices = partition.pair_indices_for(super::hybrid_moe_dispatch::ExpertPlacement::CpuCold);
        if cpu_indices.is_empty() {
            return Ok(0);
        }
        let expected_blob = expert_source
            .blob_bytes(layer_idx)
            .ok_or_else(|| format!("execute_cpu_cold_pairs_bf16: layer {layer_idx} missing from ExpertSource"))?;
        if expected_blob != layout.expert_stride_bytes as u64 {
            return Err(format!(
                "execute_cpu_cold_pairs_bf16: source blob ({expected_blob}) != layout stride ({})",
                layout.expert_stride_bytes
            ));
        }

        // Pre-quantize each unique referenced token activation once (pure integer dyadic).
        let num_tokens = tokens_bf16.len() / layout.hidden_dim;
        if tokens_bf16.len() != num_tokens * layout.hidden_dim {
            return Err("execute_cpu_cold_pairs_bf16: tokens_bf16 len not divisible by hidden_dim".into());
        }

        // Publish routing/activation readiness on the layer doorbell before waking CPU workers.
        let seq = doorbell.act_seq().wrapping_add(1);
        doorbell
            .publish_act(tokens_bf16, num_tokens, seq)
            .map_err(|e| format!("execute_cpu_cold_pairs_bf16: doorbell publish_act failed: {e:?}"))?;
        let raw_route_ids: Vec<i32> = routes.iter().map(|r| r.expert_id as i32).collect();
        let mut residency = vec![
            ExpertResidencyHint {
                in_vram: true,
                in_gpu_cold: false,
            };
            self.num_experts as usize
        ];
        for &cid in &partition.cpu_cold_experts {
            if let Some(slot) = residency.get_mut(cid as usize) {
                *slot = ExpertResidencyHint {
                    in_vram: false,
                    in_gpu_cold: false,
                };
            }
        }
        doorbell
            .publish_route(&raw_route_ids, None, &residency, false, seq)
            .map_err(|e| format!("execute_cpu_cold_pairs_bf16: doorbell publish_route failed: {e:?}"))?;

        // Fetch all distinct cold expert blobs once in a single offset-sorted bulk read.
        let cold_ids = &partition.cpu_cold_experts;
        let mut cold_blobs: Vec<Vec<u8>> = (0..cold_ids.len())
            .map(|_| vec![0u8; layout.expert_stride_bytes])
            .collect();
        let req_layers = vec![layer_idx; cold_ids.len()];
        let req_experts: Vec<usize> = cold_ids.iter().map(|&e| e as usize).collect();
        {
            let mut dst_refs: Vec<&mut [u8]> = cold_blobs.iter_mut().map(|v| v.as_mut_slice()).collect();
            expert_source.copy_blobs(&req_layers, &req_experts, &mut dst_refs)?;
        }
        let mut eid_to_slot = std::collections::HashMap::with_capacity(cold_ids.len());
        for (slot, &eid) in cold_ids.iter().enumerate() {
            eid_to_slot.insert(eid, slot);
        }

        let mut acts: Vec<QuantizedActivation> = Vec::with_capacity(num_tokens);
        for tok in 0..num_tokens {
            let s = tok * layout.hidden_dim;
            acts.push(quantize_act_bf16_row(&tokens_bf16[s..s + layout.hidden_dim])?);
        }

        // Execute each CPU-cold pair via fused two-phase pool (`gu_tile_bf16` -> `down_tile_bf16`).
        let n_jobs = cpu_indices.len();
        let mut job_hidden: Vec<QuantizedActivation> = (0..n_jobs)
            .map(|_| QuantizedActivation {
                q_i8: vec![0i8; layout.inter_dim],
                exp2_scale: vec![0i32; layout.inter_dim / 16],
                neg_bias: vec![0i32; layout.inter_dim / 4],
            })
            .collect();
        let mut job_out: Vec<Vec<u16>> = (0..n_jobs)
            .map(|_| vec![0u16; layout.hidden_dim])
            .collect();

        // Capture read-only metadata in Arc for safe concurrent worker execution.
        let layout_copy = *layout;
        let blobs_arc = Arc::new(cold_blobs);
        let acts_arc = Arc::new(acts);
        let scales_arc = Arc::new(expert_scales.to_vec());
        let job_specs: Arc<Vec<(usize, usize, usize)>> = Arc::new(
            cpu_indices
                .iter()
                .map(|&p_idx| {
                    let r = routes[p_idx];
                    let blob_slot = eid_to_slot[&r.expert_id];
                    (r.token_index as usize, r.expert_id as usize, blob_slot)
                })
                .collect(),
        );
        let hidden_ptrs: Arc<Vec<std::sync::Mutex<QuantizedActivation>>> = Arc::new(
            job_hidden.drain(..).map(std::sync::Mutex::new).collect(),
        );
        let out_ptrs: Arc<Vec<std::sync::Mutex<Vec<u16>>>> = Arc::new(
            job_out.drain(..).map(std::sync::Mutex::new).collect(),
        );

        fn slice_expert_from_layout<'a>(
            layout: &Nvfp4ExpertArenaLayout,
            blob: &'a [u8],
            scales: ExpertGlobalScales,
        ) -> Nvfp4ExpertSlices<'a> {
            Nvfp4ExpertSlices {
                hidden_dim: layout.hidden_dim,
                inter_dim: layout.inter_dim,
                gate_packed_w: &blob[layout.off_gate_weight..layout.off_gate_weight + layout.gate_up_weight_bytes],
                gate_scales_e4m3: &blob[layout.off_gate_scale..layout.off_gate_scale + layout.gate_up_scale_bytes],
                up_packed_w: &blob[layout.off_up_weight..layout.off_up_weight + layout.gate_up_weight_bytes],
                up_scales_e4m3: &blob[layout.off_up_scale..layout.off_up_scale + layout.gate_up_scale_bytes],
                down_packed_w: &blob[layout.off_down_weight..layout.off_down_weight + layout.down_weight_bytes],
                down_scales_e4m3: &blob[layout.off_down_scale..layout.off_down_scale + layout.down_scale_bytes],
                scales,
            }
        }

        let p1_blobs = Arc::clone(&blobs_arc);
        let p1_acts = Arc::clone(&acts_arc);
        let p1_scales = Arc::clone(&scales_arc);
        let p1_specs = Arc::clone(&job_specs);
        let p1_hidden = Arc::clone(&hidden_ptrs);
        let p2_blobs = Arc::clone(&blobs_arc);
        let p2_scales = Arc::clone(&scales_arc);
        let p2_specs = Arc::clone(&job_specs);
        let p2_hidden = Arc::clone(&hidden_ptrs);
        let p2_out = Arc::clone(&out_ptrs);

        let inter_dim = layout_copy.inter_dim;
        let hidden_dim = layout_copy.hidden_dim;
        self.cpu_pool.run_fused_two_phase(
            n_jobs,
            1,
            1,
            Arc::new(move |job_idx, _tile_idx| {
                let (tok_idx, eid, blob_slot) = p1_specs[job_idx];
                let expert = slice_expert_from_layout(&layout_copy, &p1_blobs[blob_slot], p1_scales[eid]);
                let mut h = p1_hidden[job_idx].lock().expect("hidden lock");
                gu_tile_bf16(&expert, &p1_acts[tok_idx], 0, inter_dim, &mut h)
                    .expect("gu_tile_bf16");
            }),
            Arc::new(move |job_idx, _tile_idx| {
                let (_tok_idx, eid, blob_slot) = p2_specs[job_idx];
                let expert = slice_expert_from_layout(&layout_copy, &p2_blobs[blob_slot], p2_scales[eid]);
                let h = p2_hidden[job_idx].lock().expect("hidden lock");
                let mut o = p2_out[job_idx].lock().expect("out lock");
                down_tile_bf16(&expert, &h, 0, hidden_dim, &mut o).expect("down_tile_bf16");
            }),
        )?;

        let mut upload_pairs = Vec::with_capacity(n_jobs);
        let mut packed_out = Vec::with_capacity(n_jobs * hidden_dim);
        for (job_idx, &pair_idx) in cpu_indices.iter().enumerate() {
            let o = out_ptrs[job_idx].lock().map_err(|_| "out lock poisoned".to_string())?;
            pair_outputs_bf16[pair_idx].copy_from_slice(&o);
            upload_pairs.push(pair_idx as i32);
            packed_out.extend_from_slice(&o);
        }

        doorbell
            .complete_batch(&upload_pairs, &packed_out, seq)
            .map_err(|e| format!("execute_cpu_cold_pairs_bf16: doorbell complete_batch failed: {e:?}"))?;
        if let Some(st) = self.layer_stats.get_mut(layer_idx) {
            st.cpu_cold_pairs = st.cpu_cold_pairs.saturating_add(n_jobs as u64);
        }
        Ok(n_jobs)
    }

    /// Combine per-pair `BF16` outputs (from any mix of `GpuHot`, `GpuColdSdma`, and `CpuCold`)
    /// into `out_tokens_bf16` via exact order-independent `StickyAccI64` (`Core Rule 14`).
    pub fn combine_pair_outputs_exact_bf16(
        num_tokens: usize,
        top_k: usize,
        hidden_dim: usize,
        pair_outputs_bf16: &[Vec<u16>],
        route_weights_f32_bits: &[u32],
        shared_per_token: Option<(&[u16], &[u32])>,
        out_tokens_bf16: &mut [u16],
    ) -> Result<(), String> {
        let mut row_refs: Vec<&[u16]> = Vec::with_capacity(top_k);
        for tok in 0..num_tokens {
            let base = tok * top_k;
            row_refs.clear();
            for slot in 0..top_k {
                row_refs.push(&pair_outputs_bf16[base + slot]);
            }
            let shared = shared_per_token.map(|(sh, sg)| {
                let s_off = tok * hidden_dim;
                (&sh[s_off..s_off + hidden_dim], sg[tok])
            });
            let o_off = tok * hidden_dim;
            combine_moe_bf16_sticky_i64(
                &row_refs,
                &route_weights_f32_bits[base..base + top_k],
                shared,
                hidden_dim,
                &mut out_tokens_bf16[o_off..o_off + hidden_dim],
            )?;
        }
        Ok(())
    }

    /// Record a `(gate, up)` paired `3D [E, M, K]` MoE projection, routing `NVFP4` slabs
    /// through `gpu_nvfp4_adapter::record_hot_moe_3d_pair_nvfp4` when hybrid state is active.
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_3d_pair_or_fallback(
        hybrid_opt: Option<&mut Self>,
        layer_idx: usize,
        ctx: &NextGenVulkanContext,
        rec: &mut NextGenCommandRecorder<'_>,
        scratch: &mut MatrixDispatchScratch,
        gate_slab: &LoadedNextGenWeight,
        up_slab: &LoadedNextGenWeight,
        input_act: BufferBinding,
        aux_routing_buf: BufferBinding,
        aux_word_offset: u32,
        gate_out: BufferBinding,
        up_out: BufferBinding,
        n_input_tokens: u32,
        n_assignments: u32,
        is_mode_a_draft: bool,
        act_dtype: NextGenDtype,
    ) -> Result<(), String> {
        let both_nvfp4 = gate_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales
            && up_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales;
        if let Some(hybrid) = hybrid_opt {
            if both_nvfp4 && !is_mode_a_draft {
                let mode = record_hot_moe_3d_pair_nvfp4(
                    ctx,
                    rec,
                    scratch,
                    gate_slab,
                    up_slab,
                    input_act,
                    aux_routing_buf,
                    aux_word_offset,
                    gate_out,
                    up_out,
                    n_input_tokens,
                    n_assignments,
                    act_dtype,
                )?;
                if let Some(st) = hybrid.layer_stats.get_mut(layer_idx) {
                    st.gpu_hot_dispatches = st.gpu_hot_dispatches.saturating_add(1);
                    st.gpu_hot_assignments =
                        st.gpu_hot_assignments.saturating_add(n_assignments as u64);
                    st.last_dispatch_mode = Some(mode);
                }
                return Ok(());
            }
        }
        record_moe_3d_bf16_pair_mode(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_act,
            aux_routing_buf,
            aux_word_offset,
            gate_out,
            up_out,
            n_input_tokens,
            n_assignments,
            is_mode_a_draft,
            act_dtype,
        )
    }

    /// Record a single `3D [E, M, K]` MoE projection (`gate_up_slab` or `down_slab`), routing
    /// `NVFP4` slabs through `gpu_nvfp4_adapter::record_hot_moe_3d_nvfp4` when hybrid state is active.
    #[allow(clippy::too_many_arguments)]
    pub fn record_moe_3d_or_fallback(
        hybrid_opt: Option<&mut Self>,
        layer_idx: usize,
        ctx: &NextGenVulkanContext,
        rec: &mut NextGenCommandRecorder<'_>,
        scratch: &mut MatrixDispatchScratch,
        weight_slab: &LoadedNextGenWeight,
        input_act: BufferBinding,
        aux_routing_buf: BufferBinding,
        aux_word_offset: u32,
        out_buf: BufferBinding,
        n_input_tokens: u32,
        n_assignments: u32,
        is_mode_a_draft: bool,
        act_dtype: NextGenDtype,
    ) -> Result<(), String> {
        let is_nvfp4 = weight_slab.format_id == FormatId::Nvfp4E2M1Delta4Scales;
        if let Some(hybrid) = hybrid_opt {
            if is_nvfp4 && !is_mode_a_draft {
                let mode = record_hot_moe_3d_nvfp4(
                    ctx,
                    rec,
                    scratch,
                    weight_slab,
                    input_act,
                    aux_routing_buf,
                    aux_word_offset,
                    out_buf,
                    n_input_tokens,
                    n_assignments,
                    act_dtype,
                    true,
                )?;
                if let Some(st) = hybrid.layer_stats.get_mut(layer_idx) {
                    st.gpu_hot_dispatches = st.gpu_hot_dispatches.saturating_add(1);
                    st.gpu_hot_assignments =
                        st.gpu_hot_assignments.saturating_add(n_assignments as u64);
                    st.last_dispatch_mode = Some(mode);
                }
                return Ok(());
            }
        }
        record_moe_3d_bf16_mode(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_act,
            aux_routing_buf,
            aux_word_offset,
            out_buf,
            n_input_tokens,
            n_assignments,
            is_mode_a_draft,
            act_dtype,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header};
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
        encode_nvfp4_e2m1_delta4_moe_3d_slab, Nvfp4ExpertRawInput, Nvfp4Moe3dSubheader,
    };
    use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
        record_nvfp4_moe_3d, record_nvfp4_moe_3d_pair, register_nvfp4_moe_subheader,
    };
    use std::sync::Arc;

    #[test]
    fn hybrid_runner_state_disabled_spawns_nothing_and_partitions_when_enabled() {
        let off = Nvfp4HybridRunnerState::from_config_and_model(
            Nvfp4HybridRunnerConfig::default(),
            4,
            16,
            true,
        )
        .expect("disabled config");
        assert!(off.is_none());

        let no_nvfp4 = Nvfp4HybridRunnerState::from_config_and_model(
            Nvfp4HybridRunnerConfig {
                enabled: true,
                ..Nvfp4HybridRunnerConfig::default()
            },
            4,
            16,
            false,
        )
        .expect("non-nvfp4 model");
        assert!(no_nvfp4.is_none());

        let on = Nvfp4HybridRunnerState::from_config_and_model(
            Nvfp4HybridRunnerConfig {
                enabled: true,
                enable_gpu_cold_sdma: true,
                max_hot_experts_per_layer: Some(2),
                cpu_threads: Some(2),
            },
            2,
            8,
            true,
        )
        .expect("enabled config")
        .expect("some hybrid state");
        assert!(on.has_cpu_offloaded_experts());
        assert_eq!(on.cpu_pool.num_threads(), 2);

        let routes = vec![
            MoERoutePair { token_index: 0, route_slot: 0, expert_id: 0, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 1, expert_id: 1, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 2, expert_id: 3, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 3, expert_id: 4, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 4, expert_id: 5, logit_bf16_bits: 0x3F80 },
        ];
        // M == 1 decode: 3 cold experts -> floor(3/3) = 1 SDMA, 2 CPU-cold.
        let part = on.partition_routes_for_layer(0, &routes, 1);
        assert_eq!(part.gpu_hot_experts, vec![0, 1]);
        assert_eq!(part.gpu_cold_sdma_experts.len(), 1);
        assert_eq!(part.cpu_cold_experts.len(), 2);
    }

    #[test]
    fn test_l2_gpu_nvfp4_hybrid_runner_integration_exact() {
        let ctx = NextGenVulkanContext::new().expect("vulkan 1.3+ context");
        let num_experts = 4usize;
        let m_rows = 64usize;
        let k_cols = 64usize;
        let n_tokens = 2usize;
        let top_k = 2usize;
        let n_assign = n_tokens * top_k;

        let make_slab = |seed: u8| -> (LoadedNextGenWeight, Arc<crate::backends::vulkan::allocator::VulkanDeviceBuffer>) {
            let mut w_vecs: Vec<Vec<u8>> = Vec::with_capacity(num_experts);
            let mut s_vecs: Vec<Vec<u8>> = Vec::with_capacity(num_experts);
            for e in 0..num_experts {
                let mut wp = vec![0u8; m_rows * (k_cols / 2)];
                for (i, b) in wp.iter_mut().enumerate() {
                    let lo = ((i + e * 7 + seed as usize) & 0x0F) as u8;
                    let hi = ((i * 3 + e * 5 + seed as usize) & 0x0F) as u8;
                    *b = lo | (hi << 4);
                }
                let ws = vec![0x38u8; m_rows * (k_cols / 16)]; // 1.0 in UE4M3
                w_vecs.push(wp);
                s_vecs.push(ws);
            }
            let inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
                .map(|e| Nvfp4ExpertRawInput {
                    weight_packed_u8: &w_vecs[e],
                    weight_scale_u8: &s_vecs[e],
                    global_scale_raw_f32_bits: Some(1.0f32.to_bits()),
                })
                .collect();
            let enc = encode_nvfp4_e2m1_delta4_moe_3d_slab(&inputs, m_rows, k_cols, false)
                .expect("encode nvfp4 3d slab");
            let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.weight_buf1_u32);
            let b2_bytes: &[u8] = bytemuck::cast_slice(&enc.weight_buf2_u32);
            let buf1 = Arc::new(ctx.allocator.alloc_device_buffer(b1_bytes.len()).expect("alloc b1"));
            let buf2 = Arc::new(ctx.allocator.alloc_device_buffer(b2_bytes.len()).expect("alloc b2"));
            ctx.upload_into_device(&buf1, 0, b1_bytes).expect("upload b1");
            ctx.upload_into_device(&buf2, 0, b2_bytes).expect("upload b2");
            let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("b1 hdr");
            let b2_hdr = Buffer2Header::parse_bytes(b2_bytes).expect("b2 hdr");
            let subhdr = Nvfp4Moe3dSubheader::from_buf1_words(&enc.weight_buf1_u32)
                .expect("parse subhdr");
            register_nvfp4_moe_subheader(buf1.raw_buffer(), subhdr);
            let weight = LoadedNextGenWeight {
                logical_name: format!("test.moe.{seed}.weight"),
                format_id: FormatId::Nvfp4E2M1Delta4Scales,
                orig_dtype: "NVFP4".to_string(),
                orig_shape: vec![num_experts, m_rows, k_cols],
                buf1_header: Some(b1_hdr),
                buf2_header: Some(b2_hdr),
                weight_buf1: Arc::clone(&buf1),
                weight_buf2: Some(buf2),
                column_shift_buf: None,
                paired_perm_group: None,
            };
            (weight, buf1)
        };

        let (gate_slab, _gb) = make_slab(1);
        let (up_slab, _ub) = make_slab(2);
        let (down_slab, _db) = make_slab(3);

        // Input activations: [n_tokens, k_cols] BF16 bits (pure integer construction).
        let x_bf16: Vec<u16> = (0..(n_tokens * k_cols))
            .map(|i| 0x3C00u16.wrapping_add(((i % 7) as u16) << 4))
            .collect();
        let x_buf = ctx.allocator.alloc_device_buffer(x_bf16.len() * 2).expect("alloc x");
        ctx.upload_into_device(&x_buf, 0, bytemuck::cast_slice(&x_bf16)).expect("upload x");

        // Packed routes: [tok_ids(n_assign), exp_ids(n_assign), down_tok_ids(n_assign), down_exp_ids(n_assign)]
        let mut route_words = Vec::with_capacity(n_assign * 4);
        route_words.extend_from_slice(&[0u32, 0, 1, 1]);
        route_words.extend_from_slice(&[0u32, 2, 1, 3]);
        route_words.extend_from_slice(&[0u32, 1, 2, 3]);
        route_words.extend_from_slice(&[0u32, 2, 1, 3]);
        let r_buf = ctx.allocator.alloc_device_buffer(route_words.len() * 4).expect("alloc routes");
        ctx.upload_into_device(&r_buf, 0, bytemuck::cast_slice(&route_words)).expect("upload routes");

        let out_bytes = n_assign * m_rows * 2;
        let g_ref = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc g_ref");
        let u_ref = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc u_ref");
        let d_ref = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc d_ref");
        let g_hyb = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc g_hyb");
        let u_hyb = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc u_hyb");
        let d_hyb = ctx.allocator.alloc_device_buffer(out_bytes).expect("alloc d_hyb");

        let mut scratch = MatrixDispatchScratch::allocate(&ctx, n_assign as u32, k_cols as u32, m_rows as u32)
            .expect("scratch");
        let mut hybrid = Nvfp4HybridRunnerState::from_config_and_model(
            Nvfp4HybridRunnerConfig {
                enabled: true,
                enable_gpu_cold_sdma: true,
                max_hot_experts_per_layer: None,
                cpu_threads: Some(2),
            },
            1,
            num_experts as u32,
            true,
        )
        .expect("hybrid init")
        .expect("hybrid active");

        // Reference direct nvfp4_e2m1_delta4_scales path.
        {
            scratch.clear_stage_a_cache();
            let mut rec = ctx.begin_recording(true).expect("rec ref");
            record_nvfp4_moe_3d_pair(
                &ctx, &mut rec, &mut scratch, &gate_slab, &up_slab,
                BufferBinding::whole(&x_buf), BufferBinding::whole(&r_buf), 0,
                BufferBinding::whole(&g_ref), BufferBinding::whole(&u_ref),
                n_tokens as u32, n_assign as u32, NextGenDtype::Bf16,
            ).expect("ref pair");
            scratch.clear_stage_a_cache();
            record_nvfp4_moe_3d(
                &ctx, &mut rec, &mut scratch, &down_slab,
                BufferBinding::whole(&g_ref), BufferBinding::whole(&r_buf), (2 * n_assign) as u32,
                BufferBinding::whole(&d_ref), n_assign as u32, n_assign as u32,
                NextGenDtype::Bf16, true,
            ).expect("ref down");
            let g = rec.finish().expect("finish ref");
            ctx.submit_and_wait(&g).expect("submit ref");
        }

        // Wired hybrid runner integration path.
        {
            scratch.clear_stage_a_cache();
            let mut rec = ctx.begin_recording(true).expect("rec hyb");
            Nvfp4HybridRunnerState::record_moe_3d_pair_or_fallback(
                Some(&mut hybrid), 0, &ctx, &mut rec, &mut scratch, &gate_slab, &up_slab,
                BufferBinding::whole(&x_buf), BufferBinding::whole(&r_buf), 0,
                BufferBinding::whole(&g_hyb), BufferBinding::whole(&u_hyb),
                n_tokens as u32, n_assign as u32, false, NextGenDtype::Bf16,
            ).expect("hyb pair");
            scratch.clear_stage_a_cache();
            Nvfp4HybridRunnerState::record_moe_3d_or_fallback(
                Some(&mut hybrid), 0, &ctx, &mut rec, &mut scratch, &down_slab,
                BufferBinding::whole(&g_hyb), BufferBinding::whole(&r_buf), (2 * n_assign) as u32,
                BufferBinding::whole(&d_hyb), n_assign as u32, n_assign as u32, false, NextGenDtype::Bf16,
            ).expect("hyb down");
            let g = rec.finish().expect("finish hyb");
            ctx.submit_and_wait(&g).expect("submit hyb");
        }

        assert_eq!(hybrid.layer_stats[0].gpu_hot_dispatches, 2);
        assert_eq!(hybrid.layer_stats[0].gpu_hot_assignments, (n_assign * 2) as u64);
        assert!(hybrid.layer_stats[0].last_dispatch_mode.is_some());

        let gr = ctx.download_from_device(&g_ref, 0, out_bytes).expect("dl g_ref");
        let ur = ctx.download_from_device(&u_ref, 0, out_bytes).expect("dl u_ref");
        let dr = ctx.download_from_device(&d_ref, 0, out_bytes).expect("dl d_ref");
        let gh = ctx.download_from_device(&g_hyb, 0, out_bytes).expect("dl g_hyb");
        let uh = ctx.download_from_device(&u_hyb, 0, out_bytes).expect("dl u_hyb");
        let dh = ctx.download_from_device(&d_hyb, 0, out_bytes).expect("dl d_hyb");
        assert_eq!(gh, gr, "gate bit-exact mismatch vs direct NVFP4 3D MoE");
        assert_eq!(uh, ur, "up bit-exact mismatch vs direct NVFP4 3D MoE");
        assert_eq!(dh, dr, "down bit-exact mismatch vs direct NVFP4 3D MoE");
    }

    #[test]
    fn warmth_q16_monotonic_decay_saturation_and_victim_guard() {
        let mut tracker = ExpertWarmthTracker::new(2, 4).expect("tracker");
        tracker.record_hit(0, 1);
        tracker.record_hit(0, 1);
        tracker.record_hit(0, 3);
        let (f1_init, s1_init) = tracker.warmth_of(0, 1);
        assert_eq!(f1_init, 2 * WARMTH_HIT_ONE_Q16);
        assert_eq!(s1_init, 2 * WARMTH_HIT_ONE_Q16);

        let mut prev_f = f1_init;
        let mut prev_s = s1_init;
        for _ in 0..100_000 {
            tracker.decay_layer(0);
            let (f, s) = tracker.warmth_of(0, 1);
            assert!(f <= prev_f && s <= prev_s, "warmth must decay monotonically");
            prev_f = f;
            prev_s = s;
        }
        assert_eq!((prev_f, prev_s), (0, 0));

        // Victim selection ignores -1 and OOB entries (fixes ARGON old_e == -1 bug).
        tracker.record_hit(1, 0);
        tracker.record_hit(1, 0);
        tracker.record_hit(1, 2);
        let resident = [-1i32, 99, 0, 2];
        assert_eq!(tracker.select_coldest_victim(1, &resident), Some((3, 2)));
        assert_eq!(tracker.select_coldest_victim(1, &[-1, -1, 100]), None);
    }

    #[test]
    fn hybrid_cpu_cold_via_disk_source_matches_all_hot_bit_exact() {
        use super::super::disk_expert_source::{
            DiskBackedExpertSource, ExpertDiskLoc, ShardByteRange,
        };
        use std::io::Write;

        let hidden_dim = 32usize;
        let inter_dim = 32usize;
        let num_experts = 4usize;
        let layout = Nvfp4ExpertArenaLayout::modelopt_packed(hidden_dim, inter_dim, num_experts)
            .expect("layout");
        let blob_bytes = layout.expert_stride_bytes;

        let mut shard_bytes = Vec::with_capacity(num_experts * blob_bytes);
        let mut locs = Vec::with_capacity(num_experts);
        let mut scales = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut blob = vec![0u8; blob_bytes];
            for (i, b) in blob.iter_mut().enumerate() {
                // Keep scales in finite positive range for clean E2M1 x E4M3FN verification.
                *b = if (i >= layout.off_gate_scale && i < layout.off_gate_scale + layout.gate_up_scale_bytes)
                    || (i >= layout.off_up_scale && i < layout.off_up_scale + layout.gate_up_scale_bytes)
                    || (i >= layout.off_down_scale && i < layout.off_down_scale + layout.down_scale_bytes)
                {
                    0x38 // 1.0 in UE4M3
                } else {
                    (((e * 5 + i * 3) & 0x0F) | (((e * 7 + i * 11) & 0x0F) << 4)) as u8
                };
            }
            let off = shard_bytes.len() as u64;
            shard_bytes.extend_from_slice(&blob);
            locs.push(ExpertDiskLoc::ContiguousBlob(ShardByteRange {
                shard_idx: 0,
                byte_offset: off,
                byte_len: blob_bytes as u64,
            }));
            scales.push(ExpertGlobalScales {
                gate_s2_f32_bits: 1.0f32.to_bits(),
                up_s2_f32_bits: 1.0f32.to_bits(),
                down_s2_f32_bits: 1.0f32.to_bits(),
            });
        }

        let dir = std::path::PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_qwen4impl/qwen4impl-3/hyb_cold_{}",
            std::process::id()
        ));
        std::fs::create_dir_all(&dir).unwrap();
        let shard_path = dir.join("experts.bin");
        std::fs::File::create(&shard_path).unwrap().write_all(&shard_bytes).unwrap();

        let disk_src = DiskBackedExpertSource::new(
            1,
            num_experts,
            vec![blob_bytes as u64],
            Some(vec![layout]),
            vec![shard_path],
            locs,
            None,
        )
        .expect("disk source");

        let tokens_bf16: Vec<u16> = (0..hidden_dim)
            .map(|i| 0x3C00u16.wrapping_add(((i % 5) as u16) << 4))
            .collect();
        let routes = vec![
            MoERoutePair { token_index: 0, route_slot: 0, expert_id: 0, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 1, expert_id: 1, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 2, expert_id: 2, logit_bf16_bits: 0x3F80 },
            MoERoutePair { token_index: 0, route_slot: 3, expert_id: 3, logit_bf16_bits: 0x3F80 },
        ];
        let weights = vec![0x3E80_0000u32; 4]; // 0.25 each

        // Compute exact reference per-pair outputs for all 4 experts via CPU reference.
        let mut ref_pairs = vec![vec![0u16; hidden_dim]; 4];
        let all_cold_part = LayerRoutePartition {
            gpu_hot_experts: vec![],
            gpu_cold_sdma_experts: vec![],
            cpu_cold_experts: vec![0, 1, 2, 3],
            pair_placements: vec![super::super::hybrid_moe_dispatch::ExpertPlacement::CpuCold; 4],
        };
        let mut ref_runner = Nvfp4HybridRunnerState::from_config_model_and_slot_bytes(
            Nvfp4HybridRunnerConfig {
                enabled: true,
                enable_gpu_cold_sdma: false,
                max_hot_experts_per_layer: Some(1),
                cpu_threads: Some(2),
            },
            1,
            num_experts as u32,
            true,
            blob_bytes as u64,
        )
        .unwrap()
        .unwrap();
        let doorbell = LayerDoorbell::new(1, 4, hidden_dim);
        ref_runner
            .execute_cpu_cold_pairs_bf16(
                0, &layout, &disk_src, &scales, &doorbell, &tokens_bf16, &routes, &all_cold_part, &mut ref_pairs,
            )
            .expect("all ref");
        let mut out_all_hot = vec![0u16; hidden_dim];
        Nvfp4HybridRunnerState::combine_pair_outputs_exact_bf16(
            1, 4, hidden_dim, &ref_pairs, &weights, None, &mut out_all_hot,
        )
        .unwrap();

        // Split hybrid: experts {0, 1} hot, experts {2, 3} cold via DiskBackedExpertSource + doorbell.
        let mut split_runner = Nvfp4HybridRunnerState::from_config_model_and_slot_bytes(
            Nvfp4HybridRunnerConfig {
                enabled: true,
                enable_gpu_cold_sdma: false,
                max_hot_experts_per_layer: Some(2),
                cpu_threads: Some(2),
            },
            1,
            num_experts as u32,
            true,
            blob_bytes as u64,
        )
        .unwrap()
        .unwrap();
        let split_part = split_runner.partition_routes_for_layer(0, &routes, 1);
        assert_eq!(split_part.gpu_hot_experts, vec![0, 1]);
        assert_eq!(split_part.cpu_cold_experts, vec![2, 3]);

        let mut split_pairs = vec![vec![0u16; hidden_dim]; 4];
        // Fill hot pairs 0,1 from reference "GPU" side.
        split_pairs[0].copy_from_slice(&ref_pairs[0]);
        split_pairs[1].copy_from_slice(&ref_pairs[1]);
        // Execute cold pairs 2,3 live from DiskBackedExpertSource + LayerDoorbell + StickyAccI64.
        let cold_ran = split_runner
            .execute_cpu_cold_pairs_bf16(
                0, &layout, &disk_src, &scales, &doorbell, &tokens_bf16, &routes, &split_part, &mut split_pairs,
            )
            .expect("split cold");
        assert_eq!(cold_ran, 2);
        assert_eq!(split_runner.layer_stats[0].cpu_cold_pairs, 2);

        let mut out_split = vec![0u16; hidden_dim];
        Nvfp4HybridRunnerState::combine_pair_outputs_exact_bf16(
            1, 4, hidden_dim, &split_pairs, &weights, None, &mut out_split,
        )
        .unwrap();
        assert_eq!(out_split, out_all_hot, "split hybrid must match all-hot bit-for-bit");

        let _ = std::fs::remove_dir_all(&dir);
    }
}
