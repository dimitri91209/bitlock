// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Expert heat-profile persistence, doorbell cold polling, foresight swap enqueuing,
//! and non-blocking DMA swap completion draining
//! (`engine/src/next_gen_runtime/qwen4_hybrid_moe/profile_and_swaps.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_hybrid_moe::routed_batch_eval`, `crate::next_gen_runtime::qwen4_layer_dispatch`.
//! Calls: `super::{staging_and_swap_worker, vram_and_ram_loader}`, `crate::next_gen_runtime::{nvfp4_hybrid_cpu_gpu, vulkan_context}`.

use super::staging_and_swap_worker::{PendingSwapEntry, VulkanForesightAdapter};
use super::vram_and_ram_loader::borrow_expert_slices;
use super::{
    Qwen4HybridMoeState, Qwen4LayerRamBacking, Qwen4MoeStepStats, CPU_DOWN_TILE_COUNT,
    CPU_GU_TILE_COUNT, QWEN4_SPEC_MAX_N,
};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    NVFP4_BUF1_HEADER_WORDS, NVFP4_BUF2_HEADER_WORDS, NVFP4_MOE_SUBHEADER_WORDS,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::bounce_ring::BOUNCE_RING_SLOTS;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_regime_planner::HybridMoeStepPlan;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::doorbell::{
    decode_route_entry, ExpertResidencyHint,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_cache::NoPeerOwnership;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_profile::{
    rank_learned_profile, read_expert_profile, write_expert_profile_atomic,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::memory_planner::MemoryPlan;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_quant::slice_act_bf16_row;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::path::Path;
use std::sync::Arc;

impl Qwen4HybridMoeState {
    /// Load a `STRP` warm-start expert profile into `expert_heat`/`profile_prior` and seed
    /// `expert_cache` (remembering `path` for atomic save on drop).
    pub fn load_or_init_profile(&mut self, path: impl AsRef<Path>) -> Result<usize, String> {
        let p = path.as_ref();
        self.profile_path = Some(p.to_path_buf());
        if !p.exists() {
            return Ok(0);
        }
        let prof = read_expert_profile(p, self.summary.num_layers as u32, self.num_experts as u32)?;
        let count = prof.ranked.len();
        self.profile_prior = prof.ranked;
        let _ = self
            .expert_cache
            .seed_from_profile(&self.profile_prior, &NoPeerOwnership);
        Ok(count)
    }

    /// Persist the learned exact-integer expert profile atomically in `STRP` format.
    pub fn save_profile(&self, path: impl AsRef<Path>) -> Result<(), String> {
        let ranked = rank_learned_profile(
            self.summary.num_layers as u32,
            self.num_experts as u32,
            &self.expert_resident_mask,
            &self.expert_heat,
            &self.profile_prior,
        )?;
        write_expert_profile_atomic(
            path,
            self.summary.num_layers as u32,
            self.num_experts as u32,
            &ranked,
        )
    }

    /// Return the planned VRAM/KV residency summary computed during `load()`.
    pub fn memory_plan(&self) -> Option<&MemoryPlan> {
        self.memory_plan.as_ref()
    }

    /// Return the last `dma_regime_planner` step plan (`0` floats).
    pub fn last_step_plan(&self) -> Option<HybridMoeStepPlan> {
        self.last_step_plan
    }

    /// Poll `doorbells[layer_idx]` for published activation + route pairs, run the exact
    /// lock-free 2-phase `8x8` cold CPU pool, and publish completion via `complete_batch`.
    pub fn poll_doorbell_and_eval_cold(
        &mut self,
        layer_idx: usize,
        step_seq: u32,
        max_spins: Option<usize>,
    ) -> Result<Option<Vec<u16>>, String> {
        let Some(db) = self.doorbells.get(layer_idx) else {
            return Ok(None);
        };
        if !db.need_cpu() {
            return Ok(Some(Vec::new()));
        }
        let n_miss = db.n_cpu_miss();
        let n_tok = QWEN4_SPEC_MAX_N.min(n_miss.max(1));
        let act_bf16 = db
            .wait_and_read_act(n_tok, step_seq, max_spins)
            .map_err(|e| format!("doorbell act L{layer_idx}: {e:?}"))?;
        let residency: Vec<ExpertResidencyHint> = (0..self.num_experts)
            .map(|eid| ExpertResidencyHint {
                in_vram: self.expert_cache.slot_of(layer_idx as u32, eid as u32).is_some(),
                in_gpu_cold: false,
            })
            .collect();
        let route = db
            .wait_and_read_route(n_miss.max(1), &residency, false, step_seq, max_spins)
            .map_err(|e| format!("doorbell route L{layer_idx}: {e:?}"))?;
        if route.cpu_miss_pairs.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let Some(Qwen4LayerRamBacking::RamComplement {
            arena,
            layout,
            stride_bytes,
        }) = self.ram_backings.get(layer_idx)
        else {
            return Ok(None);
        };
        let d = self.hidden_dim;
        let inter_dim = self.inter_dim;
        let gu_rows_per_tile = self.gu_rows_per_tile;
        let down_rows_per_tile = self.down_rows_per_tile;
        let act_s = slice_act_bf16_row(&act_bf16[..d])?;
        let acts_arc = Arc::new(vec![act_s]);
        let mut upload_pairs: Vec<i32> = Vec::with_capacity(route.cpu_miss_pairs.len());
        let mut cold_jobs: Vec<(usize, usize)> = Vec::with_capacity(route.cpu_miss_pairs.len());
        for &pi in &route.cpu_miss_pairs {
            let raw_id = route.raw_ids[pi];
            let (Some(eid), _forced) = decode_route_entry(raw_id) else {
                continue;
            };
            upload_pairs.push(pi as i32);
            cold_jobs.push((0usize, eid));
        }
        let n_cold = cold_jobs.len();
        if n_cold == 0 {
            return Ok(Some(Vec::new()));
        }
        let jobs_arc = Arc::new(cold_jobs);
        let arena_bytes = Arc::clone(&arena.bytes);
        let arena_plan = arena.plan.clone();
        let layout_copy = *layout;
        let stride = *stride_bytes;
        let p1_bytes = Arc::clone(&arena_bytes);
        let p1_plan = arena_plan.clone();
        let p1_jobs = Arc::clone(&jobs_arc);
        let p1_acts = Arc::clone(&acts_arc);
        let p1_scratch = Arc::clone(&self.job_scratch);
        let p1_fn = Arc::new(move |job_idx: usize, tile_idx: usize| {
            let row_start = tile_idx * gu_rows_per_tile;
            if row_start >= inter_dim {
                return;
            }
            let row_count = (inter_dim - row_start).min(gu_rows_per_tile);
            let (tok_idx, eid) = p1_jobs[job_idx];
            let off = p1_plan.offset_of(0, eid).expect("expert in RAM complement") as usize;
            let slices = borrow_expert_slices(&p1_bytes[off..off + stride], &layout_copy);
            let act = &p1_acts[tok_idx];
            p1_scratch.phase1_write_gu_tile(job_idx, row_start, row_count, &slices, act);
        });
        let p2_bytes = arena_bytes;
        let p2_plan = arena_plan;
        let p2_jobs = jobs_arc;
        let p2_scratch = Arc::clone(&self.job_scratch);
        let p2_fn = Arc::new(move |job_idx: usize, tile_idx: usize| {
            let row_start = tile_idx * down_rows_per_tile;
            if row_start >= d {
                return;
            }
            let row_count = (d - row_start).min(down_rows_per_tile);
            let (_tok_idx, eid) = p2_jobs[job_idx];
            let off = p2_plan.offset_of(0, eid).expect("expert in RAM complement") as usize;
            let slices = borrow_expert_slices(&p2_bytes[off..off + stride], &layout_copy);
            p2_scratch.phase2_read_and_write_down_tile(job_idx, row_start, row_count, &slices);
        });
        self.job_scratch.reset_for_batch(n_cold);
        self.cpu_pool.run_fused_two_phase(
            n_cold,
            CPU_GU_TILE_COUNT,
            CPU_DOWN_TILE_COUNT,
            p1_fn,
            p2_fn,
        )?;
        let mut out_rows = vec![0u16; n_cold * d];
        for job_idx in 0..n_cold {
            out_rows[job_idx * d..(job_idx + 1) * d]
                .copy_from_slice(self.job_scratch.down_row_slice(job_idx));
        }
        let _ = inter_dim;
        let _ = down_rows_per_tile;
        db.complete_batch(&upload_pairs, &out_rows, step_seq)
            .map_err(|e| format!("doorbell complete L{layer_idx}: {e:?}"))?;
        Ok(Some(out_rows))
    }

    /// Record missed experts into [`ForesightSwapState`] and enqueue non-blocking prefetch swaps
    /// for up to `max_swaps_per_layer` eligible experts (never blocking on in-flight fences).
    pub fn enqueue_foresight_swaps(
        &mut self,
        layer_idx: usize,
        missed_experts: &[u32],
    ) -> Result<usize, String> {
        if missed_experts.is_empty() || self.max_swaps_per_layer == 0 {
            return Ok(0);
        }
        self.foresight.advance_window();
        let mut adapter = VulkanForesightAdapter {
            ctx: &self.ctx_ref,
            queued: Vec::with_capacity(self.max_swaps_per_layer),
        };
        for &eid in missed_experts {
            let is_wide = self
                .has_wide_exception
                .get(layer_idx)
                .and_then(|v| v.get(eid as usize))
                .copied()
                .unwrap_or(true);
            let src_key = ((layer_idx as u64) << 32) | (eid as u64);
            let _ = self.foresight.take(layer_idx, eid as usize, &mut adapter);
            let _ = self
                .foresight
                .note_miss(layer_idx, eid as usize, src_key, is_wide, &mut adapter);
        }
        Ok(adapter.queued.len())
    }

    /// Reclaim completed GPU H2D swaps (exposing newly resident experts) and submit any
    /// finished background SSD reads non-blockingly (`0` disk I/O on the decode thread).
    pub(super) fn drain_completed_swaps(&mut self, ctx: &NextGenVulkanContext) {
        let completed = self.ctx_ref.timeline.completed_value().unwrap_or(0);
        for slot in &mut self.pending_swaps {
            let is_done = slot.as_ref().is_some_and(|e| completed >= e.fence);
            if !is_done {
                continue;
            }
            if let Some(entry) = slot.take() {
                let (layer_lo, _layer_hi) = self.expert_cache.layer_slot_range(entry.layer_idx as u32);
                for (cold_eid, local_slot, victim_opt) in entry.planned {
                    if let Some(flags) = self.in_flight_slots.get_mut(entry.layer_idx) {
                        if let Some(f) = flags.get_mut(local_slot) {
                            *f = false;
                        }
                    }
                    if let Some(pm) = self
                        .pending_expert_mask
                        .get_mut(entry.layer_idx * self.num_experts + cold_eid as usize)
                    {
                        *pm = 0;
                    }
                    let global_slot = layer_lo + (local_slot as u32);
                    let admitted_local: Option<usize> = if let Some(victim) = victim_opt {
                        self.expert_cache
                            .commit_reuse(entry.layer_idx as u32, cold_eid, global_slot, victim)
                            .ok()
                            .map(|()| local_slot)
                    } else {
                        self.expert_cache
                            .admit(entry.layer_idx as u32, cold_eid)
                            .map(|gs| (gs - layer_lo) as usize)
                    };
                    if let Some(actual_ls) = admitted_local {
                        if let Some(Some(ref mut pool)) = self.vram_pools.get_mut(entry.layer_idx) {
                            if actual_ls < pool.slot_to_expert.len() {
                                pool.slot_to_expert[actual_ls] = cold_eid as i32;
                            }
                        }
                        if let Some(m) = self
                            .expert_resident_mask
                            .get_mut(entry.layer_idx * self.num_experts + cold_eid as usize)
                        {
                            *m = 1;
                        }
                        self.step_stats.swaps_promoted += 1;
                    }
                }
            }
        }

        // Submit finished background SSD reads into free ring slots (`copy_from_slice` + async H2D).
        while let Ok(ready) = self.swap_rx.try_recv() {
            let Some(buf_idx) = self.try_acquire_free_swap_slot() else {
                // Ring full: restore detached victims cleanly so VRAM slots stay warm.
                for &(cold_eid, local_slot, victim_opt) in &ready.planned {
                    if let Some(f) = self
                        .in_flight_slots
                        .get_mut(ready.layer_idx)
                        .and_then(|v| v.get_mut(local_slot))
                    {
                        *f = false;
                    }
                    if let Some(pm) = self
                        .pending_expert_mask
                        .get_mut(ready.layer_idx * self.num_experts + cold_eid as usize)
                    {
                        *pm = 0;
                    }
                    if let Some(victim) = victim_opt {
                        if let Some(Some(ref mut pool)) = self.vram_pools.get_mut(ready.layer_idx) {
                            if local_slot < pool.slot_to_expert.len() {
                                pool.slot_to_expert[local_slot] = victim as i32;
                            }
                        }
                        if let Some(m) = self
                            .expert_resident_mask
                            .get_mut(ready.layer_idx * self.num_experts + victim as usize)
                        {
                            *m = 1;
                        }
                    }
                }
                self.swaps_skipped_busy = self.swaps_skipped_busy.saturating_add(1);
                continue;
            };
            let mut submitted = false;
            if ready.staged_bytes.len() <= self.swap_staging_cap {
                if let Some(Some(ref pool)) = self.vram_pools.get(ready.layer_idx) {
                    let staging_raw = self.swap_staging_bufs[buf_idx].raw_buffer();
                    if let Some(mapped) = self.swap_staging_bufs[buf_idx].as_mapped_slice_mut() {
                        mapped[..ready.staged_bytes.len()].copy_from_slice(&ready.staged_bytes);
                        if let Ok(mut rec) = ctx.begin_recording(true) {
                            for &(kind, local_slot, b1_off, b1_len, b2_off, b2_len, eff_off) in
                                &ready.slices
                            {
                                let (dst, eff_base) = match kind {
                                    0 => (&pool.gate, pool.gate_eff_off_bytes),
                                    1 => (&pool.up, pool.up_eff_off_bytes),
                                    _ => (&pool.down, pool.down_eff_off_bytes),
                                };
                                let dst_b1_off =
                                    (NVFP4_BUF1_HEADER_WORDS + NVFP4_MOE_SUBHEADER_WORDS) as u64
                                        * 4
                                        + (local_slot as u64) * (b1_len as u64);
                                let dst_b2_off = (NVFP4_BUF2_HEADER_WORDS as u64) * 4
                                    + (local_slot as u64) * (b2_len as u64);
                                let dst_eff_off = eff_base + (local_slot as u64) * 4;
                                rec.copy_buffer(
                                    staging_raw,
                                    dst.weight_buf1.raw_buffer(),
                                    b1_off as u64,
                                    dst_b1_off,
                                    b1_len as u64,
                                );
                                rec.copy_buffer(
                                    staging_raw,
                                    dst.weight_buf1.raw_buffer(),
                                    eff_off as u64,
                                    dst_eff_off,
                                    4,
                                );
                                if let Some(ref b2) = dst.weight_buf2 {
                                    rec.copy_buffer(
                                        staging_raw,
                                        b2.raw_buffer(),
                                        b2_off as u64,
                                        dst_b2_off,
                                        b2_len as u64,
                                    );
                                }
                            }
                            if let Ok(swap_g) = rec.finish() {
                                if let Ok(fence) = ctx.submit_async(&swap_g) {
                                    self.pending_swaps[buf_idx] = Some(PendingSwapEntry {
                                        fence,
                                        _graph: swap_g,
                                        layer_idx: ready.layer_idx,
                                        planned: ready.planned.clone(),
                                    });
                                    submitted = true;
                                }
                            }
                        }
                    }
                }
            }
            if !submitted {
                for &(cold_eid, local_slot, victim_opt) in &ready.planned {
                    if let Some(f) = self
                        .in_flight_slots
                        .get_mut(ready.layer_idx)
                        .and_then(|v| v.get_mut(local_slot))
                    {
                        *f = false;
                    }
                    if let Some(pm) = self
                        .pending_expert_mask
                        .get_mut(ready.layer_idx * self.num_experts + cold_eid as usize)
                    {
                        *pm = 0;
                    }
                    if let Some(victim) = victim_opt {
                        if let Some(Some(ref mut pool)) = self.vram_pools.get_mut(ready.layer_idx) {
                            if local_slot < pool.slot_to_expert.len() {
                                pool.slot_to_expert[local_slot] = victim as i32;
                            }
                        }
                        if let Some(m) = self
                            .expert_resident_mask
                            .get_mut(ready.layer_idx * self.num_experts + victim as usize)
                        {
                            *m = 1;
                        }
                    }
                }
            }
        }
    }

    /// Find an already-completed or empty ring slot without blocking the decode thread.
    pub(super) fn try_acquire_free_swap_slot(&mut self) -> Option<usize> {
        let completed = self.ctx_ref.timeline.completed_value().unwrap_or(0);
        for offset in 0..BOUNCE_RING_SLOTS {
            let idx = (self.next_swap_buf_idx + offset) % BOUNCE_RING_SLOTS;
            let is_free = match self.pending_swaps[idx].as_ref() {
                None => true,
                Some(entry) => completed >= entry.fence,
            };
            if is_free {
                self.next_swap_buf_idx = (idx + 1) % BOUNCE_RING_SLOTS;
                return Some(idx);
            }
        }
        None
    }

    /// Return and reset per-token dynamic hot/cold telemetry counters.
    pub fn take_step_stats(&mut self) -> Qwen4MoeStepStats {
        let s = self.step_stats;
        self.step_stats = Qwen4MoeStepStats::default();
        s
    }

}
