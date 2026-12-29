// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Overlapped GPU-hot + CPU-cold routed MoE batch evaluation with exact `StickyAccI64`
//! accumulation and asynchronous background expert-swap promotion
//! (`engine/src/next_gen_runtime/qwen4_hybrid_moe/routed_batch_eval.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch::forward_pass`.
//! Calls: `super::{profile_and_swaps, staging_and_swap_worker, vram_and_ram_loader}`,
//! `crate::next_gen_runtime::{abi, backbone_ops, dispatch_matrix, nvfp4_e2m1_delta4_scales, nvfp4_hybrid_cpu_gpu, vulkan_context}`.

use super::staging_and_swap_worker::{SwapProjSpec, SwapWorkerJob};
use super::vram_and_ram_loader::borrow_expert_slices;
use super::{
    Qwen4HybridMoeState, Qwen4LayerRamBacking, CPU_DOWN_TILE_COUNT, CPU_GU_TILE_COUNT,
    QWEN4_SPEC_MAX_N,
};
use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind, PC_FLAG_KULISCH_SLOT_1,
};
use crate::next_gen_runtime::backbone_ops::{backbone_dtype_code, record_swiglu_mul_typed};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, record_batched_kulisch_indirects, KulischLaneLease, MatrixDispatchScratch,
};
use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::{
    lookup_nvfp4_moe_subheader, Nvfp4Delta4PushConstants,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_regime_planner::{
    default_dma_cold_target, expert_pcie_share, plan_hybrid_moe_step, PCIE_SHARE_NVFP4_Q8,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::doorbell::{
    route_runs_on_cpu, ExpertResidencyHint,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_profile::update_integer_heat;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::gpu_nvfp4_adapter::{
    record_hot_moe_3d_nvfp4, record_hot_moe_3d_pair_nvfp4,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::hybrid_moe_dispatch::{
    partition_layer_routes, ExpertPlacement, HybridColdSplitPolicy,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::moe_align::{
    align_moe_routes_to_tiles, MOE_ALIGN_PAD_SENTINEL,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::moe_combine_exact::combine_moe_bf16_sticky_i64;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::moe_topk::MoERoutePair;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_quant::slice_act_bf16_row;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::resident_sort::{
    active_expert_packed_range, build_resident_sorted_routes, is_resident_sort_eligible,
    ResidentSortEligibility,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::runner_integration::WARMTH_HIT_ONE_Q16;
use crate::next_gen_runtime::subtractive_seven_octave::clamp_subtractive_wg_size;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext, RecordedCommandGraph,
};
use bytemuck::cast_slice;
use std::sync::Arc;
use std::time::Instant;

impl Qwen4HybridMoeState {
    /// Execute one layer's routed MoE experts for a single token (`n_tok = 1`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_routed_layer(
        &mut self,
        ctx: &NextGenVulkanContext,
        mat_scratch: &mut MatrixDispatchScratch,
        layer_idx: usize,
        ids: &[i32],
        vals: &[f32],
        act_bf16: &[u16],
        act_buf_gpu: &VulkanDeviceBuffer,
    ) -> Result<Option<Vec<u16>>, String> {
        self.eval_routed_batch(ctx, mat_scratch, layer_idx, 1, ids, vals, act_bf16, act_buf_gpu)
    }

    /// Execute one layer's routed MoE experts for a batch of `n_tok` (`1..=QWEN4_SPEC_MAX_N`)
    /// tokens concurrently on GPU-hot (`record_hot_moe_3d_nvfp4`) + CPU-cold (`Nvfp4CpuThreadPool`),
    /// running exact per-token `StickyAccI64` combine and **one** Strata swap pass per layer.
    #[allow(clippy::too_many_arguments)]
    #[allow(clippy::too_many_arguments)]
    pub fn eval_routed_batch(
        &mut self,
        ctx: &NextGenVulkanContext,
        mat_scratch: &mut MatrixDispatchScratch,
        layer_idx: usize,
        n_tok: usize,
        ids: &[i32],
        vals: &[f32],
        act_bf16: &[u16],
        act_buf_gpu: &VulkanDeviceBuffer,
    ) -> Result<Option<Vec<u16>>, String> {
        self.eval_routed_batch_with_async_gpu(
            ctx,
            mat_scratch,
            layer_idx,
            n_tok,
            ids,
            vals,
            act_bf16,
            act_buf_gpu,
            None::<fn(&mut NextGenCommandRecorder<'_>, &mut MatrixDispatchScratch) -> Result<(), String>>,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn eval_routed_batch_with_async_gpu<F>(
        &mut self,
        ctx: &NextGenVulkanContext,
        mat_scratch: &mut MatrixDispatchScratch,
        layer_idx: usize,
        n_tok: usize,
        ids: &[i32],
        vals: &[f32],
        act_bf16: &[u16],
        act_buf_gpu: &VulkanDeviceBuffer,
        extra_gpu_work: Option<F>,
    ) -> Result<Option<Vec<u16>>, String>
    where
        F: FnOnce(&mut NextGenCommandRecorder<'_>, &mut MatrixDispatchScratch) -> Result<(), String>,
    {
        if n_tok == 0 || n_tok > QWEN4_SPEC_MAX_N {
            return Err(format!(
                "eval_routed_batch: invalid n_tok={n_tok} (expected 1..={QWEN4_SPEC_MAX_N})"
            ));
        }
        let prof_moe = std::env::var_os("BITLOCK_QWEN4_PROFILE_L0").is_some_and(|v| v == "1");
        let t_m0 = Instant::now();
        self.drain_completed_swaps(ctx);
        let t_after_drain = Instant::now();
        let k_per_tok = self.top_k;
        let d = self.hidden_dim;
        let mut all_routes: Vec<MoERoutePair> = Vec::with_capacity(n_tok * k_per_tok);
        let mut all_weights_bits: Vec<u32> = Vec::with_capacity(n_tok * k_per_tok);
        let mut tok_pair_ranges: Vec<(usize, usize)> = Vec::with_capacity(n_tok);
        let mut all_hot: Vec<(u32, u32, usize)> = Vec::with_capacity(n_tok * k_per_tok);
        let mut all_cold: Vec<(u32, u32, usize)> = Vec::with_capacity(n_tok * k_per_tok);
        let mut is_hot_flat: Vec<bool> = Vec::with_capacity(n_tok * k_per_tok);

        let (layer_lo, _layer_hi) = self.expert_cache.layer_slot_range(layer_idx as u32);
        let pool_exists = self.vram_pools.get(layer_idx).is_some_and(Option::is_some);
        let policy = HybridColdSplitPolicy {
            enable_gpu_cold_sdma: false,
            ..HybridColdSplitPolicy::default()
        };

        // Plan regime & swap share via `dma_regime_planner` (`0` floats).
        let step_plan = plan_hybrid_moe_step(&self.cost_params, n_tok as u32);
        self.last_step_plan = Some(step_plan);
        let _dma_cold_target = default_dma_cold_target(step_plan.cold_experts);
        let _pcie_share = expert_pcie_share(step_plan.cold_experts, PCIE_SHARE_NVFP4_Q8, false);

        for t in 0..n_tok {
            let id_sl = &ids[t * k_per_tok..(t + 1) * k_per_tok];
            let val_sl = &vals[t * k_per_tok..(t + 1) * k_per_tok];
            let start = all_routes.len();
            let mut local_routes = Vec::with_capacity(k_per_tok);
            for (&raw_eid, &w) in id_sl.iter().zip(val_sl.iter()) {
                if raw_eid >= 0 && (raw_eid as usize) < self.num_experts {
                    let pair = MoERoutePair {
                        token_index: t as u32,
                        route_slot: local_routes.len() as u32,
                        expert_id: raw_eid as u32,
                        logit_bf16_bits: 0,
                    };
                    local_routes.push(pair);
                    all_routes.push(pair);
                    all_weights_bits.push(w.to_bits());
                    is_hot_flat.push(false);
                }
            }
            let end = all_routes.len();
            tok_pair_ranges.push((start, end));
            if start == end {
                continue;
            }
            self.warmth.decay_layer(layer_idx);
            for r in &local_routes {
                self.warmth.record_hit(layer_idx, r.expert_id);
                let h_idx = layer_idx * self.num_experts + r.expert_id as usize;
                if let Some(h) = self.expert_heat.get_mut(h_idx) {
                    *h = update_integer_heat(*h, 0, 1);
                }
            }
            let partition = {
                let cache_ref = &self.expert_cache;
                let pool_opt = self.vram_pools.get(layer_idx).and_then(Option::as_ref);
                let in_flight_opt = self.in_flight_slots.get(layer_idx);
                partition_layer_routes(
                    &local_routes,
                    1,
                    policy,
                    &|eid| {
                        let in_vram = if let (Some(pool), Some(global_slot)) =
                            (pool_opt, cache_ref.slot_of(layer_idx as u32, eid))
                        {
                            let ls = (global_slot - layer_lo) as usize;
                            pool.slot_to_expert.get(ls).copied() == Some(eid as i32)
                                && !in_flight_opt
                                    .and_then(|v| v.get(ls))
                                    .copied()
                                    .unwrap_or(false)
                        } else {
                            false
                        };
                        !route_runs_on_cpu(
                            ExpertResidencyHint {
                                in_vram,
                                in_gpu_cold: false,
                            },
                            false,
                            false,
                        )
                    },
                    None,
                )
            };
            for pi in partition.pair_indices_for(ExpertPlacement::GpuHot) {
                let eid = local_routes[pi].expert_id;
                let global_slot = self
                    .expert_cache
                    .touch(layer_idx as u32, eid)
                    .ok_or_else(|| format!("hot expert L{layer_idx} E{eid} vanished"))?;
                let local_slot = global_slot - layer_lo;
                all_hot.push((t as u32, local_slot, start + pi));
                is_hot_flat[start + pi] = true;
            }
            for pi in partition.pair_indices_for(ExpertPlacement::CpuCold) {
                let eid = local_routes[pi].expert_id;
                all_cold.push((t as u32, eid, start + pi));
            }
        }

        if all_routes.is_empty() {
            return Ok(Some(vec![0u16; n_tok * d]));
        }

        let is_disk_cold = matches!(
            self.ram_backings.get(layer_idx),
            Some(Qwen4LayerRamBacking::DiskFallback) | None
        );
        if !all_cold.is_empty() && is_disk_cold && all_hot.is_empty() {
            self.step_stats.disk_fallback_layers += 1;
            return Ok(None);
        }

        // 3. Submit ALL GPU-hot `(tok_idx, local_slot)` pairs in deterministic grouped order
        //    (`resident_sort` when fully resident, `moe_align` tile order otherwise).
        let t_after_part = Instant::now();
        let mut hot_in_flight: Option<(u64, RecordedCommandGraph)> = None;
        let n_hot = all_hot.len();
        let mut hot_emit_order: Vec<usize> = (0..n_hot).collect();
        let mut rec_opt: Option<NextGenCommandRecorder<'_>> = None;
        let mut extra_work_opt = extra_gpu_work;
        if n_hot > 0 {
            if let Some(Some(ref pool)) = self.vram_pools.get(layer_idx) {
                let layer_res_slice = self
                    .expert_cache
                    .layer_residency_slice(layer_idx as u32)
                    .unwrap_or(&[]);
                let eligible = is_resident_sort_eligible(ResidentSortEligibility {
                    requested: true,
                    use_batched_gemm: true,
                    has_expert_cache: pool_exists,
                    layer_resident_slots: layer_res_slice,
                    num_experts: self.num_experts,
                    stream_all: false,
                    layer_stream_empty: true,
                });
                if eligible {
                    let hot_eids: Vec<i32> = all_hot
                        .iter()
                        .map(|&(_t, _slot, flat_pi)| all_routes[flat_pi].expert_id as i32)
                        .collect();
                    if let Ok(sorted) =
                        build_resident_sorted_routes(&hot_eids, self.num_experts, 1)
                    {
                        let mut ordered = Vec::with_capacity(n_hot);
                        for eid in 0..self.num_experts {
                            if let Some((lo, hi)) = active_expert_packed_range(&sorted, eid) {
                                for &orig_tok in &sorted.packed_slot_to_token[lo..hi] {
                                    ordered.push(orig_tok as usize);
                                }
                            }
                        }
                        if ordered.len() == n_hot {
                            hot_emit_order = ordered;
                        }
                    }
                } else if pool.slots_per_layer > 0 {
                    let hot_slots: Vec<i32> =
                        all_hot.iter().map(|&(_t, slot, _)| slot as i32).collect();
                    if let Ok(aligned) =
                        align_moe_routes_to_tiles(&hot_slots, pool.slots_per_layer, 16, None)
                    {
                        let ordered: Vec<usize> = aligned
                            .sorted_pair_ids
                            .into_iter()
                            .filter(|&p| p != MOE_ALIGN_PAD_SENTINEL)
                            .map(|p| p as usize)
                            .collect();
                        if ordered.len() == n_hot {
                            hot_emit_order = ordered;
                        }
                    }
                }
                let mut aux_gu = Vec::with_capacity(n_hot * 2);
                let mut aux_down = Vec::with_capacity(n_hot * 2);
                for (assign, &orig_idx) in hot_emit_order.iter().enumerate() {
                    let (tok_idx, local_slot, _flat_pi) = all_hot[orig_idx];
                    aux_gu.push(tok_idx);
                    aux_gu.push(local_slot);
                    aux_down.push(assign as u32);
                    aux_down.push(local_slot);
                }
                let aux_gu_bytes: &[u8] = cast_slice(&aux_gu);
                let aux_down_bytes: &[u8] = cast_slice(&aux_down);
                self.hot_aux_gu_stage.write_host_bytes(aux_gu_bytes)?;
                self.hot_aux_down_stage.write_host_bytes(aux_down_bytes)?;

                let mut rec = ctx.begin_recording(true)?;
                rec.copy_buffer(
                    self.hot_aux_gu_stage.raw_buffer(),
                    self.hot_aux_gu_buf.raw_buffer(),
                    0,
                    0,
                    aux_gu_bytes.len() as u64,
                );
                rec.copy_buffer(
                    self.hot_aux_down_stage.raw_buffer(),
                    self.hot_aux_down_buf.raw_buffer(),
                    0,
                    0,
                    aux_down_bytes.len() as u64,
                );
                mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
                rec.transfer_to_compute_barrier();
                let bb = backbone_dtype_code(NextGenDtype::Bf16);
                let use_inline_exact = ctx_has_int_dot(ctx)
                    && std::env::var_os("BITLOCK_QWEN4_HOT_COOP").is_none_or(|v| v != "1");
                if use_inline_exact {
                    // Fast inline-BF16 exact path (`moe_nvfp4_gemv_3d_exact_n1_sdot`, Layout E)
                    // paired with zero-D2H cold Kulisch failover on disjoint lanes (`gate`/`up`
                    // concurrent on lanes `0`/`1`, `down` on lane `0`).
                    let wg_x = clamp_subtractive_wg_size(ctx, 128);
                    let pipe = ctx.load_pipeline(
                        "moe_nvfp4_gemv_3d_exact_n1_sdot",
                        NextGenLayoutKind::LayoutE,
                        Some(wg_x),
                    )?;
                    let cold_pipe = ctx.load_pipeline(
                        "epilogue_nvfp4_kulisch_cold_moe_e2m1_delta4_core13",
                        NextGenLayoutKind::LayoutE,
                        Some(clamp_subtractive_wg_size(ctx, 64)),
                    )?;
                    struct PendingHotNvfp4Cold {
                        weight_buf1: BufferBinding,
                        weight_buf2: BufferBinding,
                        input_act: BufferBinding,
                        aux_routes: BufferBinding,
                        output_buf: BufferBinding,
                        push_constants: MatrixPushConstants,
                        kulisch_lane: KulischLaneLease,
                    }
                    let dispatch_exact = |rec: &mut NextGenCommandRecorder<'_>,
                                          slab: &LoadedNextGenWeight,
                                          act_binding: BufferBinding,
                                          aux_binding: BufferBinding,
                                          out_binding: BufferBinding,
                                          kulisch_lane: KulischLaneLease|
                     -> Result<PendingHotNvfp4Cold, String> {
                        let header_buf1 = slab
                            .buf1_header
                            .ok_or_else(|| format!("{}: missing b1 header", slab.logical_name))?;
                        let header_buf2 = slab
                            .buf2_header
                            .ok_or_else(|| format!("{}: missing b2 header", slab.logical_name))?;
                        let weight_buf2 = slab
                            .weight_buf2
                            .as_ref()
                            .ok_or_else(|| format!("{}: missing b2", slab.logical_name))?;
                        let subhdr = lookup_nvfp4_moe_subheader(slab)?;
                        let words_buf1: [u32; 16] = bytemuck::cast(header_buf1);
                        let words_buf2: [u32; 6] = bytemuck::cast(header_buf2);
                        let orig_m = words_buf1[2];
                        let orig_k = words_buf1[3];
                        let num_blk64 = words_buf1[4];
                        let num_m_tiles = orig_m.div_ceil(16);
                        let flags = (NextGenDtype::Bf16.as_u32() & 0xF)
                            | ((NextGenDtype::Bf16.as_u32() & 0xF) << 4)
                            | ((FormatId::Nvfp4E2M1Delta4Scales.as_u32() & 0xF) << 8)
                            | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                        let push_constants: MatrixPushConstants =
                            bytemuck::cast(Nvfp4Delta4PushConstants {
                                m: orig_m,
                                n: n_hot as u32,
                                k: orig_k,
                                num_blk64,
                                flags,
                                split_k_slices: 1,
                                split_k_tiles_per_slice: num_blk64,
                                num_experts_or_survivors: subhdr.num_experts,
                                buf1_tiles_data_u32: words_buf1[6],
                                wide_scale_bitmap_u32: words_buf1[7],
                                wide_scale_table_u32: words_buf1[8],
                                wide_scale_exception_count: words_buf1[9],
                                buf2_tiles_data_u32: words_buf2[4],
                                weight_global_scale_inv_f32_bits: words_buf1[11],
                                act_b1_or_rem_u32: 0,
                                act_x_t_u32: 0,
                                out_row_stride_u32: orig_m.div_ceil(2),
                                bias_word_offset: 0,
                                activation_pair_index: 0,
                                moe_expert_desc_u32: subhdr.expert_effective_global_scale_word_off,
                                num_m_tiles,
                                recip_num_blk64_mul: 0,
                                recip_num_blk64_shift: 0,
                                nvfp4_header_flags: words_buf1[5],
                                funnel_norms_word_off: 0,
                                aux_word_offset: 0,
                                token_offset: 0,
                                group_k_blocks: 1,
                            });
                        let weight_buf1_binding = BufferBinding::whole(&slab.weight_buf1);
                        let weight_buf2_binding = BufferBinding::whole(weight_buf2);
                        rec.dispatch(
                            &pipe,
                            &[
                                weight_buf1_binding,
                                weight_buf2_binding,
                                act_binding,
                                ctx.dummy_binding(),
                                out_binding,
                                aux_binding,
                                kulisch_lane.producer_binding,
                            ],
                            &push_constants,
                            num_m_tiles,
                            1,
                            n_hot as u32,
                        )?;
                        Ok(PendingHotNvfp4Cold {
                            weight_buf1: weight_buf1_binding,
                            weight_buf2: weight_buf2_binding,
                            input_act: act_binding,
                            aux_routes: aux_binding,
                            output_buf: out_binding,
                            push_constants,
                            kulisch_lane,
                        })
                    };
                    let gate_lane = mat_scratch.lease_kulisch_lane(0);
                    let up_lane = mat_scratch.lease_kulisch_lane(1);
                    let pending_gate = dispatch_exact(
                        &mut rec,
                        &pool.gate,
                        BufferBinding::whole(act_buf_gpu),
                        BufferBinding::whole(&self.hot_aux_gu_buf),
                        BufferBinding::whole(&self.hot_gate_out_buf),
                        gate_lane,
                    )?;
                    let pending_up = dispatch_exact(
                        &mut rec,
                        &pool.up,
                        BufferBinding::whole(act_buf_gpu),
                        BufferBinding::whole(&self.hot_aux_gu_buf),
                        BufferBinding::whole(&self.hot_up_out_buf),
                        up_lane,
                    )?;
                    record_batched_kulisch_indirects(
                        &mut rec,
                        &[pending_gate, pending_up],
                        true,
                        |rec, item| {
                            rec.dispatch_indirect(
                                &cold_pipe,
                                &[
                                    item.weight_buf1,
                                    item.weight_buf2,
                                    item.input_act,
                                    ctx.dummy_binding(),
                                    item.output_buf,
                                    item.aux_routes,
                                    item.kulisch_lane.worklist_binding,
                                ],
                                &item.push_constants,
                                item.kulisch_lane.indirect_buffer,
                                item.kulisch_lane.indirect_offset,
                            )
                        },
                    )?;
                    record_swiglu_mul_typed(
                        ctx,
                        &mut rec,
                        BufferBinding::whole(&self.hot_gate_out_buf),
                        BufferBinding::whole(&self.hot_up_out_buf),
                        BufferBinding::whole(&self.hot_act_buf),
                        n_hot as u32,
                        self.inter_dim as u32,
                        bb,
                    )?;
                    rec.compute_barrier();
                    let down_lane = mat_scratch.lease_kulisch_lane(0);
                    let pending_down = dispatch_exact(
                        &mut rec,
                        &pool.down,
                        BufferBinding::whole(&self.hot_act_buf),
                        BufferBinding::whole(&self.hot_aux_down_buf),
                        BufferBinding::whole(&self.hot_down_out_buf),
                        down_lane,
                    )?;
                    record_batched_kulisch_indirects(
                        &mut rec,
                        &[pending_down],
                        true,
                        |rec, item| {
                            rec.dispatch_indirect(
                                &cold_pipe,
                                &[
                                    item.weight_buf1,
                                    item.weight_buf2,
                                    item.input_act,
                                    ctx.dummy_binding(),
                                    item.output_buf,
                                    item.aux_routes,
                                    item.kulisch_lane.worklist_binding,
                                ],
                                &item.push_constants,
                                item.kulisch_lane.indirect_buffer,
                                item.kulisch_lane.indirect_offset,
                            )
                        },
                    )?;
                } else {
                    mat_scratch.clear_stage_a_cache();
                    record_hot_moe_3d_pair_nvfp4(
                        ctx,
                        &mut rec,
                        mat_scratch,
                        &pool.gate,
                        &pool.up,
                        BufferBinding::whole(act_buf_gpu),
                        BufferBinding::whole(&self.hot_aux_gu_buf),
                        0,
                        BufferBinding::whole(&self.hot_gate_out_buf),
                        BufferBinding::whole(&self.hot_up_out_buf),
                        n_tok as u32,
                        n_hot as u32,
                        NextGenDtype::Bf16,
                    )?;
                    record_swiglu_mul_typed(
                        ctx,
                        &mut rec,
                        BufferBinding::whole(&self.hot_gate_out_buf),
                        BufferBinding::whole(&self.hot_up_out_buf),
                        BufferBinding::whole(&self.hot_act_buf),
                        n_hot as u32,
                        self.inter_dim as u32,
                        bb,
                    )?;
                    rec.compute_barrier();
                    mat_scratch.clear_stage_a_cache();
                    record_hot_moe_3d_nvfp4(
                        ctx,
                        &mut rec,
                        mat_scratch,
                        &pool.down,
                        BufferBinding::whole(&self.hot_act_buf),
                        BufferBinding::whole(&self.hot_aux_down_buf),
                        0,
                        BufferBinding::whole(&self.hot_down_out_buf),
                        n_hot as u32,
                        n_hot as u32,
                        NextGenDtype::Bf16,
                        true,
                    )?;
                }
                rec.compute_to_transfer_barrier();
                rec.copy_buffer(
                    self.hot_down_out_buf.raw_buffer(),
                    self.hot_down_out_stage.raw_buffer(),
                    0,
                    0,
                    (n_hot * d * 2) as u64,
                );
                if let Some(extra_fn) = extra_work_opt.take() {
                    extra_fn(&mut rec, mat_scratch)?;
                }
                rec_opt = Some(rec);
            }
        }
        if rec_opt.is_none() {
            if let Some(extra_fn) = extra_work_opt.take() {
                let mut rec = ctx.begin_recording(true)?;
                mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
                extra_fn(&mut rec, mat_scratch)?;
                rec_opt = Some(rec);
            }
        }
        if let Some(rec) = rec_opt {
            let graph = rec.finish()?;
            let fence = ctx.submit_async(&graph)?;
            hot_in_flight = Some((fence, graph));
        }
        self.step_stats.vram_hits += n_hot as u64;

        // 4. Concurrently execute ALL CPU-cold pairs across ALL `n_tok` tokens in ONE pool launch!
        let t_cold = Instant::now();
        let n_cold = all_cold.len();
        self.step_stats.cpu_cold_evals += n_cold as u64;
        if n_cold > 0 {
            if let Some(Qwen4LayerRamBacking::RamComplement {
                arena,
                layout,
                stride_bytes,
            }) = self.ram_backings.get(layer_idx)
            {
                let mut acts_s = Vec::with_capacity(n_tok);
                for t in 0..n_tok {
                    acts_s.push(slice_act_bf16_row(&act_bf16[t * d..(t + 1) * d])?);
                }
                let acts_arc = Arc::new(acts_s);
                let arena_bytes = Arc::clone(&arena.bytes);
                let arena_plan = arena.plan.clone();
                let layout_copy = *layout;
                let stride = *stride_bytes;
                let inter_dim = self.inter_dim;
                let hidden_dim = self.hidden_dim;
                let gu_rows_per_tile = self.gu_rows_per_tile;
                let down_rows_per_tile = self.down_rows_per_tile;
                let cold_jobs: Vec<(usize, usize)> = all_cold
                    .iter()
                    .map(|&(t, eid, _)| (t as usize, eid as usize))
                    .collect();
                let jobs_arc = Arc::new(cold_jobs);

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
                    let slot = &p1_bytes[off..off + stride];
                    let slices = borrow_expert_slices(slot, &layout_copy);
                    let act = &p1_acts[tok_idx];
                    p1_scratch.phase1_write_gu_tile(
                        job_idx,
                        row_start,
                        row_count,
                        &slices,
                        act,
                    );
                });

                let p2_bytes = arena_bytes;
                let p2_plan = arena_plan;
                let p2_jobs = jobs_arc;
                let p2_scratch = Arc::clone(&self.job_scratch);
                let p2_fn = Arc::new(move |job_idx: usize, tile_idx: usize| {
                    let row_start = tile_idx * down_rows_per_tile;
                    if row_start >= hidden_dim {
                        return;
                    }
                    let row_count = (hidden_dim - row_start).min(down_rows_per_tile);
                    let (_tok_idx, eid) = p2_jobs[job_idx];
                    let off = p2_plan.offset_of(0, eid).expect("expert in RAM complement") as usize;
                    let slot = &p2_bytes[off..off + stride];
                    let slices = borrow_expert_slices(slot, &layout_copy);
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

                for (job_idx, &(_t, _eid, flat_pi)) in all_cold.iter().enumerate() {
                    self.cold_pair_outputs_bf16[flat_pi]
                        .copy_from_slice(self.job_scratch.down_row_slice(job_idx));
                }
            } else {
                if let Some((fence, _graph)) = hot_in_flight.take() {
                    let _ = ctx.wait_timeline(fence);
                }
                self.step_stats.disk_fallback_layers += 1;
                return Ok(None);
            }
        }
        self.step_stats.cold_cpu_us += t_cold.elapsed().as_micros() as u64;

        // 5. Wait on overlapped GPU-hot (+ async `shared_expert`) work & read straight from
        //    persistent mapped staging (`0` sync allocs!).
        let t_hw = Instant::now();
        if let Some((fence, _graph)) = hot_in_flight.take() {
            ctx.wait_timeline(fence)?;
            if n_hot > 0 {
                let down_bytes = &self
                    .hot_down_out_stage
                    .as_mapped_slice()
                    .ok_or_else(|| "hot_down_out_stage not mapped".to_string())?[..n_hot * d * 2];
                let down_words: &[u16] = cast_slice(down_bytes);
                for (assign, &orig_idx) in hot_emit_order.iter().enumerate() {
                    let (_t, _slot, flat_pi) = all_hot[orig_idx];
                    self.hot_pair_outputs_bf16[flat_pi]
                        .copy_from_slice(&down_words[assign * d..(assign + 1) * d]);
                }
            }
        }
        self.step_stats.hot_wait_us += t_hw.elapsed().as_micros() as u64;

        // 6. Exact order-independent StickyAccI64 combine per token in canonical `0..top_k` order!
        let t_after_hw = Instant::now();
        let mut out_bf16 = vec![0u16; n_tok * d];
        for (t, &(start, end)) in tok_pair_ranges.iter().enumerate() {
            if start == end {
                continue;
            }
            let pair_refs: Vec<&[u16]> = (start..end)
                .map(|pi| {
                    if is_hot_flat[pi] {
                        self.hot_pair_outputs_bf16[pi].as_slice()
                    } else {
                        self.cold_pair_outputs_bf16[pi].as_slice()
                    }
                })
                .collect();
            combine_moe_bf16_sticky_i64(
                &pair_refs,
                &all_weights_bits[start..end],
                None,
                d,
                &mut out_bf16[t * d..(t + 1) * d],
            )?;
        }

        let t_after_combine = Instant::now();
        if prof_moe && layer_idx == 10 {
            let drain_us = (t_after_drain - t_m0).as_micros();
            let part_us = (t_after_part - t_after_drain).as_micros();
            let hot_sub_us = (t_cold - t_after_part).as_micros();
            let cold_us = (t_hw - t_cold).as_micros();
            let hw_us = (t_after_hw - t_hw).as_micros();
            let comb_us = (t_after_combine - t_after_hw).as_micros();
            eprintln!("[qwen4_moe_prof] L{layer_idx} n={n_tok} hot={n_hot} cold={n_cold} drain={drain_us}us part={part_us}us hot_sub={hot_sub_us}us cold={cold_us}us hw={hw_us}us comb={comb_us}us");
        }
        // 7. Non-blocking background Strata dynamic swap dispatch (`0` SSD reads on decode thread!):
        //    - Victims are immediately detached (`slot_to_expert[s] = -1`, `in_flight_slots[s] = true`).
        //    - Background `qwen4-swap-io` worker reads `b1/b2/eff` into cached host RAM.
        //    - `drain_completed_swaps()` performs one linear copy + async H2D and only exposes
        //      `(cold_eid, local_slot)` to GPU-hot strictly after `completed_value() >= fence`.
        let t_sw = Instant::now();
        if !all_cold.is_empty() && self.max_swaps_per_layer > 0 {
            let missed_eids: Vec<u32> = all_cold.iter().map(|&(_t, e, _)| e).collect();
            let _ = self.enqueue_foresight_swaps(layer_idx, &missed_eids);

            let mut planned: Vec<(u32, usize, Option<u32>)> =
                Vec::with_capacity(self.max_swaps_per_layer);
            for &(_t, cold_eid, _flat_pi) in &all_cold {
                if planned.len() >= self.max_swaps_per_layer {
                    break;
                }
                if planned.iter().any(|&(e, _, _)| e == cold_eid) {
                    continue;
                }
                if self
                    .has_wide_exception
                    .get(layer_idx)
                    .and_then(|v| v.get(cold_eid as usize))
                    .copied()
                    .unwrap_or(true)
                {
                    continue;
                }
                let Some(Some(ref mut pool)) = self.vram_pools.get_mut(layer_idx) else {
                    break;
                };
                if pool.slot_to_expert.contains(&(cold_eid as i32)) {
                    continue;
                }
                if self
                    .pending_expert_mask
                    .get(layer_idx * self.num_experts + cold_eid as usize)
                    .copied()
                    .unwrap_or(1)
                    != 0
                {
                    continue;
                }
                let mut evicted_eid: Option<u32> = None;
                let target_slot: Option<usize> = if let Some((empty_idx, _)) = pool
                    .slot_to_expert
                    .iter()
                    .enumerate()
                    .find(|&(idx, &eid)| {
                        eid < 0
                            && !self
                                .in_flight_slots
                                .get(layer_idx)
                                .and_then(|v| v.get(idx))
                                .copied()
                                .unwrap_or(true)
                    }) {
                    Some(empty_idx)
                } else if let Some((local_s, victim_eid)) = self
                    .warmth
                    .select_coldest_victim(layer_idx, &pool.slot_to_expert)
                {
                    let slot_busy = self
                        .in_flight_slots
                        .get(layer_idx)
                        .and_then(|v| v.get(local_s))
                        .copied()
                        .unwrap_or(true);
                    let (_cf, cs) = self.warmth.warmth_of(layer_idx, cold_eid);
                    let (_vf, vs) = self.warmth.warmth_of(layer_idx, victim_eid);
                    let should_evict = !slot_busy
                        && if vs == 0 {
                            cs > 0
                        } else {
                            let threshold = vs
                                .saturating_add(vs >> 2)
                                .saturating_add(WARMTH_HIT_ONE_Q16 >> 2);
                            cs >= threshold
                        };
                    if should_evict {
                        evicted_eid = Some(victim_eid);
                        Some(local_s)
                    } else {
                        None
                    }
                } else {
                    None
                };
                if let Some(local_slot) = target_slot {
                    if let Some(ve) = evicted_eid {
                        self.expert_resident_mask[layer_idx * self.num_experts + ve as usize] = 0;
                    }
                    pool.slot_to_expert[local_slot] = -1;
                    if let Some(f) = self
                        .in_flight_slots
                        .get_mut(layer_idx)
                        .and_then(|v| v.get_mut(local_slot))
                    {
                        *f = true;
                    }
                    if let Some(pm) = self
                        .pending_expert_mask
                        .get_mut(layer_idx * self.num_experts + cold_eid as usize)
                    {
                        *pm = 1;
                    }
                    planned.push((cold_eid, local_slot, evicted_eid));
                }
            }
            if !planned.is_empty() {
                if let (Some(Some(ref pool)), Some(locs), Some(ref tx)) = (
                    self.vram_pools.get(layer_idx),
                    self.expert_locs.get(layer_idx),
                    &self.swap_tx,
                ) {
                    if let (Some(ref gate_loc), Some(ref up_loc), Some(ref down_loc)) =
                        (&locs.gate, &locs.up, &locs.down)
                    {
                        let projs: Vec<[SwapProjSpec; 3]> = planned
                            .iter()
                            .map(|&(cold_eid, local_slot, _)| {
                                [
                                    SwapProjSpec {
                                        loc: gate_loc.clone(),
                                        b1_exp_bytes: pool.gate_b1_expert_bytes,
                                        b2_exp_bytes: pool.gate_b2_expert_bytes,
                                        cold_eid: cold_eid as usize,
                                        local_slot,
                                        has_global_scale: (gate_loc.h1.flags
                                            & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE)
                                            != 0,
                                    },
                                    SwapProjSpec {
                                        loc: up_loc.clone(),
                                        b1_exp_bytes: pool.up_b1_expert_bytes,
                                        b2_exp_bytes: pool.up_b2_expert_bytes,
                                        cold_eid: cold_eid as usize,
                                        local_slot,
                                        has_global_scale: (up_loc.h1.flags
                                            & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE)
                                            != 0,
                                    },
                                    SwapProjSpec {
                                        loc: down_loc.clone(),
                                        b1_exp_bytes: pool.down_b1_expert_bytes,
                                        b2_exp_bytes: pool.down_b2_expert_bytes,
                                        cold_eid: cold_eid as usize,
                                        local_slot,
                                        has_global_scale: (down_loc.h1.flags
                                            & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE)
                                            != 0,
                                    },
                                ]
                            })
                            .collect();
                        if tx
                            .try_send(SwapWorkerJob {
                                layer_idx,
                                planned: planned.clone(),
                                projs,
                            })
                            .is_ok()
                        {
                            // Record zero-copy slot rotation in `ExchangeRotationPool`.
                            if let Some(Some(ref mut ex_pool)) =
                                self.exchange_pools.get_mut(layer_idx)
                            {
                                let blob_bytes = ex_pool.blob_bytes();
                                for &(incoming_cold, _ls, evicted_opt) in &planned {
                                    if let Some(victim) = evicted_opt {
                                        if let Some(spare_view) = ex_pool.spare_view(0) {
                                            let _ = ex_pool.commit_rotation(
                                                victim as usize,
                                                incoming_cold as usize,
                                                0,
                                                spare_view,
                                                blob_bytes,
                                            );
                                        }
                                    }
                                }
                            }
                            self.doorbell_seq = self.doorbell_seq.wrapping_add(1);
                        } else {
                            // Worker queue full: restore detached victims cleanly without blocking.
                            self.swaps_skipped_busy = self.swaps_skipped_busy.saturating_add(1);
                            for &(cold_eid, local_slot, victim_opt) in &planned {
                                if let Some(f) = self
                                    .in_flight_slots
                                    .get_mut(layer_idx)
                                    .and_then(|v| v.get_mut(local_slot))
                                {
                                    *f = false;
                                }
                                if let Some(pm) = self
                                    .pending_expert_mask
                                    .get_mut(layer_idx * self.num_experts + cold_eid as usize)
                                {
                                    *pm = 0;
                                }
                                if let Some(victim) = victim_opt {
                                    if let Some(Some(ref mut pool)) =
                                        self.vram_pools.get_mut(layer_idx)
                                    {
                                        if local_slot < pool.slot_to_expert.len() {
                                            pool.slot_to_expert[local_slot] = victim as i32;
                                        }
                                    }
                                    if let Some(m) = self
                                        .expert_resident_mask
                                        .get_mut(layer_idx * self.num_experts + victim as usize)
                                    {
                                        *m = 1;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        self.step_stats.swap_us += t_sw.elapsed().as_micros() as u64;

        Ok(Some(out_bf16))
    }
}
