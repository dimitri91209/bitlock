// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Startup-cached Vulkan decode graph bank, speculative burst recorder, and argmax helper
//! (`engine/src/next_gen_runtime/model_families/decode_graphs.rs`).
//!
//! Diagnostic Cold-L3 stage profiling (`BITLOCK_NEXTGEN_PROFILE=1`) lives in
//! `model_families/decode_profiler.rs` (`Core Rule 4`).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::next_gen_runtime::{abi, speculative_burst, stochastic_sampling, vulkan_context}`.

use crate::backends::vulkan::pipeline_cache::VulkanDescriptorRing;
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype, SpecControlState, SpecThresholdConfig};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::model_families::config_and_weights::{
    LayerFfnWeights, LayerQkvWeights,
};
use crate::next_gen_runtime::speculative_burst::{
    record_spec_verify_and_kv_rollback_with_cfg_slot, SpeculativeBurstBank,
    SPEC_HOST_SHADOW_SLOTS,
};
use crate::next_gen_runtime::stochastic_sampling::{
    record_sample_logits, record_spec_verify_reject_and_kv_rollback_to_slot,
    CachedStochasticDecodeGraphs, SampleLogitsPushConstants, SamplerEmitMode, SamplerInputDtype,
    StochasticVerifyPushConstants,
};
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, RecordedCommandGraph,
};
use std::sync::Arc;

/// Startup-cached decode command graphs with their own dedicated non-wrapping descriptor ring (`D-10`).
pub enum CachedDecodeGraphs {
    DirectOnly {
        _desc_ring: Arc<VulkanDescriptorRing>,
        /// Ping-pong `N = 1` graphs: `[0]` copies `SpecControlState` to `host_shadow` slot `0`,
        /// `[1]` copies to slot `1` for race-free 2-deep async pipelining.
        cmd_direct_n1: [RecordedCommandGraph; SPEC_HOST_SHADOW_SLOTS],
    },
    FullBank {
        _desc_ring: Arc<VulkanDescriptorRing>,
        bank: SpeculativeBurstBank,
    },
}


impl NextGenTransformerRunner {
    /// Return `true` when the loaded transformer trunk uses strict `3`-pass subtractive weights
    /// (`FormatId::Bf16SubtractiveSevenOctave = 10` or `FormatId::Fp16SubtractiveFourOctave = 11`).
    #[inline]
    pub(crate) fn has_subtractive_seven_octave_trunk(&self) -> bool {
        self.resolved
            .layers
            .first()
            .and_then(|layer| layer.o_proj.buf1_header.as_ref())
            .is_some_and(|h| h.is_subtractive_seven_octave() || h.is_fp16_subtractive_four_octave())
    }

    /// Enable 4-step `ExactFunnel` whenever `lm_head` carries funnel norms so Phase 2 Verify skips
    /// redundant vocab-wide `lmhead_fp32_argmax_rows_core13`.
    #[inline]
    pub(crate) fn use_exact_funnel(&self) -> bool {
        self.resolved.lm_head.buf1_header.as_ref().is_some_and(|h| {
            (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
                && (self.config.vocab_size >= 8192
                    || (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0)
        })
    }

    /// Return `true` when Mode-A Draft `lm_head` should emit packed `BF16` logits instead of `FP32`
    /// (halves `lm_head` output write + `lmhead_fp32_argmax_rows_core13` read bandwidth across all `FormatId 10` tiers
    /// while Phase-2 Verify stays 100% `FP32` exact).
    #[inline]
    pub(crate) fn use_bf16_draft_lm_head(&self) -> bool {
        self.config.act_dtype == NextGenDtype::Bf16
            && self.resolved.lm_head.format_id == FormatId::Bf16SubtractiveSevenOctave
    }

    /// Return `true` when stochastic Mode-A Draft `lm_head` on `FP16` (`FormatId 11`) should emit
    /// packed `FP16` logits (`sample_logits_fp16[_permuted]_draft`), halving Draft `lm_head` write
    /// and sampler read bandwidth while Phase-2 Verify stays `100%` `FP32` exact.
    #[inline]
    pub(crate) fn use_fp16_stochastic_draft_lm_head(&self) -> bool {
        self.config.act_dtype == NextGenDtype::Fp16
            && self.resolved.lm_head.format_id == FormatId::Fp16SubtractiveFourOctave
    }

    /// Record `lmhead_fp32_argmax_rows_core13.comp` (`Layout D`) over `funnel_scratch.draft_logits_buf` (`[n, vocab]`),
    /// writing deterministic `(val, min_idx)` argmax IDs to `out_ids_buf[aux_word_offset + tok]`
    /// (with GPU `lm_head_fiber_perm_u32` remapping when present), optionally running the Spec 04 §4.2
    /// online `MatroidProphet` Twin-Tree Draft fork gate (`matroid_fork_base_node`), and optionally
    /// incrementing `draft_pos_buf[0] += 1` (`advance_draft_pos == true`).
    pub(crate) fn record_argmax_f32_rows(
        &self,
        rec: &mut NextGenCommandRecorder<'_>,
        out_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        advance_draft_pos: bool,
        matroid_fork_base_node: Option<u32>,
    ) -> Result<(), String> {
        self.record_argmax_rows_typed(
            rec,
            out_ids_buf,
            aux_word_offset,
            n,
            advance_draft_pos,
            matroid_fork_base_node,
            NextGenDtype::Fp32,
        )
    }

    /// Record `lmhead_fp32_argmax_rows_core13.comp` (`Layout D`) reading `FP32`, packed `BF16`
    /// (`ARGMAX_FLAG_BF16_INPUT`), or packed `FP16` (`ARGMAX_FLAG_FP16_INPUT`) logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_argmax_rows_typed(
        &self,
        rec: &mut NextGenCommandRecorder<'_>,
        out_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        advance_draft_pos: bool,
        matroid_fork_base_node: Option<u32>,
        input_dtype: NextGenDtype,
    ) -> Result<(), String> {
        let max_workgroup_size = self
            .ctx
            .caps
            .max_compute_work_group_invocations
            .min(self.ctx.caps.max_compute_work_group_size[0])
            .max(64);
        // Respect Universal Vulkan 1.3+ `SPEC_LOCAL_SIZE_X` cap (`<= 256` desktop / `<= 128` Core-1.3).
        let argmax_workgroup_size = self
            .ctx
            .base_spec
            .local_size_x
            .min(256)
            .min(max_workgroup_size);
        let pipe = self.ctx.load_pipeline(
            "lmhead_fp32_argmax_rows_core13",
            crate::next_gen_runtime::abi::NextGenLayoutKind::LayoutD,
            Some(argmax_workgroup_size),
        )?;
        let fiber_perm_binding = self
            .arena
            .lm_head_fiber_perm_buf
            .as_deref()
            .map(BufferBinding::whole);
        const ARGMAX_FLAG_FIBER_PERM: u32 = 1 << 28;
        let fiber_perm_flag = if fiber_perm_binding.is_some() {
            ARGMAX_FLAG_FIBER_PERM
        } else {
            0
        };
        // Use the Lean-proved 2-stage multi-WG chunked reduction (`wave112_argmax_chunked_two_stage_reduction_exact`)
        // whenever `n` alone would under-fill GPU CUs (e.g. `n = 1` Draft AND `n = 4/8/16` Verify over
        // `V = 32,000..151,936`), saturating all CUs while keeping `top1`/`top2` 100% bit-exact.
        const ARGMAX_FLAG_STAGE1_PARTIAL: u32 = 1 << 1;
        const ARGMAX_FLAG_STAGE2_FINAL: u32 = 1 << 2;
        const ARGMAX_FLAG_BF16_INPUT: u32 = 1 << 3;
        const ARGMAX_FLAG_FP16_INPUT: u32 = 1 << 4;
        let dtype_input_flag = match input_dtype {
            NextGenDtype::Bf16 => ARGMAX_FLAG_BF16_INPUT,
            NextGenDtype::Fp16 => ARGMAX_FLAG_FP16_INPUT,
            _ => 0,
        };
        let logit_row_stride_u32 = match input_dtype {
            NextGenDtype::Bf16 | NextGenDtype::Fp16 => self.config.vocab_size.div_ceil(2),
            _ => self.config.vocab_size,
        };
        let target_stage1_wgs = if self.config.vocab_size >= 65536 {
            self.ctx.estimated_compute_units().saturating_mul(2)
        } else {
            self.ctx.estimated_compute_units()
        };
        let num_chunks = (target_stage1_wgs / n.max(1)).clamp(1, 64);
        if num_chunks >= 2 && self.config.vocab_size >= 8192 {
            let partial_bytes = (n as usize)
                .saturating_mul(num_chunks as usize)
                .saturating_mul(16);
            if self.mat_scratch.splitk_partials_buf.byte_len >= partial_bytes {
                let chunk_stride = self.config.vocab_size.div_ceil(num_chunks);
                let pc_stage1 = crate::next_gen_runtime::abi::ArgmaxRowsPushConstants {
                    vocab_size: self.config.vocab_size,
                    batch_tokens: n,
                    chunk_stride,
                    flags: ARGMAX_FLAG_STAGE1_PARTIAL | dtype_input_flag,
                    num_chunks_or_slot_stride: num_chunks,
                    out_row_stride_u32: logit_row_stride_u32,
                    ..Default::default()
                };
                let stage1_bindings = [
                    BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                ];
                rec.dispatch_raw_pc(&pipe, &stage1_bindings, pc_stage1.as_bytes(), n, num_chunks, 1)?;
                rec.compute_barrier();

                let mut pc_stage2 = crate::next_gen_runtime::abi::ArgmaxRowsPushConstants {
                    vocab_size: self.config.vocab_size,
                    batch_tokens: n,
                    flags: ARGMAX_FLAG_STAGE2_FINAL | u32::from(advance_draft_pos) | fiber_perm_flag,
                    num_chunks_or_slot_stride: num_chunks,
                    out_ids_word_offset: aux_word_offset,
                    ..Default::default()
                };
                if let Some(fork_base_node) = matroid_fork_base_node {
                    pc_stage2.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
                    pc_stage2.tree_state_word_off = self.spec_bufs.tree_state_word_off;
                    pc_stage2.fork_base_node = fork_base_node;
                }
                let stage2_bindings = [
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                    self.ctx.dummy_binding(),
                    fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
                    BufferBinding::whole(&self.draft_pos_buf),
                    out_ids_buf,
                ];
                rec.dispatch_raw_pc(&pipe, &stage2_bindings, pc_stage2.as_bytes(), n, 1, 1)?;
                rec.compute_barrier();
                return Ok(());
            }
        }
        let mut pc = crate::next_gen_runtime::abi::ArgmaxRowsPushConstants {
            vocab_size: self.config.vocab_size,
            batch_tokens: n,
            flags: u32::from(advance_draft_pos) | fiber_perm_flag | dtype_input_flag,
            out_row_stride_u32: logit_row_stride_u32,
            out_ids_word_offset: aux_word_offset,
            ..Default::default()
        };
        if let Some(fork_base_node) = matroid_fork_base_node {
            pc.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
            pc.tree_state_word_off = self.spec_bufs.tree_state_word_off;
            pc.fork_base_node = fork_base_node;
        }
        let bindings = [
            BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
            self.ctx.dummy_binding(),
            fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
            BufferBinding::whole(&self.draft_pos_buf),
            out_ids_buf,
        ];
        rec.dispatch_raw_pc(&pipe, &bindings, pc.as_bytes(), n, 1, 1)?;
        rec.compute_barrier();
        Ok(())
    }

    /// Build one startup-cached decode graph bank (pure-greedy or stochastic) with a dedicated
    /// non-wrapping descriptor ring sized to every recorded graph (`2` ping-pong `N = 1` graphs
    /// plus `k3/k7/k15[/k31]` when `supports_mode_a_speculative`).
    fn build_decode_graph_bank(
        &mut self,
        is_stochastic: bool,
    ) -> Result<CachedDecodeGraphs, String> {
        let n_layers = self.config.num_hidden_layers.max(1);
        let has_moe_layers = self.resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        let dispatches_per_layer = if has_moe_layers { 72 } else { 40 };
        let head_overhead = if is_stochastic { 40 } else { 32 };
        let dispatches_per_pass = n_layers
            .saturating_mul(dispatches_per_layer)
            .saturating_add(head_overhead);
        let record_graph = |runner: &mut Self,
                            draft_k: u32,
                            shadow_slot: usize,
                            ring: &Arc<VulkanDescriptorRing>|
         -> Result<RecordedCommandGraph, String> {
            if is_stochastic {
                runner.record_stochastic_burst_graph_with_ring(
                    draft_k,
                    shadow_slot,
                    Some(Arc::clone(ring)),
                )
            } else {
                runner.record_burst_graph_with_ring(draft_k, shadow_slot, Some(Arc::clone(ring)))
            }
        };
        if self.resolved.supports_mode_a_speculative {
            // Keep `k31` (`N=32`) gated to larger (`hidden_size >= 2048`) pure-greedy FP16 dense
            // models (`#240`); compact FP16 models (e.g. Pythia-410M, `hidden_size = 1024`) lose
            // throughput at `k31` (`N=32`) compared to `k15` (`N=16`), and stochastic bursts cap
            // at `k15` (`N=16`) to avoid 31 serial Draft sampler dispatches.
            let enable_k31 = !is_stochastic
                && self.config.act_dtype == NextGenDtype::Fp16
                && !has_moe_layers
                && self.config.hidden_size >= 2048
                && self.max_batch_n >= 32;
            // `2` ping-pong `k0` passes + `k3` (4) + `k7` (8) + `k15` (16) = 30 passes (+32 for `k31`).
            let ring_passes: u32 = if enable_k31 { 62 } else { 30 };
            let extra_desc: u32 = if is_stochastic { 1024 } else { 512 };
            let ring = self.ctx.create_descriptor_ring(
                dispatches_per_pass
                    .saturating_mul(ring_passes)
                    .saturating_add(extra_desc),
            )?;
            let max_dynamic_draft_k = if (has_moe_layers && self.config.num_experts >= 32)
                || (self.has_subtractive_seven_octave_trunk()
                    && self.config.act_dtype == NextGenDtype::Bf16)
            {
                7
            } else if enable_k31 {
                31
            } else {
                15
            };
            let cmd_direct_n1 = [
                record_graph(self, 0, 0, &ring)?,
                record_graph(self, 0, 1, &ring)?,
            ];
            let cmd_burst_k3 = record_graph(self, 3, 0, &ring)?;
            let cmd_burst_k7 = record_graph(self, 7, 0, &ring)?;
            let cmd_burst_k15 = record_graph(self, 15, 0, &ring)?;
            let cmd_burst_k31 = if enable_k31 {
                Some(record_graph(self, 31, 0, &ring)?)
            } else {
                None
            };
            Ok(CachedDecodeGraphs::FullBank {
                _desc_ring: ring,
                bank: SpeculativeBurstBank {
                    has_twin_tree_trunk: false,
                    max_dynamic_draft_k,
                    cmd_direct_n1,
                    cmd_burst_k3,
                    cmd_burst_k7,
                    cmd_burst_k15,
                    cmd_burst_k31,
                },
            })
        } else {
            let extra_desc: u32 = if is_stochastic { 256 } else { 128 };
            let ring = self.ctx.create_descriptor_ring(
                dispatches_per_pass
                    .saturating_mul(3)
                    .saturating_add(extra_desc),
            )?;
            let cmd_direct_n1 = [
                record_graph(self, 0, 0, &ring)?,
                record_graph(self, 0, 1, &ring)?,
            ];
            Ok(CachedDecodeGraphs::DirectOnly {
                _desc_ring: ring,
                cmd_direct_n1,
            })
        }
    }

    /// Drop all cached greedy and stochastic decode command graphs so live runtime configuration
    /// changes (such as updating GPU Compute Units) take effect on the very next decode step
    /// without unloading model weights or clearing KV/conversation state.
    ///
    /// Used by: `crate::runtime::model_runner::BitLockModelRunner::invalidate_cached_decode_graphs`.
    /// Calls: None (drops cached command buffers).
    pub fn invalidate_cached_decode_graphs(&mut self) {
        self.cached_graphs = None;
        self.cached_stochastic_graphs = None;
    }

    /// Ensure the startup-cached decode graph bank is built ONCE with a dedicated non-wrapping
    /// descriptor ring sized to total recorded dispatches (`D-10`: `0` per-prompt rebuilds,
    /// skips `k3/k7/k15` when `!supports_mode_a_speculative`).
    pub fn ensure_cached_decode_graphs(&mut self) -> Result<(), String> {
        if self.cached_graphs.is_some() {
            return Ok(());
        }
        let built = self.build_decode_graph_bank(false)?;
        if std::env::var("BITLOCK_NEXTGEN_PROFILE").is_ok_and(|v| v == "1") {
            let _ = self.profile_cold_l3_stages();
        }
        self.cached_graphs = Some(built);
        Ok(())
    }

    /// Lazily build and cache the GPU-resident stochastic decode graph bank (`DirectOnly` on
    /// `Tier B/C` / `Passthrough`, `FullBank` `k0/k3/k7/k15` on `Tier A`), rebuilding once
    /// only if optional `recent_counts_buf` or `logit_bias_buf` transitioned from `None` to `Some`.
    pub fn ensure_cached_stochastic_decode_graphs(&mut self) -> Result<(), String> {
        self.ensure_stochastic_sampling_scratch()?;
        if let (Some(cached), Some(scratch)) = (
            self.cached_stochastic_graphs.as_ref(),
            self.stochastic_scratch.as_ref(),
        ) {
            if cached.matches_scratch(scratch) {
                return Ok(());
            }
        }
        let (bound_recent_counts, bound_logit_bias) = {
            let scratch = self.stochastic_scratch.as_ref().unwrap();
            (
                scratch.recent_counts_buf.is_some(),
                scratch.logit_bias_buf.is_some(),
            )
        };
        let graphs = self.build_decode_graph_bank(true)?;
        self.cached_stochastic_graphs = Some(CachedStochasticDecodeGraphs {
            graphs,
            bound_recent_counts,
            bound_logit_bias,
        });
        Ok(())
    }

    /// Compute cost-aware pure-integer `SpecThresholdConfig` from resolved layer + `lm_head`
    /// Draft (`buf1`) vs Full (`buf1 + buf2`) VRAM byte footprints (`0` floats, `0` model names).
    #[inline]
    pub(crate) fn compute_spec_threshold_cfg(&self) -> SpecThresholdConfig {
        self.compute_spec_threshold_cfg_for_mode(false)
    }

    /// Mode-aware (`is_stochastic`) `SpecThresholdConfig` selector preserving `100%` unchanged
    /// pure-greedy thresholds while tuning `FP16` (`FormatId 11`) and `FP32` (`FormatId 12`)
    /// stochastic burst promotion cutoffs to their measured hardware break-even curves.
    pub(crate) fn compute_spec_threshold_cfg_for_mode(
        &self,
        is_stochastic: bool,
    ) -> SpecThresholdConfig {
        let mut buf1_bytes: u64 = 0;
        let mut full_bytes: u64 = 0;
        let mut add_weight_bytes = |weight: &LoadedNextGenWeight| {
            let buf1_len = weight.weight_buf1.byte_len as u64;
            let buf2_len = weight
                .weight_buf2
                .as_ref()
                .map_or(0u64, |buf| buf.byte_len as u64);
            buf1_bytes = buf1_bytes.saturating_add(buf1_len);
            full_bytes = full_bytes.saturating_add(buf1_len.saturating_add(buf2_len));
        };
        for layer in &self.resolved.layers {
            match &layer.qkv {
                LayerQkvWeights::StackedQkv { qkv_proj }
                | LayerQkvWeights::FusedGptNeoX { qkv_proj, .. } => add_weight_bytes(qkv_proj),
                LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                    add_weight_bytes(qk_proj);
                    add_weight_bytes(v_proj);
                }
                LayerQkvWeights::Separate {
                    q_proj,
                    k_proj,
                    v_proj,
                } => {
                    add_weight_bytes(q_proj);
                    add_weight_bytes(k_proj);
                    add_weight_bytes(v_proj);
                }
            }
            add_weight_bytes(&layer.o_proj);
            match &layer.ffn {
                LayerFfnWeights::Dense {
                    gate_up_stacked,
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    if let Some(gate_up) = gate_up_stacked {
                        add_weight_bytes(gate_up);
                    } else {
                        if let Some(gate) = gate_proj {
                            add_weight_bytes(gate);
                        }
                        if let Some(up) = up_proj {
                            add_weight_bytes(up);
                        }
                    }
                    add_weight_bytes(down_proj);
                }
                LayerFfnWeights::Gelu {
                    up_proj, down_proj, ..
                } => {
                    add_weight_bytes(up_proj);
                    add_weight_bytes(down_proj);
                }
                LayerFfnWeights::Moe3dSeparate {
                    router,
                    router_bias,
                    gate_slab,
                    up_slab,
                    down_slab,
                    shared_expert,
                } => {
                    add_weight_bytes(router);
                    if let Some(rb) = router_bias {
                        add_weight_bytes(rb);
                    }
                    add_weight_bytes(gate_slab);
                    add_weight_bytes(up_slab);
                    add_weight_bytes(down_slab);
                    if let Some(se) = shared_expert {
                        if let Some(w) = &se.gate_up_stacked {
                            add_weight_bytes(w);
                        }
                        if let Some(w) = &se.gate {
                            add_weight_bytes(w);
                        }
                        if let Some(w) = &se.up {
                            add_weight_bytes(w);
                        }
                        add_weight_bytes(&se.down);
                        if let Some(w) = &se.gate_scalar {
                            add_weight_bytes(w);
                        }
                    }
                }
                LayerFfnWeights::Moe3dFused {
                    router,
                    router_bias,
                    gate_up_slab,
                    down_slab,
                    shared_expert,
                } => {
                    add_weight_bytes(router);
                    if let Some(rb) = router_bias {
                        add_weight_bytes(rb);
                    }
                    add_weight_bytes(gate_up_slab);
                    add_weight_bytes(down_slab);
                    if let Some(se) = shared_expert {
                        if let Some(w) = &se.gate_up_stacked {
                            add_weight_bytes(w);
                        }
                        if let Some(w) = &se.gate {
                            add_weight_bytes(w);
                        }
                        if let Some(w) = &se.up {
                            add_weight_bytes(w);
                        }
                        add_weight_bytes(&se.down);
                        if let Some(w) = &se.gate_scalar {
                            add_weight_bytes(w);
                        }
                    }
                }
            }
        }
        add_weight_bytes(&self.resolved.lm_head);
        let mut threshold_cfg = SpecThresholdConfig::from_model_bytes(
            buf1_bytes,
            full_bytes,
            self.config.num_hidden_layers,
        );
        let has_moe_layers = self.resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        if self.has_subtractive_seven_octave_trunk() {
            if has_moe_layers {
                // On 3D MoE, Verify cost grows with N as more unique experts activate (`N=16`
                // activates ~1.3-1.4x more experts than `N=8` on `E >= 32` models). Keep `k7` (`N=8`)
                // preferred across `88-97%` acceptance, and on high-expert-count MoE (`E >= 32`)
                // reserve `k15` (`N=16`) for near-100% streaks (`q8 = 255`) so `k15` never drags
                // `k7` down (`#200`, `#228`).
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(184);
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(208);
                threshold_cfg.threshold_k15_q8 = if self.config.num_experts >= 32 {
                    255
                } else {
                    threshold_cfg.threshold_k15_q8.max(249)
                };
            } else if self.config.act_dtype == NextGenDtype::Fp16 {
                // On `FP16` `FormatId 11` dense models, `draft_n1` is ~3-5x faster than `direct_n1`
                // and `verify_n4` <= `direct_n1`, so `k3`/`k7` remain net-faster well below
                // the BF16 small-model `q8 = 224` cutoff. Under stochastic sampling (`T=0.7`),
                // per-step `50K`-vocab Draft/Verify Q30 sampling makes `k3` (`N=4`) decisively
                // faster than `k7` (`N=8`) across normal acceptance, so reserve `k7`/`k15` for
                // near-100% streaks (`q8 = 255`) while preserving greedy thresholds (`192 / 240`) verbatim.
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(128);
                threshold_cfg.threshold_k7_q8 = if is_stochastic {
                    threshold_cfg.threshold_k7_q8.max(255)
                } else {
                    threshold_cfg.threshold_k7_q8.min(192)
                };
                threshold_cfg.threshold_k15_q8 = if is_stochastic {
                    threshold_cfg.threshold_k15_q8.max(255)
                } else {
                    threshold_cfg.threshold_k15_q8.min(240)
                };
                threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(1);
            } else {
                // For dense pure-linear `FormatId 10` bursts (`k7` = 7 drafts, `k15` = 15 drafts),
                // closed-form `E[emit(15)] / E[emit(7)] = 1 + p^8` vs measured real-activation
                // `T_burst(15)/T_burst(7)` (where `N=16` ORs `deep_pair_mask` across 2x as many
                // tokens as `N=8`) favors `k7` across `~90-98.5%` acceptance on both `TinyLlama-1.1B`
                // (`194.6` vs `181.8 tok/s`) and `Qwen3-8B`. Reserve `k15` for near-100% streaks
                // (`q8 = 255`, 5 consecutive clean `7/7` bursts) so normal `97-98%` decode runs at
                // full `k7` speed while near-100% prompts still promote smoothly into `k15`.
                // Keep `threshold_k3_q8 <= threshold_k7_q8` (no small-model `224 > 218` inversion)
                // and cap `cooldown_base` so a transient dip never stalls for 24 slow `direct_n1` tokens.
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(218);
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(threshold_cfg.threshold_k7_q8);
                threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.max(255);
                threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(4);
            }
        } else if self
            .resolved
            .layers
            .first()
            .is_some_and(|l| l.o_proj.format_id == FormatId::GptqInt4SplitThreeBitCore)
        {
            // On GPTQ INT4 (`FormatId 13`) with Split-K CoopMat (`draft_n1 ~2.81 ms`,
            // `direct_n1 ~8.42 ms`, `verify_n4 ~10.05 ms`, `verify_n8 ~10.61 ms`, `verify_n16 ~19.95 ms`),
            // exact Fraction Amdahl crossovers are `k0->k3` at `q8=156` (61%), `k3->k7` at `q8=228` (89%),
            // and `k7` dominates `k15` (`2` 8-token tiles) across all acceptance rates up to `99.6%`.
            threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
            threshold_cfg.threshold_k7_q8 = 228;
            threshold_cfg.threshold_k15_q8 = 255;
            threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(2);
        } else if self
            .resolved
            .layers
            .first()
            .is_some_and(|l| l.o_proj.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft)
        {
            // On FP8 E4M3 (`FormatId 14`) with zero-overflow Split-K CoopMat (`draft_n1 ~3.30 ms`,
            // `verify_n4/n8/n16 ~17.55 / 22.74 / 34.29 ms`), empirical A/B confirmed keeping rapid
            // ramp-up (`k3=160, k7=192, k15=216`) outperforms conservative `172/232/250` on real
            // ~96-99% acceptance prompts (`149.75` vs `148.10 tok/s`; equiv graph `166.35` vs `138.91`).
            threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
            threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(192);
            threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.min(216);
            threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(1);
        } else if self
            .resolved
            .layers
            .first()
            .is_some_and(|l| l.o_proj.format_id == FormatId::Int8Centered7BitSwarTile)
        {
            // On W8A8 INT8 (`FormatId 7`), 4-bit Draft (~75% acceptance) peaks strongly at `k = 3`
            // (`N = 4`: 177 tok/s vs 136 at `k = 7`, 85 at `k = 15`, 123 direct_n1). Keep bursts in
            // `k = 3` across normal acceptance (`>= 56%`) and reserve `k = 7`/`k = 15` strictly for
            // near-100% streaks (`cooldown_base <= 1`).
            threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(144);
            threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.max(255);
            threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.max(255);
            threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(1);
        } else if self
            .resolved
            .layers
            .first()
            .is_some_and(|l| l.o_proj.format_id == FormatId::Fp32SevenOctaveSplitDraft)
        {
            if is_stochastic {
                // Keep stochastic FP32 bursts in `k3` (`N = 4`) across `>= 62.5%` acceptance and
                // reserve `k7`/`k15` for near-100% streaks (`cooldown_base <= 2`).
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.max(248);
                threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.max(255);
                threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(2);
            } else {
                // After `n_tokens == 1` + bank-conflict-free `w17_a65` Verify, greedy FP32 Verify
                // is nearly flat across `N = 4/8/16` (1x weight read), while `draft_n1` is ~3.5x
                // smaller (`buf1 ~ 1.1 GB` vs `full ~ 3.9 GB`). Promote smoothly `k3 -> k7 -> k15`
                // on clean streaks and cap cooldown to `2` instead of `16` direct_n1 steps.
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(208);
                threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.min(236);
                threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(2);
            }
        }
        threshold_cfg
    }

    pub(crate) fn record_burst_graph_with_ring(
        &mut self,
        draft_k: u32,
        shadow_slot: usize,
        ring: Option<Arc<VulkanDescriptorRing>>,
    ) -> Result<RecordedCommandGraph, String> {
        let ctx = Arc::clone(&self.ctx);
        let mut rec = ctx.begin_recording_with_ring(false, ring)?;
        let spec_binding = BufferBinding::whole(&self.spec_bufs.device_buf);

        if draft_k > 0 {
            // Reset all 4 cold-Kulisch lanes (slot 0 groupCountX = 0) piggybacked on the
            // existing transfer_to_compute_barrier() below (0 extra barriers).
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
            // Initialize draft_pos_buf[0] = SpecControlState.kv_len on GPU (0 host syncs).
            rec.copy_buffer(
                self.spec_bufs.device_buf.raw_buffer(),
                self.draft_pos_buf.raw_buffer(),
                0,
                0,
                4,
            );
            rec.transfer_to_compute_barrier();
            // Phase 1: Pure-linear Draft steps (`k3 -> 3`, `k7 -> 7`, `k15 -> 15`, user-approved `#1331`)
            // reading `SpecControlState.draft_tokens[step]` (word 7 + step), writing draft argmax into
            // `draft_tokens[step + 1]` (word 8 + step) and advancing `draft_pos_buf[0]` (0 fork slots).
            let draft_lm_head_dtype = if self.use_bf16_draft_lm_head() {
                NextGenDtype::Bf16
            } else if self.use_fp16_stochastic_draft_lm_head() {
                NextGenDtype::Fp16
            } else {
                NextGenDtype::Fp32
            };
            for draft_step_idx in 0..draft_k {
                self.record_forward_pass(
                    &mut rec,
                    spec_binding,
                    7 + draft_step_idx,
                    1,
                    true,
                    None,
                )?;
                self.record_argmax_rows_typed(
                    &mut rec,
                    spec_binding,
                    8 + draft_step_idx,
                    1,
                    true,
                    None,
                    draft_lm_head_dtype,
                )?;
            }
        } else {
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
        }
        // Phase 2: Batched Verify at N = K + 1 reading `SpecControlState.draft_tokens[0..K]`.
        self.record_forward_pass(&mut rec, spec_binding, 7, draft_k + 1, false, None)?;
        let has_funnel = self.use_exact_funnel();
        // When `ExactFunnel` ran in Phase 2, `record_lm_head_exact_funnel_bf16` already wrote
        // canonical argmax into `funnel_scratch.argmax_tokens_buf[0..draft_k+1]` (0 redundant vocab scan).
        if !has_funnel {
            self.record_argmax_f32_rows(
                &mut rec,
                BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
                0,
                draft_k + 1,
                false,
                None,
            )?;
        }

        // Phase 3: GPU linear prefix-accept + zero-copy KV rollback + 160 B coherent shadow copy (`0` fork KV compaction).
        let threshold_cfg = self.compute_spec_threshold_cfg();
        if draft_k > 0 {
            self.spec_bufs
                .record_burst_trace_snapshot(&mut rec, &self.funnel_scratch.argmax_tokens_buf);
        }
        // Use `u32::MAX` (`ignore_eos = true`) in the static pure-greedy burst graph so fixed-length
        // `Rule #1` benchmarks (`generate_greedy`, `benchmark_decode`) and `--ignore-eos` streaming
        // requests never stop prematurely on GPU, while streaming callers enforce multi-EOS on drain.
        record_spec_verify_and_kv_rollback_with_cfg_slot(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
            &self.spec_bufs,
            draft_k,
            u32::MAX,
            Some(threshold_cfg),
            shadow_slot,
        )?;
        rec.finish()
    }

    /// Record one request-invariant GPU stochastic decode graph (`draft_k == 0` for `2`-deep async
    /// `N = 1` ring, or `draft_k in {3, 7, 15, 31}` for coupled self-speculative burst).
    /// All per-request sampling parameters, seed, `request_max_new_tokens`, and `eos_token_ids[8]`
    /// are read on GPU from `SamplingControlBlock` inside `spec_bufs.device_buf` (`0` re-recording).
    pub(crate) fn record_stochastic_burst_graph_with_ring(
        &mut self,
        draft_k: u32,
        shadow_slot: usize,
        ring: Option<Arc<VulkanDescriptorRing>>,
    ) -> Result<RecordedCommandGraph, String> {
        let (
            draft_probs_binding,
            target_probs_binding,
            recent_counts_binding,
            logit_bias_binding,
            inv_fiber_perm_binding,
        ) = {
            let scratch = self
                .stochastic_scratch
                .as_ref()
                .ok_or_else(|| "stochastic_scratch must be allocated before recording graphs".to_string())?;
            (
                BufferBinding::whole(&scratch.draft_probs_q30_buf),
                BufferBinding::whole(&scratch.target_probs_q30_buf),
                scratch.recent_counts_binding(),
                scratch.logit_bias_binding(),
                scratch.inv_fiber_perm_binding(),
            )
        };
        let fiber_perm_binding = self
            .arena
            .lm_head_fiber_perm_buf
            .as_deref()
            .map(BufferBinding::whole);
        let vocab = self.config.vocab_size;
        let sampling_ctrl_word_off = self.spec_bufs.sampling_ctrl_word_off;
        let ctx = Arc::clone(&self.ctx);
        let mut rec = ctx.begin_recording_with_ring(false, ring)?;
        let spec_binding = BufferBinding::whole(&self.spec_bufs.device_buf);
        let raw_logits_binding = BufferBinding::whole(&self.funnel_scratch.draft_logits_buf);
        let draft_pos_binding = BufferBinding::whole(&self.draft_pos_buf);

        if draft_k > 0 {
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
            rec.copy_buffer(
                self.spec_bufs.device_buf.raw_buffer(),
                self.draft_pos_buf.raw_buffer(),
                0,
                0,
                4,
            );
            rec.transfer_to_compute_barrier();
            let (draft_input_dtype, draft_raw_stride) = if self.use_bf16_draft_lm_head() {
                (SamplerInputDtype::PackedBf16, vocab.div_ceil(2))
            } else if self.use_fp16_stochastic_draft_lm_head() {
                (SamplerInputDtype::PackedFp16, vocab.div_ceil(2))
            } else {
                (SamplerInputDtype::Fp32, vocab)
            };
            for draft_step_idx in 0..draft_k {
                self.record_forward_pass_for_mode(
                    &mut rec,
                    spec_binding,
                    7 + draft_step_idx,
                    1,
                    true,
                    true,
                    None,
                )?;
                let draft_sample_pc = SampleLogitsPushConstants {
                    vocab_size: vocab,
                    raw_row_stride_u32: draft_raw_stride,
                    raw_base_word_off: 0,
                    q30_row_stride_u32: vocab,
                    q30_base_word_off: draft_step_idx.saturating_mul(vocab),
                    sampling_ctrl_word_off,
                    out_token_word_off: 0,
                    draft_step: draft_step_idx,
                    target_seq_pos_plus_one: 0,
                };
                record_sample_logits(
                    &self.ctx,
                    &mut rec,
                    draft_input_dtype,
                    fiber_perm_binding,
                    SamplerEmitMode::DraftDrawAndQ30,
                    raw_logits_binding,
                    logit_bias_binding,
                    recent_counts_binding,
                    draft_probs_binding,
                    spec_binding,
                    Some(draft_pos_binding),
                    &draft_sample_pc,
                    1,
                )?;
            }
        } else {
            self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
        }

        // Phase 2: Batched exact Verify (`N = draft_k + 1`) with unseen-witness ExactFunnel
        // top-K pruning when enabled, followed by `sample_logits_f32` (`VerifyQ30`).
        self.record_forward_pass_for_mode(
            &mut rec,
            spec_binding,
            7,
            draft_k + 1,
            false,
            true,
            None,
        )?;
        let verify_sample_pc = SampleLogitsPushConstants {
            vocab_size: vocab,
            raw_row_stride_u32: vocab,
            raw_base_word_off: 0,
            q30_row_stride_u32: vocab,
            q30_base_word_off: 0,
            sampling_ctrl_word_off,
            out_token_word_off: 0,
            draft_step: 0,
            target_seq_pos_plus_one: 0,
        };
        record_sample_logits(
            &self.ctx,
            &mut rec,
            SamplerInputDtype::Fp32,
            fiber_perm_binding,
            SamplerEmitMode::VerifyQ30,
            raw_logits_binding,
            logit_bias_binding,
            recent_counts_binding,
            target_probs_binding,
            spec_binding,
            None,
            &verify_sample_pc,
            draft_k + 1,
        )?;

        // Phase 3: WG-parallel pure-integer Leviathan/Chen rejection + residual/bonus CDF draw +
        // commit-only seen_bitmap / recent_counts + multi-EOS + 160 B coherent host_shadow copy.
        let threshold_cfg = self.compute_spec_threshold_cfg_for_mode(true);
        let verify_pc = StochasticVerifyPushConstants {
            vocab_size: vocab,
            row_stride_u32: vocab,
            burst_draft_k: draft_k,
            max_ring_tokens: self.spec_bufs.max_output_tokens,
            sampling_ctrl_word_off,
            threshold_cfg_packed: threshold_cfg.pack_u32(),
            gdn_conv_parity_word_off: 0,
            reserved_zero: 0,
        };
        record_spec_verify_reject_and_kv_rollback_to_slot(
            &self.ctx,
            &mut rec,
            target_probs_binding,
            (draft_k > 0).then_some(draft_probs_binding),
            recent_counts_binding,
            inv_fiber_perm_binding,
            &self.spec_bufs,
            &verify_pc,
            shadow_slot,
        )?;
        rec.finish()
    }

    /// Build initial post-prefill `SpecControlState`: `SubtractiveSevenOctave`
    /// trunks (`~95-98%` acceptance, `#1310`) start at `k7` with `ema_accept_q8 = 238` so one clean
    /// `4/4` burst climbs directly to `k15` (`d = 12 + 3`), while a failing first burst drops safely
    /// to `k3` (`224 < 230`) without triggering an early `k15` Burst-0 cascade.
    pub(crate) fn initial_spec_control_state(
        &self,
        initial_kv_len: u32,
        first_token: u32,
        enable_speculative: bool,
        is_stochastic: bool,
    ) -> SpecControlState {
        let (initial_draft_k, initial_ema_override_q8) =
            if enable_speculative && self.resolved.supports_mode_a_speculative {
                if self.has_subtractive_seven_octave_trunk()
                    && !(is_stochastic && self.config.act_dtype == NextGenDtype::Fp16)
                {
                    (7u32, Some(238u32))
                } else {
                    (3u32, None)
                }
            } else {
                (0u32, None)
            };
        let mut state =
            SpecControlState::new_after_prefill(initial_kv_len, first_token, initial_draft_k);
        if let Some(ema_q8) = initial_ema_override_q8 {
            state.ema_accept_q8 = ema_q8;
        }
        state
    }


}
