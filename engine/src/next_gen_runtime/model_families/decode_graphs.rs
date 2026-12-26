// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Startup-cached Vulkan decode graph bank, Cold-L3 stage profiler, speculative burst recorder,
//! and argmax helper (`engine/src/next_gen_runtime/model_families/decode_graphs.rs`).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::next_gen_runtime::{abi, backbone_ops, dispatch_matrix, embed_and_lm_head,
//!        speculative_burst, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::pipeline_cache::VulkanDescriptorRing;
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype, SpecControlState, SpecThresholdConfig};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_add2_rmsnorm_typed, record_elem_gelu, record_elem_residual_add,
    record_gqa_causal_attention, record_layernorm, record_layernorm_pair,
    record_moe_topk_router_f32_ext, record_rmsnorm_pair_typed, record_rope_gptneox_qkv_cache,
    record_rope_split_qkv_cache_typed_with_layout, record_rope_split_qkv_qknorm_cache_bf16,
    record_swiglu_mul_typed,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, record_moe_3d_bf16_mode,
    record_moe_3d_bf16_pair_mode, record_moe_combine_sticky_i64_typed,
    record_moe_pack_routes_typed, MatrixDispatchScratch, VerifyStageFilter,
};
use crate::next_gen_runtime::embed_and_lm_head::{
    record_embed_gather_bf16, record_lm_head_bitnest1r_flashprove_with_perm_bf16,
    record_lm_head_exact_funnel_bf16,
};
use crate::next_gen_runtime::model_families::config_and_weights::{
    model_rms_flags, moe_router_ext_params, resolve_router_bias_binding, LayerFfnWeights,
    LayerQkvWeights,
};
use crate::next_gen_runtime::speculative_burst::{
    record_spec_verify_and_kv_rollback_with_cfg, SpeculativeBurstBank,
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
        cmd_direct_n1: RecordedCommandGraph,
    },
    FullBank {
        _desc_ring: Arc<VulkanDescriptorRing>,
        bank: SpeculativeBurstBank,
    },
}


impl NextGenTransformerRunner {
    /// Return `true` when the loaded transformer trunk uses `BitNest-1R` weights (`BUF1_FLAG_BITNEST_1R`).
    #[inline]
    pub(crate) fn has_bitnest1r_trunk(&self) -> bool {
        self.resolved
            .layers
            .first()
            .and_then(|layer| layer.o_proj.buf1_header.as_ref())
            .is_some_and(|h| h.is_bitnest_1r())
    }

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

    /// Enable `BitNest-1R` `FlashProve` Ball-and-Box `lm_head` pruning whenever `lm_head` uses
    /// `BUF1_FLAG_BITNEST_1R` and both `(row_residual_norm_ceil_u16, row_max_anchor_exp_u8)` sidecars
    /// are resident in VRAM.
    #[inline]
    pub(crate) fn use_bitnest1r_flashprove_lm_head(&self) -> bool {
        self.resolved
            .lm_head
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_bitnest_1r())
            && self.arena.lm_head_residual_norm_ceil_buf.is_some()
            && self.arena.lm_head_max_anchor_exp_buf.is_some()
    }

    /// Enable 4-step `ExactFunnel` (or `BitNest-1R` `FlashProve` pruning) whenever `lm_head` carries
    /// funnel/FlashProve norms so Phase 2 Verify skips redundant vocab-wide `argmax_f32_rows`.
    #[inline]
    pub(crate) fn use_exact_funnel(&self) -> bool {
        if self.use_bitnest1r_flashprove_lm_head() {
            return true;
        }
        self.resolved.lm_head.buf1_header.as_ref().is_some_and(|h| {
            (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
                && (self.config.vocab_size >= 8192
                    || (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0)
        })
    }

    /// Return `true` when Mode-A Draft `lm_head` should emit packed `BF16` logits instead of `FP32`
    /// (halves `lm_head` output write + `argmax_f32_rows` read bandwidth across all `FormatId 10` tiers
    /// while Phase-2 Verify stays 100% `FP32` exact).
    #[inline]
    pub(crate) fn use_bf16_draft_lm_head(&self) -> bool {
        self.config.act_dtype == NextGenDtype::Bf16
            && self.resolved.lm_head.format_id == FormatId::Bf16SubtractiveSevenOctave
    }

    /// Record `argmax_f32_rows.comp` (`Layout D`) over `funnel_scratch.draft_logits_buf` (`[n, vocab]`),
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
            false,
        )
    }

    /// Record `argmax_f32_rows.comp` (`Layout D`) reading either `FP32` (`is_bf16_logits == false`)
    /// or packed `BF16` (`is_bf16_logits == true`, `ARGMAX_FLAG_BF16_INPUT`) logits.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_argmax_rows_typed(
        &self,
        rec: &mut NextGenCommandRecorder<'_>,
        out_ids_buf: BufferBinding,
        aux_word_offset: u32,
        n: u32,
        advance_draft_pos: bool,
        matroid_fork_base_node: Option<u32>,
        is_bf16_logits: bool,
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
            "argmax_f32_rows",
            crate::next_gen_runtime::abi::NextGenLayoutKind::LayoutD,
            Some(argmax_workgroup_size),
        )?;
        let fiber_perm_binding = self
            .arena
            .lm_head_fiber_perm_buf
            .as_deref()
            .map(BufferBinding::whole);
        let fiber_perm_flag = if fiber_perm_binding.is_some() {
            crate::next_gen_runtime::abi::PC_FLAG_BITNEST_1R
        } else {
            0
        };
        // Use the Lean-proved 2-stage multi-WG chunked reduction (`wave112_argmax_chunked_two_stage_reduction_exact`)
        // whenever `n` alone would under-fill GPU CUs (e.g. `n = 1` Draft AND `n = 4/8/16` Verify over
        // `V = 32,000..151,936`), saturating all CUs while keeping `top1`/`top2` 100% bit-exact.
        const ARGMAX_FLAG_STAGE1_PARTIAL: u32 = 1 << 1;
        const ARGMAX_FLAG_STAGE2_FINAL: u32 = 1 << 2;
        const ARGMAX_FLAG_BF16_INPUT: u32 = 1 << 3;
        let bf16_input_flag = if is_bf16_logits {
            ARGMAX_FLAG_BF16_INPUT
        } else {
            0
        };
        let logit_row_stride_u32 = if is_bf16_logits {
            self.config.vocab_size.div_ceil(2)
        } else {
            self.config.vocab_size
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
                let mut pc_stage1 = crate::next_gen_runtime::abi::MatrixPushConstants::default();
                pc_stage1.m = self.config.vocab_size;
                pc_stage1.n = n;
                pc_stage1.k = chunk_stride;
                pc_stage1.out_row_stride_u32 = logit_row_stride_u32;
                pc_stage1.num_experts_or_survivors = num_chunks;
                pc_stage1.flags = ARGMAX_FLAG_STAGE1_PARTIAL | bf16_input_flag;
                let stage1_bindings = [
                    BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                ];
                rec.dispatch(&pipe, &stage1_bindings, &pc_stage1, n, num_chunks, 1)?;
                rec.compute_barrier();

                let mut pc_stage2 = crate::next_gen_runtime::abi::MatrixPushConstants::default();
                pc_stage2.m = self.config.vocab_size;
                pc_stage2.n = n;
                pc_stage2.num_experts_or_survivors = num_chunks;
                pc_stage2.aux_word_offset = aux_word_offset;
                pc_stage2.flags =
                    ARGMAX_FLAG_STAGE2_FINAL | u32::from(advance_draft_pos) | fiber_perm_flag;
                if let Some(fork_base_node) = matroid_fork_base_node {
                    pc_stage2.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
                    pc_stage2.reserved_pad = self.spec_bufs.tree_state_word_off;
                    pc_stage2.token_offset = fork_base_node;
                }
                let stage2_bindings = [
                    BufferBinding::whole(&self.mat_scratch.splitk_partials_buf),
                    self.ctx.dummy_binding(),
                    fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
                    BufferBinding::whole(&self.draft_pos_buf),
                    out_ids_buf,
                ];
                rec.dispatch(&pipe, &stage2_bindings, &pc_stage2, n, 1, 1)?;
                rec.compute_barrier();
                return Ok(());
            }
        }
        let mut pc = crate::next_gen_runtime::abi::MatrixPushConstants::default();
        pc.m = self.config.vocab_size;
        pc.n = n;
        pc.out_row_stride_u32 = logit_row_stride_u32;
        pc.aux_word_offset = aux_word_offset;
        pc.flags = u32::from(advance_draft_pos) | fiber_perm_flag | bf16_input_flag;
        if let Some(fork_base_node) = matroid_fork_base_node {
            pc.flags |= crate::next_gen_runtime::abi::PC_FLAG_IS_MODE_A_DRAFT;
            pc.reserved_pad = self.spec_bufs.tree_state_word_off;
            pc.token_offset = fork_base_node;
        }
        let bindings = [
            BufferBinding::whole(&self.funnel_scratch.draft_logits_buf),
            self.ctx.dummy_binding(),
            fiber_perm_binding.unwrap_or_else(|| self.ctx.dummy_binding()),
            BufferBinding::whole(&self.draft_pos_buf),
            out_ids_buf,
        ];
        rec.dispatch(&pipe, &bindings, &pc, n, 1, 1)?;
        rec.compute_barrier();
        Ok(())
    }

    /// Ensure the startup-cached decode graph bank is built ONCE with a dedicated non-wrapping
    /// descriptor ring sized to total recorded dispatches (`D-10`: `0` per-prompt rebuilds,
    /// skips `k2/k4/k6` when `!supports_mode_a_speculative`).
    pub fn ensure_cached_decode_graphs(&mut self) -> Result<(), String> {
        if self.cached_graphs.is_some() {
            return Ok(());
        }
        let n_layers = self.config.num_hidden_layers.max(1);
        let has_moe_layers = self.resolved.layers.iter().any(|l| {
            matches!(
                l.ffn,
                LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
            )
        });
        // Conservative upper bound: 40 dispatches/layer dense (72/layer for 3D MoE) + 32 head/embed/spec dispatches.
        let dispatches_per_layer = if has_moe_layers { 72 } else { 40 };
        let dispatches_per_pass = n_layers.saturating_mul(dispatches_per_layer).saturating_add(32);
        let built = if self.resolved.supports_mode_a_speculative {
            // Keep `k31` (`N=32`) gated to FP16 until dense BF16 Verify has 1.00x-weight-read N=32
            // (`#240`: grid_z=2 verify_n32 scales 1.89x on Qwen3-8B and regressed 34.07 -> 32.42 tok/s).
            let enable_k31 = self.config.act_dtype == NextGenDtype::Fp16
                && !has_moe_layers
                && self.max_batch_n >= 32;
            let ring_passes: u32 = if enable_k31 { 61 } else { 29 };
            let ring = self
                .ctx
                .create_descriptor_ring(dispatches_per_pass.saturating_mul(ring_passes).saturating_add(512))?;
            let max_dynamic_draft_k = if has_moe_layers && self.config.num_experts >= 32 {
                7
            } else if enable_k31 {
                31
            } else {
                15
            };
            let cmd_direct_n1 = self.record_burst_graph_with_ring(0, Some(Arc::clone(&ring)))?;
            let cmd_burst_k3 = self.record_burst_graph_with_ring(3, Some(Arc::clone(&ring)))?;
            let cmd_burst_k7 = self.record_burst_graph_with_ring(7, Some(Arc::clone(&ring)))?;
            let cmd_burst_k15 = self.record_burst_graph_with_ring(15, Some(Arc::clone(&ring)))?;
            let cmd_burst_k31 = if enable_k31 {
                Some(self.record_burst_graph_with_ring(31, Some(Arc::clone(&ring)))?)
            } else {
                None
            };
            CachedDecodeGraphs::FullBank {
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
            }
        } else {
            let ring = self
                .ctx
                .create_descriptor_ring(dispatches_per_pass.saturating_mul(2).saturating_add(128))?;
            let cmd_direct_n1 = self.record_burst_graph_with_ring(0, Some(Arc::clone(&ring)))?;
            CachedDecodeGraphs::DirectOnly {
                _desc_ring: ring,
                cmd_direct_n1,
            }
        };
        if std::env::var("BITLOCK_NEXTGEN_PROFILE").is_ok_and(|v| v == "1") {
            let _ = self.profile_cold_l3_stages();
        }
        self.cached_graphs = Some(built);
        Ok(())
    }

    /// Cold-L3 per-stage GPU profiler (`BITLOCK_NEXTGEN_PROFILE=1`): times each op category across
    /// all layers in a single graph so weights stream from GDDR6 identically to real decode.
    pub(crate) fn profile_cold_l3_stages(&mut self) -> Result<(), String> {
        let ctx = Arc::clone(&self.ctx);
        let h_dim = self.config.hidden_size;
        let n_q = self.config.num_attention_heads;
        let n_kv = self.config.num_key_value_heads;
        let hd = self.config.head_dim;
        let eps = self.config.rms_norm_eps_bits;
        let theta = self.config.rope_theta_bits;
        let max_seq = self.max_seq_len;
        let kv_elem_bytes: u64 = if self.config.act_dtype == NextGenDtype::Fp32 { 4 } else { 2 };
        let kv_layer_bytes = (n_kv as u64) * (max_seq as u64) * (hd as u64) * kv_elem_bytes;
        let rms_flags = model_rms_flags(&self.config);
        let mut modes: Vec<(&str, u32, bool)> = vec![("direct_n1", 1, false)];
        if self.resolved.supports_mode_a_speculative {
            modes.push(("draft_n1", 1, true));
            modes.push(("verify_n4", 4, false));
            modes.push(("verify_n8", 8, false));
            modes.push(("verify_n16", 16, false));
            if self.max_batch_n >= 32 {
                modes.push(("verify_n32", 32, false));
            }
        }
        let n_layers = self.resolved.layers.len() as u32;
        let ring = ctx.create_descriptor_ring(n_layers.saturating_mul(64).saturating_add(512))?;
        let spec_b = BufferBinding::whole(&self.spec_bufs.device_buf);
        let init_st = SpecControlState::new_after_prefill(32, 0, 0);
        self.spec_bufs.initialize(&ctx, &init_st)?;
        // Fill activation buffers with realistic non-zero 10-octave BF16 values (matches real decode `has_b1` rate!).
        // Cap at 393,216 elems (`32 * 12,288` for Qwen3-8B `verify_n32` `mlp_gate_buf`) so `N=32` tokens are non-zero.
        // Optional `BITLOCK_NEXTGEN_PROFILE_WIDE_EXP=1` injects ~5% `exp=110` entries so `PROFILE=1` exercises
        // real-decode `cur_pair >= 1` (`deep_pair_mask != 0`) paths without altering default baseline comparability.
        let profile_wide_exp =
            std::env::var("BITLOCK_NEXTGEN_PROFILE_WIDE_EXP").is_ok_and(|value| value == "1");
        let fill_bf16 = |buf: &VulkanDeviceBuffer, seed: u32| -> Result<(), String> {
            let n_u16 = (buf.byte_len / 2).min(393_216);
            let mut v = vec![0u16; n_u16];
            for (i, slot) in v.iter_mut().enumerate() {
                let h = (i as u32).wrapping_add(seed).wrapping_mul(2654435761);
                let sign = if ((h >> 31) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp = if profile_wide_exp && (h & 31) == 0 {
                    110u16
                } else if (h & 63) == 0 {
                    118u16
                } else {
                    127u16 - ((h >> 8) % 6) as u16
                };
                *slot = sign | (exp << 7) | ((h & 0x7F) as u16);
            }
            ctx.upload_into_device(buf, 0, bytemuck::cast_slice(&v))
        };
        fill_bf16(&self.hidden_a_buf, 11)?;
        fill_bf16(&self.hidden_b_buf, 17)?;
        fill_bf16(&self.q_buf, 23)?;
        fill_bf16(&self.k_buf, 29)?;
        fill_bf16(&self.v_buf, 31)?;
        fill_bf16(&self.mlp_gate_buf, 37)?;
        fill_bf16(&self.mlp_up_buf, 41)?;

        let profile_verify_stages =
            std::env::var("BITLOCK_NEXTGEN_PROFILE_STAGES").is_ok_and(|value| value == "1");
        let draft_lm_head_bf16 = self.use_bf16_draft_lm_head();
        for (mname, n, is_draft) in modes {
            fill_bf16(&self.hidden_a_buf, 11)?;
            fill_bf16(&self.hidden_b_buf, 17)?;
            fill_bf16(&self.q_buf, 23)?;
            fill_bf16(&self.k_buf, 29)?;
            fill_bf16(&self.v_buf, 31)?;
            fill_bf16(&self.mlp_gate_buf, 37)?;
            fill_bf16(&self.mlp_up_buf, 41)?;
            let mut time_cat = |label: &str, f: &mut dyn FnMut(&mut NextGenCommandRecorder<'_>, &mut MatrixDispatchScratch) -> Result<(), String>| -> Result<f64, String> {
                let mut rec = ctx.begin_recording_with_ring(false, Some(Arc::clone(&ring)))?;
                f(&mut rec, &mut self.mat_scratch)?;
                let g = rec.finish()?;
                ctx.submit_and_wait(&g)?;
                let iters = 6;
                let t0 = std::time::Instant::now();
                for _ in 0..iters {
                    ctx.submit_and_wait(&g)?;
                }
                let ms = t0.elapsed().as_secs_f64() * 1e3 / (iters as f64);
                eprintln!("[PROFILE {mname:9}] {label:16}: {ms:7.3} ms");
                Ok(ms)
            };
            let mut sum_ms = 0.0;
            sum_ms += time_cat("qkv_all", &mut |rec, scr| {
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.qkv {
                        LayerQkvWeights::StackedQkv { qkv_proj }
                        | LayerQkvWeights::FusedGptNeoX { qkv_proj, .. } => {
                            record_linear_with_dtype(
                                &ctx,
                                rec,
                                scr,
                                qkv_proj,
                                BufferBinding::whole(&self.hidden_b_buf),
                                None,
                                BufferBinding::whole(&self.qkv_packed_buf),
                                n,
                                is_draft,
                                self.config.act_dtype,
                                self.config.act_dtype,
                            )?;
                        }
                        LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                            record_linear_with_dtype_siblings(
                                &ctx,
                                rec,
                                scr,
                                &[
                                    (
                                        qk_proj.as_ref(),
                                        None,
                                        BufferBinding::whole(&self.qkv_packed_buf),
                                    ),
                                    (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                                ],
                                BufferBinding::whole(&self.hidden_b_buf),
                                n,
                                is_draft,
                                self.config.act_dtype,
                                self.config.act_dtype,
                            )?;
                        }
                        LayerQkvWeights::Separate {
                            q_proj,
                            k_proj,
                            v_proj,
                        } => {
                            record_linear_with_dtype_siblings(
                                &ctx,
                                rec,
                                scr,
                                &[
                                    (q_proj.as_ref(), None, BufferBinding::whole(&self.q_buf)),
                                    (k_proj.as_ref(), None, BufferBinding::whole(&self.k_buf)),
                                    (v_proj.as_ref(), None, BufferBinding::whole(&self.v_buf)),
                                ],
                                BufferBinding::whole(&self.hidden_b_buf),
                                n,
                                is_draft,
                                self.config.act_dtype,
                                self.config.act_dtype,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            sum_ms += time_cat("o_proj_all", &mut |rec, scr| {
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    record_linear_with_dtype(
                        &ctx, rec, scr, &l.o_proj,
                        BufferBinding::whole(&self.hidden_b_buf), None,
                        BufferBinding::whole(&self.q_buf), n, is_draft, self.config.act_dtype, self.config.act_dtype,
                    )?;
                }
                Ok(())
            })?;
            let has_moe = self.resolved.layers.iter().any(|l| {
                matches!(
                    l.ffn,
                    LayerFfnWeights::Moe3dSeparate { .. } | LayerFfnWeights::Moe3dFused { .. }
                )
            });
            let top_k = self.config.num_experts_per_tok.max(1);
            let n_assign = n * top_k;
            let num_exp = self.config.num_experts.max(1);
            if has_moe {
                sum_ms += time_cat("moe_router_all", &mut |rec, scr| {
                    for l in &self.resolved.layers {
                        let (router, router_bias) = match &l.ffn {
                            LayerFfnWeights::Moe3dSeparate { router, router_bias, .. }
                            | LayerFfnWeights::Moe3dFused { router, router_bias, .. } => (router, router_bias),
                            LayerFfnWeights::Dense { .. } | LayerFfnWeights::Gelu { .. } => continue,
                        };
                        scr.clear_stage_a_cache();
                        record_linear_with_dtype(
                            &ctx,
                            rec,
                            scr,
                            router,
                            BufferBinding::whole(&self.hidden_b_buf),
                            None,
                            BufferBinding::whole(&self.moe_router_logits_buf),
                            n,
                            is_draft,
                            self.config.act_dtype,
                            NextGenDtype::Fp32,
                        )?;
                        let bias_bind = resolve_router_bias_binding(router_bias.as_ref())?;
                        record_moe_topk_router_f32_ext(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.moe_router_logits_buf),
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            bias_bind,
                            n,
                            num_exp,
                            top_k,
                            moe_router_ext_params(&self.config),
                        )?;
                        record_moe_pack_routes_typed(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            BufferBinding::whole(&self.moe_packed_routes_buf),
                            n,
                            top_k,
                            self.config.act_dtype,
                        )?;
                    }
                    Ok(())
                })?;
            }
            sum_ms += time_cat("gate_up_all", &mut |rec, scr| {
                let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.ffn {
                        LayerFfnWeights::Dense {
                            gate_up_stacked,
                            gate_proj,
                            up_proj,
                            ..
                        } => {
                            if let Some(gu) = gate_up_stacked {
                                record_linear_with_dtype(
                                    &ctx,
                                    rec,
                                    scr,
                                    gu,
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    None,
                                    BufferBinding::whole(&self.mlp_gate_up_buf),
                                    n,
                                    is_draft,
                                    self.config.act_dtype,
                                    self.config.act_dtype,
                                )?;
                            } else if let (Some(gate), Some(up)) = (gate_proj, up_proj) {
                                record_linear_with_dtype_siblings(
                                    &ctx,
                                    rec,
                                    scr,
                                    &[
                                        (gate.as_ref(), None, BufferBinding::whole(&self.mlp_gate_buf)),
                                        (up.as_ref(), None, BufferBinding::whole(&self.mlp_up_buf)),
                                    ],
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    n,
                                    is_draft,
                                    self.config.act_dtype,
                                    self.config.act_dtype,
                                )?;
                            }
                        }
                        LayerFfnWeights::Gelu { up_proj, .. } => {
                            record_linear_with_dtype(
                                &ctx,
                                rec,
                                scr,
                                up_proj,
                                BufferBinding::whole(&self.hidden_b_buf),
                                None,
                                BufferBinding::whole(&self.mlp_up_buf),
                                n,
                                is_draft,
                                self.config.act_dtype,
                                self.config.act_dtype,
                            )?;
                        }
                        LayerFfnWeights::Moe3dSeparate {
                            gate_slab,
                            up_slab,
                            ..
                        } => {
                            record_moe_3d_bf16_pair_mode(
                                &ctx,
                                rec,
                                scr,
                                gate_slab,
                                up_slab,
                                BufferBinding::whole(&self.hidden_b_buf),
                                packed_routes,
                                0,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                BufferBinding::whole(&self.mlp_up_buf),
                                n,
                                n_assign,
                                is_draft,
                                self.config.act_dtype,
                            )?;
                        }
                        LayerFfnWeights::Moe3dFused { gate_up_slab, .. } => {
                            record_moe_3d_bf16_mode(
                                &ctx,
                                rec,
                                scr,
                                gate_up_slab,
                                BufferBinding::whole(&self.hidden_b_buf),
                                packed_routes,
                                0,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                n,
                                n_assign,
                                is_draft,
                                self.config.act_dtype,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            sum_ms += time_cat("down_proj_all", &mut |rec, scr| {
                let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                for l in &self.resolved.layers {
                    scr.clear_stage_a_cache();
                    match &l.ffn {
                        LayerFfnWeights::Dense { down_proj, .. }
                        | LayerFfnWeights::Gelu { down_proj, .. } => {
                            record_linear_with_dtype(
                                &ctx, rec, scr, down_proj,
                                BufferBinding::whole(&self.mlp_gate_buf), None,
                                BufferBinding::whole(&self.q_buf), n, is_draft,
                                self.config.act_dtype, self.config.act_dtype,
                            )?;
                        }
                        LayerFfnWeights::Moe3dSeparate { down_slab, .. }
                        | LayerFfnWeights::Moe3dFused { down_slab, .. } => {
                            record_moe_3d_bf16_mode(
                                &ctx,
                                rec,
                                scr,
                                down_slab,
                                BufferBinding::whole(&self.mlp_gate_buf),
                                packed_routes,
                                2 * n_assign,
                                BufferBinding::whole(&self.moe_expert_out_buf),
                                n_assign,
                                n_assign,
                                is_draft,
                                self.config.act_dtype,
                            )?;
                        }
                    }
                }
                Ok(())
            })?;
            if has_moe {
                sum_ms += time_cat("moe_combine_all", &mut |rec, _| {
                    let rw_off_bytes = (4 * n_assign * 4) as u64;
                    let rw_len_bytes = (n_assign.div_ceil(2) * 4).max(16) as u64;
                    let rw_binding = BufferBinding::slice(
                        &self.moe_packed_routes_buf,
                        rw_off_bytes,
                        rw_len_bytes,
                    );
                    for l in &self.resolved.layers {
                        if matches!(
                            l.ffn,
                            LayerFfnWeights::Moe3dSeparate { .. }
                                | LayerFfnWeights::Moe3dFused { .. }
                        ) {
                            record_moe_combine_sticky_i64_typed(
                                &ctx,
                                rec,
                                BufferBinding::whole(&self.moe_expert_out_buf),
                                None,
                                rw_binding,
                                BufferBinding::whole(&self.q_buf),
                                n,
                                h_dim,
                                top_k,
                                self.config.act_dtype,
                            )?;
                        }
                    }
                    Ok(())
                })?;
            }
            if profile_verify_stages && !is_draft && (n > 1 || has_moe) {
                let mut time_verify_stage =
                    |stage_label: &str, stage_filter: VerifyStageFilter| -> Result<f64, String> {
                        time_cat(stage_label, &mut |rec, scr| {
                            let packed_routes = BufferBinding::whole(&self.moe_packed_routes_buf);
                            scr.verify_stage_filter = stage_filter;
                            for layer in &self.resolved.layers {
                                scr.clear_stage_a_cache();
                                match &layer.qkv {
                                    LayerQkvWeights::StackedQkv { qkv_proj }
                                    | LayerQkvWeights::FusedGptNeoX { qkv_proj, .. } => {
                                        record_linear_with_dtype(
                                            &ctx,
                                            rec,
                                            scr,
                                            qkv_proj,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            None,
                                            BufferBinding::whole(&self.qkv_packed_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                    LayerQkvWeights::StackedQkSeparateV { qk_proj, v_proj } => {
                                        record_linear_with_dtype_siblings(
                                            &ctx,
                                            rec,
                                            scr,
                                            &[
                                                (
                                                    qk_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.qkv_packed_buf),
                                                ),
                                                (
                                                    v_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.v_buf),
                                                ),
                                            ],
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                    LayerQkvWeights::Separate {
                                        q_proj,
                                        k_proj,
                                        v_proj,
                                    } => {
                                        record_linear_with_dtype_siblings(
                                            &ctx,
                                            rec,
                                            scr,
                                            &[
                                                (
                                                    q_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.q_buf),
                                                ),
                                                (
                                                    k_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.k_buf),
                                                ),
                                                (
                                                    v_proj.as_ref(),
                                                    None,
                                                    BufferBinding::whole(&self.v_buf),
                                                ),
                                            ],
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                }
                                scr.clear_stage_a_cache();
                                record_linear_with_dtype(
                                    &ctx,
                                    rec,
                                    scr,
                                    &layer.o_proj,
                                    BufferBinding::whole(&self.hidden_b_buf),
                                    None,
                                    BufferBinding::whole(&self.q_buf),
                                    n,
                                    false,
                                    self.config.act_dtype,
                                    self.config.act_dtype,
                                )?;
                                match &layer.ffn {
                                    LayerFfnWeights::Dense {
                                        gate_up_stacked,
                                        gate_proj,
                                        up_proj,
                                        down_proj,
                                    } => {
                                        scr.clear_stage_a_cache();
                                        if let Some(gate_up_weight) = gate_up_stacked {
                                            record_linear_with_dtype(
                                                &ctx,
                                                rec,
                                                scr,
                                                gate_up_weight,
                                                BufferBinding::whole(&self.hidden_b_buf),
                                                None,
                                                BufferBinding::whole(&self.mlp_gate_up_buf),
                                                n,
                                                false,
                                                self.config.act_dtype,
                                                self.config.act_dtype,
                                            )?;
                                        } else if let (Some(gate), Some(up)) = (gate_proj, up_proj)
                                        {
                                            record_linear_with_dtype_siblings(
                                                &ctx,
                                                rec,
                                                scr,
                                                &[
                                                    (
                                                        gate.as_ref(),
                                                        None,
                                                        BufferBinding::whole(&self.mlp_gate_buf),
                                                    ),
                                                    (
                                                        up.as_ref(),
                                                        None,
                                                        BufferBinding::whole(&self.mlp_up_buf),
                                                    ),
                                                ],
                                                BufferBinding::whole(&self.hidden_b_buf),
                                                n,
                                                false,
                                                self.config.act_dtype,
                                                self.config.act_dtype,
                                            )?;
                                        }
                                        scr.clear_stage_a_cache();
                                        record_linear_with_dtype(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_proj,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            None,
                                            BufferBinding::whole(&self.q_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                    LayerFfnWeights::Gelu {
                                        up_proj, down_proj, ..
                                    } => {
                                        scr.clear_stage_a_cache();
                                        record_linear_with_dtype(
                                            &ctx,
                                            rec,
                                            scr,
                                            up_proj,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            None,
                                            BufferBinding::whole(&self.mlp_up_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                        scr.clear_stage_a_cache();
                                        record_linear_with_dtype(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_proj,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            None,
                                            BufferBinding::whole(&self.q_buf),
                                            n,
                                            false,
                                            self.config.act_dtype,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                    LayerFfnWeights::Moe3dSeparate {
                                        gate_slab,
                                        up_slab,
                                        down_slab,
                                        ..
                                    } => {
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_pair_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            gate_slab,
                                            up_slab,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            packed_routes,
                                            0,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            BufferBinding::whole(&self.mlp_up_buf),
                                            n,
                                            n_assign,
                                            false,
                                            self.config.act_dtype,
                                        )?;
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_slab,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            packed_routes,
                                            2 * n_assign,
                                            BufferBinding::whole(&self.moe_expert_out_buf),
                                            n_assign,
                                            n_assign,
                                            false,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                    LayerFfnWeights::Moe3dFused {
                                        gate_up_slab,
                                        down_slab,
                                        ..
                                    } => {
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            gate_up_slab,
                                            BufferBinding::whole(&self.hidden_b_buf),
                                            packed_routes,
                                            0,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            n,
                                            n_assign,
                                            false,
                                            self.config.act_dtype,
                                        )?;
                                        scr.clear_stage_a_cache();
                                        record_moe_3d_bf16_mode(
                                            &ctx,
                                            rec,
                                            scr,
                                            down_slab,
                                            BufferBinding::whole(&self.mlp_gate_buf),
                                            packed_routes,
                                            2 * n_assign,
                                            BufferBinding::whole(&self.moe_expert_out_buf),
                                            n_assign,
                                            n_assign,
                                            false,
                                            self.config.act_dtype,
                                        )?;
                                    }
                                }
                            }
                            scr.verify_stage_filter = VerifyStageFilter::All;
                            Ok(())
                        })
                    };
                let stage_a_ms =
                    time_verify_stage("verify_stage_a", VerifyStageFilter::StageAOnly)?;
                let pass1a_primary_ms =
                    time_verify_stage("verify_pass1a", VerifyStageFilter::Pass1APrimaryOnly)?;
                let pass1b_deep_ms =
                    time_verify_stage("verify_pass1b", VerifyStageFilter::Pass1BDeepOnly)?;
                let pass1_gemm_ms =
                    time_verify_stage("verify_pass1", VerifyStageFilter::Pass1GemmOnly)?;
                let pass2_epilogue_ms =
                    time_verify_stage("verify_pass2", VerifyStageFilter::Pass2EpilogueOnly)?;
                eprintln!(
                    "[PROFILE {mname:9}] verify_stages   : stage_a_ms={stage_a_ms:.3} pass1a_ms={pass1a_primary_ms:.3} pass1b_ms={pass1b_deep_ms:.3} pass1_gemm_ms={pass1_gemm_ms:.3} pass2_epilogue_ms={pass2_epilogue_ms:.3} (stage_sum={:.3} ms)",
                    stage_a_ms + pass1_gemm_ms + pass2_epilogue_ms
                );
            }
            // Run `lm_head` immediately after `down_proj_all` while GPU clocks are boosted
            // (avoids measuring `lm_head` right after the 1-CU `bb_add2rms`/`bb_swiglu` lull).
            let lm_head_has_flashprove = self
                .resolved
                .lm_head
                .buf1_header
                .as_ref()
                .is_some_and(|h| h.is_bitnest_1r())
                && self.arena.lm_head_residual_norm_ceil_buf.is_some()
                && self.arena.lm_head_max_anchor_exp_buf.is_some();
            let lm_head_has_legacy_funnel = self.resolved.lm_head.buf1_header.as_ref().is_some_and(|h| {
                (h.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_FUNNEL_NORMS) != 0
            });
            sum_ms += time_cat("lm_head", &mut |rec, scratch| {
                scratch.clear_stage_a_cache();
                if is_draft {
                    let draft_out_dtype = if draft_lm_head_bf16 {
                        NextGenDtype::Bf16
                    } else {
                        NextGenDtype::Fp32
                    };
                    record_linear_with_dtype(&ctx, rec, scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), None, BufferBinding::whole(&self.funnel_scratch.draft_logits_buf), n, true, self.config.act_dtype, draft_out_dtype)?;
                } else if lm_head_has_flashprove {
                    record_lm_head_bitnest1r_flashprove_with_perm_bf16(
                        &ctx,
                        rec,
                        scratch,
                        &self.funnel_scratch,
                        &self.resolved.lm_head,
                        BufferBinding::whole(self.arena.lm_head_residual_norm_ceil_buf.as_ref().unwrap()),
                        BufferBinding::whole(self.arena.lm_head_max_anchor_exp_buf.as_ref().unwrap()),
                        self.arena
                            .lm_head_fiber_perm_buf
                            .as_deref()
                            .map(BufferBinding::whole),
                        BufferBinding::whole(&self.hidden_b_buf),
                        n,
                    )?;
                } else if lm_head_has_legacy_funnel {
                    record_lm_head_exact_funnel_bf16(&ctx, rec, scratch, &self.funnel_scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), spec_b, n)?;
                } else {
                    record_linear_with_dtype(&ctx, rec, scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), None, BufferBinding::whole(&self.funnel_scratch.draft_logits_buf), n, false, self.config.act_dtype, NextGenDtype::Fp32)?;
                }
                Ok(())
            })?;
            if let (Some(tail_off), 2, 128, [0, 0, 0]) = (
                self.qk_norm_tail_word_off,
                rms_flags,
                hd,
                self.config.mrope_section,
            ) {
                let base_tail = if is_draft { 64u32 } else { tail_off };
                let pos_b = if is_draft {
                    BufferBinding::whole(&self.draft_pos_buf)
                } else {
                    spec_b
                };
                sum_ms += time_cat("bb_qknorm_rope", &mut |rec, _| {
                    for li in 0..self.resolved.layers.len() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        let qk_w_off = base_tail + (li as u32) * 132;
                        record_rope_split_qkv_qknorm_cache_bf16(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.q_buf),
                            BufferBinding::whole(&self.k_buf),
                            BufferBinding::whole(&self.v_buf),
                            pos_b,
                            BufferBinding::whole(&self.q_buf),
                            kv_k,
                            kv_v,
                            qk_w_off,
                            n,
                            n_q,
                            n_kv,
                            hd,
                            max_seq,
                            theta,
                            Some(32),
                        )?;
                    }
                    Ok(())
                })?;
            } else {
                sum_ms += time_cat("bb_qknorm_all", &mut |rec, _| {
                    for l in &self.resolved.layers {
                        if let (Some(qn), Some(kn)) = (&l.q_norm, &l.k_norm) {
                            let qn_dim = qn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                            let qn_rows = (n * n_q * hd) / qn_dim.max(1);
                            let kn_dim = kn.orig_shape.first().copied().unwrap_or(hd as usize) as u32;
                            let kn_rows = (n * n_kv * hd) / kn_dim.max(1);
                            record_rmsnorm_pair_typed(
                                &ctx, rec,
                                BufferBinding::whole(&self.q_buf), BufferBinding::whole(&qn.weight_buf1), BufferBinding::whole(&self.q_buf), qn_rows, qn_dim,
                                BufferBinding::whole(&self.k_buf), BufferBinding::whole(&kn.weight_buf1), BufferBinding::whole(&self.k_buf), kn_rows, kn_dim,
                                eps, rms_flags, backbone_dtype_code(self.config.act_dtype),
                            )?;
                        }
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_rope_all", &mut |rec, _| {
                    for (li, _) in self.resolved.layers.iter().enumerate() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        record_rope_split_qkv_cache_typed_with_layout(&ctx, rec, BufferBinding::whole(&self.q_buf), BufferBinding::whole(&self.k_buf), BufferBinding::whole(&self.v_buf), spec_b, BufferBinding::whole(&self.q_buf), kv_k, kv_v, n, n_q, n_kv, hd, max_seq, theta, Some(32), 0, backbone_dtype_code(self.config.act_dtype))?;
                    }
                    Ok(())
                })?;
            }
            if self.config.model_type.contains("gpt_neox") {
                let bb_dtype = backbone_dtype_code(self.config.act_dtype);
                sum_ms += time_cat("bb_embed", &mut |rec, _| {
                    record_embed_gather_bf16(
                        &ctx,
                        rec,
                        &self.resolved.embed_tokens,
                        BufferBinding::whole(&self.draft_pos_buf),
                        0,
                        BufferBinding::whole(&self.hidden_a_buf),
                        n,
                    )
                })?;
                sum_ms += time_cat("bb_ln_pair_24x", &mut |rec, _| {
                    for l in &self.resolved.layers {
                        record_layernorm_pair(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.hidden_a_buf),
                            BufferBinding::whole(&l.input_layernorm.weight_buf1),
                            l.input_layernorm_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.hidden_b_buf),
                            BufferBinding::whole(&l.post_attention_layernorm.weight_buf1),
                            l.post_attention_layernorm_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                            BufferBinding::whole(&self.mlp_gate_buf),
                            n,
                            h_dim,
                            eps,
                            bb_dtype,
                        )?;
                    }
                    record_layernorm(
                        &ctx,
                        rec,
                        BufferBinding::whole(&self.hidden_a_buf),
                        BufferBinding::whole(&self.resolved.final_norm.weight_buf1),
                        self.resolved.final_norm_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.hidden_b_buf),
                        n,
                        h_dim,
                        eps,
                        bb_dtype,
                    )
                })?;
                sum_ms += time_cat("bb_rope_gptneox", &mut |rec, _| {
                    for (li, _) in self.resolved.layers.iter().enumerate() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        record_rope_gptneox_qkv_cache(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.qkv_packed_buf),
                            spec_b,
                            BufferBinding::whole(&self.q_buf),
                            kv_k,
                            kv_v,
                            n,
                            n_q,
                            hd,
                            self.config.rotary_dim,
                            max_seq,
                            theta,
                            Some(32),
                            bb_dtype,
                        )?;
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_gqa_all", &mut |rec, _| {
                    for (li, _) in self.resolved.layers.iter().enumerate() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        record_gqa_causal_attention(&ctx, rec, BufferBinding::whole(&self.q_buf), kv_k, kv_v, spec_b, BufferBinding::whole(&self.hidden_b_buf), n, n_q, n_kv, hd, max_seq, Some(32), bb_dtype)?;
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_gelu_all", &mut |rec, _| {
                    for _ in &self.resolved.layers {
                        record_elem_gelu(&ctx, rec, BufferBinding::whole(&self.mlp_up_buf), BufferBinding::whole(&self.mlp_gate_buf), n * self.config.intermediate_size, false, bb_dtype)?;
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_add3_all", &mut |rec, _| {
                    for _ in &self.resolved.layers {
                        record_elem_residual_add(&ctx, rec, BufferBinding::whole(&self.hidden_a_buf), BufferBinding::whole(&self.q_buf), Some(BufferBinding::whole(&self.mlp_up_buf)), BufferBinding::whole(&self.hidden_a_buf), n * h_dim, bb_dtype)?;
                    }
                    Ok(())
                })?;
            } else {
                sum_ms += time_cat("bb_gqa_all", &mut |rec, _| {
                    for (li, _) in self.resolved.layers.iter().enumerate() {
                        let kv_off = (li as u64) * kv_layer_bytes;
                        let kv_k = BufferBinding::slice(&self.kv_cache_k, kv_off, kv_layer_bytes);
                        let kv_v = BufferBinding::slice(&self.kv_cache_v, kv_off, kv_layer_bytes);
                        record_gqa_causal_attention(&ctx, rec, BufferBinding::whole(&self.q_buf), kv_k, kv_v, spec_b, BufferBinding::whole(&self.hidden_b_buf), n, n_q, n_kv, hd, max_seq, Some(32), backbone_dtype_code(self.config.act_dtype))?;
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_add2rms_44x", &mut |rec, _| {
                    let bb_dtype = backbone_dtype_code(self.config.act_dtype);
                    for l in &self.resolved.layers {
                        record_add2_rmsnorm_typed(&ctx, rec, BufferBinding::whole(&self.hidden_a_buf), BufferBinding::whole(&self.q_buf), BufferBinding::whole(&l.post_attention_layernorm.weight_buf1), BufferBinding::whole(&self.hidden_b_buf), n, h_dim, eps, rms_flags, bb_dtype)?;
                        record_add2_rmsnorm_typed(&ctx, rec, BufferBinding::whole(&self.hidden_a_buf), BufferBinding::whole(&self.q_buf), BufferBinding::whole(&l.input_layernorm.weight_buf1), BufferBinding::whole(&self.hidden_b_buf), n, h_dim, eps, rms_flags, bb_dtype)?;
                    }
                    Ok(())
                })?;
                sum_ms += time_cat("bb_swiglu_all", &mut |rec, _| {
                    let bb_dtype = backbone_dtype_code(self.config.act_dtype);
                    for _ in &self.resolved.layers {
                        record_swiglu_mul_typed(&ctx, rec, BufferBinding::whole(&self.mlp_gate_buf), BufferBinding::whole(&self.mlp_up_buf), BufferBinding::whole(&self.mlp_gate_buf), n, self.config.intermediate_size, bb_dtype)?;
                    }
                    Ok(())
                })?;
            }
            eprintln!("[PROFILE {mname:9}] TOTAL_SUM       : {sum_ms:7.3} ms ({:.2} tok/s eq)", 1000.0 / sum_ms);
        }
        Ok(())
    }

    /// Compute cost-aware pure-integer `SpecThresholdConfig` from resolved layer + `lm_head`
    /// Draft (`buf1`) vs Full (`buf1 + buf2`) VRAM byte footprints (`0` floats, `0` model names).
    pub(crate) fn compute_spec_threshold_cfg(&self) -> SpecThresholdConfig {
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
        if self.has_bitnest1r_trunk() || self.has_subtractive_seven_octave_trunk() {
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
                // and `verify_n4` <= `direct_n1`, so `k3`/`k7`/`k15` remain net-faster well below
                // the BF16 small-model `q8 = 224` cutoff (which otherwise triggers 16-token `k0`
                // cooldowns on a single early mismatch).
                threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(128);
                threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(192);
                threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.min(240);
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
            // On GPTQ INT4 (`FormatId 13`), `draft_n1` (~2.6 ms) is 3.2x faster than `direct_n1`
            // (~8.5 ms) and `verify_n4` (~10.1 ms) / `verify_n8` (~13.9 ms) stay net-faster down
            // to ~62% (`q8 = 160`) / ~84% (`q8 = 216`) acceptance.
            threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
            threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(216);
            threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.max(244);
            threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(2);
        } else if self
            .resolved
            .layers
            .first()
            .is_some_and(|l| l.o_proj.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft)
        {
            // On FP8 E4M3 (`FormatId 14`), `draft_n1` (~5.18 ms, 193 tok/s) achieves ~96% acceptance
            // while `verify_n4`/`verify_n8`/`verify_n16` are nearly flat (~35.5 / 35.6 / 37.9 ms),
            // so `k15`/`k31` dramatically outperform `k3`/`k7` by amortizing Verify across 16-32 tokens.
            threshold_cfg.threshold_k3_q8 = threshold_cfg.threshold_k3_q8.min(160);
            threshold_cfg.threshold_k7_q8 = threshold_cfg.threshold_k7_q8.min(192);
            threshold_cfg.threshold_k15_q8 = threshold_cfg.threshold_k15_q8.min(216);
            threshold_cfg.cooldown_base = threshold_cfg.cooldown_base.min(1);
        }
        threshold_cfg
    }

    pub(crate) fn record_burst_graph_with_ring(
        &mut self,
        draft_k: u32,
        ring: Option<Arc<VulkanDescriptorRing>>,
    ) -> Result<RecordedCommandGraph, String> {
        let ctx = Arc::clone(&self.ctx);
        let mut rec = ctx.begin_recording_with_ring(false, ring)?;
        let spec_binding = BufferBinding::whole(&self.spec_bufs.device_buf);

        if draft_k > 0 {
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
            let draft_lm_head_bf16 = self.use_bf16_draft_lm_head();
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
                    draft_lm_head_bf16,
                )?;
            }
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

        // Phase 3: GPU linear prefix-accept + zero-copy KV rollback + 96 B coherent shadow copy (`0` fork KV compaction).
        let threshold_cfg = self.compute_spec_threshold_cfg();
        if draft_k > 0 {
            self.spec_bufs
                .record_burst_trace_snapshot(&mut rec, &self.funnel_scratch.argmax_tokens_buf);
        }
        record_spec_verify_and_kv_rollback_with_cfg(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&self.funnel_scratch.argmax_tokens_buf),
            &self.spec_bufs,
            draft_k,
            self.config.eos_token_id,
            Some(threshold_cfg),
        )?;
        rec.finish()
    }

    /// Build initial post-prefill `SpecControlState`: `BitNest-1R` and `SubtractiveSevenOctave`
    /// trunks (`~95-98%` acceptance, `#1310`) start at `k7` with `ema_accept_q8 = 238` so one clean
    /// `4/4` burst climbs directly to `k15` (`d = 12 + 3`), while a failing first burst drops safely
    /// to `k3` (`224 < 230`) without triggering an early `k15` Burst-0 cascade.
    pub(crate) fn initial_spec_control_state(
        &self,
        initial_kv_len: u32,
        first_token: u32,
        enable_speculative: bool,
    ) -> SpecControlState {
        let (initial_draft_k, initial_ema_override_q8) =
            if enable_speculative && self.resolved.supports_mode_a_speculative {
                if self.has_bitnest1r_trunk() || self.has_subtractive_seven_octave_trunk() {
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
