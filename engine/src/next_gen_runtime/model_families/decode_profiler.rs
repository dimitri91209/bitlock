// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Diagnostic Cold-L3 per-stage GPU profiler (`BITLOCK_NEXTGEN_PROFILE=1`) split out of
//! `decode_graphs.rs` (`Core Rule 4`; `engine/src/next_gen_runtime/model_families/decode_profiler.rs`).
//!
//! Used by: `crate::next_gen_runtime::model_families::decode_graphs`.
//! Calls: `crate::next_gen_runtime::{abi, backbone_ops, dispatch_matrix, embed_and_lm_head,
//!        model_families::config_and_weights, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{NextGenDtype, SpecControlState};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, effective_rotary_dim, record_add2_rmsnorm_typed, record_elem_gelu,
    record_elem_residual_add, record_gqa_causal_attention, record_layernorm, record_layernorm_pair,
    record_moe_topk_router_f32_ext_with_optional_pack, record_rmsnorm_pair_typed,
    record_rope_gptneox_qkv_cache,
    record_rope_split_qkv_cache_typed_with_layout, record_rope_split_qkv_qknorm_cache_bf16,
    record_swiglu_mul_typed,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, record_moe_3d_bf16_mode,
    record_moe_3d_bf16_pair_mode, record_moe_combine_sticky_i64_typed,
    record_moe_combine_sticky_i64_with_cold,
    record_moe_pack_routes_typed, MatrixDispatchScratch, VerifyStageFilter,
};
use crate::next_gen_runtime::embed_and_lm_head::{
    record_embed_gather_bf16, record_lm_head_exact_funnel_bf16,
};
use crate::next_gen_runtime::model_families::config_and_weights::{
    model_rms_flags, moe_router_ext_params, resolve_router_bias_binding, LayerFfnWeights,
    LayerQkvWeights,
};
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenCommandRecorder};
use std::sync::Arc;

impl NextGenTransformerRunner {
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
                self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, true);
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
                        let packed_inline = record_moe_topk_router_f32_ext_with_optional_pack(
                            &ctx,
                            rec,
                            BufferBinding::whole(&self.moe_router_logits_buf),
                            BufferBinding::whole(&self.moe_topk_ids_buf),
                            BufferBinding::whole(&self.moe_topk_vals_f32_buf),
                            bias_bind,
                            Some((
                                BufferBinding::whole(&self.moe_packed_routes_buf),
                                self.config.act_dtype,
                            )),
                            n,
                            num_exp,
                            top_k,
                            moe_router_ext_params(&self.config),
                        )?;
                        if !packed_inline {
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
                sum_ms += time_cat("moe_combine_all", &mut |rec, scr| {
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
                            if is_draft {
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
                            } else {
                                record_moe_combine_sticky_i64_with_cold(
                                    &ctx,
                                    rec,
                                    scr,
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
                } else if lm_head_has_legacy_funnel {
                    record_lm_head_exact_funnel_bf16(&ctx, rec, scratch, &self.funnel_scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), spec_b, n)?;
                } else {
                    record_linear_with_dtype(&ctx, rec, scratch, &self.resolved.lm_head, BufferBinding::whole(&self.hidden_b_buf), None, BufferBinding::whole(&self.funnel_scratch.draft_logits_buf), n, false, self.config.act_dtype, NextGenDtype::Fp32)?;
                }
                Ok(())
            })?;
            if let (Some(tail_off), 2, 128, 128, [0, 0, 0]) = (
                self.qk_norm_tail_word_off,
                rms_flags,
                hd,
                effective_rotary_dim(hd, self.config.rotary_dim),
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
                        record_rope_split_qkv_cache_typed_with_layout(&ctx, rec, BufferBinding::whole(&self.q_buf), BufferBinding::whole(&self.k_buf), BufferBinding::whole(&self.v_buf), spec_b, BufferBinding::whole(&self.q_buf), kv_k, kv_v, n, n_q, n_kv, hd, self.config.rotary_dim, max_seq, theta, Some(32), 0, backbone_dtype_code(self.config.act_dtype))?;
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
}
