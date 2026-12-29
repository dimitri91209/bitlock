// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-layer `qwen4_exp` batched forward pass (`GDN`, `QSA`, `PLE`, `Hyper-Connections`,
//! `Hybrid MoE`, and `lm_head` + `argmax`)
//! (`engine/src/next_gen_runtime/qwen4_layer_dispatch/forward_pass.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch::generation_loop`.
//! Calls: `crate::next_gen_runtime::{attention, backbone_ops, dispatch_matrix, embed_and_lm_head,
//!        qwen4_gdn_hc_ple_ops, qwen4_hybrid_moe, qwen4_qsa_ops, vulkan_context}`.

use super::{Qwen4HcWeights, Qwen4LayerAttnWeights, Qwen4RuntimeState};
use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind, PC_FLAG_IS_FUNNEL_PASS3,
};
use crate::next_gen_runtime::attention::qwen4_qsa_gdn::{
    record_qwen4_gdn_attention_block, record_qwen4_qsa_attention_block, Qwen4GdnScratch,
    Qwen4QsaScratch,
};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_elem_residual_add, record_moe_topk_router_f32_ext,
    record_mul_sigmoid_gate_typed, record_swiglu_mul_typed, MoeRouterExtParams,
    MoeRouterScoringMode,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, record_stage_a_bf16,
    MatrixDispatchScratch,
};
use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
use crate::next_gen_runtime::ple_reader::QWEN4_PLE_LAYER_INDEX;
use crate::next_gen_runtime::qwen4_gdn_hc_ple_ops::{
    record_embed_hc_gather, record_hc_residual_add, record_ple_dequant,
    record_ple_state_ring_commit, record_qwen4_ple_gate_conv_add, Qwen4PlePush,
    QWEN4_PLE_RING_ROWS,
};
use crate::next_gen_runtime::qwen4_qsa_ops::argmax_flags_with_bf16_input;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenCommandRecorder};
use bytemuck::cast_slice;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

/// Build `[t, h, w]` M-RoPE position words and GDN causal parent indices for one `qwen4_exp`
/// batch. Uses `SpecTree` node `depths` and `parents` when verifying a tree batch, or linear
/// `kv_pos + t` / `t - 1` positions for sequential prefill/decode batches.
pub(super) fn build_qwen4_batch_mrope_and_parents(
    kv_pos: u32,
    rope_delta: i64,
    num_tokens: usize,
    tree_topology: Option<(&[i32], &[i32])>,
) -> Result<(Vec<u32>, Vec<i32>), String> {
    let mut mrope_words = Vec::with_capacity(num_tokens * 3);
    let mut parent_words = Vec::with_capacity(num_tokens);
    if let Some((depths, parents)) = tree_topology {
        if depths.len() < num_tokens || parents.len() < num_tokens {
            return Err(format!(
                "qwen4_exp SpecTree topology mismatch: num_tokens={num_tokens}, depths={}, parents={}",
                depths.len(),
                parents.len()
            ));
        }
        for t in 0..num_tokens {
            let depth = depths[t].max(0) as u32;
            let rope_pos = ((kv_pos.saturating_add(depth)) as i64 + rope_delta).max(0) as u32;
            mrope_words.push(rope_pos);
            mrope_words.push(rope_pos);
            mrope_words.push(rope_pos);
            parent_words.push(parents[t]);
        }
    } else {
        for t in 0..num_tokens {
            let rope_pos = ((kv_pos.saturating_add(t as u32)) as i64 + rope_delta).max(0) as u32;
            mrope_words.push(rope_pos);
            mrope_words.push(rope_pos);
            mrope_words.push(rope_pos);
            parent_words.push(if t == 0 { -1i32 } else { (t - 1) as i32 });
        }
    }
    Ok((mrope_words, parent_words))
}

impl Qwen4RuntimeState {
    /// When `spec_verify == true`, snapshots GDN `state_s` upfront and runs with `n_adv = 0`
    /// so caller commits strictly the accepted prefix (`decode_verify_and_commit_greedy`).
    pub(super) fn decode_batch_forward(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        spec_verify: bool,
    ) -> Result<Vec<u32>, String> {
        let force_draft = tokens.len() == 1
            && !spec_verify
            && std::env::var_os("BITLOCK_QWEN4_FORCE_DRAFT").is_some_and(|v| v == "1");
        self.decode_batch_forward_mode(tokens, prev_tokens_per_tok, kv_pos, spec_verify, force_draft)
    }

    /// Core batched forward pass with explicit `is_mode_a_draft` (`FormatId 10` self-spec Draft vs Verify).
    pub(super) fn decode_batch_forward_mode(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        spec_verify: bool,
        is_mode_a_draft: bool,
    ) -> Result<Vec<u32>, String> {
        self.decode_batch_forward_mode_with_argmax(
            tokens,
            prev_tokens_per_tok,
            kv_pos,
            spec_verify,
            is_mode_a_draft,
            true,
            None,
        )
    }

    /// Tree-topology speculative verify forward pass preserving `SpecTree` node `depths` and `parents`.
    pub(super) fn decode_batch_forward_tree(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        depths: &[i32],
        parents: &[i32],
    ) -> Result<Vec<u32>, String> {
        self.decode_batch_forward_mode_with_argmax(
            tokens,
            prev_tokens_per_tok,
            kv_pos,
            true,
            false,
            true,
            Some((depths, parents)),
        )
    }

    /// Execute the full batched forward pass leaving exact `FP32` logits in `self.logits_buf`
    /// without launching `lmhead_fp32_argmax_rows_core13` (`0` redundant vocab scan when GPU stochastic sampling follows).
    pub(super) fn decode_batch_logits_only_mode(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        spec_verify: bool,
        is_mode_a_draft: bool,
    ) -> Result<(), String> {
        let _ = self.decode_batch_forward_mode_with_argmax(
            tokens,
            prev_tokens_per_tok,
            kv_pos,
            spec_verify,
            is_mode_a_draft,
            false,
            None,
        )?;
        Ok(())
    }

    /// Tree-topology logits-only speculative verify forward pass preserving `SpecTree` node `depths` and `parents`.
    pub(super) fn decode_batch_logits_only_tree(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        depths: &[i32],
        parents: &[i32],
    ) -> Result<(), String> {
        let _ = self.decode_batch_forward_mode_with_argmax(
            tokens,
            prev_tokens_per_tok,
            kv_pos,
            true,
            false,
            false,
            Some((depths, parents)),
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn decode_batch_forward_mode_with_argmax(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
        spec_verify: bool,
        is_mode_a_draft: bool,
        run_argmax: bool,
        tree_topology: Option<(&[i32], &[i32])>,
    ) -> Result<Vec<u32>, String> {
        let n_tok = tokens.len() as u32;
        let n_tok_us = tokens.len();
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let bb = backbone_dtype_code(NextGenDtype::Bf16);
        let use_format10_draft = is_mode_a_draft && n_tok == 1 && !spec_verify;

        // Overlap PLE SSD read with embed gather + layer 0 execution.
        let ple_ticket = if let Some(ref reader) = self.ple_reader {
            let tok_i64: Vec<i64> = tokens.iter().map(|&t| t as i64).collect();
            Some(reader.issue(&tok_i64, prev_tokens_per_tok)?)
        } else {
            None
        };

        let (mrope_words, parent_words) = build_qwen4_batch_mrope_and_parents(
            kv_pos,
            self.rope_delta,
            n_tok_us,
            tree_topology,
        )?;
        // Write tiny per-step inputs directly into persistent HOST_VISIBLE staging buffers
        // (`0` staging allocs, `0` hidden `submit_and_wait` syncs).
        self.token_id_stage.write_host_bytes(cast_slice(tokens))?;
        self.mrope_pos_stage
            .write_host_bytes(cast_slice(&mrope_words))?;
        self.gdn_parent_idx_stage
            .write_host_bytes(cast_slice(&parent_words))?;

        // Open ONE command buffer spanning input copies, optional GDN `spec_verify` snapshots,
        // and consecutive GPU-only layers until a layer requires CPU MoE readout or final argmax.
        let mut rec = self.ctx.begin_recording(true)?;
        self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
        rec.copy_buffer(
            self.token_id_stage.raw_buffer(),
            self.token_id_buf.raw_buffer(),
            0,
            0,
            (n_tok_us * 4) as u64,
        );
        rec.copy_buffer(
            self.mrope_pos_stage.raw_buffer(),
            self.mrope_pos_buf.raw_buffer(),
            0,
            0,
            (n_tok_us * 3 * 4) as u64,
        );
        rec.copy_buffer(
            self.gdn_parent_idx_stage.raw_buffer(),
            self.gdn_parent_idx_buf.raw_buffer(),
            0,
            0,
            (n_tok_us * 4) as u64,
        );
        // If spec_verify, snapshot all GDN recurrent states inside the same CB BEFORE layer 0.
        if spec_verify {
            for (gs, snap) in self.gdn_states.iter().zip(self.gdn_state_snapshots.iter()) {
                rec.copy_buffer(
                    gs.state_s.raw_buffer(),
                    snap.raw_buffer(),
                    0,
                    0,
                    gs.state_s.byte_len as u64,
                );
            }
        }
        rec.transfer_to_compute_barrier();

        // Track layer-local GDN/QSA indices in exact order.
        let mut gdn_idx = 0usize;
        let mut qsa_idx = 0usize;
        let mut ple_ticket_opt = ple_ticket;
        let trace_dir: Option<PathBuf> = std::env::var_os("BITLOCK_QWEN4_TRACE_DIR")
            .filter(|_| kv_pos == 0 && !spec_verify)
            .map(PathBuf::from);
        let prof_l0 = std::env::var_os("BITLOCK_QWEN4_PROFILE_L0").is_some_and(|v| v == "1")
            && kv_pos == 10;
        macro_rules! prof_mark {
            ($label:expr, $lidx:expr) => {{
                let t0 = Instant::now();
                let next_rec = self.ctx.begin_recording(true)?;
                let prev_rec = std::mem::replace(&mut rec, next_rec);
                let g = prev_rec.finish()?;
                self.ctx.submit_and_wait(&g)?;
                let ms = t0.elapsed().as_secs_f64() * 1000.0;
                eprintln!("[qwen4_prof] pos={kv_pos} n={n_tok} L{} {}={ms:.3}ms", $lidx, $label);
            }};
        }
        if let Some(ref td) = trace_dir {
            std::fs::create_dir_all(td)
                .map_err(|e| format!("create trace dir {} failed: {e}", td.display()))?;
        }
        let dump_dev = |td: &Option<PathBuf>,
                        name: &str,
                        buf: &VulkanDeviceBuffer,
                        len: usize|
         -> Result<(), String> {
            if let Some(ref dir) = td {
                let bytes = self.ctx.download_from_device(buf, 0, len)?;
                std::fs::write(dir.join(name), &bytes)
                    .map_err(|e| format!("write trace {name} failed: {e}"))?;
            }
            Ok(())
        };

        let mut sum_gpu_ms = 0.0f64;
        let mut sum_cpu_ms = 0.0f64;
        let mut sum_post_ms = 0.0f64;
        for layer_idx in 0..self.layers.len() {
            if layer_idx == 0 {
                if self.embed_tokens.format_id == FormatId::Passthrough {
                    record_embed_hc_gather(
                        &self.ctx,
                        &mut rec,
                        BufferBinding::whole(&self.embed_tokens.weight_buf1),
                        self.ctx.dummy_binding(),
                        self.ctx.dummy_binding(),
                        self.ctx.dummy_binding(),
                        BufferBinding::whole(&self.hc_state_a),
                        BufferBinding::whole(&self.token_id_buf),
                        self.config.vocab_size,
                        n_tok,
                        d,
                        hc,
                        false,
                        0,
                        0,
                        0,
                    )?;
                } else {
                    // Quantized embed_tokens (e.g. FormatId 2): decode exact BF16 rows into
                    // `mixed_in_buf` via `record_embed_gather_bf16`, then replicate across all
                    // `hc` Hyper-Connection streams (`0` extra shaders, `100%` bit-exact).
                    record_embed_gather_bf16(
                        &self.ctx,
                        &mut rec,
                        &self.embed_tokens,
                        BufferBinding::whole(&self.token_id_buf),
                        0,
                        BufferBinding::whole(&self.mixed_in_buf),
                        n_tok,
                    )?;
                    rec.compute_to_transfer_barrier();
                    let row_bytes = (d as u64) * 2;
                    for t in 0..(n_tok as u64) {
                        for stream in 0..(hc as u64) {
                            rec.copy_buffer(
                                self.mixed_in_buf.raw_buffer(),
                                self.hc_state_a.raw_buffer(),
                                t * row_bytes,
                                (t * hc as u64 + stream) * row_bytes,
                                row_bytes,
                            );
                        }
                    }
                    rec.transfer_to_compute_barrier();
                }
            }

            // Execute PLE strictly at 0-indexed layer 1 (`layers.1.ple.*`).
            if layer_idx == QWEN4_PLE_LAYER_INDEX {
                if let (Some(ticket), Some(ref reader), Some(ref pw)) =
                    (ple_ticket_opt.take(), &self.ple_reader, &self.ple_weights)
                {
                    let mut raw_ple = vec![0u8; n_tok_us * d as usize];
                    reader.collect(ticket, &mut raw_ple)?;
                    self.ple_raw_stage.write_host_bytes(&raw_ple)?;
                    rec.copy_buffer(
                        self.ple_raw_stage.raw_buffer(),
                        self.ple_raw_buf.raw_buffer(),
                        0,
                        0,
                        raw_ple.len() as u64,
                    );
                    rec.transfer_to_compute_barrier();
                    record_ple_dequant(
                        &self.ctx,
                        &mut rec,
                        BufferBinding::whole(&self.ple_raw_buf),
                        BufferBinding::whole(&pw.weight_scale_buf),
                        BufferBinding::whole(&self.ple_bf16_buf),
                        n_tok,
                        d,
                        0,
                        0,
                        0,
                    )?;
                    self.mat_scratch.clear_stage_a_cache();
                    record_linear_with_dtype_siblings(
                        &self.ctx,
                        &mut rec,
                        &mut self.mat_scratch,
                        &[
                            (&pw.key_proj, None, BufferBinding::whole(&self.ple_k_buf)),
                            (&pw.value_proj, None, BufferBinding::whole(&self.ple_v_buf)),
                        ],
                        BufferBinding::whole(&self.ple_bf16_buf),
                        n_tok,
                        use_format10_draft,
                        NextGenDtype::Bf16,
                        NextGenDtype::Bf16,
                    )?;
                    rec.compute_barrier();
                    record_qwen4_ple_gate_conv_add(
                        &self.ctx,
                        &mut rec,
                        BufferBinding::whole(&self.hc_state_a),
                        BufferBinding::whole(&self.ple_k_buf),
                        BufferBinding::whole(&self.ple_v_buf),
                        BufferBinding::whole(&pw.norms_packed),
                        BufferBinding::whole(&pw.conv1d_w),
                        BufferBinding::whole(&self.ple_ring_buf),
                        BufferBinding::whole(&self.ple_gvn_buf),
                        Qwen4PlePush {
                            num_tokens: n_tok,
                            hidden_dim: d,
                            hc_count: hc,
                            ring_rows: QWEN4_PLE_RING_ROWS,
                            ring_head: self.ple_ring_head,
                            eps_bits: self.config.rms_norm_eps_f32_bits,
                            inv_hidden_dim_bits: (1.0f32 / d as f32).to_bits(),
                            inv_sqrt_d_bits: (1.0f32 / (d as f32).sqrt()).to_bits(),
                        },
                    )?;
                    if spec_verify {
                        rec.compute_to_transfer_barrier();
                        rec.copy_buffer(
                            self.ple_gvn_buf.raw_buffer(),
                            self.ple_gvn_snapshot.raw_buffer(),
                            0,
                            0,
                            (n_tok_us * (hc * d) as usize * 2) as u64,
                        );
                        rec.transfer_to_compute_barrier();
                    } else {
                        record_ple_state_ring_commit(
                            &self.ctx,
                            &mut rec,
                            BufferBinding::whole(&self.ple_gvn_buf),
                            BufferBinding::whole(&self.ple_ring_buf),
                            BufferBinding::whole(&self.ple_ring_meta_buf),
                            n_tok,
                            hc * d,
                            QWEN4_PLE_RING_ROWS,
                            self.ple_ring_head,
                            true,
                            0,
                            0,
                        )?;
                        self.ple_ring_head = (self.ple_ring_head + n_tok) % QWEN4_PLE_RING_ROWS;
                    }
                }
            }

            if let Some(ref td) = trace_dir {
                let g_tmp = rec.finish()?;
                self.ctx.submit_and_wait(&g_tmp)?;
                rec = self.ctx.begin_recording(true)?;
                let _ = td;
                if layer_idx == QWEN4_PLE_LAYER_INDEX {
                    dump_dev(&trace_dir, "l01_ple_raw.bin", &self.ple_raw_buf, d as usize)?;
                    dump_dev(&trace_dir, "l01_ple_bf16.bin", &self.ple_bf16_buf, d as usize * 2)?;
                    dump_dev(&trace_dir, "l01_ple_k.bin", &self.ple_k_buf, hc as usize * d as usize * 2)?;
                    dump_dev(&trace_dir, "l01_ple_v.bin", &self.ple_v_buf, d as usize * 2)?;
                    dump_dev(&trace_dir, "l01_ple_gvn.bin", &self.ple_gvn_buf, hc as usize * d as usize * 2)?;
                    dump_dev(&trace_dir, "l01_hc_a_post_ple.bin", &self.hc_state_a, hc as usize * d as usize * 2)?;
                }
            }
            // 1. Attention Hyper-Connection premix + mix.
            let attn_hc_ref = &self.layers[layer_idx].attn_hc;
            let attn_hc_norm = Arc::clone(&attn_hc_ref.hc_norm);
            let attn_hc_down = Arc::clone(&attn_hc_ref.down);
            let attn_hc_up = Arc::clone(&attn_hc_ref.up);
            let attn_hc_inj = attn_hc_ref.inject.as_ref().map(Arc::clone);
            let attn_hc_owned = Qwen4HcWeights {
                hc_norm: attn_hc_norm,
                down: attn_hc_down,
                up: attn_hc_up,
                inject: attn_hc_inj,
            };
            Self::record_hc_block_static(
                &self.ctx,
                &self.config,
                &mut self.mat_scratch,
                &self.hn_buf,
                &self.hc_down_buf,
                &self.hc_up_buf,
                &self.hc_inj_logit_buf,
                &self.hc_inj_out_buf,
                &self.mixed_in_buf,
                &mut rec,
                &self.hc_state_a,
                &attn_hc_owned,
                n_tok,
                0,
                use_format10_draft,
            )?;
            if prof_l0 && (layer_idx == 0 || layer_idx == 3) {
                prof_mark!("hc1", layer_idx);
            }

            // 2. Drop-in Attention branch (GDN linear attention or QSA sparse attention).
            match &self.layers[layer_idx].attn {
                Qwen4LayerAttnWeights::Gdn(gw) => {
                    let gdn_scratch = Qwen4GdnScratch {
                        mixed_in_buf: &self.mixed_in_buf,
                        gdn_proj_buf: &self.gdn_proj_buf,
                        gdn_proj_pack_buf: &self.gdn_proj_pack_buf,
                        gdn_proj_snapshot: &self.gdn_proj_snapshots[gdn_idx],
                        gdn_parent_idx_buf: &self.gdn_parent_idx_buf,
                        gdn_raw_o_buf: &self.gdn_raw_o_buf,
                        gdn_out_buf: &self.gdn_out_buf,
                        block_out_buf: &self.block_out_buf,
                    };
                    record_qwen4_gdn_attention_block(
                        &self.ctx,
                        &mut rec,
                        &mut self.mat_scratch,
                        gw,
                        &mut self.gdn_states[gdn_idx],
                        &gdn_scratch,
                        n_tok,
                        self.config.rms_norm_eps_f32_bits,
                        spec_verify,
                        use_format10_draft,
                    )?;
                    if prof_l0 && layer_idx == 0 {
                        prof_mark!("gdn_attn", layer_idx);
                    }
                    gdn_idx += 1;
                }
                Qwen4LayerAttnWeights::Qsa(qw) => {
                    let qsa_scratch = Qwen4QsaScratch {
                        mixed_in_buf: &self.mixed_in_buf,
                        cos_sin_buf: &self.cos_sin_buf,
                        mrope_pos_buf: &self.mrope_pos_buf,
                        qsa_proj_buf: &self.qsa_proj_buf,
                        qsa_proj_pack_buf: &self.qsa_proj_pack_buf,
                        qsa_q_buf: &self.qsa_q_buf,
                        qsa_qg_buf: &self.qsa_qg_buf,
                        qsa_idx_q_buf: &self.qsa_idx_q_buf,
                        qsa_idx_k_buf: &self.qsa_idx_k_buf,
                        qsa_scores_buf: &self.qsa_scores_buf,
                        qsa_sel_blocks_buf: &self.qsa_sel_blocks_buf,
                        qsa_attn_out_buf: &self.qsa_attn_out_buf,
                        block_out_buf: &self.block_out_buf,
                    };
                    record_qwen4_qsa_attention_block(
                        &self.ctx,
                        &mut rec,
                        &mut self.mat_scratch,
                        qw,
                        &self.qsa_states[qsa_idx],
                        &self.kv_ring,
                        &qsa_scratch,
                        kv_pos,
                        n_tok,
                        self.max_blocks,
                        self.config.rms_norm_eps_f32_bits,
                        use_format10_draft,
                    )?;
                    if prof_l0 && layer_idx == 3 {
                        prof_mark!("qsa_attn", layer_idx);
                    }
                    qsa_idx += 1;
                }
            }

            // 3. Pure-integer StickyAccI64 HC residual add (`hc_state_a -> hc_state_b`).
            record_hc_residual_add(
                &self.ctx,
                &mut rec,
                BufferBinding::whole(&self.hc_state_a),
                BufferBinding::whole(&self.block_out_buf),
                BufferBinding::whole(&self.hc_inj_out_buf),
                BufferBinding::whole(&self.hc_state_b),
                n_tok,
                d,
                hc,
                0,
                0,
                0,
                0,
                0,
            )?;
            if trace_dir.is_some() {
                let g_tmp = rec.finish()?;
                self.ctx.submit_and_wait(&g_tmp)?;
                rec = self.ctx.begin_recording(true)?;
                dump_dev(
                    &trace_dir,
                    &format!("l{layer_idx:02}_attn_out.bin"),
                    &self.block_out_buf,
                    d as usize * 2,
                )?;
                dump_dev(
                    &trace_dir,
                    &format!("l{layer_idx:02}_attn_inj.bin"),
                    &self.hc_inj_out_buf,
                    hc as usize * 2,
                )?;
                dump_dev(
                    &trace_dir,
                    &format!("l{layer_idx:02}_hc_b.bin"),
                    &self.hc_state_b,
                    hc as usize * d as usize * 2,
                )?;
            }

            // 4. MLP Hyper-Connection premix + mix.
            let mlp_hc_ref = &self.layers[layer_idx].mlp_hc;
            let mlp_hc_owned = Qwen4HcWeights {
                hc_norm: Arc::clone(&mlp_hc_ref.hc_norm),
                down: Arc::clone(&mlp_hc_ref.down),
                up: Arc::clone(&mlp_hc_ref.up),
                inject: mlp_hc_ref.inject.as_ref().map(Arc::clone),
            };
            Self::record_hc_block_static(
                &self.ctx,
                &self.config,
                &mut self.mat_scratch,
                &self.hn_buf,
                &self.hc_down_buf,
                &self.hc_up_buf,
                &self.hc_inj_logit_buf,
                &self.hc_inj_out_buf,
                &self.mixed_in_buf,
                &mut rec,
                &self.hc_state_b,
                &mlp_hc_owned,
                n_tok,
                0,
                use_format10_draft,
            )?;
            if prof_l0 && (layer_idx == 0 || layer_idx == 3) {
                prof_mark!("hc2", layer_idx);
            }

            // 5. Router + Shared expert (plus routed MoE hook).
            // All `dealignai--` dense layers (`mlp.gate`, `shared_*`) are `FormatId 10`
            // (`Bf16SubtractiveSevenOctave`) and support exact `FP32` epilogue output for the router.
            let mlp_w = &self.layers[layer_idx].mlp;
            self.mat_scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &mlp_w.gate,
                BufferBinding::whole(&self.mixed_in_buf),
                None,
                BufferBinding::whole(&self.moe_router_logits_buf),
                n_tok,
                use_format10_draft,
                NextGenDtype::Bf16,
                NextGenDtype::Fp32,
            )?;
            rec.compute_barrier();
            record_moe_topk_router_f32_ext(
                &self.ctx,
                &mut rec,
                BufferBinding::whole(&self.moe_router_logits_buf),
                BufferBinding::whole(&self.moe_topk_ids_buf),
                BufferBinding::whole(&self.moe_topk_vals_buf),
                None,
                n_tok,
                self.config.num_experts,
                self.config.num_experts_per_tok,
                MoeRouterExtParams {
                    norm_topk_prob: self.config.norm_topk_prob,
                    scoring_mode: MoeRouterScoringMode::Softmax,
                    n_group: 0,
                    topk_group: 0,
                    group_sum_top2: false,
                    routed_scaling_factor_bits: 1.0f32.to_bits(),
                    bias_offset_elems: 0,
                },
            )?;
            // Execute active routed `top_k` experts on VRAM-hot + CPU-cold, combining into `block_out_buf`.
            // Submit right after `moe_topk_router` so the `shared_expert` chain executes asynchronously
            // on GPU inside the same command buffer as `hot_moe`, fully overlapping `cold_cpu`!
            if self
                .expert_locs
                .get(layer_idx)
                .and_then(|l| l.gate.as_ref())
                .is_some()
            {
                let k_tok = self.config.num_experts_per_tok as usize;
                let ids_len = n_tok_us * k_tok * 4;
                let vals_len = n_tok_us * k_tok * 4;
                let act_len = n_tok_us * d as usize * 2;
                // Copy router outputs & MLP input into persistent HOST_VISIBLE buffers in the
                // same command buffer — eliminates 3 separate `download_from_device` syncs/layer.
                rec.compute_to_transfer_barrier();
                rec.copy_buffer(
                    self.moe_topk_ids_buf.raw_buffer(),
                    self.moe_topk_ids_stage.raw_buffer(),
                    0,
                    0,
                    ids_len as u64,
                );
                rec.copy_buffer(
                    self.moe_topk_vals_buf.raw_buffer(),
                    self.moe_topk_vals_stage.raw_buffer(),
                    0,
                    0,
                    vals_len as u64,
                );
                rec.copy_buffer(
                    self.mixed_in_buf.raw_buffer(),
                    self.moe_act_stage.raw_buffer(),
                    0,
                    0,
                    act_len as u64,
                );
                let layer_t0 = Instant::now();
                let layer_graph = rec.finish()?;
                self.ctx.submit_and_wait(&layer_graph)?;
                let gpu_ms = layer_t0.elapsed().as_secs_f64() * 1000.0;
                sum_gpu_ms += gpu_ms;

                let cpu_t0 = Instant::now();
                let ids_bytes = &self
                    .moe_topk_ids_stage
                    .as_mapped_slice()
                    .ok_or_else(|| "moe_topk_ids_stage not mapped".to_string())?[..ids_len];
                let vals_bytes = &self
                    .moe_topk_vals_stage
                    .as_mapped_slice()
                    .ok_or_else(|| "moe_topk_vals_stage not mapped".to_string())?[..vals_len];
                let act_bytes = &self
                    .moe_act_stage
                    .as_mapped_slice()
                    .ok_or_else(|| "moe_act_stage not mapped".to_string())?[..act_len];
                let ids: &[i32] = cast_slice(ids_bytes);
                let vals: &[f32] = cast_slice(vals_bytes);
                let act_bf16: &[u16] = cast_slice(act_bytes);
                let ctx_ref = &self.ctx;
                let cfg_ref = &self.config;
                let mixed_in_ref = &self.mixed_in_buf;
                let sh_gu_buf = &self.moe_shared_gate_up_buf;
                let sh_g_buf = &self.moe_shared_gate_buf;
                let sh_u_buf = &self.moe_shared_up_buf;
                let sh_act_buf = &self.moe_shared_act_buf;
                let sh_out_buf = &self.moe_shared_out_buf;
                let sh_scalar_buf = &self.moe_shared_scalar_buf;
                let blk_out_buf = &self.block_out_buf;
                let record_shared =
                    |srec: &mut NextGenCommandRecorder<'_>,
                     s_scratch: &mut MatrixDispatchScratch|
                     -> Result<(), String> {
                        s_scratch.clear_stage_a_cache();
                        let (shared_g_bind, shared_u_bind) =
                            if let Some(ref stacked_gu) = mlp_w.shared_gate_up_stacked {
                                let inter_bytes =
                                    (cfg_ref.shared_expert_intermediate_size as u64) * 2;
                                record_linear_with_dtype(
                                    ctx_ref,
                                    srec,
                                    s_scratch,
                                    stacked_gu,
                                    BufferBinding::whole(mixed_in_ref),
                                    None,
                                    BufferBinding::whole(sh_gu_buf),
                                    n_tok,
                                    use_format10_draft,
                                    NextGenDtype::Bf16,
                                    NextGenDtype::Bf16,
                                )?;
                                record_linear_with_dtype(
                                    ctx_ref,
                                    srec,
                                    s_scratch,
                                    &mlp_w.shared_expert_gate_w,
                                    BufferBinding::whole(mixed_in_ref),
                                    None,
                                    BufferBinding::whole(sh_scalar_buf),
                                    n_tok,
                                    use_format10_draft,
                                    NextGenDtype::Bf16,
                                    NextGenDtype::Bf16,
                                )?;
                                if n_tok == 1 {
                                    (
                                        BufferBinding::slice(sh_gu_buf, 0, inter_bytes),
                                        BufferBinding::slice(sh_gu_buf, inter_bytes, inter_bytes),
                                    )
                                } else {
                                    srec.compute_to_transfer_barrier();
                                    for t in 0..(n_tok as u64) {
                                        srec.copy_buffer(
                                            sh_gu_buf.raw_buffer(),
                                            sh_g_buf.raw_buffer(),
                                            t * inter_bytes * 2,
                                            t * inter_bytes,
                                            inter_bytes,
                                        );
                                        srec.copy_buffer(
                                            sh_gu_buf.raw_buffer(),
                                            sh_u_buf.raw_buffer(),
                                            t * inter_bytes * 2 + inter_bytes,
                                            t * inter_bytes,
                                            inter_bytes,
                                        );
                                    }
                                    srec.transfer_to_compute_barrier();
                                    (BufferBinding::whole(sh_g_buf), BufferBinding::whole(sh_u_buf))
                                }
                            } else {
                                let g_w = mlp_w.shared_gate_proj.as_ref().ok_or_else(|| {
                                    format!(
                                        "layer {layer_idx} missing shared_expert.gate_proj.weight"
                                    )
                                })?;
                                let u_w = mlp_w.shared_up_proj.as_ref().ok_or_else(|| {
                                    format!("layer {layer_idx} missing shared_expert.up_proj.weight")
                                })?;
                                record_linear_with_dtype_siblings(
                                    ctx_ref,
                                    srec,
                                    s_scratch,
                                    &[
                                        (g_w, None, BufferBinding::whole(sh_g_buf)),
                                        (u_w, None, BufferBinding::whole(sh_u_buf)),
                                    ],
                                    BufferBinding::whole(mixed_in_ref),
                                    n_tok,
                                    use_format10_draft,
                                    NextGenDtype::Bf16,
                                    NextGenDtype::Bf16,
                                )?;
                                record_linear_with_dtype(
                                    ctx_ref,
                                    srec,
                                    s_scratch,
                                    &mlp_w.shared_expert_gate_w,
                                    BufferBinding::whole(mixed_in_ref),
                                    None,
                                    BufferBinding::whole(sh_scalar_buf),
                                    n_tok,
                                    use_format10_draft,
                                    NextGenDtype::Bf16,
                                    NextGenDtype::Bf16,
                                )?;
                                (BufferBinding::whole(sh_g_buf), BufferBinding::whole(sh_u_buf))
                            };
                        srec.compute_barrier();
                        record_swiglu_mul_typed(
                            ctx_ref,
                            srec,
                            shared_g_bind,
                            shared_u_bind,
                            BufferBinding::whole(sh_act_buf),
                            n_tok,
                            cfg_ref.shared_expert_intermediate_size,
                            bb,
                        )?;
                        srec.compute_barrier();
                        s_scratch.clear_stage_a_cache();
                        record_linear_with_dtype(
                            ctx_ref,
                            srec,
                            s_scratch,
                            &mlp_w.shared_down_proj,
                            BufferBinding::whole(sh_act_buf),
                            None,
                            BufferBinding::whole(sh_out_buf),
                            n_tok,
                            use_format10_draft,
                            NextGenDtype::Bf16,
                            NextGenDtype::Bf16,
                        )?;
                        srec.compute_barrier();
                        record_mul_sigmoid_gate_typed(
                            ctx_ref,
                            srec,
                            BufferBinding::whole(sh_out_buf),
                            BufferBinding::whole(sh_scalar_buf),
                            BufferBinding::whole(blk_out_buf),
                            n_tok,
                            d,
                            bb,
                            bb,
                        )?;
                        Ok(())
                    };
                let routed_bf16 = if let Some(fast_out) = self
                    .hybrid_moe
                    .eval_routed_batch_with_async_gpu(
                        &self.ctx,
                        &mut self.mat_scratch,
                        layer_idx,
                        n_tok_us,
                        ids,
                        vals,
                        act_bf16,
                        &self.mixed_in_buf,
                        Some(record_shared),
                    )? {
                    fast_out
                } else {
                    let mut sh_rec = self.ctx.begin_recording(true)?;
                    record_shared(&mut sh_rec, &mut self.mat_scratch)?;
                    let sh_g = sh_rec.finish()?;
                    self.ctx.submit_and_wait(&sh_g)?;
                    let mut out = Vec::with_capacity(n_tok_us * d as usize);
                    for t in 0..n_tok_us {
                        let part = self.eval_routed_nvfp4_experts_cpu_fallback(
                            layer_idx,
                            &ids[t * k_tok..(t + 1) * k_tok],
                            &vals[t * k_tok..(t + 1) * k_tok],
                            &act_bf16[t * d as usize..(t + 1) * d as usize],
                        )?;
                        out.extend_from_slice(&part);
                    }
                    out
                };
                let cpu_ms = cpu_t0.elapsed().as_secs_f64() * 1000.0;
                sum_cpu_ms += cpu_ms;
                let post_t0 = Instant::now();
                if (layer_idx <= 1 || layer_idx == 3 || layer_idx == 47)
                    && std::env::var_os("BITLOCK_QWEN4_TRACE").is_some()
                {
                    eprintln!(
                        "[qwen4_trace] pos={kv_pos} n={n_tok} layer={layer_idx} gpu_ms={gpu_ms:.2} cpu_moe_ms={cpu_ms:.2}"
                    );
                }
                if let Some(ref dir) = trace_dir {
                    std::fs::write(dir.join(format!("l{layer_idx:02}_router_ids.bin")), ids_bytes)
                        .map_err(|e| format!("write trace router_ids failed: {e}"))?;
                    std::fs::write(dir.join(format!("l{layer_idx:02}_router_vals.bin")), vals_bytes)
                        .map_err(|e| format!("write trace router_vals failed: {e}"))?;
                    std::fs::write(dir.join(format!("l{layer_idx:02}_mixed_mlp.bin")), act_bytes)
                        .map_err(|e| format!("write trace mixed_mlp failed: {e}"))?;
                    std::fs::write(
                        dir.join(format!("l{layer_idx:02}_moe_routed.bin")),
                        cast_slice(&routed_bf16),
                    )
                    .map_err(|e| format!("write trace moe_routed failed: {e}"))?;
                    dump_dev(
                        &trace_dir,
                        &format!("l{layer_idx:02}_moe_shared.bin"),
                        &self.block_out_buf,
                        d as usize * 2,
                    )?;
                }
                let routed_bytes: &[u8] = cast_slice(&routed_bf16);
                self.moe_routed_stage.write_host_bytes(routed_bytes)?;
                // Reopen ONE CB covering routed upload + residual adds + next layer (or final head):
                // eliminates both the hidden `upload_into_device` sync and the `add_g` sync/layer.
                rec = self.ctx.begin_recording(true)?;
                rec.copy_buffer(
                    self.moe_routed_stage.raw_buffer(),
                    self.moe_routed_out_buf.raw_buffer(),
                    0,
                    0,
                    routed_bytes.len() as u64,
                );
                rec.transfer_to_compute_barrier();
                record_elem_residual_add(
                    &self.ctx,
                    &mut rec,
                    BufferBinding::whole(&self.block_out_buf),
                    BufferBinding::whole(&self.moe_routed_out_buf),
                    None,
                    BufferBinding::whole(&self.block_out_buf),
                    n_tok * d,
                    bb,
                )?;
                rec.compute_barrier();
                record_hc_residual_add(
                    &self.ctx,
                    &mut rec,
                    BufferBinding::whole(&self.hc_state_b),
                    BufferBinding::whole(&self.block_out_buf),
                    BufferBinding::whole(&self.hc_inj_out_buf),
                    BufferBinding::whole(&self.hc_state_a),
                    n_tok,
                    d,
                    hc,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
                rec.compute_barrier();
                sum_post_ms += post_t0.elapsed().as_secs_f64() * 1000.0;
            } else {
                rec.compute_barrier();
                record_hc_residual_add(
                    &self.ctx,
                    &mut rec,
                    BufferBinding::whole(&self.hc_state_b),
                    BufferBinding::whole(&self.block_out_buf),
                    BufferBinding::whole(&self.hc_inj_out_buf),
                    BufferBinding::whole(&self.hc_state_a),
                    n_tok,
                    d,
                    hc,
                    0,
                    0,
                    0,
                    0,
                    0,
                )?;
                rec.compute_barrier();
            }
            if trace_dir.is_some() {
                let g_tmp = rec.finish()?;
                self.ctx.submit_and_wait(&g_tmp)?;
                rec = self.ctx.begin_recording(true)?;
                dump_dev(
                    &trace_dir,
                    &format!("l{layer_idx:02}_hc_a_out.bin"),
                    &self.hc_state_a,
                    hc as usize * d as usize * 2,
                )?;
            }
        }

        // Final Hyper-Connection mixer + untied `lm_head` + pure-integer `lmhead_fp32_argmax_rows_core13`
        // recorded directly into the still-open `rec` from layer 47.
        let fhc = Qwen4HcWeights {
            hc_norm: Arc::clone(&self.final_hc.hc_norm),
            down: Arc::clone(&self.final_hc.down),
            up: Arc::clone(&self.final_hc.up),
            inject: None,
        };
        Self::record_hc_block_static(
            &self.ctx,
            &self.config,
            &mut self.mat_scratch,
            &self.hn_buf,
            &self.hc_down_buf,
            &self.hc_up_buf,
            &self.hc_inj_logit_buf,
            &self.hc_inj_out_buf,
            &self.mixed_in_buf,
            &mut rec,
            &self.hc_state_a,
            &fhc,
            n_tok,
            0,
            use_format10_draft,
        )?;
        self.mat_scratch.clear_stage_a_cache();
        if let (Some(ref surv_buf), Some(b1)) =
            (&self.full_lm_head_surv_buf, self.lm_head.buf1_header.as_ref())
        {
            // Format-2 `BUF1_FLAG_PLANE_A_IS_S8` `lm_head` tensors are decoded via
            // `lmhead_bf16_exact_n1_core13` + `lmhead_bf16_exact_n1_kulisch_cold_core13`, matching `transformer_runner.rs`.
            let vocab = b1.orig_m;
            let slot_stride = vocab.saturating_add(16);
            let shift_binding = self
                .lm_head
                .column_shift_buf
                .as_deref()
                .map(BufferBinding::whole);
            let max_wg = self.ctx.caps.max_compute_work_group_invocations.max(64);
            let d_bytes = (d as u64) * 2;
            let vocab_bytes = (vocab as u64) * 4;
            {
                let sg = self.ctx.base_spec.subgroup_size.max(8);
                let fast_wg = sg.saturating_mul(4).clamp(64, 128).min(max_wg);
                let num_sg = (fast_wg / sg).max(1);
                let fast_pipe = self.ctx.load_pipeline(
                    "lmhead_bf16_exact_n1_core13",
                    NextGenLayoutKind::LayoutB,
                    Some(fast_wg),
                )?;
                let (act_b1_off, act_xt_off) = record_stage_a_bf16(
                    &self.ctx,
                    &mut rec,
                    &mut self.mat_scratch,
                    BufferBinding::whole(&self.mixed_in_buf),
                    shift_binding,
                    n_tok,
                    b1.orig_k,
                    false,
                    false,
                )?;
                let mut pc_p3 = MatrixPushConstants::from_headers(
                    b1,
                    self.lm_head.buf2_header.as_ref(),
                    n_tok,
                    NextGenDtype::Bf16,
                    NextGenDtype::Fp32,
                );
                pc_p3.act_b1_or_rem_u32 = act_b1_off;
                pc_p3.act_xt_u32 = act_xt_off;
                pc_p3.num_experts_or_survivors = slot_stride;
                pc_p3.flags |= PC_FLAG_IS_FUNNEL_PASS3;
                let kulisch_lease = self.mat_scratch.lease_kulisch_lane(0);
                pc_p3.flags &= !crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1;
                pc_p3.flags |=
                    kulisch_lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
                let p3_bindings = [
                    BufferBinding::whole(&self.lm_head.weight_buf1),
                    kulisch_lease.producer_binding,
                    BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.logits_buf),
                    self.ctx.dummy_binding(),
                ];
                rec.compute_barrier();
                rec.dispatch(&fast_pipe, &p3_bindings, &pc_p3, vocab.div_ceil(num_sg), 1, n_tok)?;
                rec.compute_to_indirect_barrier();
                let cold_pipe = self.ctx.load_pipeline(
                    "lmhead_bf16_exact_n1_kulisch_cold_core13",
                    NextGenLayoutKind::LayoutD,
                    Some(64u32.min(max_wg)),
                )?;
                let cold_bindings = [
                    BufferBinding::whole(&self.lm_head.weight_buf1),
                    BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.logits_buf),
                    kulisch_lease.worklist_binding,
                ];
                rec.dispatch_indirect(
                    &cold_pipe,
                    &cold_bindings,
                    &pc_p3,
                    kulisch_lease.indirect_buffer,
                    kulisch_lease.indirect_offset,
                )?;
                rec.compute_and_indirect_read_to_compute_barrier();
                let _ = (d_bytes, vocab_bytes, surv_buf);
            }
        } else {
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &self.lm_head,
                BufferBinding::whole(&self.mixed_in_buf),
                None,
                BufferBinding::whole(&self.logits_buf),
                n_tok,
                false,
                NextGenDtype::Bf16,
                NextGenDtype::Fp32,
            )?;
        }
        rec.compute_barrier();
        if run_argmax {
            let argmax_pipe = self.ctx.load_pipeline(
                "lmhead_fp32_argmax_rows_core13",
                NextGenLayoutKind::LayoutD,
                Some(256),
            )?;
            let arg_pc = crate::next_gen_runtime::abi::ArgmaxRowsPushConstants {
                vocab_size: self.config.vocab_size,
                batch_tokens: n_tok,
                flags: argmax_flags_with_bf16_input(0, false),
                out_row_stride_u32: self.config.vocab_size,
                ..Default::default()
            };
            // `lmhead_fp32_argmax_rows_core13.comp`: `token_idx = gl_WorkGroupID.x` (`chunk_idx = .y` is stage1-only).
            rec.dispatch_raw_pc(
                &argmax_pipe,
                &[
                    BufferBinding::whole(&self.logits_buf),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    self.ctx.dummy_binding(),
                    BufferBinding::whole(&self.argmax_out_buf),
                ],
                arg_pc.as_bytes(),
                n_tok,
                1,
                1,
            )?;
            rec.compute_to_transfer_barrier();
            rec.copy_buffer(
                self.argmax_out_buf.raw_buffer(),
                self.argmax_out_stage.raw_buffer(),
                0,
                0,
                (n_tok_us * 4) as u64,
            );
        }
        let head_t0 = Instant::now();
        let head_g = rec.finish()?;
        self.ctx.submit_and_wait(&head_g)?;
        let head_ms = head_t0.elapsed().as_secs_f64() * 1000.0;
        if prof_l0 {
            eprintln!("[qwen4_prof] pos={kv_pos} n={n_tok} SUMS gpu_wait={sum_gpu_ms:.2}ms cpu_moe={sum_cpu_ms:.2}ms post={sum_post_ms:.2}ms head={head_ms:.2}ms total={:.2}ms", sum_gpu_ms + sum_cpu_ms + sum_post_ms + head_ms);
        }
        dump_dev(
            &trace_dir,
            "final_mixed.bin",
            &self.mixed_in_buf,
            d as usize * 2,
        )?;
        dump_dev(
            &trace_dir,
            "final_logits_f32.bin",
            &self.logits_buf,
            self.config.vocab_size as usize * 4,
        )?;

        if !run_argmax {
            if !spec_verify {
                self.kv_len = kv_pos + n_tok;
            }
            return Ok(Vec::new());
        }

        let out_bytes = &self
            .argmax_out_stage
            .as_mapped_slice()
            .ok_or_else(|| "argmax_out_stage not mapped".to_string())?[..n_tok_us * 4];
        let preds: Vec<u32> = cast_slice::<u8, u32>(out_bytes).to_vec();
        let tok_out = preds[0];
        if std::env::var_os("BITLOCK_QWEN4_TRACE").is_some() {
            let lg_bytes = self.ctx.download_from_device(
                &self.logits_buf,
                0,
                self.config.vocab_size as usize * 4,
            )?;
            let logits: &[f32] = cast_slice(&lg_bytes);
            let mut nans = 0usize;
            let mut infs = 0usize;
            let mut min_v = f32::INFINITY;
            let mut max_v = f32::NEG_INFINITY;
            let mut top5: Vec<(usize, f32)> = Vec::new();
            for (idx, &v) in logits.iter().enumerate() {
                if v.is_nan() {
                    nans += 1;
                    continue;
                }
                if v.is_infinite() {
                    infs += 1;
                    continue;
                }
                if v < min_v {
                    min_v = v;
                }
                if v > max_v {
                    max_v = v;
                }
                if top5.len() < 5 || v > top5[4].1 {
                    top5.push((idx, v));
                    top5.sort_by(|a, b| b.1.total_cmp(&a.1));
                    top5.truncate(5);
                }
            }
            eprintln!(
                "[qwen4_trace] pos={kv_pos} argmax_gpu={tok_out} nans={nans} infs={infs} min={min_v:.4} max={max_v:.4} top5={top5:?}"
            );
            let ms = self.hybrid_moe.take_step_stats();
            self.trace_stats_accum.vram_hits += ms.vram_hits;
            self.trace_stats_accum.cpu_cold_evals += ms.cpu_cold_evals;
            self.trace_stats_accum.swaps_promoted += ms.swaps_promoted;
            self.trace_stats_accum.disk_fallback_layers += ms.disk_fallback_layers;
            self.trace_stats_accum.cold_cpu_us += ms.cold_cpu_us;
            self.trace_stats_accum.hot_wait_us += ms.hot_wait_us;
            self.trace_stats_accum.swap_us += ms.swap_us;
            let tot = ms.vram_hits + ms.cpu_cold_evals;
            let hit_pct = if tot > 0 { (ms.vram_hits * 100) / tot } else { 0 };
            eprintln!(
                "[qwen4_moe_stats] pos={kv_pos} vram_hits={} cpu_cold={} hit_pct={hit_pct}% swaps={} disk_fb_layers={} cold_cpu_ms={:.1} hot_wait_ms={:.1} swap_ms={:.1}",
                ms.vram_hits, ms.cpu_cold_evals, ms.swaps_promoted, ms.disk_fallback_layers,
                ms.cold_cpu_us as f64 / 1000.0, ms.hot_wait_us as f64 / 1000.0, ms.swap_us as f64 / 1000.0
            );
        }
        if !spec_verify {
            self.kv_len = kv_pos + n_tok;
        }
        Ok(preds)
    }
}

#[cfg(test)]
mod tests {
    use super::build_qwen4_batch_mrope_and_parents;

    #[test]
    fn batch_mrope_and_parents_linear_and_branched_tree() {
        let (mrope_lin, parents_lin) =
            build_qwen4_batch_mrope_and_parents(10, 0, 3, None).expect("linear");
        assert_eq!(mrope_lin, vec![10, 10, 10, 11, 11, 11, 12, 12, 12]);
        assert_eq!(parents_lin, vec![-1, 0, 1]);

        // Branched tree: root 0 -> child 1 (depth 1) -> child 2 (depth 2), and sibling 3 under root 0 (depth 1).
        let depths = [0i32, 1, 2, 1];
        let parents = [-1i32, 0, 1, 0];
        let (mrope_tree, parents_tree) =
            build_qwen4_batch_mrope_and_parents(10, 2, 4, Some((&depths, &parents))).expect("tree");
        assert_eq!(
            mrope_tree,
            vec![12, 12, 12, 13, 13, 13, 14, 14, 14, 13, 13, 13]
        );
        assert_eq!(parents_tree, vec![-1, 0, 1, 0]);

        // Short topology slice returns Err instead of panicking.
        assert!(build_qwen4_batch_mrope_and_parents(0, 0, 4, Some((&depths[..2], &parents))).is_err());
    }
}
