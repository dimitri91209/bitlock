// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Hyper-Connection block recorder, speculative GDN/PLE prefix commit & burst
//! snapshot/restore helpers, and exact CPU MoE fallback delegate
//! (`engine/src/next_gen_runtime/qwen4_layer_dispatch/spec_and_hc.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch::{forward_pass, generation_loop}`,
//! `crate::next_gen_runtime::model_families::qwen4_mtp`.
//! Calls: `crate::next_gen_runtime::{backbone_ops, dispatch_matrix, model_families, qwen4_gdn_hc_ple_ops, vulkan_context}`.

use super::{Qwen4HcWeights, Qwen4LayerAttnWeights, Qwen4RuntimeState};
use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::backbone_ops::{backbone_dtype_code, record_elem_silu_typed};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, MatrixDispatchScratch,
};
use crate::next_gen_runtime::model_families::qwen4_loader::eval_routed_nvfp4_experts_cpu_fallback_impl;
use crate::next_gen_runtime::qwen4_config::Qwen4ExpConfig;
use crate::next_gen_runtime::qwen4_gdn_hc_ple_ops::{
    qwen4_gdn_next_conv_ping_pong, record_ple_state_ring_commit, record_qwen4_gdn_fused_decode,
    record_qwen4_hc_mix, record_qwen4_hc_premix, Qwen4GdnDecodePush, Qwen4HcMixPush,
    Qwen4HcPremixPush, QWEN4_GDN_HEAD_DIM, QWEN4_PLE_RING_ROWS,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

impl Qwen4RuntimeState {
    /// Record one Hyper-Connection premix + down + silu + up + (optional inject) + mix block.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn record_hc_block_static(
        ctx: &NextGenVulkanContext,
        config: &Qwen4ExpConfig,
        mat_scratch: &mut MatrixDispatchScratch,
        hn_buf: &VulkanDeviceBuffer,
        hc_down_buf: &VulkanDeviceBuffer,
        hc_up_buf: &VulkanDeviceBuffer,
        hc_inj_logit_buf: &VulkanDeviceBuffer,
        hc_inj_out_buf: &VulkanDeviceBuffer,
        mixed_in_buf: &VulkanDeviceBuffer,
        rec: &mut NextGenCommandRecorder<'_>,
        hc_in: &VulkanDeviceBuffer,
        hc_w: &Qwen4HcWeights,
        num_tokens: u32,
        kv_pos: u32,
        is_mode_a_draft: bool,
    ) -> Result<(), String> {
        let d = config.hidden_size;
        let hc = config.hc_count;
        let bb = backbone_dtype_code(NextGenDtype::Bf16);
        record_qwen4_hc_premix(
            ctx,
            rec,
            BufferBinding::whole(hc_in),
            BufferBinding::whole(&hc_w.hc_norm),
            BufferBinding::whole(hn_buf),
            Qwen4HcPremixPush {
                num_tokens,
                hidden_dim: d,
                hc_count: hc,
                inv_hidden_dim_bits: (1.0f32 / d as f32).to_bits(),
                eps_bits: config.rms_norm_eps_f32_bits,
                token_offset: 0,
                state_base_u32: 0,
                out_base_u32: 0,
            },
        )?;
        mat_scratch.clear_stage_a_cache();
        let inj_in_binding = if let Some(ref inj_w) = hc_w.inject {
            record_linear_with_dtype_siblings(
                ctx,
                rec,
                mat_scratch,
                &[
                    (&hc_w.down, None, BufferBinding::whole(hc_down_buf)),
                    (inj_w, None, BufferBinding::whole(hc_inj_logit_buf)),
                ],
                BufferBinding::whole(hn_buf),
                num_tokens,
                is_mode_a_draft,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            BufferBinding::whole(hc_inj_logit_buf)
        } else {
            record_linear_with_dtype(
                ctx,
                rec,
                mat_scratch,
                &hc_w.down,
                BufferBinding::whole(hn_buf),
                None,
                BufferBinding::whole(hc_down_buf),
                num_tokens,
                is_mode_a_draft,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            ctx.dummy_binding()
        };
        rec.compute_barrier();
        record_elem_silu_typed(
            ctx,
            rec,
            BufferBinding::whole(hc_down_buf),
            BufferBinding::whole(hc_down_buf),
            num_tokens,
            config.hc_lowrank,
            bb,
        )?;
        rec.compute_barrier();
        mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            mat_scratch,
            &hc_w.up,
            BufferBinding::whole(hc_down_buf),
            None,
            BufferBinding::whole(hc_up_buf),
            num_tokens,
            is_mode_a_draft,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )?;
        rec.compute_barrier();
        record_qwen4_hc_mix(
            ctx,
            rec,
            BufferBinding::whole(hn_buf),
            BufferBinding::whole(hc_up_buf),
            inj_in_binding,
            BufferBinding::whole(mixed_in_buf),
            BufferBinding::whole(hc_inj_out_buf),
            Qwen4HcMixPush {
                num_tokens,
                hidden_dim: d,
                hc_count: hc,
                token_offset: kv_pos,
                hn_base_u32: 0,
                out_base_u32: 0,
                inj_base_u32: 0,
                reserved_pad: 0,
            },
        )?;
        Ok(())
    }

    /// Commit pre-snapshotted GDN `state_s` + `conv_buf` and PLE ring strictly to `n_accept`
    /// accepted tokens (`0` drift rollback shared by `decode_verify_and_commit_greedy` and
    /// `Qwen4SpecBackbone` greedy verify).
    pub(super) fn commit_gdn_ple_prefix(&mut self, kv_pos: u32, n_accept: u32) -> Result<(), String> {
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let mut rec = self.ctx.begin_recording(true)?;
        let mut gdn_idx = 0usize;
        for layer_idx in 0..self.layers.len() {
            if let Qwen4LayerAttnWeights::Gdn(gw) = &self.layers[layer_idx].attn {
                let gs = &self.gdn_states[gdn_idx];
                let snap = &self.gdn_state_snapshots[gdn_idx];
                let proj_snap = &self.gdn_proj_snapshots[gdn_idx];
                rec.copy_buffer(
                    snap.raw_buffer(),
                    gs.state_s.raw_buffer(),
                    0,
                    0,
                    gs.state_s.byte_len as u64,
                );
                rec.transfer_to_compute_barrier();
                let in_p = gs.conv_parity & 1;
                let out_p = qwen4_gdn_next_conv_ping_pong(in_p, n_accept);
                record_qwen4_gdn_fused_decode(
                    &self.ctx,
                    &mut rec,
                    BufferBinding::whole(proj_snap),
                    BufferBinding::whole(&gw.conv1d_w),
                    BufferBinding::whole(&gs.conv_buf[in_p]),
                    BufferBinding::whole(&gs.conv_buf[out_p]),
                    BufferBinding::whole(&gw.decay_params_packed),
                    BufferBinding::whole(&gs.state_s),
                    BufferBinding::whole(&self.gdn_parent_idx_buf),
                    BufferBinding::whole(&self.gdn_raw_o_buf),
                    Qwen4GdnDecodePush {
                        num_tokens: n_accept,
                        n_adv: n_accept,
                        token_offset: 0,
                        in_base_u32: 0,
                        out_base_u32: 0,
                        rms_eps_bits: self.config.rms_norm_eps_f32_bits,
                        inv_sqrt_d_bits: (1.0f32 / (QWEN4_GDN_HEAD_DIM as f32).sqrt()).to_bits(),
                        reserved_pad: 0,
                    },
                )?;
                self.gdn_states[gdn_idx].conv_parity = out_p;
                gdn_idx += 1;
            }
        }
        if self.ple_weights.is_some() {
            record_ple_state_ring_commit(
                &self.ctx,
                &mut rec,
                BufferBinding::whole(&self.ple_gvn_snapshot),
                BufferBinding::whole(&self.ple_ring_buf),
                BufferBinding::whole(&self.ple_ring_meta_buf),
                n_accept,
                hc * d,
                QWEN4_PLE_RING_ROWS,
                self.ple_ring_head,
                true,
                0,
                0,
            )?;
            self.ple_ring_head = (self.ple_ring_head + n_accept) % QWEN4_PLE_RING_ROWS;
        }
        let commit_g = rec.finish()?;
        self.ctx.submit_and_wait(&commit_g)?;
        self.kv_len = kv_pos + n_accept;
        Ok(())
    }

    /// Snapshot GDN recurrent/conv states and PLE ring once before a Format-10 Mode-A Draft burst.
    pub(super) fn snapshot_burst_state(&self) -> Result<(Vec<usize>, u32), String> {
        let mut rec = self.ctx.begin_recording(true)?;
        let mut saved_parities = Vec::with_capacity(self.gdn_states.len());
        for ((gs, s_snap), c_snap) in self
            .gdn_states
            .iter()
            .zip(self.gdn_state_snapshots.iter())
            .zip(self.gdn_conv_snapshots.iter())
        {
            let in_p = gs.conv_parity & 1;
            saved_parities.push(in_p);
            rec.copy_buffer(
                gs.state_s.raw_buffer(),
                s_snap.raw_buffer(),
                0,
                0,
                gs.state_s.byte_len as u64,
            );
            rec.copy_buffer(
                gs.conv_buf[in_p].raw_buffer(),
                c_snap.raw_buffer(),
                0,
                0,
                gs.conv_buf[in_p].byte_len as u64,
            );
        }
        rec.copy_buffer(
            self.ple_ring_buf.raw_buffer(),
            self.ple_ring_snapshot.raw_buffer(),
            0,
            0,
            self.ple_ring_buf.byte_len as u64,
        );
        let g = rec.finish()?;
        self.ctx.submit_and_wait(&g)?;
        Ok((saved_parities, self.ple_ring_head))
    }

    /// Restore pre-burst GDN recurrent/conv states and PLE ring immediately before exact Verify.
    pub(super) fn restore_burst_state(
        &mut self,
        saved_parities: &[usize],
        saved_ple_head: u32,
    ) -> Result<(), String> {
        let mut rec = self.ctx.begin_recording(true)?;
        for (((gs, s_snap), c_snap), &in_p) in self
            .gdn_states
            .iter_mut()
            .zip(self.gdn_state_snapshots.iter())
            .zip(self.gdn_conv_snapshots.iter())
            .zip(saved_parities.iter())
        {
            let p = in_p & 1;
            gs.conv_parity = p;
            rec.copy_buffer(
                s_snap.raw_buffer(),
                gs.state_s.raw_buffer(),
                0,
                0,
                gs.state_s.byte_len as u64,
            );
            rec.copy_buffer(
                c_snap.raw_buffer(),
                gs.conv_buf[p].raw_buffer(),
                0,
                0,
                gs.conv_buf[p].byte_len as u64,
            );
        }
        rec.copy_buffer(
            self.ple_ring_snapshot.raw_buffer(),
            self.ple_ring_buf.raw_buffer(),
            0,
            0,
            self.ple_ring_buf.byte_len as u64,
        );
        self.ple_ring_head = saved_ple_head;
        let g = rec.finish()?;
        self.ctx.submit_and_wait(&g)?;
        Ok(())
    }

    /// Exact pure-integer CPU fallback delegated to `model_families::qwen4_loader`.
    pub(super) fn eval_routed_nvfp4_experts_cpu_fallback(
        &self,
        layer_idx: usize,
        ids: &[i32],
        vals: &[f32],
        act_bf16: &[u16],
    ) -> Result<Vec<u16>, String> {
        eval_routed_nvfp4_experts_cpu_fallback_impl(&self.expert_locs, &self.config, layer_idx, ids, vals, act_bf16)
    }
}
