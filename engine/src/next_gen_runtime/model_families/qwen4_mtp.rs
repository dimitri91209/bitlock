// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Qwen4 `1`-layer Multi-Token Prediction (`mtp.layers.0`) drafter state and forward
//! execution (`engine/src/next_gen_runtime/model_families/qwen4_mtp.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch`.
//! Calls: `crate::next_gen_runtime::{backbone_ops, dispatch_matrix, embed_and_lm_head,
//!        qwen4_gdn_hc_ple_ops, qwen4_qsa_ops, subtractive_seven_octave, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind, NEXTGEN_TENSOR_ALIGN_BYTES,
    PC_FLAG_IS_FUNNEL_PASS3,
};
use crate::next_gen_runtime::attention::qwen4_qsa_gdn::QSA_RAW_K_RING_SLOTS;
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_elem_residual_add, record_moe_topk_router_f32_ext,
    record_mul_sigmoid_gate_typed, record_swiglu_mul_typed, MoeRouterExtParams,
    MoeRouterScoringMode,
};
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, record_stage_a_bf16,
};
use crate::next_gen_runtime::embed_and_lm_head::record_embed_gather_bf16;
use crate::next_gen_runtime::model_families::qwen4_loader::{
    Qwen4HcWeights, Qwen4LayerMlpWeights, Qwen4QsaWeights,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::moe_combine_exact::combine_moe_bf16_sticky_i64;
use crate::next_gen_runtime::qwen4_config::Qwen4ExpConfig;
use crate::next_gen_runtime::qwen4_gdn_hc_ple_ops::{
    record_hc_residual_add, record_qwen4_hc_premix, Qwen4HcPremixPush,
};
use crate::next_gen_runtime::qwen4_layer_dispatch::Qwen4RuntimeState;
use crate::next_gen_runtime::qwen4_qsa_ops::{
    argmax_flags_with_bf16_input, record_qsa_prep_and_kv_write_nvfp4,
    record_qsa_swa_sink_decode_mtp, QsaMtpSwaPush, QsaPrepAndKvWritePush, QSA_NUM_KV_HEADS,
    QSA_PREP_FLAG_MTP_SLAB, QSA_PREP_FLAG_USE_MROPE,
};
use crate::next_gen_runtime::qwen4_spec_decode::{
    MTP_QSA_RING_SLOTS, MTP_QSA_SINK_TOKENS, MTP_QSA_SLAB_SLOTS, MTP_QSA_WINDOW_TOKENS,
};
use crate::next_gen_runtime::subtractive_seven_octave::record_subtractive_seven_octave_moe_3d_draft;
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};
use bytemuck::cast_slice;
use std::sync::Arc;

const QSA_IDX_DIM: u32 = 128;

/// All resident weights & fixed `8,256`-slot SWA+sink KV state for `1`-layer `mtp.layers.0`
/// (`dealignai--` `FormatId 10` fused `BF16` 3D experts resident 100% in VRAM).
pub struct Qwen4MtpState {
    pub pre_fc_norm_hidden: Arc<VulkanDeviceBuffer>,
    pub pre_fc_norm_embedding: Arc<VulkanDeviceBuffer>,
    pub fc_hidden: Arc<LoadedNextGenWeight>,
    pub fc_embedding: Arc<LoadedNextGenWeight>,
    pub attn_hc: Qwen4HcWeights,
    pub qsa: Qwen4QsaWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub mlp: Qwen4LayerMlpWeights,
    pub experts_gate_up: Arc<LoadedNextGenWeight>,
    pub experts_down: Arc<LoadedNextGenWeight>,
    pub final_hc: Qwen4HcWeights,
    pub kv_k_codes: VulkanDeviceBuffer,
    pub kv_k_sb: VulkanDeviceBuffer,
    pub kv_k_s2: VulkanDeviceBuffer,
    pub kv_v_codes: VulkanDeviceBuffer,
    pub kv_v_sb: VulkanDeviceBuffer,
    pub kv_v_s2: VulkanDeviceBuffer,
    pub raw_k_cache: VulkanDeviceBuffer,
    pub hidden_buf: VulkanDeviceBuffer,
    pub hc_b_buf: VulkanDeviceBuffer,
    pub emb_buf: VulkanDeviceBuffer,
    pub emb_norm_buf: VulkanDeviceBuffer,
    pub e2_buf: VulkanDeviceBuffer,
    pub h2_buf: VulkanDeviceBuffer,
    pub exp_gu_buf: VulkanDeviceBuffer,
    pub exp_gate_buf: VulkanDeviceBuffer,
    pub exp_up_buf: VulkanDeviceBuffer,
    pub exp_act_buf: VulkanDeviceBuffer,
    pub exp_out_buf: VulkanDeviceBuffer,
    pub exp_aux_gu_buf: VulkanDeviceBuffer,
    pub exp_aux_down_buf: VulkanDeviceBuffer,
    pub exp_aux_gu_stage: VulkanDeviceBuffer,
    pub exp_aux_down_stage: VulkanDeviceBuffer,
    pub exp_out_stage: VulkanDeviceBuffer,
}

impl Qwen4MtpState {
    pub(crate) fn try_load(
        ctx: &NextGenVulkanContext,
        arena: &NextGenModelArena,
        config: &Qwen4ExpConfig,
    ) -> Result<Option<Self>, String> {
        let p = "mtp.layers.0";
        let get_w = |k: &str| arena.weights.get(k).cloned();
        let get_b = |k: &str| arena.weights.get(k).map(|w| Arc::clone(&w.weight_buf1));
        let (
            Some(pre_fc_norm_hidden),
            Some(pre_fc_norm_embedding),
            Some(fc_hidden),
            Some(fc_embedding),
            Some(experts_gate_up),
            Some(experts_down),
        ) = (
            get_b("mtp.pre_fc_norm_hidden.weight"),
            get_b("mtp.pre_fc_norm_embedding.weight"),
            get_w("mtp.fc_hidden.weight"),
            get_w("mtp.fc_embedding.weight"),
            get_w(&format!("{p}.mlp.experts.gate_up_proj")),
            get_w(&format!("{p}.mlp.experts.down_proj")),
        )
        else {
            return Ok(None);
        };
        if experts_gate_up.format_id != FormatId::Bf16SubtractiveSevenOctave
            || experts_down.format_id != FormatId::Bf16SubtractiveSevenOctave
        {
            return Ok(None);
        }
        let Some(attn_hc_norm) = get_b(&format!("{p}.attn_hyper_connection.hc_norm.weight")) else { return Ok(None); };
        let Some(attn_hc_down) = get_w(&format!("{p}.attn_hyper_connection.input_mix_weight_down.weight")) else { return Ok(None); };
        let Some(attn_hc_up) = get_w(&format!("{p}.attn_hyper_connection.input_mix_weight_up.weight")) else { return Ok(None); };
        let Some(attn_hc_inj) = get_w(&format!("{p}.attn_hyper_connection.block_inject_weight.weight")) else { return Ok(None); };
        let Some(mlp_hc_norm) = get_b(&format!("{p}.mlp_hyper_connection.hc_norm.weight")) else { return Ok(None); };
        let Some(mlp_hc_down) = get_w(&format!("{p}.mlp_hyper_connection.input_mix_weight_down.weight")) else { return Ok(None); };
        let Some(mlp_hc_up) = get_w(&format!("{p}.mlp_hyper_connection.input_mix_weight_up.weight")) else { return Ok(None); };
        let Some(mlp_hc_inj) = get_w(&format!("{p}.mlp_hyper_connection.block_inject_weight.weight")) else { return Ok(None); };
        let Some(fhc_norm) = get_b("mtp.hyper_connection_mixer.hc_norm.weight") else { return Ok(None); };
        let Some(fhc_down) = get_w("mtp.hyper_connection_mixer.input_mix_weight_down.weight") else { return Ok(None); };
        let Some(fhc_up) = get_w("mtp.hyper_connection_mixer.input_mix_weight_up.weight") else { return Ok(None); };
        let Some(q_proj) = get_w(&format!("{p}.self_attn.q_proj.weight")) else { return Ok(None); };
        let Some(k_proj) = get_w(&format!("{p}.self_attn.k_proj.weight")) else { return Ok(None); };
        let Some(v_proj) = get_w(&format!("{p}.self_attn.v_proj.weight")) else { return Ok(None); };
        let Some(o_proj) = get_w(&format!("{p}.self_attn.o_proj.weight")) else { return Ok(None); };
        let Some(index_qk_proj) = get_w(&format!("{p}.self_attn.indexer.index_qk_proj.weight")) else { return Ok(None); };
        let Some(q_norm) = get_b(&format!("{p}.self_attn.q_norm.weight")) else { return Ok(None); };
        let Some(k_norm) = get_b(&format!("{p}.self_attn.k_norm.weight")) else { return Ok(None); };
        let Some(idx_q_norm) = get_b(&format!("{p}.self_attn.indexer.q_layernorm.weight")) else { return Ok(None); };
        let Some(idx_k_norm) = get_b(&format!("{p}.self_attn.indexer.k_layernorm.weight")) else { return Ok(None); };
        let Some(mlp_gate) = get_w(&format!("{p}.mlp.gate.weight")) else { return Ok(None); };
        let Some(sh_down) = get_w(&format!("{p}.mlp.shared_expert.down_proj.weight")) else { return Ok(None); };
        let Some(sh_gate_w) = get_w(&format!("{p}.mlp.shared_expert_gate.weight")) else { return Ok(None); };
        let (shared_gate_up_stacked, shared_gate_proj, shared_up_proj) =
            if let Some(stacked) = get_w(&format!("{p}.mlp.shared_expert.gate_up_stacked.weight")) {
                (Some(stacked), None, None)
            } else {
                let (Some(sg), Some(su)) = (
                    get_w(&format!("{p}.mlp.shared_expert.gate_proj.weight")),
                    get_w(&format!("{p}.mlp.shared_expert.up_proj.weight")),
                ) else {
                    return Ok(None);
                };
                (None, Some(sg), Some(su))
            };

        let d = config.hidden_size as usize;
        let hc = config.hc_count as usize;
        let k_tok = config.num_experts_per_tok as usize;
        let inter = config.shared_expert_intermediate_size as usize;
        let align_sz = |n: usize| n.max(NEXTGEN_TENSOR_ALIGN_BYTES);
        let head_slots = (MTP_QSA_SLAB_SLOTS as usize) * (QSA_NUM_KV_HEADS as usize);
        let codes_bytes = align_sz(head_slots * 128);
        let sb_bytes = align_sz(head_slots * 16);
        let s2_bytes = align_sz(head_slots * 4);
        let raw_k_bytes = align_sz(QSA_RAW_K_RING_SLOTS as usize * QSA_IDX_DIM as usize * 2);

        Ok(Some(Self {
            pre_fc_norm_hidden,
            pre_fc_norm_embedding,
            fc_hidden,
            fc_embedding,
            attn_hc: Qwen4HcWeights {
                hc_norm: attn_hc_norm,
                down: attn_hc_down,
                up: attn_hc_up,
                inject: Some(attn_hc_inj),
            },
            qsa: Qwen4QsaWeights {
                q_proj,
                k_proj,
                v_proj,
                o_proj,
                index_qk_proj,
                q_norm,
                k_norm,
                idx_q_norm,
                idx_k_norm,
            },
            mlp_hc: Qwen4HcWeights {
                hc_norm: mlp_hc_norm,
                down: mlp_hc_down,
                up: mlp_hc_up,
                inject: Some(mlp_hc_inj),
            },
            mlp: Qwen4LayerMlpWeights {
                gate: mlp_gate,
                shared_gate_up_stacked,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj: sh_down,
                shared_expert_gate_w: sh_gate_w,
            },
            experts_gate_up,
            experts_down,
            final_hc: Qwen4HcWeights {
                hc_norm: fhc_norm,
                down: fhc_down,
                up: fhc_up,
                inject: None,
            },
            kv_k_codes: ctx.allocator.alloc_device_buffer(codes_bytes)?,
            kv_k_sb: ctx.allocator.alloc_device_buffer(sb_bytes)?,
            kv_k_s2: ctx.allocator.alloc_device_buffer(s2_bytes)?,
            kv_v_codes: ctx.allocator.alloc_device_buffer(codes_bytes)?,
            kv_v_sb: ctx.allocator.alloc_device_buffer(sb_bytes)?,
            kv_v_s2: ctx.allocator.alloc_device_buffer(s2_bytes)?,
            raw_k_cache: ctx.allocator.alloc_device_buffer(raw_k_bytes)?,
            hidden_buf: ctx.allocator.alloc_device_buffer(align_sz(hc * d * 2))?,
            hc_b_buf: ctx.allocator.alloc_device_buffer(align_sz(hc * d * 2))?,
            emb_buf: ctx.allocator.alloc_device_buffer(align_sz(d * 2))?,
            emb_norm_buf: ctx.allocator.alloc_device_buffer(align_sz(d * 2))?,
            e2_buf: ctx.allocator.alloc_device_buffer(align_sz(d * 2))?,
            h2_buf: ctx.allocator.alloc_device_buffer(align_sz(hc * d * 2))?,
            exp_gu_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * inter * 4))?,
            exp_gate_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * inter * 2))?,
            exp_up_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * inter * 2))?,
            exp_act_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * inter * 2))?,
            exp_out_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * d * 2))?,
            exp_aux_gu_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * 8))?,
            exp_aux_down_buf: ctx.allocator.alloc_device_buffer(align_sz(k_tok * 8))?,
            exp_aux_gu_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(k_tok * 8))?,
            exp_aux_down_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(k_tok * 8))?,
            exp_out_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(k_tok * d * 2))?,
        }))
    }
}


impl Qwen4RuntimeState {
    /// Execute one `1`-layer `mtp.layers.0` draft step (`FormatId 10` Mode-A Draft, fixed
    /// `8,256`-slot SWA+sink slab, `100%` VRAM-resident experts) reading `mtp.hidden_buf`
    /// and updating `mtp.hidden_buf` in-place for optional `K = 2, 3` chaining.
    pub(crate) fn run_mtp_draft_step(&mut self, token_id: u32, step_pos: u32) -> Result<u32, String> {
        let Some(ref mut mtp) = self.mtp_state else {
            return Err("run_mtp_draft_step called without loaded mtp_state".to_string());
        };
        let d = self.config.hidden_size;
        let hc = self.config.hc_count;
        let bb = backbone_dtype_code(NextGenDtype::Bf16);
        let k_tok = self.config.num_experts_per_tok as usize;
        let inter = self.config.shared_expert_intermediate_size;
        let rope_pos = (step_pos as i64 + self.rope_delta).max(0) as u32;
        let mrope_words = [rope_pos, rope_pos, rope_pos];
        self.token_id_stage.write_host_bytes(cast_slice(&[token_id]))?;
        self.mrope_pos_stage.write_host_bytes(cast_slice(&mrope_words))?;

        let mut rec = self.ctx.begin_recording(true)?;
        self.mat_scratch.reset_kulisch_lanes_for_graph(&mut rec, false);
        rec.copy_buffer(self.token_id_stage.raw_buffer(), self.token_id_buf.raw_buffer(), 0, 0, 4);
        rec.copy_buffer(self.mrope_pos_stage.raw_buffer(), self.mrope_pos_buf.raw_buffer(), 0, 0, 12);
        rec.transfer_to_compute_barrier();

        // 1. Pre-FC RMSNorm `(1+w)` on 4-stream hidden & 1-stream embedding + `fc_hidden`/`fc_embedding`.
        record_qwen4_hc_premix(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&mtp.hidden_buf),
            BufferBinding::whole(&mtp.pre_fc_norm_hidden),
            BufferBinding::whole(&self.hn_buf),
            Qwen4HcPremixPush {
                num_tokens: 1,
                hidden_dim: d,
                hc_count: hc,
                inv_hidden_dim_bits: (1.0f32 / d as f32).to_bits(),
                eps_bits: self.config.rms_norm_eps_f32_bits,
                token_offset: 0,
                state_base_u32: 0,
                out_base_u32: 0,
            },
        )?;
        record_embed_gather_bf16(
            &self.ctx,
            &mut rec,
            &self.embed_tokens,
            BufferBinding::whole(&self.token_id_buf),
            0,
            BufferBinding::whole(&mtp.emb_buf),
            1,
        )?;
        rec.compute_barrier();
        record_qwen4_hc_premix(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&mtp.emb_buf),
            BufferBinding::whole(&mtp.pre_fc_norm_embedding),
            BufferBinding::whole(&mtp.emb_norm_buf),
            Qwen4HcPremixPush {
                num_tokens: 1,
                hidden_dim: d,
                hc_count: 1,
                inv_hidden_dim_bits: (1.0f32 / d as f32).to_bits(),
                eps_bits: self.config.rms_norm_eps_f32_bits,
                token_offset: 0,
                state_base_u32: 0,
                out_base_u32: 0,
            },
        )?;
        self.mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &mtp.fc_embedding,
            BufferBinding::whole(&mtp.emb_norm_buf),
            None,
            BufferBinding::whole(&mtp.e2_buf),
            1,
            true,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )?;
        let d_bytes = (d as u64) * 2;
        for s in 0..(hc as u64) {
            self.mat_scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &mtp.fc_hidden,
                BufferBinding::slice(&self.hn_buf, s * d_bytes, d_bytes),
                None,
                BufferBinding::slice(&mtp.h2_buf, s * d_bytes, d_bytes),
                1,
                true,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
        }
        rec.compute_barrier();
        for s in 0..(hc as u64) {
            record_elem_residual_add(
                &self.ctx,
                &mut rec,
                BufferBinding::slice(&mtp.h2_buf, s * d_bytes, d_bytes),
                BufferBinding::whole(&mtp.e2_buf),
                None,
                BufferBinding::slice(&mtp.hidden_buf, s * d_bytes, d_bytes),
                d,
                bb,
            )?;
        }
        rec.compute_barrier();

        // 2. Attention Hyper-Connection + QSA SWA+sink (fixed 8,256-slot slab, Mode-A Draft).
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
            &mtp.hidden_buf,
            &mtp.attn_hc,
            1,
            0,
            true,
        )?;
        let q_b = (12_288 * 2) as u64;
        let k_b = (512 * 2) as u64;
        let v_b = (512 * 2) as u64;
        let idx_b = (640 * 2) as u64;
        self.mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype_siblings(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &[
                (&mtp.qsa.q_proj, None, BufferBinding::slice(&self.qsa_proj_buf, 0, q_b)),
                (&mtp.qsa.k_proj, None, BufferBinding::slice(&self.qsa_proj_buf, q_b, k_b)),
                (&mtp.qsa.v_proj, None, BufferBinding::slice(&self.qsa_proj_buf, q_b + k_b, v_b)),
                (&mtp.qsa.index_qk_proj, None, BufferBinding::slice(&self.qsa_proj_buf, q_b + k_b + v_b, idx_b)),
            ],
            BufferBinding::whole(&self.mixed_in_buf),
            1,
            true,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )?;
        rec.compute_barrier();
        let prep_bindings = [
            BufferBinding::whole(&self.qsa_proj_buf),
            BufferBinding::whole(&mtp.qsa.q_norm),
            BufferBinding::whole(&mtp.qsa.k_norm),
            BufferBinding::whole(&mtp.qsa.idx_q_norm),
            BufferBinding::whole(&self.cos_sin_buf),
            BufferBinding::whole(&self.mrope_pos_buf),
            BufferBinding::whole(&self.qsa_qg_buf),
            BufferBinding::whole(&self.qsa_q_buf),
            BufferBinding::whole(&self.qsa_idx_q_buf),
            BufferBinding::whole(&self.qsa_idx_k_buf),
            BufferBinding::whole(&mtp.raw_k_cache),
            BufferBinding::whole(&mtp.kv_k_codes),
            BufferBinding::whole(&mtp.kv_k_sb),
            BufferBinding::whole(&mtp.kv_k_s2),
            BufferBinding::whole(&mtp.kv_v_codes),
            BufferBinding::whole(&mtp.kv_v_sb),
            BufferBinding::whole(&mtp.kv_v_s2),
        ];
        record_qsa_prep_and_kv_write_nvfp4(
            &self.ctx,
            &mut rec,
            &prep_bindings,
            QsaPrepAndKvWritePush {
                pos0: step_pos,
                num_tokens: 1,
                vram_prefix: MTP_QSA_SLAB_SLOTS,
                ring_mask: MTP_QSA_RING_SLOTS - 1,
                ring_guard: 0,
                raw_k_mask: QSA_RAW_K_RING_SLOTS - 1,
                eps_bits: self.config.rms_norm_eps_f32_bits,
                flags: QSA_PREP_FLAG_USE_MROPE | QSA_PREP_FLAG_MTP_SLAB,
            },
        )?;
        let swa_bindings = [
            BufferBinding::whole(&self.qsa_q_buf),
            BufferBinding::whole(&self.qsa_qg_buf),
            BufferBinding::whole(&mtp.kv_k_codes),
            BufferBinding::whole(&mtp.kv_k_sb),
            BufferBinding::whole(&mtp.kv_k_s2),
            BufferBinding::whole(&mtp.kv_v_codes),
            BufferBinding::whole(&mtp.kv_v_sb),
            BufferBinding::whole(&mtp.kv_v_s2),
            BufferBinding::whole(&self.qsa_attn_out_buf),
        ];
        record_qsa_swa_sink_decode_mtp(
            &self.ctx,
            &mut rec,
            &swa_bindings,
            QsaMtpSwaPush {
                pos: step_pos,
                sink_tokens: MTP_QSA_SINK_TOKENS,
                window_tokens: MTP_QSA_WINDOW_TOKENS,
                flags: 0,
            },
        )?;
        self.mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &mtp.qsa.o_proj,
            BufferBinding::whole(&self.qsa_attn_out_buf),
            None,
            BufferBinding::whole(&self.block_out_buf),
            1,
            true,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )?;
        rec.compute_barrier();
        record_hc_residual_add(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&mtp.hidden_buf),
            BufferBinding::whole(&self.block_out_buf),
            BufferBinding::whole(&self.hc_inj_out_buf),
            BufferBinding::whole(&mtp.hc_b_buf),
            1,
            d,
            hc,
            0,
            0,
            0,
            0,
            0,
        )?;
        rec.compute_barrier();

        // 3. MLP Hyper-Connection + router.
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
            &mtp.hc_b_buf,
            &mtp.mlp_hc,
            1,
            0,
            true,
        )?;
        self.mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &mtp.mlp.gate,
            BufferBinding::whole(&self.mixed_in_buf),
            None,
            BufferBinding::whole(&self.moe_router_logits_buf),
            1,
            true,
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
            1,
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
        rec.compute_to_transfer_barrier();
        let ids_len = k_tok * 4;
        rec.copy_buffer(self.moe_topk_ids_buf.raw_buffer(), self.moe_topk_ids_stage.raw_buffer(), 0, 0, ids_len as u64);
        rec.copy_buffer(self.moe_topk_vals_buf.raw_buffer(), self.moe_topk_vals_stage.raw_buffer(), 0, 0, ids_len as u64);
        let r_g = rec.finish()?;
        self.ctx.submit_and_wait(&r_g)?;

        let ids_sl: &[i32] = cast_slice(&self.moe_topk_ids_stage.as_mapped_slice().ok_or("ids stage")?[..ids_len]);
        let vals_sl: &[f32] = cast_slice(&self.moe_topk_vals_stage.as_mapped_slice().ok_or("vals stage")?[..ids_len]);
        let mut aux_gu = Vec::with_capacity(k_tok * 2);
        let mut aux_down = Vec::with_capacity(k_tok * 2);
        let mut weights_bits = Vec::with_capacity(k_tok);
        for (slot, (&eid, &wv)) in ids_sl.iter().zip(vals_sl.iter()).enumerate() {
            aux_gu.push(0u32);
            aux_gu.push(eid.max(0) as u32);
            aux_down.push(slot as u32);
            aux_down.push(eid.max(0) as u32);
            weights_bits.push(wv.to_bits());
        }
        mtp.exp_aux_gu_stage.write_host_bytes(cast_slice(&aux_gu))?;
        mtp.exp_aux_down_stage.write_host_bytes(cast_slice(&aux_down))?;

        // 4. Resident VRAM FormatId 10 3D experts + shared expert (all Mode-A Draft).
        rec = self.ctx.begin_recording(true)?;
        rec.copy_buffer(mtp.exp_aux_gu_stage.raw_buffer(), mtp.exp_aux_gu_buf.raw_buffer(), 0, 0, ids_len as u64 * 2);
        rec.copy_buffer(mtp.exp_aux_down_stage.raw_buffer(), mtp.exp_aux_down_buf.raw_buffer(), 0, 0, ids_len as u64 * 2);
        rec.transfer_to_compute_barrier();
        self.mat_scratch.clear_stage_a_cache();
        record_subtractive_seven_octave_moe_3d_draft(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &mtp.experts_gate_up,
            BufferBinding::whole(&self.mixed_in_buf),
            BufferBinding::whole(&mtp.exp_aux_gu_buf),
            0,
            BufferBinding::whole(&mtp.exp_gu_buf),
            1,
            k_tok as u32,
            NextGenDtype::Bf16,
            false,
        )?;
        let inter_bytes = (inter as u64) * 2;
        rec.compute_to_transfer_barrier();
        for s in 0..(k_tok as u64) {
            rec.copy_buffer(mtp.exp_gu_buf.raw_buffer(), mtp.exp_gate_buf.raw_buffer(), s * inter_bytes * 2, s * inter_bytes, inter_bytes);
            rec.copy_buffer(mtp.exp_gu_buf.raw_buffer(), mtp.exp_up_buf.raw_buffer(), s * inter_bytes * 2 + inter_bytes, s * inter_bytes, inter_bytes);
        }
        rec.transfer_to_compute_barrier();
        record_swiglu_mul_typed(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&mtp.exp_gate_buf),
            BufferBinding::whole(&mtp.exp_up_buf),
            BufferBinding::whole(&mtp.exp_act_buf),
            k_tok as u32,
            inter,
            bb,
        )?;
        rec.compute_barrier();
        self.mat_scratch.clear_stage_a_cache();
        record_subtractive_seven_octave_moe_3d_draft(
            &self.ctx,
            &mut rec,
            &mut self.mat_scratch,
            &mtp.experts_down,
            BufferBinding::whole(&mtp.exp_act_buf),
            BufferBinding::whole(&mtp.exp_aux_down_buf),
            0,
            BufferBinding::whole(&mtp.exp_out_buf),
            k_tok as u32,
            k_tok as u32,
            NextGenDtype::Bf16,
            false,
        )?;
        // Shared expert runs in same CB before sync.
        self.mat_scratch.clear_stage_a_cache();
        let (sg_bind, su_bind) = if let Some(ref stacked_gu) = mtp.mlp.shared_gate_up_stacked {
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                stacked_gu,
                BufferBinding::whole(&self.mixed_in_buf),
                None,
                BufferBinding::whole(&self.moe_shared_gate_up_buf),
                1,
                true,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &mtp.mlp.shared_expert_gate_w,
                BufferBinding::whole(&self.mixed_in_buf),
                None,
                BufferBinding::whole(&self.moe_shared_scalar_buf),
                1,
                true,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            (
                BufferBinding::slice(&self.moe_shared_gate_up_buf, 0, inter_bytes),
                BufferBinding::slice(&self.moe_shared_gate_up_buf, inter_bytes, inter_bytes),
            )
        } else {
            let g_w = mtp.mlp.shared_gate_proj.as_ref().ok_or("mtp missing shared gate")?;
            let u_w = mtp.mlp.shared_up_proj.as_ref().ok_or("mtp missing shared up")?;
            record_linear_with_dtype_siblings(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &[
                    (g_w, None, BufferBinding::whole(&self.moe_shared_gate_buf)),
                    (u_w, None, BufferBinding::whole(&self.moe_shared_up_buf)),
                ],
                BufferBinding::whole(&self.mixed_in_buf),
                1,
                true,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            record_linear_with_dtype(
                &self.ctx,
                &mut rec,
                &mut self.mat_scratch,
                &mtp.mlp.shared_expert_gate_w,
                BufferBinding::whole(&self.mixed_in_buf),
                None,
                BufferBinding::whole(&self.moe_shared_scalar_buf),
                1,
                true,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            )?;
            (BufferBinding::whole(&self.moe_shared_gate_buf), BufferBinding::whole(&self.moe_shared_up_buf))
        };
        rec.compute_barrier();
        record_swiglu_mul_typed(&self.ctx, &mut rec, sg_bind, su_bind, BufferBinding::whole(&self.moe_shared_act_buf), 1, inter, bb)?;
        rec.compute_barrier();
        self.mat_scratch.clear_stage_a_cache();
        record_linear_with_dtype(&self.ctx, &mut rec, &mut self.mat_scratch, &mtp.mlp.shared_down_proj, BufferBinding::whole(&self.moe_shared_act_buf), None, BufferBinding::whole(&self.moe_shared_out_buf), 1, true, NextGenDtype::Bf16, NextGenDtype::Bf16)?;
        rec.compute_barrier();
        record_mul_sigmoid_gate_typed(&self.ctx, &mut rec, BufferBinding::whole(&self.moe_shared_out_buf), BufferBinding::whole(&self.moe_shared_scalar_buf), BufferBinding::whole(&self.block_out_buf), 1, d, bb, bb)?;
        rec.compute_to_transfer_barrier();
        let exp_bytes = k_tok * d as usize * 2;
        rec.copy_buffer(mtp.exp_out_buf.raw_buffer(), mtp.exp_out_stage.raw_buffer(), 0, 0, exp_bytes as u64);
        let m_g = rec.finish()?;
        self.ctx.submit_and_wait(&m_g)?;

        let exp_words: &[u16] = cast_slice(&mtp.exp_out_stage.as_mapped_slice().ok_or("exp_out_stage")?[..exp_bytes]);
        let pair_refs: Vec<&[u16]> = (0..k_tok).map(|s| &exp_words[s * d as usize..(s + 1) * d as usize]).collect();
        let mut combined = vec![0u16; d as usize];
        combine_moe_bf16_sticky_i64(&pair_refs, &weights_bits, None, d as usize, &mut combined)?;
        self.moe_routed_stage.write_host_bytes(cast_slice(&combined))?;

        // 5. Combine + residual + MTP final HC + lm_head + argmax.
        rec = self.ctx.begin_recording(true)?;
        rec.copy_buffer(self.moe_routed_stage.raw_buffer(), self.moe_routed_out_buf.raw_buffer(), 0, 0, (d as usize * 2) as u64);
        rec.transfer_to_compute_barrier();
        record_elem_residual_add(&self.ctx, &mut rec, BufferBinding::whole(&self.block_out_buf), BufferBinding::whole(&self.moe_routed_out_buf), None, BufferBinding::whole(&self.block_out_buf), d, bb)?;
        rec.compute_barrier();
        record_hc_residual_add(&self.ctx, &mut rec, BufferBinding::whole(&mtp.hc_b_buf), BufferBinding::whole(&self.block_out_buf), BufferBinding::whole(&self.hc_inj_out_buf), BufferBinding::whole(&mtp.hidden_buf), 1, d, hc, 0, 0, 0, 0, 0)?;
        rec.compute_barrier();
        Self::record_hc_block_static(&self.ctx, &self.config, &mut self.mat_scratch, &self.hn_buf, &self.hc_down_buf, &self.hc_up_buf, &self.hc_inj_logit_buf, &self.hc_inj_out_buf, &self.mixed_in_buf, &mut rec, &mtp.hidden_buf, &mtp.final_hc, 1, 0, true)?;
        self.mat_scratch.clear_stage_a_cache();
        if let (Some(ref surv_buf), Some(b1)) = (&self.full_lm_head_surv_buf, self.lm_head.buf1_header.as_ref()) {
            let vocab = b1.orig_m;
            let slot_stride = vocab.saturating_add(16);
            let shift_binding = self.lm_head.column_shift_buf.as_deref().map(BufferBinding::whole);
            let max_wg = self.ctx.caps.max_compute_work_group_invocations.max(64);
            let p3_wg = self.ctx.base_spec.subgroup_size.saturating_mul(4).clamp(64, 128).min(max_wg);
            let p3_lease = self.mat_scratch.lease_kulisch_lane(0);
            let p3_pipe = self.ctx.load_pipeline("lmhead_bf16_funnel_pass3_exact_survivors_core13", NextGenLayoutKind::LayoutE, Some(p3_wg))?;
            let (act_b1_off, act_xt_off) = record_stage_a_bf16(&self.ctx, &mut rec, &mut self.mat_scratch, BufferBinding::whole(&self.mixed_in_buf), shift_binding, 1, b1.orig_k, false, false)?;
            let mut pc_p3 = MatrixPushConstants::from_headers(b1, self.lm_head.buf2_header.as_ref(), 1, NextGenDtype::Bf16, NextGenDtype::Fp32);
            pc_p3.act_b1_or_rem_u32 = act_b1_off;
            pc_p3.act_xt_u32 = act_xt_off;
            pc_p3.num_experts_or_survivors = slot_stride;
            pc_p3.flags |= PC_FLAG_IS_FUNNEL_PASS3;
            pc_p3.flags &= !crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1;
            pc_p3.flags |= p3_lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
            let w2_binding = self.lm_head.weight_buf2.as_deref().map(BufferBinding::whole).unwrap_or_else(|| self.ctx.dummy_binding());
            let p3_bindings = [
                BufferBinding::whole(&self.lm_head.weight_buf1),
                w2_binding,
                BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                self.ctx.dummy_binding(),
                BufferBinding::whole(&self.logits_buf),
                BufferBinding::whole(surv_buf),
                p3_lease.producer_binding,
            ];
            rec.compute_barrier();
            rec.dispatch(&p3_pipe, &p3_bindings, &pc_p3, vocab, 1, 1)?;
            rec.compute_to_indirect_barrier();
            let cold_p3_pipe = self.ctx.load_pipeline("lmhead_bf16_funnel_pass3_kulisch_cold_core13", NextGenLayoutKind::LayoutB, Some(64u32.min(max_wg)))?;
            let cold_p3_bindings = [
                BufferBinding::whole(&self.lm_head.weight_buf1),
                w2_binding,
                BufferBinding::whole(&self.mat_scratch.sliced_act_buf),
                self.ctx.dummy_binding(),
                BufferBinding::whole(&self.logits_buf),
                p3_lease.worklist_binding,
            ];
            rec.dispatch_indirect(&cold_p3_pipe, &cold_p3_bindings, &pc_p3, p3_lease.indirect_buffer, p3_lease.indirect_offset)?;
            rec.compute_and_indirect_read_to_compute_barrier();
        } else {
            record_linear_with_dtype(&self.ctx, &mut rec, &mut self.mat_scratch, &self.lm_head, BufferBinding::whole(&self.mixed_in_buf), None, BufferBinding::whole(&self.logits_buf), 1, true, NextGenDtype::Bf16, NextGenDtype::Fp32)?;
        }
        rec.compute_barrier();
        let argmax_pipe = self.ctx.load_pipeline("lmhead_fp32_argmax_rows_core13", NextGenLayoutKind::LayoutD, Some(256))?;
        let arg_pc = crate::next_gen_runtime::abi::ArgmaxRowsPushConstants {
            vocab_size: self.config.vocab_size,
            batch_tokens: 1,
            flags: argmax_flags_with_bf16_input(0, false),
            out_row_stride_u32: self.config.vocab_size,
            ..Default::default()
        };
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
            1,
            1,
            1,
        )?;
        rec.compute_to_transfer_barrier();
        rec.copy_buffer(self.argmax_out_buf.raw_buffer(), self.argmax_out_stage.raw_buffer(), 0, 0, 4);
        let h_g = rec.finish()?;
        self.ctx.submit_and_wait(&h_g)?;
        let out_bytes = &self.argmax_out_stage.as_mapped_slice().ok_or("argmax_out_stage")?[..4];
        Ok(cast_slice::<u8, u32>(out_bytes)[0])
    }

    /// Snapshot `hc_state_a[src_slot]` into `mtp_state.hidden_buf` and draft `k_draft` tokens.
    pub(crate) fn draft_mtp_chain(&mut self, cur_tok: u32, start_pos: u32, src_slot: usize, k_draft: usize) -> Result<Vec<u32>, String> {
        let row_bytes = (self.config.hc_count * self.config.hidden_size * 2) as u64;
        if let Some(ref mtp) = self.mtp_state {
            let mut rec = self.ctx.begin_recording(true)?;
            rec.copy_buffer(self.hc_state_a.raw_buffer(), mtp.hidden_buf.raw_buffer(), src_slot as u64 * row_bytes, 0, row_bytes);
            let g = rec.finish()?;
            self.ctx.submit_and_wait(&g)?;
        }
        let mut drafts = Vec::with_capacity(k_draft);
        let mut tok = cur_tok;
        for i in 0..k_draft {
            let pred = self.run_mtp_draft_step(tok, start_pos + i as u32)?;
            drafts.push(pred);
            tok = pred;
            if pred == self.config.special_tokens.eos_token_id {
                break;
            }
        }
        Ok(drafts)
    }

}
