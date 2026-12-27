// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `Qwen4RuntimeState` checkpoint loader, VRAM scratch allocation, and recurrent state reset
//! (`engine/src/next_gen_runtime/qwen4_layer_dispatch/state_loader.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch` (`Qwen4RuntimeState` impl).
//! Calls: `crate::next_gen_runtime::{buffer_arena, kv_cache, model_families, ple_reader,
//!        qwen4_config, qwen4_gdn_hc_ple_ops, qwen4_hybrid_moe, vulkan_context}`.

use super::{
    build_static_yarn_cos_sin_table, load_ple_manifest_from_dir, pack_gdn_decay_params,
    should_load_qwen4_key_to_vram, Qwen4DecoderLayerWeights, Qwen4GdnLayerState, Qwen4GdnWeights,
    Qwen4HcWeights, Qwen4LayerAttnWeights, Qwen4LayerMlpWeights, Qwen4MtpState, Qwen4PleWeights,
    Qwen4QsaKvState, Qwen4QsaWeights, Qwen4RuntimeState, DEFAULT_RING_TOKENS,
    DEFAULT_VRAM_RESERVE_BYTES, QSA_HEAD_DIM, QSA_IDX_DIM, QSA_IDX_Q_ELEMS, QSA_NUM_HEADS,
};
use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, BUF1_FLAG_PLANE_A_IS_S8, NEXTGEN_TENSOR_ALIGN_BYTES,
};
use crate::next_gen_runtime::attention::qwen4_qsa_gdn::{QSA_PROJ_STRIDE, QSA_RAW_K_RING_SLOTS};
use crate::next_gen_runtime::buffer_arena::{
    LoadedNextGenWeight, NextGenModelArena, ParsedSafetensorsCheckpoint,
};
use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
use crate::next_gen_runtime::model_families::qwen4_loader::index_qwen4_expert_slabs;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache::{
    DynamicKvSlabTable, KvRingRouting, StaticYarnRopeConfig, NVFP4_KV_SLAB_TOKENS,
};
use crate::next_gen_runtime::ple_reader::{
    PleDiskReader, DEFAULT_PLE_CACHE_ROWS, QWEN4_PLE_LAYER_INDEX,
};
use crate::next_gen_runtime::qwen4_config::{Qwen4ExpConfig, Qwen4LayerKind};
use crate::next_gen_runtime::qwen4_gdn_hc_ple_ops::{
    QWEN4_GDN_HEAD_DIM, QWEN4_GDN_QKV_CHANNELS, QWEN4_GDN_STRIDED_IN, QWEN4_GDN_VALUE_HEADS,
    QWEN4_GDN_Z_CHANNELS, QWEN4_PLE_RING_ROWS,
};
use crate::next_gen_runtime::qwen4_hybrid_moe::{
    Qwen4HybridMoeState, Qwen4MoeStepStats, QWEN4_SPEC_MAX_N,
};
use crate::next_gen_runtime::qwen4_qsa_ops::{
    QSA_NUM_KV_HEADS, QSA_RATIO, QSA_TOPK_BLOCKS_DEFAULT,
};
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use bytemuck::cast_slice;
use std::path::Path;
use std::sync::Arc;

impl Qwen4RuntimeState {
    /// Load a `qwen4_exp` checkpoint (`dealignai--` or `nvidia--`, standalone `*-bitlock/` or raw).
    pub fn load(
        ctx: Arc<NextGenVulkanContext>,
        model_dir: &Path,
        max_seq_len: u32,
        max_batch_n: u32,
        eos_override: Option<u32>,
    ) -> Result<Self, String> {
        let mut config = Qwen4ExpConfig::from_model_dir(model_dir)?;
        if let Some(eos) = eos_override {
            config.special_tokens.eos_token_id = eos;
        }
        let eff_max_seq = max_seq_len.max(64);
        let eff_batch = max_batch_n.max(QWEN4_SPEC_MAX_N as u32);

        let parsed_headers = ParsedSafetensorsCheckpoint::open(model_dir)?;
        let arena = NextGenModelArena::load_checkpoint_filtered(
            &ctx,
            model_dir,
            should_load_qwen4_key_to_vram,
        )?;

        let get_w = |key: &str| -> Result<Arc<LoadedNextGenWeight>, String> {
            arena
                .weights
                .get(key)
                .cloned()
                .ok_or_else(|| format!("qwen4_exp missing weight '{key}' in arena"))
        };
        let get_raw_buf = |key: &str| -> Result<Arc<VulkanDeviceBuffer>, String> {
            Ok(Arc::clone(&get_w(key)?.weight_buf1))
        };

        let embed_tokens = get_w("model.language_model.embed_tokens.weight")?;
        let lm_head = get_w("lm_head.weight")?;
        let final_hc = Qwen4HcWeights {
            hc_norm: get_raw_buf("model.language_model.hyper_connection_mixer.hc_norm.weight")?,
            down: get_w("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight")?,
            up: get_w("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight")?,
            inject: None,
        };

        let mut layers = Vec::with_capacity(config.num_hidden_layers as usize);
        let mut gdn_states = Vec::with_capacity(config.gdn_layer_count());
        let mut qsa_states = Vec::with_capacity(config.qsa_layer_count());
        let kv_ring = KvRingRouting::new(
            eff_max_seq,
            DEFAULT_RING_TOKENS,
            eff_batch.min(DEFAULT_RING_TOKENS / 2),
        )?;
        let yarn_cfg = StaticYarnRopeConfig::for_qwen4_session(eff_max_seq);
        let rope_hash_u32 = yarn_cfg.rope_hash_u32();

        let vram_slots = eff_max_seq.max(NVFP4_KV_SLAB_TOKENS as u32);
        let vram_blocks = vram_slots.div_ceil(QSA_RATIO);
        let max_blocks = eff_max_seq.div_ceil(QSA_RATIO).max(QSA_TOPK_BLOCKS_DEFAULT);

        for (layer_idx, kind) in config.layer_types.iter().enumerate() {
            let pfx = format!("model.language_model.layers.{layer_idx}");
            let attn_hc = Qwen4HcWeights {
                hc_norm: get_raw_buf(&format!("{pfx}.attn_hyper_connection.hc_norm.weight"))?,
                down: get_w(&format!(
                    "{pfx}.attn_hyper_connection.input_mix_weight_down.weight"
                ))?,
                up: get_w(&format!(
                    "{pfx}.attn_hyper_connection.input_mix_weight_up.weight"
                ))?,
                inject: Some(get_w(&format!(
                    "{pfx}.attn_hyper_connection.block_inject_weight.weight"
                ))?),
            };
            let mlp_hc = Qwen4HcWeights {
                hc_norm: get_raw_buf(&format!("{pfx}.mlp_hyper_connection.hc_norm.weight"))?,
                down: get_w(&format!(
                    "{pfx}.mlp_hyper_connection.input_mix_weight_down.weight"
                ))?,
                up: get_w(&format!(
                    "{pfx}.mlp_hyper_connection.input_mix_weight_up.weight"
                ))?,
                inject: Some(get_w(&format!(
                    "{pfx}.mlp_hyper_connection.block_inject_weight.weight"
                ))?),
            };

            let attn = match kind {
                Qwen4LayerKind::LinearAttentionGdn => {
                    let a_log = parsed_headers.read_raw_bytes(&format!("{pfx}.linear_attn.A_log"))?;
                    let dt_bias =
                        parsed_headers.read_raw_bytes(&format!("{pfx}.linear_attn.dt_bias"))?;
                    let norm_w_bytes =
                        parsed_headers.read_raw_bytes(&format!("{pfx}.linear_attn.norm.weight"))?;
                    let packed = pack_gdn_decay_params(&a_log, &dt_bias, &norm_w_bytes)?;
                    let decay_params_packed = Arc::new(ctx.alloc_and_upload_device(&packed)?);
                    let norm_w = get_raw_buf(&format!("{pfx}.linear_attn.norm.weight"))?;

                    let state_s = ctx.allocator.alloc_device_buffer(
                        (QWEN4_GDN_VALUE_HEADS * QWEN4_GDN_HEAD_DIM * QWEN4_GDN_HEAD_DIM) as usize
                            * 4,
                    )?;
                    let conv_bytes = (3 * QWEN4_GDN_QKV_CHANNELS) as usize * 2;
                    let conv_a = ctx.allocator.alloc_device_buffer(conv_bytes)?;
                    let conv_b = ctx.allocator.alloc_device_buffer(conv_bytes)?;
                    gdn_states.push(Qwen4GdnLayerState {
                        state_s,
                        conv_buf: [conv_a, conv_b],
                        conv_parity: 0,
                    });

                    Qwen4LayerAttnWeights::Gdn(Qwen4GdnWeights {
                        in_proj_qkv: get_w(&format!("{pfx}.linear_attn.in_proj_qkv.weight"))?,
                        in_proj_z: get_w(&format!("{pfx}.linear_attn.in_proj_z.weight"))?,
                        in_proj_a: get_w(&format!("{pfx}.linear_attn.in_proj_a.weight"))?,
                        in_proj_b: get_w(&format!("{pfx}.linear_attn.in_proj_b.weight"))?,
                        out_proj: get_w(&format!("{pfx}.linear_attn.out_proj.weight"))?,
                        conv1d_w: get_raw_buf(&format!("{pfx}.linear_attn.conv1d.weight"))?,
                        decay_params_packed,
                        norm_w,
                    })
                }
                Qwen4LayerKind::FullAttentionQsa => {
                    let head_slots = (vram_slots as usize) * (QSA_NUM_KV_HEADS as usize);
                    let codes_bytes = (head_slots * 128).max(NEXTGEN_TENSOR_ALIGN_BYTES);
                    let sb_bytes = (head_slots * 16).max(NEXTGEN_TENSOR_ALIGN_BYTES);
                    let s2_bytes = (head_slots * 4).max(NEXTGEN_TENSOR_ALIGN_BYTES);
                    let raw_k_bytes =
                        (QSA_RAW_K_RING_SLOTS as usize * QSA_IDX_DIM as usize * 2)
                            .max(NEXTGEN_TENSOR_ALIGN_BYTES);
                    let bk_bytes = (vram_blocks as usize * QSA_IDX_DIM as usize * 2)
                        .max(NEXTGEN_TENSOR_ALIGN_BYTES);
                    let slab_table = DynamicKvSlabTable::new(
                        1,
                        QSA_NUM_KV_HEADS as u64,
                        DEFAULT_VRAM_RESERVE_BYTES,
                        eff_max_seq as u64,
                        vram_slots as u64,
                    );
                    qsa_states.push(Qwen4QsaKvState {
                        slab_table,
                        k_codes: ctx.allocator.alloc_device_buffer(codes_bytes)?,
                        k_sb: ctx.allocator.alloc_device_buffer(sb_bytes)?,
                        k_s2: ctx.allocator.alloc_device_buffer(s2_bytes)?,
                        v_codes: ctx.allocator.alloc_device_buffer(codes_bytes)?,
                        v_sb: ctx.allocator.alloc_device_buffer(sb_bytes)?,
                        v_s2: ctx.allocator.alloc_device_buffer(s2_bytes)?,
                        raw_k_cache: ctx.allocator.alloc_device_buffer(raw_k_bytes)?,
                        bk_vram: ctx.allocator.alloc_device_buffer(bk_bytes)?,
                        vram_slots,
                        vram_blocks,
                    });

                    Qwen4LayerAttnWeights::Qsa(Qwen4QsaWeights {
                        q_proj: get_w(&format!("{pfx}.self_attn.q_proj.weight"))?,
                        k_proj: get_w(&format!("{pfx}.self_attn.k_proj.weight"))?,
                        v_proj: get_w(&format!("{pfx}.self_attn.v_proj.weight"))?,
                        o_proj: get_w(&format!("{pfx}.self_attn.o_proj.weight"))?,
                        index_qk_proj: get_w(&format!(
                            "{pfx}.self_attn.indexer.index_qk_proj.weight"
                        ))?,
                        q_norm: get_raw_buf(&format!("{pfx}.self_attn.q_norm.weight"))?,
                        k_norm: get_raw_buf(&format!("{pfx}.self_attn.k_norm.weight"))?,
                        idx_q_norm: get_raw_buf(&format!(
                            "{pfx}.self_attn.indexer.q_layernorm.weight"
                        ))?,
                        idx_k_norm: get_raw_buf(&format!(
                            "{pfx}.self_attn.indexer.k_layernorm.weight"
                        ))?,
                    })
                }
            };

            let stacked_gu_key = format!("{pfx}.mlp.shared_expert.gate_up_stacked.weight");
            let (shared_gate_up_stacked, shared_gate_proj, shared_up_proj) =
                if let Some(stacked) = arena.weights.get(&stacked_gu_key).cloned() {
                    (Some(stacked), None, None)
                } else {
                    (
                        None,
                        Some(get_w(&format!("{pfx}.mlp.shared_expert.gate_proj.weight"))?),
                        Some(get_w(&format!("{pfx}.mlp.shared_expert.up_proj.weight"))?),
                    )
                };
            let mlp = Qwen4LayerMlpWeights {
                gate: get_w(&format!("{pfx}.mlp.gate.weight"))?,
                shared_gate_up_stacked,
                shared_gate_proj,
                shared_up_proj,
                shared_down_proj: get_w(&format!("{pfx}.mlp.shared_expert.down_proj.weight"))?,
                shared_expert_gate_w: get_w(&format!("{pfx}.mlp.shared_expert_gate.weight"))?,
            };

            layers.push(Qwen4DecoderLayerWeights {
                attn_hc,
                attn,
                mlp_hc,
                mlp,
            });
        }

        // Load PLE manifest & dense weights at 0-indexed `layer_idx == 1`.
        let ple_pfx = format!("model.language_model.layers.{QWEN4_PLE_LAYER_INDEX}.ple");
        let (ple_reader, ple_weights) = if config.layer_has_ple(QWEN4_PLE_LAYER_INDEX) {
            let manifest =
                load_ple_manifest_from_dir(model_dir, &parsed_headers, config.special_tokens.eos_token_id)?;
            let scale_u32 = [manifest.weight_scale_bf16_bits as u32];
            let weight_scale_buf = Arc::new(ctx.alloc_and_upload_device(cast_slice(&scale_u32))?);
            let reader = PleDiskReader::new(manifest, DEFAULT_PLE_CACHE_ROWS, 4)?;
            let nk = parsed_headers.read_raw_bytes(&format!("{ple_pfx}.norm_key.weight"))?;
            let nq = parsed_headers.read_raw_bytes(&format!("{ple_pfx}.norm_query.weight"))?;
            let nc = parsed_headers.read_raw_bytes(&format!("{ple_pfx}.norm_conv.weight"))?;
            let mut packed_norms = Vec::with_capacity(nk.len() + nq.len() + nc.len());
            packed_norms.extend_from_slice(&nk);
            packed_norms.extend_from_slice(&nq);
            packed_norms.extend_from_slice(&nc);
            let norms_packed = Arc::new(ctx.alloc_and_upload_device(&packed_norms)?);
            let pw = Qwen4PleWeights {
                key_proj: get_w(&format!("{ple_pfx}.key_proj.weight"))?,
                value_proj: get_w(&format!("{ple_pfx}.value_proj.weight"))?,
                conv1d_w: get_raw_buf(&format!("{ple_pfx}.conv1d.weight"))?,
                norms_packed,
                weight_scale_buf,
            };
            (Some(reader), Some(pw))
        } else {
            (None, None)
        };

        let expert_locs = index_qwen4_expert_slabs(model_dir, config.num_hidden_layers as usize)?;
        let mut hybrid_moe = Qwen4HybridMoeState::load(
            &ctx,
            &expert_locs,
            config.hidden_size as usize,
            config.moe_intermediate_size as usize,
            config.num_experts as usize,
            config.num_experts_per_tok as usize,
        )?;
        if let Some(prof_path) = std::env::var_os("BITLOCK_QWEN4_PROFILE_PATH") {
            let _ = hybrid_moe.load_or_init_profile(prof_path);
        }

        // Static YaRN cos/sin table (`[max_seq_len, 32, 2]` f32 bits, zero duplicate BF16 table).
        let cos_sin_pairs = build_static_yarn_cos_sin_table(&yarn_cfg, eff_max_seq);
        let mut cos_sin_u32 = Vec::with_capacity(cos_sin_pairs.len() * 2);
        for (c, s) in cos_sin_pairs {
            cos_sin_u32.push(c.to_bits());
            cos_sin_u32.push(s.to_bits());
        }
        let cos_sin_buf = ctx.alloc_and_upload_device(cast_slice(&cos_sin_u32))?;

        let d = config.hidden_size as usize;
        let hc = config.hc_count as usize;
        let hc_r = config.hc_lowrank as usize;
        let bn = eff_batch as usize;
        let inter = config.shared_expert_intermediate_size as usize;
        let align_sz = |n: usize| n.max(NEXTGEN_TENSOR_ALIGN_BYTES);

        let mat_scratch = MatrixDispatchScratch::allocate(
            &ctx,
            eff_batch,
            d.max(QWEN4_GDN_QKV_CHANNELS as usize) as u32,
            config.vocab_size,
        )?;

        let full_lm_head_surv_buf = lm_head
            .buf1_header
            .filter(|h| {
                h.format_id == FormatId::Bf16ChainedPopcount12OctDirect.as_u32()
                    && (h.flags & BUF1_FLAG_PLANE_A_IS_S8) != 0
            })
            .map(|b1| -> Result<VulkanDeviceBuffer, String> {
                let vocab = b1.orig_m;
                let total_words = 16usize + 16 + (vocab as usize);
                let mut surv_words = vec![0u32; total_words];
                surv_words[16 + 4] = vocab;
                for row_idx in 0..vocab {
                    surv_words[16 + 16 + (row_idx as usize)] = row_idx;
                }
                ctx.alloc_and_upload_device(cast_slice(&surv_words))
            })
            .transpose()?;

        let gdn_state_snapshots: Vec<VulkanDeviceBuffer> = gdn_states
            .iter()
            .map(|gs| ctx.allocator.alloc_device_buffer(gs.state_s.byte_len))
            .collect::<Result<Vec<_>, _>>()?;
        let gdn_conv_snapshots: Vec<VulkanDeviceBuffer> = gdn_states
            .iter()
            .map(|gs| ctx.allocator.alloc_device_buffer(gs.conv_buf[0].byte_len))
            .collect::<Result<Vec<_>, _>>()?;
        let gdn_proj_snapshots: Vec<VulkanDeviceBuffer> = (0..gdn_states.len())
            .map(|_| {
                ctx.allocator
                    .alloc_device_buffer(align_sz(bn * QWEN4_GDN_STRIDED_IN as usize * 2))
            })
            .collect::<Result<Vec<_>, _>>()?;

        let mtp_state = Qwen4MtpState::try_load(&ctx, &arena, &config)?;
        let mut state = Self {
            ctx: Arc::clone(&ctx),
            config: config.clone(),
            arena,
            model_dir: model_dir.to_path_buf(),
            max_seq_len: eff_max_seq,
            max_batch_n: eff_batch,

            embed_tokens,
            lm_head,
            final_hc,
            layers,
            expert_locs,
            hybrid_moe,
            mtp_expert_layout: config.mtp_expert_layout,

            ple_reader,
            ple_weights,
            ple_ring_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(QWEN4_PLE_RING_ROWS as usize * hc * d * 2))?,
            ple_ring_meta_buf: ctx.allocator.alloc_device_buffer(NEXTGEN_TENSOR_ALIGN_BYTES)?,
            ple_ring_head: 0,

            gdn_states,
            qsa_states,
            kv_ring,
            yarn_cfg,
            rope_hash_u32,
            cos_sin_buf,
            rope_delta: 0,
            kv_len: 0,

            mat_scratch,
            hc_state_a: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            hc_state_b: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            hn_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            hc_down_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc_r * 2))?,
            hc_up_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            hc_inj_logit_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * 2))?,
            hc_inj_out_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * 2))?,
            mixed_in_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,
            block_out_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,
            token_id_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * 4))?,
            mrope_pos_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * 3 * 4))?,

            gdn_proj_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QWEN4_GDN_STRIDED_IN as usize * 2))?,
            gdn_proj_pack_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QWEN4_GDN_STRIDED_IN as usize * 2))?,
            gdn_state_snapshots,
            gdn_conv_snapshots,
            gdn_proj_snapshots,
            gdn_raw_o_buf: ctx.allocator.alloc_device_buffer(align_sz(
                bn * QWEN4_GDN_VALUE_HEADS as usize * QWEN4_GDN_HEAD_DIM as usize * 4,
            ))?,
            gdn_out_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QWEN4_GDN_Z_CHANNELS as usize * 2))?,
            gdn_parent_idx_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * 4))?,

            ple_raw_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d))?,
            ple_bf16_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,
            ple_k_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            ple_v_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,
            ple_gvn_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            ple_gvn_snapshot: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * hc * d * 2))?,
            ple_ring_snapshot: ctx
                .allocator
                .alloc_device_buffer(align_sz(QWEN4_PLE_RING_ROWS as usize * hc * d * 2))?,

            qsa_proj_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QSA_PROJ_STRIDE as usize * 2))?,
            qsa_proj_pack_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QSA_PROJ_STRIDE as usize * 2))?,
            qsa_q_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * (QSA_NUM_HEADS * QSA_HEAD_DIM) as usize * 2))?,
            qsa_qg_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * (QSA_NUM_HEADS * QSA_HEAD_DIM) as usize * 2))?,
            qsa_idx_q_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QSA_IDX_Q_ELEMS as usize * 2))?,
            qsa_idx_k_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QSA_IDX_DIM as usize * 2))?,
            qsa_scores_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * max_blocks as usize * 4))?,
            qsa_sel_blocks_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * QSA_TOPK_BLOCKS_DEFAULT as usize * 4))?,
            qsa_attn_out_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * (QSA_NUM_HEADS * QSA_HEAD_DIM) as usize * 2))?,

            moe_router_logits_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * config.num_experts as usize * 4))?,
            moe_topk_ids_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * config.num_experts_per_tok as usize * 4))?,
            moe_topk_vals_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * config.num_experts_per_tok as usize * 4))?,
            moe_shared_gate_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * inter * 2))?,
            moe_shared_up_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * inter * 2))?,
            moe_shared_gate_up_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * inter * 4))?,
            moe_shared_act_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * inter * 2))?,
            moe_shared_out_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,
            moe_shared_scalar_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * 2))?,
            moe_routed_out_buf: ctx.allocator.alloc_device_buffer(align_sz(bn * d * 2))?,

            logits_buf: ctx
                .allocator
                .alloc_device_buffer(align_sz(bn * config.vocab_size as usize * 4))?,
            argmax_out_buf: ctx.allocator.alloc_device_buffer(NEXTGEN_TENSOR_ALIGN_BYTES)?,
            token_id_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * 4))?,
            mrope_pos_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * 3 * 4))?,
            gdn_parent_idx_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * 4))?,
            ple_raw_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * d))?,
            moe_topk_ids_stage: ctx
                .allocator
                .alloc_host_visible_buffer(align_sz(bn * config.num_experts_per_tok as usize * 4))?,
            moe_topk_vals_stage: ctx
                .allocator
                .alloc_host_visible_buffer(align_sz(bn * config.num_experts_per_tok as usize * 4))?,
            moe_act_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * d * 2))?,
            moe_routed_stage: ctx.allocator.alloc_host_visible_buffer(align_sz(bn * d * 2))?,
            argmax_out_stage: ctx
                .allocator
                .alloc_host_visible_buffer(NEXTGEN_TENSOR_ALIGN_BYTES)?,
            trace_stats_accum: Qwen4MoeStepStats::default(),
            full_lm_head_surv_buf,
            max_blocks,
            mtp_state,
            stochastic_spec_bufs: None,
            stochastic_scratch: None,
            stochastic_tree_children_buf: None,
            stochastic_draft_pos_buf: None,
        };
        state.reset_state()?;
        Ok(state)
    }

    /// Zero all recurrent GDN states, double-buffered conv buffers, and PLE ring metadata.
    pub fn reset_state(&mut self) -> Result<(), String> {
        let mut rec = self.ctx.begin_recording(true)?;
        for gs in &self.gdn_states {
            rec.fill_buffer_u32(gs.state_s.raw_buffer(), 0, gs.state_s.byte_len as u64, 0);
            rec.fill_buffer_u32(gs.conv_buf[0].raw_buffer(), 0, gs.conv_buf[0].byte_len as u64, 0);
            rec.fill_buffer_u32(gs.conv_buf[1].raw_buffer(), 0, gs.conv_buf[1].byte_len as u64, 0);
        }
        rec.fill_buffer_u32(
            self.ple_ring_buf.raw_buffer(),
            0,
            self.ple_ring_buf.byte_len as u64,
            0,
        );
        rec.fill_buffer_u32(
            self.ple_ring_meta_buf.raw_buffer(),
            0,
            self.ple_ring_meta_buf.byte_len as u64,
            0,
        );
        if let Some(ref mtp) = self.mtp_state {
            for b in [
                &mtp.kv_k_codes,
                &mtp.kv_k_sb,
                &mtp.kv_k_s2,
                &mtp.kv_v_codes,
                &mtp.kv_v_sb,
                &mtp.kv_v_s2,
                &mtp.raw_k_cache,
            ] {
                rec.fill_buffer_u32(b.raw_buffer(), 0, b.byte_len as u64, 0);
            }
        }
        rec.compute_barrier();
        let graph = rec.finish()?;
        self.ctx.submit_and_wait(&graph)?;
        for gs in &mut self.gdn_states {
            gs.conv_parity = 0;
        }
        self.ple_ring_head = 0;
        self.rope_delta = 0;
        self.kv_len = 0;
        Ok(())
    }
}
