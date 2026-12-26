// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Qwen4 Gated DeltaNet (GDN) linear attention and Query-Sparse Attention (QSA)
//! (`engine/src/next_gen_runtime/attention/qwen4_qsa_gdn.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch`.
//! Calls: `crate::next_gen_runtime::{dispatch_matrix, qwen4_gdn_hc_ple_ops, qwen4_qsa_ops, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::attention::{AttentionDescriptor, AttentionKind};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, MatrixDispatchScratch,
};
use crate::next_gen_runtime::kv_cache::{Qwen4GdnLayerState, Qwen4QsaKvState};
use crate::next_gen_runtime::model_families::qwen4_loader::{Qwen4GdnWeights, Qwen4QsaWeights};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache::KvRingRouting;
use crate::next_gen_runtime::qwen4_gdn_hc_ple_ops::{
    qwen4_gdn_next_conv_ping_pong, record_qwen4_gdn_fused_decode,
    record_qwen4_gdn_gated_rmsnorm, Qwen4GdnDecodePush, Qwen4GdnGatedNormPush,
    QWEN4_GDN_HEAD_DIM, QWEN4_GDN_QKV_CHANNELS, QWEN4_GDN_STRIDED_IN, QWEN4_GDN_VALUE_HEADS,
    QWEN4_GDN_Z_CHANNELS,
};
use crate::next_gen_runtime::qwen4_qsa_ops::{
    qsa_complete_blocks_at_pos, qsa_compute_per_split_hint, record_qsa_attn_g12_nvfp4,
    record_qsa_block_keys, record_qsa_prep_and_kv_write_nvfp4, record_qsa_score_blocks_bf16,
    record_qsa_topk_blocks_radix, QsaAttnG12Push, QsaBlockKeysPush, QsaHostKvBindings,
    QsaPrepAndKvWritePush, QSA_ATTN_FLAG_HEAD_PARALLEL, QSA_ATTN_FLAG_SPARSE,
    QSA_PREP_FLAG_USE_MROPE, QSA_RATIO, QSA_TOPK_BLOCKS_DEFAULT,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

pub const QSA_PROJ_STRIDE: u32 = 13_952;
pub const QSA_RAW_K_RING_SLOTS: u32 = 16;
pub const QSA_SINK_BLOCKS: u32 = 16;
pub const QSA_LOCAL_BLOCKS: u32 = 256;

/// Descriptor for Qwen4 Gated DeltaNet linear attention.
pub struct Qwen4GdnAttention;

impl AttentionDescriptor for Qwen4GdnAttention {
    fn kind(&self) -> AttentionKind {
        AttentionKind::Qwen4GdnLinear
    }

    fn name(&self) -> &'static str {
        "qwen4_gdn_linear"
    }

    fn supports_mrope(&self) -> bool {
        false
    }

    fn uses_sparse_blocks(&self) -> bool {
        false
    }
}

/// Descriptor for Qwen4 Query-Sparse Attention (`NVFP4` KV cache + block-key top-K routing).
pub struct Qwen4QsaAttention;

impl AttentionDescriptor for Qwen4QsaAttention {
    fn kind(&self) -> AttentionKind {
        AttentionKind::Qwen4QsaSparse
    }

    fn name(&self) -> &'static str {
        "qwen4_qsa_sparse"
    }

    fn supports_mrope(&self) -> bool {
        true
    }

    fn uses_sparse_blocks(&self) -> bool {
        true
    }
}

/// Scratch buffers borrowed for one Qwen4 GDN attention block.
pub struct Qwen4GdnScratch<'a> {
    pub mixed_in_buf: &'a VulkanDeviceBuffer,
    pub gdn_proj_buf: &'a VulkanDeviceBuffer,
    pub gdn_proj_pack_buf: &'a VulkanDeviceBuffer,
    pub gdn_proj_snapshot: &'a VulkanDeviceBuffer,
    pub gdn_parent_idx_buf: &'a VulkanDeviceBuffer,
    pub gdn_raw_o_buf: &'a VulkanDeviceBuffer,
    pub gdn_out_buf: &'a VulkanDeviceBuffer,
    pub block_out_buf: &'a VulkanDeviceBuffer,
}

/// Scratch buffers borrowed for one Qwen4 QSA attention block.
pub struct Qwen4QsaScratch<'a> {
    pub mixed_in_buf: &'a VulkanDeviceBuffer,
    pub cos_sin_buf: &'a VulkanDeviceBuffer,
    pub mrope_pos_buf: &'a VulkanDeviceBuffer,
    pub qsa_proj_buf: &'a VulkanDeviceBuffer,
    pub qsa_proj_pack_buf: &'a VulkanDeviceBuffer,
    pub qsa_q_buf: &'a VulkanDeviceBuffer,
    pub qsa_qg_buf: &'a VulkanDeviceBuffer,
    pub qsa_idx_q_buf: &'a VulkanDeviceBuffer,
    pub qsa_idx_k_buf: &'a VulkanDeviceBuffer,
    pub qsa_scores_buf: &'a VulkanDeviceBuffer,
    pub qsa_sel_blocks_buf: &'a VulkanDeviceBuffer,
    pub qsa_attn_out_buf: &'a VulkanDeviceBuffer,
    pub block_out_buf: &'a VulkanDeviceBuffer,
}

/// Record one Qwen4 GDN linear-attention block (`in_proj_{qkv,z,a,b}` -> fused conv+recurrence
/// -> gated RMSNorm -> `out_proj`), updating `gdn_state.conv_parity`.
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_gdn_attention_block(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    gw: &Qwen4GdnWeights,
    gdn_state: &mut Qwen4GdnLayerState,
    scratch: &Qwen4GdnScratch<'_>,
    n_tok: u32,
    rms_norm_eps_f32_bits: u32,
    spec_verify: bool,
    use_format10_draft: bool,
) -> Result<(), String> {
    mat_scratch.clear_stage_a_cache();
    let dst_gdn = if n_tok == 1 {
        scratch.gdn_proj_buf
    } else {
        scratch.gdn_proj_pack_buf
    };
    let qkv_b = (QWEN4_GDN_QKV_CHANNELS * 2) as u64;
    let z_b = (QWEN4_GDN_Z_CHANNELS * 2) as u64;
    let hv_b = (QWEN4_GDN_VALUE_HEADS * 2) as u64;
    let nt64 = n_tok as u64;
    record_linear_with_dtype_siblings(
        ctx,
        rec,
        mat_scratch,
        &[
            (&gw.in_proj_qkv, None, BufferBinding::slice(dst_gdn, 0, nt64 * qkv_b)),
            (&gw.in_proj_z, None, BufferBinding::slice(dst_gdn, nt64 * qkv_b, nt64 * z_b)),
            (&gw.in_proj_a, None, BufferBinding::slice(dst_gdn, nt64 * (qkv_b + z_b), nt64 * hv_b)),
            (&gw.in_proj_b, None, BufferBinding::slice(dst_gdn, nt64 * (qkv_b + z_b + hv_b), nt64 * hv_b)),
        ],
        BufferBinding::whole(scratch.mixed_in_buf),
        n_tok,
        use_format10_draft,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    if n_tok > 1 {
        rec.compute_to_transfer_barrier();
        let stride_b = (QWEN4_GDN_STRIDED_IN * 2) as u64;
        let src_raw = scratch.gdn_proj_pack_buf.raw_buffer();
        let dst_raw = scratch.gdn_proj_buf.raw_buffer();
        let snap_raw = if spec_verify {
            Some(scratch.gdn_proj_snapshot.raw_buffer())
        } else {
            None
        };
        for t in 0..nt64 {
            let row = t * stride_b;
            rec.copy_buffer(src_raw, dst_raw, t * qkv_b, row, qkv_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * qkv_b + t * z_b, row + qkv_b, z_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * (qkv_b + z_b) + t * hv_b, row + qkv_b + z_b, hv_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * (qkv_b + z_b + hv_b) + t * hv_b, row + qkv_b + z_b + hv_b, hv_b);
            if let Some(s_raw) = snap_raw {
                rec.copy_buffer(src_raw, s_raw, t * qkv_b, row, qkv_b);
                rec.copy_buffer(src_raw, s_raw, nt64 * qkv_b + t * z_b, row + qkv_b, z_b);
                rec.copy_buffer(src_raw, s_raw, nt64 * (qkv_b + z_b) + t * hv_b, row + qkv_b + z_b, hv_b);
                rec.copy_buffer(src_raw, s_raw, nt64 * (qkv_b + z_b + hv_b) + t * hv_b, row + qkv_b + z_b + hv_b, hv_b);
            }
        }
        rec.transfer_to_compute_barrier();
    } else {
        rec.compute_barrier();
        if spec_verify {
            rec.compute_to_transfer_barrier();
            rec.copy_buffer(
                scratch.gdn_proj_buf.raw_buffer(),
                scratch.gdn_proj_snapshot.raw_buffer(),
                0,
                0,
                nt64 * (QWEN4_GDN_STRIDED_IN * 2) as u64,
            );
            rec.transfer_to_compute_barrier();
        }
    }
    let in_p = gdn_state.conv_parity & 1;
    let n_adv = if spec_verify { 0u32 } else { n_tok };
    let out_p = qwen4_gdn_next_conv_ping_pong(in_p, n_adv);
    record_qwen4_gdn_fused_decode(
        ctx,
        rec,
        BufferBinding::whole(scratch.gdn_proj_buf),
        BufferBinding::whole(&gw.conv1d_w),
        BufferBinding::whole(&gdn_state.conv_buf[in_p]),
        BufferBinding::whole(&gdn_state.conv_buf[out_p]),
        BufferBinding::whole(&gw.decay_params_packed),
        BufferBinding::whole(&gdn_state.state_s),
        BufferBinding::whole(scratch.gdn_parent_idx_buf),
        BufferBinding::whole(scratch.gdn_raw_o_buf),
        Qwen4GdnDecodePush {
            num_tokens: n_tok,
            n_adv,
            token_offset: 0,
            in_base_u32: 0,
            out_base_u32: 0,
            rms_eps_bits: rms_norm_eps_f32_bits,
            inv_sqrt_d_bits: (1.0f32 / (QWEN4_GDN_HEAD_DIM as f32).sqrt()).to_bits(),
            reserved_pad: 0,
        },
    )?;
    record_qwen4_gdn_gated_rmsnorm(
        ctx,
        rec,
        BufferBinding::whole(scratch.gdn_raw_o_buf),
        BufferBinding::whole(scratch.gdn_proj_buf),
        BufferBinding::whole(&gw.norm_w),
        BufferBinding::whole(scratch.gdn_out_buf),
        Qwen4GdnGatedNormPush {
            num_tokens: n_tok,
            token_offset: 0,
            z_base_u32: 0,
            out_base_u32: 0,
            rms_eps_bits: rms_norm_eps_f32_bits,
            inv_head_dim_bits: (1.0f32 / QWEN4_GDN_HEAD_DIM as f32).to_bits(),
            reserved0: 0,
            reserved1: 0,
        },
    )?;
    mat_scratch.clear_stage_a_cache();
    record_linear_with_dtype(
        ctx,
        rec,
        mat_scratch,
        &gw.out_proj,
        BufferBinding::whole(scratch.gdn_out_buf),
        None,
        BufferBinding::whole(scratch.block_out_buf),
        n_tok,
        use_format10_draft,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    rec.compute_barrier();
    gdn_state.conv_parity = out_p;
    Ok(())
}

/// Record one Qwen4 QSA sparse-attention block (`q/k/v/index_qk` -> `NVFP4` KV write -> block keys
/// -> sparse top-K radix selection -> G12 decode -> `o_proj`).
#[allow(clippy::too_many_arguments)]
pub fn record_qwen4_qsa_attention_block(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    qw: &Qwen4QsaWeights,
    qs: &Qwen4QsaKvState,
    kv_ring: &KvRingRouting,
    scratch: &Qwen4QsaScratch<'_>,
    kv_pos: u32,
    n_tok: u32,
    max_blocks: u32,
    rms_norm_eps_f32_bits: u32,
    use_format10_draft: bool,
) -> Result<(), String> {
    mat_scratch.clear_stage_a_cache();
    let dst_qsa = if n_tok == 1 {
        scratch.qsa_proj_buf
    } else {
        scratch.qsa_proj_pack_buf
    };
    let nt64 = n_tok as u64;
    let q_b = (12_288 * 2) as u64;
    let k_b = (512 * 2) as u64;
    let v_b = (512 * 2) as u64;
    let idx_b = (640 * 2) as u64;
    record_linear_with_dtype_siblings(
        ctx,
        rec,
        mat_scratch,
        &[
            (&qw.q_proj, None, BufferBinding::slice(dst_qsa, 0, nt64 * q_b)),
            (&qw.k_proj, None, BufferBinding::slice(dst_qsa, nt64 * q_b, nt64 * k_b)),
            (&qw.v_proj, None, BufferBinding::slice(dst_qsa, nt64 * (q_b + k_b), nt64 * v_b)),
            (&qw.index_qk_proj, None, BufferBinding::slice(dst_qsa, nt64 * (q_b + k_b + v_b), nt64 * idx_b)),
        ],
        BufferBinding::whole(scratch.mixed_in_buf),
        n_tok,
        use_format10_draft,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    if n_tok > 1 {
        rec.compute_to_transfer_barrier();
        let stride_b = (QSA_PROJ_STRIDE * 2) as u64;
        let src_raw = scratch.qsa_proj_pack_buf.raw_buffer();
        let dst_raw = scratch.qsa_proj_buf.raw_buffer();
        for t in 0..nt64 {
            let row = t * stride_b;
            rec.copy_buffer(src_raw, dst_raw, t * q_b, row, q_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * q_b + t * k_b, row + q_b, k_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * (q_b + k_b) + t * v_b, row + q_b + k_b, v_b);
            rec.copy_buffer(src_raw, dst_raw, nt64 * (q_b + k_b + v_b) + t * idx_b, row + q_b + k_b + v_b, idx_b);
        }
        rec.transfer_to_compute_barrier();
    } else {
        rec.compute_barrier();
    }
    let prep_bindings = [
        BufferBinding::whole(scratch.qsa_proj_buf),
        BufferBinding::whole(&qw.q_norm),
        BufferBinding::whole(&qw.k_norm),
        BufferBinding::whole(&qw.idx_q_norm),
        BufferBinding::whole(scratch.cos_sin_buf),
        BufferBinding::whole(scratch.mrope_pos_buf),
        BufferBinding::whole(scratch.qsa_qg_buf),
        BufferBinding::whole(scratch.qsa_q_buf),
        BufferBinding::whole(scratch.qsa_idx_q_buf),
        BufferBinding::whole(scratch.qsa_idx_k_buf),
        BufferBinding::whole(&qs.raw_k_cache),
        BufferBinding::whole(&qs.k_codes),
        BufferBinding::whole(&qs.k_sb),
        BufferBinding::whole(&qs.k_s2),
        BufferBinding::whole(&qs.v_codes),
        BufferBinding::whole(&qs.v_sb),
        BufferBinding::whole(&qs.v_s2),
    ];
    record_qsa_prep_and_kv_write_nvfp4(
        ctx,
        rec,
        &prep_bindings,
        QsaPrepAndKvWritePush {
            pos0: kv_pos,
            num_tokens: n_tok,
            vram_prefix: qs.vram_slots,
            ring_mask: kv_ring.ring_mask,
            ring_guard: kv_ring.ring_guard,
            raw_k_mask: QSA_RAW_K_RING_SLOTS - 1,
            eps_bits: rms_norm_eps_f32_bits,
            flags: QSA_PREP_FLAG_USE_MROPE,
        },
    )?;
    for t in 0..n_tok {
        let pos_t = kv_pos + t;
        let blk_t = qsa_complete_blocks_at_pos(pos_t);
        if (pos_t + 1) % QSA_RATIO == 0 && blk_t > 0 {
            let bk_bindings = [
                BufferBinding::whole(&qs.raw_k_cache),
                BufferBinding::whole(scratch.qsa_idx_k_buf),
                BufferBinding::whole(&qw.idx_k_norm),
                BufferBinding::whole(scratch.cos_sin_buf),
                BufferBinding::whole(&qs.bk_vram),
                ctx.dummy_binding(),
            ];
            record_qsa_block_keys(
                ctx,
                rec,
                &bk_bindings,
                QsaBlockKeysPush {
                    pos0: pos_t,
                    num_tokens: 1,
                    block_start: blk_t - 1,
                    block_count: 1,
                    vram_blocks: qs.vram_blocks,
                    raw_k_mask: QSA_RAW_K_RING_SLOTS - 1,
                    eps_bits: rms_norm_eps_f32_bits,
                    use_host_bk: 0,
                },
            )?;
        }
    }
    let num_blocks = qsa_complete_blocks_at_pos(kv_pos + n_tok - 1);
    let use_sparse = num_blocks > QSA_TOPK_BLOCKS_DEFAULT;
    if use_sparse {
        let sc_bindings = [
            BufferBinding::whole(scratch.qsa_idx_q_buf),
            BufferBinding::whole(&qs.bk_vram),
            ctx.dummy_binding(),
            ctx.dummy_binding(),
            ctx.dummy_binding(),
            BufferBinding::whole(scratch.qsa_scores_buf),
        ];
        record_qsa_score_blocks_bf16(
            ctx,
            rec,
            &sc_bindings,
            num_blocks,
            n_tok,
            kv_pos,
            qs.vram_blocks,
            max_blocks,
            QSA_SINK_BLOCKS,
            QSA_LOCAL_BLOCKS,
            0,
        )?;
        let tk_bindings = [
            BufferBinding::whole(scratch.qsa_scores_buf),
            ctx.dummy_binding(),
            BufferBinding::whole(scratch.qsa_sel_blocks_buf),
        ];
        record_qsa_topk_blocks_radix(
            ctx,
            rec,
            &tk_bindings,
            n_tok,
            kv_pos,
            QSA_TOPK_BLOCKS_DEFAULT,
            max_blocks,
            0,
        )?;
    }
    let host_kv = QsaHostKvBindings::dummy(ctx).as_array();
    let attn_bindings = [
        BufferBinding::whole(scratch.qsa_q_buf),
        BufferBinding::whole(scratch.qsa_qg_buf),
        BufferBinding::whole(scratch.qsa_sel_blocks_buf),
        BufferBinding::whole(&qs.k_codes),
        BufferBinding::whole(&qs.k_sb),
        BufferBinding::whole(&qs.k_s2),
        BufferBinding::whole(&qs.v_codes),
        BufferBinding::whole(&qs.v_sb),
        BufferBinding::whole(&qs.v_s2),
        host_kv[0],
        host_kv[1],
        host_kv[2],
        host_kv[3],
        host_kv[4],
        host_kv[5],
        BufferBinding::whole(scratch.qsa_attn_out_buf),
    ];
    record_qsa_attn_g12_nvfp4(
        ctx,
        rec,
        &attn_bindings,
        QsaAttnG12Push {
            pos0: kv_pos,
            num_tokens: n_tok,
            vram_prefix: qs.vram_slots,
            ring_mask: kv_ring.ring_mask,
            ring_guard: kv_ring.ring_guard,
            splits: 1,
            flags: u32::from(use_sparse) * QSA_ATTN_FLAG_SPARSE | QSA_ATTN_FLAG_HEAD_PARALLEL,
            per_split_hint: qsa_compute_per_split_hint(kv_pos + n_tok, use_sparse, 1),
        },
    )?;
    mat_scratch.clear_stage_a_cache();
    record_linear_with_dtype(
        ctx,
        rec,
        mat_scratch,
        &qw.o_proj,
        BufferBinding::whole(scratch.qsa_attn_out_buf),
        None,
        BufferBinding::whole(scratch.block_out_buf),
        n_tok,
        use_format10_draft,
        NextGenDtype::Bf16,
        NextGenDtype::Bf16,
    )?;
    rec.compute_barrier();
    Ok(())
}
