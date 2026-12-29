// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! End-to-end `qwen4_exp` (`Qwen3.8-Flash-Next-NVFP4`) step orchestrator and runtime state
//! (`engine/src/next_gen_runtime/qwen4_layer_dispatch/`).
//!
//! Organized into single-purpose submodules (`Core Rules 2 & 4`):
//! - `state_loader`: checkpoint loading, scratch allocation, and recurrent state reset.
//! - `spec_and_hc`: Hyper-Connection block recording, speculative GDN/PLE prefix commit,
//!   burst snapshot/restore, and CPU fallback delegate.
//! - `forward_pass`: multi-layer batched GDN/QSA/PLE/MoE/lm_head forward execution.
//! - `generation_loop`: single-token greedy/logits decode, speculative verify/commit, and
//!   free-running greedy generation loop (`SuffixDrafter` / `MTP` / `Format10` burst).
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, qwen4_hybrid_moe, model_families}`.
//! Calls: `crate::next_gen_runtime::{attention, kv_cache, model_families, buffer_arena,
//!        dispatch_matrix, embed_and_lm_head, ple_reader, qwen4_config, qwen4_gdn_hc_ple_ops,
//!        qwen4_hybrid_moe, qwen4_qsa_ops, qwen4_spec_decode, speculative_burst,
//!        stochastic_sampling, vulkan_context}`.

mod forward_pass;
mod generation_loop;
mod spec_and_hc;
mod state_loader;

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
pub use crate::next_gen_runtime::kv_cache::qwen4_qsa_kv::{
    build_static_yarn_cos_sin_table, pack_gdn_decay_params, Qwen4GdnLayerState, Qwen4QsaKvState,
};
pub use crate::next_gen_runtime::model_families::qwen4_loader::{
    load_ple_manifest_from_dir, should_load_qwen4_key_to_vram, Qwen4DecoderLayerWeights,
    Qwen4ExpertSlabFileLoc, Qwen4GdnWeights, Qwen4HcWeights, Qwen4LayerAttnWeights,
    Qwen4LayerExpertLocs, Qwen4LayerMlpWeights, Qwen4PleWeights, Qwen4QsaWeights,
};
pub use crate::next_gen_runtime::model_families::qwen4_mtp::Qwen4MtpState;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache::{
    KvRingRouting, StaticYarnRopeConfig,
};
use crate::next_gen_runtime::ple_reader::PleDiskReader;
use crate::next_gen_runtime::qwen4_config::{Qwen4ExpConfig, Qwen4MtpExpertLayout};
use crate::next_gen_runtime::qwen4_hybrid_moe::{Qwen4HybridMoeState, Qwen4MoeStepStats};
use crate::next_gen_runtime::speculative_burst::SpecControlBuffers;
use crate::next_gen_runtime::stochastic_sampling::StochasticSamplingScratch;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::path::PathBuf;
use std::sync::Arc;

pub(super) const QSA_NUM_HEADS: u32 = 24;
pub(super) const QSA_HEAD_DIM: u32 = 256;
pub(super) const QSA_IDX_DIM: u32 = 128;
pub(super) const QSA_IDX_Q_ELEMS: u32 = 512;
pub(super) const DEFAULT_VRAM_RESERVE_BYTES: u64 = 1_536 * 1024 * 1024;
pub(super) const DEFAULT_RING_TOKENS: u32 = 8_192;

/// Complete autoloadable runtime state for `qwen4_exp` inside `NextGenTransformerRunner`.
pub struct Qwen4RuntimeState {
    pub ctx: Arc<NextGenVulkanContext>,
    pub config: Qwen4ExpConfig,
    pub arena: NextGenModelArena,
    pub model_dir: PathBuf,
    pub max_seq_len: u32,
    pub max_batch_n: u32,

    pub embed_tokens: Arc<LoadedNextGenWeight>,
    pub lm_head: Arc<LoadedNextGenWeight>,
    pub final_hc: Qwen4HcWeights,
    pub layers: Vec<Qwen4DecoderLayerWeights>,
    pub expert_locs: Vec<Qwen4LayerExpertLocs>,
    pub hybrid_moe: Qwen4HybridMoeState,
    pub mtp_expert_layout: Qwen4MtpExpertLayout,

    pub ple_reader: Option<PleDiskReader>,
    pub ple_weights: Option<Qwen4PleWeights>,
    pub ple_ring_buf: VulkanDeviceBuffer,
    pub ple_ring_meta_buf: VulkanDeviceBuffer,
    pub ple_ring_head: u32,

    pub gdn_states: Vec<Qwen4GdnLayerState>,
    pub qsa_states: Vec<Qwen4QsaKvState>,
    pub kv_ring: KvRingRouting,
    pub yarn_cfg: StaticYarnRopeConfig,
    pub rope_hash_u32: u32,
    pub cos_sin_buf: VulkanDeviceBuffer,
    pub rope_delta: i64,
    pub kv_len: u32,

    // Pre-allocated scratch buffers (zero per-token allocations, Core Rule 1).
    pub mat_scratch: MatrixDispatchScratch,
    pub hc_state_a: VulkanDeviceBuffer,
    pub hc_state_b: VulkanDeviceBuffer,
    pub hn_buf: VulkanDeviceBuffer,
    pub hc_down_buf: VulkanDeviceBuffer,
    pub hc_up_buf: VulkanDeviceBuffer,
    pub hc_inj_logit_buf: VulkanDeviceBuffer,
    pub hc_inj_out_buf: VulkanDeviceBuffer,
    pub mixed_in_buf: VulkanDeviceBuffer,
    pub block_out_buf: VulkanDeviceBuffer,
    pub token_id_buf: VulkanDeviceBuffer,
    pub mrope_pos_buf: VulkanDeviceBuffer,

    pub gdn_proj_buf: VulkanDeviceBuffer,
    pub gdn_proj_pack_buf: VulkanDeviceBuffer,
    pub gdn_state_snapshots: Vec<VulkanDeviceBuffer>,
    pub gdn_conv_snapshots: Vec<VulkanDeviceBuffer>,
    pub gdn_proj_snapshots: Vec<VulkanDeviceBuffer>,
    pub gdn_raw_o_buf: VulkanDeviceBuffer,
    pub gdn_out_buf: VulkanDeviceBuffer,
    pub gdn_parent_idx_buf: VulkanDeviceBuffer,

    pub ple_raw_buf: VulkanDeviceBuffer,
    pub ple_bf16_buf: VulkanDeviceBuffer,
    pub ple_k_buf: VulkanDeviceBuffer,
    pub ple_v_buf: VulkanDeviceBuffer,
    pub ple_gvn_buf: VulkanDeviceBuffer,
    pub ple_gvn_snapshot: VulkanDeviceBuffer,
    pub ple_ring_snapshot: VulkanDeviceBuffer,

    pub qsa_proj_buf: VulkanDeviceBuffer,
    pub qsa_proj_pack_buf: VulkanDeviceBuffer,
    pub qsa_q_buf: VulkanDeviceBuffer,
    pub qsa_qg_buf: VulkanDeviceBuffer,
    pub qsa_idx_q_buf: VulkanDeviceBuffer,
    pub qsa_idx_k_buf: VulkanDeviceBuffer,
    pub qsa_scores_buf: VulkanDeviceBuffer,
    pub qsa_sel_blocks_buf: VulkanDeviceBuffer,
    pub qsa_attn_out_buf: VulkanDeviceBuffer,

    pub moe_router_logits_buf: VulkanDeviceBuffer,
    pub moe_topk_ids_buf: VulkanDeviceBuffer,
    pub moe_topk_vals_buf: VulkanDeviceBuffer,
    pub moe_shared_gate_buf: VulkanDeviceBuffer,
    pub moe_shared_up_buf: VulkanDeviceBuffer,
    pub moe_shared_gate_up_buf: VulkanDeviceBuffer,
    pub moe_shared_act_buf: VulkanDeviceBuffer,
    pub moe_shared_out_buf: VulkanDeviceBuffer,
    pub moe_shared_scalar_buf: VulkanDeviceBuffer,
    pub moe_routed_out_buf: VulkanDeviceBuffer,

    pub logits_buf: VulkanDeviceBuffer,
    pub argmax_out_buf: VulkanDeviceBuffer,
    // Pre-allocated HOST_VISIBLE | HOST_COHERENT staging buffers (`0` per-token allocs,
    // eliminates hidden `upload_into_device`/`download_from_device` `submit_and_wait` syncs).
    pub token_id_stage: VulkanDeviceBuffer,
    pub mrope_pos_stage: VulkanDeviceBuffer,
    pub gdn_parent_idx_stage: VulkanDeviceBuffer,
    pub ple_raw_stage: VulkanDeviceBuffer,
    pub moe_topk_ids_stage: VulkanDeviceBuffer,
    pub moe_topk_vals_stage: VulkanDeviceBuffer,
    pub moe_act_stage: VulkanDeviceBuffer,
    pub moe_routed_stage: VulkanDeviceBuffer,
    pub argmax_out_stage: VulkanDeviceBuffer,
    /// Running accumulator for `BITLOCK_QWEN4_TRACE=1` so per-pos logging never zeroes summary totals.
    pub trace_stats_accum: Qwen4MoeStepStats,
    /// Pre-built full-vocab survivor list for `FormatId 2 + BUF1_FLAG_PLANE_A_IS_S8` `lm_head`
    /// (`lmhead_bf16_funnel_pass3_exact_survivors_core13`, allocated once at load time per `Core Rule 1`).
    pub full_lm_head_surv_buf: Option<VulkanDeviceBuffer>,
    pub max_blocks: u32,
    pub mtp_state: Option<Qwen4MtpState>,
    /// Lazily-allocated GPU control/bitmap buffers for stochastic `qwen4_exp` decode (`0` greedy VRAM).
    pub stochastic_spec_bufs: Option<SpecControlBuffers>,
    /// Lazily-allocated GPU Q30/penalty/bias scratch for stochastic `qwen4_exp` decode (`0` greedy VRAM).
    pub stochastic_scratch: Option<StochasticSamplingScratch>,
    /// Lazily-allocated `256 B` tree-children buffer for `spec_verify_reject_and_kv_rollback_tree.comp`.
    pub stochastic_tree_children_buf: Option<VulkanDeviceBuffer>,
    /// Lazily-allocated `256 B` draft-position buffer for Format-10 stochastic bursts (`0` per-burst allocs).
    pub stochastic_draft_pos_buf: Option<VulkanDeviceBuffer>,
}
