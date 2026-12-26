// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unified pure-integer speculative decoding backbone for `qwen4_exp` (`M <= 8` tree verify,
//! `K <= 3` `mtp.layers.0` drafting, confidence-calibrated n-gram/suffix drafting, adaptive
//! cost policy, and `§6.4` stochastic rejection-sampling launchers).
//!
//! Wires all Strata speculative modules into one cohesive [`Qwen4SpecBackbone`]:
//! - [`crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::ngram_drafter`] (`SuffixDrafter`,
//!   `Nvfp4NgramDrafter`, `NgramDrafterConfig`, `ControlTokenConfig`, `DrafterSnapshot`)
//! - [`crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::spec_tree`] (`SpecTree`,
//!   `verify_coupled_q30`, `SpecTree::verify_sampled_cascade`, `clamp_accepted_prefix_at_eos`,
//!   `normalize_weights_q30`, `pack_embed_slots`)
//! - [`crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::draft_policy`] (`DraftPolicy`,
//!   `SpecController`, `should_stop_linear_and_fork_top2_q30`)
//! - [`crate::next_gen_runtime::qwen4_sampling_ops`] (`record_funnel_pass2_topk_lb`,
//!   `record_sample_logits_f32`, `record_spec_verify_reject_and_kv_rollback`,
//!   `StochasticSamplingParams`)
//! - [`crate::next_gen_runtime::qwen4_qsa_ops`] (`record_qsa_swa_sink_decode_mtp` on the fixed
//!   `8,256`-slot SoA slab) with typed [`MtpExpertBackend`] dispatch for `dealignai--` `BF16`
//!   vs `nvidia--` `FP8` `FormatId 14` (`mtp.layers.0`).
//!
//! Enforces `Core Rules 2, 4, 14`: pure `std`, zero new crates, zero floats in integer/Q30 paths,
//! and zero dead stubs.
//!
//! Used by: `crate::next_gen_runtime::qwen4_layer_dispatch`.
//! Calls: `nvfp4_hybrid_cpu_gpu::{draft_policy, ngram_drafter, spec_tree}`,
//!        `qwen4_config`, `qwen4_qsa_ops`, `qwen4_sampling_ops`, `vulkan_context`.

use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::draft_policy::{
    should_stop_linear_and_fork_top2_q30, DraftPick, DraftPolicy, PROB_SCALE_PPM,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::ngram_drafter::{
    ControlTokenConfig, DrafterSnapshot, EmptyTokenTextProvider, NgramDrafterConfig,
    Nvfp4NgramDrafter, SuffixDrafter, TokenTextProvider, DEFAULT_LONG_NGRAM_SETS,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::spec_tree::{
    clamp_accepted_prefix_at_eos, normalize_weights_q30, pack_embed_slots, verify_coupled_q30,
    SpecTree, SpecTreeNodeKind, TreeStopTokens, TreeVerifyResult, MAX_SPEC_TREE_NODES,
    SPEC_Q30_ONE, SPEC_TOKEN_NULL,
};
use crate::next_gen_runtime::qwen4_config::Qwen4MtpExpertLayout;
use crate::next_gen_runtime::qwen4_qsa_ops::{
    record_qsa_swa_sink_decode_mtp, QsaMtpSwaPush, QSA_PREP_FLAG_MTP_SLAB,
};
use crate::next_gen_runtime::qwen4_sampling_ops::{
    funnel_topk_grid_x, record_funnel_pass2_topk_lb, record_sample_logits_f32,
    record_spec_verify_reject_and_kv_rollback, SampleLogitsPush, SpecVerifyRejectPush,
    StochasticSamplingParams, QWEN4_SAMPLING_LOCAL_X, VERIFY_MODE_COUPLED, VERIFY_MODE_TREE_POINT,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Maximum MTP speculative draft tokens proposed per round (`mtp.layers.0`).
pub const MTP_MAX_DRAFT_TOKENS: usize = 3;

/// Fixed KV slot count for `qsa_swa_sink_decode_mtp.comp` (`64` sink + `8,192` power-of-two ring).
pub const MTP_QSA_SLAB_SLOTS: u32 = 8_256;

/// Leading attention-sink token count retained in the `8,256`-slot MTP KV slab.
pub const MTP_QSA_SINK_TOKENS: u32 = 64;

/// Power-of-two sliding-window ring size inside the `8,256`-slot MTP KV slab.
pub const MTP_QSA_RING_SLOTS: u32 = 8_192;

/// Default sliding-window attend span for draft-only `qsa_swa_sink_decode_mtp.comp`.
pub const MTP_QSA_WINDOW_TOKENS: u32 = 1_024;

/// FormatId for `nvidia--` per-expert `F8_E4M3` MTP experts (`Fp8E4M3SevenOctaveSplitDraft`).
pub const MTP_EXPERT_FP8_FORMAT_ID: u32 = 14;

/// Default suffix-lookup capacity (tokens) when constructing [`Qwen4SpecBackbone`].
pub const DEFAULT_SUFFIX_CAPACITY_TOKENS: usize = 4_096;

/// Default minimum suffix match length for [`SuffixDrafter`].
pub const DEFAULT_SUFFIX_MIN_MATCH: usize = 3;

/// Default maximum suffix match length for [`SuffixDrafter`].
pub const DEFAULT_SUFFIX_MAX_MATCH: usize = 32;

/// Default relative throughput margin (`3%`) for [`DraftPolicy`] source switching.
pub const DEFAULT_POLICY_MARGIN_PPM: u64 = 30_000;

/// Selected execution format for `mtp.layers.0.mlp.experts`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MtpExpertBackend {
    /// `dealignai--`: fused `BF16` expert tensors (`down_proj` / `gate_up_proj`).
    FusedBf16,
    /// `nvidia--`: per-expert `F8_E4M3` compressed in `FormatId 14` (`128x128` scales).
    Fp8Format14 { format_id: u32 },
    /// No MTP layer weights available; speculative drafting falls back to n-gram/suffix only.
    Unavailable,
}

impl MtpExpertBackend {
    /// Classify MTP expert backend directly from parsed checkpoint config metadata.
    pub const fn from_layout(layout: Qwen4MtpExpertLayout) -> Self {
        match layout {
            Qwen4MtpExpertLayout::FusedBf16 => Self::FusedBf16,
            Qwen4MtpExpertLayout::PerExpertFp8Block128 => Self::Fp8Format14 {
                format_id: MTP_EXPERT_FP8_FORMAT_ID,
            },
            Qwen4MtpExpertLayout::Unknown => Self::Unavailable,
        }
    }

    /// Returns `true` when `mtp.layers.0` expert weights can execute draft steps.
    #[inline]
    pub const fn is_available(self) -> bool {
        !matches!(self, Self::Unavailable)
    }
}

/// Configuration for `mtp.layers.0` draft steps reusing the fixed `8,256`-slot SWA+sink slab.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpDraftConfig {
    pub expert_backend: MtpExpertBackend,
    pub max_draft_tokens: usize,
    pub slab_slots: u32,
    pub sink_tokens: u32,
    pub window_tokens: u32,
    pub prep_slab_flags: u32,
}

impl MtpDraftConfig {
    /// Construct a validated MTP config from checkpoint expert layout.
    pub const fn from_layout(layout: Qwen4MtpExpertLayout) -> Self {
        let backend = MtpExpertBackend::from_layout(layout);
        let max_draft = if backend.is_available() {
            MTP_MAX_DRAFT_TOKENS
        } else {
            0
        };
        Self {
            expert_backend: backend,
            max_draft_tokens: max_draft,
            slab_slots: MTP_QSA_SLAB_SLOTS,
            sink_tokens: MTP_QSA_SINK_TOKENS,
            window_tokens: MTP_QSA_WINDOW_TOKENS,
            prep_slab_flags: QSA_PREP_FLAG_MTP_SLAB,
        }
    }

    /// Validate slab geometry (`sink + ring <= slab_slots`) and draft bound (`<= 3`).
    pub fn validate(&self) -> Result<(), String> {
        if self.max_draft_tokens > MTP_MAX_DRAFT_TOKENS {
            return Err(format!(
                "MtpDraftConfig max_draft_tokens={} exceeds {MTP_MAX_DRAFT_TOKENS}",
                self.max_draft_tokens
            ));
        }
        if self.slab_slots < self.sink_tokens {
            return Err(format!(
                "MtpDraftConfig slab_slots={} < sink_tokens={}",
                self.slab_slots, self.sink_tokens
            ));
        }
        if self.slab_slots == MTP_QSA_SLAB_SLOTS
            && self.sink_tokens.saturating_add(MTP_QSA_RING_SLOTS) != MTP_QSA_SLAB_SLOTS
        {
            return Err("MtpDraftConfig sink + ring mismatch against 8,256-slot slab".to_string());
        }
        if let MtpExpertBackend::Fp8Format14 { format_id } = self.expert_backend {
            if format_id != MTP_EXPERT_FP8_FORMAT_ID {
                return Err(format!(
                    "MtpDraftConfig unexpected FP8 format_id={format_id} (expected {MTP_EXPERT_FP8_FORMAT_ID})"
                ));
            }
        }
        Ok(())
    }

    /// Build exact `16 B` push constants for `qsa_swa_sink_decode_mtp.comp`.
    #[inline]
    pub const fn swa_push(&self, pos: u32, flags: u32) -> QsaMtpSwaPush {
        QsaMtpSwaPush {
            pos,
            sink_tokens: self.sink_tokens,
            window_tokens: self.window_tokens,
            flags,
        }
    }
}

/// Bindings required to record one `mtp.layers.0` SWA+sink attention draft step (`9` SSBOs).
#[derive(Clone, Copy, Debug)]
pub struct MtpDraftBindings {
    /// `[q, qg, k_codes, k_sb, k_s2, v_codes, v_sb, v_s2, out]`.
    pub qsa_swa_bindings: [BufferBinding; 9],
}

/// Descriptor of one recorded `mtp.layers.0` draft step for the caller's FFN/LM-head dispatch.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpDraftStepPlan {
    pub expert_backend: MtpExpertBackend,
    pub pos: u32,
    pub step_idx: usize,
    pub swa_push: QsaMtpSwaPush,
}

/// Record one `mtp.layers.0` SWA+sink attention draft step on the fixed `8,256`-slot slab.
/// Caller runs the `mtp.layers.0` MoE FFN using [`MtpDraftStepPlan::expert_backend`] (`BF16` for
/// `dealignai--`, `FP8 FormatId 14` for `nvidia--`) and feeds the resulting logits/tokens back into
/// [`Qwen4SpecBackbone::build_verify_tree`].
pub fn record_mtp_draft_step(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    cfg: &MtpDraftConfig,
    bindings: &MtpDraftBindings,
    pos: u32,
    step_idx: usize,
    swa_flags: u32,
) -> Result<MtpDraftStepPlan, String> {
    if !cfg.expert_backend.is_available() {
        return Err("record_mtp_draft_step called with unavailable MTP backend".to_string());
    }
    if step_idx >= cfg.max_draft_tokens {
        return Err(format!(
            "record_mtp_draft_step step_idx={step_idx} >= max_draft_tokens={}",
            cfg.max_draft_tokens
        ));
    }
    cfg.validate()?;
    let swa_push = cfg.swa_push(pos, swa_flags);
    record_qsa_swa_sink_decode_mtp(ctx, recorder, &bindings.qsa_swa_bindings, swa_push)?;
    Ok(MtpDraftStepPlan {
        expert_backend: cfg.expert_backend,
        pos,
        step_idx,
        swa_push,
    })
}

/// One candidate draft emitted by an `mtp.layers.0` step (optional top-2 fork hint in Q30).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MtpCandidate {
    pub primary_token: u32,
    pub primary_prob_q30: u32,
    pub runner_up_token: Option<u32>,
    pub runner_up_prob_q30: u32,
}

/// Full speculative drafting configuration for [`Qwen4SpecBackbone`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Qwen4SpecConfig {
    pub max_verify_window: usize,
    pub stop_tokens: TreeStopTokens,
    pub control_tokens: ControlTokenConfig,
    pub mtp: MtpDraftConfig,
    pub suffix_min_match: usize,
    pub suffix_max_match: usize,
    pub suffix_capacity_tokens: usize,
    pub long_ngram_sets: usize,
    pub greedy_think_clamp: bool,
    pub policy_margin_ppm: u64,
}

impl Qwen4SpecConfig {
    /// Construct a checkpoint-parameterized speculative config (`M <= 8`, `K <= 3` MTP).
    pub const fn new(
        vocab_size: u32,
        eos_token_id: u32,
        chat_end_token_id: Option<i32>,
        mtp_layout: Qwen4MtpExpertLayout,
    ) -> Self {
        let mut control = ControlTokenConfig::generic(vocab_size as i32);
        control.eos_token = Some(eos_token_id as i32);
        control.im_end_token = chat_end_token_id;
        Self {
            max_verify_window: MAX_SPEC_TREE_NODES,
            stop_tokens: TreeStopTokens {
                eos_id: eos_token_id as i32,
                chat_end_id: chat_end_token_id,
            },
            control_tokens: control,
            mtp: MtpDraftConfig::from_layout(mtp_layout),
            suffix_min_match: DEFAULT_SUFFIX_MIN_MATCH,
            suffix_max_match: DEFAULT_SUFFIX_MAX_MATCH,
            suffix_capacity_tokens: DEFAULT_SUFFIX_CAPACITY_TOKENS,
            long_ngram_sets: DEFAULT_LONG_NGRAM_SETS,
            greedy_think_clamp: true,
            policy_margin_ppm: DEFAULT_POLICY_MARGIN_PPM,
        }
    }
}

/// Outcome of planning one speculative verification round (`M <= 8`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4SpecPlan {
    pub tree: SpecTree,
    pub policy_pick: DraftPick,
    pub used_mtp_count: usize,
    pub used_ngram_count: usize,
    pub used_top2_fork: bool,
    pub suffix_match_len: usize,
    pub batch_tokens_u32: Vec<u32>,
    pub prev_tokens_per_tok: Vec<[i64; 2]>,
}

/// Pure-integer outcome of verifying a [`SpecTree`] in either greedy or stochastic mode.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4VerifyCommit {
    pub n_accepted_drafts: usize,
    pub n_positions_advanced: u32,
    pub emitted_tokens: Vec<u32>,
    pub next_root_token: u32,
    pub hit_stop_token: bool,
    pub acc_pack: i32,
    pub rejected_primary_parent: i32,
    pub rejected_primary_tok: i32,
    pub rejected_primary_was_top1: bool,
}

/// Bindings for the `S6` GPU stochastic sampling & rollback pipeline.
#[derive(Clone, Copy, Debug)]
pub struct Qwen4SamplingGpuBindings {
    pub draft_logits: BufferBinding,
    pub weight_buf1: BufferBinding,
    pub act_norms: BufferBinding,
    pub survivor_buf: BufferBinding,
    pub raw_logits: BufferBinding,
    pub logit_bias: BufferBinding,
    pub seen_bitmap: BufferBinding,
    pub recent_counts: BufferBinding,
    pub target_probs_q30: BufferBinding,
    pub draft_probs_q30: BufferBinding,
    pub tree_children: BufferBinding,
    pub summary: BufferBinding,
    pub spec_control_buf: BufferBinding,
}

/// Cohesive coordinator wiring all Strata speculative decoding modules (`ngram_drafter`,
/// `spec_tree`, `draft_policy`, `qwen4_sampling_ops`, and `mtp.layers.0` SWA+sink hooks).
pub struct Qwen4SpecBackbone {
    config: Qwen4SpecConfig,
    suffix_drafter: SuffixDrafter,
    ngram_drafter: Nvfp4NgramDrafter,
    policy: DraftPolicy,
    sampling: StochasticSamplingParams,
    history_i32: Vec<i32>,
    prompt_len: usize,
}

impl Qwen4SpecBackbone {
    /// Construct a new speculative decoding backbone ready for `reset()` + prompt ingestion.
    pub fn new(config: Qwen4SpecConfig, sampling: StochasticSamplingParams) -> Result<Self, String> {
        config.mtp.validate()?;
        sampling.validate()?;
        let max_win = config.max_verify_window.clamp(1, MAX_SPEC_TREE_NODES);
        let cfg = Qwen4SpecConfig {
            max_verify_window: max_win,
            ..config
        };
        let suffix_drafter = SuffixDrafter::new(
            cfg.suffix_min_match,
            cfg.suffix_max_match,
            cfg.suffix_capacity_tokens,
        );
        let ngram_drafter = Nvfp4NgramDrafter::new(NgramDrafterConfig {
            control_tokens: cfg.control_tokens,
            greedy_think_clamp: cfg.greedy_think_clamp,
            long_ngram_sets: cfg.long_ngram_sets,
        });
        let policy = DraftPolicy::new(max_win, cfg.policy_margin_ppm);
        Ok(Self {
            config: cfg,
            suffix_drafter,
            ngram_drafter,
            policy,
            sampling,
            history_i32: Vec::with_capacity(cfg.suffix_capacity_tokens),
            prompt_len: 0,
        })
    }

    #[inline]
    pub fn config(&self) -> &Qwen4SpecConfig {
        &self.config
    }

    #[inline]
    pub fn mtp_config(&self) -> &MtpDraftConfig {
        &self.config.mtp
    }

    #[inline]
    pub fn sampling_params(&self) -> &StochasticSamplingParams {
        &self.sampling
    }

    #[inline]
    pub fn set_sampling_params(&mut self, sampling: StochasticSamplingParams) -> Result<(), String> {
        sampling.validate()?;
        self.sampling = sampling;
        Ok(())
    }

    #[inline]
    pub fn history_i32(&self) -> &[i32] {
        &self.history_i32
    }

    /// Clear sequence state at the start of a new generation request.
    pub fn reset(&mut self) {
        self.suffix_drafter.reset();
        self.ngram_drafter.clear_rejections();
        self.history_i32.clear();
        self.prompt_len = 0;
    }

    /// Ingest the committed prompt tokens once before generation begins.
    pub fn ingest_prompt(&mut self, prompt_ids: &[u32]) {
        self.reset();
        self.prompt_len = prompt_ids.len();
        self.append_committed(prompt_ids);
    }

    /// Append newly committed tokens (prompt or accepted decode prefix) to both drafters.
    pub fn append_committed(&mut self, tokens: &[u32]) {
        if tokens.is_empty() {
            return;
        }
        let start = self.history_i32.len();
        self.history_i32
            .extend(tokens.iter().map(|&t| t as i32));
        self.suffix_drafter.append(&self.history_i32[start..]);
    }

    /// Snapshot calibrated n-gram drafter state for deterministic checkpoint resume.
    #[inline]
    pub fn snapshot_drafter(&self) -> DrafterSnapshot {
        self.ngram_drafter.snapshot()
    }

    /// Restore calibrated n-gram drafter state from a snapshot.
    #[inline]
    pub fn restore_drafter(&mut self, snap: &DrafterSnapshot) {
        self.ngram_drafter.restore(snap);
    }

    /// Update the calibrated drafter with the target model's latest top-1 confidence (in `ppm`).
    #[inline]
    pub fn observe_target_confidence_ppm(&mut self, prob_ppm: u64, margin_ppm: u64) {
        self.ngram_drafter
            .observe_target_confidence_ppm(prob_ppm, margin_ppm);
    }

    /// Record a rejected candidate token into `Nvfp4NgramDrafter`'s online rejection table.
    #[inline]
    pub fn record_rejection(&mut self, prev2: i32, prev1: i32, bad_cand: i32) {
        self.ngram_drafter.record_rejection(prev2, prev1, bad_cand);
    }

    /// Convenience wrapper matching `record_mtp_draft_step` using this backbone's config.
    pub fn record_mtp_draft_step(
        &self,
        ctx: &NextGenVulkanContext,
        recorder: &mut NextGenCommandRecorder<'_>,
        bindings: &MtpDraftBindings,
        pos: u32,
        step_idx: usize,
        swa_flags: u32,
    ) -> Result<MtpDraftStepPlan, String> {
        record_mtp_draft_step(
            ctx,
            recorder,
            &self.config.mtp,
            bindings,
            pos,
            step_idx,
            swa_flags,
        )
    }

    /// Plan one speculative verification batch (`M <= max_verify_window <= 8`):
    /// - Optionally starts with `K <= 3` `mtp.layers.0` candidates.
    /// - Applies the pure-integer bimodal top-2 fork gate ([`should_stop_linear_and_fork_top2_q30`]).
    /// - Extends or competes via [`Nvfp4NgramDrafter`] (`extend_draft` / `draft`) and
    ///   [`SuffixDrafter`] (`propose_after`), gated by [`DraftPolicy`].
    /// - Packs DFS [`SpecTree`] descriptors (`packed_depths`, `anc_pack`, `gdn_*_pack`).
    pub fn build_verify_tree<P: TokenTextProvider>(
        &mut self,
        cur_tok: u32,
        prev_tokens: [i64; 2],
        mtp_candidates: &[MtpCandidate],
        max_new_drafts: usize,
        text_provider: &P,
    ) -> Qwen4SpecPlan {
        let cap_drafts = max_new_drafts.min(self.config.max_verify_window.saturating_sub(1));
        let cur_i32 = cur_tok as i32;
        let is_greedy = self.sampling.is_pure_greedy();
        let has_mtp = self.config.mtp.expert_backend.is_available() && !mtp_candidates.is_empty();

        let mut tree = SpecTree::new();
        tree.init_root(cur_i32, prev_tokens[0] as i32, prev_tokens[1] as i32);

        let mut used_mtp_count = 0usize;
        let mut used_ngram_count = 0usize;
        let mut used_top2_fork = false;
        let mut suffix_match_len = 0usize;
        let mut policy_pick = DraftPick {
            use_lookup: false,
            window_size: 1,
        };

        if cap_drafts > 0 {
            let mut primary_chain: Vec<i32> = Vec::with_capacity(cap_drafts);
            let mut fork_sibling: Option<i32> = None;

            if has_mtp {
                let first = mtp_candidates[0];
                let mtp_limit = self.config.mtp.max_draft_tokens.min(cap_drafts);
                let fork_now = should_stop_linear_and_fork_top2_q30(
                    first.primary_prob_q30,
                    first.runner_up_prob_q30,
                );
                if fork_now {
                    if let Some(alt) = first.runner_up_token {
                        let alt_i32 = alt as i32;
                        if alt_i32 != first.primary_token as i32
                            && !self.config.stop_tokens.is_stop(alt_i32)
                        {
                            fork_sibling = Some(alt_i32);
                        }
                    }
                }
                if !self.config.stop_tokens.is_stop(first.primary_token as i32) {
                    primary_chain.push(first.primary_token as i32);
                    if !fork_now {
                        for cand in mtp_candidates.iter().skip(1).take(mtp_limit.saturating_sub(1)) {
                            let tok_i32 = cand.primary_token as i32;
                            if self.config.stop_tokens.is_stop(tok_i32) {
                                break;
                            }
                            primary_chain.push(tok_i32);
                        }
                    }
                }
                used_mtp_count = primary_chain.len();
            }

            // Probe SuffixDrafter (pending = [cur_tok, primary_chain...]) for match length.
            let mut pending = Vec::with_capacity(1 + primary_chain.len());
            pending.push(cur_i32);
            pending.extend_from_slice(&primary_chain);
            let mut suffix_out = Vec::with_capacity(cap_drafts);
            let suffix_written = self
                .suffix_drafter
                .propose_after(&pending, cap_drafts, &mut suffix_out);
            suffix_match_len = self.suffix_drafter.last_match();

            if used_mtp_count > 0 && fork_sibling.is_none() {
                let mtp_win = 1 + used_mtp_count;
                let max_total = cap_drafts;
                let p_mtp_ppm = ((mtp_candidates[0].primary_prob_q30 as u64)
                    .saturating_mul(PROB_SCALE_PPM))
                    / (SPEC_Q30_ONE as u64);
                let chain_budget = self.policy.chain(
                    mtp_win,
                    p_mtp_ppm,
                    suffix_written,
                    suffix_match_len,
                );
                let avail_total = (used_mtp_count + chain_budget).min(max_total);
                if avail_total > used_mtp_count {
                    let ext = self.ngram_drafter.extend_draft(
                        cur_i32,
                        self.prompt_len,
                        &self.history_i32,
                        true,
                        &mut primary_chain,
                        avail_total,
                        is_greedy,
                        text_provider,
                    );
                    if ext > 0 {
                        used_ngram_count = ext;
                    } else if suffix_written > 0 {
                        let take = chain_budget.min(suffix_written).min(max_total - used_mtp_count);
                        primary_chain.extend_from_slice(&suffix_out[..take]);
                        used_ngram_count = take;
                    }
                }
                policy_pick = DraftPick {
                    use_lookup: used_ngram_count > 0,
                    window_size: 1 + primary_chain.len(),
                };
            } else if used_mtp_count == 0 {
                // Pure n-gram / SuffixDrafter round (no MTP candidates available).
                let mut ngram_out = Vec::with_capacity(cap_drafts);
                self.ngram_drafter.draft(
                    cur_i32,
                    self.prompt_len,
                    &self.history_i32,
                    true,
                    false,
                    is_greedy,
                    text_provider,
                    &mut ngram_out,
                );
                if ngram_out.is_empty() && suffix_written > 0 {
                    ngram_out.extend_from_slice(&suffix_out[..suffix_written]);
                }
                let lookup_len = ngram_out.len().min(cap_drafts);
                policy_pick = self.policy.choose(1, lookup_len, suffix_match_len);
                let take = if policy_pick.use_lookup {
                    policy_pick.window_size.saturating_sub(1).min(lookup_len)
                } else {
                    // Always allow verified suffix drafts when SuffixDrafter found an exact match
                    // and policy hasn't vetoed after warm-up measurements.
                    lookup_len
                };
                if take > 0 {
                    primary_chain.extend_from_slice(&ngram_out[..take]);
                    used_ngram_count = take;
                    policy_pick = DraftPick {
                        use_lookup: true,
                        window_size: 1 + take,
                    };
                }
            } else {
                policy_pick = DraftPick {
                    use_lookup: false,
                    window_size: 1 + used_mtp_count + usize::from(fork_sibling.is_some()),
                };
            }

            // Build DFS SpecTree with root 0 -> primary chain + optional top-2 fork sibling.
            let mut parent = 0usize;
            for (idx, &tok_i32) in primary_chain.iter().enumerate() {
                let kind = if idx < used_mtp_count {
                    SpecTreeNodeKind::MtpPrimary
                } else {
                    SpecTreeNodeKind::LookupPrimary
                };
                match tree.add_node(parent, tok_i32, kind, true, self.config.stop_tokens) {
                    Some(node_idx) => parent = node_idx,
                    None => break,
                }
            }
            if let Some(alt_i32) = fork_sibling {
                if tree
                    .add_node(
                        0,
                        alt_i32,
                        SpecTreeNodeKind::MtpSibling,
                        false,
                        self.config.stop_tokens,
                    )
                    .is_some()
                {
                    used_top2_fork = true;
                }
            }
        }

        tree.finalize_packs();

        let n_nodes = tree.node_count;
        let mut batch_tokens_u32 = Vec::with_capacity(n_nodes);
        let mut prev_tokens_per_tok = Vec::with_capacity(n_nodes);
        for node in 0..n_nodes {
            batch_tokens_u32.push(tree.tokens[node] as u32);
            prev_tokens_per_tok.push([tree.ple_prev0[node] as i64, tree.ple_prev1[node] as i64]);
        }

        Qwen4SpecPlan {
            tree,
            policy_pick,
            used_mtp_count,
            used_ngram_count,
            used_top2_fork,
            suffix_match_len,
            batch_tokens_u32,
            prev_tokens_per_tok,
        }
    }

    /// Convenience helper using [`EmptyTokenTextProvider`] when decoded token text is unavailable.
    pub fn build_verify_tree_no_text(
        &mut self,
        cur_tok: u32,
        prev_tokens: [i64; 2],
        mtp_candidates: &[MtpCandidate],
        max_new_drafts: usize,
    ) -> Qwen4SpecPlan {
        self.build_verify_tree(
            cur_tok,
            prev_tokens,
            mtp_candidates,
            max_new_drafts,
            &EmptyTokenTextProvider,
        )
    }

    /// Verify a greedy [`SpecTree`] against target top-1 predictions, clamp immediately after
    /// the first EOS/stop token, and update online policy + drafter statistics in pure integer math.
    pub fn verify_and_observe_greedy(
        &mut self,
        plan: &Qwen4SpecPlan,
        target_top1_tokens: &[u32],
        round_us: u64,
    ) -> Qwen4VerifyCommit {
        let top1_i32: Vec<i32> = target_top1_tokens.iter().map(|&t| t as i32).collect();
        let res: TreeVerifyResult = plan.tree.verify_greedy(&top1_i32);

        let mut raw_emitted: Vec<i32> = Vec::with_capacity(res.n_accepted + 1);
        raw_emitted.extend_from_slice(&res.accepted_toks[..res.n_accepted]);
        if res.bonus_tok != SPEC_TOKEN_NULL {
            raw_emitted.push(res.bonus_tok);
        }
        let clamped_len = clamp_accepted_prefix_at_eos(&raw_emitted, self.config.stop_tokens);
        let hit_stop = clamped_len > 0
            && self
                .config
                .stop_tokens
                .is_stop(raw_emitted[clamped_len - 1]);
        let emitted_tokens: Vec<u32> = raw_emitted[..clamped_len]
            .iter()
            .map(|&t| t as u32)
            .collect();
        let n_accepted_drafts = res.n_accepted.min(clamped_len);
        let n_adv = clamped_len.max(1) as u32;
        let next_root_token = emitted_tokens.last().copied().unwrap_or(0);

        // Feed online rejection & timing observations strictly in integer math.
        if res.rejected_primary_tok != SPEC_TOKEN_NULL && res.rejected_primary_parent >= 0 {
            let p_idx = res.rejected_primary_parent as usize;
            if p_idx < plan.tree.node_count {
                let prev2 = plan.tree.ple_prev1[p_idx];
                let prev1 = plan.tree.tokens[p_idx];
                self.ngram_drafter
                    .record_rejection(prev2, prev1, res.rejected_primary_tok);
            }
        }
        let drafted_total = (plan.used_mtp_count + plan.used_ngram_count) as i32;
        self.ngram_drafter.observe_step(
            drafted_total,
            n_accepted_drafts as i32,
            round_us,
            res.rejected_primary_was_top1,
        );
        if plan.used_mtp_count > 0 && plan.used_ngram_count > 0 {
            self.policy.observe_chain(
                1 + plan.used_mtp_count,
                plan.used_ngram_count,
                n_accepted_drafts,
                plan.suffix_match_len,
                round_us,
            );
        } else {
            self.policy.observe(
                plan.policy_pick.use_lookup,
                plan.policy_pick.window_size,
                n_accepted_drafts,
                plan.suffix_match_len,
                round_us,
            );
        }

        Qwen4VerifyCommit {
            n_accepted_drafts,
            n_positions_advanced: n_adv,
            emitted_tokens,
            next_root_token,
            hit_stop_token: hit_stop,
            acc_pack: res.acc_pack,
            rejected_primary_parent: res.rejected_primary_parent,
            rejected_primary_tok: res.rejected_primary_tok,
            rejected_primary_was_top1: res.rejected_primary_was_top1,
        }
    }

    /// Verify one coupled linear draft token using exact `u64` Q30 Leviathan/Chen rejection (`L6`).
    #[inline]
    pub fn verify_coupled_step_q30(
        &self,
        draft_tok: usize,
        target_p_q30: &[u32],
        draft_q_q30: &[u32],
        u_accept_q30: u32,
        u_resid_q30: u32,
    ) -> (bool, usize) {
        verify_coupled_q30(draft_tok, target_p_q30, draft_q_q30, u_accept_q30, u_resid_q30)
    }

    /// Verify children of `cur_node` using exact without-replacement Q30 point-mass cascade (`L6`).
    #[inline]
    pub fn verify_tree_cascade_step_q30(
        &self,
        tree: &SpecTree,
        cur_node: usize,
        target_p_q30: &[u32],
        u_accepts_q30: &[u32],
        u_bonus_q30: u32,
    ) -> (Option<usize>, usize) {
        tree.verify_sampled_cascade(cur_node, target_p_q30, u_accepts_q30, u_bonus_q30)
    }

    /// Normalize non-negative Q30 weights to sum identically to `2^30` (`L6`).
    #[inline]
    pub fn normalize_q30(&self, weights_q30: &[u32], argmax_idx: usize) -> Vec<u32> {
        normalize_weights_q30(weights_q30, argmax_idx)
    }

    /// Pack up to `8` `u16` embedding-cache slots into `(slots_lo, slots_hi)` `i64` words.
    #[inline]
    pub fn pack_tree_embed_slots(&self, slots: &[u16]) -> (i64, i64) {
        pack_embed_slots(slots)
    }

    /// Record the `S6` GPU stochastic verify + rollback pipeline (`funnel_pass2_topk_lb`,
    /// `sample_logits_f32`, `spec_verify_reject_and_kv_rollback`).
    #[allow(clippy::too_many_arguments)]
    pub fn record_gpu_sampling_and_verify(
        &self,
        ctx: &NextGenVulkanContext,
        recorder: &mut NextGenCommandRecorder<'_>,
        bindings: &Qwen4SamplingGpuBindings,
        vocab_size: u32,
        n_tokens: u32,
        out_row_stride_u32: u32,
        slot_stride_u32: u32,
        funnel_norms_word_off: u32,
        sample_push: &SampleLogitsPush,
        verify_push: &SpecVerifyRejectPush,
    ) -> Result<u32, String> {
        record_funnel_pass2_topk_lb(
            ctx,
            recorder,
            bindings.draft_logits,
            bindings.weight_buf1,
            bindings.act_norms,
            bindings.survivor_buf,
            bindings.spec_control_buf,
            vocab_size,
            n_tokens,
            out_row_stride_u32,
            slot_stride_u32,
            funnel_norms_word_off,
            self.sampling.top_k,
        )?;
        record_sample_logits_f32(
            ctx,
            recorder,
            bindings.raw_logits,
            bindings.logit_bias,
            bindings.seen_bitmap,
            bindings.recent_counts,
            bindings.target_probs_q30,
            bindings.summary,
            sample_push,
            n_tokens,
        )?;
        record_spec_verify_reject_and_kv_rollback(
            ctx,
            recorder,
            bindings.target_probs_q30,
            bindings.draft_probs_q30,
            bindings.tree_children,
            bindings.seen_bitmap,
            bindings.spec_control_buf,
            verify_push,
        )?;
        Ok(funnel_topk_grid_x(vocab_size, QWEN4_SAMPLING_LOCAL_X))
    }

    /// Select the GPU verification mode constant (`VERIFY_MODE_COUPLED` vs `VERIFY_MODE_TREE_POINT`).
    #[inline]
    pub fn gpu_verify_mode(tree: &SpecTree) -> u32 {
        if tree.is_linear_chain() {
            VERIFY_MODE_COUPLED
        } else {
            VERIFY_MODE_TREE_POINT
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_VOCAB: u32 = 1_024;
    const TEST_EOS: u32 = 999;

    fn make_backbone(layout: Qwen4MtpExpertLayout) -> Qwen4SpecBackbone {
        let cfg = Qwen4SpecConfig::new(TEST_VOCAB, TEST_EOS, Some(998), layout);
        Qwen4SpecBackbone::new(cfg, StochasticSamplingParams::default()).unwrap()
    }

    #[test]
    fn mtp_backend_classification_and_slab_validation() {
        let bf16 = MtpDraftConfig::from_layout(Qwen4MtpExpertLayout::FusedBf16);
        assert_eq!(bf16.expert_backend, MtpExpertBackend::FusedBf16);
        assert_eq!(bf16.max_draft_tokens, MTP_MAX_DRAFT_TOKENS);
        assert!(bf16.validate().is_ok());

        let fp8 = MtpDraftConfig::from_layout(Qwen4MtpExpertLayout::PerExpertFp8Block128);
        assert_eq!(
            fp8.expert_backend,
            MtpExpertBackend::Fp8Format14 {
                format_id: MTP_EXPERT_FP8_FORMAT_ID
            }
        );
        assert_eq!(fp8.slab_slots, 8_256);
        assert_eq!(fp8.sink_tokens + MTP_QSA_RING_SLOTS, 8_256);
        assert!(fp8.validate().is_ok());
        assert_eq!(fp8.swa_push(42, 0).pos, 42);

        let none = MtpDraftConfig::from_layout(Qwen4MtpExpertLayout::Unknown);
        assert!(!none.expert_backend.is_available());
        assert_eq!(none.max_draft_tokens, 0);
        assert!(none.validate().is_ok());

        let mut bad = fp8;
        bad.max_draft_tokens = 4;
        assert!(bad.validate().is_err());
    }

    #[test]
    fn suffix_and_ngram_drafting_verify_and_eos_clamp() {
        let mut backbone = make_backbone(Qwen4MtpExpertLayout::Unknown);
        // Repeated pattern ending in [10, 11, 12] -> [20, 21, 22, 23].
        let prompt = [1, 2, 10, 11, 12, 20, 21, 22, 23, 30, 10, 11];
        backbone.ingest_prompt(&prompt);

        let plan = backbone.build_verify_tree_no_text(12, [10, 11], &[], 4);
        assert!(plan.used_ngram_count >= 1);
        assert!(plan.tree.node_count >= 2 && plan.tree.node_count <= MAX_SPEC_TREE_NODES);
        assert_eq!(plan.batch_tokens_u32[0], 12);
        assert_eq!(plan.batch_tokens_u32[1], 20);
        assert_eq!(
            Qwen4SpecBackbone::gpu_verify_mode(&plan.tree),
            VERIFY_MODE_COUPLED
        );

        // Target agrees on 20, then predicts EOS (999) instead of 21.
        let mut preds = vec![999u32; plan.tree.node_count];
        preds[0] = 20;
        let commit = backbone.verify_and_observe_greedy(&plan, &preds, 5_000);
        assert_eq!(commit.n_accepted_drafts, 1);
        assert_eq!(commit.emitted_tokens, vec![20, 999]);
        assert!(commit.hit_stop_token);
        assert_eq!(commit.next_root_token, 999);
    }

    #[test]
    fn mtp_bimodal_top2_fork_and_tree_cascade_exact() {
        let mut backbone = make_backbone(Qwen4MtpExpertLayout::FusedBf16);
        backbone.ingest_prompt(&[1, 2, 3, 4, 5, 6, 7, 8]);

        // q0 = 0.50, q1 = 0.30 -> q1 >= 0.20, q0+q1 >= 0.55, q0 < 0.65 => bimodal fork!
        let mtp = [
            MtpCandidate {
                primary_token: 42,
                primary_prob_q30: SPEC_Q30_ONE / 2,
                runner_up_token: Some(77),
                runner_up_prob_q30: (SPEC_Q30_ONE / 10) * 3,
            },
            MtpCandidate {
                primary_token: 55,
                primary_prob_q30: SPEC_Q30_ONE,
                runner_up_token: None,
                runner_up_prob_q30: 0,
            },
        ];
        let plan = backbone.build_verify_tree_no_text(8, [6, 7], &mtp, 6);
        assert!(plan.used_top2_fork);
        assert_eq!(plan.used_mtp_count, 1);
        assert_eq!(plan.tree.node_count, 3);
        assert_eq!(
            Qwen4SpecBackbone::gpu_verify_mode(&plan.tree),
            VERIFY_MODE_TREE_POINT
        );

        // Greedy verify accepts the top-2 sibling 77 and emits bonus 88.
        let commit = backbone.verify_and_observe_greedy(&plan, &[77, 0, 88], 4_000);
        assert_eq!(commit.n_accepted_drafts, 1);
        assert_eq!(commit.emitted_tokens, vec![77, 88]);
        assert!(!commit.hit_stop_token);

        // Coupled Q30 self-check: p == q always accepts.
        let p = backbone.normalize_q30(&[50, 30, 20], 0);
        let (acc, tok) = backbone.verify_coupled_step_q30(1, &p, &p, SPEC_Q30_ONE - 1, 0);
        assert!(acc);
        assert_eq!(tok, 1);

        // Tree cascade Q30 exact check on root's forked children {42, 77}.
        let mut weights = vec![1u32; 80];
        weights[42] = 40;
        weights[77] = 35;
        let tp = backbone.normalize_q30(&weights, 42);
        let (hit, chosen) =
            backbone.verify_tree_cascade_step_q30(&plan.tree, 0, &tp, &[0, 0], 0);
        assert!(hit.is_some());
        assert_eq!(chosen, 42);
    }

    #[test]
    fn mtp_chains_with_suffix_extension_up_to_window() {
        let mut backbone = make_backbone(Qwen4MtpExpertLayout::PerExpertFp8Block128);
        // Repeat a 12-token prefix so `SuffixDrafter` hits bucket 2 (`match_len >= 12`)
        // and `DraftPolicy::chain` approves extending after the MTP draft token `12`.
        let prompt = [
            1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 99, 1, 2, 3, 4, 5, 6, 7, 8, 9,
            10,
        ];
        backbone.ingest_prompt(&prompt);

        let mtp = [MtpCandidate {
            primary_token: 12,
            primary_prob_q30: (SPEC_Q30_ONE / 10) * 9,
            runner_up_token: None,
            runner_up_prob_q30: SPEC_Q30_ONE / 20,
        }];
        let plan = backbone.build_verify_tree_no_text(11, [9, 10], &mtp, 5);
        assert_eq!(plan.used_mtp_count, 1);
        assert!(plan.suffix_match_len >= 12);
        assert!(plan.used_ngram_count >= 1);
        assert!(plan.tree.node_count <= MAX_SPEC_TREE_NODES);
        assert_eq!(plan.batch_tokens_u32[1], 12);
        assert_eq!(plan.batch_tokens_u32[2], 13);

        // Drafter snapshot/restore round-trip works cleanly.
        let snap = backbone.snapshot_drafter();
        backbone.restore_drafter(&snap);
    }
}
