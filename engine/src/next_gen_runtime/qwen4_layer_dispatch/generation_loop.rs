// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `Qwen4RuntimeState` greedy decode, speculative verify/commit, logits readout, and
//! free-running greedy & GPU-stochastic generation loops
//! (`engine/src/next_gen_runtime/qwen4_layer_dispatch/generation_loop.rs`).
//!
//! Ordered top-to-bottom:
//! 1. Shared pure-Rust helpers (`qwen4_stochastic_max_draft_k`, `Qwen4SpecEnvConfig`,
//!    `validate_prompt_bounds`, `advance_prev_pair`, `verify_linear_greedy_prefix`,
//!    `emit_tokens_stream`).
//! 2. Single-step decode & logits readout (`decode_next_token_greedy`,
//!    `decode_verify_and_commit_greedy`, `decode_next_token_logits`).
//! 3. Streaming & non-streaming greedy generation (`prefill_and_generate_greedy_stream`,
//!    `prefill_and_generate_greedy`) with shared MTP / Format-10 / `SpecTree` helpers.
//! 4. Unified GPU-resident stochastic generation (`ensure_stochastic_sampling_state`,
//!    `sample_and_commit_n1_from_logits_buf`, `prefill_and_generate_with_sampling`).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `super::{forward_pass, spec_and_hc, state_loader}`,
//!        `crate::common::sampling_config`,
//!        `crate::next_gen_runtime::{qwen4_hybrid_moe, qwen4_spec_decode, speculative_burst, stochastic_sampling}`.

use super::Qwen4RuntimeState;
use crate::common::sampling_config::SamplingParams;
use crate::next_gen_runtime::abi::SpecControlState;
use crate::next_gen_runtime::qwen4_hybrid_moe::{Qwen4MoeStepStats, QWEN4_SPEC_MAX_N};
use crate::next_gen_runtime::qwen4_spec_decode::{
    Qwen4SpecBackbone, Qwen4SpecConfig, Qwen4SpecPlan, MTP_MAX_DRAFT_TOKENS,
};
use crate::next_gen_runtime::speculative_burst::SpecControlBuffers;
use crate::next_gen_runtime::stochastic_sampling::{
    initialize_stochastic_request_on_gpu, record_sample_logits,
    record_spec_verify_reject_and_kv_rollback, record_spec_verify_reject_and_kv_rollback_tree,
    SampleLogitsPushConstants, SamplerEmitMode, SamplerInputDtype, StochasticSamplingScratch,
    StochasticTreeVerifyPushConstants, StochasticVerifyPushConstants,
};
use crate::next_gen_runtime::vulkan_context::BufferBinding;
use crate::runtime::model_runner::FinishReason;
use bytemuck::cast_slice;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

// ============================================================================
// 1. Shared Pure-Rust Generation & Speculative Helpers (`Core Rule 2`)
// ============================================================================

/// Clamp `qwen4_exp` lazy stochastic Q30 scratch depth strictly to `QWEN4_SPEC_MAX_N - 1` (`7`,
/// `~14.9 MiB` VRAM instead of `127` / `253.2 MiB`), bounded by `max_batch_n - 1`.
#[inline]
pub(super) fn qwen4_stochastic_max_draft_k(max_batch_n: u32) -> u32 {
    (QWEN4_SPEC_MAX_N as u32)
        .saturating_sub(1)
        .min(max_batch_n.saturating_sub(1))
}

/// Environment-configured speculative batch and drafting limits shared by greedy and stochastic loops.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Qwen4SpecEnvConfig {
    spec_max_n: usize,
    fmt10_burst_k: usize,
    mtp_draft_k: usize,
}

impl Qwen4SpecEnvConfig {
    fn from_env(max_batch_n: u32) -> Self {
        let cap_n = QWEN4_SPEC_MAX_N.min((max_batch_n as usize).max(1));
        let spec_max_n = std::env::var("BITLOCK_QWEN4_SPEC_N")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(cap_n)
            .clamp(1, cap_n);
        let fmt10_burst_k = std::env::var("BITLOCK_QWEN4_FORMAT10_BURST")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(spec_max_n.saturating_sub(1));
        let mtp_draft_k = std::env::var("BITLOCK_QWEN4_MTP_K")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(0)
            .min(MTP_MAX_DRAFT_TOKENS)
            .min(spec_max_n.saturating_sub(1));
        Self {
            spec_max_n,
            fmt10_burst_k,
            mtp_draft_k,
        }
    }
}

/// Validate `1 <= prompt_len <= max_seq_len` so prefill never indexes `cos_sin_buf` OOB.
#[inline]
pub(super) fn validate_prompt_bounds(prompt_len: usize, max_seq_len: u32) -> Result<(), String> {
    if prompt_len == 0 {
        return Err("prompt_ids cannot be empty".to_string());
    }
    if prompt_len > max_seq_len as usize {
        return Err(format!(
            "qwen4_exp prompt_ids length ({prompt_len}) exceeds max_seq_len ({max_seq_len})"
        ));
    }
    Ok(())
}

/// Shift the 2-token PLE n-gram history window `[prev0, prev1]` across committed input tokens.
#[inline]
pub(super) fn advance_prev_pair(mut prev: [i64; 2], committed_inputs: &[u32]) -> [i64; 2] {
    for &tok in committed_inputs {
        prev = [prev[1], tok as i64];
    }
    prev
}

/// Verify a linear speculative batch `verify_tokens = [cur_tok, draft_1, ..., draft_k]` against
/// target greedy `preds[0..=k]`, clamping at the first EOS in `eos_token_ids`.
/// Returns `(emitted_tokens, n_positions_advanced)` where `emitted_tokens.len() == n_positions_advanced`.
pub(super) fn verify_linear_greedy_prefix(
    verify_tokens: &[u32],
    preds: &[u32],
    eos_token_ids: &[u32],
) -> (Vec<u32>, usize) {
    debug_assert!(!verify_tokens.is_empty() && preds.len() >= verify_tokens.len());
    let mut emitted = Vec::with_capacity(verify_tokens.len());
    let first_pred = preds[0];
    emitted.push(first_pred);
    let mut n_accept = 1usize;
    if !eos_token_ids.contains(&first_pred) {
        for i in 0..(verify_tokens.len() - 1) {
            if preds[i] == verify_tokens[i + 1] {
                n_accept += 1;
                let bonus = preds[i + 1];
                emitted.push(bonus);
                if eos_token_ids.contains(&bonus) {
                    break;
                }
            } else {
                break;
            }
        }
    }
    (emitted, n_accept)
}

/// Emit `tokens` into `generated` and `on_token`, enforcing `target`, `eos_token_ids` (including
/// emitting the matching EOS token with `FinishReason::Stop`), and `cancel_flag`.
/// Returns `Some(reason)` when generation must stop immediately, or `None` to continue.
pub(super) fn emit_tokens_stream<F>(
    tokens: &[u32],
    target: usize,
    eos_token_ids: &[u32],
    cancel_flag: Option<&AtomicBool>,
    generated: &mut Vec<u32>,
    on_token: &mut F,
) -> Option<FinishReason>
where
    F: FnMut(u32) -> bool,
{
    for &tok in tokens {
        if generated.len() >= target {
            return Some(FinishReason::Length);
        }
        generated.push(tok);
        let keep_going = on_token(tok);
        if eos_token_ids.contains(&tok) {
            return Some(FinishReason::Stop);
        }
        if !keep_going || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Some(FinishReason::Abort);
        }
    }
    if generated.len() >= target {
        Some(FinishReason::Length)
    } else {
        None
    }
}

/// Build a `SpecTree` plan when `max_draft > 0` and the drafter proposes at least 1 candidate
/// within `spec_max_n`, returning `None` to fall back to `N = 1`.
fn plan_spec_tree_if_beneficial(
    spec: &mut Qwen4SpecBackbone,
    cur_tok: u32,
    prev: [i64; 2],
    max_draft: usize,
    spec_max_n: usize,
) -> Option<Qwen4SpecPlan> {
    if max_draft == 0 {
        return None;
    }
    let plan = spec.build_verify_tree_no_text(cur_tok, prev, &[], max_draft);
    let n_nodes = plan.batch_tokens_u32.len();
    (n_nodes > 1 && n_nodes <= spec_max_n).then_some(plan)
}

/// Build `SampleLogitsPushConstants` for `qwen4_exp` dense `FP32` logits rows (`Core Rule 2`).
#[inline]
fn build_qwen4_sample_logits_pc(
    vocab_size: u32,
    sampling_ctrl_word_off: u32,
    raw_base_word_off: u32,
    q30_base_word_off: u32,
    draft_step: u32,
) -> SampleLogitsPushConstants {
    SampleLogitsPushConstants {
        vocab_size,
        raw_row_stride_u32: vocab_size,
        raw_base_word_off,
        q30_row_stride_u32: vocab_size,
        q30_base_word_off,
        sampling_ctrl_word_off,
        out_token_word_off: 0,
        draft_step,
        target_seq_pos_plus_one: 0,
    }
}

/// Format-10 / MTP linear-verify helper building `verify_tokens = [cur_tok, drafts...]` and
/// aligned 2-token PLE history windows.
fn build_linear_verify_inputs(
    cur_tok: u32,
    prev: [i64; 2],
    drafts: &[u32],
) -> (Vec<u32>, Vec<[i64; 2]>) {
    let mut verify_tokens = Vec::with_capacity(1 + drafts.len());
    let mut verify_prevs = Vec::with_capacity(1 + drafts.len());
    let mut d_cur = cur_tok;
    let mut d_prev = prev;
    verify_tokens.push(d_cur);
    verify_prevs.push(d_prev);
    for &dt in drafts {
        d_prev = [d_prev[1], d_cur as i64];
        d_cur = dt;
        verify_tokens.push(d_cur);
        verify_prevs.push(d_prev);
    }
    (verify_tokens, verify_prevs)
}

impl Qwen4RuntimeState {
    // ========================================================================
    // 2. Single-Step Decode & Logits Readout
    // ========================================================================

    /// Execute one greedy single-token decode step across all `48` layers (`PLE` at `l == 1`).
    pub fn decode_next_token_greedy(
        &mut self,
        token_id: u32,
        prev_tokens: [i64; 2],
        kv_pos: u32,
    ) -> Result<u32, String> {
        let preds = self.decode_batch_forward(&[token_id], &[prev_tokens], kv_pos, false)?;
        Ok(preds[0])
    }

    /// Execute speculative batch verify (`tokens = [cur, draft_1, ..., draft_{N-1}]`, `N <= QWEN4_SPEC_MAX_N`),
    /// verify exact greedy matches, and rollback/commit GDN + PLE state strictly to `n_accept` (`0` drift).
    /// Returns `(accepted_tokens_including_bonus, n_positions_advanced)`.
    pub fn decode_verify_and_commit_greedy(
        &mut self,
        tokens: &[u32],
        prev_tokens_per_tok: &[[i64; 2]],
        kv_pos: u32,
    ) -> Result<(Vec<u32>, u32), String> {
        let n_tok = tokens.len();
        if n_tok == 0 || n_tok > QWEN4_SPEC_MAX_N {
            return Err(format!(
                "decode_verify_and_commit_greedy: invalid n_tok={n_tok} (1..={QWEN4_SPEC_MAX_N})"
            ));
        }
        if n_tok == 1 {
            let tok = self.decode_next_token_greedy(tokens[0], prev_tokens_per_tok[0], kv_pos)?;
            return Ok((vec![tok], 1));
        }
        let preds = self.decode_batch_forward(tokens, prev_tokens_per_tok, kv_pos, true)?;
        let (accepted, n_accept) = verify_linear_greedy_prefix(tokens, &preds, &[]);
        self.commit_gdn_ple_prefix(kv_pos, n_accept as u32)?;
        Ok((accepted, n_accept as u32))
    }

    /// Execute one single-token decode step across all `48` layers and return `(argmax_id, logits_f32)`.
    /// Used by `transformer_runner.rs` strictly for `return_first_logits` and diagnostic traces
    /// (stochastic sampling runs `100%` GPU-resident inside `prefill_and_generate_with_sampling`
    /// with `0` full-vocabulary D2H downloads).
    pub fn decode_next_token_logits(
        &mut self,
        token_id: u32,
        prev_tokens: [i64; 2],
        kv_pos: u32,
    ) -> Result<(u32, Vec<f32>), String> {
        let tok_out = self.decode_next_token_greedy(token_id, prev_tokens, kv_pos)?;
        let lg_bytes = self.ctx.download_from_device(
            &self.logits_buf,
            0,
            self.config.vocab_size as usize * 4,
        )?;
        let logits: Vec<f32> = cast_slice::<u8, f32>(&lg_bytes).to_vec();
        Ok((tok_out, logits))
    }

    // ========================================================================
    // 3. Streaming & Non-Streaming Greedy Generation
    // ========================================================================

    /// Execute a linear greedy verify batch (`MTP` or `FormatId 10`), commit GDN/PLE state to the
    /// accepted prefix, and return `(emitted_tokens, n_positions_advanced)`.
    fn verify_and_commit_linear_greedy_batch(
        &mut self,
        spec: &mut Qwen4SpecBackbone,
        verify_tokens: &[u32],
        verify_prevs: &[[i64; 2]],
        pos: u32,
        eos_token_ids: &[u32],
    ) -> Result<(Vec<u32>, usize), String> {
        let preds = self.decode_batch_forward_mode(verify_tokens, verify_prevs, pos, true, false)?;
        let (emitted, n_accept) = verify_linear_greedy_prefix(verify_tokens, &preds, eos_token_ids);
        self.commit_gdn_ple_prefix(pos, n_accept as u32)?;
        spec.append_committed(&verify_tokens[..n_accept]);
        Ok((emitted, n_accept))
    }

    /// Run one Format-10 Mode-A greedy draft burst (`K` steps), restore pre-burst GDN/PLE state,
    /// and verify all `K + 1` tokens in one exact Verify batch.
    fn run_format10_greedy_burst(
        &mut self,
        spec: &mut Qwen4SpecBackbone,
        cur_tok: u32,
        prev: [i64; 2],
        pos: u32,
        k_draft: usize,
        eos_token_ids: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>, usize), String> {
        let (saved_parities, saved_ple_head) = self.snapshot_burst_state()?;
        let mut draft_tokens = Vec::with_capacity(k_draft + 1);
        let mut draft_prevs = Vec::with_capacity(k_draft + 1);
        let mut d_cur = cur_tok;
        let mut d_prev = prev;
        for step_i in 0..k_draft {
            draft_tokens.push(d_cur);
            draft_prevs.push(d_prev);
            let pred = self.decode_batch_forward_mode(
                &[d_cur],
                &[d_prev],
                pos + step_i as u32,
                false,
                true,
            )?[0];
            d_prev = [d_prev[1], d_cur as i64];
            d_cur = pred;
            if eos_token_ids.contains(&pred) {
                break;
            }
        }
        draft_tokens.push(d_cur);
        draft_prevs.push(d_prev);
        self.restore_burst_state(&saved_parities, saved_ple_head)?;
        let (emitted, n_accept) = self.verify_and_commit_linear_greedy_batch(
            spec,
            &draft_tokens,
            &draft_prevs,
            pos,
            eos_token_ids,
        )?;
        Ok((draft_tokens, emitted, n_accept))
    }

    /// Log hybrid MoE & speculative decode summary counters after greedy generation.
    fn finish_greedy_summary(
        &mut self,
        generated_len: usize,
        steps: u64,
        total_accepted: u64,
        spec_max_n: usize,
        decode_ms: f64,
    ) {
        if let Some(prof_path) = std::env::var_os("BITLOCK_QWEN4_PROFILE_PATH") {
            let _ = self.hybrid_moe.save_profile(prof_path);
        }
        let tail_ms = self.hybrid_moe.take_step_stats();
        let mut ms = self.trace_stats_accum;
        ms.vram_hits += tail_ms.vram_hits;
        ms.cpu_cold_evals += tail_ms.cpu_cold_evals;
        ms.swaps_promoted += tail_ms.swaps_promoted;
        ms.disk_fallback_layers += tail_ms.disk_fallback_layers;
        ms.cold_cpu_us += tail_ms.cold_cpu_us;
        ms.hot_wait_us += tail_ms.hot_wait_us;
        ms.swap_us += tail_ms.swap_us;
        let tot = ms.vram_hits + ms.cpu_cold_evals;
        let hit_pct = if tot > 0 { (ms.vram_hits * 100) / tot } else { 0 };
        let mean_acc = if steps > 0 {
            total_accepted as f64 / steps as f64
        } else {
            0.0
        };
        let decode_steps = generated_len.saturating_sub(1);
        let tok_s = if decode_ms > 0.0 && decode_steps > 0 {
            (decode_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        let gen_f = generated_len.max(1) as f64;
        eprintln!(
            "[qwen4_spec_summary] gen={} steps={} spec_max_n={} mean_accept={:.2} decode_tok_s={:.3} swaps={} swaps_skipped_busy={} hit_pct={hit_pct}% cold_cpu_ms_per_tok={:.1} hot_wait_ms_per_tok={:.1} swap_ms_per_tok={:.1}",
            generated_len,
            steps,
            spec_max_n,
            mean_acc,
            tok_s,
            ms.swaps_promoted,
            self.hybrid_moe.swaps_skipped_busy,
            (ms.cold_cpu_us as f64 / 1000.0) / gen_f,
            (ms.hot_wait_us as f64 / 1000.0) / gen_f,
            (ms.swap_us as f64 / 1000.0) / gen_f,
        );
    }

    /// Streaming greedy generation loop backed by [`Qwen4SpecBackbone`]
    /// (`SuffixDrafter` + `Nvfp4NgramDrafter` + `SpecTree` + `MTP` + `FormatId 10` bursts).
    /// Honors caller `eos_token_ids` (`&[]` for `--ignore-eos`, multi-EOS stop lists, emitting the
    /// stopping EOS token with `FinishReason::Stop`) and returns
    /// `(generated, prefill_ms, decode_ms, finish_reason)` strictly in milliseconds.
    pub fn prefill_and_generate_greedy_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        validate_prompt_bounds(prompt_ids.len(), self.max_seq_len)?;
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Length));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Abort));
        }
        self.reset_state()?;
        let _ = self.hybrid_moe.take_step_stats();
        self.trace_stats_accum = Qwen4MoeStepStats::default();

        let env_cfg = Qwen4SpecEnvConfig::from_env(self.max_batch_n);
        let use_mtp = env_cfg.mtp_draft_k > 0 && self.mtp_state.is_some();
        let spec_cfg = Qwen4SpecConfig::from_eos_list(
            self.config.vocab_size,
            eos_token_ids,
            self.mtp_expert_layout,
        );
        let mut spec = Qwen4SpecBackbone::new(spec_cfg, SamplingParams::greedy())?;
        spec.ingest_prompt(prompt_ids);

        let mut prev: [i64; 2] = [-1, -1];
        let mut first_tok = 0u32;
        let t_pre = Instant::now();
        for (idx, &tok) in prompt_ids.iter().enumerate() {
            first_tok = self.decode_next_token_greedy(tok, prev, idx as u32)?;
            prev = [prev[1], tok as i64];
        }
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), prefill_ms, 0.0, FinishReason::Abort));
        }

        let target = max_new_tokens as usize;
        let mut generated = Vec::with_capacity(target);
        if let Some(reason) = emit_tokens_stream(
            &[first_tok],
            target,
            eos_token_ids,
            cancel_flag,
            &mut generated,
            &mut on_token,
        ) {
            return Ok((generated, prefill_ms, 0.0, reason));
        }

        let _ = self.hybrid_moe.take_step_stats();
        self.trace_stats_accum = Qwen4MoeStepStats::default();
        let t_dec = Instant::now();
        let mut cur_tok = first_tok;
        let mut pos = prompt_ids.len() as u32;
        let mut last_hidden_slot = 0usize;
        let mut steps = 0u64;
        let mut total_accepted = 0u64;
        let mut finish_reason = FinishReason::Length;

        while generated.len() < target {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                finish_reason = FinishReason::Abort;
                break;
            }
            if pos >= self.max_seq_len {
                finish_reason = FinishReason::Length;
                break;
            }
            let remaining = target - generated.len();
            let room = self.max_seq_len.saturating_sub(pos + 1) as usize;
            let max_draft = (env_cfg.spec_max_n - 1)
                .min(remaining.saturating_sub(1))
                .min(room);

            if use_mtp && max_draft > 0 {
                let k_draft = env_cfg.mtp_draft_k.min(max_draft);
                let drafts = self.draft_mtp_chain(cur_tok, pos, last_hidden_slot, k_draft)?;
                let (verify_tokens, verify_prevs) = build_linear_verify_inputs(cur_tok, prev, &drafts);
                let (emitted_round, n_accept) = self.verify_and_commit_linear_greedy_batch(
                    &mut spec,
                    &verify_tokens,
                    &verify_prevs,
                    pos,
                    eos_token_ids,
                )?;
                prev = advance_prev_pair(prev, &verify_tokens[..n_accept]);
                cur_tok = *emitted_round.last().unwrap_or(&cur_tok);
                last_hidden_slot = n_accept.saturating_sub(1);
                pos += n_accept as u32;
                steps += 1;
                total_accepted += n_accept as u64;
                if let Some(reason) = emit_tokens_stream(
                    &emitted_round,
                    target,
                    eos_token_ids,
                    cancel_flag,
                    &mut generated,
                    &mut on_token,
                ) {
                    finish_reason = reason;
                    break;
                }
                continue;
            }

            if env_cfg.fmt10_burst_k > 0 && max_draft > 0 {
                let k_draft = env_cfg.fmt10_burst_k.min(max_draft);
                let (draft_tokens, emitted_round, n_accept) = self.run_format10_greedy_burst(
                    &mut spec,
                    cur_tok,
                    prev,
                    pos,
                    k_draft,
                    eos_token_ids,
                )?;
                prev = advance_prev_pair(prev, &draft_tokens[..n_accept]);
                cur_tok = *emitted_round.last().unwrap_or(&cur_tok);
                last_hidden_slot = n_accept.saturating_sub(1);
                pos += n_accept as u32;
                steps += 1;
                total_accepted += n_accept as u64;
                if let Some(reason) = emit_tokens_stream(
                    &emitted_round,
                    target,
                    eos_token_ids,
                    cancel_flag,
                    &mut generated,
                    &mut on_token,
                ) {
                    finish_reason = reason;
                    break;
                }
                continue;
            }

            if let Some(plan) =
                plan_spec_tree_if_beneficial(&mut spec, cur_tok, prev, max_draft, env_cfg.spec_max_n)
            {
                let n_nodes = plan.batch_tokens_u32.len();
                let round_t0 = Instant::now();
                let snap = spec.snapshot_drafter();
                let preds = self.decode_batch_forward_tree(
                    &plan.batch_tokens_u32,
                    &plan.prev_tokens_per_tok,
                    pos,
                    &plan.tree.depths[..n_nodes],
                    &plan.tree.parents[..n_nodes],
                )?;
                let round_us = round_t0.elapsed().as_micros() as u64;
                let commit = spec.verify_and_observe_greedy(&plan, &preds, round_us);
                let n_adv_us = (commit.n_positions_advanced as usize).min(n_nodes);
                if n_adv_us == 0 {
                    spec.restore_drafter(&snap);
                    return Err("spec verify returned n_adv=0".to_string());
                }
                self.commit_gdn_ple_prefix(pos, n_adv_us as u32)?;
                spec.append_committed(&plan.batch_tokens_u32[..n_adv_us]);
                prev = advance_prev_pair(prev, &plan.batch_tokens_u32[..n_adv_us]);
                cur_tok = commit
                    .emitted_tokens
                    .last()
                    .copied()
                    .unwrap_or(commit.next_root_token);
                last_hidden_slot = n_adv_us.saturating_sub(1);
                pos += n_adv_us as u32;
                steps += 1;
                total_accepted += n_adv_us as u64;
                if let Some(reason) = emit_tokens_stream(
                    &commit.emitted_tokens,
                    target,
                    eos_token_ids,
                    cancel_flag,
                    &mut generated,
                    &mut on_token,
                ) {
                    finish_reason = reason;
                    break;
                }
                if commit.hit_stop_token {
                    finish_reason = FinishReason::Stop;
                    break;
                }
            } else {
                let next_tok = self.decode_next_token_greedy(cur_tok, prev, pos)?;
                spec.append_committed(&[cur_tok]);
                prev = advance_prev_pair(prev, &[cur_tok]);
                cur_tok = next_tok;
                last_hidden_slot = 0;
                pos += 1;
                steps += 1;
                total_accepted += 1;
                if let Some(reason) = emit_tokens_stream(
                    &[next_tok],
                    target,
                    eos_token_ids,
                    cancel_flag,
                    &mut generated,
                    &mut on_token,
                ) {
                    finish_reason = reason;
                    break;
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        self.finish_greedy_summary(
            generated.len(),
            steps,
            total_accepted,
            env_cfg.spec_max_n,
            decode_ms,
        );
        Ok((generated, prefill_ms, decode_ms, finish_reason))
    }

    /// Non-streaming greedy generation returning `(generated_tokens, decode_tok_s)`.
    pub fn prefill_and_generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
    ) -> Result<(Vec<u32>, f64), String> {
        let eos = self.config.special_tokens.eos_token_id;
        let (generated, _prefill_ms, decode_ms, _reason) = self.prefill_and_generate_greedy_stream(
            prompt_ids,
            max_new_tokens,
            &[eos],
            None,
            |_| true,
        )?;
        let decode_steps = generated.len().saturating_sub(1);
        let tok_s = if decode_ms > 0.0 && decode_steps > 0 {
            (decode_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        Ok((generated, tok_s))
    }

    // ========================================================================
    // 4. Unified GPU-Resident Stochastic Generation
    // ========================================================================

    /// Lazily allocate GPU stochastic sampling control/scratch buffers for `qwen4_exp`
    /// (`0` VRAM overhead on pure-greedy execution; clamped to `QWEN4_SPEC_MAX_N - 1 = 7` / `~14.9 MiB`).
    fn ensure_stochastic_sampling_state(&mut self) -> Result<(), String> {
        let vocab = self.config.vocab_size;
        if self.stochastic_spec_bufs.is_none() {
            let (bufs, _) = SpecControlBuffers::allocate_with_sampling_tail(
                &self.ctx,
                self.max_seq_len,
                0,
                vocab,
                false,
            )?;
            self.stochastic_spec_bufs = Some(bufs);
        }
        if self.stochastic_scratch.is_none() {
            let max_draft_k = qwen4_stochastic_max_draft_k(self.max_batch_n);
            let scratch = StochasticSamplingScratch::allocate(&self.ctx, vocab, max_draft_k, None)?;
            self.stochastic_scratch = Some(scratch);
        }
        if self.stochastic_tree_children_buf.is_none() {
            self.stochastic_tree_children_buf =
                Some(self.ctx.allocator.alloc_device_buffer(256)?);
        }
        if self.stochastic_draft_pos_buf.is_none() {
            self.stochastic_draft_pos_buf = Some(self.ctx.allocator.alloc_device_buffer(256)?);
        }
        Ok(())
    }

    /// Sample and commit a single `N = 1` token from `self.logits_buf` entirely on GPU
    /// (`sample_logits_f32_verify_q30` + `spec_verify_reject_and_kv_rollback(k = 0)`),
    /// returning `(sampled_tok, eos_hit)` via the `160 B` coherent `host_shadow` (`0` full-vocab D2H).
    fn sample_and_commit_n1_from_logits_buf(&mut self, kv_pos_before: u32) -> Result<(u32, bool), String> {
        let vocab = self.config.vocab_size;
        let spec_bufs = self
            .stochastic_spec_bufs
            .as_mut()
            .ok_or_else(|| "qwen4 stochastic_spec_bufs not initialized".to_string())?;
        let init_state = SpecControlState::new_after_prefill(kv_pos_before, 0, 0);
        spec_bufs.initialize(&self.ctx, &init_state)?;

        let spec_bufs = self.stochastic_spec_bufs.as_ref().unwrap();
        let scratch = self.stochastic_scratch.as_ref().unwrap();
        let spec_binding = BufferBinding::whole(&spec_bufs.device_buf);
        let sample_pc =
            build_qwen4_sample_logits_pc(vocab, spec_bufs.sampling_ctrl_word_off, 0, 0, 0);
        let verify_pc = StochasticVerifyPushConstants {
            vocab_size: vocab,
            row_stride_u32: vocab,
            burst_draft_k: 0,
            max_ring_tokens: spec_bufs.max_output_tokens,
            sampling_ctrl_word_off: spec_bufs.sampling_ctrl_word_off,
            threshold_cfg_packed: 0,
            gdn_conv_parity_word_off: 0,
            reserved_zero: 0,
        };
        let mut rec = self.ctx.begin_recording(true)?;
        record_sample_logits(
            &self.ctx,
            &mut rec,
            SamplerInputDtype::Fp32,
            None,
            SamplerEmitMode::VerifyQ30,
            BufferBinding::whole(&self.logits_buf),
            scratch.logit_bias_binding(),
            scratch.recent_counts_binding(),
            BufferBinding::whole(&scratch.target_probs_q30_buf),
            spec_binding,
            None,
            &sample_pc,
            1,
        )?;
        record_spec_verify_reject_and_kv_rollback(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&scratch.target_probs_q30_buf),
            None,
            scratch.recent_counts_binding(),
            None,
            spec_bufs,
            &verify_pc,
        )?;
        let cmd = rec.finish()?;
        self.ctx.submit_and_wait(&cmd)?;
        let shadow = spec_bufs.read_shadow()?;
        Ok((shadow.draft_tokens[0], shadow.eos_hit != 0))
    }

    /// Execute one coupled Format-10 self-speculative stochastic burst on GPU, returning
    /// `(draft_tokens, emitted_tokens, emitted_count, eos_hit)`.
    fn run_format10_stochastic_burst(
        &mut self,
        cur_tok: u32,
        prev: [i64; 2],
        pos: u32,
        k_draft: usize,
    ) -> Result<(Vec<u32>, Vec<u32>, u32, bool), String> {
        let vocab = self.config.vocab_size;
        let (saved_parities, saved_ple_head) = self.snapshot_burst_state()?;
        let mut draft_tokens = Vec::with_capacity(k_draft + 1);
        let mut draft_prevs = Vec::with_capacity(k_draft + 1);
        let mut d_cur = cur_tok;
        let mut d_prev = prev;
        let init_burst_state = SpecControlState::new_after_prefill(pos, cur_tok, k_draft as u32);
        self.stochastic_spec_bufs
            .as_mut()
            .unwrap()
            .initialize(&self.ctx, &init_burst_state)?;
        let draft_pos_buf_ref = self.stochastic_draft_pos_buf.as_ref().unwrap();
        self.ctx
            .upload_into_device(draft_pos_buf_ref, 0, bytemuck::bytes_of(&pos))?;

        for step_i in 0..k_draft {
            draft_tokens.push(d_cur);
            draft_prevs.push(d_prev);
            self.decode_batch_logits_only_mode(
                &[d_cur],
                &[d_prev],
                pos + step_i as u32,
                false,
                true,
            )?;
            let spec_bufs = self.stochastic_spec_bufs.as_ref().unwrap();
            let scratch = self.stochastic_scratch.as_ref().unwrap();
            let draft_pos_buf = self.stochastic_draft_pos_buf.as_ref().unwrap();
            let sample_pc = build_qwen4_sample_logits_pc(
                vocab,
                spec_bufs.sampling_ctrl_word_off,
                0,
                (step_i as u32).saturating_mul(vocab),
                step_i as u32,
            );
            let mut rec = self.ctx.begin_recording(true)?;
            record_sample_logits(
                &self.ctx,
                &mut rec,
                SamplerInputDtype::Fp32,
                None,
                SamplerEmitMode::DraftDrawAndQ30,
                BufferBinding::whole(&self.logits_buf),
                scratch.logit_bias_binding(),
                scratch.recent_counts_binding(),
                BufferBinding::whole(&scratch.draft_probs_q30_buf),
                BufferBinding::whole(&spec_bufs.device_buf),
                Some(BufferBinding::whole(draft_pos_buf)),
                &sample_pc,
                1,
            )?;
            spec_bufs.record_copy_state_to_host_shadow_slot(&mut rec, 0);
            let cmd = rec.finish()?;
            self.ctx.submit_and_wait(&cmd)?;
            let draft_tok = spec_bufs.read_shadow()?.draft_tokens[1 + step_i];
            d_prev = [d_prev[1], d_cur as i64];
            d_cur = draft_tok;
        }
        draft_tokens.push(d_cur);
        draft_prevs.push(d_prev);
        self.restore_burst_state(&saved_parities, saved_ple_head)?;
        self.decode_batch_logits_only_mode(&draft_tokens, &draft_prevs, pos, true, false)?;

        let spec_bufs = self.stochastic_spec_bufs.as_ref().unwrap();
        let scratch = self.stochastic_scratch.as_ref().unwrap();
        let verify_sample_pc =
            build_qwen4_sample_logits_pc(vocab, spec_bufs.sampling_ctrl_word_off, 0, 0, 0);
        let verify_pc = StochasticVerifyPushConstants {
            vocab_size: vocab,
            row_stride_u32: vocab,
            burst_draft_k: k_draft as u32,
            max_ring_tokens: spec_bufs.max_output_tokens,
            sampling_ctrl_word_off: spec_bufs.sampling_ctrl_word_off,
            threshold_cfg_packed: 0,
            gdn_conv_parity_word_off: 0,
            reserved_zero: 0,
        };
        let mut rec = self.ctx.begin_recording(true)?;
        record_sample_logits(
            &self.ctx,
            &mut rec,
            SamplerInputDtype::Fp32,
            None,
            SamplerEmitMode::VerifyQ30,
            BufferBinding::whole(&self.logits_buf),
            scratch.logit_bias_binding(),
            scratch.recent_counts_binding(),
            BufferBinding::whole(&scratch.target_probs_q30_buf),
            BufferBinding::whole(&spec_bufs.device_buf),
            None,
            &verify_sample_pc,
            (k_draft + 1) as u32,
        )?;
        record_spec_verify_reject_and_kv_rollback(
            &self.ctx,
            &mut rec,
            BufferBinding::whole(&scratch.target_probs_q30_buf),
            Some(BufferBinding::whole(&scratch.draft_probs_q30_buf)),
            scratch.recent_counts_binding(),
            None,
            spec_bufs,
            &verify_pc,
        )?;
        let cmd = rec.finish()?;
        self.ctx.submit_and_wait(&cmd)?;
        let shadow = spec_bufs.read_shadow()?;
        let emitted_cnt = shadow.generated_count.min((k_draft + 1) as u32);
        let emitted_toks = if emitted_cnt > 0 {
            spec_bufs.download_output_tokens(&self.ctx, emitted_cnt)?
        } else {
            Vec::new()
        };
        Ok((draft_tokens, emitted_toks, emitted_cnt, shadow.eos_hit != 0))
    }

    /// Execute one GPU `SpecTree` stochastic verification round using `plan.tree.{depths,parents}`,
    /// returning `(accepted_in_tokens, emitted_round, hit_eos_round)`.
    fn run_spec_tree_stochastic_round(
        &mut self,
        plan: &Qwen4SpecPlan,
        pos: u32,
        remaining_tokens: usize,
        eos_token_ids: &[u32],
    ) -> Result<(Vec<u32>, Vec<u32>, bool), String> {
        let vocab = self.config.vocab_size;
        let n_nodes = plan.batch_tokens_u32.len();
        self.decode_batch_logits_only_tree(
            &plan.batch_tokens_u32,
            &plan.prev_tokens_per_tok,
            pos,
            &plan.tree.depths[..n_nodes],
            &plan.tree.parents[..n_nodes],
        )?;

        let mut cur_node = 0usize;
        let mut emitted_round: Vec<u32> = Vec::with_capacity(n_nodes);
        let mut accepted_in_tokens: Vec<u32> = Vec::with_capacity(n_nodes);
        let mut hit_eos_round = false;
        loop {
            accepted_in_tokens.push(plan.batch_tokens_u32[cur_node]);
            let mut child_nodes: Vec<usize> = Vec::new();
            let mut child_tokens: Vec<u32> = Vec::new();
            for cand_node in (cur_node + 1)..n_nodes {
                if plan.tree.parents[cand_node] == cur_node as i32 {
                    child_nodes.push(cand_node);
                    child_tokens.push(plan.batch_tokens_u32[cand_node]);
                }
            }
            let step_pos = pos + (emitted_round.len() as u32);
            let init_step = SpecControlState::new_after_prefill(step_pos, 0, 0);
            self.stochastic_spec_bufs
                .as_mut()
                .unwrap()
                .initialize(&self.ctx, &init_step)?;
            let child_count = child_tokens.len().min(16) as u32;
            if child_count > 0 {
                let tree_buf = self.stochastic_tree_children_buf.as_ref().unwrap();
                self.ctx.upload_into_device(
                    tree_buf,
                    0,
                    cast_slice(&child_tokens[..child_count as usize]),
                )?;
            }
            let spec_bufs = self.stochastic_spec_bufs.as_ref().unwrap();
            let scratch = self.stochastic_scratch.as_ref().unwrap();
            let tree_buf = self.stochastic_tree_children_buf.as_ref().unwrap();
            let sample_pc = build_qwen4_sample_logits_pc(
                vocab,
                spec_bufs.sampling_ctrl_word_off,
                (cur_node as u32).saturating_mul(vocab),
                0,
                0,
            );
            let tree_pc = StochasticTreeVerifyPushConstants {
                vocab_size: vocab,
                child_count,
                max_ring_tokens: spec_bufs.max_output_tokens,
                sampling_ctrl_word_off: spec_bufs.sampling_ctrl_word_off,
                gdn_conv_parity_word_off: 0,
                target_row_word_off: 0,
                tree_children_word_off: 0,
                reserved_zero: 0,
            };
            let mut vrec = self.ctx.begin_recording(true)?;
            record_sample_logits(
                &self.ctx,
                &mut vrec,
                SamplerInputDtype::Fp32,
                None,
                SamplerEmitMode::VerifyQ30,
                BufferBinding::whole(&self.logits_buf),
                scratch.logit_bias_binding(),
                scratch.recent_counts_binding(),
                BufferBinding::whole(&scratch.target_probs_q30_buf),
                BufferBinding::whole(&spec_bufs.device_buf),
                None,
                &sample_pc,
                1,
            )?;
            record_spec_verify_reject_and_kv_rollback_tree(
                &self.ctx,
                &mut vrec,
                BufferBinding::whole(&scratch.target_probs_q30_buf),
                BufferBinding::whole(tree_buf),
                scratch.recent_counts_binding(),
                None,
                spec_bufs,
                &tree_pc,
            )?;
            let vcmd = vrec.finish()?;
            self.ctx.submit_and_wait(&vcmd)?;
            let shadow = spec_bufs.read_shadow()?;
            let chosen_tok = shadow.draft_tokens[0];
            emitted_round.push(chosen_tok);
            if shadow.eos_hit != 0 || eos_token_ids.contains(&chosen_tok) {
                hit_eos_round = true;
                break;
            }
            if emitted_round.len() >= remaining_tokens {
                break;
            }
            if shadow.last_accepted != 0 {
                if let Some(pos_in_children) =
                    child_tokens.iter().position(|&t| t == chosen_tok)
                {
                    cur_node = child_nodes[pos_in_children];
                    continue;
                }
            }
            break;
        }
        Ok((accepted_in_tokens, emitted_round, hit_eos_round))
    }

    /// Unified GPU-resident stochastic generation for `qwen4_exp` (`§3.4.4`):
    /// - Zero per-token full-vocabulary PCIe D2H downloads (`4 B` token readback via `host_shadow`).
    /// - Supports `N = 1` steps, `FormatId 10` coupled stochastic bursts (`sample_logits_f32` Draft +
    ///   Verify + `spec_verify_reject_and_kv_rollback`), and `SuffixDrafter` / `Nvfp4NgramDrafter`
    ///   `SpecTree` multi-branch point-mass verification via `spec_verify_reject_and_kv_rollback_tree.comp`.
    #[allow(clippy::too_many_arguments)]
    pub fn prefill_and_generate_with_sampling<F>(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        sampling: &SamplingParams,
        logit_bias: Option<&[(u32, f32)]>,
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<(Vec<u32>, f64, f64, FinishReason), String>
    where
        F: FnMut(u32) -> bool,
    {
        sampling.validate()?;
        validate_prompt_bounds(prompt_ids.len(), self.max_seq_len)?;
        if max_new_tokens == 0 {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Length));
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), 0.0, 0.0, FinishReason::Abort));
        }
        self.reset_state()?;
        self.ensure_stochastic_sampling_state()?;

        let vocab = self.config.vocab_size;
        initialize_stochastic_request_on_gpu(
            &self.ctx,
            self.stochastic_scratch.as_mut().unwrap(),
            self.stochastic_spec_bufs.as_ref().unwrap(),
            prompt_ids,
            sampling,
            logit_bias,
            vocab,
            max_new_tokens.max(1),
            eos_token_ids,
            eos_token_ids.is_empty(),
        )?;

        let env_cfg = Qwen4SpecEnvConfig::from_env(self.max_batch_n);
        let spec_cfg = Qwen4SpecConfig::from_eos_list(vocab, eos_token_ids, self.mtp_expert_layout);
        let mut spec = Qwen4SpecBackbone::new(spec_cfg, *sampling)?;
        spec.ingest_prompt(prompt_ids);

        let mut prev: [i64; 2] = [-1, -1];
        let t_pre = Instant::now();
        for (idx, &tok) in prompt_ids.iter().enumerate() {
            if idx + 1 == prompt_ids.len() {
                self.decode_batch_logits_only_mode(&[tok], &[prev], idx as u32, false, false)?;
            } else {
                let _ = self.decode_next_token_greedy(tok, prev, idx as u32)?;
            }
            prev = [prev[1], tok as i64];
        }
        let (first_tok, first_eos) =
            self.sample_and_commit_n1_from_logits_buf((prompt_ids.len() as u32).saturating_sub(1))?;
        let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok((Vec::new(), prefill_ms, 0.0, FinishReason::Abort));
        }

        let target = max_new_tokens as usize;
        let mut generated = Vec::with_capacity(target);
        if let Some(reason) = emit_tokens_stream(
            &[first_tok],
            target,
            eos_token_ids,
            cancel_flag,
            &mut generated,
            &mut on_token,
        ) {
            return Ok((generated, prefill_ms, 0.0, reason));
        }
        if first_eos {
            return Ok((generated, prefill_ms, 0.0, FinishReason::Stop));
        }

        let mut cur_tok = first_tok;
        let mut pos = prompt_ids.len() as u32;
        let mut finish_reason = FinishReason::Length;
        let t_dec = Instant::now();

        while generated.len() < target {
            if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                finish_reason = FinishReason::Abort;
                break;
            }
            if pos >= self.max_seq_len {
                finish_reason = FinishReason::Length;
                break;
            }
            let remaining = target - generated.len();
            let room = self.max_seq_len.saturating_sub(pos + 1) as usize;
            let max_draft = (env_cfg.spec_max_n - 1)
                .min(remaining.saturating_sub(1))
                .min(room);

            if env_cfg.fmt10_burst_k > 0 && max_draft > 0 {
                let k_draft = env_cfg.fmt10_burst_k.min(max_draft);
                let (draft_tokens, emitted_toks, emitted_cnt, eos_hit) =
                    self.run_format10_stochastic_burst(cur_tok, prev, pos, k_draft)?;
                if emitted_cnt > 0 {
                    self.commit_gdn_ple_prefix(pos, emitted_cnt)?;
                    let n_adv = emitted_toks.len().min(draft_tokens.len());
                    spec.append_committed(&draft_tokens[..n_adv]);
                    prev = advance_prev_pair(prev, &draft_tokens[..n_adv]);
                    cur_tok = *emitted_toks.last().unwrap_or(&cur_tok);
                    pos += emitted_cnt;
                    if let Some(reason) = emit_tokens_stream(
                        &emitted_toks,
                        target,
                        eos_token_ids,
                        cancel_flag,
                        &mut generated,
                        &mut on_token,
                    ) {
                        finish_reason = reason;
                        break;
                    }
                    if eos_hit {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                }
                continue;
            }

            if let Some(plan) =
                plan_spec_tree_if_beneficial(&mut spec, cur_tok, prev, max_draft, env_cfg.spec_max_n)
            {
                let (accepted_in_tokens, emitted_round, hit_eos_round) =
                    self.run_spec_tree_stochastic_round(&plan, pos, remaining, eos_token_ids)?;
                let n_adv = accepted_in_tokens.len() as u32;
                if n_adv > 0 {
                    self.commit_gdn_ple_prefix(pos, n_adv)?;
                    spec.append_committed(&accepted_in_tokens);
                    prev = advance_prev_pair(prev, &accepted_in_tokens);
                    cur_tok = *emitted_round.last().unwrap_or(&cur_tok);
                    pos += n_adv;
                    if let Some(reason) = emit_tokens_stream(
                        &emitted_round,
                        target,
                        eos_token_ids,
                        cancel_flag,
                        &mut generated,
                        &mut on_token,
                    ) {
                        finish_reason = reason;
                        break;
                    }
                    if hit_eos_round {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                }
                continue;
            }

            // Single-token `N = 1` GPU stochastic decode step (`0` full-vocab D2H).
            self.decode_batch_logits_only_mode(&[cur_tok], &[prev], pos, false, false)?;
            let (next_tok, hit_eos) = self.sample_and_commit_n1_from_logits_buf(pos)?;
            spec.append_committed(&[cur_tok]);
            prev = advance_prev_pair(prev, &[cur_tok]);
            cur_tok = next_tok;
            pos += 1;
            if let Some(reason) = emit_tokens_stream(
                &[next_tok],
                target,
                eos_token_ids,
                cancel_flag,
                &mut generated,
                &mut on_token,
            ) {
                finish_reason = reason;
                break;
            }
            if hit_eos {
                finish_reason = FinishReason::Stop;
                break;
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        Ok((generated, prefill_ms, decode_ms, finish_reason))
    }

}

#[cfg(test)]
mod tests {
    use super::super::*;
    use super::{
        advance_prev_pair, emit_tokens_stream, qwen4_stochastic_max_draft_k,
        validate_prompt_bounds, verify_linear_greedy_prefix,
    };
    use crate::next_gen_runtime::buffer_arena::ParsedSafetensorsCheckpoint;
    use crate::next_gen_runtime::model_families::qwen4_loader::{
        index_qwen4_expert_slabs, read_single_nvfp4_expert_from_slab,
    };
    use crate::runtime::model_runner::FinishReason;
    use std::sync::atomic::AtomicBool;

    #[test]
    fn stochastic_max_draft_k_clamps_to_qwen4_spec_window() {
        assert_eq!(qwen4_stochastic_max_draft_k(128), 7);
        assert_eq!(qwen4_stochastic_max_draft_k(8), 7);
        assert_eq!(qwen4_stochastic_max_draft_k(4), 3);
        assert_eq!(qwen4_stochastic_max_draft_k(1), 0);
    }

    #[test]
    fn prompt_bounds_and_linear_greedy_verify_and_eos_stream() {
        assert!(validate_prompt_bounds(0, 64).is_err());
        assert!(validate_prompt_bounds(65, 64).is_err());
        assert!(validate_prompt_bounds(64, 64).is_ok());

        assert_eq!(advance_prev_pair([-1, -1], &[10, 20, 30]), [20, 30]);

        // Full accept + bonus; no EOS.
        let (emitted, n_acc) = verify_linear_greedy_prefix(&[1, 2, 3], &[2, 3, 4], &[99]);
        assert_eq!((emitted, n_acc), (vec![2, 3, 4], 3));

        // EOS on first prediction stops immediately without emitting subsequent drafts.
        let (emitted, n_acc) = verify_linear_greedy_prefix(&[1, 99, 3], &[99, 3, 4], &[99]);
        assert_eq!((emitted, n_acc), (vec![99], 1));

        // `--ignore-eos` (`&[]`) continues past token 99.
        let (emitted, n_acc) = verify_linear_greedy_prefix(&[1, 99, 3], &[99, 3, 4], &[]);
        assert_eq!((emitted, n_acc), (vec![99, 3, 4], 3));

        // Partial accept + mismatch emits accepted prefix + target correction.
        let (emitted, n_acc) = verify_linear_greedy_prefix(&[1, 2, 3], &[2, 77, 88], &[99]);
        assert_eq!((emitted, n_acc), (vec![2, 77], 2));

        // `emit_tokens_stream` emits stopping EOS to both `generated` and `on_token`.
        let mut gen = Vec::new();
        let mut seen = Vec::new();
        let mut cb = |tok: u32| {
            seen.push(tok);
            true
        };
        let reason = emit_tokens_stream(&[10, 99, 11], 8, &[99, 100], None, &mut gen, &mut cb);
        assert_eq!(reason, Some(FinishReason::Stop));
        assert_eq!(gen, vec![10, 99]);
        assert_eq!(seen, vec![10, 99]);

        // Cancellation flag stops immediately after current token.
        let cancel = AtomicBool::new(true);
        let mut gen_c = Vec::new();
        let mut cb_c = |_tok: u32| true;
        let reason_c = emit_tokens_stream(&[10, 11], 8, &[], Some(&cancel), &mut gen_c, &mut cb_c);
        assert_eq!(reason_c, Some(FinishReason::Abort));
        assert_eq!(gen_c, vec![10]);
    }

    #[test]
    fn filter_skips_ple_shards_and_routed_experts_only() {
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.key_proj.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.gate_proj.moe_3d_slab.weight_buf1_u32"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.gate_proj.moe_3d_slab"
        ));
        assert!(!should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "mtp.layers.0.mlp.experts.gate_up_proj.weight_buf1_u32"
        ));
        assert!(should_load_qwen4_key_to_vram(
            "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight"
        ));
    }

    #[test]
    fn pack_gdn_decay_params_enforces_exact_bf16_layout() {
        let a = vec![1u8; 96];
        let dt = vec![2u8; 96];
        let nw = vec![3u8; 256];
        let packed = pack_gdn_decay_params(&a, &dt, &nw).expect("pack");
        assert_eq!(packed.len(), 448);
        assert_eq!(&packed[..96], a.as_slice());
        assert_eq!(&packed[96..192], dt.as_slice());
        assert_eq!(&packed[192..], nw.as_slice());
        assert!(pack_gdn_decay_params(&[0u8; 4], &dt, &nw).is_err());
    }

    #[test]
    fn indexes_real_dealignai_bitlock_if_present() {
        let Some(models_root) = std::env::var_os("BITLOCK_MODELS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let dir = models_root.join("dealignai--Qwen3.8-Flash-Next-ABLITERATED-NVFP4-bitlock");
        if !dir.exists() {
            return;
        }
        let parsed = ParsedSafetensorsCheckpoint::open(&dir).expect("open 60 shards");
        let manifest = load_ple_manifest_from_dir(&dir, &parsed, 248_044).expect("ple manifest");
        assert_eq!(manifest.shards.len(), 128);
        assert_eq!(manifest.weight_scale_bf16_bits, 0x3951);
        let locs = index_qwen4_expert_slabs(&dir, 48).expect("index 48 expert slabs");
        assert_eq!(locs.len(), 48);
        assert!(locs.iter().all(|l| l.gate.is_some() && l.up.is_some() && l.down.is_some()));

        // Verify single-expert disk decode reads real FormatId 9 weights without loading 511 peers.
        let gate0 = locs[0].gate.as_ref().expect("layer 0 gate slab");
        let exp0 = read_single_nvfp4_expert_from_slab(gate0, 0).expect("decode expert 0");
        assert_eq!(exp0.weight_packed_u8.len(), 640 * (2560 / 2));
        assert_eq!(exp0.weight_scale_u8.len(), 640 * (2560 / 16));
        assert!(exp0.weight_packed_u8.iter().any(|&b| b != 0));
    }

    #[test]
    fn indexes_real_nvidia_bitlock_if_present() {
        let Some(models_root) = std::env::var_os("BITLOCK_MODELS_DIR").map(std::path::PathBuf::from) else {
            return;
        };
        let dir = models_root.join("nvidia--Qwen3.8-Flash-Next-NVFP4-bitlock");
        if !dir.exists() {
            return;
        }
        let parsed = ParsedSafetensorsCheckpoint::open(&dir).expect("open 60 shards");
        let manifest = load_ple_manifest_from_dir(&dir, &parsed, 248_044).expect("ple manifest");
        assert_eq!(manifest.shards.len(), 128);
        assert_eq!(manifest.weight_scale_bf16_bits, 0x3951);
        let locs = index_qwen4_expert_slabs(&dir, 48).expect("index 48 expert slabs");
        assert_eq!(locs.len(), 48);
        assert!(locs.iter().all(|l| l.gate.is_some() && l.up.is_some() && l.down.is_some()));
    }
}
