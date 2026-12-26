// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! [`Nvfp4NgramDrafter`] state, 4-gram hash-table indexing, online EMA telemetry updates,
//! rejection tracking, and top-level `draft()` / `extend_draft()` entrypoints.
//!
//! Used by: `ngram_drafter/{mod, ngram_matching_and_scoring}.rs`.
//! Calls: `config_and_snapshot`, `ngram_matching_and_scoring`, `token_classification`, `super::super::draft_policy`.

use std::collections::HashMap;

use super::config_and_snapshot::{DrafterSnapshot, NgramDrafterConfig, TokenTextProvider};
use super::token_classification::{
    apply_think_delta, hash_4gram, is_clause_break, is_entity_or_num, is_new_number_head,
    is_subword_cont, leading_digit_run, make_rejection_key, route_bounds_ppm, route_factor_ppm,
    virt_at,
};
use super::{
    DRAFTER_SNAPSHOT_MAX_EMA_STEPS, DRAFTER_SURVIVAL_BUCKETS, LOCAL_MAX_LOOKBACK, LONG_NGRAM_WAYS,
    LONG_SLOT_POS_RING, MAX_EXTENSION_TOKENS,
};
use super::super::draft_policy::{clamp_u64, ema_u64, mul_div_round_u64, PROB_SCALE_PPM};

#[derive(Clone, Copy, Debug)]
pub(super) struct LongNgramSlot {
    pub(super) tag: u32,
    pub(super) pos: [i32; LONG_SLOT_POS_RING],
    pub(super) next_tok: i32,
    pub(super) agree_cnt: u16,
    pub(super) runner_cnt: u16,
}

impl Default for LongNgramSlot {
    fn default() -> Self {
        Self {
            tag: 0,
            pos: [-1; LONG_SLOT_POS_RING],
            next_tok: -1,
            agree_cnt: 0,
            runner_cnt: 0,
        }
    }
}

#[derive(Clone, Debug, Default)]
pub(super) struct MatchAccumulator {
    pub(super) cands: Vec<i32>,
    pub(super) totals: Vec<i32>,
    pub(super) agrees: Vec<i32>,
    pub(super) runners: Vec<i32>,
    pub(super) best_match_len: i32,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct StepStats {
    pub(super) cand: i32,
    pub(super) agree: i32,
    pub(super) total: i32,
    pub(super) runner_up: i32,
    pub(super) match_order: i32,
    pub(super) bucket: i32,
    pub(super) confidence_ppm: u64,
}

/// Confidence-calibrated 4-gram/Markov suffix drafter with online latency scheduling and
/// `<think>` regime horizon routing (`01_deepseek_strata_nvfp4/nvfp4_ngram_drafter.{hpp,cpp}`).
pub struct Nvfp4NgramDrafter {
    pub(super) config: NgramDrafterConfig,
    pub(super) long_sets_mask: usize,
    pub(super) long_table: Vec<LongNgramSlot>,
    pub(super) rejected_set: HashMap<u64, u8>,
    pub(super) ema_step_us: Vec<u64>,
    pub(super) ema_rollback_us: u64,
    pub(super) last_target_prob_ppm: u64,
    pub(super) last_target_margin_ppm: u64,
    pub(super) bucket_emp_survival_ppm: [u64; DRAFTER_SURVIVAL_BUCKETS],
    pub(super) last_draft_buckets: Vec<i32>,
    pub(super) last_draft_len: i32,
    pub(super) indexed_end_idx: usize,
    pub(super) indexed_first_tok: i32,
    pub(super) indexed_last_tok: i32,
    pub(super) in_think_block: bool,
    pub(super) consec_full_accepts: i32,
    pub(super) ema_cliff_waste_ppm: u64,
}

impl Nvfp4NgramDrafter {
    /// Construct a new calibrated drafter using `config`.
    pub fn new(config: NgramDrafterConfig) -> Self {
        let sets = config.long_ngram_sets.max(16).next_power_of_two();
        Self {
            config: NgramDrafterConfig {
                long_ngram_sets: sets,
                ..config
            },
            long_sets_mask: sets - 1,
            long_table: vec![LongNgramSlot::default(); sets * LONG_NGRAM_WAYS],
            rejected_set: HashMap::new(),
            ema_step_us: vec![25_000, 30_000, 32_000, 34_000],
            ema_rollback_us: 2_000,
            last_target_prob_ppm: PROB_SCALE_PPM,
            last_target_margin_ppm: 10 * PROB_SCALE_PPM,
            bucket_emp_survival_ppm: [580_000, 720_000, 840_000, 910_000, 960_000],
            last_draft_buckets: Vec::new(),
            last_draft_len: 0,
            indexed_end_idx: 3,
            indexed_first_tok: -1,
            indexed_last_tok: -1,
            in_think_block: false,
            consec_full_accepts: 0,
            ema_cliff_waste_ppm: 0,
        }
    }

    /// Capture learned scalar/EMA state for checkpoint resume.
    pub fn snapshot(&self) -> DrafterSnapshot {
        let mut ema_step_us = [0u64; DRAFTER_SNAPSHOT_MAX_EMA_STEPS];
        let n = self.ema_step_us.len().min(DRAFTER_SNAPSHOT_MAX_EMA_STEPS);
        ema_step_us[..n].copy_from_slice(&self.ema_step_us[..n]);
        DrafterSnapshot {
            ema_step_us,
            n_ema_step: n as u32,
            ema_rollback_us: self.ema_rollback_us,
            bucket_emp_survival_ppm: self.bucket_emp_survival_ppm,
            last_target_prob_ppm: self.last_target_prob_ppm,
            last_target_margin_ppm: self.last_target_margin_ppm,
            consec_full_accepts: self.consec_full_accepts,
            ema_cliff_waste_ppm: self.ema_cliff_waste_ppm,
            in_think_block: self.in_think_block,
            last_draft_len: self.last_draft_len,
            indexed_end_idx: self.indexed_end_idx as u64,
            indexed_first_tok: self.indexed_first_tok,
            indexed_last_tok: self.indexed_last_tok,
        }
    }

    /// Restore learned scalar/EMA state; clears the 4-gram table so the next call re-indexes.
    pub fn restore(&mut self, snap: &DrafterSnapshot) {
        let n = (snap.n_ema_step as usize).clamp(1, DRAFTER_SNAPSHOT_MAX_EMA_STEPS);
        self.ema_step_us.clear();
        self.ema_step_us.extend_from_slice(&snap.ema_step_us[..n]);
        self.ema_rollback_us = snap.ema_rollback_us;
        self.bucket_emp_survival_ppm = snap.bucket_emp_survival_ppm;
        self.last_target_prob_ppm = snap.last_target_prob_ppm;
        self.last_target_margin_ppm = snap.last_target_margin_ppm;
        self.consec_full_accepts = snap.consec_full_accepts;
        self.ema_cliff_waste_ppm = snap.ema_cliff_waste_ppm;
        self.in_think_block = snap.in_think_block;
        self.last_draft_len = snap.last_draft_len;
        self.reset_index_state(false);
    }

    /// Reset per-turn rejection memory and burst-promotion counters.
    pub fn clear_rejections(&mut self) {
        self.rejected_set.clear();
        self.last_draft_len = 0;
        self.consec_full_accepts = 0;
        self.ema_cliff_waste_ppm = 0;
    }

    /// Record a rejected candidate continuation for `(prev2, prev1) -> bad_cand`.
    pub fn record_rejection(&mut self, prev2: i32, prev1: i32, bad_cand: i32) {
        self.rejected_set
            .insert(make_rejection_key(prev2, prev1, bad_cand), 1);
        if prev2 < 0 {
            self.rejected_set
                .insert(make_rejection_key(-1, prev1, bad_cand), 1);
        }
    }

    /// Update the target model's last top-1 probability and top-2 margin (in `ppm`).
    pub fn observe_target_confidence_ppm(&mut self, prob_ppm: u64, margin_ppm: u64) {
        self.last_target_prob_ppm = clamp_u64(prob_ppm, 0, PROB_SCALE_PPM);
        self.last_target_margin_ppm = margin_ppm;
    }

    /// Record observed step latency (integer microseconds) and accepted draft prefix length.
    /// `drafted == 0` calibrates baseline single-token latency; `drafted >= 1` calibrates
    /// verification latency, burst cliff waste, and causal per-bucket survival rates.
    pub fn observe_step(
        &mut self,
        drafted: i32,
        accepted: i32,
        step_us: u64,
        last_reject_was_top1: bool,
    ) {
        if (2_000..=500_000).contains(&step_us) {
            if drafted == 0 {
                self.ema_step_us[0] = ema_u64(self.ema_step_us[0], step_us, 150_000);
                for k in 1..self.ema_step_us.len() {
                    let min_ver = self.estimate_verify_us(k as i32);
                    if self.ema_step_us[k] < min_ver {
                        self.ema_step_us[k] = min_ver;
                    }
                }
            } else if drafted >= 1 {
                let d_usize = drafted as usize;
                while self.ema_step_us.len() <= d_usize {
                    let next_k = self.ema_step_us.len() as i32;
                    let est = self.estimate_verify_us(next_k);
                    self.ema_step_us.push(est);
                }
                let factor_ppm = route_factor_ppm(drafted);
                if accepted == drafted {
                    let implied = clamp_u64(
                        mul_div_round_u64(step_us, PROB_SCALE_PPM, factor_ppm),
                        2_000,
                        500_000,
                    );
                    self.ema_step_us[0] = ema_u64(self.ema_step_us[0], implied, 120_000);
                    self.ema_step_us[d_usize] = ema_u64(self.ema_step_us[d_usize], step_us, 200_000);
                } else {
                    let min_est = mul_div_round_u64(self.ema_step_us[0], 1_200_000, PROB_SCALE_PPM);
                    let est_verify = step_us.saturating_sub(self.ema_rollback_us).max(min_est);
                    let implied = clamp_u64(
                        mul_div_round_u64(est_verify, PROB_SCALE_PPM, factor_ppm),
                        2_000,
                        500_000,
                    );
                    self.ema_step_us[0] = ema_u64(self.ema_step_us[0], implied, 80_000);
                    self.ema_step_us[d_usize] =
                        ema_u64(self.ema_step_us[d_usize], est_verify, 150_000);
                }

                let ngram_scheduled = self.last_draft_len > 0 && drafted == self.last_draft_len;
                if ngram_scheduled {
                    if drafted >= 2 && accepted == drafted {
                        self.consec_full_accepts = self.consec_full_accepts.saturating_add(1);
                    } else if drafted >= 3 && accepted < 3 {
                        self.consec_full_accepts = 0;
                    }
                    if drafted >= 3 {
                        let wasted = if accepted <= 2 || accepted < drafted - 1 {
                            PROB_SCALE_PPM
                        } else {
                            0
                        };
                        self.ema_cliff_waste_ppm =
                            ema_u64(self.ema_cliff_waste_ppm, wasted, 200_000);
                        if accepted == drafted {
                            self.ema_cliff_waste_ppm = mul_div_round_u64(
                                self.ema_cliff_waste_ppm,
                                850_000,
                                PROB_SCALE_PPM,
                            );
                        }
                    }
                }
            }
        }

        if drafted >= 1 && drafted == self.last_draft_len {
            let tested = drafted
                .min(accepted.saturating_add(1))
                .min(self.last_draft_buckets.len() as i32);
            for j in 0..tested.max(0) as usize {
                if (j as i32) == accepted && last_reject_was_top1 {
                    continue;
                }
                let b = self.last_draft_buckets[j].clamp(0, (DRAFTER_SURVIVAL_BUCKETS - 1) as i32)
                    as usize;
                let survived = if (j as i32) < accepted {
                    PROB_SCALE_PPM
                } else {
                    0
                };
                self.bucket_emp_survival_ppm[b] =
                    ema_u64(self.bucket_emp_survival_ppm[b], survived, 80_000);
            }
        }
        self.last_draft_len = 0;
    }

    /// Propose a confidence-calibrated suffix continuation after `(history, cur_tok)`.
    #[allow(clippy::too_many_arguments)]
    pub fn draft<P: TokenTextProvider>(
        &mut self,
        cur_tok: i32,
        prompt_len: usize,
        history: &[i32],
        enabled: bool,
        has_mtp: bool,
        is_greedy: bool,
        text_provider: &P,
        draft_out: &mut Vec<i32>,
    ) {
        draft_out.clear();
        self.last_draft_len = 0;
        if !enabled || prompt_len < 8 || history.len() < 4 {
            return;
        }
        self.sync_history(history);
        if has_mtp && !is_greedy
            && self.last_target_prob_ppm < 680_000
            && self.last_target_margin_ppm < 2_200_000
        {
            return;
        }

        let n = history.len();
        let w0 = history[n - 3];
        let w1 = history[n - 2];
        let w2 = history[n - 1];
        let w3 = cur_tok;

        let after_w2 = apply_think_delta(self.in_think_block, self.config.control_tokens.think_delta(w2));
        let cur_in_think =
            apply_think_delta(after_w2, self.config.control_tokens.think_delta(w3));
        if !self.in_think_block && (after_w2 || self.config.control_tokens.think_delta(w3) > 0) {
            self.consec_full_accepts = 0;
        }

        let cur_digit_run = leading_digit_run(history, &[cur_tok], text_provider, &self.config.control_tokens);
        let mut matched_higher_order = false;

        for order in (1..=4).rev() {
            if has_mtp && order < 4 {
                break;
            }
            if order == 1 && matched_higher_order {
                break;
            }
            let rej_p2 = if order == 1 { -1 } else { w2 };
            let mut acc = self.scan_local_matches(
                history,
                &[cur_tok],
                order,
                cur_digit_run,
                rej_p2,
                MAX_EXTENSION_TOKENS,
                order < 4,
                text_provider,
            );

            if order == 4
                && (acc.cands.is_empty() || acc.best_match_len < 6)
                && n > LOCAL_MAX_LOOKBACK + 4
            {
                let floor_i = ((order - 1) as usize).max(cur_digit_run);
                let min_i = n.saturating_sub(2).saturating_sub(LOCAL_MAX_LOOKBACK).max(floor_i);
                self.merge_long_table_matches(
                    history,
                    &[cur_tok],
                    [w0, w1, w2, w3],
                    cur_digit_run,
                    floor_i,
                    min_i,
                    MAX_EXTENSION_TOKENS,
                    false,
                    &mut acc,
                );
            }

            if acc.cands.is_empty() || acc.totals[0] <= 0 || acc.cands[0] < 0 {
                continue;
            }
            if order >= 3 || (order == 2 && acc.totals[0] >= 2) {
                matched_higher_order = true;
            }

            let c1 = acc.cands[0];
            let c2 = acc.cands.get(1).copied().unwrap_or(-1);
            if !is_subword_cont(w3, c1, c2, text_provider, &self.config.control_tokens)
                && is_subword_cont(w2, w3, c1, text_provider, &self.config.control_tokens)
                && self.single_word_match_blocked(history, &[cur_tok], acc.best_match_len, acc.agrees[0], c1, text_provider)
            {
                continue;
            }

            let steps = self.build_steps_for_order(
                order,
                w1,
                w2,
                w3,
                &acc,
                has_mtp,
                is_greedy,
                cur_in_think,
                text_provider,
            );
            if steps.is_empty() {
                continue;
            }

            let mut sched_len = self.schedule_prefix(&steps);
            while sched_len > 0 && text_provider.token_text(steps[sched_len - 1].cand) == " " {
                sched_len -= 1;
            }
            let cap_k = self.regime_horizon_cap(
                acc.best_match_len,
                acc.agrees[0],
                acc.runners[0],
                cur_in_think,
                is_greedy,
            );
            sched_len = sched_len.min(cap_k);
            while sched_len > 0 && text_provider.token_text(steps[sched_len - 1].cand) == " " {
                sched_len -= 1;
            }

            if has_mtp {
                sched_len = self.apply_mtp_opportunity_gate(sched_len, &steps, is_greedy);
            }
            if order == 1 && acc.agrees[0] == 1 && sched_len == 1 {
                let c1_text = text_provider.token_text(steps[0].cand);
                let strong_subword =
                    is_subword_cont(w3, steps[0].cand, c2, text_provider, &self.config.control_tokens)
                        && c1_text.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric());
                if !strong_subword
                    && !(is_entity_or_num(w3, text_provider, &self.config.control_tokens)
                        && is_entity_or_num(steps[0].cand, text_provider, &self.config.control_tokens))
                {
                    sched_len = 0;
                }
            }

            if sched_len > 0 {
                self.last_draft_buckets.clear();
                for step in &steps[..sched_len] {
                    draft_out.push(step.cand);
                    self.last_draft_buckets.push(step.bucket);
                }
                self.last_draft_len = sched_len as i32;
                return;
            }
        }
    }

    /// Intra-step MTP -> N-gram chaining: append calibrated `>= 4`-gram continuation tokens
    /// behind `(history, cur_tok, mtp_draft)` without exceeding `max_total_k`.
    pub fn extend_draft<P: TokenTextProvider>(
        &mut self,
        cur_tok: i32,
        prompt_len: usize,
        history: &[i32],
        enabled: bool,
        mtp_draft: &mut Vec<i32>,
        max_total_k: usize,
        is_greedy: bool,
        text_provider: &P,
    ) -> usize {
        let k0 = mtp_draft.len();
        if !enabled || prompt_len < 8 || k0 == 0 || k0 >= max_total_k {
            return 0;
        }
        let n = history.len();
        if n < 4 || !self.config.control_tokens.is_draftable(cur_tok) {
            return 0;
        }
        if !mtp_draft.iter().all(|&t| self.config.control_tokens.is_draftable(t)) {
            return 0;
        }
        self.sync_history(history);

        let mut extra = Vec::with_capacity(1 + k0);
        extra.push(cur_tok);
        extra.extend_from_slice(mtp_draft);

        let mut cur_in_think = apply_think_delta(
            self.in_think_block,
            self.config.control_tokens.think_delta(history[n - 1]),
        );
        for &tok in &extra {
            cur_in_think = apply_think_delta(cur_in_think, self.config.control_tokens.think_delta(tok));
        }

        let n_virt = n + extra.len();
        let w0 = virt_at(history, &extra, n_virt - 4);
        let w1 = virt_at(history, &extra, n_virt - 3);
        let w2 = virt_at(history, &extra, n_virt - 2);
        let w3 = virt_at(history, &extra, n_virt - 1);

        let cur_digit_run = leading_digit_run(history, &extra, text_provider, &self.config.control_tokens);
        let max_add_cap = (max_total_k - k0).min(8);

        let mut acc = self.scan_local_matches(
            history,
            &extra,
            4,
            cur_digit_run,
            w2,
            max_add_cap,
            false,
            text_provider,
        );
        if (acc.cands.is_empty() || acc.best_match_len < 6) && n > LOCAL_MAX_LOOKBACK + 4 {
            let floor_i = 3usize.max(cur_digit_run);
            let min_i = n.saturating_sub(2).saturating_sub(LOCAL_MAX_LOOKBACK).max(floor_i);
            self.merge_long_table_matches(
                history,
                &extra,
                [w0, w1, w2, w3],
                cur_digit_run,
                floor_i,
                min_i,
                max_add_cap,
                true,
                &mut acc,
            );
        }

        if acc.cands.is_empty() || acc.totals[0] <= 0 || acc.cands[0] < 0 {
            return 0;
        }
        let c1 = acc.cands[0];
        let c2 = acc.cands.get(1).copied().unwrap_or(-1);
        let agree1 = acc.agrees[0];
        let runner1 = acc.runners[0];

        if is_greedy {
            if acc.best_match_len < 5 && (agree1 < 2 || runner1 > 0) {
                return 0;
            }
            if acc.best_match_len == 5 && runner1 > 0 && agree1 < 2 {
                return 0;
            }
        } else if runner1 > 0 || (acc.best_match_len < 6 && !(acc.best_match_len >= 5 && agree1 >= 2))
        {
            return 0;
        }
        if agree1 <= runner1 {
            return 0;
        }
        if is_new_number_head(w2, w3, c1, text_provider, &self.config.control_tokens)
            && agree1 < 2
            && acc.best_match_len < 6
        {
            return 0;
        }
        if is_clause_break(c1, c2, text_provider, &self.config.control_tokens)
            && agree1 < 2
            && acc.best_match_len < 6
        {
            return 0;
        }
        if !is_subword_cont(w3, c1, c2, text_provider, &self.config.control_tokens)
            && is_subword_cont(w2, w3, c1, text_provider, &self.config.control_tokens)
            && self.single_word_boundary_too_short(history, &extra, acc.best_match_len, agree1, text_provider)
        {
            return 0;
        }

        let mut cap_k = 3usize;
        if !cur_in_think
            && (acc.best_match_len >= 7 || (acc.best_match_len >= 5 && agree1 >= 2 && runner1 == 0))
        {
            cap_k = 7;
        }
        cap_k = cap_k.min(max_total_k);
        if k0 >= cap_k {
            return 0;
        }

        let mut ext = Vec::with_capacity(cap_k - k0);
        ext.push(c1);
        for s in 1..acc.cands.len() {
            if k0 + ext.len() >= cap_k {
                break;
            }
            let cs = acc.cands[s];
            let cs_next = acc.cands.get(s + 1).copied().unwrap_or(-1);
            let prev1 = acc.cands[s - 1];
            let prev2 = if s == 1 { w3 } else { acc.cands[s - 2] };
            let eff_l = acc.best_match_len + s as i32;
            if cs < 0 || acc.totals[s] <= 0 || acc.agrees[s] != acc.totals[s] || acc.runners[s] > 0 {
                break;
            }
            if self.is_rejected(prev2, prev1, cs)
                || is_new_number_head(prev2, prev1, cs, text_provider, &self.config.control_tokens)
            {
                break;
            }
            if is_clause_break(cs, cs_next, text_provider, &self.config.control_tokens)
                && eff_l < 6
                && acc.agrees[s] < 2
            {
                break;
            }
            ext.push(cs);
        }

        while ext.last().is_some_and(|&t| text_provider.token_text(t) == " ") {
            ext.pop();
        }
        // Avoid crossing from Route 2 (M=4, K=3) into Route 3 (M=5, K=4) for a single token.
        if k0 <= 3 && k0 + ext.len() == 4 {
            ext.truncate(3usize.saturating_sub(k0));
            while ext.last().is_some_and(|&t| text_provider.token_text(t) == " ") {
                ext.pop();
            }
        }
        if ext.is_empty() {
            return 0;
        }
        mtp_draft.extend_from_slice(&ext);
        ext.len()
    }

    /// Estimated verification duration in integer microseconds for `drafted` draft tokens.
    pub fn estimate_verify_us(&self, drafted: i32) -> u64 {
        let base_us = self.ema_step_us[0].max(5_000);
        if drafted <= 0 {
            return base_us;
        }
        let (lo_ppm, hi_ppm) = route_bounds_ppm(drafted);
        let min_ver = mul_div_round_u64(base_us, lo_ppm, PROB_SCALE_PPM);
        let max_ver = mul_div_round_u64(base_us, hi_ppm, PROB_SCALE_PPM);
        if let Some(&measured) = self.ema_step_us.get(drafted as usize) {
            if measured > 0 {
                return clamp_u64(measured, min_ver, max_ver);
            }
        }
        min_ver
    }

    fn reset_index_state(&mut self, reset_regime: bool) {
        self.long_table.fill(LongNgramSlot::default());
        self.indexed_end_idx = 3;
        self.indexed_first_tok = -1;
        self.indexed_last_tok = -1;
        if reset_regime {
            self.in_think_block = false;
            self.consec_full_accepts = 0;
            self.ema_cliff_waste_ppm = 0;
        }
    }

    fn sync_history(&mut self, history: &[i32]) {
        let n = history.len();
        if n < 5 {
            if self.indexed_end_idx > 3 {
                self.reset_index_state(true);
            }
            return;
        }
        if self.indexed_end_idx > n - 1
            || history[0] != self.indexed_first_tok
            || (self.indexed_end_idx > 3 && history[self.indexed_end_idx - 1] != self.indexed_last_tok)
        {
            self.reset_index_state(true);
            self.indexed_first_tok = history[0];
        }
        while self.indexed_end_idx + 1 < n {
            self.insert_4gram(history, self.indexed_end_idx);
            let tok = history[self.indexed_end_idx];
            let delta = self.config.control_tokens.think_delta(tok);
            if delta > 0 && !self.in_think_block {
                self.consec_full_accepts = 0;
            }
            self.in_think_block = apply_think_delta(self.in_think_block, delta);
            self.indexed_end_idx += 1;
        }
        self.indexed_last_tok = history[self.indexed_end_idx - 1];
    }

    fn insert_4gram(&mut self, history: &[i32], idx: usize) {
        if idx < 3 || idx + 1 >= history.len() {
            return;
        }
        let cand = history[idx + 1];
        if !self.config.control_tokens.is_draftable(cand) {
            return;
        }
        let (t0, t1, t2, t3) = (history[idx - 3], history[idx - 2], history[idx - 1], history[idx]);
        let h = hash_4gram(t0, t1, t2, t3);
        let set_base = (h as usize & self.long_sets_mask) * LONG_NGRAM_WAYS;
        let tag = ((h >> 32) as u32) | 1;

        let mut victim_way = 0usize;
        let mut oldest_pos = i32::MAX;

        for way in 0..LONG_NGRAM_WAYS {
            let slot = &mut self.long_table[set_base + way];
            if slot.tag == tag && slot.pos[0] >= 3 && (slot.pos[0] as usize) < idx {
                let p = slot.pos[0] as usize;
                if history[p] == t3
                    && history[p - 1] == t2
                    && history[p - 2] != -2
                    && history[p - 2] == t1
                    && history[p - 3] == t0
                {
                    for r in (1..LONG_SLOT_POS_RING).rev() {
                        slot.pos[r] = slot.pos[r - 1];
                    }
                    slot.pos[0] = idx as i32;
                    if slot.next_tok == cand {
                        slot.agree_cnt = slot.agree_cnt.saturating_add(1);
                    } else {
                        let prev_agree = slot.agree_cnt;
                        slot.next_tok = cand;
                        slot.agree_cnt = 1;
                        slot.runner_cnt = slot.runner_cnt.saturating_add(1).max(prev_agree);
                    }
                    return;
                }
            }
            if slot.tag == 0 {
                victim_way = way;
                oldest_pos = -1;
            } else if slot.pos[0] < oldest_pos {
                oldest_pos = slot.pos[0];
                victim_way = way;
            }
        }

        let dst = &mut self.long_table[set_base + victim_way];
        dst.tag = tag;
        dst.pos = [-1; LONG_SLOT_POS_RING];
        dst.pos[0] = idx as i32;
        dst.next_tok = cand;
        dst.agree_cnt = 1;
        dst.runner_cnt = 0;
    }

    #[inline]
    pub(super) fn is_rejected(&self, prev2: i32, prev1: i32, cand: i32) -> bool {
        if self.rejected_set.contains_key(&make_rejection_key(prev2, prev1, cand)) {
            return true;
        }
        prev2 < 0 && self.rejected_set.contains_key(&make_rejection_key(-1, prev1, cand))
    }
}
