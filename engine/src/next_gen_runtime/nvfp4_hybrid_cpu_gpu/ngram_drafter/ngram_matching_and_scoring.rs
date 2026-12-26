// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-order Markov suffix matching, long 4-gram table lookup merging, confidence scoring,
//! latency-aware prefix scheduling, and `<think>` / MTP opportunity gating for [`Nvfp4NgramDrafter`].
//!
//! Used by: `ngram_drafter/ngram_index_and_draft.rs`.
//! Calls: `ngram_index_and_draft`, `config_and_snapshot`, `token_classification`, `super::super::draft_policy`.

use super::config_and_snapshot::TokenTextProvider;
use super::ngram_index_and_draft::{MatchAccumulator, Nvfp4NgramDrafter, StepStats};
use super::token_classification::{
    digit_run_matches, hash_4gram, is_clause_break, is_content_token, is_digit_tok,
    is_entity_or_num, is_new_number_head, is_subword_cont, virt_at,
};
use super::{
    DRAFTER_SURVIVAL_BUCKETS, LOCAL_MAX_LOOKBACK, LONG_NGRAM_WAYS, LONG_SLOT_POS_RING,
    MAX_EXTENSION_TOKENS, MAX_MATCH_DEPTH,
};
use super::super::draft_policy::{
    clamp_u64, ema_u64, mul_div_round_u64, ratio_beats_with_margin, PROB_SCALE_PPM,
};

impl Nvfp4NgramDrafter {
    #[allow(clippy::too_many_arguments)]
    pub(super) fn scan_local_matches<P: TokenTextProvider>(
        &self,
        history: &[i32],
        extra: &[i32],
        order: i32,
        cur_digit_run: usize,
        rej_p2: i32,
        max_ext: usize,
        apply_short_filters: bool,
        text_provider: &P,
    ) -> MatchAccumulator {
        let mut acc = MatchAccumulator {
            best_match_len: order,
            ..MatchAccumulator::default()
        };
        let n = history.len();
        let n_virt = n + extra.len();
        if n < 2 || n_virt < order as usize {
            return acc;
        }
        let floor_i = ((order - 1) as usize).max(cur_digit_run);
        if n - 2 < floor_i {
            return acc;
        }
        let min_i = (n - 2).saturating_sub(LOCAL_MAX_LOOKBACK).max(floor_i);
        let w3 = virt_at(history, extra, n_virt - 1);
        let w2 = virt_at(history, extra, n_virt - 2);
        let w1 = virt_at(history, extra, n_virt - 3);
        let w0 = if n_virt >= 4 {
            virt_at(history, extra, n_virt - 4)
        } else {
            -1
        };

        let mut i = n - 2;
        loop {
            let mut matched = history[i] == w3;
            if matched && order >= 2 {
                matched = history[i - 1] == w2;
            }
            if matched && order >= 3 {
                matched = history[i - 2] == w1;
            }
            if matched && order >= 4 {
                matched = history[i - 3] == w0;
            }
            if matched && cur_digit_run > 0 {
                matched = digit_run_matches(history, extra, i, cur_digit_run, text_provider, &self.config.control_tokens);
            }
            if matched && i + 1 < n {
                let cand1 = history[i + 1];
                if self.config.control_tokens.is_draftable(cand1) && !self.is_rejected(rej_p2, w3, cand1) {
                    let mut cur_match_len = order;
                    if order == 4 {
                        while cur_match_len < MAX_MATCH_DEPTH
                            && i >= cur_match_len as usize
                            && n_virt - 1 >= cur_match_len as usize
                            && history[i - cur_match_len as usize]
                                == virt_at(history, extra, (n_virt - 1) - cur_match_len as usize)
                        {
                            cur_match_len += 1;
                        }
                    }

                    if acc.cands.is_empty()
                        || (order == 4 && cur_match_len > acc.best_match_len && cand1 != acc.cands[0])
                    {
                        let (prev_total0, prev_runner0) = if acc.cands.is_empty() {
                            (0, 0)
                        } else {
                            let r = if cand1 != acc.cands[0] {
                                acc.runners[0].max(acc.agrees[0])
                            } else {
                                acc.runners[0]
                            };
                            (acc.totals[0], r)
                        };
                        acc.cands = vec![cand1];
                        acc.totals = vec![prev_total0];
                        acc.agrees = vec![0];
                        acc.runners = vec![prev_runner0];
                        acc.best_match_len = acc.best_match_len.max(cur_match_len);
                    }

                    acc.totals[0] += 1;
                    if cand1 == acc.cands[0] {
                        acc.agrees[0] += 1;
                        acc.best_match_len = acc.best_match_len.max(cur_match_len);
                        let can_grow = acc.cands.len() == 1;
                        let mut s = 1usize;
                        while i + 1 + s < n && s < max_ext {
                            let cs = history[i + 1 + s];
                            if !self.config.control_tokens.is_draftable(cs) {
                                break;
                            }
                            if s == acc.cands.len() {
                                if !can_grow {
                                    break;
                                }
                                let p2 = if s == 1 { w3 } else { acc.cands[s - 2] };
                                let p1 = acc.cands[s - 1];
                                if self.is_rejected(p2, p1, cs)
                                    || is_new_number_head(p2, p1, cs, text_provider, &self.config.control_tokens)
                                {
                                    break;
                                }
                                let next_peek = history
                                    .get(i + 2 + s)
                                    .copied()
                                    .filter(|&t| self.config.control_tokens.is_draftable(t))
                                    .unwrap_or(-1);
                                if apply_short_filters {
                                    if is_clause_break(cs, next_peek, text_provider, &self.config.control_tokens) {
                                        break;
                                    }
                                    if order <= 2
                                        && !is_subword_cont(p1, cs, next_peek, text_provider, &self.config.control_tokens)
                                        && !is_entity_or_num(cs, text_provider, &self.config.control_tokens)
                                        && !is_digit_tok(cs, text_provider, &self.config.control_tokens)
                                        && !(s == 1 && is_content_token(cs, text_provider, &self.config.control_tokens))
                                    {
                                        break;
                                    }
                                }
                                acc.cands.push(cs);
                                acc.totals.push(0);
                                acc.agrees.push(0);
                                acc.runners.push(0);
                            }
                            acc.totals[s] += 1;
                            if cs == acc.cands[s] {
                                acc.agrees[s] += 1;
                            } else {
                                acc.runners[s] += 1;
                                break;
                            }
                            s += 1;
                        }
                    } else {
                        acc.runners[0] += 1;
                    }
                }
            }
            if i == min_i {
                break;
            }
            i -= 1;
        }
        acc
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn merge_long_table_matches(
        &self,
        history: &[i32],
        extra: &[i32],
        win: [i32; 4],
        cur_digit_run: usize,
        floor_i: usize,
        min_i: usize,
        max_ext: usize,
        strict_no_runner: bool,
        acc: &mut MatchAccumulator,
    ) {
        let [w0, w1, w2, w3] = win;
        let n = history.len();
        let n_virt = n + extra.len();
        let h = hash_4gram(w0, w1, w2, w3);
        let set_base = (h as usize & self.long_sets_mask) * LONG_NGRAM_WAYS;
        let tag = ((h >> 32) as u32) | 1;

        for way in 0..LONG_NGRAM_WAYS {
            let slot = &self.long_table[set_base + way];
            if slot.tag != tag || slot.pos[0] < floor_i as i32 {
                continue;
            }
            let p0 = slot.pos[0] as usize;
            if p0 >= n
                || history[p0] != w3
                || history[p0 - 1] != w2
                || history[p0 - 2] != w1
                || history[p0 - 3] != w0
            {
                continue;
            }

            let mut ring_matches: [(usize, i32, i32); LONG_SLOT_POS_RING] =
                [(0, -1, 0); LONG_SLOT_POS_RING];
            let mut n_ring = 0usize;
            let mut best_long_len = 0i32;
            let mut best_ring_idx = 0usize;

            for &raw_pos in &slot.pos {
                if raw_pos < floor_i as i32 {
                    continue;
                }
                let i = raw_pos as usize;
                if i >= min_i || i + 1 >= n {
                    continue;
                }
                if history[i] != w3
                    || history[i - 1] != w2
                    || history[i - 2] != w1
                    || history[i - 3] != w0
                {
                    continue;
                }
                if cur_digit_run > 0 {
                    let mut ok = true;
                    for d in 1..cur_digit_run {
                        if history[i - d] != virt_at(history, extra, (n_virt - 1) - d) {
                            ok = false;
                            break;
                        }
                    }
                    if !ok {
                        continue;
                    }
                }
                let cand1 = history[i + 1];
                if !self.config.control_tokens.is_draftable(cand1)
                    || self.is_rejected(w2, w3, cand1)
                {
                    continue;
                }
                let mut cur_match_len = 4i32;
                while cur_match_len < MAX_MATCH_DEPTH
                    && i >= cur_match_len as usize
                    && n_virt - 1 >= cur_match_len as usize
                    && history[i - cur_match_len as usize]
                        == virt_at(history, extra, (n_virt - 1) - cur_match_len as usize)
                {
                    cur_match_len += 1;
                }
                if cur_match_len > best_long_len {
                    best_long_len = cur_match_len;
                    best_ring_idx = n_ring;
                }
                ring_matches[n_ring] = (i, cand1, cur_match_len);
                n_ring += 1;
            }

            if n_ring == 0 || (!acc.cands.is_empty() && best_long_len <= acc.best_match_len) {
                break;
            }

            let (best_i, best_cand1, _) = ring_matches[best_ring_idx];
            let (eff_agree, eff_runner) = if best_long_len >= 6 {
                let mut deep_agree = 0i32;
                let mut deep_runner = 0i32;
                for &( _, rc, rl) in &ring_matches[..n_ring] {
                    if rl >= 6 {
                        if rc == best_cand1 {
                            deep_agree += 1;
                        } else {
                            deep_runner += 1;
                        }
                    }
                }
                if !acc.cands.is_empty() && acc.best_match_len >= 6 {
                    if acc.cands[0] == best_cand1 {
                        deep_agree += acc.agrees[0];
                    } else {
                        deep_runner += acc.agrees[0];
                    }
                }
                (deep_agree.max(1), deep_runner)
            } else {
                if best_long_len < 5 && slot.agree_cnt < 2 {
                    break;
                }
                let a = if best_cand1 == slot.next_tok {
                    (slot.agree_cnt as i32).max(1)
                } else {
                    1
                };
                let mut r = slot.runner_cnt as i32;
                if best_cand1 != slot.next_tok {
                    r = r.max(slot.agree_cnt as i32);
                }
                if strict_no_runner && r > 0 {
                    break;
                }
                (a, r)
            };

            acc.cands = vec![best_cand1];
            acc.totals = vec![eff_agree + eff_runner];
            acc.agrees = vec![eff_agree];
            acc.runners = vec![eff_runner];
            acc.best_match_len = best_long_len;

            for s in 1..max_ext {
                if best_i + 1 + s >= n {
                    break;
                }
                let cs = history[best_i + 1 + s];
                if !self.config.control_tokens.is_draftable(cs) {
                    break;
                }
                let p2 = if s == 1 { w3 } else { acc.cands[s - 2] };
                let p1 = acc.cands[s - 1];
                if self.is_rejected(p2, p1, cs) {
                    break;
                }
                acc.cands.push(cs);
                acc.totals.push(eff_agree);
                acc.agrees.push(eff_agree);
                acc.runners.push(0);
            }
            break;
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub(super) fn build_steps_for_order<P: TokenTextProvider>(
        &self,
        order: i32,
        w1: i32,
        w2: i32,
        w3: i32,
        acc: &MatchAccumulator,
        has_mtp: bool,
        is_greedy: bool,
        cur_in_think: bool,
        text_provider: &P,
    ) -> Vec<StepStats> {
        let mut steps = Vec::new();
        let c1 = acc.cands[0];
        let c2 = acc.cands.get(1).copied().unwrap_or(-1);
        let agree1 = acc.agrees[0];
        let total1 = acc.totals[0];
        let runner1 = acc.runners[0];
        let base_bucket = if acc.best_match_len >= 5 { 4 } else { order - 1 };

        let space_ok = |ck: i32, ck_next: i32, ag_next: i32, tot_next: i32, prev_t: i32| -> bool {
            if text_provider.token_text(ck) != " " {
                return true;
            }
            ck_next >= 0
                && tot_next > 0
                && ag_next == tot_next
                && !is_new_number_head(prev_t, ck, ck_next, text_provider, &self.config.control_tokens)
        };

        let ok0 = match order {
            4 => {
                let mtp_ok = if has_mtp {
                    if is_greedy {
                        if acc.best_match_len < 7 && runner1 > 0 {
                            false
                        } else if cur_in_think {
                            acc.best_match_len >= 7 || (acc.best_match_len >= 5 && agree1 >= 2)
                        } else {
                            acc.best_match_len >= 5 || agree1 >= 2
                        }
                    } else if acc.best_match_len < 8 && runner1 > 0 {
                        false
                    } else if cur_in_think {
                        acc.best_match_len >= 8 || (acc.best_match_len >= 6 && agree1 >= 2)
                    } else {
                        acc.best_match_len >= 6
                            || (acc.best_match_len >= 5 && agree1 >= 2)
                            || agree1 >= 3
                    }
                } else {
                    true
                };
                mtp_ok
                    && !(is_new_number_head(w2, w3, c1, text_provider, &self.config.control_tokens)
                        && agree1 < 2
                        && acc.best_match_len < 5)
                    && !(is_clause_break(c1, c2, text_provider, &self.config.control_tokens)
                        && agree1 < 2
                        && acc.best_match_len < 6)
                    && agree1 > runner1
            }
            3 => {
                let n_content = usize::from(is_content_token(w1, text_provider, &self.config.control_tokens))
                    + usize::from(is_content_token(w2, text_provider, &self.config.control_tokens))
                    + usize::from(is_content_token(w3, text_provider, &self.config.control_tokens));
                agree1 == total1
                    && !is_clause_break(c1, c2, text_provider, &self.config.control_tokens)
                    && !is_new_number_head(w2, w3, c1, text_provider, &self.config.control_tokens)
                    && space_ok(
                        c1,
                        c2,
                        acc.agrees.get(1).copied().unwrap_or(0),
                        acc.totals.get(1).copied().unwrap_or(0),
                        w3,
                    )
                    && (agree1 >= 2
                        || is_subword_cont(w3, c1, c2, text_provider, &self.config.control_tokens)
                        || is_subword_cont(w2, w3, c1, text_provider, &self.config.control_tokens)
                        || is_content_token(c1, text_provider, &self.config.control_tokens)
                        || n_content >= 2)
            }
            2 => {
                agree1 == total1
                    && !is_clause_break(c1, c2, text_provider, &self.config.control_tokens)
                    && !is_new_number_head(w2, w3, c1, text_provider, &self.config.control_tokens)
                    && space_ok(
                        c1,
                        c2,
                        acc.agrees.get(1).copied().unwrap_or(0),
                        acc.totals.get(1).copied().unwrap_or(0),
                        w3,
                    )
                    && (is_subword_cont(w3, c1, c2, text_provider, &self.config.control_tokens)
                        || is_subword_cont(w2, w3, c1, text_provider, &self.config.control_tokens)
                        || is_content_token(w3, text_provider, &self.config.control_tokens)
                        || (is_content_token(w2, text_provider, &self.config.control_tokens)
                            && is_content_token(c1, text_provider, &self.config.control_tokens)))
            }
            _ => {
                let w3_text = text_provider.token_text(w3);
                let c1_text = text_provider.token_text(c1);
                let w3_pos = usize::from(w3_text.starts_with(' '));
                let w3_len = w3_text.len().saturating_sub(w3_pos);
                let w3_ent = is_entity_or_num(w3, text_provider, &self.config.control_tokens);
                let c1_alnum = c1_text.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric());
                let sub1 = is_subword_cont(w3, c1, c2, text_provider, &self.config.control_tokens)
                    && (w3_ent
                        || is_digit_tok(c1, text_provider, &self.config.control_tokens)
                        || (c1_alnum && ((agree1 >= 2 && w3_len >= 4) || w3_len >= 6)));
                let ent1 = total1 <= 6
                    && w3_ent
                    && (is_entity_or_num(c1, text_provider, &self.config.control_tokens)
                        || (c1_text == " "
                            && space_ok(
                                c1,
                                c2,
                                acc.agrees.get(1).copied().unwrap_or(0),
                                acc.totals.get(1).copied().unwrap_or(0),
                                w3,
                            )));
                agree1 == total1
                    && !is_clause_break(c1, c2, text_provider, &self.config.control_tokens)
                    && !is_new_number_head(w2, w3, c1, text_provider, &self.config.control_tokens)
                    && space_ok(
                        c1,
                        c2,
                        acc.agrees.get(1).copied().unwrap_or(0),
                        acc.totals.get(1).copied().unwrap_or(0),
                        w3,
                    )
                    && (sub1 || ent1)
            }
        };

        if !ok0 {
            return steps;
        }

        let eff_order0 = if order == 4 { acc.best_match_len } else { order };
        let mut st0 = StepStats {
            cand: c1,
            agree: agree1,
            total: total1,
            runner_up: runner1,
            match_order: eff_order0,
            bucket: base_bucket,
            confidence_ppm: 0,
        };
        st0.confidence_ppm = self.estimate_step_confidence_ppm(st0, w2, w3, c2, text_provider);
        steps.push(st0);

        for s in 1..acc.cands.len() {
            let cs = acc.cands[s];
            let cs_next = acc.cands.get(s + 1).copied().unwrap_or(-1);
            let prev1 = acc.cands[s - 1];
            let prev2 = if s == 1 { w3 } else { acc.cands[s - 2] };
            let tot_s = acc.totals[s];
            let agr_s = acc.agrees[s];
            let run_s = acc.runners[s];
            let eff_l = eff_order0 + s as i32;
            if cs < 0 || tot_s <= 0 {
                break;
            }
            if order == 4 {
                if agr_s <= run_s || (has_mtp && run_s > 0 && eff_l < 8) {
                    break;
                }
                if self.is_rejected(prev2, prev1, cs)
                    || is_new_number_head(prev2, prev1, cs, text_provider, &self.config.control_tokens)
                    || (is_clause_break(cs, cs_next, text_provider, &self.config.control_tokens)
                        && eff_l < 6
                        && agr_s < 2)
                {
                    break;
                }
            } else {
                if agr_s != tot_s
                    || self.is_rejected(prev2, prev1, cs)
                    || is_clause_break(cs, cs_next, text_provider, &self.config.control_tokens)
                    || is_new_number_head(prev2, prev1, cs, text_provider, &self.config.control_tokens)
                    || !space_ok(
                        cs,
                        cs_next,
                        acc.agrees.get(s + 1).copied().unwrap_or(0),
                        acc.totals.get(s + 1).copied().unwrap_or(0),
                        prev1,
                    )
                {
                    break;
                }
                if order == 2
                    && !is_subword_cont(prev1, cs, cs_next, text_provider, &self.config.control_tokens)
                    && !(if s == 1 {
                        is_content_token(cs, text_provider, &self.config.control_tokens)
                    } else {
                        is_entity_or_num(cs, text_provider, &self.config.control_tokens)
                    })
                    && total1 < 2
                {
                    break;
                }
                if order == 1
                    && !is_subword_cont(prev1, cs, cs_next, text_provider, &self.config.control_tokens)
                    && !(s == 1
                        && (is_entity_or_num(cs, text_provider, &self.config.control_tokens)
                            || (text_provider.token_text(c1) == " "
                                && is_digit_tok(cs, text_provider, &self.config.control_tokens))))
                    && !(is_digit_tok(prev1, text_provider, &self.config.control_tokens)
                        && is_digit_tok(cs, text_provider, &self.config.control_tokens))
                {
                    break;
                }
            }
            let bucket = if order == 4 {
                (base_bucket + 1).min(4)
            } else {
                (base_bucket + s as i32).min(4)
            };
            let mut sts = StepStats {
                cand: cs,
                agree: agr_s,
                total: tot_s,
                runner_up: run_s,
                match_order: eff_l,
                bucket,
                confidence_ppm: 0,
            };
            sts.confidence_ppm =
                self.estimate_step_confidence_ppm(sts, prev2, prev1, cs_next, text_provider);
            if sts.confidence_ppm == 0 {
                break;
            }
            steps.push(sts);
        }
        steps
    }

    pub(super) fn estimate_step_confidence_ppm<P: TokenTextProvider>(
        &self,
        st: StepStats,
        prev2_id: i32,
        prev_id: i32,
        next_id: i32,
        text_provider: &P,
    ) -> u64 {
        if st.cand < 0 || st.total <= 0 || st.agree <= 0 {
            return 0;
        }
        let pi_1 = mul_div_round_u64(PROB_SCALE_PPM, st.agree as u64, st.total as u64);
        let pi_2 = mul_div_round_u64(PROB_SCALE_PPM, st.runner_up.max(0) as u64, st.total as u64);
        let margin = pi_1.saturating_sub(pi_2);

        let agree_bonus = (st.agree - 1).clamp(0, 2) as u64;
        let prior_ppm = if st.match_order >= 5 {
            940_000 + 20_000 * agree_bonus
        } else if st.match_order == 4 {
            880_000 + 40_000 * agree_bonus
        } else if st.match_order == 3 {
            750_000 + 70_000 * agree_bonus
        } else if st.match_order == 2 {
            640_000 + 100_000 * agree_bonus
        } else {
            560_000 + 120_000 * agree_bonus
        };

        let b = st.bucket.clamp(0, (DRAFTER_SURVIVAL_BUCKETS - 1) as i32) as usize;
        let mut conf = ema_u64(prior_ppm, self.bucket_emp_survival_ppm[b], 250_000);

        let consensus_factor = 550_000 + mul_div_round_u64(450_000, margin, PROB_SCALE_PPM);
        conf = mul_div_round_u64(conf, pi_1, PROB_SCALE_PPM);
        conf = mul_div_round_u64(conf, consensus_factor, PROB_SCALE_PPM);

        if st.match_order < 4 {
            let capped_margin = self.last_target_margin_ppm.min(4 * PROB_SCALE_PPM);
            let target_mod = clamp_u64(
                840_000
                    + mul_div_round_u64(160_000, self.last_target_prob_ppm, PROB_SCALE_PPM)
                    + mul_div_round_u64(15_000, capped_margin, PROB_SCALE_PPM),
                780_000,
                1_060_000,
            );
            conf = mul_div_round_u64(conf, target_mod, PROB_SCALE_PPM);
        }

        if is_subword_cont(prev_id, st.cand, next_id, text_provider, &self.config.control_tokens) {
            let cs = text_provider.token_text(st.cand);
            let bonus = if cs.bytes().next().is_some_and(|b| b.is_ascii_alphanumeric()) {
                100_000
            } else {
                50_000
            };
            conf = conf.saturating_add(bonus);
        } else if is_entity_or_num(prev_id, text_provider, &self.config.control_tokens)
            && is_entity_or_num(st.cand, text_provider, &self.config.control_tokens)
        {
            conf = conf.saturating_add(80_000);
        } else if prev2_id >= 0
            && is_content_token(prev_id, text_provider, &self.config.control_tokens)
            && is_content_token(st.cand, text_provider, &self.config.control_tokens)
        {
            conf = conf.saturating_add(50_000);
        }

        if is_clause_break(st.cand, next_id, text_provider, &self.config.control_tokens)
            && st.match_order < 5
        {
            conf = conf.saturating_sub(200_000);
        }
        clamp_u64(conf, 0, 990_000)
    }

    pub(super) fn schedule_prefix(&self, steps: &[StepStats]) -> usize {
        if steps.is_empty() {
            return 0;
        }
        let base_us = self.ema_step_us[0].max(5_000);
        // Require >= 15% expected speedup over single-token decode to enter batch verify.
        let mut best_num = PROB_SCALE_PPM;
        let mut best_den = base_us;
        let mut best_margin = 150_000u64;
        let mut best_len = 0usize;

        let mut survival_ppm = PROB_SCALE_PPM;
        let mut exp_adv_ppm = PROB_SCALE_PPM;
        for (idx, step) in steps.iter().enumerate() {
            let l = idx + 1;
            if step.confidence_ppm == 0 {
                break;
            }
            survival_ppm = mul_div_round_u64(survival_ppm, step.confidence_ppm, PROB_SCALE_PPM);
            exp_adv_ppm = exp_adv_ppm.saturating_add(survival_ppm);
            let t_ver = self.estimate_verify_us(l as i32);
            let rollback_cost = mul_div_round_u64(
                PROB_SCALE_PPM.saturating_sub(survival_ppm),
                self.ema_rollback_us,
                PROB_SCALE_PPM,
            );
            let exp_cost = t_ver.saturating_add(rollback_cost).max(1);

            if ratio_beats_with_margin(exp_adv_ppm, exp_cost, best_num, best_den, best_margin) {
                best_num = exp_adv_ppm;
                best_den = exp_cost;
                best_margin = 15_000; // 1.5% causal greedy margin for extending further.
                best_len = l;
            } else if l == 1 && steps.len() >= 2 && step.confidence_ppm >= 580_000 {
                continue;
            } else {
                break;
            }
        }
        best_len
    }

    pub(super) fn regime_horizon_cap(
        &self,
        best_match_len: i32,
        agree1: i32,
        runner1: i32,
        cur_in_think: bool,
        is_greedy: bool,
    ) -> usize {
        if !is_greedy {
            if cur_in_think {
                if (best_match_len >= 10 || (best_match_len >= 7 && agree1 >= 2))
                    && self.consec_full_accepts >= 2
                    && self.ema_cliff_waste_ppm < 350_000
                {
                    if self.consec_full_accepts >= 4 && best_match_len >= 12 {
                        15
                    } else {
                        7
                    }
                } else {
                    3
                }
            } else if (best_match_len <= 4 && agree1 < 2 && self.consec_full_accepts < 2)
                || (self.ema_cliff_waste_ppm >= 500_000
                    && self.consec_full_accepts == 0
                    && best_match_len < 8)
            {
                3
            } else if best_match_len <= 6 && agree1 < 2 && self.consec_full_accepts == 0 {
                7
            } else {
                MAX_EXTENSION_TOKENS
            }
        } else if self.config.greedy_think_clamp {
            if cur_in_think {
                if best_match_len >= 11
                    && runner1 == 0
                    && self.consec_full_accepts >= 2
                    && self.ema_cliff_waste_ppm < 300_000
                {
                    12
                } else if (best_match_len >= 9 || (best_match_len >= 7 && agree1 >= 2))
                    && runner1 == 0
                    && self.consec_full_accepts >= 1
                    && self.ema_cliff_waste_ppm < 300_000
                {
                    7
                } else {
                    3
                }
            } else if (best_match_len <= 5 && agree1 < 2 && self.consec_full_accepts == 0)
                || (self.ema_cliff_waste_ppm >= 450_000
                    && self.consec_full_accepts == 0
                    && best_match_len < 8)
            {
                3
            } else if best_match_len < 8 && agree1 < 2 && self.consec_full_accepts < 2 {
                7
            } else {
                MAX_EXTENSION_TOKENS
            }
        } else {
            MAX_EXTENSION_TOKENS
        }
    }

    pub(super) fn apply_mtp_opportunity_gate(
        &self,
        sched_len: usize,
        steps: &[StepStats],
        is_greedy: bool,
    ) -> usize {
        let mtp_would_run =
            self.last_target_prob_ppm >= 220_000 || self.last_target_margin_ppm >= 850_000;
        if !mtp_would_run {
            return if sched_len < 2 { 0 } else { sched_len };
        }
        if sched_len < 3 {
            return 0;
        }
        if is_greedy {
            let base_us = self.ema_step_us[0].max(5_000);
            let mut survival_ppm = PROB_SCALE_PPM;
            let mut exp_adv_ppm = PROB_SCALE_PPM;
            for step in &steps[..sched_len] {
                survival_ppm = mul_div_round_u64(survival_ppm, step.confidence_ppm, PROB_SCALE_PPM);
                exp_adv_ppm = exp_adv_ppm.saturating_add(survival_ppm);
            }
            let rollback_cost = mul_div_round_u64(
                PROB_SCALE_PPM.saturating_sub(survival_ppm),
                self.ema_rollback_us,
                PROB_SCALE_PPM,
            );
            let exp_cost = self
                .estimate_verify_us(sched_len as i32)
                .saturating_add(700)
                .saturating_add(rollback_cost)
                .max(1);
            if !ratio_beats_with_margin(exp_adv_ppm, exp_cost, PROB_SCALE_PPM, base_us, 550_000) {
                return 0;
            }
        }
        sched_len
    }

    pub(super) fn single_word_match_blocked<P: TokenTextProvider>(
        &self,
        history: &[i32],
        extra: &[i32],
        best_match_len: i32,
        agree1: i32,
        c1: i32,
        text_provider: &P,
    ) -> bool {
        let n_virt = history.len() + extra.len();
        let w3 = virt_at(history, extra, n_virt - 1);
        self.single_word_boundary_too_short(history, extra, best_match_len, agree1, text_provider)
            && !(is_entity_or_num(w3, text_provider, &self.config.control_tokens)
                && is_entity_or_num(c1, text_provider, &self.config.control_tokens))
    }

    pub(super) fn single_word_boundary_too_short<P: TokenTextProvider>(
        &self,
        history: &[i32],
        extra: &[i32],
        best_match_len: i32,
        agree1: i32,
        text_provider: &P,
    ) -> bool {
        if agree1 >= 2 {
            return false;
        }
        let n_virt = history.len() + extra.len();
        let w3 = virt_at(history, extra, n_virt - 1);
        let mut tail_word_toks = 2i32;
        while tail_word_toks < best_match_len && n_virt - 1 >= tail_word_toks as usize {
            let p_tok = virt_at(history, extra, (n_virt - 1) - tail_word_toks as usize);
            let c_tok = virt_at(history, extra, n_virt - tail_word_toks as usize);
            let n_tok = if tail_word_toks == 2 {
                w3
            } else {
                virt_at(history, extra, (n_virt + 1) - tail_word_toks as usize)
            };
            if !is_subword_cont(p_tok, c_tok, n_tok, text_provider, &self.config.control_tokens) {
                break;
            }
            tail_word_toks += 1;
        }
        best_match_len <= tail_word_toks
    }
}
