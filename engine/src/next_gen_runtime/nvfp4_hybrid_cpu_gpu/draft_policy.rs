// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer adaptive speculative draft-length policy, cost controller, and draft-source
//! dispatch (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/draft_policy.rs`).
//!
//! Ported from `Strata/Strata/src/spec/{draft_policy,controller,draft_source}.cpp` under the
//! repository integer-only mandate (`0` `f32`/`f64`, `0` float accumulators, `0` double-rounding):
//! - Probabilities, survival rates, and EMA weights use exact micro-unit fixed-point (`PROB_SCALE_PPM = 1_000_000`).
//! - Latencies use exact integer microseconds (`u64`).
//! - Throughput comparisons `E1 / C1 > (E2 / C2) * (1 + margin)` use overflow-free `u128`
//!   cross-multiplication (`E1 * C2 * 1_000_000 > E2 * C1 * (1_000_000 + margin_ppm)`).
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::{ngram_drafter, mod}`.
//! Calls: `std` only (`0` OS-specific APIs, `0` external crates).

/// Fixed-point denominator for probabilities, margins, and EMA weights (`1.0 == 1_000_000`).
pub const PROB_SCALE_PPM: u64 = 1_000_000;

/// Maximum speculative verify window size (`T = 1 + draft_count`) tracked by [`DraftPolicy`].
pub const DRAFT_POLICY_MAX_WINDOW: usize = 8;

/// Number of match-length confidence buckets for lookup and chained-lookup acceptance tracking.
pub const DRAFT_POLICY_BUCKETS: usize = 4;

/// Maximum draft count tracked by [`SpecController`].
pub const SPEC_CONTROLLER_MAX_DRAFT: usize = 8;

/// Prior relative round cost shape by window size `T = 1..=8` (scaled by `PROB_SCALE_PPM`).
/// Used only to extrapolate unmeasured window sizes from measured ones.
const PRIOR_SHAPE_PPM: [u64; DRAFT_POLICY_MAX_WINDOW + 1] = [
    0,
    1_000_000,
    1_350_000,
    1_700_000,
    2_050_000,
    2_450_000,
    2_850_000,
    3_250_000,
    3_600_000,
];

/// EMA smoothing weight for measured round durations (`0.10`).
const COST_ALPHA_PPM: u64 = 100_000;

/// EMA smoothing weight for observed MTP committed-token counts (`0.05`).
const MTP_TOKEN_ALPHA_PPM: u64 = 50_000;

/// Multiplicative decay applied to lookup hit/miss counters each round (`0.97`).
const LOOKUP_DECAY_PPM: u64 = 970_000;

/// Prior conditional lookup acceptance rate per match-length bucket (`0.75, 0.88, 0.93, 0.96`).
const LOOKUP_PRIOR_Q_PPM: [u64; DRAFT_POLICY_BUCKETS] = [750_000, 880_000, 930_000, 960_000];

/// Prior conditional chained-lookup acceptance rate per bucket (`0.45, 0.65, 0.80, 0.90`).
const CHAIN_PRIOR_Q_PPM: [u64; DRAFT_POLICY_BUCKETS] = [450_000, 650_000, 800_000, 900_000];

/// Equivalent observation weight of the prior rate (`4` observations, in `PROB_SCALE_PPM` units).
const PRIOR_WEIGHT_SCALED: u64 = 4 * PROB_SCALE_PPM;

/// Number of trial observations before a guessed cost can veto a confident lookup window.
const PROBE_MIN_OBSERVATIONS: u64 = 3;

/// Number of rounds without observing a window size before re-measuring its cost.
const STALE_ROUNDS_THRESHOLD: u64 = 300;

/// Default fallback cost for a single-token window before any measurement (`1000 us`).
const DEFAULT_UNMEASURED_UNIT_US: u64 = 1_000;

/// Minimum confidence (`0.85`) to probe an unmeasured or stale plain-lookup window.
const LOOKUP_PROBE_MIN_RATE_PPM: u64 = 850_000;

/// Minimum joint confidence (`p_mtp * chain_rate >= 0.60`) to probe a stale chained window.
const CHAIN_PROBE_MIN_RATE_PPM: u64 = 600_000;

/// Maximum per-size observation weight when interpolating unmeasured window costs.
const MAX_COST_INTERP_WEIGHT: u64 = 20;

/// Pure-integer bimodal top-2 drafting gate (`§6.3`, replaces duplicate `f64`
/// `calibrate_tree_topk4_probs` from `r9700`).
///
/// Returns `true` when step-0 probabilities exhibit a bimodal split where a single top-2 fork
/// (`M <= 8`) pays off: `q1 >= 0.20 && q0 + q1 >= 0.55 && q0 < 0.65` in exact `u64`
/// cross-multiplication over Q30 (`2^30`). Strictly a drafting heuristic — never used in
/// verification or rejection sampling.
#[inline]
pub const fn should_stop_linear_and_fork_top2_q30(q0_q30: u32, q1_q30: u32) -> bool {
    const Q30_ONE: u64 = 1u64 << 30;
    let q0 = q0_q30 as u64;
    let q1 = q1_q30 as u64;
    q1 * 100 >= 20 * Q30_ONE
        && q0.saturating_add(q1) * 100 >= 55 * Q30_ONE
        && q0 * 100 < 65 * Q30_ONE
}

/// Clamp `value` into `[lo, hi]`.
#[inline]
pub(crate) const fn clamp_u64(value: u64, lo: u64, hi: u64) -> u64 {
    if value < lo {
        lo
    } else if value > hi {
        hi
    } else {
        value
    }
}

/// Compute `round(value * mul / div)` using `u128` intermediates. Returns `0` when `div == 0`.
#[inline]
pub(crate) const fn mul_div_round_u64(value: u64, mul: u64, div: u64) -> u64 {
    if div == 0 {
        return 0;
    }
    let prod = (value as u128) * (mul as u128) + ((div as u128) / 2);
    let quot = prod / (div as u128);
    if quot > (u64::MAX as u128) {
        u64::MAX
    } else {
        quot as u64
    }
}

/// Exponential moving average step in exact integer arithmetic:
/// `round(((PROB_SCALE_PPM - alpha_ppm) * prev + alpha_ppm * sample) / PROB_SCALE_PPM)`.
#[inline]
pub(crate) const fn ema_u64(prev: u64, sample: u64, alpha_ppm: u64) -> u64 {
    let clamped_alpha = clamp_u64(alpha_ppm, 0, PROB_SCALE_PPM);
    let keep = (PROB_SCALE_PPM - clamped_alpha) as u128;
    let take = clamped_alpha as u128;
    let scale = PROB_SCALE_PPM as u128;
    let num = keep * (prev as u128) + take * (sample as u128) + (scale / 2);
    let quot = num / scale;
    if quot > (u64::MAX as u128) {
        u64::MAX
    } else {
        quot as u64
    }
}

/// Exact overflow-free throughput comparison: returns `true` iff `num_a / den_a > num_b / den_b`.
/// Returns `false` if either denominator is zero.
#[inline]
pub(crate) const fn ratio_greater(num_a: u64, den_a: u64, num_b: u64, den_b: u64) -> bool {
    if den_a == 0 || den_b == 0 {
        return false;
    }
    (num_a as u128) * (den_b as u128) > (num_b as u128) * (den_a as u128)
}

/// Exact overflow-free margin comparison: returns `true` iff
/// `num_a / den_a > (num_b / den_b) * (1 + margin_ppm / PROB_SCALE_PPM)`.
/// Returns `false` if either denominator is zero.
///
/// Caller inputs are expected in bounded PPM/microsecond units (product fits in `u128` without
/// wraparound; checked via saturating multiplication so extreme synthetic values cannot silently wrap).
#[inline]
pub(crate) const fn ratio_beats_with_margin(
    num_a: u64,
    den_a: u64,
    num_b: u64,
    den_b: u64,
    margin_ppm: u64,
) -> bool {
    if den_a == 0 || den_b == 0 {
        return false;
    }
    let scale = PROB_SCALE_PPM as u128;
    let factor = scale + (margin_ppm as u128);
    let lhs = (num_a as u128)
        .saturating_mul(den_b as u128)
        .saturating_mul(scale);
    let rhs = (num_b as u128)
        .saturating_mul(den_a as u128)
        .saturating_mul(factor);
    lhs > rhs
}

/// Proposal metadata returned by a [`DraftSource`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DraftProposal {
    /// Number of candidate tokens written into the caller's output buffer (`0` = no proposal).
    pub tokens_written: usize,
    /// Trailing context match length supporting this proposal.
    pub match_len: usize,
}

/// Pluggable draft-token source (for example, prompt suffix lookup or an external retrieval store).
///
/// Implementations never affect model outputs: every proposed token is verified by the target model.
pub trait DraftSource {
    /// Human-readable name for telemetry and diagnostics.
    fn name(&self) -> &str;
    /// Clear sequence state at the start of a new request.
    fn reset(&mut self) {}
    /// Append newly committed context tokens (prompt or accepted outputs), in order.
    fn append(&mut self, _tokens: &[i32]) {}
    /// Propose up to `max_drafts` tokens continuing `tail`. The last `pending_count` tokens in
    /// `tail` are unverified drafts that have not been passed to `append`.
    fn propose(
        &mut self,
        tail: &[i32],
        pending_count: usize,
        max_drafts: usize,
        out: &mut Vec<i32>,
    ) -> DraftProposal;
}

/// Outcome of polling a primary draft source followed by optional extra sources.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SelectedProposal {
    /// Number of tokens written to `out`.
    pub tokens_written: usize,
    /// Match length of the winning proposal (`0` if none met `min_match`).
    pub match_len: usize,
    /// `Some(0)` for `primary`, `Some(1 + idx)` for `extras[idx]`, or `None` if no proposal won.
    pub source_index: Option<usize>,
}

/// Query `primary` and then each source in `extras`; pick the proposal with the longest match of
/// at least `min_match` (ties retain the earlier source).
pub fn propose_from_sources(
    primary: &mut dyn DraftSource,
    extras: &mut [&mut dyn DraftSource],
    tail: &[i32],
    pending_count: usize,
    max_drafts: usize,
    min_match: usize,
    out: &mut Vec<i32>,
) -> SelectedProposal {
    out.clear();
    if max_drafts == 0 {
        return SelectedProposal::default();
    }

    let mut scratch = Vec::with_capacity(max_drafts);
    let mut best = SelectedProposal::default();

    let mut consider = |source: &mut dyn DraftSource, source_index: usize| {
        scratch.clear();
        let prop = source.propose(tail, pending_count, max_drafts, &mut scratch);
        let written = prop.tokens_written.min(scratch.len()).min(max_drafts);
        if written == 0 || prop.match_len < min_match || prop.match_len <= best.match_len {
            return;
        }
        out.clear();
        out.extend_from_slice(&scratch[..written]);
        best = SelectedProposal {
            tokens_written: written,
            match_len: prop.match_len,
            source_index: Some(source_index),
        };
    };

    consider(primary, 0);
    for (idx, extra) in extras.iter_mut().enumerate() {
        consider(*extra, idx + 1);
    }
    best
}

/// Window decision returned by [`DraftPolicy::choose`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DraftPick {
    /// `true` to verify the lookup proposal; `false` to keep the MTP window.
    pub use_lookup: bool,
    /// Total verify window size (`1 + draft_count`), clamped into `1..=max_window`.
    pub window_size: usize,
}

/// Online per-round chooser between an MTP draft window and a suffix-lookup window, plus
/// optional lookup chaining on top of an MTP window.
///
/// Compares expected committed tokens per microsecond (`E / cost_us`) with exact `u128`
/// cross-multiplication.
#[derive(Clone, Debug)]
pub struct DraftPolicy {
    max_window: usize,
    margin_ppm: u64,
    cost_us: [u64; DRAFT_POLICY_MAX_WINDOW + 1],
    cost_count: [u64; DRAFT_POLICY_MAX_WINDOW + 1],
    mtp_tokens_ppm: [u64; DRAFT_POLICY_MAX_WINDOW + 1],
    mtp_count: [u64; DRAFT_POLICY_MAX_WINDOW + 1],
    lookup_ok_scaled: [u64; DRAFT_POLICY_BUCKETS],
    lookup_bad_scaled: [u64; DRAFT_POLICY_BUCKETS],
    chain_ok_scaled: [u64; DRAFT_POLICY_BUCKETS],
    chain_bad_scaled: [u64; DRAFT_POLICY_BUCKETS],
    rounds: u64,
    last_measured_round: [u64; DRAFT_POLICY_MAX_WINDOW + 1],
}

impl DraftPolicy {
    /// Construct a new policy with maximum window `max_window` (`1..=8`) and relative speedup
    /// threshold `margin_ppm` (for example, `30_000` for `3%`).
    pub fn new(max_window: usize, margin_ppm: u64) -> Self {
        Self {
            max_window: max_window.clamp(1, DRAFT_POLICY_MAX_WINDOW),
            margin_ppm,
            cost_us: [0; DRAFT_POLICY_MAX_WINDOW + 1],
            cost_count: [0; DRAFT_POLICY_MAX_WINDOW + 1],
            mtp_tokens_ppm: [0; DRAFT_POLICY_MAX_WINDOW + 1],
            mtp_count: [0; DRAFT_POLICY_MAX_WINDOW + 1],
            lookup_ok_scaled: [0; DRAFT_POLICY_BUCKETS],
            lookup_bad_scaled: [0; DRAFT_POLICY_BUCKETS],
            chain_ok_scaled: [0; DRAFT_POLICY_BUCKETS],
            chain_bad_scaled: [0; DRAFT_POLICY_BUCKETS],
            rounds: 0,
            last_measured_round: [0; DRAFT_POLICY_MAX_WINDOW + 1],
        }
    }

    /// Map a suffix match length into one of the four confidence buckets.
    #[inline]
    pub const fn bucket(match_len: usize) -> usize {
        if match_len < 6 {
            0
        } else if match_len < 12 {
            1
        } else if match_len < 24 {
            2
        } else {
            3
        }
    }

    /// Posterior conditional acceptance rate (in `ppm`) for plain lookup drafts.
    pub fn lookup_rate_ppm(&self, match_len: usize) -> u64 {
        let b = Self::bucket(match_len);
        Self::posterior_rate_ppm(
            self.lookup_ok_scaled[b],
            self.lookup_bad_scaled[b],
            LOOKUP_PRIOR_Q_PPM[b],
        )
    }

    /// Posterior conditional acceptance rate (in `ppm`) for chained lookup drafts.
    pub fn chain_rate_ppm(&self, match_len: usize) -> u64 {
        let b = Self::bucket(match_len);
        Self::posterior_rate_ppm(
            self.chain_ok_scaled[b],
            self.chain_bad_scaled[b],
            CHAIN_PRIOR_Q_PPM[b],
        )
    }

    /// Estimated round duration in microseconds for window size `window_size`.
    /// Falls back to a weighted prior-shape extrapolation when unmeasured.
    pub fn cost_us(&self, window_size: usize) -> u64 {
        let t = window_size.clamp(1, DRAFT_POLICY_MAX_WINDOW);
        if self.cost_count[t] > 0 {
            return self.cost_us[t].max(1);
        }
        let mut weighted_num: u128 = 0;
        let mut weighted_den: u128 = 0;
        let shape_t = PRIOR_SHAPE_PPM[t] as u128;
        for u in 1..=DRAFT_POLICY_MAX_WINDOW {
            if self.cost_count[u] > 0 {
                let weight = self.cost_count[u].min(MAX_COST_INTERP_WEIGHT) as u128;
                let shape_u = PRIOR_SHAPE_PPM[u] as u128;
                let scaled = (self.cost_us[u] as u128) * shape_t;
                weighted_num += (weight * scaled + shape_u / 2) / shape_u;
                weighted_den += weight;
            }
        }
        if weighted_den > 0 {
            let est = (weighted_num + weighted_den / 2) / weighted_den;
            (est as u64).max(1)
        } else {
            mul_div_round_u64(DEFAULT_UNMEASURED_UNIT_US, PRIOR_SHAPE_PPM[t], PROB_SCALE_PPM).max(1)
        }
    }

    /// Expected tokens committed by an MTP window of size `window_size` (in `ppm`).
    pub fn mtp_expected_tokens_ppm(&self, window_size: usize) -> u64 {
        let t = window_size.clamp(1, DRAFT_POLICY_MAX_WINDOW);
        if self.mtp_count[t] > 0 {
            return self.mtp_tokens_ppm[t];
        }
        // Prior: 1.0 + 0.7 * (t - 1) tokens before measuring this window size.
        PROB_SCALE_PPM + 700_000 * ((t - 1) as u64)
    }

    /// Choose between the MTP window (`mtp_window`) and a suffix-lookup window up to `lookup_len`.
    pub fn choose(&self, mtp_window: usize, lookup_len: usize, match_len: usize) -> DraftPick {
        let t_mtp = mtp_window.clamp(1, self.max_window);
        let mut pick = DraftPick {
            use_lookup: false,
            window_size: t_mtp,
        };
        if lookup_len == 0 || self.max_window <= 1 {
            return pick;
        }

        let base_tokens = self.mtp_expected_tokens_ppm(t_mtp);
        let base_cost = self.cost_us(t_mtp);
        let q = self.lookup_rate_ppm(match_len);
        let max_k = lookup_len.min(self.max_window - 1);

        let mut expected_ppm = PROB_SCALE_PPM;
        let mut survival_ppm = PROB_SCALE_PPM;
        let mut best_tokens: u64 = 0;
        let mut best_cost: u64 = 1;
        let mut best_window: usize = 0;

        for k in 1..=max_k {
            survival_ppm = mul_div_round_u64(survival_ppm, q, PROB_SCALE_PPM);
            expected_ppm += survival_ppm;
            let cand_cost = self.cost_us(k + 1);
            if best_window == 0 || ratio_greater(expected_ppm, cand_cost, best_tokens, best_cost) {
                best_tokens = expected_ppm;
                best_cost = cand_cost;
                best_window = k + 1;
            }
        }

        let full_window = max_k + 1;
        if best_window > 0
            && ratio_beats_with_margin(best_tokens, best_cost, base_tokens, base_cost, self.margin_ppm)
        {
            pick.use_lookup = true;
            pick.window_size = best_window;
            if best_window < full_window
                && q >= LOOKUP_PROBE_MIN_RATE_PPM
                && self.is_stale(full_window)
            {
                pick.window_size = full_window;
            }
            return pick;
        }

        if full_window > pick.window_size
            && (self.cost_count[full_window] < PROBE_MIN_OBSERVATIONS || self.is_stale(full_window))
            && q >= LOOKUP_PROBE_MIN_RATE_PPM
        {
            pick.use_lookup = true;
            pick.window_size = full_window;
        }
        pick
    }

    /// Record the outcome of one verify round (`round_us` in integer microseconds).
    pub fn observe(
        &mut self,
        used_lookup: bool,
        window_size: usize,
        accepted: usize,
        match_len: usize,
        round_us: u64,
    ) {
        let t = window_size.clamp(1, DRAFT_POLICY_MAX_WINDOW);
        self.record_cost(t, round_us);
        self.rounds = self.rounds.saturating_add(1);
        if used_lookup {
            let b = Self::bucket(match_len);
            let ok_add = (accepted as u64).saturating_mul(PROB_SCALE_PPM);
            let bad_add = if accepted + 1 < t { PROB_SCALE_PPM } else { 0 };
            self.lookup_ok_scaled[b] =
                mul_div_round_u64(self.lookup_ok_scaled[b], LOOKUP_DECAY_PPM, PROB_SCALE_PPM)
                    .saturating_add(ok_add);
            self.lookup_bad_scaled[b] =
                mul_div_round_u64(self.lookup_bad_scaled[b], LOOKUP_DECAY_PPM, PROB_SCALE_PPM)
                    .saturating_add(bad_add);
        } else {
            self.record_mtp_tokens(t, accepted);
        }
    }

    /// Choose how many lookup tokens (`0..=min(available, max_window - mtp_window)`) to append
    /// after an MTP window whose drafts all survive with probability `p_mtp_ppm`.
    pub fn chain(
        &self,
        mtp_window: usize,
        p_mtp_ppm: u64,
        available_lookup: usize,
        match_len: usize,
    ) -> usize {
        let t_mtp = mtp_window.clamp(1, self.max_window);
        let max_k = available_lookup.min(self.max_window.saturating_sub(t_mtp));
        if max_k == 0 {
            return 0;
        }
        let e0 = self.mtp_expected_tokens_ppm(t_mtp);
        let base_cost = self.cost_us(t_mtp);
        let c = self.chain_rate_ppm(match_len);
        let p_mtp = clamp_u64(p_mtp_ppm, 0, PROB_SCALE_PPM);

        let mut gain_ppm: u64 = 0;
        let mut survival_ppm = PROB_SCALE_PPM;
        let mut best_tokens: u64 = 0;
        let mut best_cost: u64 = 1;
        let mut best_k: usize = 0;

        for k in 1..=max_k {
            survival_ppm = mul_div_round_u64(survival_ppm, c, PROB_SCALE_PPM);
            gain_ppm = gain_ppm.saturating_add(survival_ppm);
            let total_tokens = e0.saturating_add(mul_div_round_u64(p_mtp, gain_ppm, PROB_SCALE_PPM));
            let cand_cost = self.cost_us(t_mtp + k);
            if best_k == 0 || ratio_greater(total_tokens, cand_cost, best_tokens, best_cost) {
                best_tokens = total_tokens;
                best_cost = cand_cost;
                best_k = k;
            }
        }

        let joint_ppm = mul_div_round_u64(p_mtp, c, PROB_SCALE_PPM);
        let full_window = t_mtp + max_k;
        if best_k > 0
            && ratio_beats_with_margin(best_tokens, best_cost, e0, base_cost, self.margin_ppm)
        {
            if best_k < max_k && joint_ppm >= CHAIN_PROBE_MIN_RATE_PPM && self.is_stale(full_window)
            {
                return max_k;
            }
            return best_k;
        }

        if (self.cost_count[full_window] < PROBE_MIN_OBSERVATIONS || self.is_stale(full_window))
            && joint_ppm >= CHAIN_PROBE_MIN_RATE_PPM
        {
            return max_k;
        }
        0
    }

    /// Record the outcome of a chained `(MTP + lookup)` verify round.
    pub fn observe_chain(
        &mut self,
        mtp_window: usize,
        chained_len: usize,
        accepted: usize,
        match_len: usize,
        round_us: u64,
    ) {
        let t_total = (mtp_window + chained_len).clamp(1, DRAFT_POLICY_MAX_WINDOW);
        self.record_cost(t_total, round_us);
        self.rounds = self.rounds.saturating_add(1);

        let mtp_drafts = mtp_window.saturating_sub(1);
        let mtp_accepted = accepted.min(mtp_drafts);
        self.record_mtp_tokens(mtp_window.clamp(1, DRAFT_POLICY_MAX_WINDOW), mtp_accepted);

        if accepted < mtp_drafts {
            // The chain suffix was never reached; do not penalize or credit lookup statistics.
            return;
        }
        let b = Self::bucket(match_len);
        let chain_accepted = accepted - mtp_drafts;
        let ok_add = (chain_accepted as u64).saturating_mul(PROB_SCALE_PPM);
        let bad_add = if chain_accepted < chained_len {
            PROB_SCALE_PPM
        } else {
            0
        };
        self.chain_ok_scaled[b] =
            mul_div_round_u64(self.chain_ok_scaled[b], LOOKUP_DECAY_PPM, PROB_SCALE_PPM)
                .saturating_add(ok_add);
        self.chain_bad_scaled[b] =
            mul_div_round_u64(self.chain_bad_scaled[b], LOOKUP_DECAY_PPM, PROB_SCALE_PPM)
                .saturating_add(bad_add);
    }

    fn posterior_rate_ppm(ok_scaled: u64, bad_scaled: u64, prior_q_ppm: u64) -> u64 {
        let prior_num = (PRIOR_WEIGHT_SCALED as u128) * (prior_q_ppm as u128);
        let num = (ok_scaled as u128) * (PROB_SCALE_PPM as u128) + prior_num;
        let den = (ok_scaled as u128) + (bad_scaled as u128) + (PRIOR_WEIGHT_SCALED as u128);
        if den == 0 {
            return prior_q_ppm;
        }
        let rate = (num + den / 2) / den;
        clamp_u64(rate as u64, 0, PROB_SCALE_PPM)
    }

    fn record_cost(&mut self, t: usize, round_us: u64) {
        if round_us == 0 {
            return;
        }
        self.cost_us[t] = if self.cost_count[t] > 0 {
            ema_u64(self.cost_us[t], round_us, COST_ALPHA_PPM)
        } else {
            round_us
        };
        self.cost_count[t] = self.cost_count[t].saturating_add(1);
        self.last_measured_round[t] = self.rounds;
    }

    fn record_mtp_tokens(&mut self, t: usize, accepted: usize) {
        let committed_ppm = ((accepted + 1) as u64).saturating_mul(PROB_SCALE_PPM);
        self.mtp_tokens_ppm[t] = if self.mtp_count[t] > 0 {
            ema_u64(self.mtp_tokens_ppm[t], committed_ppm, MTP_TOKEN_ALPHA_PPM)
        } else {
            committed_ppm
        };
        self.mtp_count[t] = self.mtp_count[t].saturating_add(1);
    }

    #[inline]
    fn is_stale(&self, t: usize) -> bool {
        self.cost_count[t] > 0
            && self.rounds.saturating_sub(self.last_measured_round[t]) > STALE_ROUNDS_THRESHOLD
    }
}

/// Hardware cost model for [`SpecController`] in exact integer microseconds and `ppm` ratios.
///
/// Ported from `Strata/Strata/include/strata/spec/controller.hpp`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecCostModel {
    pub dense_us: u64,
    pub dense_ratio_ppm: [u64; SPEC_CONTROLLER_MAX_DRAFT + 1],
    pub cpu_all_miss_us: u64,
    pub hit_rate_ppm: u64,
    pub distinct_ratio_ppm: [u64; SPEC_CONTROLLER_MAX_DRAFT + 1],
    pub extra_use_cost_ppm: u64,
    pub sync_us: u64,
    pub mtp_draft_us: u64,
    pub lookup_draft_us: u64,
}

impl Default for SpecCostModel {
    fn default() -> Self {
        Self {
            dense_us: 11_000,
            dense_ratio_ppm: [
                1_000_000, 1_050_000, 1_300_000, 1_450_000, 1_850_000, 2_200_000, 2_600_000,
                3_000_000, 3_300_000,
            ],
            cpu_all_miss_us: 15_800,
            hit_rate_ppm: 550_000,
            distinct_ratio_ppm: [
                1_000_000, 1_700_000, 2_310_000, 2_880_000, 3_400_000, 3_890_000, 4_350_000,
                4_800_000, 5_200_000,
            ],
            extra_use_cost_ppm: 250_000,
            sync_us: 2_400,
            mtp_draft_us: 1_200,
            lookup_draft_us: 10,
        }
    }
}

impl SpecCostModel {
    /// Estimated step latency (in integer microseconds) to draft and verify `draft_count` tokens.
    pub fn step_us(&self, draft_count: usize, use_mtp: bool) -> u64 {
        let verify_tokens = (draft_count + 1).clamp(1, SPEC_CONTROLLER_MAX_DRAFT + 1);
        let idx = verify_tokens - 1;
        let dense = mul_div_round_u64(self.dense_us, self.dense_ratio_ppm[idx], PROB_SCALE_PPM);

        let miss_rate_ppm = PROB_SCALE_PPM.saturating_sub(clamp_u64(self.hit_rate_ppm, 0, PROB_SCALE_PPM));
        let distinct_ppm = self.distinct_ratio_ppm[idx].max(1);
        let n_scaled = (verify_tokens as u64).saturating_mul(PROB_SCALE_PPM);
        // extra_uses_ppm = max(0, (n / u) - 1) in ppm.
        let uses_per_expert_ppm = mul_div_round_u64(n_scaled, PROB_SCALE_PPM, distinct_ppm);
        let extra_uses_ppm = uses_per_expert_ppm.saturating_sub(PROB_SCALE_PPM);
        let use_factor_ppm = PROB_SCALE_PPM
            .saturating_add(mul_div_round_u64(self.extra_use_cost_ppm, extra_uses_ppm, PROB_SCALE_PPM));

        let cpu_miss_scaled = mul_div_round_u64(self.cpu_all_miss_us, miss_rate_ppm, PROB_SCALE_PPM);
        let cpu_distinct = mul_div_round_u64(cpu_miss_scaled, distinct_ppm, PROB_SCALE_PPM);
        let cpu = mul_div_round_u64(cpu_distinct, use_factor_ppm, PROB_SCALE_PPM);

        let per_draft_us = if use_mtp {
            self.mtp_draft_us
        } else {
            self.lookup_draft_us
        };
        let draft = (draft_count as u64).saturating_mul(per_draft_us);
        dense
            .saturating_add(cpu)
            .saturating_add(self.sync_us)
            .saturating_add(draft)
            .max(1)
    }
}

/// Drafter source chosen by [`SpecController`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum SpecDraftSource {
    None,
    Lookup,
    Mtp,
}

/// Chosen speculation plan for one decode step.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SpecChoice {
    pub source: SpecDraftSource,
    pub draft_count: usize,
    /// Expected committed tokens scaled by `PROB_SCALE_PPM`.
    pub expected_tokens_ppm: u64,
    /// Estimated total step cost in integer microseconds.
    pub step_cost_us: u64,
}

/// Per-step speculative source and draft-count controller maximizing `E[committed] / step_us`.
#[derive(Clone, Debug)]
pub struct SpecController {
    cost: SpecCostModel,
    min_gain_ppm: u64,
    ema_alpha_ppm: u64,
    mtp_accept_ppm: [u64; SPEC_CONTROLLER_MAX_DRAFT],
    lookup_accept_ppm: [u64; DRAFT_POLICY_BUCKETS],
}

impl SpecController {
    /// Construct a controller with defaults matching Strata's initial acceptance priors.
    pub fn new(cost: SpecCostModel, min_gain_ppm: u64, ema_alpha_ppm: u64) -> Self {
        Self {
            cost,
            min_gain_ppm,
            ema_alpha_ppm: clamp_u64(ema_alpha_ppm, 0, PROB_SCALE_PPM),
            mtp_accept_ppm: [860_000; SPEC_CONTROLLER_MAX_DRAFT],
            lookup_accept_ppm: [350_000, 600_000, 800_000, 920_000],
        }
    }

    #[inline]
    pub const fn bucket(match_len: usize) -> usize {
        if match_len >= 16 {
            3
        } else if match_len >= 8 {
            2
        } else if match_len >= 5 {
            1
        } else {
            0
        }
    }

    pub fn mtp_accept_ppm(&self, position: usize) -> u64 {
        self.mtp_accept_ppm[position.min(SPEC_CONTROLLER_MAX_DRAFT - 1)]
    }

    pub fn lookup_accept_ppm(&self, match_len: usize) -> u64 {
        self.lookup_accept_ppm[Self::bucket(match_len)]
    }

    pub fn cost(&self) -> &SpecCostModel {
        &self.cost
    }

    /// Choose the highest-throughput drafting action, requiring `>= min_gain_ppm` over plain decode.
    pub fn choose(&self, lookup_available: usize, lookup_match: usize, mtp_ready: bool) -> SpecChoice {
        let base_cost = self.cost.step_us(0, false);
        let baseline = SpecChoice {
            source: SpecDraftSource::None,
            draft_count: 0,
            expected_tokens_ppm: PROB_SCALE_PPM,
            step_cost_us: base_cost,
        };
        let mut best = baseline;

        let mut consider = |source: SpecDraftSource, k: usize, exp_ppm: u64| {
            let cost_us = self.cost.step_us(k, source == SpecDraftSource::Mtp);
            if ratio_greater(exp_ppm, cost_us, best.expected_tokens_ppm, best.step_cost_us) {
                best = SpecChoice {
                    source,
                    draft_count: k,
                    expected_tokens_ppm: exp_ppm,
                    step_cost_us: cost_us,
                };
            }
        };

        let lk = lookup_available.min(SPEC_CONTROLLER_MAX_DRAFT);
        let q = self.lookup_accept_ppm(lookup_match);
        for k in 1..=lk {
            let exp_ppm = Self::expected_tokens_ppm(&[q], k, true);
            consider(SpecDraftSource::Lookup, k, exp_ppm);
        }

        if mtp_ready {
            for k in 1..=SPEC_CONTROLLER_MAX_DRAFT {
                let exp_ppm = Self::expected_tokens_ppm(&self.mtp_accept_ppm, k, false);
                consider(SpecDraftSource::Mtp, k, exp_ppm);
            }
        }

        if best.source != SpecDraftSource::None
            && !ratio_beats_with_margin(
                best.expected_tokens_ppm,
                best.step_cost_us,
                baseline.expected_tokens_ppm,
                baseline.step_cost_us,
                self.min_gain_ppm,
            )
        {
            return baseline;
        }
        best
    }

    /// Update conditional acceptance rates after verifying `choice.draft_count` tokens.
    pub fn observe(&mut self, choice: SpecChoice, accepted: usize, lookup_match: usize) {
        if choice.source == SpecDraftSource::None || choice.draft_count == 0 {
            return;
        }
        let k = choice.draft_count.min(SPEC_CONTROLLER_MAX_DRAFT);
        let acc = accepted.min(k);
        let seen = (acc + 1).min(k);
        let bucket = Self::bucket(lookup_match);

        for pos in 0..seen {
            let sample = if pos < acc { PROB_SCALE_PPM } else { 0 };
            match choice.source {
                SpecDraftSource::Mtp => {
                    self.mtp_accept_ppm[pos] =
                        ema_u64(self.mtp_accept_ppm[pos], sample, self.ema_alpha_ppm);
                }
                SpecDraftSource::Lookup => {
                    self.lookup_accept_ppm[bucket] =
                        ema_u64(self.lookup_accept_ppm[bucket], sample, self.ema_alpha_ppm);
                }
                SpecDraftSource::None => {}
            }
        }

        if choice.source == SpecDraftSource::Mtp && acc == k && k < SPEC_CONTROLLER_MAX_DRAFT {
            let deepest = self.mtp_accept_ppm[k - 1];
            for pos in k..SPEC_CONTROLLER_MAX_DRAFT {
                self.mtp_accept_ppm[pos] =
                    ema_u64(self.mtp_accept_ppm[pos], deepest, self.ema_alpha_ppm);
            }
        }
    }

    fn expected_tokens_ppm(probs: &[u64], k: usize, same: bool) -> u64 {
        let mut expected = PROB_SCALE_PPM;
        let mut survival = PROB_SCALE_PPM;
        for pos in 0..k {
            let p = if same { probs[0] } else { probs[pos] };
            survival = mul_div_round_u64(survival, p, PROB_SCALE_PPM);
            expected = expected.saturating_add(survival);
        }
        expected
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockSource {
        label: &'static str,
        tokens: Vec<i32>,
        match_len: usize,
    }

    impl DraftSource for MockSource {
        fn name(&self) -> &str {
            self.label
        }

        fn propose(
            &mut self,
            _tail: &[i32],
            _pending_count: usize,
            max_drafts: usize,
            out: &mut Vec<i32>,
        ) -> DraftProposal {
            let written = self.tokens.len().min(max_drafts);
            out.extend_from_slice(&self.tokens[..written]);
            DraftProposal {
                tokens_written: written,
                match_len: self.match_len,
            }
        }
    }

    #[test]
    fn test_exact_ratio_and_ema_helpers() {
        assert!(ratio_greater(3, 2, 4, 3));
        assert!(!ratio_greater(4, 3, 3, 2));
        assert!(!ratio_greater(2, 2, 1, 1));
        assert!(!ratio_greater(5, 0, 1, 1));

        // 1.50 vs 1.40 with 5% margin => 1.47 < 1.50 (true); with 10% margin => 1.54 > 1.50 (false).
        assert!(ratio_beats_with_margin(150, 100, 140, 100, 50_000));
        assert!(!ratio_beats_with_margin(150, 100, 140, 100, 100_000));

        // Exact EMA rounding: 0.85 * 20_000 + 0.15 * 30_000 = 21_500.
        assert_eq!(ema_u64(20_000, 30_000, 150_000), 21_500);
        assert_eq!(ema_u64(1_000_000, 0, 80_000), 920_000);
    }

    #[test]
    fn test_draft_policy_choose_observe_and_staleness_probe() {
        let mut policy = DraftPolicy::new(8, 30_000);
        for _ in 0..5 {
            policy.observe(false, 4, 2, 0, 20_000);
            policy.observe(true, 8, 7, 24, 22_000);
        }
        let pick = policy.choose(4, 7, 24);
        assert!(pick.use_lookup);
        assert_eq!(pick.window_size, 8);

        // Drive window 8 stale after 301 rounds without measuring size 8.
        for _ in 0..301 {
            policy.observe(false, 4, 3, 0, 18_000);
        }
        let probe_pick = policy.choose(4, 7, 24);
        assert!(probe_pick.use_lookup);
        assert_eq!(probe_pick.window_size, 8);
    }

    #[test]
    fn test_draft_policy_chain_respects_reached_rounds() {
        let mut policy = DraftPolicy::new(8, 30_000);
        let initial_chain_rate = policy.chain_rate_ppm(16);
        // Reject inside the MTP window (accepted=1 < mtp_window-1=3): chain stats must not change.
        policy.observe_chain(4, 3, 1, 16, 25_000);
        assert_eq!(policy.chain_rate_ppm(16), initial_chain_rate);

        // Reach the chain and accept all 3 chained tokens: chain rate must increase.
        policy.observe_chain(4, 3, 6, 16, 22_000);
        assert!(policy.chain_rate_ppm(16) > initial_chain_rate);

        let extra = policy.chain(4, 950_000, 4, 24);
        assert!(extra >= 1);
    }

    #[test]
    fn test_spec_controller_selects_and_updates_untested_positions() {
        let mut ctrl = SpecController::new(SpecCostModel::default(), 50_000, 50_000);
        let choice = ctrl.choose(0, 0, true);
        assert_eq!(choice.source, SpecDraftSource::Mtp);
        assert!(choice.draft_count >= 1);

        let short_choice = SpecChoice {
            source: SpecDraftSource::Mtp,
            draft_count: 2,
            expected_tokens_ppm: 2_500_000,
            step_cost_us: 20_000,
        };
        // Full acceptance of 2 tokens boosts position 0/1 and pulls deeper positions upward.
        let before_deep = ctrl.mtp_accept_ppm(7);
        ctrl.observe(short_choice, 2, 0);
        assert!(ctrl.mtp_accept_ppm(0) > 860_000);
        assert!(ctrl.mtp_accept_ppm(7) > before_deep);
    }

    #[test]
    fn test_propose_from_sources_picks_longest_match_with_stable_ties() {
        let mut primary = MockSource {
            label: "primary",
            tokens: vec![1, 2, 3],
            match_len: 5,
        };
        let mut tie_extra = MockSource {
            label: "tie",
            tokens: vec![9, 9, 9],
            match_len: 5,
        };
        let mut longer_extra = MockSource {
            label: "longer",
            tokens: vec![10, 11, 12, 13],
            match_len: 9,
        };
        let mut out = Vec::new();
        let res = propose_from_sources(
            &mut primary,
            &mut [&mut tie_extra, &mut longer_extra],
            &[100, 101],
            0,
            3,
            4,
            &mut out,
        );
        assert_eq!(res.source_index, Some(2));
        assert_eq!(res.match_len, 9);
        assert_eq!(out, vec![10, 11, 12]);

        let res_tie = propose_from_sources(
            &mut primary,
            &mut [&mut tie_extra],
            &[100, 101],
            0,
            4,
            4,
            &mut out,
        );
        assert_eq!(res_tie.source_index, Some(0));
        assert_eq!(out, vec![1, 2, 3]);
    }

    #[test]
    fn test_bimodal_top2_fork_gate_q30() {
        const Q30: u64 = 1u64 << 30;
        let q = |pct: u64| ((pct * Q30) / 100) as u32;
        // 0.50 / 0.25 -> q1>=0.20, sum=0.75>=0.55, q0=0.50<0.65 -> fork!
        assert!(should_stop_linear_and_fork_top2_q30(q(50), q(25)));
        // 0.70 / 0.20 -> q0>=0.65 -> keep linear!
        assert!(!should_stop_linear_and_fork_top2_q30(q(70), q(20)));
        // 0.50 / 0.15 -> q1<0.20 -> keep linear!
        assert!(!should_stop_linear_and_fork_top2_q30(q(50), q(15)));
        // 0.34 / 0.20 -> sum=0.54<0.55 -> keep linear!
        assert!(!should_stop_linear_and_fork_top2_q30(q(34), q(20)));
    }
}
