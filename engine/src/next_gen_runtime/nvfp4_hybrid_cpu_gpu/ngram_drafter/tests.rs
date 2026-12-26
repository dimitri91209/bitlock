// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Unit tests for [`SuffixDrafter`], [`Nvfp4NgramDrafter`], and [`DrafterSnapshot`].
//!
//! Used by: `ngram_drafter/mod.rs` (`#[cfg(test)]`).
//! Calls: `ngram_drafter::*`, `super::super::draft_policy`.

use super::*;
use super::super::draft_policy::DraftSource;


const TEST_VOCAB: &[&str] = &[
    " alpha", // 0
    " beta",  // 1
    " gamma", // 2
    " delta", // 3
    " epsilon", // 4
    " zeta",  // 5
    " eta",   // 6
    " theta", // 7
    " iota",  // 8
    " kappa", // 9
    " ",      // 10
    "1",      // 11
    "2",      // 12
    "3",      // 13
    "<think>",  // 14
    "</think>", // 15
];

fn test_config() -> NgramDrafterConfig {
    NgramDrafterConfig {
        control_tokens: ControlTokenConfig {
            max_draftable_token_id: 14,
            eos_token: None,
            im_start_token: None,
            im_end_token: None,
            tool_call_token: None,
            think_open_token: Some(14),
            think_close_token: Some(15),
        },
        greedy_think_clamp: true,
        long_ngram_sets: 64,
    }
}

#[test]
fn test_suffix_drafter_exact_and_propose_after() {
    let mut drafter = SuffixDrafter::new(3, 16, 128);
    let hist = [0, 1, 2, 3, 4, 5, 6, 0, 1, 2];
    drafter.append(&hist);

    let mut out = Vec::new();
    let written = drafter.propose(4, &mut out);
    assert_eq!(written, 4);
    assert_eq!(drafter.last_match(), 3);
    assert_eq!(out, vec![3, 4, 5, 6]);

    // Unindexed pending draft `3` extends match length to 4 and continues at `4, 5, 6`.
    let prop = DraftSource::propose(&mut drafter, &[1, 2, 3], 1, 3, &mut out);
    assert_eq!(prop.tokens_written, 3);
    assert_eq!(prop.match_len, 4);
    assert_eq!(out, vec![4, 5, 6]);
}

#[test]
fn test_ngram_drafter_proposes_and_respects_rejections() {
    let provider = SliceTokenTextProvider::new(TEST_VOCAB);
    let mut drafter = Nvfp4NgramDrafter::new(test_config());
    let history = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2];
    let mut out = Vec::new();
    drafter.draft(3, 10, &history, true, false, true, &provider, &mut out);
    assert!(!out.is_empty());
    assert_eq!(out[0], 4);

    // Reject `(2, 3) -> 4` and verify it is no longer drafted.
    drafter.record_rejection(2, 3, 4);
    drafter.draft(3, 10, &history, true, false, true, &provider, &mut out);
    assert!(out.is_empty() || out[0] != 4);
}

#[test]
fn test_ngram_drafter_think_clamp_and_observe_calibration() {
    let provider = SliceTokenTextProvider::new(TEST_VOCAB);
    let mut drafter = Nvfp4NgramDrafter::new(test_config());
    let history = [14, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2];
    let mut out = Vec::new();
    drafter.draft(3, 10, &history, true, false, true, &provider, &mut out);
    assert!(out.len() <= 3, "greedy <think> must clamp to Route 2 (K<=3)");

    let drafted_len = out.len() as i32;
    let before_surv = drafter.bucket_emp_survival_ppm[4];
    drafter.observe_step(drafted_len, drafted_len, 28_000, false);
    assert!(drafter.bucket_emp_survival_ppm[4] >= before_surv);
    assert!(drafter.consec_full_accepts >= 0);
}

#[test]
fn test_ngram_drafter_extend_draft_chains_and_avoids_m5_cliff() {
    let provider = SliceTokenTextProvider::new(TEST_VOCAB);
    let mut drafter = Nvfp4NgramDrafter::new(test_config());
    // Deep 6-token repeat outside <think>: history contains [0..9] twice.
    let history = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 0, 1, 2, 3];
    let mut mtp_draft = vec![5, 6];
    let added = drafter.extend_draft(4, 10, &history, true, &mut mtp_draft, 7, true, &provider);
    assert!(added >= 1);
    assert_eq!(&mtp_draft[..3], &[5, 6, 7]);
}

#[test]
fn test_drafter_snapshot_roundtrip_and_restore() {
    let mut drafter = Nvfp4NgramDrafter::new(test_config());
    drafter.observe_step(0, 0, 22_000, false);
    drafter.observe_target_confidence_ppm(750_000, 1_500_000);
    let snap = drafter.snapshot();
    let bytes = snap.to_le_bytes();
    let decoded = DrafterSnapshot::from_le_bytes(&bytes).expect("snapshot decode must pass");
    assert_eq!(snap, decoded);

    let mut restored = Nvfp4NgramDrafter::new(test_config());
    restored.restore(&decoded);
    assert_eq!(restored.snapshot().ema_step_us, snap.ema_step_us);
    assert_eq!(restored.snapshot().last_target_prob_ppm, 750_000);
    assert_eq!(restored.snapshot().last_target_margin_ppm, 1_500_000);
}
