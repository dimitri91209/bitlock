// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer hashing, `<think>` state transition helpers, route-horizon bounds,
//! and tokenizer-agnostic text classification predicates (`digit`, `clause break`, `subword`,
//! `entity`, and stop-word filters).
//!
//! Used by: `ngram_drafter/{suffix_drafter, ngram_index_and_draft, ngram_matching_and_scoring}.rs`.
//! Calls: `ngram_drafter/config_and_snapshot.rs`.

use super::config_and_snapshot::{ControlTokenConfig, TokenTextProvider};

#[inline]
pub(super) const fn splitmix64(mut x: u64) -> u64 {
    x ^= x >> 33;
    x = x.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    x ^= x >> 33;
    x = x.wrapping_mul(0xC4CE_B9FE_1A85_EC53);
    x ^ (x >> 33)
}

#[inline]
pub(super) const fn hash_4gram(t0: i32, t1: i32, t2: i32, t3: i32) -> u64 {
    let mut h = (t0 as u32 as u64).wrapping_mul(0x9E37_79B1_85EB_CA87);
    h ^= (t1 as u32 as u64)
        .wrapping_mul(0xC2B2_AE3D_27D4_EB4F)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (t2 as u32 as u64)
        .wrapping_mul(0x1656_67B1_9E37_79F9)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= (t3 as u32 as u64)
        .wrapping_mul(0x85EB_CA77_C2B2_AE63)
        .wrapping_add(h << 6)
        .wrapping_add(h >> 2);
    h ^= h >> 33;
    h = h.wrapping_mul(0xFF51_AFD7_ED55_8CCD);
    h ^ (h >> 33)
}

#[inline]
pub(super) const fn make_rejection_key(prev2: i32, prev1: i32, cand: i32) -> u64 {
    (((prev2 as u32) & 0x1F_FFFF) as u64) << 42
        | (((prev1 as u32) & 0x1F_FFFF) as u64) << 21
        | (((cand as u32) & 0x1F_FFFF) as u64)
}

#[inline]
pub(super) const fn apply_think_delta(current: bool, delta: i32) -> bool {
    if delta > 0 {
        true
    } else if delta < 0 {
        false
    } else {
        current
    }
}

#[inline]
pub(super) fn virt_at(history: &[i32], extra: &[i32], idx: usize) -> i32 {
    if idx < history.len() {
        history[idx]
    } else {
        extra[idx - history.len()]
    }
}

/// Route-tier relative verification-cost bounds `[lo_ppm, hi_ppm]` relative to `t_base`.
/// - Route 2 (`drafted 1..=3`, `M = 2..=4`): zero PCIe cold-expert fan-out.
/// - Route 3 (`drafted 4..=7`, `M = 5..=8`): coalesced small-batch verify.
/// - Route 4 (`drafted >= 8`, `M >= 9`): tiled WMMA / CoopMat verify + DDR5/PCIe fan-out.
#[inline]
pub(super) const fn route_bounds_ppm(drafted: i32) -> (u64, u64) {
    let k = if drafted > 0 { drafted as u64 } else { 0 };
    if drafted <= 3 {
        (1_100_000 + 45_000 * k, 1_400_000 + 85_000 * k)
    } else if drafted <= 7 {
        (1_200_000 + 68_000 * k, 1_600_000 + 125_000 * k)
    } else {
        let blk32 = k / 32;
        (
            1_320_000 + 80_000 * k + 60_000 * blk32,
            1_850_000 + 155_000 * k + 100_000 * blk32,
        )
    }
}

#[inline]
pub(super) const fn route_factor_ppm(drafted: i32) -> u64 {
    let (lo, hi) = route_bounds_ppm(drafted);
    (lo + hi) / 2
}

pub(super) fn leading_digit_run<P: TokenTextProvider>(
    history: &[i32],
    extra: &[i32],
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> usize {
    let n_virt = history.len() + extra.len();
    if n_virt == 0 || !is_digit_tok(virt_at(history, extra, n_virt - 1), text_provider, ctrl) {
        return 0;
    }
    let mut run = 1usize;
    while run < n_virt && is_digit_tok(virt_at(history, extra, n_virt - 1 - run), text_provider, ctrl)
    {
        run += 1;
    }
    run
}

pub(super) fn digit_run_matches<P: TokenTextProvider>(
    history: &[i32],
    extra: &[i32],
    hist_idx: usize,
    cur_digit_run: usize,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    let n_virt = history.len() + extra.len();
    for d in 1..cur_digit_run {
        if history[hist_idx - d] != virt_at(history, extra, (n_virt - 1) - d) {
            return false;
        }
    }
    !is_digit_tok(history[hist_idx - cur_digit_run], text_provider, ctrl)
}

pub(super) fn is_clause_break<P: TokenTextProvider>(
    cand_id: i32,
    next_id: i32,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    if !ctrl.is_draftable(cand_id) {
        return true;
    }
    let s = text_provider.token_text(cand_id);
    let bytes = s.as_bytes();
    let Some(&c0) = bytes.first() else {
        return true;
    };
    if matches!(
        c0,
        b'\n' | b'\r' | b',' | b';' | b':' | b')' | b']' | b'}' | b'(' | b'[' | b'"'
    ) {
        return true;
    }
    if c0 == b' ' && bytes.get(1).is_some_and(|&c1| matches!(c1, b'(' | b'[' | b'"' | b'*')) {
        return true;
    }
    if c0 == b'.' {
        if bytes.len() == 1 && ctrl.is_draftable(next_id) {
            if text_provider
                .token_text(next_id)
                .as_bytes()
                .first()
                .is_some_and(u8::is_ascii_digit)
            {
                return false;
            }
        }
        return true;
    }
    false
}

pub(super) fn is_subword_cont<P: TokenTextProvider>(
    prev_id: i32,
    cand_id: i32,
    next_id: i32,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    if prev_id < 0 || !ctrl.is_draftable(cand_id) {
        return false;
    }
    let ps = text_provider.token_text(prev_id).as_bytes();
    let cs = text_provider.token_text(cand_id).as_bytes();
    let (Some(&pb), Some(&c0)) = (ps.last(), cs.first()) else {
        return false;
    };
    if !pb.is_ascii_alphanumeric() && pb != b'-' {
        return false;
    }
    if c0.is_ascii_alphanumeric() {
        return true;
    }
    if (c0 == b'-' || c0 == b'/') && cs.get(1).is_some_and(u8::is_ascii_alphanumeric) {
        return true;
    }
    if (cs == b"-" || cs == b".") && ctrl.is_draftable(next_id) {
        return text_provider
            .token_text(next_id)
            .as_bytes()
            .first()
            .is_some_and(u8::is_ascii_alphanumeric);
    }
    false
}

pub(super) fn is_digit_tok<P: TokenTextProvider>(id: i32, text_provider: &P, ctrl: &ControlTokenConfig) -> bool {
    if !ctrl.is_draftable(id) {
        return false;
    }
    let bytes = text_provider.token_text(id).as_bytes();
    let pos = usize::from(bytes.first() == Some(&b' '));
    bytes.get(pos).is_some_and(u8::is_ascii_digit)
}

pub(super) fn is_entity_or_num<P: TokenTextProvider>(
    id: i32,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    if !ctrl.is_draftable(id) {
        return false;
    }
    let s = text_provider.token_text(id);
    let bytes = s.as_bytes();
    if bytes.is_empty() {
        return false;
    }
    let pos = usize::from(bytes[0] == b' ');
    if bytes.len() - pos < 2 {
        return false;
    }
    let c0 = bytes[pos];
    if c0.is_ascii_digit() {
        return true;
    }
    if bytes[pos + 1..]
        .iter()
        .any(|&ck| ck.is_ascii_digit() || ck.is_ascii_uppercase())
    {
        return true;
    }
    if !c0.is_ascii_uppercase() {
        return false;
    }
    let word = &s[pos..];
    !CAP_STOP_WORDS.contains(&word)
}

pub(super) fn is_new_number_head<P: TokenTextProvider>(
    _prev2_id: i32,
    prev_id: i32,
    cand_id: i32,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    if !is_digit_tok(cand_id, text_provider, ctrl) || prev_id < 0 {
        return false;
    }
    text_provider
        .token_text(prev_id)
        .as_bytes()
        .last()
        .is_some_and(|&pb| matches!(pb, b'(' | b'*' | b'[' | b'\n'))
}

pub(super) fn is_content_token<P: TokenTextProvider>(
    id: i32,
    text_provider: &P,
    ctrl: &ControlTokenConfig,
) -> bool {
    if is_entity_or_num(id, text_provider, ctrl) {
        return true;
    }
    if !ctrl.is_draftable(id) {
        return false;
    }
    let s = text_provider.token_text(id);
    let bytes = s.as_bytes();
    let pos = usize::from(bytes.first() == Some(&b' '));
    if bytes.len() - pos < 4 || !bytes[pos].is_ascii_alphabetic() {
        return false;
    }
    let word = &s[pos..];
    !LOW_STOP_WORDS.contains(&word)
}

const CAP_STOP_WORDS: &[&str] = &[
    "The", "A", "An", "In", "On", "At", "To", "For", "Of", "With", "By", "From", "As", "Is",
    "Are", "Was", "Were", "Be", "This", "That", "These", "Those", "It", "Its", "They", "We",
    "You", "And", "Or", "But", "If", "When", "While", "Where", "Why", "How", "What", "Which",
    "Who", "Here", "There", "Each", "Both", "All", "Some", "No", "Not", "Only", "Also", "However",
    "Therefore", "Thus", "Summarize", "Explain", "Describe", "List", "Compare", "Key", "Summary",
    "Overview", "Note", "Contains", "Equipped", "Uses", "Based", "Running", "Routes", "Total",
    "Step", "Modern", "First", "Second", "Third", "Finally", "Once", "After", "Before",
];

const LOW_STOP_WORDS: &[&str] = &[
    "that", "this", "with", "from", "have", "will", "what", "when", "where", "which", "while",
    "their", "there", "these", "those", "about", "into", "over", "after", "before", "under",
    "between", "through", "during", "without", "within", "because", "should", "would", "could",
    "other", "such", "more", "most", "some", "many", "much", "very", "also", "only", "even",
    "just", "than", "then", "them", "they", "were", "been", "being", "does", "make", "made",
    "used", "using", "uses", "each", "both",
];
