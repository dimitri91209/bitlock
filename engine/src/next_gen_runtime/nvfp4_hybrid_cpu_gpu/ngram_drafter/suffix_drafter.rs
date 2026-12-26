// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Generic 3-gram-indexed prompt-lookup [`SuffixDrafter`] implementing [`DraftSource`].
//!
//! Used by: `ngram_drafter/mod.rs`.
//! Calls: `ngram_drafter/token_classification.rs`, `super::super::draft_policy`.

use super::token_classification::splitmix64;
use super::SUFFIX_DRAFTER_WAYS;
use super::super::draft_policy::{DraftProposal, DraftSource};

/// Generic 3-gram-indexed prompt-lookup suffix drafter (`Strata/Strata/src/spec/suffix_drafter.cpp`).
/// Needs zero weights, zero tokenizer, and zero GPU. Implements [`DraftSource`] directly.
#[derive(Clone, Debug)]
pub struct SuffixDrafter {
    min_match: usize,
    max_match: usize,
    history: Vec<i32>,
    table: Vec<SuffixSlot>,
    mask: usize,
    last_match: usize,
}

#[derive(Clone, Copy, Debug, Default)]
struct SuffixSlot {
    key: u64,
    pos: [u32; SUFFIX_DRAFTER_WAYS],
    count: u8,
}

impl SuffixDrafter {
    /// Construct a suffix drafter matching `min_match..=max_match` trailing tokens.
    pub fn new(min_match: usize, max_match: usize, capacity_tokens: usize) -> Self {
        let min_m = min_match.max(3);
        let max_m = max_match.max(min_m);
        let target = capacity_tokens.max(16).saturating_mul(2);
        let cap = target.next_power_of_two();
        Self {
            min_match: min_m,
            max_match: max_m,
            history: Vec::with_capacity(capacity_tokens),
            table: vec![SuffixSlot::default(); cap],
            mask: cap - 1,
            last_match: 0,
        }
    }

    /// Clear indexed history and reset the hash table.
    pub fn reset(&mut self) {
        self.history.clear();
        self.table.fill(SuffixSlot::default());
        self.last_match = 0;
    }

    /// Append committed context tokens in order.
    pub fn append(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            self.history.push(tok);
            let end = self.history.len() - 1;
            if end < 2 {
                continue;
            }
            let key = self.key_at(end);
            if let Some(slot_idx) = self.find_slot(key, true) {
                let slot = &mut self.table[slot_idx];
                for w in (1..SUFFIX_DRAFTER_WAYS).rev() {
                    slot.pos[w] = slot.pos[w - 1];
                }
                slot.pos[0] = end as u32;
                if (slot.count as usize) < SUFFIX_DRAFTER_WAYS {
                    slot.count += 1;
                }
            }
        }
    }

    /// Propose up to `max_drafts` tokens continuing the current history suffix.
    pub fn propose(&mut self, max_drafts: usize, out: &mut Vec<i32>) -> usize {
        out.clear();
        self.last_match = 0;
        let n = self.history.len();
        if n < 4 || max_drafts == 0 {
            return 0;
        }
        let cur = n - 1;
        let key = self.key_at(cur);
        let Some(slot_idx) = self.find_slot(key, false) else {
            return 0;
        };
        let slot = self.table[slot_idx];
        let mut best_end = 0usize;
        let mut best_len = 0usize;

        for w in 0..(slot.count as usize) {
            let p = slot.pos[w] as usize;
            if p >= cur {
                continue;
            }
            let mut len = 0usize;
            while len < self.max_match
                && len <= p
                && self.history[p - len] == self.history[cur - len]
            {
                len += 1;
            }
            if len > best_len {
                best_len = len;
                best_end = p;
            }
        }
        if best_len < self.min_match {
            return 0;
        }
        self.last_match = best_len;
        let end_q = (best_end + 1 + max_drafts).min(cur + 1);
        out.extend_from_slice(&self.history[best_end + 1..end_q]);
        out.len()
    }

    /// Like [`Self::propose`], treating `extra` as unindexed pending drafts at the suffix end.
    pub fn propose_after(&mut self, extra: &[i32], max_drafts: usize, out: &mut Vec<i32>) -> usize {
        if extra.is_empty() {
            return self.propose(max_drafts, out);
        }
        let base_len = self.history.len();
        self.history.extend_from_slice(extra);
        let written = self.propose(max_drafts, out);
        self.history.truncate(base_len);
        written
    }

    pub fn last_match(&self) -> usize {
        self.last_match
    }

    pub fn history(&self) -> &[i32] {
        &self.history
    }

    fn key_at(&self, end: usize) -> u64 {
        let a = self.history[end - 2] as u32 as u64;
        let b = self.history[end - 1] as u32 as u64;
        let c = self.history[end] as u32 as u64;
        let mixed = a.wrapping_mul(0x9E37_79B9_7F4A_7C15)
            ^ splitmix64(b.wrapping_add(0x632B_E59B_D9B4_E019))
            ^ (c << 1);
        splitmix64(mixed) | 1
    }

    fn find_slot(&mut self, key: u64, insert: bool) -> Option<usize> {
        let mut idx = (key as usize) & self.mask;
        for _ in 0..=self.mask {
            let slot_key = self.table[idx].key;
            if slot_key == key {
                return Some(idx);
            }
            if slot_key == 0 {
                if !insert {
                    return None;
                }
                self.table[idx].key = key;
                return Some(idx);
            }
            idx = (idx + 1) & self.mask;
        }
        None
    }
}

impl DraftSource for SuffixDrafter {
    fn name(&self) -> &str {
        "prompt-lookup"
    }

    fn reset(&mut self) {
        SuffixDrafter::reset(self);
    }

    fn append(&mut self, tokens: &[i32]) {
        SuffixDrafter::append(self, tokens);
    }

    fn propose(
        &mut self,
        tail: &[i32],
        pending_count: usize,
        max_drafts: usize,
        out: &mut Vec<i32>,
    ) -> DraftProposal {
        let pending = pending_count.min(tail.len());
        let extra = &tail[tail.len() - pending..];
        let written = self.propose_after(extra, max_drafts, out);
        DraftProposal {
            tokens_written: written,
            match_len: if written > 0 { self.last_match } else { 0 },
        }
    }
}
