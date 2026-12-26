// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pluggable token text providers, control-token configuration, drafter configuration,
//! and deterministic little-endian [`DrafterSnapshot`] serialization.
//!
//! Used by: `ngram_drafter/{mod, ngram_index_and_draft, ngram_matching_and_scoring, token_classification}.rs`.
//! Calls: `ngram_drafter/mod.rs`.

use super::{
    DEFAULT_LONG_NGRAM_SETS, DRAFTER_SNAPSHOT_BYTES, DRAFTER_SNAPSHOT_MAX_EMA_STEPS,
    DRAFTER_SURVIVAL_BUCKETS,
};

/// Pluggable token-ID-to-text lookup so the drafter has zero dependency on any specific tokenizer.
pub trait TokenTextProvider {
    /// Return the decoded text piece for `token_id`, or `""` if unknown.
    fn token_text(&self, token_id: i32) -> &str;
}

/// Minimal text provider returning `""` for every token (useful for structural-only tests).
#[derive(Clone, Copy, Debug, Default)]
pub struct EmptyTokenTextProvider;

impl TokenTextProvider for EmptyTokenTextProvider {
    fn token_text(&self, _token_id: i32) -> &str {
        ""
    }
}

/// Simple slice-backed [`TokenTextProvider`] for tests and lightweight token tables.
#[derive(Clone, Copy, Debug)]
pub struct SliceTokenTextProvider<'a> {
    pieces: &'a [&'a str],
}

impl<'a> SliceTokenTextProvider<'a> {
    pub const fn new(pieces: &'a [&'a str]) -> Self {
        Self { pieces }
    }
}

impl<'a> TokenTextProvider for SliceTokenTextProvider<'a> {
    fn token_text(&self, token_id: i32) -> &str {
        if token_id < 0 {
            return "";
        }
        self.pieces.get(token_id as usize).copied().unwrap_or("")
    }
}

/// Model-agnostic control-token configuration for stream-state tracking and candidate bounds.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ControlTokenConfig {
    /// Exclusive upper bound on draftable regular token IDs (`0 <= id < max_draftable_token_id`).
    pub max_draftable_token_id: i32,
    pub eos_token: Option<i32>,
    pub im_start_token: Option<i32>,
    pub im_end_token: Option<i32>,
    pub tool_call_token: Option<i32>,
    pub think_open_token: Option<i32>,
    pub think_close_token: Option<i32>,
}

impl ControlTokenConfig {
    /// Control-token IDs matching Qwen3.8-Flash-Next `added_tokens_decoder`.
    pub const fn qwen38_default() -> Self {
        Self {
            max_draftable_token_id: 248_040,
            eos_token: Some(248_044),
            im_start_token: Some(248_045),
            im_end_token: Some(248_046),
            tool_call_token: Some(248_058),
            think_open_token: Some(248_068),
            think_close_token: Some(248_069),
        }
    }

    /// Generic configuration with no special `<think>`/chat tokens and a caller-supplied bound.
    pub const fn generic(max_draftable_token_id: i32) -> Self {
        Self {
            max_draftable_token_id,
            eos_token: None,
            im_start_token: None,
            im_end_token: None,
            tool_call_token: None,
            think_open_token: None,
            think_close_token: None,
        }
    }

    #[inline]
    pub const fn is_draftable(&self, token_id: i32) -> bool {
        token_id >= 0 && token_id < self.max_draftable_token_id
    }

    /// Classify a token's effect on `in_think_block`: `+1` opens, `-1` closes, `0` neutral.
    #[inline]
    pub(super) const fn think_delta(&self, token_id: i32) -> i32 {
        if let Some(open) = self.think_open_token {
            if token_id == open {
                return 1;
            }
        }
        if let Some(t) = self.think_close_token {
            if token_id == t {
                return -1;
            }
        }
        if let Some(t) = self.tool_call_token {
            if token_id == t {
                return -1;
            }
        }
        if let Some(t) = self.im_start_token {
            if token_id == t {
                return -1;
            }
        }
        if let Some(t) = self.im_end_token {
            if token_id == t {
                return -1;
            }
        }
        if let Some(t) = self.eos_token {
            if token_id == t {
                return -1;
            }
        }
        0
    }
}

/// Configuration for [`Nvfp4NgramDrafter`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NgramDrafterConfig {
    pub control_tokens: ControlTokenConfig,
    /// When `true`, greedy decode applies Route-2 cliff discipline inside `<think>` blocks.
    pub greedy_think_clamp: bool,
    /// Power-of-two number of sets in the 4-way long-context 4-gram table.
    pub long_ngram_sets: usize,
}

impl Default for NgramDrafterConfig {
    fn default() -> Self {
        Self {
            control_tokens: ControlTokenConfig::qwen38_default(),
            greedy_think_clamp: true,
            long_ngram_sets: DEFAULT_LONG_NGRAM_SETS,
        }
    }
}

/// Serializable pure-integer snapshot of [`Nvfp4NgramDrafter`]'s learned online state.
/// The 4-gram hash table is rebuilt lazily from history after [`Nvfp4NgramDrafter::restore`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DrafterSnapshot {
    pub ema_step_us: [u64; DRAFTER_SNAPSHOT_MAX_EMA_STEPS],
    pub n_ema_step: u32,
    pub ema_rollback_us: u64,
    pub bucket_emp_survival_ppm: [u64; DRAFTER_SURVIVAL_BUCKETS],
    pub last_target_prob_ppm: u64,
    pub last_target_margin_ppm: u64,
    pub consec_full_accepts: i32,
    pub ema_cliff_waste_ppm: u64,
    pub in_think_block: bool,
    pub last_draft_len: i32,
    pub indexed_end_idx: u64,
    pub indexed_first_tok: i32,
    pub indexed_last_tok: i32,
}

impl DrafterSnapshot {
    /// Encode into a fixed little-endian byte array (`0` `unsafe`, deterministic across OS/CPU).
    pub fn to_le_bytes(&self) -> [u8; DRAFTER_SNAPSHOT_BYTES] {
        let mut buf = [0u8; DRAFTER_SNAPSHOT_BYTES];
        let mut pos = 0usize;
        for v in self.ema_step_us {
            buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
            pos += 8;
        }
        buf[pos..pos + 4].copy_from_slice(&self.n_ema_step.to_le_bytes());
        pos += 4;
        buf[pos..pos + 8].copy_from_slice(&self.ema_rollback_us.to_le_bytes());
        pos += 8;
        for v in self.bucket_emp_survival_ppm {
            buf[pos..pos + 8].copy_from_slice(&v.to_le_bytes());
            pos += 8;
        }
        buf[pos..pos + 8].copy_from_slice(&self.last_target_prob_ppm.to_le_bytes());
        pos += 8;
        buf[pos..pos + 8].copy_from_slice(&self.last_target_margin_ppm.to_le_bytes());
        pos += 8;
        buf[pos..pos + 4].copy_from_slice(&self.consec_full_accepts.to_le_bytes());
        pos += 4;
        buf[pos..pos + 8].copy_from_slice(&self.ema_cliff_waste_ppm.to_le_bytes());
        pos += 8;
        let think_word: u32 = if self.in_think_block { 1 } else { 0 };
        buf[pos..pos + 4].copy_from_slice(&think_word.to_le_bytes());
        pos += 4;
        buf[pos..pos + 4].copy_from_slice(&self.last_draft_len.to_le_bytes());
        pos += 4;
        buf[pos..pos + 8].copy_from_slice(&self.indexed_end_idx.to_le_bytes());
        pos += 8;
        buf[pos..pos + 4].copy_from_slice(&self.indexed_first_tok.to_le_bytes());
        pos += 4;
        buf[pos..pos + 4].copy_from_slice(&self.indexed_last_tok.to_le_bytes());
        buf
    }

    /// Decode from a fixed little-endian byte slice produced by [`Self::to_le_bytes`].
    pub fn from_le_bytes(bytes: &[u8]) -> Result<Self, &'static str> {
        if bytes.len() != DRAFTER_SNAPSHOT_BYTES {
            return Err("DrafterSnapshot byte length mismatch");
        }
        let mut pos = 0usize;
        let read_u64 = |p: &mut usize| -> u64 {
            let mut tmp = [0u8; 8];
            tmp.copy_from_slice(&bytes[*p..*p + 8]);
            *p += 8;
            u64::from_le_bytes(tmp)
        };
        let read_u32 = |p: &mut usize| -> u32 {
            let mut tmp = [0u8; 4];
            tmp.copy_from_slice(&bytes[*p..*p + 4]);
            *p += 4;
            u32::from_le_bytes(tmp)
        };
        let read_i32 = |p: &mut usize| -> i32 {
            let mut tmp = [0u8; 4];
            tmp.copy_from_slice(&bytes[*p..*p + 4]);
            *p += 4;
            i32::from_le_bytes(tmp)
        };

        let mut ema_step_us = [0u64; DRAFTER_SNAPSHOT_MAX_EMA_STEPS];
        for slot in &mut ema_step_us {
            *slot = read_u64(&mut pos);
        }
        let n_ema_step = read_u32(&mut pos);
        let ema_rollback_us = read_u64(&mut pos);
        let mut bucket_emp_survival_ppm = [0u64; DRAFTER_SURVIVAL_BUCKETS];
        for slot in &mut bucket_emp_survival_ppm {
            *slot = read_u64(&mut pos);
        }
        let last_target_prob_ppm = read_u64(&mut pos);
        let last_target_margin_ppm = read_u64(&mut pos);
        let consec_full_accepts = read_i32(&mut pos);
        let ema_cliff_waste_ppm = read_u64(&mut pos);
        let in_think_block = read_u32(&mut pos) != 0;
        let last_draft_len = read_i32(&mut pos);
        let indexed_end_idx = read_u64(&mut pos);
        let indexed_first_tok = read_i32(&mut pos);
        let indexed_last_tok = read_i32(&mut pos);

        Ok(Self {
            ema_step_us,
            n_ema_step,
            ema_rollback_us,
            bucket_emp_survival_ppm,
            last_target_prob_ppm,
            last_target_margin_ppm,
            consec_full_accepts,
            ema_cliff_waste_ppm,
            in_think_block,
            last_draft_len,
            indexed_end_idx,
            indexed_first_tok,
            indexed_last_tok,
        })
    }
}
