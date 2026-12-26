// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer confidence-calibrated 4-gram/Markov suffix drafter and generic 3-gram
//! [`SuffixDrafter`].
//!
//! Ported from:
//! - `01_deepseek_strata_nvfp4/nvfp4_ngram_drafter.{hpp,cpp}`
//! - `Strata/Strata/src/spec/suffix_drafter.cpp`
//!
//! Enforces:
//! - **100% pure-integer fixed-point math:** latencies in integer microseconds (`u64`),
//!   probabilities/margins/EMAs in `PROB_SCALE_PPM = 1_000_000`, throughput comparisons via
//!   `u128` cross-multiplication (`0` `f32`/`f64`, `0` float accumulators, `0` double-rounding).
//! - **Zero C++/tokenizer/OS lock-in:** `std` only, pluggable [`TokenTextProvider`] trait,
//!   parameterized [`ControlTokenConfig`], and safe little-endian [`DrafterSnapshot`] bytes.
//! - **Zero duplication:** shares local-window matching, long 4-gram hash lookup, digit-run
//!   alignment, and `<think>` regime tracking across `draft()` and `extend_draft()`.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::mod`.
//! Calls: `config_and_snapshot`, `suffix_drafter`, `ngram_index_and_draft`,
//! `ngram_matching_and_scoring`, `token_classification`, `super::draft_policy`.

mod config_and_snapshot;
mod ngram_index_and_draft;
mod ngram_matching_and_scoring;
mod suffix_drafter;
mod token_classification;
#[cfg(test)]
mod tests;

pub use config_and_snapshot::{
    ControlTokenConfig, DrafterSnapshot, EmptyTokenTextProvider, NgramDrafterConfig,
    SliceTokenTextProvider, TokenTextProvider,
};
pub use ngram_index_and_draft::Nvfp4NgramDrafter;
pub use suffix_drafter::SuffixDrafter;

/// Number of recent end positions kept per 3-gram slot in [`SuffixDrafter`].
pub const SUFFIX_DRAFTER_WAYS: usize = 4;

/// Default number of sets in the 4-way long-context 4-gram hash table (`16384 = 2^14`).
pub const DEFAULT_LONG_NGRAM_SETS: usize = 16_384;

/// Number of ways per set in the long-context 4-gram hash table.
pub(super) const LONG_NGRAM_WAYS: usize = 4;

/// Number of recent occurrence positions retained in each long-context 4-gram slot.
pub(super) const LONG_SLOT_POS_RING: usize = 4;

/// Maximum local backward scan window for exact multi-level Markov suffix matching.
pub(super) const LOCAL_MAX_LOOKBACK: usize = 8_192;

/// Maximum continuation length scanned behind a single matched suffix position.
pub(super) const MAX_EXTENSION_TOKENS: usize = 28;

/// Maximum suffix match depth tracked for confidence scoring.
pub(super) const MAX_MATCH_DEPTH: i32 = 32;

/// Number of latency EMA slots persisted inside [`DrafterSnapshot`].
pub const DRAFTER_SNAPSHOT_MAX_EMA_STEPS: usize = 8;

/// Number of empirical survival buckets (`L=1, L=2, L=3, L=4, L>=5`).
pub const DRAFTER_SURVIVAL_BUCKETS: usize = 5;

/// Deterministic serialized byte length of [`DrafterSnapshot`] (`168` bytes, little-endian).
pub const DRAFTER_SNAPSHOT_BYTES: usize =
    DRAFTER_SNAPSHOT_MAX_EMA_STEPS * 8 // ema_step_us[8] = 64
    + 4 // n_ema_step
    + 8 // ema_rollback_us
    + DRAFTER_SURVIVAL_BUCKETS * 8 // bucket_emp_survival_ppm[5] = 40
    + 8 // last_target_prob_ppm
    + 8 // last_target_margin_ppm
    + 4 // consec_full_accepts
    + 8 // ema_cliff_waste_ppm
    + 4 // in_think_block
    + 4 // last_draft_len
    + 8 // indexed_end_idx
    + 4 // indexed_first_tok
    + 4; // indexed_last_tok
