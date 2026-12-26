// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Persistent disk KV-cache checkpointing for arbitrary BitLock models.
//!
//! Pure-Rust, OS-universal port of `nvfp4_disk_ckpt.{hpp,cpp}` parameterized by
//! model-derived KV geometry `(num_layers, num_kv_heads, head_dim, kv_dtype)`.
//!
//! # On-disk slot layout (`<ckpt-dir>/slot_<id>/`)
//! - `tokens.bin`: committed little-endian `u32` token IDs (Tier-3 prefix index).
//! - `kv_stream.bin`: append-only canonical linear stream `[0..L)` independent of
//!   device/host split or `max_seq_len`. Each token record contains `num_layers`
//!   contiguous layer blocks of `K | V | optional k_scale | optional v_scale`.
//! - `images.bin` *(optional)*: multimodal `CkptImgSpan` entries for prefix matching.
//! - `state.bin.tmp` -> atomic rename **`state.bin`**: little-endian field-by-field
//!   header (`BITLOCKK` magic, CRCs, geometry, RoPE bit-patterns) followed by the
//!   optional opaque engine state blob. Committed strictly after KV/token bytes are
//!   durable so a crash mid-turn preserves the prior committed `state.bin`.
//!
//! All arithmetic is exact integer math (zero floating-point operations); IEEE-754
//! RoPE / confidence metadata fields are stored verbatim as raw bit patterns.
//!
//! Used by: `crate::serve::{http, openai_api}`, `crate::cli::serve`.
//! Calls: `crate::common::positioned_io`, `std` only (optional SSE4.2 CRC32C on `x86_64`).

mod disk_io;
mod format;
mod manager;
mod persistence;
mod prefix_policy;
mod worker;

#[cfg(test)]
mod tests;

pub use format::{
    ckpt_img_prefix_matches, crc32c, crc32c_table, crc32c_uses_hw, default_ckpt_dir,
    BitlockKvCkptHeader, CkptImgSpan, KvCacheDtype, KvGeometry, RopeFingerprintInput,
    CKPT_FLAG_UNCOMMITTED_FORK, CKPT_HEADER_SER_SIZE, CKPT_MAGIC, CKPT_MAX_CHUNK_TOKENS,
    CKPT_TARGET_CHUNK_BYTES, CKPT_TOK_BYTES, CKPT_VERSION, DEFAULT_MAX_SLOTS, DEFAULT_MIN_TOKENS,
    DEFAULT_RESTORE_THREADS, DEFAULT_VERIFY_RESTORE,
};
pub use manager::{
    allow_sibling_models_from_env, DiskCkptConfig, DiskCkptManager, DiskCkptSlot, RestoreOutcome,
};
pub use prefix_policy::{
    decide_prefix_resume, is_completed_assistant_turn, CkptKvAccess, CkptStateAccess, NoExtraState,
    PrefixResume, TurnMarkers,
};
