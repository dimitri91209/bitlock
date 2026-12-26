// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Prefix-resume decision policy, completed-turn guards, and KV/state access traits.
//!
//! Pure integer token-sequence guards determining when a prior disk KV slot can be
//! resumed or overwritten in place, plus the abstract [`CkptKvAccess`] and
//! [`CkptStateAccess`] traits implemented by serving engines.
//!
//! Used by: `crate::serve::kv_disk_cache::{manager, persistence, worker, mod}`, `crate::cli::serve`.
//! Calls: `std` only.

// ---- Prefix resume & completed-turn persistence guards ----------------------------------------

/// Exact action to take when a disk slot matches a prefix of length `M` of a request of length `N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixResume {
    /// Slot cannot serve this request; re-prefill from scratch.
    None,
    /// `M == N` and greedy: reuse the committed `next_tok` directly (never re-step token `M - 1`).
    ReuseSavedNext,
    /// `M == N` and sampling: re-run only LM head + sampler from the saved final hidden row.
    ResampleFromHidden,
    /// `M < N`: restore `[0..M)` and prefill only the tail `[M..N)`.
    PrefillTail,
}

/// Decides how to resume a matching prefix of length `matched_len` (`M`) for request length
/// `request_len` (`N`) without ever double-stepping token `M - 1`.
pub fn decide_prefix_resume(
    matched_len: usize,
    request_len: usize,
    greedy: bool,
    final_hidden_len: i64,
) -> PrefixResume {
    if matched_len == 0 || matched_len > request_len {
        return PrefixResume::None;
    }
    if matched_len < request_len {
        return PrefixResume::PrefillTail;
    }
    if greedy {
        return PrefixResume::ReuseSavedNext;
    }
    if final_hidden_len >= 0 && (final_hidden_len as usize) == matched_len {
        PrefixResume::ResampleFromHidden
    } else {
        PrefixResume::None
    }
}

/// Tokenizer-derived special token IDs for conversation identity and end-of-turn checks.
/// Parameterized per model (never hardcoded to one vocabulary).
#[derive(Debug, Clone, Default)]
pub struct TurnMarkers {
    pub msg_start_ids: Vec<u32>,
    pub msg_end_ids: Vec<u32>,
    pub system_id: Option<u32>,
    pub think_open_ids: Vec<u32>,
    pub think_close_ids: Vec<u32>,
    pub tool_call_open_ids: Vec<u32>,
    pub tool_call_close_ids: Vec<u32>,
    pub whitespace_ids: Vec<u32>,
}

/// Returns `true` iff a generation ended at a clean, persistable assistant turn boundary:
/// - `stopped_cleanly` is `true` (EOS / stop sequence, not length cutoff or cancel),
/// - any `<think>` opened in the assistant turn was closed by `</think>`,
/// - no `<tool_call>` block remains open or was left as an incomplete intermediate step,
/// - if thinking was opened, non-whitespace post-think content or a closed tool call exists.
pub fn is_completed_assistant_turn(
    history: &[u32],
    prompt_len: usize,
    stopped_cleanly: bool,
    markers: &TurnMarkers,
) -> bool {
    if !stopped_cleanly || prompt_len >= history.len() {
        return false;
    }
    let mut scan_start = prompt_len;
    if !markers.msg_start_ids.is_empty() {
        for idx in (0..prompt_len).rev() {
            if markers.msg_start_ids.contains(&history[idx]) {
                scan_start = idx;
                break;
            }
        }
    }
    let mut saw_think_open = false;
    let mut in_think = false;
    let mut think_closed = false;
    let mut in_tool_call = false;
    let mut saw_tool_call = false;
    let mut has_post_think_content = false;

    for &tid in &history[scan_start..] {
        if markers.think_open_ids.contains(&tid) && !think_closed {
            saw_think_open = true;
            in_think = true;
        } else if markers.think_close_ids.contains(&tid) && in_think {
            in_think = false;
            think_closed = true;
        } else if !in_think {
            if markers.tool_call_open_ids.contains(&tid) {
                in_tool_call = true;
                saw_tool_call = true;
            } else if markers.tool_call_close_ids.contains(&tid) && in_tool_call {
                in_tool_call = false;
            } else if think_closed && !markers.whitespace_ids.contains(&tid) {
                has_post_think_content = true;
            }
        }
    }

    if in_think || in_tool_call || saw_tool_call {
        return false;
    }
    if saw_think_open && !has_post_think_content {
        return false;
    }
    true
}

pub(super) fn first_user_msg_span(ids: &[u32], markers: &TurnMarkers) -> Option<(usize, usize)> {
    if markers.msg_start_ids.is_empty() {
        return None;
    }
    let mut i = 0usize;
    while i + 1 < ids.len() {
        if !markers.msg_start_ids.contains(&ids[i]) {
            i += 1;
            continue;
        }
        if markers.system_id == Some(ids[i + 1]) {
            i += 1;
            continue;
        }
        let lo = i;
        let cap = ids.len().min(i + 1024);
        let mut hi = cap;
        for (j, &tok) in ids.iter().enumerate().take(cap).skip(i + 2) {
            if markers.msg_end_ids.contains(&tok) || markers.msg_start_ids.contains(&tok) {
                hi = j;
                break;
            }
        }
        return (hi > lo + 2).then_some((lo, hi));
    }
    None
}

pub(super) fn same_chat_tokens(a: &[u32], b: &[u32], markers: &TurnMarkers) -> bool {
    let (Some((la, ha)), Some((lb, hb))) = (
        first_user_msg_span(a, markers),
        first_user_msg_span(b, markers),
    ) else {
        return false;
    };
    ha - la == hb - lb && a[la..ha] == b[lb..hb]
}

// ---- Abstract KV & extra-state access traits --------------------------------------------------

/// Abstract canonical per-token KV source/sink decoupled from live VRAM/host layout.
///
/// Methods take `&self` and require `Sync` so `restore()` can scatter disjoint `[lo, hi)`
/// ranges concurrently across `restore_threads` worker threads without locking.
pub trait CkptKvAccess: Sync {
    /// Reads one token's `(K, V)` bytes for `layer` at position `pos`.
    fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]);
    /// Writes one token's `(K, V)` bytes for `layer` at position `pos`.
    fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]);

    /// Optional bulk gather of `[lo, hi)` into canonical layout (`(hi - lo) * tok_record_bytes`).
    /// Returns `false` to fall back to per-token `read_kv`.
    fn gather_range(&self, _lo: usize, _hi: usize, _dst: &mut [u8]) -> bool {
        false
    }
    /// Optional bulk scatter of canonical `[lo, hi)` into engine KV buffers.
    /// Must be safe to call concurrently with disjoint ranges. Returns `false` to fall back.
    fn scatter_range(&self, _lo: usize, _hi: usize, _src: &[u8]) -> bool {
        false
    }
    /// Sticky failure latch; checked after every gather/scatter step.
    fn ok(&self) -> bool {
        true
    }
}

/// Optional fixed-size opaque engine state blob (for models with recurrent/MTP/draft state).
/// Standard dense and MoE attention models can pass `NoExtraState`.
pub trait CkptStateAccess {
    fn size(&self) -> usize;
    fn write_to(&self, dst: &mut [u8]);
    fn read_from(&mut self, src: &[u8]);
    fn ok(&self) -> bool {
        true
    }
    /// History length belonging to the saved final post-norm hidden row, or `-1` if absent.
    fn restored_final_hidden_len(&self) -> i64 {
        -1
    }
}

/// Zero-sized state accessor for pure attention models with no extra recurrent state.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoExtraState;

impl CkptStateAccess for NoExtraState {
    fn size(&self) -> usize {
        0
    }
    fn write_to(&self, _dst: &mut [u8]) {}
    fn read_from(&mut self, _src: &[u8]) {}
}

