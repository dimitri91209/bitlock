// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Persistent KV disk-checkpoint bridge (`RunnerKvAccess`) and chat turn-marker builder for `bitlock --serve`.
//!
//! Translates `DiskCkptManager` per-layer and bulk-range KV gather/scatter requests directly into
//! `BitLockModelRunner::{gather_kv_range, scatter_kv_range}` calls without extra buffer copies.
//!
//! Used by: `crate::cli::serve::engine`.
//! Calls: `crate::runtime::model_runner::BitLockModelRunner`,
//! `crate::serve::kv_disk_cache::{CkptKvAccess, KvGeometry, TurnMarkers}`, and
//! `crate::serve::tokenizer::ModelTokenizer`.

use crate::runtime::model_runner::BitLockModelRunner;
use crate::serve::kv_disk_cache::{CkptKvAccess, KvGeometry, TurnMarkers};
use crate::serve::tokenizer::ModelTokenizer;
use std::sync::atomic::{AtomicBool, Ordering};

/// Bulk KV buffer bridge over `BitLockModelRunner` for `DiskCkptManager`.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::generate_stream`.
/// Calls: `BitLockModelRunner::{gather_kv_range, scatter_kv_range}`.
pub(super) struct RunnerKvAccess<'a> {
    runner: &'a BitLockModelRunner,
    tok_record_bytes: usize,
    layer_bytes: usize,
    kv_each_bytes: usize,
    err: AtomicBool,
}

impl<'a> RunnerKvAccess<'a> {
    /// Construct a KV gather/scatter bridge sized from `geometry`.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine::generate_stream`.
    /// Calls: `KvGeometry::{tok_record_bytes, layer_record_bytes, k_or_v_bytes_per_tok_layer}`.
    pub(super) fn new(runner: &'a BitLockModelRunner, geometry: &KvGeometry) -> Self {
        Self {
            runner,
            tok_record_bytes: geometry.tok_record_bytes().unwrap_or(0),
            layer_bytes: geometry.layer_record_bytes().unwrap_or(0),
            kv_each_bytes: geometry.k_or_v_bytes_per_tok_layer().unwrap_or(0),
            err: AtomicBool::new(false),
        }
    }
}

impl<'a> CkptKvAccess for RunnerKvAccess<'a> {
    fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]) {
        if self.tok_record_bytes == 0 || self.kv_each_bytes == 0 {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let mut rec = vec![0u8; self.tok_record_bytes];
        if self
            .runner
            .gather_kv_range(pos as u32, (pos + 1) as u32, &mut rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let base = layer * self.layer_bytes;
        let k_len = dst_k.len().min(self.kv_each_bytes);
        let v_len = dst_v.len().min(self.kv_each_bytes);
        dst_k[..k_len].copy_from_slice(&rec[base..base + k_len]);
        dst_v[..v_len]
            .copy_from_slice(&rec[base + self.kv_each_bytes..base + self.kv_each_bytes + v_len]);
    }

    fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]) {
        if self.tok_record_bytes == 0 || self.kv_each_bytes == 0 {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let mut rec = vec![0u8; self.tok_record_bytes];
        if self
            .runner
            .gather_kv_range(pos as u32, (pos + 1) as u32, &mut rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return;
        }
        let base = layer * self.layer_bytes;
        let k_len = src_k.len().min(self.kv_each_bytes);
        let v_len = src_v.len().min(self.kv_each_bytes);
        rec[base..base + k_len].copy_from_slice(&src_k[..k_len]);
        rec[base + self.kv_each_bytes..base + self.kv_each_bytes + v_len]
            .copy_from_slice(&src_v[..v_len]);
        if self
            .runner
            .scatter_kv_range(pos as u32, (pos + 1) as u32, &rec)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
        }
    }

    fn gather_range(&self, lo: usize, hi: usize, dst: &mut [u8]) -> bool {
        if hi <= lo {
            return true;
        }
        if self
            .runner
            .gather_kv_range(lo as u32, hi as u32, dst)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn scatter_range(&self, lo: usize, hi: usize, src: &[u8]) -> bool {
        if hi <= lo {
            return true;
        }
        if self
            .runner
            .scatter_kv_range(lo as u32, hi as u32, src)
            .is_err()
        {
            self.err.store(true, Ordering::Relaxed);
            return false;
        }
        true
    }

    fn ok(&self) -> bool {
        !self.err.load(Ordering::Relaxed)
    }
}

/// Probe single-token chat turn, thinking, tool-call, and whitespace markers from `tokenizer`
/// so `DiskCkptManager` persists only clean completed assistant turns.
///
/// Used by: `crate::cli::serve::engine::BitLockServeEngine::load_path`.
/// Calls: `ModelTokenizer::encode`.
pub(super) fn build_turn_markers(tokenizer: &ModelTokenizer) -> TurnMarkers {
    let encode_single = |s: &str| -> Vec<u32> {
        tokenizer
            .encode(s, false)
            .ok()
            .filter(|v| v.len() == 1)
            .unwrap_or_default()
    };
    let mut msg_start_ids = encode_single("<|im_start|>");
    if msg_start_ids.is_empty() {
        msg_start_ids = encode_single("<|start_header_id|>");
    }
    let mut msg_end_ids = encode_single("<|im_end|>");
    if msg_end_ids.is_empty() {
        msg_end_ids = encode_single("<|eot_id|>");
    }
    let system_id = encode_single("system").into_iter().next();
    let think_open_ids = encode_single("<think>");
    let think_close_ids = encode_single("</think>");
    let tool_call_open_ids = encode_single("<tool_call>");
    let tool_call_close_ids = encode_single("</tool_call>");
    let mut whitespace_ids = Vec::new();
    for ws in ["\n", "\n\n", " "] {
        for id in encode_single(ws) {
            if !whitespace_ids.contains(&id) {
                whitespace_ids.push(id);
            }
        }
    }
    TurnMarkers {
        msg_start_ids,
        msg_end_ids,
        system_id,
        think_open_ids,
        think_close_ids,
        tool_call_open_ids,
        tool_call_close_ids,
        whitespace_ids,
    }
}
