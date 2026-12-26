// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Disk KV checkpoint manager state, slot index, LRU eviction, and gather/scatter helpers.
//!
//! Owns the in-memory slot directory, compatibility scan, prefix lookup, and parallel
//! chunk gather/scatter primitives shared by [`super::persistence`] and [`super::worker`].
//!
//! Used by: `crate::serve::kv_disk_cache::{persistence, worker, mod}`, `crate::cli::serve`.
//! Calls: `crate::serve::kv_disk_cache::{format, prefix_policy, disk_io}`.

use super::disk_io::{
    decode_token_ids, pread_range_file, read_images_bin, sync_dir_if_supported,
};
use super::format::{
    ckpt_img_prefix_matches, crc32c, default_ckpt_dir, BitlockKvCkptHeader, CkptImgSpan,
    KvGeometry, RopeFingerprintInput, CKPT_HEADER_SER_SIZE, DEFAULT_MAX_SLOTS, DEFAULT_MIN_TOKENS,
    DEFAULT_RESTORE_THREADS, DEFAULT_VERIFY_RESTORE,
};
use super::prefix_policy::{same_chat_tokens, CkptKvAccess, TurnMarkers};
use crate::common::positioned_io::{read_exact_at, write_all_at};
use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::AtomicBool;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

// ---- Manager configuration, slot index & public outcomes --------------------------------------

/// Runtime configuration for `DiskCkptManager`.
#[derive(Debug, Clone)]
pub struct DiskCkptConfig {
    pub dir: PathBuf,
    pub max_slots: usize,
    pub min_tokens: usize,
    pub restore_threads: usize,
    pub verify_restore: bool,
    /// Opt-in sibling checkpoint sharing (`BITLOCK_CKPT_ALLOW_SIBLING_MODELS=1`).
    /// Always overridden to `false` when `BITLOCK_CKPT_STRICT_MODEL_HASH=1`.
    pub allow_sibling_models: bool,
}

/// Resolve opt-in sibling checkpoint sharing from environment variables (`false` by default).
pub fn allow_sibling_models_from_env() -> bool {
    if std::env::var("BITLOCK_CKPT_STRICT_MODEL_HASH").is_ok_and(|v| v == "1") {
        return false;
    }
    std::env::var("BITLOCK_CKPT_ALLOW_SIBLING_MODELS").is_ok_and(|v| v == "1")
}

impl Default for DiskCkptConfig {
    fn default() -> Self {
        Self {
            dir: default_ckpt_dir(),
            max_slots: DEFAULT_MAX_SLOTS,
            min_tokens: DEFAULT_MIN_TOKENS,
            restore_threads: DEFAULT_RESTORE_THREADS,
            verify_restore: DEFAULT_VERIFY_RESTORE,
            allow_sibling_models: allow_sibling_models_from_env(),
        }
    }
}

/// Snapshot metadata for one checkpoint slot under `--ckpt-dir`.
#[derive(Debug, Clone)]
pub struct DiskCkptSlot {
    pub id: u64,
    pub path: PathBuf,
    pub header: BitlockKvCkptHeader,
    pub committed_ids: Vec<u32>,
    pub committed_imgs: Vec<CkptImgSpan>,
    pub last_used: u64,
    pub header_ok: bool,
}

/// Outcome returned by `DiskCkptManager::restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub reused_tokens: usize,
    pub next_tok: Option<u32>,
    /// Elapsed restore wall-clock time in integer microseconds.
    pub elapsed_us: u64,
    pub verified: bool,
}

pub(super) struct SlotIndex {
    pub(super) slots: Vec<DiskCkptSlot>,
    pub(super) clock: u64,
    pub(super) next_id: u64,
}

pub(super) struct SaveJob {
    pub(super) slot: u64,
    pub(super) prev_len: usize,
    pub(super) ids_delta: Vec<u32>,
    pub(super) imgs: Vec<CkptImgSpan>,
    pub(super) kv_delta: Vec<u8>,
    pub(super) state_blob: Vec<u8>,
    pub(super) header: BitlockKvCkptHeader,
}

pub(super) struct WorkerState {
    pub(super) queue: VecDeque<SaveJob>,
    pub(super) stop: bool,
}

pub(super) struct WorkerInner {
    pub(super) state: Mutex<WorkerState>,
    pub(super) cv: Condvar,
    pub(super) idle: AtomicBool,
}

/// LRU-bounded, crash-safe disk KV checkpoint manager with incremental delta saves,
/// async background persistence, multi-threaded bulk restore, and CoW prefix forking.
pub struct DiskCkptManager {
    pub(super) cfg: DiskCkptConfig,
    pub(super) geometry: KvGeometry,
    pub(super) model_hash: u32,
    pub(super) rope_hash: u32,
    pub(super) rope: RopeFingerprintInput,
    pub(super) markers: TurnMarkers,
    pub(super) index: Arc<Mutex<SlotIndex>>,
    pub(super) last_restore_error: Mutex<String>,
    pub(super) worker_inner: Arc<WorkerInner>,
    pub(super) worker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl DiskCkptManager {
    pub fn new(
        cfg: DiskCkptConfig,
        model_dir: &Path,
        geometry: KvGeometry,
        rope: RopeFingerprintInput,
        markers: TurnMarkers,
    ) -> Self {
        let model_hash = if cfg.allow_sibling_models {
            BitlockKvCkptHeader::fingerprint_sibling_model(model_dir)
        } else {
            BitlockKvCkptHeader::fingerprint_model(model_dir)
        };
        let rope_hash = BitlockKvCkptHeader::fingerprint_rope(&rope);
        if cfg.max_slots > 0 {
            let _ = fs::create_dir_all(&cfg.dir);
        }
        Self {
            cfg,
            geometry,
            model_hash,
            rope_hash,
            rope,
            markers,
            index: Arc::new(Mutex::new(SlotIndex {
                slots: Vec::new(),
                clock: 0,
                next_id: 0,
            })),
            last_restore_error: Mutex::new(String::new()),
            worker_inner: Arc::new(WorkerInner {
                state: Mutex::new(WorkerState {
                    queue: VecDeque::new(),
                    stop: false,
                }),
                cv: Condvar::new(),
                idle: AtomicBool::new(true),
            }),
            worker_handle: Mutex::new(None),
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.max_slots > 0 && self.geometry.tok_record_bytes().unwrap_or(0) > 0
    }

    pub fn config(&self) -> &DiskCkptConfig {
        &self.cfg
    }

    pub fn geometry(&self) -> &KvGeometry {
        &self.geometry
    }

    pub fn model_hash(&self) -> u32 {
        self.model_hash
    }

    pub fn rope_hash(&self) -> u32 {
        self.rope_hash
    }

    pub fn last_restore_error(&self) -> String {
        self.last_restore_error
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    pub(super) fn set_restore_error(&self, msg: impl Into<String>) {
        if let Ok(mut guard) = self.last_restore_error.lock() {
            *guard = msg.into();
        }
    }

    pub(super) fn slot_path(&self, id: u64) -> PathBuf {
        self.cfg.dir.join(format!("slot_{id}"))
    }

    pub(super) fn alloc_slot_dir(&self, id: u64) -> std::io::Result<PathBuf> {
        let path = self.slot_path(id);
        fs::create_dir_all(&path)?;
        Ok(path)
    }

    pub(super) fn make_header_base(
        &self,
        committed_len: usize,
        next_tok: Option<u32>,
        flags: u32,
        last_target_prob_bits: u32,
        last_target_margin_bits: u32,
    ) -> BitlockKvCkptHeader {
        let rec_bytes = self.geometry.tok_record_bytes().unwrap_or(0) as u64;
        BitlockKvCkptHeader {
            valid: true,
            model_hash: self.model_hash,
            rope_hash: self.rope_hash,
            rope_type: self.rope.rope_type,
            rope_auto_yarn: i32::from(self.rope.auto_yarn),
            rope_freq_base_bits: self.rope.freq_base_bits,
            rope_factor_bits: self.rope.factor_bits,
            rope_orig_ctx_bits: self.rope.orig_ctx_bits,
            rope_ext_factor_bits: self.rope.ext_factor_bits,
            kv_dtype: self.geometry.kv_dtype as u32,
            num_layers: self.geometry.num_layers,
            num_kv_heads: self.geometry.num_kv_heads,
            head_dim: self.geometry.head_dim,
            k_scale_bytes_per_tok_layer: self.geometry.k_scale_bytes_per_tok_layer,
            v_scale_bytes_per_tok_layer: self.geometry.v_scale_bytes_per_tok_layer,
            tok_record_bytes: rec_bytes,
            committed_len: committed_len as u64,
            next_tok: next_tok.map_or(-1, |t| t as i32),
            flags,
            last_target_prob_bits,
            last_target_margin_bits,
            state_size: 0,
            kv_bytes: (committed_len as u64).saturating_mul(rec_bytes),
            tok_crc32c: 0,
            kv_crc32c: 0,
            state_crc32c: 0,
            header_crc32c: 0,
        }
    }

    pub(super) fn read_state_header(&self, slot: u64) -> Option<BitlockKvCkptHeader> {
        let mut buf = [0u8; CKPT_HEADER_SER_SIZE];
        pread_range_file(&self.slot_path(slot).join("state.bin"), 0, &mut buf).ok()?;
        BitlockKvCkptHeader::deserialize(&buf)
    }

    pub(super) fn atomic_write_state(
        slot_dir: &Path,
        state_blob: &[u8],
        header: &BitlockKvCkptHeader,
    ) -> std::io::Result<BitlockKvCkptHeader> {
        let mut finalized = header.clone();
        finalized.state_size = state_blob.len() as u64;
        finalized.state_crc32c = crc32c(state_blob, 0);
        let hdr_bytes = finalized.serialize();
        let tmp_path = slot_dir.join("state.bin.tmp");
        let final_path = slot_dir.join("state.bin");
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)?;
            file.write_all(&hdr_bytes)?;
            if !state_blob.is_empty() {
                file.write_all(state_blob)?;
            }
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        sync_dir_if_supported(slot_dir);
        Ok(finalized)
    }

    // ---- Gather / scatter helpers -------------------------------------------------------------

    /// Gathers tokens `[lo..hi)` from `kv` into a contiguous canonical buffer.
    pub fn gather_records(
        geometry: &KvGeometry,
        kv: &dyn CkptKvAccess,
        lo: usize,
        hi: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return false;
        };
        let Some(kv_each) = geometry.k_or_v_bytes_per_tok_layer() else {
            return false;
        };
        let Some(layer_stride) = geometry.layer_record_bytes() else {
            return false;
        };
        let n = hi.saturating_sub(lo);
        out.resize(n * rec_bytes, 0);
        if n == 0 {
            return true;
        }
        if kv.gather_range(lo, hi, out) {
            if !kv.ok() {
                out.fill(0);
                return false;
            }
            return true;
        }
        let mut pos_idx = 0usize;
        for pos in lo..hi {
            let tok_base = pos_idx * rec_bytes;
            for layer in 0..geometry.num_layers as usize {
                let base = tok_base + layer * layer_stride;
                let (k_slice, rest) = out[base..base + layer_stride].split_at_mut(kv_each);
                let v_slice = &mut rest[..kv_each];
                kv.read_kv(layer, pos, k_slice, v_slice);
            }
            pos_idx += 1;
        }
        if !kv.ok() {
            out.fill(0);
            return false;
        }
        true
    }

    /// Scatters canonical buffer `[lo..hi)` into `kv`, fanning out across `threads` workers.
    pub fn scatter_records(
        geometry: &KvGeometry,
        kv: &dyn CkptKvAccess,
        lo: usize,
        hi: usize,
        src: &[u8],
        threads: usize,
    ) -> bool {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return false;
        };
        let Some(kv_each) = geometry.k_or_v_bytes_per_tok_layer() else {
            return false;
        };
        let Some(layer_stride) = geometry.layer_record_bytes() else {
            return false;
        };
        let n = hi.saturating_sub(lo);
        if n == 0 {
            return true;
        }
        if src.len() < n * rec_bytes {
            return false;
        }
        let worker_count = threads.max(1).min(n);
        let slice_tokens = n.div_ceil(worker_count);

        let scatter_slice = |a: usize, b: usize| {
            let buf = &src[a * rec_bytes..b * rec_bytes];
            if kv.scatter_range(lo + a, lo + b, buf) {
                return;
            }
            for offset in 0..(b - a) {
                let tok_base = offset * rec_bytes;
                let pos = lo + a + offset;
                for layer in 0..geometry.num_layers as usize {
                    let base = tok_base + layer * layer_stride;
                    let k_slice = &buf[base..base + kv_each];
                    let v_slice = &buf[base + kv_each..base + 2 * kv_each];
                    kv.write_kv(layer, pos, k_slice, v_slice);
                }
            }
        };

        if worker_count == 1 {
            scatter_slice(0, n);
        } else {
            thread::scope(|scope| {
                let mut a = 0usize;
                while a < n {
                    let b = (a + slice_tokens).min(n);
                    scope.spawn(move || scatter_slice(a, b));
                    a = b;
                }
            });
        }
        kv.ok()
    }

    pub(super) fn gather_write_chunks(&self, kv: &dyn CkptKvAccess, path: &Path, lo: usize, hi: usize, crc: &mut u32) -> bool {
        let Some(rec_bytes) = self.geometry.tok_record_bytes() else {
            return false;
        };
        let chunk_tokens = self.geometry.chunk_tokens();
        let Ok(file) = OpenOptions::new().write(true).create(true).open(path) else {
            return false;
        };
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            if !Self::gather_records(&self.geometry, kv, base, chunk_hi, &mut buf) {
                return false;
            }
            let off = (base as u64) * (rec_bytes as u64);
            if write_all_at(&file, off, &buf).is_err() {
                return false;
            }
            *crc = crc32c(&buf, *crc);
            base = chunk_hi;
        }
        file.sync_all().is_ok()
    }

    pub(super) fn pread_scatter_chunks(
        &self,
        kv: &dyn CkptKvAccess,
        path: &Path,
        lo: usize,
        hi: usize,
        crc: &mut u32,
        threads: usize,
    ) -> bool {
        let Some(rec_bytes) = self.geometry.tok_record_bytes() else {
            return false;
        };
        let Ok(file) = File::open(path) else {
            return false;
        };
        let chunk_tokens = self.geometry.chunk_tokens();
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            let want = (chunk_hi - base) * rec_bytes;
            buf.resize(want, 0);
            let off = (base as u64) * (rec_bytes as u64);
            if read_exact_at(&file, off, &mut buf).is_err() {
                return false;
            }
            *crc = crc32c(&buf, *crc);
            if !Self::scatter_records(&self.geometry, kv, base, chunk_hi, &buf, threads) {
                return false;
            }
            base = chunk_hi;
        }
        true
    }

    pub(super) fn verify_gathered_crc(&self, kv: &dyn CkptKvAccess, lo: usize, hi: usize, expect_crc: u32) -> bool {
        let chunk_tokens = self.geometry.chunk_tokens();
        let mut got = 0u32;
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            if !Self::gather_records(&self.geometry, kv, base, chunk_hi, &mut buf) {
                return false;
            }
            got = crc32c(&buf, got);
            base = chunk_hi;
        }
        got == expect_crc
    }

    // ---- Slot index operations ----------------------------------------------------------------

    /// Scans `<ckpt-dir>/slot_*/` into RAM, ignoring incompatible or corrupt slots without deleting them.
    /// Deduplicates multiple slots belonging to the same conversation (keeping the longest/newest).
    pub fn scan(&self) {
        if let Ok(mut idx) = self.index.lock() {
            idx.slots.clear();
        }
        if !self.enabled() {
            return;
        }
        let Ok(entries) = fs::read_dir(&self.cfg.dir) else {
            return;
        };
        let mut dirs: Vec<(u64, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(id_str) = name.strip_prefix("slot_") else {
                continue;
            };
            if let Ok(id) = id_str.parse::<u64>() {
                dirs.push((id, path));
            }
        }
        dirs.sort_by_key(|(id, _)| *id);

        let mut max_seen: Option<u64> = None;
        let mut found = Vec::new();
        for (dir_id, dir_path) in dirs {
            max_seen = Some(max_seen.map_or(dir_id, |prev| prev.max(dir_id)));
            let mut hdr_buf = [0u8; CKPT_HEADER_SER_SIZE];
            if pread_range_file(&dir_path.join("state.bin"), 0, &mut hdr_buf).is_err() {
                continue;
            }
            let Some(header) = BitlockKvCkptHeader::deserialize(&hdr_buf) else {
                continue;
            };
            if !header.matches_compatible(self.model_hash, self.rope_hash, &self.geometry) {
                continue;
            }
            let committed_ids = fs::read(dir_path.join("tokens.bin"))
                .map(|raw| decode_token_ids(&raw))
                .unwrap_or_default();
            let committed_imgs = read_images_bin(&dir_path.join("images.bin"));
            found.push(DiskCkptSlot {
                id: dir_id,
                path: dir_path,
                header,
                committed_ids,
                committed_imgs,
                last_used: 0,
                header_ok: true,
            });
        }

        // Enforce strictly one committed slot per conversation when turn markers identify it.
        let mut i = 0usize;
        while i < found.len() {
            if found[i].header.is_uncommitted_fork() {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < found.len() {
                if !found[j].header.is_uncommitted_fork()
                    && same_chat_tokens(&found[i].committed_ids, &found[j].committed_ids, &self.markers)
                {
                    let j_better = found[j].committed_ids.len() > found[i].committed_ids.len()
                        || (found[j].committed_ids.len() == found[i].committed_ids.len()
                            && found[j].id > found[i].id);
                    if j_better {
                        let _ = fs::remove_dir_all(&found[i].path);
                        found[i] = found.remove(j);
                    } else {
                        let _ = fs::remove_dir_all(&found[j].path);
                        found.remove(j);
                    }
                } else {
                    j += 1;
                }
            }
            i += 1;
        }

        if let Ok(mut idx) = self.index.lock() {
            idx.slots = found;
            idx.next_id = max_seen.map_or(0, |m| m + 1);
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
    }

    /// Finds the committed slot with the longest exact token prefix `M <= req_ids.len()`.
    /// Returns `Some((slot_id, matched_len))`. Skips slots longer than `req_ids` and
    /// uncommitted `fork_from()` placeholders.
    pub fn find_best_prefix(&self, req_ids: &[u32], req_imgs: &[CkptImgSpan]) -> Option<(u64, usize)> {
        let req_len = req_ids.len();
        let idx = self.index.lock().ok()?;
        let mut best: Option<(u64, usize)> = None;
        for slot in &idx.slots {
            if !slot.header_ok || slot.header.is_uncommitted_fork() {
                continue;
            }
            let m = slot.committed_ids.len();
            if m == 0 || m > req_len {
                continue;
            }
            if !ckpt_img_prefix_matches(&slot.committed_imgs, req_imgs, m) {
                continue;
            }
            if slot.committed_ids[..m] == req_ids[..m]
                && best.is_none_or(|(_, best_len)| m > best_len)
            {
                best = Some((slot.id, m));
            }
        }
        best
    }

    pub fn committed_ids_of(&self, slot: u64) -> Option<Vec<u32>> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot) {
                return Some(s.committed_ids.clone());
            }
        }
        let raw = fs::read(self.slot_path(slot).join("tokens.bin")).ok()?;
        Some(decode_token_ids(&raw))
    }

    pub fn committed_imgs_of(&self, slot: u64) -> Vec<CkptImgSpan> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot) {
                return s.committed_imgs.clone();
            }
        }
        read_images_bin(&self.slot_path(slot).join("images.bin"))
    }

    pub fn committed_header(&self, slot: u64) -> Option<BitlockKvCkptHeader> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot && s.header_ok) {
                return Some(s.header.clone());
            }
        }
        self.read_state_header(slot)
    }

    pub fn slot_count(&self) -> usize {
        self.index.lock().map_or(0, |idx| idx.slots.len())
    }

    pub fn slots_snapshot(&self) -> Vec<DiskCkptSlot> {
        self.index
            .lock()
            .map(|idx| idx.slots.clone())
            .unwrap_or_default()
    }

    pub(super) fn evict_locked(idx: &mut SlotIndex, max_slots: usize) {
        if max_slots == 0 {
            return;
        }
        while idx.slots.len() > max_slots {
            let mut victim = 0usize;
            let mut oldest = idx.slots[0].last_used;
            for (i, slot) in idx.slots.iter().enumerate().skip(1) {
                if slot.last_used < oldest {
                    oldest = slot.last_used;
                    victim = i;
                }
            }
            let removed = idx.slots.remove(victim);
            let _ = fs::remove_dir_all(&removed.path);
        }
    }

    pub fn evict_to_max_slots(&self) {
        if let Ok(mut idx) = self.index.lock() {
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
    }

}
