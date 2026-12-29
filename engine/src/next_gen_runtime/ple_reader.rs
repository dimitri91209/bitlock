// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-Rust `std` Per-Layer Embedding (`PLE`) disk row reader & 8-way set-associative cache
//! (`engine/src/next_gen_runtime/ple_reader.rs`).
//!
//! Verified on real checkpoints (`nvidia--` `1`-file `model-fp8-mtp-ple.safetensors` AND
//! `dealignai--` `10`-file `model-plefp8-00000..00009.safetensors`):
//! - **0-indexed layer `1` trap:** `config.json` says `"ple_layer_ids": [2]` (1-indexed),
//!   whereas ALL `138` safetensors keys are `model.language_model.layers.1.ple.*` and runtime
//!   executes PLE strictly at **0-indexed `layer_idx == 1`**.
//! - **Multi-file numeric shard table:** Maps numeric `shard_0..shard_{N-1}` explicitly to
//!   `(file_idx, byte_offset, rows)` — never assumes a single file or lexicographical order.
//! - **Raw `160 B/row` `F8_E4M3` in place:** Verified by `Qwen4PleSpec.lean` (`L3`): raw
//!   `160 B/row` strictly beats `64`-col tile-padded `FormatId 14` (`192 B/row` before escapes).
//! - **Split async `issue`/`collect`:** Deduplicates batch misses, sorts by `(file_idx, byte_off)`,
//!   dispatches across a bounded I/O thread pool with per-thread lazy `File` handles, and **never**
//!   holds the cache mutex across disk I/O (`0` `mmap`, `0` `O_DIRECT`, `0` `unsafe`, `0` floats).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner` (before **0-indexed layer `1`**).
//! Calls: `crate::common::positioned_io::read_exact_at`, Rust `std` only.

use std::collections::{HashMap, VecDeque};
use std::fs::File;
use std::path::PathBuf;
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use crate::common::positioned_io::read_exact_at;

/// Zero-indexed decoder layer where `qwen4_exp` executes PLE (`layers.1.ple.*`).
pub const QWEN4_PLE_LAYER_INDEX: usize = 1;

/// Default `PLE` row width in bytes (`160 B` of `F8_E4M3` per n-gram head row).
pub const PLE_ROW_BYTES: usize = 160;

/// Default number of n-gram heads (`8` bigram + `8` trigram = `16`).
pub const PLE_NUM_HEADS: usize = 16;

/// Default `RowCache` capacity (`262,144` rows = `32,768` sets × `8`-way = `40 MiB` data).
pub const DEFAULT_PLE_CACHE_ROWS: usize = 262_144;

/// High-hit optional `RowCache` capacity (`1,048,576` rows = `160 MiB` data).
pub const HIGH_HIT_PLE_CACHE_ROWS: usize = 1_048_576;

/// Set associativity matching `ple_reader.cpp` (`8`-way round-robin).
const ROW_CACHE_WAYS: usize = 8;

/// Location of one numeric `ngram_embedding.shard_{i}.weight` tensor on disk.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PleShardLoc {
    pub file_idx: usize,
    /// Absolute byte offset of row `0` inside `shard_files[file_idx]`.
    pub byte_offset: u64,
    /// Number of rows stored in this shard (`2,500,012` on `qwen4_exp`).
    pub rows: u64,
}

/// Checkpoint-loaded `PLE` metadata (never hardcoded; loaded from safetensors / `ple_manifest.json`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PleManifest {
    pub layer_multipliers: [u64; 3],
    pub ngram_heads_offsets: Vec<u64>,
    pub ngram_heads_vocab_sizes: Vec<u64>,
    pub weight_scale_bf16_bits: u16,
    pub eos_token_id: i64,
    pub row_bytes: usize,
    pub rows_per_shard: u64,
    pub shard_files: Vec<PathBuf>,
    /// Indexed strictly by **numeric** shard ID `0..num_shards` (never lexicographical).
    pub shards: Vec<PleShardLoc>,
}

impl PleManifest {
    /// Validate invariants (`non-empty shards`, `row_bytes > 0`, `offset + vocab <= total_rows`).
    pub fn validate(&self) -> Result<(), String> {
        if self.row_bytes == 0 || self.rows_per_shard == 0 {
            return Err("PleManifest: row_bytes and rows_per_shard must be > 0".into());
        }
        if self.shards.is_empty() || self.shard_files.is_empty() {
            return Err("PleManifest: shards and shard_files must be non-empty".into());
        }
        if self.ngram_heads_offsets.len() != self.ngram_heads_vocab_sizes.len()
            || self.ngram_heads_offsets.is_empty()
            || self.ngram_heads_offsets.len() % 2 != 0
        {
            return Err("PleManifest: head offsets/vocab_sizes must match and be even non-empty".into());
        }
        let total_rows = (self.shards.len() as u64)
            .checked_mul(self.rows_per_shard)
            .ok_or_else(|| "PleManifest: total_rows overflow".to_string())?;
        for (i, sh) in self.shards.iter().enumerate() {
            if sh.file_idx >= self.shard_files.len() {
                return Err(format!(
                    "PleManifest: shard {i} file_idx {} >= {}",
                    sh.file_idx,
                    self.shard_files.len()
                ));
            }
            if sh.rows < self.rows_per_shard && i + 1 < self.shards.len() {
                return Err(format!(
                    "PleManifest: interior shard {i} has {} rows < rows_per_shard {}",
                    sh.rows, self.rows_per_shard
                ));
            }
            let span = sh
                .rows
                .checked_mul(self.row_bytes as u64)
                .ok_or_else(|| format!("PleManifest: shard {i} byte span overflow"))?;
            if sh.byte_offset.checked_add(span).is_none() {
                return Err(format!("PleManifest: shard {i} byte offset overflow"));
            }
        }
        for h in 0..self.ngram_heads_offsets.len() {
            let vocab = self.ngram_heads_vocab_sizes[h];
            let off = self.ngram_heads_offsets[h];
            if vocab == 0 {
                return Err(format!("PleManifest: head {h} vocab_size == 0"));
            }
            let end = off
                .checked_add(vocab)
                .ok_or_else(|| format!("PleManifest: head {h} offset+vocab overflow"))?;
            if end > total_rows {
                return Err(format!(
                    "PleManifest: head {h} range [{off}, {end}) exceeds total_rows {total_rows}"
                ));
            }
        }
        Ok(())
    }

    /// Resolve a logical row index `row_idx` to `(file_idx, absolute_byte_offset)`.
    #[inline]
    pub fn resolve_row_offset(&self, row_idx: u32) -> Result<(usize, u64), String> {
        let r = row_idx as u64;
        let shard_id = (r / self.rows_per_shard) as usize;
        let in_shard = r % self.rows_per_shard;
        let sh = self.shards.get(shard_id).ok_or_else(|| {
            format!(
                "PleManifest: row_idx {row_idx} -> shard {shard_id} out of bounds ({})",
                self.shards.len()
            )
        })?;
        if in_shard >= sh.rows {
            return Err(format!(
                "PleManifest: row_idx {row_idx} -> in_shard {in_shard} >= shard.rows {}",
                sh.rows
            ));
        }
        let byte_off = sh
            .byte_offset
            .checked_add(in_shard.checked_mul(self.row_bytes as u64).ok_or_else(|| {
                "PleManifest: row byte offset multiply overflow".to_string()
            })?)
            .ok_or_else(|| "PleManifest: row byte offset add overflow".to_string())?;
        Ok((sh.file_idx, byte_off))
    }

    /// Exact pure-integer `ngram_rows` hash matching `ngram.cpp:64-99` (`0` floats).
    ///
    /// `prev` holds oldest-first predecessor token IDs `[tok_{t-2}, tok_{t-1}]` (`< 0` for BoS).
    /// Segment cut at `< 0` or `eos_token_id` is evaluated **before** storing into `ctx`.
    pub fn ngram_rows(&self, tok: i64, prev: [i64; 2], out_rows: &mut [u32]) -> Result<(), String> {
        let num_heads = self.ngram_heads_offsets.len();
        if out_rows.len() < num_heads {
            return Err(format!(
                "PleManifest::ngram_rows: out_rows len {} < {num_heads}",
                out_rows.len()
            ));
        }
        let heads_per_ngram = num_heads / 2;
        let mut ctx = [0u64; 3];
        ctx[0] = tok as u64;
        let mut cut = false;
        for step in 1..3usize {
            let pred = if cut { -1 } else { prev[2 - step] };
            cut = cut || pred < 0 || pred == self.eos_token_id;
            ctx[step] = (if cut { self.eos_token_id } else { pred }) as u64;
        }
        for ngram_n in 2..=3usize {
            let mut mixed = ctx[0].wrapping_mul(self.layer_multipliers[0]);
            for j in 1..ngram_n {
                mixed ^= ctx[j].wrapping_mul(self.layer_multipliers[j]);
            }
            let base = (ngram_n - 2) * heads_per_ngram;
            for g in 0..heads_per_ngram {
                let h = base + g;
                let row = (mixed % self.ngram_heads_vocab_sizes[h]) + self.ngram_heads_offsets[h];
                out_rows[h] = u32::try_from(row).map_err(|_| {
                    format!("PleManifest::ngram_rows: row {row} exceeds u32::MAX")
                })?;
            }
        }
        Ok(())
    }
}

/// 8-way set-associative row cache with per-set round-robin eviction keyed by `row_idx: u32`.
struct RowCache {
    num_sets: usize,
    row_bytes: usize,
    tags: Vec<u32>,
    data: Vec<u8>,
    rr_cursor: Vec<u8>,
}

const EMPTY_TAG: u32 = u32::MAX;

impl RowCache {
    fn new(capacity_rows: usize, row_bytes: usize) -> Self {
        if capacity_rows < ROW_CACHE_WAYS {
            return Self {
                num_sets: 0,
                row_bytes,
                tags: Vec::new(),
                data: Vec::new(),
                rr_cursor: Vec::new(),
            };
        }
        let num_sets = (capacity_rows / ROW_CACHE_WAYS).next_power_of_two() >> if (capacity_rows / ROW_CACHE_WAYS).is_power_of_two() { 0 } else { 1 };
        let num_sets = num_sets.max(1);
        let total_slots = num_sets * ROW_CACHE_WAYS;
        Self {
            num_sets,
            row_bytes,
            tags: vec![EMPTY_TAG; total_slots],
            data: vec![0u8; total_slots * row_bytes],
            rr_cursor: vec![0u8; num_sets],
        }
    }

    #[inline]
    fn set_index(&self, row_idx: u32) -> usize {
        // Lightweight integer mix to spread prime-modulo n-gram rows evenly across sets.
        let h = row_idx.wrapping_mul(0x9E37_79B1);
        (h as usize) & (self.num_sets - 1)
    }

    fn lookup_into(&self, row_idx: u32, dst: &mut [u8]) -> bool {
        if self.num_sets == 0 {
            return false;
        }
        let set_base = self.set_index(row_idx) * ROW_CACHE_WAYS;
        for way in 0..ROW_CACHE_WAYS {
            if self.tags[set_base + way] == row_idx {
                let d_off = (set_base + way) * self.row_bytes;
                dst.copy_from_slice(&self.data[d_off..d_off + self.row_bytes]);
                return true;
            }
        }
        false
    }

    fn insert(&mut self, row_idx: u32, src: &[u8]) {
        if self.num_sets == 0 {
            return;
        }
        let set_idx = self.set_index(row_idx);
        let set_base = set_idx * ROW_CACHE_WAYS;
        for way in 0..ROW_CACHE_WAYS {
            if self.tags[set_base + way] == row_idx {
                let d_off = (set_base + way) * self.row_bytes;
                self.data[d_off..d_off + self.row_bytes].copy_from_slice(src);
                return;
            }
        }
        let way = self.rr_cursor[set_idx] as usize;
        self.rr_cursor[set_idx] = ((way + 1) & (ROW_CACHE_WAYS - 1)) as u8;
        self.tags[set_base + way] = row_idx;
        let d_off = (set_base + way) * self.row_bytes;
        self.data[d_off..d_off + self.row_bytes].copy_from_slice(src);
    }
}

struct MissReadItem {
    row_idx: u32,
    file_idx: usize,
    byte_off: u64,
    out_slot: usize,
}

struct PendingBatch {
    n_tokens: usize,
    num_heads: usize,
    row_bytes: usize,
    /// Per `(tok * num_heads + h)` index into `unique_rows`.
    cell_to_unique: Vec<usize>,
    /// Cached hits placed directly in `hit_bufs[u]` (`None` for misses read by I/O pool).
    unique_row_ids: Vec<u32>,
    unique_bytes: Vec<Vec<u8>>,
    misses: Vec<MissReadItem>,
}

/// Ticket returned by [`PleDiskReader::issue`] and consumed by [`PleDiskReader::collect`].
pub struct PleReadTicket {
    pending: PendingBatch,
    result_rx: Arc<(Mutex<Option<Result<Vec<(u32, Vec<u8>)>, String>>>, Condvar)>,
}

struct IoJob {
    misses: Vec<MissReadItem>,
    row_bytes: usize,
    result_tx: Arc<(Mutex<Option<Result<Vec<(u32, Vec<u8>)>, String>>>, Condvar)>,
}

struct IoShared {
    manifest: Arc<PleManifest>,
    queue: Mutex<(VecDeque<IoJob>, bool)>,
    cv: Condvar,
}

fn run_io_worker(shared: Arc<IoShared>) {
    let mut local_files: HashMap<usize, File> = HashMap::new();
    loop {
        let job = {
            let mut guard = match shared.queue.lock() {
                Ok(g) => g,
                Err(_) => return,
            };
            while guard.0.is_empty() && !guard.1 {
                guard = match shared.cv.wait(guard) {
                    Ok(g) => g,
                    Err(_) => return,
                };
            }
            if let Some(j) = guard.0.pop_front() {
                j
            } else {
                return;
            }
        };

        let mut fetched: Result<Vec<(u32, Vec<u8>)>, String> = Ok(Vec::with_capacity(job.misses.len()));
        for miss in job.misses {
            let file_res: Result<&File, String> = match local_files.get(&miss.file_idx) {
                Some(f) => Ok(f),
                None => {
                    let path = &shared.manifest.shard_files[miss.file_idx];
                    match File::open(path) {
                        Ok(f) => Ok(&*local_files.entry(miss.file_idx).or_insert(f)),
                        Err(e) => Err(format!("PleDiskReader: open {} failed: {e}", path.display())),
                    }
                }
            };
            let file = match file_res {
                Ok(f) => f,
                Err(e) => {
                    fetched = Err(e);
                    break;
                }
            };
            let mut buf = vec![0u8; job.row_bytes];
            if let Err(e) = read_exact_at(file, miss.byte_off, &mut buf) {
                fetched = Err(format!(
                    "PleDiskReader: short/failed read row={} file={} off={}: {e}",
                    miss.row_idx, miss.file_idx, miss.byte_off
                ));
                break;
            }
            if let Ok(ref mut v) = fetched {
                v.push((miss.row_idx, buf));
            }
        }

        let (lock, cv) = &*job.result_tx;
        if let Ok(mut slot) = lock.lock() {
            *slot = Some(fetched);
            cv.notify_all();
        };
    }
}

/// Pure-`std` async `PLE` row reader with bounded 8-way round-robin `RowCache`.
///
/// The cache mutex is locked **only** for fast in-memory lookup/insert and is **never**
/// held across disk I/O.
pub struct PleDiskReader {
    manifest: Arc<PleManifest>,
    cache: Mutex<RowCache>,
    shared: Arc<IoShared>,
    workers: Vec<JoinHandle<()>>,
}

impl PleDiskReader {
    /// Construct a new `PleDiskReader` (`cache_rows = 0` disables caching; `io_threads = 0`
    /// executes reads synchronously inside `collect`).
    pub fn new(manifest: PleManifest, cache_rows: usize, io_threads: usize) -> Result<Self, String> {
        manifest.validate()?;
        let row_bytes = manifest.row_bytes;
        let manifest_arc = Arc::new(manifest);
        let shared = Arc::new(IoShared {
            manifest: Arc::clone(&manifest_arc),
            queue: Mutex::new((VecDeque::new(), false)),
            cv: Condvar::new(),
        });
        let mut workers = Vec::with_capacity(io_threads);
        for _ in 0..io_threads {
            let s = Arc::clone(&shared);
            workers.push(thread::spawn(move || run_io_worker(s)));
        }
        Ok(Self {
            manifest: manifest_arc,
            cache: Mutex::new(RowCache::new(cache_rows, row_bytes)),
            shared,
            workers,
        })
    }

    /// Borrow checkpoint-loaded `PLE` metadata (including `weight_scale_bf16_bits`).
    #[inline]
    pub fn manifest(&self) -> &PleManifest {
        &self.manifest
    }

    /// Begin fetching raw `F8_E4M3` rows for a batch of tokens (`[n_tokens]`) with oldest-first
    /// predecessors `prev_pairs` (`[n_tokens]`). Call right after token IDs are known to overlap
    /// SSD reads with `embed_bf16_chained_popcount_gather_core13` and layer `0`.
    pub fn issue(&self, tokens: &[i64], prev_pairs: &[[i64; 2]]) -> Result<PleReadTicket, String> {
        if tokens.len() != prev_pairs.len() {
            return Err("PleDiskReader::issue: tokens/prev_pairs len mismatch".into());
        }
        let n_tokens = tokens.len();
        let num_heads = self.manifest.ngram_heads_offsets.len();
        let row_bytes = self.manifest.row_bytes;

        let mut row_ids = vec![0u32; num_heads];
        let mut unique_map: HashMap<u32, usize> = HashMap::with_capacity(n_tokens * num_heads);
        let mut unique_row_ids: Vec<u32> = Vec::with_capacity(n_tokens * num_heads);
        let mut cell_to_unique: Vec<usize> = Vec::with_capacity(n_tokens * num_heads);

        for t in 0..n_tokens {
            self.manifest.ngram_rows(tokens[t], prev_pairs[t], &mut row_ids)?;
            for &r in &row_ids {
                let u = *unique_map.entry(r).or_insert_with(|| {
                    let idx = unique_row_ids.len();
                    unique_row_ids.push(r);
                    idx
                });
                cell_to_unique.push(u);
            }
        }

        let mut unique_bytes: Vec<Vec<u8>> = vec![Vec::new(); unique_row_ids.len()];
        let mut misses: Vec<MissReadItem> = Vec::new();
        {
            let cache = self
                .cache
                .lock()
                .map_err(|_| "PleDiskReader: cache mutex poisoned".to_string())?;
            let mut tmp = vec![0u8; row_bytes];
            for (u, &r) in unique_row_ids.iter().enumerate() {
                if cache.lookup_into(r, &mut tmp) {
                    unique_bytes[u] = tmp.clone();
                } else {
                    let (file_idx, byte_off) = self.manifest.resolve_row_offset(r)?;
                    misses.push(MissReadItem {
                        row_idx: r,
                        file_idx,
                        byte_off,
                        out_slot: u,
                    });
                }
            }
        }
        // Sort misses by (file_idx, byte_off) for sequential NVMe sweeps.
        misses.sort_unstable_by_key(|m| (m.file_idx, m.byte_off));

        let result_rx = Arc::new((Mutex::new(None), Condvar::new()));
        if !misses.is_empty() && !self.workers.is_empty() {
            let job_misses: Vec<MissReadItem> = misses
                .iter()
                .map(|m| MissReadItem {
                    row_idx: m.row_idx,
                    file_idx: m.file_idx,
                    byte_off: m.byte_off,
                    out_slot: m.out_slot,
                })
                .collect();
            let mut guard = self
                .shared
                .queue
                .lock()
                .map_err(|_| "PleDiskReader: queue mutex poisoned".to_string())?;
            guard.0.push_back(IoJob {
                misses: job_misses,
                row_bytes,
                result_tx: Arc::clone(&result_rx),
            });
            self.shared.cv.notify_one();
        } else if !misses.is_empty() {
            // Synchronous fallback when io_threads == 0.
            let fetched = self.read_misses_sync(&misses)?;
            if let Ok(mut slot) = result_rx.0.lock() {
                *slot = Some(Ok(fetched));
            }
        } else if let Ok(mut slot) = result_rx.0.lock() {
            *slot = Some(Ok(Vec::new()));
        }

        Ok(PleReadTicket {
            pending: PendingBatch {
                n_tokens,
                num_heads,
                row_bytes,
                cell_to_unique,
                unique_row_ids,
                unique_bytes,
                misses,
            },
            result_rx,
        })
    }

    fn read_misses_sync(&self, misses: &[MissReadItem]) -> Result<Vec<(u32, Vec<u8>)>, String> {
        let mut files: HashMap<usize, File> = HashMap::new();
        let mut out = Vec::with_capacity(misses.len());
        for m in misses {
        let file: &File = match files.get(&m.file_idx) {
            Some(f) => f,
            None => {
                let path = &self.manifest.shard_files[m.file_idx];
                let f = File::open(path)
                    .map_err(|e| format!("PleDiskReader: open {} failed: {e}", path.display()))?;
                &*files.entry(m.file_idx).or_insert(f)
            }
        };
            let mut buf = vec![0u8; self.manifest.row_bytes];
            read_exact_at(file, m.byte_off, &mut buf).map_err(|e| {
                format!(
                    "PleDiskReader: short/failed read row={} file={} off={}: {e}",
                    m.row_idx, m.file_idx, m.byte_off
                )
            })?;
            out.push((m.row_idx, buf));
        }
        Ok(out)
    }

    /// Wait for `ticket` to complete, populate `RowCache`, and scatter raw `F8_E4M3` bytes into
    /// `out_raw_u8` (`len == n_tokens * num_heads * row_bytes`).
    pub fn collect(&self, ticket: PleReadTicket, out_raw_u8: &mut [u8]) -> Result<(), String> {
        let expected_len = ticket
            .pending
            .n_tokens
            .checked_mul(ticket.pending.num_heads)
            .and_then(|v| v.checked_mul(ticket.pending.row_bytes))
            .ok_or_else(|| "PleDiskReader::collect: buffer size overflow".to_string())?;
        if out_raw_u8.len() != expected_len {
            return Err(format!(
                "PleDiskReader::collect: out_raw_u8 len ({}) != expected ({expected_len})",
                out_raw_u8.len()
            ));
        }
        let fetched = {
            let (lock, cv) = &*ticket.result_rx;
            let mut guard = lock
                .lock()
                .map_err(|_| "PleDiskReader: result mutex poisoned".to_string())?;
            while guard.is_none() {
                guard = cv
                    .wait(guard)
                    .map_err(|_| "PleDiskReader: condvar wait poisoned".to_string())?;
            }
            guard.take().unwrap()?
        };

        let mut unique_bytes = ticket.pending.unique_bytes;
        if !fetched.is_empty() {
            let mut cache = self
                .cache
                .lock()
                .map_err(|_| "PleDiskReader: cache mutex poisoned".to_string())?;
            for (miss, (row_idx, bytes)) in ticket.pending.misses.iter().zip(fetched.into_iter()) {
                debug_assert_eq!(miss.row_idx, row_idx);
                cache.insert(row_idx, &bytes);
                unique_bytes[miss.out_slot] = bytes;
            }
        }

        let row_bytes = ticket.pending.row_bytes;
        for (cell_idx, &u) in ticket.pending.cell_to_unique.iter().enumerate() {
            let dst_off = cell_idx * row_bytes;
            let src = &unique_bytes[u];
            if src.len() != row_bytes {
                return Err(format!(
                    "PleDiskReader::collect: missing row {}",
                    ticket.pending.unique_row_ids[u]
                ));
            }
            out_raw_u8[dst_off..dst_off + row_bytes].copy_from_slice(src);
        }
        Ok(())
    }
}

impl Drop for PleDiskReader {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.shared.queue.lock() {
            guard.1 = true;
            self.shared.cv.notify_all();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn temp_dir(label: &str) -> PathBuf {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let dir = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_qwen4impl/qwen4impl-3/ple_{}_{}_{}",
            label,
            std::process::id(),
            nanos
        ));
        std::fs::create_dir_all(&dir).expect("create temp dir");
        dir
    }

    #[test]
    fn ple_ngram_rows_eos_cut_and_multi_file_async_roundtrip() {
        let dir = temp_dir("multi");
        // Use small synthetic tables with real Qwen4 multipliers to verify EOS cut & numeric shard lookup.
        let rows_per_shard = 8u64;
        let row_bytes = 16usize;
        let f0 = dir.join("ple_a.bin");
        let f1 = dir.join("ple_b.bin");

        // Shard 0 lives in f0, shard 1 lives in f1, shard 2 lives in f0 (deliberately out of order!).
        let mut f0_data = vec![0u8; (rows_per_shard * 2) as usize * row_bytes];
        let mut f1_data = vec![0u8; rows_per_shard as usize * row_bytes];
        for r in 0u32..24 {
            let pat: Vec<u8> = (0..row_bytes).map(|j| ((r as usize * 13 + j * 5 + 1) & 0xFF) as u8).collect();
            match r / 8 {
                0 => {
                    let off = (r % 8) as usize * row_bytes;
                    f0_data[off..off + row_bytes].copy_from_slice(&pat);
                }
                1 => {
                    let off = (r % 8) as usize * row_bytes;
                    f1_data[off..off + row_bytes].copy_from_slice(&pat);
                }
                _ => {
                    let off = (8 + (r % 8) as usize) * row_bytes;
                    f0_data[off..off + row_bytes].copy_from_slice(&pat);
                }
            }
        }
        std::fs::File::create(&f0).unwrap().write_all(&f0_data).unwrap();
        std::fs::File::create(&f1).unwrap().write_all(&f1_data).unwrap();

        let manifest = PleManifest {
            layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            ngram_heads_offsets: vec![0, 5, 11, 17],
            ngram_heads_vocab_sizes: vec![5, 6, 6, 7],
            weight_scale_bf16_bits: 0x3951,
            eos_token_id: 248_044,
            row_bytes,
            rows_per_shard,
            shard_files: vec![f0.clone(), f1.clone()],
            shards: vec![
                PleShardLoc { file_idx: 0, byte_offset: 0, rows: rows_per_shard },
                PleShardLoc { file_idx: 1, byte_offset: 0, rows: rows_per_shard },
                PleShardLoc { file_idx: 0, byte_offset: rows_per_shard * row_bytes as u64, rows: rows_per_shard },
            ],
        };
        manifest.validate().expect("manifest valid");

        // EOS cut evaluated BEFORE store: prev1 == EOS masks out prev0 completely.
        let mut r_eos = [0u32; 4];
        let mut r_bos = [0u32; 4];
        let mut r_diff = [0u32; 4];
        manifest.ngram_rows(42, [7, 248_044], &mut r_eos).unwrap();
        manifest.ngram_rows(42, [999, 248_044], &mut r_bos).unwrap();
        manifest.ngram_rows(42, [-1, -1], &mut r_diff).unwrap();
        assert_eq!(r_eos, r_bos, "EOS in prev1 must cut prev0");
        assert_eq!(r_eos, r_diff, "BoS (-1) maps identically to EOS cut");

        // Test async issue/collect with duplicate tokens (batch dedup) + cache hit on second call.
        let reader = PleDiskReader::new(manifest.clone(), 16, 2).expect("reader");
        let tokens = [42i64, 42, 7];
        let prevs = [[10i64, 20], [10, 20], [-1, 42]];
        let ticket = reader.issue(&tokens, &prevs).expect("issue");
        let mut out = vec![0u8; tokens.len() * 4 * row_bytes];
        reader.collect(ticket, &mut out).expect("collect");

        for t in 0..tokens.len() {
            let mut expected_rows = [0u32; 4];
            manifest.ngram_rows(tokens[t], prevs[t], &mut expected_rows).unwrap();
            for (h, &r) in expected_rows.iter().enumerate() {
                let pat: Vec<u8> = (0..row_bytes).map(|j| ((r as usize * 13 + j * 5 + 1) & 0xFF) as u8).collect();
                let off = (t * 4 + h) * row_bytes;
                assert_eq!(&out[off..off + row_bytes], &pat[..]);
            }
        }

        // Second identical read succeeds purely from cache even after truncating f1.
        std::fs::File::create(&f1).unwrap().write_all(&[0u8; 2]).unwrap();
        let ticket2 = reader.issue(&tokens, &prevs).expect("issue cached");
        let mut out2 = vec![0u8; out.len()];
        reader.collect(ticket2, &mut out2).expect("collect cached");
        assert_eq!(out2, out);

        // Fresh uncached reader must propagate I/O error cleanly on truncated f1.
        let cold_reader = PleDiskReader::new(manifest, 0, 1).expect("cold reader");
        let mut miss_found = None;
        for tok in 0i64..64 {
            let mut rr = [0u32; 4];
            cold_reader.manifest().ngram_rows(tok, [-1, -1], &mut rr).unwrap();
            if rr.iter().any(|&r| r >= 8 && r < 16) {
                miss_found = Some(tok);
                break;
            }
        }
        let miss_tok = miss_found.expect("find token hitting shard 1");
        let bad_ticket = cold_reader.issue(&[miss_tok], &[[-1, -1]]).expect("issue bad");
        let mut bad_out = vec![0u8; 4 * row_bytes];
        assert!(cold_reader.collect(bad_ticket, &mut bad_out).is_err());

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn ple_real_geometry_shard_mapping() {
        let rows_per_shard = 2_500_012u64;
        let row_bytes = 160usize;
        let manifest = PleManifest {
            layer_multipliers: [23_703_573_157_769, 20_109_073_645_365, 8_052_911_324_071],
            ngram_heads_offsets: (0..16u64).map(|i| i * 20_000_003).collect(),
            ngram_heads_vocab_sizes: vec![20_000_003u64; 16],
            weight_scale_bf16_bits: 0x3951,
            eos_token_id: 248_044,
            row_bytes,
            rows_per_shard,
            shard_files: vec![PathBuf::from("ple.bin")],
            shards: (0..128u64)
                .map(|i| PleShardLoc {
                    file_idx: 0,
                    byte_offset: 2 + i * rows_per_shard * row_bytes as u64,
                    rows: rows_per_shard,
                })
                .collect(),
        };
        manifest.validate().expect("real geometry valid");
        assert_eq!(manifest.resolve_row_offset(0).unwrap(), (0, 2));
        assert_eq!(
            manifest.resolve_row_offset(2_500_011).unwrap(),
            (0, 2 + 2_500_011 * 160)
        );
        assert_eq!(
            manifest.resolve_row_offset(2_500_012).unwrap(),
            (0, 2 + 2_500_012 * 160)
        );
        assert_eq!(
            manifest.resolve_row_offset(320_001_445).unwrap(),
            (0, 2 + 320_001_445u64 * 160)
        );
        assert_eq!(QWEN4_PLE_LAYER_INDEX, 1);
    }
}
