// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Asynchronous background KV persistence worker and in-place conversation slot updates.
//!
//! Snapshots only the changed KV/token tail synchronously on the caller thread, then
//! drains durable disk writes off-thread while preserving crash-safe `state.bin` ordering.
//!
//! Used by: `crate::serve::kv_disk_cache::mod`, `crate::cli::serve`.
//! Calls: `crate::serve::kv_disk_cache::{disk_io, format, manager, prefix_policy}`.

use super::disk_io::{crc_prefix_on_disk, encode_token_ids, write_images_bin};
use super::format::{
    ckpt_img_prefix_matches, crc32c, BitlockKvCkptHeader, CkptImgSpan, KvGeometry, CKPT_TOK_BYTES,
};
use super::manager::{DiskCkptConfig, DiskCkptManager, DiskCkptSlot, SaveJob, SlotIndex};
use super::prefix_policy::{
    first_user_msg_span, same_chat_tokens, CkptKvAccess, CkptStateAccess,
};
use crate::common::positioned_io::write_all_at;
use std::fs::{self, OpenOptions};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex};
use std::thread;

impl DiskCkptManager {
    // ---- In-place async persistence -----------------------------------------------------------

    /// Snapshots only the changed tail `[common..ids.len())` synchronously on the caller thread
    /// and commits it durably off-thread, **always overwriting the active conversation's slot
    /// in place** (never creating duplicate slots for the same chat).
    ///
    /// Returns the slot ID owning this conversation (or `cur_slot` if skipped / below `min_tokens`).
    pub fn schedule_persist(
        &self,
        cur_slot: Option<u64>,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids: &[u32],
        next_tok: Option<u32>,
        imgs: &[CkptImgSpan],
    ) -> Option<u64> {
        if !self.enabled() || ids.is_empty() || ids.len() < self.cfg.min_tokens {
            return cur_slot;
        }
        // Drain any in-flight write before inspecting on-disk prefix CRCs or slot lengths.
        if !self.idle() {
            self.flush();
        }

        let new_len = ids.len();
        let is_chat = first_user_msg_span(ids, &self.markers).is_some();
        let mut target_slot: Option<u64> = None;

        if let Ok(mut idx) = self.index.lock() {
            if is_chat {
                let mut best_common = 0usize;
                let mut dup_ids = Vec::new();
                for s in &idx.slots {
                    if !same_chat_tokens(&s.committed_ids, ids, &self.markers) {
                        continue;
                    }
                    let common = s
                        .committed_ids
                        .iter()
                        .zip(ids.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    let is_better = match target_slot {
                        None => true,
                        Some(_) => common > best_common || (common == best_common && Some(s.id) == cur_slot),
                    };
                    if is_better {
                        if let Some(prev) = target_slot {
                            dup_ids.push(prev);
                        }
                        target_slot = Some(s.id);
                        best_common = common;
                    } else {
                        dup_ids.push(s.id);
                    }
                }
                for dup in dup_ids {
                    if let Some(pos) = idx.slots.iter().position(|s| s.id == dup) {
                        let removed = idx.slots.remove(pos);
                        let _ = fs::remove_dir_all(&removed.path);
                    }
                }
            } else if let Some(cs) = cur_slot {
                if idx
                    .slots
                    .iter()
                    .any(|s| s.id == cs && first_user_msg_span(&s.committed_ids, &self.markers).is_none())
                {
                    target_slot = Some(cs);
                }
            }
        }

        let (slot, prev_len, mut kv_crc, mut tok_crc) = if let Some(existing_id) = target_slot {
            let committed = self.committed_ids_of(existing_id).unwrap_or_default();
            let committed_imgs = self.committed_imgs_of(existing_id);
            let mut common = committed
                .iter()
                .zip(ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            while common > 0 && !ckpt_img_prefix_matches(&committed_imgs, imgs, common) {
                let mut next_common = 0usize;
                for sp in committed_imgs.iter().chain(imgs.iter()) {
                    if sp.cell >= 0 && (sp.cell as usize) < common {
                        next_common = next_common.max(sp.cell as usize);
                    }
                }
                if next_common == common {
                    common = 0;
                } else {
                    common = next_common;
                }
            }

            if let Some(hdr) = self.read_state_header(existing_id) {
                if common == committed.len()
                    && committed.len() <= new_len
                    && hdr.committed_len == committed.len() as u64
                {
                    (existing_id, committed.len(), hdr.kv_crc32c, hdr.tok_crc32c)
                } else if common > 0 {
                    if let Some((kc, tc)) =
                        crc_prefix_on_disk(&self.slot_path(existing_id), &self.geometry, common)
                    {
                        (existing_id, common, kc, tc)
                    } else {
                        (existing_id, 0, 0, 0)
                    }
                } else {
                    (existing_id, 0, 0, 0)
                }
            } else {
                (existing_id, 0, 0, 0)
            }
        } else {
            let id = {
                let mut idx = self.index.lock().ok()?;
                let id = idx.next_id;
                idx.next_id += 1;
                id
            };
            let path = self.alloc_slot_dir(id).ok()?;
            if let Ok(mut idx) = self.index.lock() {
                idx.clock += 1;
                let clock = idx.clock;
                idx.slots.push(DiskCkptSlot {
                    id,
                    path,
                    header: BitlockKvCkptHeader::default(),
                    committed_ids: ids.to_vec(),
                    committed_imgs: imgs.to_vec(),
                    last_used: clock,
                    header_ok: false,
                });
            }
            (id, 0, 0, 0)
        };

        let mut kv_delta = Vec::new();
        if prev_len < new_len
            && !Self::gather_records(&self.geometry, kv, prev_len, new_len, &mut kv_delta)
        {
            return cur_slot;
        }
        let ids_delta = ids[prev_len..new_len].to_vec();
        let tok_delta = encode_token_ids(&ids_delta);
        kv_crc = crc32c(&kv_delta, kv_crc);
        tok_crc = crc32c(&tok_delta, tok_crc);

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            return cur_slot;
        }

        let mut header = self.make_header_base(new_len, next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.kv_crc32c = kv_crc;
        header.tok_crc32c = tok_crc;
        header.state_size = state_blob.len() as u64;

        let job = SaveJob {
            slot,
            prev_len,
            ids_delta,
            imgs: imgs.to_vec(),
            kv_delta,
            state_blob,
            header,
        };

        let has_worker = self.worker_handle.lock().ok().is_some_and(|h| h.is_some());
        if has_worker {
            if let Ok(mut ws) = self.worker_inner.state.lock() {
                if !ws.stop {
                    ws.queue.push_back(job);
                    self.worker_inner.idle.store(false, Ordering::Release);
                    self.worker_inner.cv.notify_one();
                    return Some(slot);
                }
            }
        }
        Self::execute_job(
            &self.cfg,
            &self.geometry,
            &self.index,
            job,
        );
        Some(slot)
    }

    fn execute_job(
        cfg: &DiskCkptConfig,
        geometry: &KvGeometry,
        index: &Arc<Mutex<SlotIndex>>,
        job: SaveJob,
    ) {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return;
        };
        let slot_dir = cfg.dir.join(format!("slot_{}", job.slot));
        if fs::create_dir_all(&slot_dir).is_err() {
            return;
        }
        let total_len = job.prev_len + job.ids_delta.len();
        let mut ok = true;

        let kv_path = slot_dir.join("kv_stream.bin");
        if let Ok(kv_file) = OpenOptions::new().write(true).create(true).open(&kv_path) {
            if !job.kv_delta.is_empty()
                && write_all_at(&kv_file, (job.prev_len * rec_bytes) as u64, &job.kv_delta).is_err()
            {
                ok = false;
            }
            if kv_file.set_len((total_len * rec_bytes) as u64).is_err() {
                ok = false;
            }
            if kv_file.sync_all().is_err() {
                ok = false;
            }
        } else {
            ok = false;
        }

        let tok_path = slot_dir.join("tokens.bin");
        if let Ok(tok_file) = OpenOptions::new().write(true).create(true).open(&tok_path) {
            if !job.ids_delta.is_empty() {
                let tok_bytes = encode_token_ids(&job.ids_delta);
                if write_all_at(
                    &tok_file,
                    (job.prev_len * CKPT_TOK_BYTES) as u64,
                    &tok_bytes,
                )
                .is_err()
                {
                    ok = false;
                }
            }
            if tok_file.set_len((total_len * CKPT_TOK_BYTES) as u64).is_err() {
                ok = false;
            }
            if tok_file.sync_all().is_err() {
                ok = false;
            }
        } else {
            ok = false;
        }

        if write_images_bin(&slot_dir.join("images.bin"), &job.imgs).is_err() {
            ok = false;
        }

        if ok {
            if let Ok(finalized) = Self::atomic_write_state(&slot_dir, &job.state_blob, &job.header) {
                if let Ok(mut idx) = index.lock() {
                    idx.clock += 1;
                    let clock = idx.clock;
                    if let Some(s) = idx.slots.iter_mut().find(|s| s.id == job.slot) {
                        s.header = finalized;
                        s.header_ok = true;
                        s.last_used = clock;
                        s.committed_imgs = job.imgs;
                        if job.prev_len == 0 {
                            s.committed_ids = job.ids_delta;
                        } else {
                            s.committed_ids.resize(job.prev_len, 0);
                            s.committed_ids.extend_from_slice(&job.ids_delta);
                        }
                    }
                    Self::evict_locked(&mut idx, cfg.max_slots);
                }
            }
        }
    }

    // ---- Background worker lifecycle ----------------------------------------------------------

    pub fn start_worker(&self) {
        if !self.enabled() {
            return;
        }
        let Ok(mut handle_guard) = self.worker_handle.lock() else {
            return;
        };
        if handle_guard.is_some() {
            return;
        }
        if let Ok(mut ws) = self.worker_inner.state.lock() {
            ws.stop = false;
        }
        let inner = Arc::clone(&self.worker_inner);
        let cfg = self.cfg.clone();
        let geometry = self.geometry;
        let index = Arc::clone(&self.index);
        let handle = thread::spawn(move || loop {
            let job = {
                let mut ws = match inner.state.lock() {
                    Ok(g) => g,
                    Err(_) => break,
                };
                while !ws.stop && ws.queue.is_empty() {
                    ws = match inner.cv.wait(ws) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                if let Some(next) = ws.queue.pop_front() {
                    next
                } else {
                    break;
                }
            };
            Self::execute_job(&cfg, &geometry, &index, job);
            if let Ok(ws) = inner.state.lock() {
                if ws.queue.is_empty() {
                    inner.idle.store(true, Ordering::Release);
                    inner.cv.notify_all();
                }
            }
        });
        *handle_guard = Some(handle);
    }

    /// Blocks until all queued background writes finish durably.
    pub fn flush(&self) {
        let Ok(mut ws) = self.worker_inner.state.lock() else {
            return;
        };
        while !ws.queue.is_empty() || !self.worker_inner.idle.load(Ordering::Acquire) {
            ws = match self.worker_inner.cv.wait(ws) {
                Ok(g) => g,
                Err(_) => break,
            };
        }
    }

    /// Drains pending jobs and joins the background persistence thread cleanly.
    pub fn stop_worker(&self) {
        let handle = {
            let Ok(mut h) = self.worker_handle.lock() else {
                return;
            };
            h.take()
        };
        let Some(handle) = handle else {
            return;
        };
        if let Ok(mut ws) = self.worker_inner.state.lock() {
            ws.stop = true;
        }
        self.worker_inner.cv.notify_all();
        let _ = handle.join();
    }

    /// Lock-free check: `true` when no jobs are queued or in flight.
    pub fn idle(&self) -> bool {
        self.worker_inner.idle.load(Ordering::Acquire)
    }

    pub fn pending_jobs(&self) -> usize {
        self.worker_inner
            .state
            .lock()
            .map_or(0, |ws| ws.queue.len())
    }
}

impl Drop for DiskCkptManager {
    fn drop(&mut self) {
        self.stop_worker();
    }
}
