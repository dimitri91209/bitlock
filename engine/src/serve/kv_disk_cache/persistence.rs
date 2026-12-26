// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Synchronous disk KV checkpoint restore, full save, delta append, and CoW prefix fork.
//!
//! Implements crash-safe multi-threaded restore with optional CRC32C verification,
//! atomic full and incremental delta commits, and copy-on-write slot forking.
//!
//! Used by: `crate::serve::kv_disk_cache::mod`, `crate::cli::serve`.
//! Calls: `crate::serve::kv_disk_cache::{disk_io, format, manager, prefix_policy}`.

use super::disk_io::{
    clone_file_prefix, crc_prefix_on_disk, encode_token_ids, pread_range_file, pwrite_all_file,
    write_images_bin,
};
use super::format::{
    crc32c, CkptImgSpan, CKPT_FLAG_UNCOMMITTED_FORK, CKPT_HEADER_SER_SIZE, CKPT_TOK_BYTES,
};
use super::manager::{DiskCkptManager, DiskCkptSlot, RestoreOutcome};
use super::prefix_policy::{CkptKvAccess, CkptStateAccess};
use std::fs;
use std::time::Instant;

impl DiskCkptManager {
    // ---- Restore ------------------------------------------------------------------------------

    /// Restores `slot` into `kv` and `state` using multi-threaded chunked reads.
    /// Verifies header CRC, model/RoPE/geometry compatibility, `state.bin` CRC, `tokens.bin` CRC,
    /// `kv_stream.bin` CRC, and (when `verify_restore` is enabled) re-gathered device KV CRC.
    pub fn restore(
        &self,
        slot: u64,
        kv: &dyn CkptKvAccess,
        state: &mut dyn CkptStateAccess,
    ) -> Result<RestoreOutcome, String> {
        let start = Instant::now();
        let Some(header) = self.read_state_header(slot) else {
            let msg = "no valid state.bin header".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        };
        if !header.matches_compatible(self.model_hash, self.rope_hash, &self.geometry) {
            let msg = "model/rope/geometry fingerprint mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if header.is_uncommitted_fork() {
            let msg = "slot is an uncommitted fork placeholder".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if header.state_size != state.size() as u64 {
            let msg = "state blob size does not match engine".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let slot_dir = self.slot_path(slot);
        let state_size = header.state_size as usize;
        let mut state_blob = vec![0u8; state_size];
        if state_size > 0 {
            pread_range_file(
                &slot_dir.join("state.bin"),
                CKPT_HEADER_SER_SIZE as u64,
                &mut state_blob,
            )
            .map_err(|_| {
                let msg = "state.bin short read".to_string();
                self.set_restore_error(msg.clone());
                msg
            })?;
        }
        if crc32c(&state_blob, 0) != header.state_crc32c {
            let msg = "state.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        state.read_from(&state_blob);
        if !state.ok() {
            let msg = "state blob upload failed".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let len = header.committed_len as usize;
        let tok_bytes = len.checked_mul(CKPT_TOK_BYTES).ok_or_else(|| {
            let msg = "token count overflow".to_string();
            self.set_restore_error(msg.clone());
            msg
        })?;
        let mut tok_buf = vec![0u8; tok_bytes];
        if tok_bytes > 0 {
            pread_range_file(&slot_dir.join("tokens.bin"), 0, &mut tok_buf).map_err(|_| {
                let msg = "tokens.bin short read".to_string();
                self.set_restore_error(msg.clone());
                msg
            })?;
        }
        if crc32c(&tok_buf, 0) != header.tok_crc32c {
            let msg = "tokens.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let threads = self.cfg.restore_threads.max(1);
        let mut file_kv_crc = 0u32;
        if !self.pread_scatter_chunks(
            kv,
            &slot_dir.join("kv_stream.bin"),
            0,
            len,
            &mut file_kv_crc,
            threads,
        ) {
            let msg = if kv.ok() {
                "kv_stream.bin read failed"
            } else {
                "scatter copy failed"
            }
            .to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if file_kv_crc != header.kv_crc32c {
            let msg = "kv_stream.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let verified = self.cfg.verify_restore && len > 0;
        if verified && !self.verify_gathered_crc(kv, 0, len, header.kv_crc32c) {
            let msg = if kv.ok() {
                "restored KV stream does not match committed CRC"
            } else {
                "verification gather copy failed"
            }
            .to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            if let Some(s) = idx.slots.iter_mut().find(|s| s.id == slot) {
                s.last_used = clock;
            }
        }
        self.set_restore_error("");
        Ok(RestoreOutcome {
            reused_tokens: len,
            next_tok: (header.next_tok >= 0).then_some(header.next_tok as u32),
            elapsed_us: start.elapsed().as_micros().min(u64::MAX as u128) as u64,
            verified,
        })
    }

    // ---- Synchronous save & delta append ------------------------------------------------------

    /// Performs a full save of `[0..ids.len())` into a new slot directory.
    /// Returns `None` if disabled, below `min_tokens`, or on I/O failure.
    pub fn save_full(
        &self,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids: &[u32],
        next_tok: Option<u32>,
        imgs: &[CkptImgSpan],
    ) -> Option<u64> {
        if !self.enabled() || ids.len() < self.cfg.min_tokens || ids.is_empty() {
            return None;
        }
        let id = {
            let mut idx = self.index.lock().ok()?;
            let id = idx.next_id;
            idx.next_id += 1;
            id
        };
        let slot_dir = self.alloc_slot_dir(id).ok()?;

        let tok_bytes = encode_token_ids(ids);
        pwrite_all_file(&slot_dir.join("tokens.bin"), 0, &tok_bytes).ok()?;
        let tok_crc = crc32c(&tok_bytes, 0);

        let mut kv_crc = 0u32;
        if !self.gather_write_chunks(kv, &slot_dir.join("kv_stream.bin"), 0, ids.len(), &mut kv_crc) {
            let _ = fs::remove_dir_all(&slot_dir);
            return None;
        }

        write_images_bin(&slot_dir.join("images.bin"), imgs).ok()?;

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            let _ = fs::remove_dir_all(&slot_dir);
            return None;
        }

        let mut header = self.make_header_base(ids.len(), next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.tok_crc32c = tok_crc;
        header.kv_crc32c = kv_crc;
        let finalized = Self::atomic_write_state(&slot_dir, &state_blob, &header).ok()?;

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            idx.slots.push(DiskCkptSlot {
                id,
                path: slot_dir,
                header: finalized,
                committed_ids: ids.to_vec(),
                committed_imgs: imgs.to_vec(),
                last_used: clock,
                header_ok: true,
            });
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
        Some(id)
    }

    /// Incrementally appends `[prev_len..new_len)` into `slot` and atomically commits `state.bin`.
    pub fn save_delta(
        &self,
        slot: u64,
        prev_len: usize,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids_new: &[u32],
        next_tok: Option<u32>,
    ) -> bool {
        if !self.enabled() || ids_new.is_empty() {
            return false;
        }
        let new_len = prev_len + ids_new.len();
        let base_hdr = {
            let in_idx = self.index.lock().ok().and_then(|idx| {
                idx.slots
                    .iter()
                    .find(|s| s.id == slot && s.header_ok && s.header.committed_len == prev_len as u64)
                    .map(|s| s.header.clone())
            });
            in_idx.or_else(|| {
                self.read_state_header(slot)
                    .filter(|h| h.committed_len == prev_len as u64)
            })
        };
        let Some(base) = base_hdr else {
            return false;
        };

        let slot_dir = self.slot_path(slot);
        let mut kv_crc = base.kv_crc32c;
        if !self.gather_write_chunks(kv, &slot_dir.join("kv_stream.bin"), prev_len, new_len, &mut kv_crc) {
            return false;
        }

        let tok_bytes = encode_token_ids(ids_new);
        if pwrite_all_file(
            &slot_dir.join("tokens.bin"),
            (prev_len * CKPT_TOK_BYTES) as u64,
            &tok_bytes,
        )
        .is_err()
        {
            return false;
        }
        let tok_crc = crc32c(&tok_bytes, base.tok_crc32c);

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            return false;
        }

        let mut header = self.make_header_base(new_len, next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.tok_crc32c = tok_crc;
        header.kv_crc32c = kv_crc;
        let Ok(finalized) = Self::atomic_write_state(&slot_dir, &state_blob, &header) else {
            return false;
        };

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            if let Some(s) = idx.slots.iter_mut().find(|s| s.id == slot) {
                s.committed_ids.resize(prev_len, 0);
                s.committed_ids.extend_from_slice(ids_new);
                s.header = finalized;
                s.header_ok = true;
                s.last_used = clock;
            }
        }
        true
    }

    /// Clones prefix `[0..prefix_len)` from `src_slot` into a new slot using `copy_file_range`
    /// on Linux (portable buffered copy fallback elsewhere).
    /// Commits a placeholder `state.bin` flagged `CKPT_FLAG_UNCOMMITTED_FORK` so a subsequent
    /// `save_delta(new_slot, prefix_len, ...)` extends and commits it atomically.
    pub fn fork_from(&self, src_slot: u64, prefix_len: usize) -> Option<u64> {
        if !self.enabled() || prefix_len == 0 {
            return None;
        }
        let src_ids = self.committed_ids_of(src_slot)?;
        if src_ids.len() < prefix_len {
            return None;
        }
        let rec_bytes = self.geometry.tok_record_bytes()?;
        let chunk_bytes = self.geometry.chunk_tokens() * rec_bytes;

        let id = {
            let mut idx = self.index.lock().ok()?;
            let id = idx.next_id;
            idx.next_id += 1;
            id
        };
        let src_dir = self.slot_path(src_slot);
        let dst_dir = self.alloc_slot_dir(id).ok()?;

        let kv_bytes = (prefix_len as u64).checked_mul(rec_bytes as u64)?;
        let tok_bytes = (prefix_len as u64).checked_mul(CKPT_TOK_BYTES as u64)?;
        if clone_file_prefix(
            &src_dir.join("kv_stream.bin"),
            &dst_dir.join("kv_stream.bin"),
            kv_bytes,
            chunk_bytes,
        )
        .is_err()
        {
            let _ = fs::remove_dir_all(&dst_dir);
            return None;
        }
        if clone_file_prefix(
            &src_dir.join("tokens.bin"),
            &dst_dir.join("tokens.bin"),
            tok_bytes,
            self.geometry.chunk_tokens() * CKPT_TOK_BYTES,
        )
        .is_err()
        {
            let _ = fs::remove_dir_all(&dst_dir);
            return None;
        }

        let (kv_crc, tok_crc) = crc_prefix_on_disk(&dst_dir, &self.geometry, prefix_len)?;
        let mut header = self.make_header_base(
            prefix_len,
            None,
            CKPT_FLAG_UNCOMMITTED_FORK,
            0x3F80_0000,
            0x4120_0000,
        );
        header.kv_crc32c = kv_crc;
        header.tok_crc32c = tok_crc;
        let finalized = Self::atomic_write_state(&dst_dir, &[], &header).ok()?;

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            idx.slots.push(DiskCkptSlot {
                id,
                path: dst_dir,
                header: finalized,
                committed_ids: src_ids[..prefix_len].to_vec(),
                committed_imgs: Vec::new(),
                last_used: clock,
                header_ok: true,
            });
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
        Some(id)
    }

}
