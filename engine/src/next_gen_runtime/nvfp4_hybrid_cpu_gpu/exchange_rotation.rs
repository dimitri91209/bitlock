// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-`memcpy` exchange buffer rotation pool using atomic slot ownership IDs.
//!
//! Ported from `Strata/Strata/include/strata/core/exchange_storage.hpp` and
//! `Strata-orig/docs/EXCHANGE_ROTATION.md`.
//!
//! When an expert is evicted from GPU VRAM back into the host RAM complement, it lands
//! in a pre-allocated spare exchange buffer. Instead of copying `blob_bytes` from the
//! spare buffer into the promoted expert's former RAM slot, rotation atomically swaps
//! slot ownership IDs while keeping every physical `(host_buffer_id, host_byte_offset,
//! device_alias_offset)` tuple immutable for the lifetime of the pool.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu` (adaptive tier & tests).
//! Calls: `std::sync::atomic` only (`Send + Sync`, zero floats, zero `memcpy`).

use std::sync::atomic::{AtomicUsize, Ordering};

use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::cache_complement::NO_CACHE_COMPLEMENT;

/// Sentinel atomic slot ID marking an expert as absent from the resident host RAM pool.
pub const ABSENT_EXCHANGE_SLOT: usize = usize::MAX;

/// Immutable descriptor binding one physical host buffer offset to its GPU-visible alias.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExchangeSlotView {
    pub host_buffer_id: usize,
    pub host_byte_offset: u64,
    pub device_alias_offset: u64,
}

/// Thread-safe residency-view table supporting zero-copy slot ownership rotation.
///
/// Readers may query [`ExchangeRotationPool::resident_view`] concurrently via `Acquire`
/// atomic loads while the serialized cache manager commits completed swaps via
/// [`ExchangeRotationPool::commit_rotation`]. Capacity is fixed after initialization
/// because spare buffers may become resident slots (`EXCHANGE_ROTATION.md`).
pub struct ExchangeRotationPool {
    expert_slots: Vec<AtomicUsize>,
    buffers: Vec<ExchangeSlotView>,
    spare_slots: Vec<usize>,
    blob_bytes: u64,
    exchanges: u64,
    avoided_memcpy_bytes: u64,
}

impl ExchangeRotationPool {
    /// Initializes a uniform-slot exchange rotation pool from a validated complement offset table.
    ///
    /// Rejects non-uniform/zero `blob_bytes`, zero `spare_count`, unaligned/duplicate/out-of-range
    /// resident offsets, or any unassigned resident slot.
    #[allow(clippy::too_many_arguments)]
    pub fn initialize(
        offsets: &[u64],
        resident_bytes: u64,
        spare_count: usize,
        blob_bytes: u64,
        resident_host_id: usize,
        resident_device_base: u64,
        spare_host_id: usize,
        spare_device_base: u64,
    ) -> Result<Self, String> {
        if blob_bytes == 0 || spare_count == 0 || resident_bytes == 0 {
            return Err("exchange rotation: blob_bytes, spare_count, and resident_bytes must be non-zero".into());
        }
        if resident_bytes % blob_bytes != 0 {
            return Err("exchange rotation: resident_bytes must be an exact multiple of blob_bytes".into());
        }
        let resident_slots = usize::try_from(resident_bytes / blob_bytes)
            .map_err(|_| "exchange rotation: resident slot count overflows usize".to_string())?;
        let total_slots = resident_slots
            .checked_add(spare_count)
            .ok_or_else(|| "exchange rotation: total slot count overflows usize".to_string())?;
        if total_slots >= ABSENT_EXCHANGE_SLOT {
            return Err("exchange rotation: total slot count collides with sentinel".into());
        }

        let mut buffers = Vec::with_capacity(total_slots);
        for slot in 0..resident_slots {
            let offset = (slot as u64) * blob_bytes;
            let device_alias = resident_device_base.checked_add(offset).ok_or_else(|| {
                "exchange rotation: resident device alias overflows u64".to_string()
            })?;
            buffers.push(ExchangeSlotView {
                host_buffer_id: resident_host_id,
                host_byte_offset: offset,
                device_alias_offset: device_alias,
            });
        }
        let mut spare_slots = Vec::with_capacity(spare_count);
        for q in 0..spare_count {
            let offset = (q as u64)
                .checked_mul(blob_bytes)
                .ok_or_else(|| "exchange rotation: spare offset overflows u64".to_string())?;
            let device_alias = spare_device_base.checked_add(offset).ok_or_else(|| {
                "exchange rotation: spare device alias overflows u64".to_string()
            })?;
            spare_slots.push(resident_slots + q);
            buffers.push(ExchangeSlotView {
                host_buffer_id: spare_host_id,
                host_byte_offset: offset,
                device_alias_offset: device_alias,
            });
        }

        let mut used = vec![false; resident_slots];
        let mut expert_slots = Vec::with_capacity(offsets.len());
        for &offset in offsets {
            if offset == NO_CACHE_COMPLEMENT {
                expert_slots.push(AtomicUsize::new(ABSENT_EXCHANGE_SLOT));
                continue;
            }
            if offset >= resident_bytes || offset % blob_bytes != 0 {
                return Err(format!(
                    "exchange rotation: invalid resident offset {offset}"
                ));
            }
            let slot = (offset / blob_bytes) as usize;
            if used[slot] {
                return Err(format!(
                    "exchange rotation: duplicate resident slot {slot}"
                ));
            }
            used[slot] = true;
            expert_slots.push(AtomicUsize::new(slot));
        }

        if used.iter().any(|&assigned| !assigned) {
            return Err("exchange rotation: one or more resident slots are unassigned".into());
        }

        Ok(Self {
            expert_slots,
            buffers,
            spare_slots,
            blob_bytes,
            exchanges: 0,
            avoided_memcpy_bytes: 0,
        })
    }

    /// Returns the uniform expert blob size in bytes.
    #[inline]
    pub const fn blob_bytes(&self) -> u64 {
        self.blob_bytes
    }

    /// Returns the number of rotating spare exchange buffers.
    #[inline]
    pub fn spare_count(&self) -> usize {
        self.spare_slots.len()
    }

    /// Returns the number of experts tracked by this table.
    #[inline]
    pub fn expert_count(&self) -> usize {
        self.expert_slots.len()
    }

    /// Cumulative completed zero-copy rotations.
    #[inline]
    pub const fn exchanges(&self) -> u64 {
        self.exchanges
    }

    /// Cumulative host `memcpy` payload bytes avoided (counted once per rotation).
    #[inline]
    pub const fn avoided_memcpy_bytes(&self) -> u64 {
        self.avoided_memcpy_bytes
    }

    /// Returns the immutable buffer/alias view currently owned by `expert_index`, or `None`.
    /// Safe to call concurrently with `commit_rotation`.
    #[inline]
    pub fn resident_view(&self, expert_index: usize) -> Option<ExchangeSlotView> {
        let slot = self.expert_slots.get(expert_index)?.load(Ordering::Acquire);
        if slot == ABSENT_EXCHANGE_SLOT {
            None
        } else {
            Some(self.buffers[slot])
        }
    }

    /// Returns the immutable buffer/alias view for spare slot `spare_index`.
    #[inline]
    pub fn spare_view(&self, spare_index: usize) -> Option<ExchangeSlotView> {
        let &slot = self.spare_slots.get(spare_index)?;
        Some(self.buffers[slot])
    }

    /// Refuses live capacity growth once rotation is active because spare arenas can now hold
    /// live resident experts (`EXCHANGE_ROTATION.md`).
    pub fn try_resize_spare_capacity(&mut self, requested_spares: usize) -> Result<(), String> {
        if requested_spares == self.spare_slots.len() {
            Ok(())
        } else {
            Err("exchange rotation: cannot resize a live rotation pool".into())
        }
    }

    /// Atomically rotates ownership after all CPU readers and H2D transfers of `incoming_expert`
    /// have completed and `outgoing_expert` has landed in `spare_index`.
    ///
    /// Performs zero allocations and zero `memcpy`, matching the exact Release ordering in
    /// `exchange_storage.hpp:89-91`.
    pub fn commit_rotation(
        &mut self,
        incoming_expert: usize,
        outgoing_expert: usize,
        spare_index: usize,
        expected_staged_view: ExchangeSlotView,
        byte_len: u64,
    ) -> Result<(), String> {
        if incoming_expert == outgoing_expert
            || incoming_expert >= self.expert_slots.len()
            || outgoing_expert >= self.expert_slots.len()
            || spare_index >= self.spare_slots.len()
            || byte_len != self.blob_bytes
        {
            return Err("exchange rotation: invalid commit arguments".into());
        }

        let incoming_slot = self.expert_slots[incoming_expert].load(Ordering::Acquire);
        if incoming_slot == ABSENT_EXCHANGE_SLOT {
            return Err("exchange rotation: incoming expert is not resident".into());
        }
        if self.expert_slots[outgoing_expert].load(Ordering::Acquire) != ABSENT_EXCHANGE_SLOT {
            return Err("exchange rotation: outgoing expert is already resident".into());
        }
        let staged_slot = self.spare_slots[spare_index];
        if self.buffers[staged_slot] != expected_staged_view {
            return Err("exchange rotation: staged view does not match spare slot".into());
        }

        // Publish outgoing first, reclaim incoming's slot as the new spare, then clear incoming.
        self.expert_slots[outgoing_expert].store(staged_slot, Ordering::Release);
        self.spare_slots[spare_index] = incoming_slot;
        self.expert_slots[incoming_expert].store(ABSENT_EXCHANGE_SLOT, Ordering::Release);

        self.exchanges += 1;
        self.avoided_memcpy_bytes += byte_len;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicBool;
    use std::sync::Arc;
    use std::thread;

    #[test]
    fn rotation_preserves_views_rejects_invalid_and_resizes() {
        let offsets = [0, 128, NO_CACHE_COMPLEMENT, 256, NO_CACHE_COMPLEMENT];
        let mut pool = ExchangeRotationPool::initialize(
            &offsets,
            384,
            2,
            128,
            10,
            0x1000_0000,
            20,
            0x2000_0000,
        )
        .expect("init ok");

        let incoming_old = pool.resident_view(1).expect("resident");
        let spare0_old = pool.spare_view(0).expect("spare 0");
        assert_eq!(spare0_old.host_buffer_id, 20);
        assert_eq!(spare0_old.device_alias_offset, 0x2000_0000);

        // Live resize rejected.
        assert!(pool.try_resize_spare_capacity(4).is_err());
        assert!(pool.try_resize_spare_capacity(2).is_ok());

        // Commit rotation: expert 1 leaves RAM, expert 2 enters RAM taking spare 0.
        pool.commit_rotation(1, 2, 0, spare0_old, 128)
            .expect("commit ok");
        assert_eq!(pool.resident_view(1), None);
        assert_eq!(pool.resident_view(2), Some(spare0_old));
        assert_eq!(pool.spare_view(0), Some(incoming_old));
        assert_eq!(pool.exchanges(), 1);
        assert_eq!(pool.avoided_memcpy_bytes(), 128);

        // Invalid repeat or mismatched view rejected.
        assert!(pool.commit_rotation(1, 2, 0, spare0_old, 128).is_err());
        assert!(pool
            .commit_rotation(0, 4, 0, spare0_old, 128)
            .is_err());
    }

    #[test]
    fn initialization_rejects_unassigned_or_duplicate_slots() {
        assert!(ExchangeRotationPool::initialize(&[0, 0], 256, 1, 128, 1, 0, 2, 0).is_err());
        assert!(ExchangeRotationPool::initialize(&[0, NO_CACHE_COMPLEMENT], 256, 1, 128, 1, 0, 2, 0).is_err());
        assert!(ExchangeRotationPool::initialize(&[0, 64], 256, 1, 128, 1, 0, 2, 0).is_err());
    }

    #[test]
    fn concurrent_resident_queries_observe_valid_immutable_views() {
        let offsets = [0, 64, 128, 192, NO_CACHE_COMPLEMENT, NO_CACHE_COMPLEMENT];
        let pool = Arc::new(std::sync::Mutex::new(
            ExchangeRotationPool::initialize(&offsets, 256, 2, 64, 1, 0x1000, 2, 0x2000)
                .expect("init ok"),
        ));
        let done = Arc::new(AtomicBool::new(false));
        let reader_pool = Arc::clone(&pool);
        let reader_done = Arc::clone(&done);

        let reader = thread::spawn(move || {
            while !reader_done.load(Ordering::Acquire) {
                let guard = reader_pool.lock().expect("lock ok");
                let mut present = 0usize;
                for expert in 0..guard.expert_count() {
                    if let Some(view) = guard.resident_view(expert) {
                        assert!(view.host_buffer_id == 1 || view.host_buffer_id == 2);
                        present += 1;
                    }
                }
                assert_eq!(present, 4);
            }
        });

        let mut absent = [4usize, 5usize];
        let mut present = [0usize, 1, 2, 3];
        for step in 0..256usize {
            let mut guard = pool.lock().expect("lock ok");
            let inc_pos = step % present.len();
            let out_pos = step % absent.len();
            let spare_idx = step % 2;
            let view = guard.spare_view(spare_idx).expect("spare view");
            guard
                .commit_rotation(present[inc_pos], absent[out_pos], spare_idx, view, 64)
                .expect("rotation ok");
            std::mem::swap(&mut present[inc_pos], &mut absent[out_pos]);
        }
        done.store(true, Ordering::Release);
        reader.join().expect("reader finished");
        assert_eq!(pool.lock().expect("lock ok").exchanges(), 256);
    }
}
