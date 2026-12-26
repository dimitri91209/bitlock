// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic 4-slot fence-guarded host-to-device and device-to-host bounce ring.
//!
//! Ported from `Strata/Strata/include/strata/core/pinned_ring.hpp`.
//!
//! Why this exists: asynchronous DMA uploads from pageable caller memory can be staged
//! out-of-order by drivers, causing stale reads when the caller reuses the source buffer.
//! `BounceRing` cycles through 4 pinned bounce slots, each guarded by a fence token so a
//! slot is never overwritten until its prior DMA transfer has completed. When pinned
//! allocation fails (or `force_pageable` is enabled), transfers fall back cleanly to
//! synchronous direct copies so caller buffers are still safe to reuse on return.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu` (hybrid uploads & tests).
//! Calls: caller-supplied [`BounceStagingBackend`] trait only (`std`, zero floats).

/// Fixed number of rotating bounce slots, matching `PinnedRing::kSlots`.
pub const BOUNCE_RING_SLOTS: usize = 4;

/// Minimum capacity allocated when growing a bounce slot (`64 KiB`).
pub const BOUNCE_RING_MIN_SLOT_CAPACITY: usize = 64 * 1024;

/// Hardware- and OS-agnostic staging backend consumed by [`BounceRing`].
///
/// Handles are opaque `usize` tokens owned by the backend (for example, indices into a
/// Vulkan host-visible coherent buffer pool or a mock memory array in unit tests).
pub trait BounceStagingBackend {
    /// Allocates a DMA-ready host staging buffer of at least `capacity` bytes.
    fn alloc_pinned(&mut self, capacity: usize) -> Result<usize, String>;

    /// Releases a previously allocated staging buffer handle.
    fn free_pinned(&mut self, handle: usize);

    /// Copies `data` into the staging buffer `handle` starting at byte `offset`.
    fn write_pinned(&mut self, handle: usize, offset: usize, data: &[u8]) -> Result<(), String>;

    /// Copies `out.len()` bytes from staging buffer `handle` at `offset` into `out`.
    fn read_pinned(&mut self, handle: usize, offset: usize, out: &mut [u8]) -> Result<(), String>;

    /// Queues an asynchronous host-to-device copy of `length` bytes from `src_handle` to
    /// `dst_offset`, returning a completion fence token.
    fn submit_h2d(
        &mut self,
        dst_offset: u64,
        src_handle: usize,
        length: usize,
    ) -> Result<u64, String>;

    /// Submits a device-to-host copy of `out_len` bytes into `dst_handle` and waits until
    /// all bytes have landed in `dst_handle`.
    fn submit_d2h_sync(
        &mut self,
        dst_handle: usize,
        src_offset: u64,
        length: usize,
    ) -> Result<(), String>;

    /// Blocks until the DMA transfer identified by `fence` has completed.
    fn wait_fence(&mut self, fence: u64) -> Result<(), String>;

    /// Fallback synchronous H2D copy directly from caller memory when pinning is unavailable.
    fn submit_direct_h2d_sync(&mut self, dst_offset: u64, data: &[u8]) -> Result<(), String>;

    /// Fallback synchronous D2H copy directly into caller memory when pinning is unavailable.
    fn submit_direct_d2h_sync(&mut self, src_offset: u64, out: &mut [u8]) -> Result<(), String>;
}

/// Pure-integer operational counters tracked by [`BounceRing`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BounceRingStats {
    pub staged_uploads: u64,
    pub direct_uploads: u64,
    pub staged_downloads: u64,
    pub direct_downloads: u64,
    pub fence_waits: u64,
    pub slot_reallocations: u64,
}

#[derive(Clone, Copy, Debug, Default)]
struct BounceSlot {
    handle: Option<usize>,
    capacity: usize,
    pending_fence: Option<u64>,
}

/// Rotating 4-slot fence-guarded staging ring for host-to-device and device-to-host copies.
///
/// The caller must submit or cancel any slot returned by [`BounceRing::acquire_slot`]
/// before calling `acquire_slot` again.
pub struct BounceRing {
    slots: [BounceSlot; BOUNCE_RING_SLOTS],
    next_index: usize,
    acquired_index: Option<usize>,
    force_pageable: bool,
    stats: BounceRingStats,
}

impl Default for BounceRing {
    fn default() -> Self {
        Self::new(false)
    }
}

impl BounceRing {
    /// Creates an empty 4-slot bounce ring.
    ///
    /// When `force_pageable` is `true`, all transfers bypass pinned staging slots and use
    /// synchronous direct copies (matching `STRATA_TEST_PAGEABLE=1`).
    pub const fn new(force_pageable: bool) -> Self {
        Self {
            slots: [BounceSlot {
                handle: None,
                capacity: 0,
                pending_fence: None,
            }; BOUNCE_RING_SLOTS],
            next_index: 0,
            acquired_index: None,
            force_pageable,
            stats: BounceRingStats {
                staged_uploads: 0,
                direct_uploads: 0,
                staged_downloads: 0,
                direct_downloads: 0,
                fence_waits: 0,
                slot_reallocations: 0,
            },
        }
    }

    /// Returns cumulative ring activity counters.
    #[inline]
    pub const fn stats(&self) -> BounceRingStats {
        self.stats
    }

    /// Returns `true` when an acquired slot is currently checked out and awaiting submission.
    #[inline]
    pub const fn has_acquired_slot(&self) -> bool {
        self.acquired_index.is_some()
    }

    /// Acquires the next pinned bounce slot capable of holding `byte_len` bytes.
    ///
    /// Waits for that slot's prior pending fence before reusing or resizing its backing
    /// buffer. Returns `Ok(None)` when `byte_len == 0`, `force_pageable` is set, or the
    /// backend cannot allocate pinned memory (caller should use direct synchronous copy).
    pub fn acquire_slot(
        &mut self,
        backend: &mut dyn BounceStagingBackend,
        byte_len: usize,
    ) -> Result<Option<usize>, String> {
        if self.acquired_index.is_some() {
            return Err("BounceRing::acquire_slot called while a slot is still acquired".into());
        }
        if byte_len == 0 || self.force_pageable {
            return Ok(None);
        }

        let slot_index = self.next_index;
        self.next_index = (self.next_index + 1) % BOUNCE_RING_SLOTS;

        if let Some(fence) = self.slots[slot_index].pending_fence.take() {
            self.stats.fence_waits += 1;
            backend.wait_fence(fence)?;
        }

        if self.slots[slot_index].capacity < byte_len {
            if let Some(old_handle) = self.slots[slot_index].handle.take() {
                backend.free_pinned(old_handle);
                self.slots[slot_index].capacity = 0;
            }
            let alloc_cap = byte_len.max(BOUNCE_RING_MIN_SLOT_CAPACITY);
            match backend.alloc_pinned(alloc_cap) {
                Ok(new_handle) => {
                    self.slots[slot_index].handle = Some(new_handle);
                    self.slots[slot_index].capacity = alloc_cap;
                    self.stats.slot_reallocations += 1;
                }
                Err(_) => {
                    return Ok(None);
                }
            }
        }

        let handle = self.slots[slot_index]
            .handle
            .expect("allocated bounce slot must hold a valid handle");
        self.acquired_index = Some(slot_index);
        Ok(Some(handle))
    }

    /// Submits the currently acquired slot as an asynchronous H2D DMA copy and guards the
    /// slot with the returned fence token.
    pub fn submit_acquired_h2d(
        &mut self,
        backend: &mut dyn BounceStagingBackend,
        dst_offset: u64,
        length: usize,
    ) -> Result<(), String> {
        let slot_index = self
            .acquired_index
            .take()
            .ok_or_else(|| "BounceRing::submit_acquired_h2d with no acquired slot".to_string())?;
        if length > self.slots[slot_index].capacity {
            return Err(format!(
                "BounceRing::submit_acquired_h2d length {} exceeds slot capacity {}",
                length, self.slots[slot_index].capacity
            ));
        }
        let handle = self.slots[slot_index]
            .handle
            .ok_or_else(|| "BounceRing slot missing handle".to_string())?;
        let fence = backend.submit_h2d(dst_offset, handle, length)?;
        self.slots[slot_index].pending_fence = Some(fence);
        self.stats.staged_uploads += 1;
        Ok(())
    }

    /// Clears an acquired slot without queueing a DMA transfer (used on caller-side errors).
    pub fn cancel_acquired(&mut self) {
        self.acquired_index = None;
    }

    /// Copies `src` from any host memory to device offset `dst_offset`.
    ///
    /// On return, `src` may immediately be overwritten or freed by the caller.
    pub fn upload_h2d(
        &mut self,
        backend: &mut dyn BounceStagingBackend,
        dst_offset: u64,
        src: &[u8],
    ) -> Result<(), String> {
        if src.is_empty() {
            return Ok(());
        }
        if let Some(handle) = self.acquire_slot(backend, src.len())? {
            if let Err(err) = backend.write_pinned(handle, 0, src) {
                self.cancel_acquired();
                return Err(err);
            }
            self.submit_acquired_h2d(backend, dst_offset, src.len())
        } else {
            backend.submit_direct_h2d_sync(dst_offset, src)?;
            self.stats.direct_uploads += 1;
            Ok(())
        }
    }

    /// Downloads `out.len()` bytes from device offset `src_offset` into `out` synchronously.
    pub fn download_d2h_sync(
        &mut self,
        backend: &mut dyn BounceStagingBackend,
        src_offset: u64,
        out: &mut [u8],
    ) -> Result<(), String> {
        if out.is_empty() {
            return Ok(());
        }
        if let Some(handle) = self.acquire_slot(backend, out.len())? {
            let result = backend
                .submit_d2h_sync(handle, src_offset, out.len())
                .and_then(|()| backend.read_pinned(handle, 0, out));
            // The stream was already drained synchronously, so no fence remains pending.
            self.acquired_index = None;
            result?;
            self.stats.staged_downloads += 1;
            Ok(())
        } else {
            backend.submit_direct_d2h_sync(src_offset, out)?;
            self.stats.direct_downloads += 1;
            Ok(())
        }
    }

    /// Waits for all in-flight fences and frees every pinned slot owned by this ring.
    pub fn release_all(&mut self, backend: &mut dyn BounceStagingBackend) -> Result<(), String> {
        let mut first_err: Option<String> = None;
        for slot in &mut self.slots {
            if let Some(fence) = slot.pending_fence.take() {
                self.stats.fence_waits += 1;
                if let Err(err) = backend.wait_fence(fence) {
                    if first_err.is_none() {
                        first_err = Some(err);
                    }
                }
            }
            if let Some(handle) = slot.handle.take() {
                backend.free_pinned(handle);
            }
            slot.capacity = 0;
        }
        self.acquired_index = None;
        self.next_index = 0;
        match first_err {
            Some(err) => Err(err),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockBounceBackend {
        device_mem: Vec<u8>,
        pinned: Vec<Option<Vec<u8>>>,
        next_fence: u64,
        completed_fence: u64,
        fail_alloc: bool,
        waited_fences: Vec<u64>,
    }

    impl MockBounceBackend {
        fn new(device_bytes: usize, fail_alloc: bool) -> Self {
            Self {
                device_mem: vec![0u8; device_bytes],
                pinned: Vec::new(),
                next_fence: 1,
                completed_fence: 0,
                fail_alloc,
                waited_fences: Vec::new(),
            }
        }
    }

    impl BounceStagingBackend for MockBounceBackend {
        fn alloc_pinned(&mut self, capacity: usize) -> Result<usize, String> {
            if self.fail_alloc {
                return Err("out of pinned memory".into());
            }
            let handle = self.pinned.len();
            self.pinned.push(Some(vec![0u8; capacity]));
            Ok(handle)
        }

        fn free_pinned(&mut self, handle: usize) {
            if let Some(slot) = self.pinned.get_mut(handle) {
                *slot = None;
            }
        }

        fn write_pinned(&mut self, handle: usize, offset: usize, data: &[u8]) -> Result<(), String> {
            let buf = self.pinned[handle]
                .as_mut()
                .ok_or_else(|| "freed handle".to_string())?;
            buf[offset..offset + data.len()].copy_from_slice(data);
            Ok(())
        }

        fn read_pinned(
            &mut self,
            handle: usize,
            offset: usize,
            out: &mut [u8],
        ) -> Result<(), String> {
            let buf = self.pinned[handle]
                .as_ref()
                .ok_or_else(|| "freed handle".to_string())?;
            out.copy_from_slice(&buf[offset..offset + out.len()]);
            Ok(())
        }

        fn submit_h2d(
            &mut self,
            dst_offset: u64,
            src_handle: usize,
            length: usize,
        ) -> Result<u64, String> {
            let buf = self.pinned[src_handle]
                .as_ref()
                .ok_or_else(|| "freed handle".to_string())?;
            let dst = dst_offset as usize;
            self.device_mem[dst..dst + length].copy_from_slice(&buf[..length]);
            let fence = self.next_fence;
            self.next_fence += 1;
            Ok(fence)
        }

        fn submit_d2h_sync(
            &mut self,
            dst_handle: usize,
            src_offset: u64,
            length: usize,
        ) -> Result<(), String> {
            let src = src_offset as usize;
            let buf = self.pinned[dst_handle]
                .as_mut()
                .ok_or_else(|| "freed handle".to_string())?;
            buf[..length].copy_from_slice(&self.device_mem[src..src + length]);
            Ok(())
        }

        fn wait_fence(&mut self, fence: u64) -> Result<(), String> {
            if fence > self.completed_fence {
                self.completed_fence = fence;
            }
            self.waited_fences.push(fence);
            Ok(())
        }

        fn submit_direct_h2d_sync(&mut self, dst_offset: u64, data: &[u8]) -> Result<(), String> {
            let dst = dst_offset as usize;
            self.device_mem[dst..dst + data.len()].copy_from_slice(data);
            Ok(())
        }

        fn submit_direct_d2h_sync(&mut self, src_offset: u64, out: &mut [u8]) -> Result<(), String> {
            let src = src_offset as usize;
            out.copy_from_slice(&self.device_mem[src..src + out.len()]);
            Ok(())
        }
    }

    #[test]
    fn bounce_ring_wraps_four_slots_and_waits_fences_before_reuse() {
        let mut backend = MockBounceBackend::new(1024, false);
        let mut ring = BounceRing::new(false);

        for index in 0u8..6 {
            let payload = [index.wrapping_mul(17); 32];
            let offset = (index as u64) * 32;
            ring.upload_h2d(&mut backend, offset, &payload)
                .expect("upload ok");
        }
        assert_eq!(ring.stats().staged_uploads, 6);
        assert_eq!(ring.stats().direct_uploads, 0);
        // Slots 0 and 1 wrapped around on uploads 4 and 5 -> waited fences 1 and 2.
        assert_eq!(backend.waited_fences, vec![1, 2]);

        for index in 0u8..6 {
            let mut out = [0u8; 32];
            ring.download_d2h_sync(&mut backend, (index as u64) * 32, &mut out)
                .expect("download ok");
            assert_eq!(out, [index.wrapping_mul(17); 32]);
        }
        ring.release_all(&mut backend).expect("release ok");
        assert!(backend.pinned.iter().all(|entry| entry.is_none()));
    }

    #[test]
    fn bounce_ring_grows_slot_and_falls_back_when_pageable_or_oom() {
        let mut backend = MockBounceBackend::new(256 * 1024, false);
        let mut ring = BounceRing::new(false);

        let small = vec![0x33u8; 16];
        ring.upload_h2d(&mut backend, 0, &small).expect("small ok");
        // Skip 3 slots so next upload reuses slot 0 with a buffer larger than 64 KiB.
        for _ in 0..3 {
            ring.upload_h2d(&mut backend, 0, &small).expect("fill ok");
        }
        let big = vec![0x77u8; 96 * 1024];
        ring.upload_h2d(&mut backend, 1024, &big).expect("big ok");
        assert_eq!(ring.stats().slot_reallocations, 5);

        let mut oom_backend = MockBounceBackend::new(64, true);
        let mut oom_ring = BounceRing::new(false);
        oom_ring
            .upload_h2d(&mut oom_backend, 0, &[0xAA; 16])
            .expect("oom fallback ok");
        assert_eq!(oom_ring.stats().direct_uploads, 1);
        assert_eq!(&oom_backend.device_mem[..16], &[0xAA; 16]);
        let mut readback = [0u8; 16];
        oom_ring
            .download_d2h_sync(&mut oom_backend, 0, &mut readback)
            .expect("oom d2h ok");
        assert_eq!(readback, [0xAA; 16]);
        assert_eq!(oom_ring.stats().direct_downloads, 1);
    }

    #[test]
    fn bounce_ring_rejects_double_acquire() {
        let mut backend = MockBounceBackend::new(128, false);
        let mut ring = BounceRing::new(false);
        assert!(ring.acquire_slot(&mut backend, 16).expect("first").is_some());
        assert!(ring.acquire_slot(&mut backend, 16).is_err());
        ring.cancel_acquired();
        ring.release_all(&mut backend).expect("release ok");
    }
}
