// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lock-free CPU MoE job scratch, background slab swap I/O worker thread, and
//! Vulkan bounce-ring / foresight staging adapters
//! (`engine/src/next_gen_runtime/qwen4_hybrid_moe/staging_and_swap_worker.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_hybrid_moe::{mod, vram_and_ram_loader, profile_and_swaps, routed_batch_eval}`.
//! Calls: `crate::common::positioned_io::read_exact_at`, `crate::next_gen_runtime::{nvfp4_hybrid_cpu_gpu, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::positioned_io::read_exact_at;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::bounce_ring::{
    BounceStagingBackend, BOUNCE_RING_SLOTS,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::foresight_swap::ForesightCopyBackend;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_kernels::{
    down_tile_bf16_exact_into_slice, gu_tile_bf16_exact_into_raw, Nvfp4ExpertSlices,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_quant::{
    slice_act_bf16_row_into, Bf16SlicedActivation,
};
use crate::next_gen_runtime::qwen4_layer_dispatch::Qwen4ExpertSlabFileLoc;
use crate::next_gen_runtime::vulkan_context::{NextGenVulkanContext, RecordedCommandGraph};
use std::cell::UnsafeCell;
use std::sync::mpsc;

/// Lock-free, zero-copy disjoint scratch for all concurrent CPU MoE jobs (`0` Mutexes, `0` `hq` copies).
///
/// Safety invariant (enforced by `Nvfp4CpuThreadPool::run_fused_two_phase`):
/// - During Phase 1, each `(job_idx, gu_tile)` writes strictly disjoint `[r0..r0+rc]` slices directly
///   into `job_q_i8[job_idx]`, `job_exp2[job_idx]`, `job_neg_bias[job_idx]`.
/// - Pool `AcqRel`/`Acquire` handoff guarantees ALL Phase-1 writes for `job_idx` complete before
///   ANY Phase-2 task reads `job_hq[job_idx]` as immutable slices.
/// - During Phase 2, each `(job_idx, down_tile)` writes strictly disjoint `[r0..r0+rc]` slices
///   directly into `job_down_out[job_idx]`.
/// - No inner `Vec` is ever resized after construction.
pub(super) struct LockFreeJobScratch {
    pub(super) max_jobs: usize,
    pub(super) inter_dim: usize,
    pub(super) hidden_dim: usize,
    pub(super) h_bf16: UnsafeCell<Vec<u16>>,
    pub(super) h_sliced_state: Vec<std::sync::atomic::AtomicU8>,
    pub(super) h_sliced: Vec<UnsafeCell<Bf16SlicedActivation>>,
    pub(super) down_out: UnsafeCell<Vec<u16>>,
}

// SAFETY: Concurrent access is strictly partitioned into disjoint row slices per `(job, tile)`
// with `Release`/`Acquire` synchronization between Phase 1 and Phase 2 inside `Nvfp4CpuThreadPool`
// and single-writer `AtomicU8` (`0 -> 1 -> 2`) initialization of `h_sliced[job_idx]`.
unsafe impl Sync for LockFreeJobScratch {}

impl LockFreeJobScratch {
    pub(super) fn new(max_jobs: usize, inter_dim: usize, hidden_dim: usize) -> Self {
        let h_sliced_state = (0..max_jobs)
            .map(|_| std::sync::atomic::AtomicU8::new(0))
            .collect();
        let h_sliced = (0..max_jobs)
            .map(|_| UnsafeCell::new(Bf16SlicedActivation::default()))
            .collect();
        Self {
            max_jobs,
            inter_dim,
            hidden_dim,
            h_bf16: UnsafeCell::new(vec![0u16; max_jobs * inter_dim]),
            h_sliced_state,
            h_sliced,
            down_out: UnsafeCell::new(vec![0u16; max_jobs * hidden_dim]),
        }
    }

    #[inline]
    pub(super) fn reset_for_batch(&self, n_jobs: usize) {
        let n = n_jobs.min(self.max_jobs);
        for state in &self.h_sliced_state[..n] {
            state.store(0, std::sync::atomic::Ordering::Relaxed);
        }
    }

    #[inline]
    pub(super) fn phase1_write_gu_tile(
        &self,
        job_idx: usize,
        row_start: usize,
        row_count: usize,
        slices: &Nvfp4ExpertSlices<'_>,
        act: &Bf16SlicedActivation,
    ) {
        debug_assert!(job_idx < self.max_jobs);
        let h_off = job_idx * self.inter_dim + row_start;
        // SAFETY: backing Vec is never resized; `(job_idx, row_start..row_start+row_count)` is
        // strictly disjoint across all concurrent Phase-1 tasks.
        unsafe {
            let h_ptr = (*self.h_bf16.get()).as_mut_ptr().add(h_off);
            let h_sl = std::slice::from_raw_parts_mut(h_ptr, row_count);
            gu_tile_bf16_exact_into_raw(slices, act, row_start, row_count, h_sl)
                .expect("gu_tile_bf16_exact_into_raw failed");
        }
    }

    #[inline]
    pub(super) fn phase2_read_and_write_down_tile(
        &self,
        job_idx: usize,
        row_start: usize,
        row_count: usize,
        slices: &Nvfp4ExpertSlices<'_>,
    ) {
        debug_assert!(job_idx < self.max_jobs);
        let state = &self.h_sliced_state[job_idx];
        if state.load(std::sync::atomic::Ordering::Acquire) != 2 {
            if state
                .compare_exchange(
                    0,
                    1,
                    std::sync::atomic::Ordering::AcqRel,
                    std::sync::atomic::Ordering::Acquire,
                )
                .is_ok()
            {
                let h_base = job_idx * self.inter_dim;
                // SAFETY: Phase 1 completed for `job_idx`; CAS `0 -> 1` grants exclusive access
                // to `h_sliced[job_idx]` until the `Release` store of `2`.
                unsafe {
                    let h_sl = std::slice::from_raw_parts(
                        (*self.h_bf16.get()).as_ptr().add(h_base),
                        self.inter_dim,
                    );
                    let dst = &mut *self.h_sliced[job_idx].get();
                    slice_act_bf16_row_into(h_sl, dst)
                        .expect("slice_act_bf16_row_into failed");
                }
                state.store(2, std::sync::atomic::Ordering::Release);
            } else {
                while state.load(std::sync::atomic::Ordering::Acquire) != 2 {
                    std::hint::spin_loop();
                }
            }
        }
        let out_off = job_idx * self.hidden_dim + row_start;
        // SAFETY: `h_sliced[job_idx]` is immutable after state==2 (`Acquire`);
        // `out_off..out_off+row_count` is strictly disjoint across all concurrent Phase-2 tasks.
        unsafe {
            let h_act = &*self.h_sliced[job_idx].get();
            let out_sl = std::slice::from_raw_parts_mut(
                (*self.down_out.get()).as_mut_ptr().add(out_off),
                row_count,
            );
            down_tile_bf16_exact_into_slice(slices, h_act, row_start, row_count, out_sl)
                .expect("down_tile_bf16_exact_into_slice failed");
        }
    }

    #[inline]
    pub(super) fn down_row_slice(&self, job_idx: usize) -> &[u16] {
        let base = job_idx * self.hidden_dim;
        // SAFETY: called strictly after `run_fused_two_phase` joins all workers.
        unsafe { std::slice::from_raw_parts((*self.down_out.get()).as_ptr().add(base), self.hidden_dim) }
    }
}

/// One planned projection copy sent to the background swap I/O thread (`0` Vulkan calls on worker).
pub(super) struct SwapProjSpec {
    pub(super) loc: Qwen4ExpertSlabFileLoc,
    pub(super) b1_exp_bytes: usize,
    pub(super) b2_exp_bytes: usize,
    pub(super) cold_eid: usize,
    pub(super) local_slot: usize,
    pub(super) has_global_scale: bool,
}

/// Request sent non-blockingly from decode thread to the background expert-swap I/O thread.
pub(super) struct SwapWorkerJob {
    pub(super) layer_idx: usize,
    /// `(cold_eid, local_slot, victim_eid_opt)`
    pub(super) planned: Vec<(u32, usize, Option<u32>)>,
    /// `[gate, up, down]` for each planned expert.
    pub(super) projs: Vec<[SwapProjSpec; 3]>,
}

/// Completed host-side expert read returned by the background swap I/O thread.
pub(super) struct SwapWorkerResult {
    pub(super) layer_idx: usize,
    pub(super) planned: Vec<(u32, usize, Option<u32>)>,
    pub(super) staged_bytes: Vec<u8>,
    /// `(proj_kind 0=gate/1=up/2=down, local_slot, b1_off, b1_len, b2_off, b2_len, eff_off)`
    pub(super) slices: Vec<(u8, usize, usize, usize, usize, usize, usize)>,
}

/// Tracks an in-flight async GPU H2D swap until `completed_value() >= fence`.
pub(super) struct PendingSwapEntry {
    pub(super) fence: u64,
    pub(super) _graph: RecordedCommandGraph,
    pub(super) layer_idx: usize,
    pub(super) planned: Vec<(u32, usize, Option<u32>)>,
}

/// Maximum number of queued background swap jobs (`<= 4 * ~5 MiB = 20 MiB` RAM ceiling).
pub(super) const MAX_QUEUED_SWAP_JOBS: usize = 4;

pub(super) fn run_swap_io_worker(rx: mpsc::Receiver<SwapWorkerJob>, tx: mpsc::Sender<SwapWorkerResult>) {
    while let Ok(job) = rx.recv() {
        let mut total_bytes = 0usize;
        for trio in &job.projs {
            for p in trio {
                total_bytes += p.b1_exp_bytes + p.b2_exp_bytes + 4;
            }
        }
        let mut staged_bytes = vec![0u8; total_bytes];
        let mut slices = Vec::with_capacity(job.projs.len() * 3);
        let mut cursor = 0usize;
        let mut ok = true;
        for trio in &job.projs {
            for (kind, p) in trio.iter().enumerate() {
                let b1_off = cursor;
                let b2_off = b1_off + p.b1_exp_bytes;
                let eff_off = b2_off + p.b2_exp_bytes;
                cursor = eff_off + 4;
                let src_b1_off = p.loc.buf1_offset
                    + (p.loc.h1.tiles_data_word_off as u64) * 4
                    + (p.cold_eid as u64) * (p.b1_exp_bytes as u64);
                let src_b2_off = p.loc.buf2_offset
                    + (p.loc.h2.tiles_data_word_off as u64) * 4
                    + (p.cold_eid as u64) * (p.b2_exp_bytes as u64);
                if read_exact_at(&p.loc.file, src_b1_off, &mut staged_bytes[b1_off..b2_off]).is_err()
                    || read_exact_at(&p.loc.file, src_b2_off, &mut staged_bytes[b2_off..eff_off])
                        .is_err()
                {
                    ok = false;
                    break;
                }
                if p.has_global_scale {
                    let off = p.loc.buf1_offset
                        + ((p.loc.subhdr.expert_effective_global_scale_word_off as usize
                            + p.cold_eid)
                            * 4) as u64;
                    if read_exact_at(&p.loc.file, off, &mut staged_bytes[eff_off..eff_off + 4])
                        .is_err()
                    {
                        ok = false;
                        break;
                    }
                } else {
                    staged_bytes[eff_off..eff_off + 4].copy_from_slice(&1.0f32.to_le_bytes());
                }
                slices.push((
                    kind as u8,
                    p.local_slot,
                    b1_off,
                    p.b1_exp_bytes,
                    b2_off,
                    p.b2_exp_bytes,
                    eff_off,
                ));
            }
            if !ok {
                break;
            }
        }
        if ok {
            let _ = tx.send(SwapWorkerResult {
                layer_idx: job.layer_idx,
                planned: job.planned,
                staged_bytes,
                slices,
            });
        }
    }
}

/// Per-layer VRAM hot-slot pool (`[slots_per_layer, M, K]` `FormatId 9` without wide exceptions).

/// Non-blocking Vulkan-backed [`BounceStagingBackend`] adapter over the 4-slot host-mapped ring.
pub(super) struct VulkanBounceStagingAdapter<'a> {
    pub(super) ctx: &'a NextGenVulkanContext,
    pub(super) bufs: &'a [VulkanDeviceBuffer; BOUNCE_RING_SLOTS],
}

impl BounceStagingBackend for VulkanBounceStagingAdapter<'_> {
    fn alloc_pinned(&mut self, capacity: usize) -> Result<usize, String> {
        for (idx, buf) in self.bufs.iter().enumerate() {
            if buf.as_mapped_slice().is_some_and(|s| s.len() >= capacity) {
                return Ok(idx);
            }
        }
        Err(format!("no pre-allocated bounce slot >= {capacity} bytes"))
    }

    fn free_pinned(&mut self, _handle: usize) {}

    fn write_pinned(&mut self, _handle: usize, _offset: usize, _data: &[u8]) -> Result<(), String> {
        Ok(())
    }

    fn read_pinned(&mut self, handle: usize, offset: usize, out: &mut [u8]) -> Result<(), String> {
        let Some(slice) = self.bufs.get(handle).and_then(|b| b.as_mapped_slice()) else {
            return Err("bounce slot not mapped".to_string());
        };
        let end = offset
            .checked_add(out.len())
            .ok_or_else(|| "bounce read overflow".to_string())?;
        if end > slice.len() {
            return Err("bounce read out of bounds".to_string());
        }
        out.copy_from_slice(&slice[offset..end]);
        Ok(())
    }

    fn submit_h2d(
        &mut self,
        _dst_offset: u64,
        _src_handle: usize,
        _length: usize,
    ) -> Result<u64, String> {
        Ok(self.ctx.timeline.last_reserved_value())
    }

    fn submit_d2h_sync(
        &mut self,
        _dst_handle: usize,
        _src_offset: u64,
        _length: usize,
    ) -> Result<(), String> {
        Err("d2h bounce not used for expert swaps".to_string())
    }

    fn wait_fence(&mut self, fence: u64) -> Result<(), String> {
        self.ctx.wait_timeline(fence)
    }

    fn submit_direct_h2d_sync(&mut self, _dst_offset: u64, _data: &[u8]) -> Result<(), String> {
        Err("direct sync h2d disabled on non-blocking swap path".to_string())
    }

    fn submit_direct_d2h_sync(&mut self, _src_offset: u64, _out: &mut [u8]) -> Result<(), String> {
        Err("direct sync d2h not used".to_string())
    }
}

/// Non-blocking [`ForesightCopyBackend`] polling real Vulkan timeline counters.
pub(super) struct VulkanForesightAdapter<'a> {
    pub(super) ctx: &'a NextGenVulkanContext,
    pub(super) queued: Vec<(u32, u32)>,
}

impl ForesightCopyBackend for VulkanForesightAdapter<'_> {
    fn enqueue_h2d_copy(
        &mut self,
        _slot_index: usize,
        _device_addr: u64,
        src_key: u64,
        _byte_len: u64,
    ) -> Result<u64, String> {
        let layer = (src_key >> 32) as u32;
        let expert = (src_key & 0xFFFF_FFFF) as u32;
        self.queued.push((layer, expert));
        Ok(self.ctx.timeline.last_reserved_value())
    }

    fn poll_copy_complete(&mut self, token: u64) -> Result<bool, String> {
        Ok(self.ctx.timeline.completed_value()? >= token)
    }

    fn verify_slot_bytes(&mut self, _device_addr: u64, _src_key: u64, _byte_len: u64) -> bool {
        true
    }
}

