// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Reusable HIP benchmark workspaces (`HipWorkspace`), per-stream runtime scratchpads
//! (`HipStreamExecWorkspace`), stream-ordered resource keepalive rings, persistent tagged cold-expert
//! staging slots (`ColdStagingSlot`), and monotonic activation-cache step tracking (`ActCacheState`)
//! (`engine/src/backends/hip/stream_workspace.rs`).
//!
//! Stage 3 of the AMD ROCm Heterogeneous-Compute Interface for Portability (`HIP`) backend pipeline:
//! manages persistent activation/output scratch buffers and hardware event pairs for zero-allocation
//! kernel benchmarking, plus per-`hipStream_t` workspaces, First-In-First-Out (`FIFO`) stream-ordered
//! keepalive queues preventing premature `hipFree` on asynchronous streams, tagged device staging
//! buffers eliminating per-call `hipMalloc`/`hipFree` storms on hybrid `--vram-max` cold experts, and
//! sibling-projection (`Q`/`K`/`V`, `gate`/`up`) activation quantization cache tags with monotonic
//! step sequence numbers preventing address-reuse (`ABA`) collisions across forward steps.
//!
//! Used by: `crate::backends::hip::kernel_launchers`, `crate::runtime`, `crate::verification`, and `crate::gpu_hip`.
//! Calls: `crate::backends::hip::device_buffer::HipBuffer`, `crate::backends::hip::driver_ffi::{HipApi, HipEvent}`,
//! and `crate::backends::traits::GpuLaunchTiming`.

use crate::backends::hip::device_buffer::HipBuffer;
use crate::backends::hip::driver_ffi::{HipApi, HipEvent};
use crate::backends::hip::kernel_launchers::HipBackend;
use crate::backends::traits::GpuLaunchTiming;
use std::any::Any;
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::Arc;

/// Number of persistent host-to-device staging slots (`8`) maintained per `HipStreamExecWorkspace`
/// so multi-projection cold experts (`gate_proj`, `up_proj`, `down_proj`) and multi-chunk slices
/// stay warm concurrently without reallocating device memory.
///
/// Used by: `HipStreamExecWorkspace` and `crate::runtime`.
/// Calls: None.
pub const NUM_COLD_STAGING_SLOTS: usize = 8;

/// Upper bound (`128`) on simultaneously uncompleted resources retained in `keepalive_ring` per stream
/// before synchronizing the oldest front event to cap peak Video Random-Access Memory (`VRAM`) footprint.
const MAX_INFLIGHT_KEEPALIVE_RING: usize = 128;

/// Upper bound (`128`) on recycled non-timing `HipEvent` handles pooled in `free_keepalive_events`
/// per stream so steady-state forward loops perform zero `hipEventCreate` / `hipEventDestroy` calls.
const MAX_POOLED_KEEPALIVE_EVENTS: usize = 128;

/// Type alias preserving backward compatibility for callers referencing `HipLaunchTiming`.
///
/// Exactness: Identical `GpuLaunchTiming` layout (`h2d_ms`, `kernel_ms`, `d2h_ms` in `f64` milliseconds).
///
/// Used by: `HipBackend` benchmark launchers, `crate::gpu_hip`, and `crate::verification`.
/// Calls: None.
pub type HipLaunchTiming = GpuLaunchTiming;

/// Reusable persistent GPU VRAM scratchpad and hardware event pair for zero-allocation repeated
/// `GEMM` and `GEMV` benchmark loops.
///
/// Exactness: Retains `x_u32`, `x_f32`, and `out_f32` buffers across iterations so timed kernel
/// windows (`ev_start` .. `ev_stop`) never include `hipMalloc` or `hipFree` driver synchronization.
///
/// Used by: `HipBackend::create_workspace`, `HipBackend::bench_*_ws`, and `GpuVerifyBackend`.
/// Calls: `HipBuffer::{alloc_raw, upload_raw, update_from_slice, ensure_len}` and `HipEvent::new`.
pub struct HipWorkspace {
    pub(crate) x_u32: Option<HipBuffer<u32>>,
    pub(crate) x_f32: Option<HipBuffer<f32>>,
    pub(crate) out_f32: Option<HipBuffer<f32>>,
    pub(crate) ev_start: HipEvent,
    pub(crate) ev_stop: HipEvent,
}

impl HipWorkspace {
    /// Allocate start/stop hardware `HipEvent` handles with empty lazy scratch slots.
    ///
    /// Used by: `HipBackend::create_workspace`.
    /// Calls: `HipEvent::new`.
    pub(crate) fn new(api: &Arc<HipApi>) -> Result<Self, String> {
        Ok(Self {
            x_u32: None,
            x_f32: None,
            out_f32: None,
            ev_start: HipEvent::new(api)?,
            ev_stop: HipEvent::new(api)?,
        })
    }

    /// Upload packed column-major signed 8-bit activations (`u32` words) into `self.x_u32`.
    ///
    /// Used by: `HipBackend::bench_*_gemm_f32_ws`.
    /// Calls: `HipBuffer::update_from_slice` or `HipBuffer::upload_raw`.
    pub(crate) fn upload_x_u32(&mut self, api: &Arc<HipApi>, x: &[u32]) -> Result<f64, String> {
        match self.x_u32 {
            Some(ref mut buf) => buf.update_from_slice(x),
            None => {
                let (buf, ms) = HipBuffer::upload_raw(api, x)?;
                self.x_u32 = Some(buf);
                Ok(ms)
            }
        }
    }

    /// Upload single-token `f32` activations into `self.x_f32`.
    ///
    /// Used by: `HipBackend::bench_*_gemv_f32_ws`.
    /// Calls: `HipBuffer::update_from_slice` or `HipBuffer::upload_raw`.
    pub(crate) fn upload_x_f32(&mut self, api: &Arc<HipApi>, x: &[f32]) -> Result<f64, String> {
        match self.x_f32 {
            Some(ref mut buf) => buf.update_from_slice(x),
            None => {
                let (buf, ms) = HipBuffer::upload_raw(api, x)?;
                self.x_f32 = Some(buf);
                Ok(ms)
            }
        }
    }

    /// Ensure `self.out_f32` can hold at least `len` `f32` output elements.
    ///
    /// Used by: `HipBackend::bench_*_ws`.
    /// Calls: `HipBuffer::ensure_len` or `HipBuffer::alloc_raw`.
    pub(crate) fn ensure_out_f32(&mut self, api: &Arc<HipApi>, len: usize) -> Result<(), String> {
        match self.out_f32 {
            Some(ref mut buf) => buf.ensure_len(len),
            None => {
                self.out_f32 = Some(HipBuffer::alloc_raw(api, len)?);
                Ok(())
            }
        }
    }
}

/// Tag metadata describing the most recently quantized input activation tensor stored inside a
/// stream's `HipStreamExecWorkspace`, enabling sibling linear projections sharing the same input
/// tensor `X` (such as `q_proj`/`k_proj`/`v_proj` or `gate_proj`/`up_proj`) to reuse quantized
/// natural and `H_64`-rotated activation tiles with zero redundant GPU launches.
///
/// Exactness: Tracks a monotonically advancing per-stream `step_seq` alongside pointer address
/// (`x_ptr`), shape (`n_tokens`, `k_cols`), data type (`act_dtype`), inverse input scale bits
/// (`input_scale_inv_bits`), Rademacher sign seed/mask (`sign_seed_u64`, `sign_mask_ptr`), column
/// permutation (`perm_k_ptr`), transform kind, and `seen_slots_mask` (detecting address-reuse `ABA`
/// across distinct forward steps whenever a sibling slot repeats or non-sibling layers intervene).
///
/// Used by: `HipStreamExecWorkspace` and `crate::runtime`.
/// Calls: None (plain `Copy` state struct).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ActCacheState {
    pub step_seq: u64,
    pub group_id: u32,
    pub seen_slots_mask: u16,
    pub x_ptr: usize,
    pub n_tokens: u32,
    pub k_cols: u32,
    pub act_dtype: u32,
    pub input_scale_inv_bits: u32,
    pub sign_seed_u64: u64,
    pub sign_mask_ptr: usize,
    pub perm_k_ptr: usize,
    pub transform_kind: u32,
    pub nat_views: u8,
    pub h64_views: u8,
    pub has_nat: bool,
    pub has_h64: bool,
    pub has_x_h64_f32: bool,
}

/// Persistent GPU VRAM staging slot for host-resident linear or cold Mixture-of-Experts weight slices
/// under hybrid `--vram-max` execution.
///
/// Lifetime & math exactness: Keyed by `(tensor_unique_id, expert_index, stream_sequence)` so repeated
/// references to the same host slice within a forward step reuse the already-staged device pointer
/// (`0` duplicate Host-to-Device `DMA` transfers), subsequent steps reuse the persistent `HipBuffer<u8>`
/// capacity via stream-ordered `hipMemcpyAsync` (`0` `hipMalloc`/`hipFree` churn), and any buffer growth
/// or explicit eviction retires the previous `HipBuffer<u8>` through `keepalive_ring` rather than freeing
/// memory while prior stream kernels are still in flight.
///
/// Used by: `HipStreamExecWorkspace` and `crate::runtime`.
/// Calls: `HipBuffer::drop` only after stream completion.
#[derive(Default)]
pub struct ColdStagingSlot {
    /// Identity tuple `(tensor_unique_id, expert_index, stream_sequence)` of the staged payload.
    pub tag: (u64, u32, u64),
    /// Persistent reusable device buffer (`None` prior to first upload on this slot).
    pub buf: Option<HipBuffer<u8>>,
    /// Exact logical byte length of the slice currently uploaded into `buf`.
    pub byte_len: usize,
    /// Physical byte capacity of `buf`, tracked explicitly for fast slot selection and unit tests.
    pub cap_bytes: usize,
}

/// Drain completed front entries from a First-In-First-Out (`FIFO`) keepalive ring while `is_complete`
/// returns `true`, dropping each retired resource and recycling its fence handle into `free_pool`
/// (bounded by `max_pool`).
///
/// Lifetime exactness: Stops at the first incomplete front fence so stream-ordered resources never drop
/// out of order ahead of an unfinished earlier stream operation.
///
/// Used by: `HipStreamExecWorkspace::drain_completed_keepalive_inner` and `stream_workspace::tests`.
/// Calls: `is_complete`, `VecDeque::pop_front`, and `drop`.
fn drain_fifo_front_while<E, P>(
    ring: &mut VecDeque<(E, Box<dyn Any + Send + Sync>)>,
    free_pool: &mut Vec<E>,
    max_pool: usize,
    mut is_complete: P,
) -> usize
where
    P: FnMut(&E) -> bool,
{
    let mut drained = 0usize;
    while let Some((ev, _)) = ring.front() {
        if !is_complete(ev) {
            break;
        }
        let (ev, res) = ring.pop_front().unwrap();
        drop(res);
        if free_pool.len() < max_pool {
            free_pool.push(ev);
        }
        drained += 1;
    }
    drained
}

/// Per-`hipStream_t` GPU execution workspace isolating activation tile buffers, `Split-K` partial
/// accumulators, `ExactFunnel` pruning buffers, stream-ordered keepalive queues, and persistent
/// cold-expert staging slots across concurrent HIP streams without cross-stream synchronization or
/// per-token `hipMalloc` storms.
///
/// Exactness: Keyed by `stream as usize` in `HipBackend::stream_workspaces` and checked out via an
/// `RAII` return guard (`HipBackend::with_stream_workspace`) so concurrent host threads targeting
/// different HIP streams never contend or clobber scratch memory, while replaced buffers and uncached
/// execution plans remain alive in `keepalive_ring` until `hipEventQuery` confirms GPU completion.
///
/// Used by: `HipBackend::with_stream_workspace`, `HipBackend::stream_destroy`, `HipBackend::drop`,
/// and `crate::runtime`.
/// Calls: `HipBuffer::alloc_raw`, `HipEvent::{new_non_timing, record_on, query_complete, synchronize}`,
/// and `HipBackend::upload_bytes_async`.
#[derive(Default)]
pub struct HipStreamExecWorkspace {
    pub act_nat_buf: Option<HipBuffer<u8>>,
    pub act_h64_buf: Option<HipBuffer<u8>>,
    pub x_h64_f32_buf: Option<HipBuffer<u8>>,
    pub c_acc_buf: Option<HipBuffer<u8>>,
    pub funnel_xn_buf: Option<HipBuffer<u8>>,
    pub funnel_mlb_buf: Option<HipBuffer<u8>>,
    pub funnel_si_buf: Option<HipBuffer<u8>>,
    pub funnel_ns_buf: Option<HipBuffer<u8>>,
    pub funnel_row_err_buf: Option<HipBuffer<u8>>,
    pub funnel_wg_partials_buf: Option<HipBuffer<u8>>,
    pub funnel_wg_done_buf: Option<HipBuffer<u8>>,
    pub strided_y_buf: Option<HipBuffer<u8>>,
    pub dyadic_sk_buf: Option<HipBuffer<u8>>,
    pub conv_col_buf: Option<HipBuffer<u8>>,
    pub conv_nhwc_buf: Option<HipBuffer<u8>>,
    pub conv_group_ids_buf: Option<HipBuffer<u8>>,
    pub conv_group_ids_tag: (u32, u32),
    pub conv_group_tmp_buf: Option<HipBuffer<u8>>,
    pub act_cache: ActCacheState,
    pub next_step_seq: u64,
    pub(crate) keepalive_ring: VecDeque<(HipEvent, Box<dyn Any + Send + Sync>)>,
    pub(crate) free_keepalive_events: Vec<HipEvent>,
    pub cold_staging_slots: [ColdStagingSlot; NUM_COLD_STAGING_SLOTS],
    pub cold_staging_cursor: usize,
    pub cold_staging_hits: u64,
    pub cold_staging_uploads: u64,
    pub cold_staging_allocs: u64,
    pub cold_staging_retirements: u64,
    pub keepalive_enqueued_total: u64,
    pub keepalive_drained_total: u64,
}

impl HipStreamExecWorkspace {
    /// Return the number of in-flight resources currently awaiting stream completion in `keepalive_ring`.
    ///
    /// Used by: Stream lifetime integration tests in `engine/tests/runtime_parity/`.
    /// Calls: `VecDeque::len`.
    #[inline]
    pub fn keepalive_len(&self) -> usize {
        self.keepalive_ring.len()
    }

    /// Return the number of recycled non-timing `HipEvent` handles currently pooled for reuse.
    ///
    /// Used by: Stream lifetime integration tests in `engine/tests/runtime_parity/`.
    /// Calls: `Vec::len`.
    #[inline]
    pub fn free_keepalive_event_count(&self) -> usize {
        self.free_keepalive_events.len()
    }

    /// Poll `hipEventQuery` on the front of `keepalive_ring` without blocking and drop/recycle all
    /// completed `(HipEvent, resource)` pairs.
    ///
    /// Used by: `Self::drain_completed_keepalive`, `Self::retain_until_stream_complete_inner`,
    /// `Self::ensure_buf_slot`, and `Self::stage_cold_host_slice`.
    /// Calls: `drain_fifo_front_while` and `HipEvent::query_complete`.
    fn drain_completed_keepalive_inner(
        keepalive_ring: &mut VecDeque<(HipEvent, Box<dyn Any + Send + Sync>)>,
        free_keepalive_events: &mut Vec<HipEvent>,
        keepalive_drained_total: &mut u64,
    ) -> usize {
        let n = drain_fifo_front_while(
            keepalive_ring,
            free_keepalive_events,
            MAX_POOLED_KEEPALIVE_EVENTS,
            |ev| matches!(ev.query_complete(), Ok(true)),
        );
        *keepalive_drained_total = keepalive_drained_total.saturating_add(n as u64);
        n
    }

    /// Poll `hipEventQuery` on `self.keepalive_ring` and release all resources whose recorded stream
    /// fence has completed on the GPU.
    ///
    /// Used by: Callers and integration tests inspecting non-blocking keepalive reclamation.
    /// Calls: `Self::drain_completed_keepalive_inner`.
    pub fn drain_completed_keepalive(&mut self) -> usize {
        Self::drain_completed_keepalive_inner(
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_drained_total,
        )
    }

    /// Retain `resource` until all GPU commands currently enqueued on `stream` have completed.
    ///
    /// Lifetime exactness: When `stream` is non-null, drains completed front entries, records a pooled
    /// non-timing `HipEvent` onto `stream`, and pushes `(ev, Box::new(resource))` onto `keepalive_ring`
    /// with zero host thread stalls (synchronizing only the oldest front fence if `>= 128` uncompleted
    /// resources are queued). When `stream` is null (`default` stream) or event creation/recording
    /// fails, synchronizes the device via `HipApi::device_synchronize` before dropping `resource`.
    ///
    /// Used by: `Self::retain_until_stream_complete`, `Self::ensure_buf_slot`, and `Self::stage_cold_host_slice`.
    /// Calls: `Self::drain_completed_keepalive_inner`, `HipEvent::{new_non_timing, record_on, synchronize}`,
    /// and `HipApi::device_synchronize`.
    fn retain_until_stream_complete_inner<T: Any + Send + Sync>(
        keepalive_ring: &mut VecDeque<(HipEvent, Box<dyn Any + Send + Sync>)>,
        free_keepalive_events: &mut Vec<HipEvent>,
        keepalive_enqueued_total: &mut u64,
        keepalive_drained_total: &mut u64,
        api: &Arc<HipApi>,
        stream: *mut c_void,
        resource: T,
    ) {
        if !stream.is_null() {
            Self::drain_completed_keepalive_inner(
                keepalive_ring,
                free_keepalive_events,
                keepalive_drained_total,
            );
            if keepalive_ring.len() >= MAX_INFLIGHT_KEEPALIVE_RING {
                if let Some((front_ev, _)) = keepalive_ring.front() {
                    let _ = front_ev.synchronize();
                }
                Self::drain_completed_keepalive_inner(
                    keepalive_ring,
                    free_keepalive_events,
                    keepalive_drained_total,
                );
            }
            let ev_res = match free_keepalive_events.pop() {
                Some(ev) => Ok(ev),
                None => HipEvent::new_non_timing(api),
            };
            if let Ok(ev) = ev_res {
                if ev.record_on(stream).is_ok() {
                    keepalive_ring.push_back((ev, Box::new(resource)));
                    *keepalive_enqueued_total = keepalive_enqueued_total.saturating_add(1);
                    return;
                }
                if free_keepalive_events.len() < MAX_POOLED_KEEPALIVE_EVENTS {
                    free_keepalive_events.push(ev);
                }
            }
        }
        unsafe {
            let _ = (api.device_synchronize)();
        }
        Self::drain_completed_keepalive_inner(
            keepalive_ring,
            free_keepalive_events,
            keepalive_drained_total,
        );
        drop(resource);
    }

    /// Retain `resource` (such as an uncached `Arc<V3HipPlan>`, `Arc<RawMcHipPlan>`, or replaced
    /// `HipBuffer<u8>`) until `stream` completes all prior GPU work.
    ///
    /// Used by: `HipBackend::retain_uncached_arc_on_stream`, `Self::evict_cold_staging`, and `crate::runtime`.
    /// Calls: `Self::retain_until_stream_complete_inner`.
    pub(crate) fn retain_until_stream_complete<T: Any + Send + Sync>(
        &mut self,
        api: &Arc<HipApi>,
        stream: *mut c_void,
        resource: T,
    ) {
        Self::retain_until_stream_complete_inner(
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            api,
            stream,
            resource,
        );
    }

    /// Synchronize `stream` (or the active device when `stream` is null) and release all queued
    /// resources in `keepalive_ring` before destroying `stream` or dropping the workspace.
    ///
    /// Lifetime exactness: Guarantees every in-flight kernel on `stream` has retired before any
    /// queued or workspace-owned `HipBuffer` invokes `hipFree`.
    ///
    /// Used by: `HipBackend::stream_destroy`.
    /// Calls: `HipApi::stream_synchronize` and `HipApi::device_synchronize`.
    pub(crate) fn flush_keepalive_sync(&mut self, api: &Arc<HipApi>, stream: *mut c_void) {
        if !stream.is_null() {
            if let Some(sync_fn) = api.stream_synchronize {
                unsafe {
                    let _ = sync_fn(stream);
                }
            } else {
                unsafe {
                    let _ = (api.device_synchronize)();
                }
            }
        } else {
            unsafe {
                let _ = (api.device_synchronize)();
            }
        }
        let n = self.keepalive_ring.len() as u64;
        while let Some((ev, res)) = self.keepalive_ring.pop_front() {
            drop(res);
            if self.free_keepalive_events.len() < MAX_POOLED_KEEPALIVE_EVENTS {
                self.free_keepalive_events.push(ev);
            }
        }
        self.keepalive_drained_total = self.keepalive_drained_total.saturating_add(n);
    }

    /// Advance `self.next_step_seq` monotonically (`wrapping_add(1).max(1)`), guaranteeing every new
    /// forward step receives a strictly non-zero sequence identifier.
    ///
    /// Used by: `Self::invalidate_act_cache`, `Self::match_or_begin_act_cache`, and `crate::runtime`.
    /// Calls: `u64::wrapping_add` and `u64::max`.
    #[inline]
    pub fn advance_step_seq(&mut self) -> u64 {
        self.next_step_seq = self.next_step_seq.wrapping_add(1).max(1);
        self.next_step_seq
    }

    /// Clear sibling activation-cache state and advance to a fresh monotonic `step_seq`, returning
    /// the new `step_seq` for cold-staging tags.
    ///
    /// Exactness: Ensures non-sibling projections (`sibling_tag == 0`, multi-chunk, or direct/funnel
    /// paths) invalidate stale sibling tags while monotonically advancing step epochs.
    ///
    /// Used by: `crate::runtime` and `stream_workspace::tests`.
    /// Calls: `Self::advance_step_seq`.
    #[inline]
    pub fn invalidate_act_cache(&mut self) -> u64 {
        let seq = self.advance_step_seq();
        self.act_cache = ActCacheState {
            step_seq: seq,
            ..Default::default()
        };
        seq
    }

    /// Check whether `(group_id, slot_bit, x_ptr, n_tokens, k_cols, act_dtype, perm_k_ptr, nat_tkind)`
    /// matches the currently active `self.act_cache` without mutating state, returning the `step_seq`
    /// that `match_or_begin_act_cache` or `invalidate_act_cache` will assign.
    ///
    /// Exactness: Allows cold-staging callers in `crate::runtime` to tag host-slice uploads with the
    /// exact `step_seq` of the upcoming projection before entering the kernel launch helper.
    ///
    /// Used by: `Self::match_or_begin_act_cache` and `crate::runtime`.
    /// Calls: None (pure read-only predicate).
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn peek_step_seq_for_act_cache(
        &self,
        allow_act_cache: bool,
        group_id: u32,
        slot_bit: u16,
        x_ptr: usize,
        n_tokens: u32,
        k_cols: u32,
        act_dtype: u32,
        perm_k_ptr: usize,
        needs_nat: bool,
        nat_k16_mask: u32,
        nat_tkind: u32,
    ) -> (bool, u64) {
        let base_match = allow_act_cache
            && self.act_cache.step_seq != 0
            && group_id != 0
            && slot_bit != 0
            && self.act_cache.group_id == group_id
            && (self.act_cache.seen_slots_mask & slot_bit) == 0
            && self.act_cache.x_ptr == x_ptr
            && self.act_cache.n_tokens == n_tokens
            && self.act_cache.k_cols == k_cols
            && self.act_cache.act_dtype == act_dtype
            && self.act_cache.perm_k_ptr == perm_k_ptr
            && (!self.act_cache.has_nat
                || !needs_nat
                || (self.act_cache.transform_kind & nat_k16_mask) == nat_tkind);
        if base_match {
            (true, self.act_cache.step_seq)
        } else {
            (false, self.next_step_seq.wrapping_add(1).max(1))
        }
    }

    /// Match or re-initialize `self.act_cache` for a sibling-tagged projection, advancing `next_step_seq`
    /// monotonically whenever any input attribute misses OR `slot_bit` repeats in `seen_slots_mask`
    /// (`(seen_slots_mask & slot_bit) != 0`), and returning `(base_match, step_seq)`.
    ///
    /// Mathematical & `ABA` exactness: Within a single forward step, sibling projections (`q_proj` slot `0`
    /// -> `k_proj` slot `1` -> `v_proj` slot `2`, or `gate_proj` slot `0` -> `up_proj` slot `1`) carry
    /// disjoint `slot_bit` flags on the identical `x_ptr`, keeping `base_match == true` and reusing the
    /// quantized activation buffer and `step_seq`. On the next forward step, even if the allocator
    /// recycles the identical `x_ptr` address (`ABA`), `slot_bit` collides with `seen_slots_mask`,
    /// forcing `base_match == false`, incrementing `step_seq`, and re-slicing the fresh activations.
    ///
    /// Used by: `crate::runtime::linear_executor` and `stream_workspace::tests`.
    /// Calls: `Self::peek_step_seq_for_act_cache` and `Self::advance_step_seq`.
    #[allow(clippy::too_many_arguments)]
    pub fn match_or_begin_act_cache(
        &mut self,
        group_id: u32,
        slot_bit: u16,
        x_ptr: usize,
        n_tokens: u32,
        k_cols: u32,
        act_dtype: u32,
        perm_k_ptr: usize,
        needs_nat: bool,
        nat_k16_mask: u32,
        nat_tkind: u32,
        eff_sign_seed: u64,
        eff_sm_ptr: usize,
        eff_transform_kind: u32,
    ) -> (bool, u64) {
        let (base_match, _) = self.peek_step_seq_for_act_cache(
            true,
            group_id,
            slot_bit,
            x_ptr,
            n_tokens,
            k_cols,
            act_dtype,
            perm_k_ptr,
            needs_nat,
            nat_k16_mask,
            nat_tkind,
        );
        if !base_match {
            let seq = self.advance_step_seq();
            self.act_cache = ActCacheState {
                step_seq: seq,
                group_id,
                seen_slots_mask: slot_bit,
                x_ptr,
                n_tokens,
                k_cols,
                act_dtype,
                input_scale_inv_bits: 1.0f32.to_bits(),
                sign_seed_u64: eff_sign_seed,
                sign_mask_ptr: eff_sm_ptr,
                perm_k_ptr,
                transform_kind: eff_transform_kind,
                nat_views: 0,
                h64_views: 0,
                has_nat: false,
                has_h64: false,
                has_x_h64_f32: false,
            };
            (false, seq)
        } else {
            self.act_cache.seen_slots_mask |= slot_bit;
            (true, self.act_cache.step_seq)
        }
    }

    /// Look up an existing `ColdStagingSlot` matching `(tag, payload_len)` or select the best replacement
    /// slot index, returning `(slot_idx, is_tag_hit)`.
    ///
    /// Selection priority on miss: (1) already-allocated slot from a prior `stream_sequence` whose
    /// `cap_bytes >= payload_len.max(64)` (`0` `hipMalloc` reuse across steps without inflating peak
    /// slot count), (2) unallocated slot (`cap_bytes == 0 && buf.is_none()`, populating fresh slots
    /// when multiple cold slices share the same `stream_sequence` within one step), (3) smaller
    /// already-allocated slot from a prior `stream_sequence` (`cap_bytes > 0`), (4) round-robin
    /// `cold_staging_cursor` fallback.
    ///
    /// Used by: `Self::stage_cold_host_slice` and `stream_workspace::tests`.
    /// Calls: None (pure slot-table state machine).
    pub fn select_or_hit_cold_staging_slot(
        &mut self,
        tag: (u64, u32, u64),
        payload_len: usize,
    ) -> (usize, bool) {
        let need = payload_len.max(64);
        if tag.2 != 0 {
            for (idx, slot) in self.cold_staging_slots.iter().enumerate() {
                if slot.cap_bytes >= need && slot.tag == tag && slot.byte_len == payload_len {
                    self.cold_staging_hits = self.cold_staging_hits.saturating_add(1);
                    return (idx, true);
                }
            }
        }

        let start = self.cold_staging_cursor % NUM_COLD_STAGING_SLOTS;
        for off in 0..NUM_COLD_STAGING_SLOTS {
            let idx = (start + off) % NUM_COLD_STAGING_SLOTS;
            let slot = &self.cold_staging_slots[idx];
            if slot.tag.2 != tag.2 && slot.cap_bytes >= need {
                self.cold_staging_cursor = (idx + 1) % NUM_COLD_STAGING_SLOTS;
                return (idx, false);
            }
        }

        for (idx, slot) in self.cold_staging_slots.iter().enumerate() {
            if slot.cap_bytes == 0 && slot.buf.is_none() {
                self.cold_staging_cursor = (idx + 1) % NUM_COLD_STAGING_SLOTS;
                return (idx, false);
            }
        }

        for off in 0..NUM_COLD_STAGING_SLOTS {
            let idx = (start + off) % NUM_COLD_STAGING_SLOTS;
            let slot = &self.cold_staging_slots[idx];
            if slot.tag.2 != tag.2 && slot.cap_bytes > 0 {
                self.cold_staging_cursor = (idx + 1) % NUM_COLD_STAGING_SLOTS;
                return (idx, false);
            }
        }

        let chosen = start;
        self.cold_staging_cursor = (chosen + 1) % NUM_COLD_STAGING_SLOTS;
        (chosen, false)
    }

    /// Stage `host_bytes` into a persistent tagged GPU `VRAM` `ColdStagingSlot` on `stream` keyed by
    /// `tag = (tensor_unique_id, expert_index, stream_sequence)`, returning `(device_ptr, was_hit)`.
    ///
    /// Exactness: Returns the cached device pointer immediately with `0` Host-to-Device copies when
    /// `tag` and `host_bytes.len()` match an active slot; otherwise reuses sufficient slot capacity
    /// via stream-ordered `upload_bytes_async` (`0` `hipMalloc`/`hipFree`), retiring any undersized
    /// prior `HipBuffer<u8>` through `keepalive_ring` before allocating a `4096`-byte-aligned buffer
    /// with `12.5%` growth headroom.
    ///
    /// Used by: `crate::runtime` (`linear_executor`, `funnel_executor`, `embedding_executor`, `moe_executor`)
    /// and GPU stream parity tests.
    /// Calls: `Self::select_or_hit_cold_staging_slot`, `Self::retain_until_stream_complete_inner`,
    /// `HipBuffer::alloc_raw`, and `HipBackend::upload_bytes_async`.
    pub fn stage_cold_host_slice(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        tag: (u64, u32, u64),
        host_bytes: &[u8],
    ) -> Result<(*const c_void, bool), String> {
        let (slot_idx, is_hit) = self.select_or_hit_cold_staging_slot(tag, host_bytes.len());
        if is_hit {
            if let Some(ref b) = self.cold_staging_slots[slot_idx].buf {
                return Ok((b.as_raw_ptr() as *const c_void, true));
            }
        }

        let need = host_bytes.len().max(64);
        let need_realloc = match self.cold_staging_slots[slot_idx].buf {
            Some(ref b) => b.byte_len() < need,
            None => true,
        };
        if need_realloc {
            if let Some(old_buf) = self.cold_staging_slots[slot_idx].buf.take() {
                Self::retain_until_stream_complete_inner(
                    &mut self.keepalive_ring,
                    &mut self.free_keepalive_events,
                    &mut self.keepalive_enqueued_total,
                    &mut self.keepalive_drained_total,
                    &hip.api,
                    stream,
                    old_buf,
                );
                self.cold_staging_retirements = self.cold_staging_retirements.saturating_add(1);
            } else {
                Self::drain_completed_keepalive_inner(
                    &mut self.keepalive_ring,
                    &mut self.free_keepalive_events,
                    &mut self.keepalive_drained_total,
                );
            }
            let alloc_bytes = need.saturating_add(need >> 3).div_ceil(4096).max(1) * 4096;
            let b = HipBuffer::<u8>::alloc_raw(&hip.api, alloc_bytes)?;
            self.cold_staging_allocs = self.cold_staging_allocs.saturating_add(1);
            self.cold_staging_slots[slot_idx].cap_bytes = b.byte_len();
            self.cold_staging_slots[slot_idx].buf = Some(b);
        }

        let dst_ptr = self.cold_staging_slots[slot_idx]
            .buf
            .as_ref()
            .unwrap()
            .as_raw_ptr();
        hip.upload_bytes_async(dst_ptr, host_bytes, stream)?;
        self.cold_staging_slots[slot_idx].tag = tag;
        self.cold_staging_slots[slot_idx].byte_len = host_bytes.len();
        self.cold_staging_uploads = self.cold_staging_uploads.saturating_add(1);
        Ok((dst_ptr as *const c_void, false))
    }

    /// Evict all occupied `ColdStagingSlot` buffers cleanly onto `stream`'s `keepalive_ring`.
    ///
    /// Used by: Callers reclaiming cold-staging `VRAM` without stalling `stream`.
    /// Calls: `Self::retain_until_stream_complete_inner`.
    pub fn evict_cold_staging(&mut self, hip: &HipBackend, stream: *mut c_void) {
        for slot in &mut self.cold_staging_slots {
            slot.tag = (0, 0, 0);
            slot.byte_len = 0;
            slot.cap_bytes = 0;
            if let Some(old_buf) = slot.buf.take() {
                Self::retain_until_stream_complete_inner(
                    &mut self.keepalive_ring,
                    &mut self.free_keepalive_events,
                    &mut self.keepalive_enqueued_total,
                    &mut self.keepalive_drained_total,
                    &hip.api,
                    stream,
                    old_buf,
                );
                self.cold_staging_retirements = self.cold_staging_retirements.saturating_add(1);
            }
        }
    }

    /// Ensure `slot` holds a `HipBuffer<u8>` of at least `bytes.max(64)` bytes, retiring any smaller
    /// prior buffer into `keepalive_ring` on `stream` before allocating the replacement so asynchronous
    /// kernels already running on `stream` never encounter premature `hipFree`.
    ///
    /// Used by: `ensure_act_nat`, `ensure_act_h64`, `ensure_x_h64_f32`, `ensure_c_acc`,
    /// `ensure_funnel_row_err`, and `ensure_funnel_buffers`.
    /// Calls: `Self::retain_until_stream_complete_inner`, `Self::drain_completed_keepalive_inner`,
    /// and `HipBuffer::alloc_raw`.
    #[allow(clippy::too_many_arguments)]
    fn ensure_buf_slot(
        slot: &mut Option<HipBuffer<u8>>,
        keepalive_ring: &mut VecDeque<(HipEvent, Box<dyn Any + Send + Sync>)>,
        free_keepalive_events: &mut Vec<HipEvent>,
        keepalive_enqueued_total: &mut u64,
        keepalive_drained_total: &mut u64,
        hip_api: &Arc<HipApi>,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        let need = bytes.max(64);
        if let Some(ref mut b) = *slot {
            if b.byte_len() >= need {
                return Ok(b.as_raw_ptr());
            }
        }
        if let Some(old_buf) = slot.take() {
            Self::retain_until_stream_complete_inner(
                keepalive_ring,
                free_keepalive_events,
                keepalive_enqueued_total,
                keepalive_drained_total,
                hip_api,
                stream,
                old_buf,
            );
        } else {
            Self::drain_completed_keepalive_inner(
                keepalive_ring,
                free_keepalive_events,
                keepalive_drained_total,
            );
        }
        let b = HipBuffer::<u8>::alloc_raw(hip_api, need)?;
        let p = b.as_raw_ptr();
        *slot = Some(b);
        Ok(p)
    }

    /// Ensure natural-domain quantized activation tile buffer (`act_nat_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime` (`linear_executor`).
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_act_nat(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.act_nat_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure strided linear chunk output scratch buffer (`strided_y_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `Lsi4Runtime::exec_linear_strided_desc`.
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_strided_y(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.strided_y_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure `H_64`-domain quantized activation tile buffer (`act_h64_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime` (`linear_executor`).
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_act_h64(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.act_h64_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure `H_64`-rotated 32-bit float activation buffer (`x_h64_f32_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime` (`linear_executor`).
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_x_h64_f32(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.x_h64_f32_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure `Split-K` / multi-plane `f32` accumulator buffer (`c_acc_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime` (`linear_executor`, `funnel_executor`) and stream parity tests.
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_c_acc(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.c_acc_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure `ExactFunnel` row-error envelope scratch buffer (`funnel_row_err_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime` (`funnel_executor`).
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_funnel_row_err(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.funnel_row_err_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure all four `ExactFunnel` token L2-norm, maximum lower-bound, survivor-index, and
    /// survivor-count scratch buffers are sized for `(n_tokens, max_surv_cap)` on `stream`.
    ///
    /// Used by: `crate::runtime` (`funnel_executor`).
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_funnel_buffers(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        n_tokens: usize,
        max_surv_cap: usize,
    ) -> Result<(*mut c_void, *mut c_void, *mut c_void, *mut c_void), String> {
        let xn = Self::ensure_buf_slot(
            &mut self.funnel_xn_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            (n_tokens * 4).max(16),
        )?;
        let mlb = Self::ensure_buf_slot(
            &mut self.funnel_mlb_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            (n_tokens * 4).max(16),
        )?;
        let si = Self::ensure_buf_slot(
            &mut self.funnel_si_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            (n_tokens * max_surv_cap * 4).max(16),
        )?;
        let ns = Self::ensure_buf_slot(
            &mut self.funnel_ns_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            (n_tokens * 4).max(16),
        )?;
        Ok((xn, mlb, si, ns))
    }

    /// Ensure the self-resetting multi-workgroup `N = 1` `ExactFunnel` Pass-2 scratch buffers
    /// (`wg_partials`: `64 * 4 = 256` bytes, `wg_done_counter`: `4` bytes) are allocated and
    /// zero-initialized once on `stream`, returning `(wg_partials_ptr, wg_done_counter_ptr)`.
    ///
    /// Exactness: Zeroes both buffers via `HipBackend::memset_zero_async` and synchronizes once
    /// only on initial allocation (`0` telemetry sync increments). Because
    /// `lsi4_exact_funnel_norm_max_mark_n1_f32` atomically self-resets `wg_done_counter[0] = 0` at
    /// `done == G`, steady-state token launches and HIP-Graph capture/replay incur `0`
    /// `hipMemsetAsync` launches and `0` host synchronizations.
    ///
    /// Used by: `crate::runtime::funnel_executor` and `Self::funnel_n1_wg_ptrs`.
    /// Calls: `Self::ensure_buf_slot`, `HipBackend::memset_zero_async`, and
    /// `HipApi::{stream_synchronize, device_synchronize}`.
    pub fn ensure_funnel_n1_wg_ws(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
    ) -> Result<(*mut c_void, *mut c_void), String> {
        const WG_PARTIALS_BYTES: usize = 64 * 4;
        const WG_DONE_COUNTER_BYTES: usize = 4;
        if let (Some(ref partials), Some(ref done)) =
            (&self.funnel_wg_partials_buf, &self.funnel_wg_done_buf)
        {
            if partials.byte_len() >= WG_PARTIALS_BYTES
                && done.byte_len() >= WG_DONE_COUNTER_BYTES
            {
                return Ok((partials.as_raw_ptr(), done.as_raw_ptr()));
            }
        }
        let partials_ptr = Self::ensure_buf_slot(
            &mut self.funnel_wg_partials_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            WG_PARTIALS_BYTES,
        )?;
        let done_ptr = Self::ensure_buf_slot(
            &mut self.funnel_wg_done_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            WG_DONE_COUNTER_BYTES,
        )?;
        hip.memset_zero_async(partials_ptr, WG_PARTIALS_BYTES, stream)?;
        hip.memset_zero_async(done_ptr, WG_DONE_COUNTER_BYTES, stream)?;
        let sync_rc = if !stream.is_null() {
            if let Some(f) = hip.api.stream_synchronize {
                unsafe { f(stream) }
            } else {
                unsafe { (hip.api.device_synchronize)() }
            }
        } else {
            unsafe { (hip.api.device_synchronize)() }
        };
        if sync_rc != 0 {
            return Err(format!(
                "ensure_funnel_n1_wg_ws initial zero-init synchronize failed: rc={}",
                sync_rc
            ));
        }
        Ok((partials_ptr, done_ptr))
    }

    /// Ensure convolution `im2col` patch buffer (`conv_col_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_conv_col(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.conv_col_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure convolution grouped GEMM output buffer (`conv_nhwc_buf`) has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_conv_nhwc(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.conv_nhwc_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure convolution temporary staging / per-group output slice buffer (`conv_group_tmp_buf`)
    /// has at least `bytes` on `stream`.
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::ensure_buf_slot`.
    pub(crate) fn ensure_conv_group_tmp(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        bytes: usize,
    ) -> Result<*mut c_void, String> {
        Self::ensure_buf_slot(
            &mut self.conv_group_tmp_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            bytes,
        )
    }

    /// Ensure cached grouped-convolution route index table (`conv_group_ids_buf`) holds `[0..g]`
    /// repeated `bs` times per group (`g * bs` `i32` entries), uploading from host ONLY when
    /// `(g, bs) != self.conv_group_ids_tag` or capacity grows (`0` steady-state `H2D` copies and
    /// `0` host stream synchronizations).
    ///
    /// Used by: `crate::runtime::conv_executor`.
    /// Calls: `Self::ensure_buf_slot`, `HipBackend::upload_bytes_async`, and
    /// `Self::retain_until_stream_complete_inner`.
    pub(crate) fn ensure_conv_group_ids(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
        g: u32,
        bs: u32,
    ) -> Result<*const c_void, String> {
        let total = (g as usize)
            .checked_mul(bs as usize)
            .ok_or_else(|| "conv group_ids length overflow".to_string())?;
        let need_bytes = total
            .checked_mul(4)
            .ok_or_else(|| "conv group_ids byte length overflow".to_string())?;
        if self.conv_group_ids_tag == (g, bs) {
            if let Some(ref b) = self.conv_group_ids_buf {
                if b.byte_len() >= need_bytes.max(64) {
                    return Ok(b.as_raw_ptr() as *const c_void);
                }
            }
        }
        let dst_ptr = Self::ensure_buf_slot(
            &mut self.conv_group_ids_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            need_bytes,
        )?;
        let mut host_ids = Vec::<i32>::with_capacity(total);
        for grp in 0..g {
            host_ids.resize(host_ids.len() + (bs as usize), grp as i32);
        }
        let host_bytes: &[u8] =
            unsafe { std::slice::from_raw_parts(host_ids.as_ptr() as *const u8, need_bytes) };
        hip.upload_bytes_async(dst_ptr, host_bytes, stream)?;
        Self::retain_until_stream_complete_inner(
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            host_ids,
        );
        self.conv_group_ids_tag = (g, bs);
        Ok(dst_ptr as *const c_void)
    }

    /// Return `(wg_partials_ptr, wg_done_counter_ptr)` if the `N = 1` multi-workgroup
    /// `ExactFunnel` Pass-2 scratch buffers have already been allocated on this workspace.
    ///
    /// Used by: `crate::runtime::funnel_executor` and stream workspace unit/integration checks.
    /// Calls: `HipBuffer::as_raw_ptr`.
    pub fn funnel_n1_wg_ptrs(&self) -> Option<(*mut c_void, *mut c_void)> {
        match (&self.funnel_wg_partials_buf, &self.funnel_wg_done_buf) {
            (Some(partials), Some(done)) => Some((partials.as_raw_ptr(), done.as_raw_ptr())),
            _ => None,
        }
    }

    /// Ensure the self-resetting `grid_z` Split-K workspace (`263,168` bytes = `256` `u32` arrival counters
    /// + `4096 * 4 * 4` `u64` sticky partials) is allocated and zero-initialized once on `stream`.
    ///
    /// Exactness: Zeroes the buffer via `HipBackend::memset_zero_async` only on initial allocation so steady-state
    /// decode and HIP-Graph capture/replay incur zero `hipMemsetAsync` launches (`sk_cnt` self-resets to `0`).
    ///
    /// Used by: `crate::runtime` (`linear_executor`).
    /// Calls: `Self::ensure_buf_slot` and `HipBackend::memset_zero_async`.
    #[allow(dead_code)]
    pub(crate) fn ensure_dyadic_sk_ws(
        &mut self,
        hip: &HipBackend,
        stream: *mut c_void,
    ) -> Result<*mut c_void, String> {
        const DYADIC_SK_WS_BYTES: usize = 65_792 * 4;
        if let Some(ref b) = self.dyadic_sk_buf {
            if b.byte_len() >= DYADIC_SK_WS_BYTES {
                return Ok(b.as_raw_ptr());
            }
        }
        let ptr = Self::ensure_buf_slot(
            &mut self.dyadic_sk_buf,
            &mut self.keepalive_ring,
            &mut self.free_keepalive_events,
            &mut self.keepalive_enqueued_total,
            &mut self.keepalive_drained_total,
            &hip.api,
            stream,
            DYADIC_SK_WS_BYTES,
        )?;
        hip.memset_zero_async(ptr, DYADIC_SK_WS_BYTES, stream)?;
        Ok(ptr)
    }
}

impl Drop for HipStreamExecWorkspace {
    /// Synchronize the HIP device if in-flight keepalive events remain in `keepalive_ring`, then clear
    /// all retained device allocations before dropping scratch buffers.
    ///
    /// Used by: Rust `Drop` glue when `HipBackend` drains `stream_workspaces`.
    /// Calls: `HipEvent::api_arc`, `HipApi::device_synchronize`, and `VecDeque::clear`.
    fn drop(&mut self) {
        if let Some((front_ev, _)) = self.keepalive_ring.front() {
            let api = Arc::clone(front_ev.api_arc());
            unsafe {
                let _ = (api.device_synchronize)();
            }
            self.keepalive_ring.clear();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicUsize, Ordering};

    /// Verify offline on CPU (`0` GPU calls) that `ActCacheState::step_seq` advances monotonically
    /// on initial miss, preserves the active `step_seq` across disjoint sibling slots (`Q -> K -> V`),
    /// advances on slot repetition (`ABA` protection when the identical `x_ptr` is reused in the next
    /// forward step), advances on `invalidate_act_cache`, and wraps safely past `u64::MAX` to `1`.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `HipStreamExecWorkspace::{match_or_begin_act_cache, invalidate_act_cache, peek_step_seq_for_act_cache}`.
    #[test]
    fn test_act_cache_monotonic_step_seq_and_aba_slot_repetition() {
        let mut ws = HipStreamExecWorkspace::default();
        assert_eq!(ws.act_cache.step_seq, 0);

        // Step 1: Q (slot 0), K (slot 1), V (slot 2) sharing x_ptr = 0xDEAD_0000
        let (hit_q1, seq_q1) =
            ws.match_or_begin_act_cache(7, 1 << 0, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0, 99, 0, 1);
        assert!(!hit_q1);
        assert_eq!(seq_q1, 1);
        assert_eq!(ws.act_cache.step_seq, 1);

        let (peek_k1, peek_seq_k1) =
            ws.peek_step_seq_for_act_cache(true, 7, 1 << 1, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0);
        assert!(peek_k1);
        assert_eq!(peek_seq_k1, 1);

        let (hit_k1, seq_k1) =
            ws.match_or_begin_act_cache(7, 1 << 1, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0, 99, 0, 1);
        assert!(hit_k1);
        assert_eq!(seq_k1, 1);

        let (hit_v1, seq_v1) =
            ws.match_or_begin_act_cache(7, 1 << 2, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0, 99, 0, 1);
        assert!(hit_v1);
        assert_eq!(seq_v1, 1);
        assert_eq!(ws.act_cache.seen_slots_mask, 0b111);

        // Step 2: Same x_ptr = 0xDEAD_0000 (ABA reuse!) re-entering Q (slot 0) must miss and advance step_seq -> 2.
        let (peek_q2, peek_seq_q2) =
            ws.peek_step_seq_for_act_cache(true, 7, 1 << 0, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0);
        assert!(!peek_q2);
        assert_eq!(peek_seq_q2, 2);

        let (hit_q2, seq_q2) =
            ws.match_or_begin_act_cache(7, 1 << 0, 0xDEAD_0000, 4, 128, 2, 0, true, 256, 0, 99, 0, 1);
        assert!(!hit_q2);
        assert_eq!(seq_q2, 2);
        assert_eq!(ws.act_cache.seen_slots_mask, 0b001);

        // Non-sibling layer invalidation advances step_seq -> 3 and clears group_id.
        let seq_inv = ws.invalidate_act_cache();
        assert_eq!(seq_inv, 3);
        assert_eq!(ws.act_cache.group_id, 0);
        assert_eq!(ws.act_cache.step_seq, 3);

        // Wraparound at u64::MAX skips 0 and lands on 1.
        ws.next_step_seq = u64::MAX;
        assert_eq!(ws.advance_step_seq(), 1);
    }

    /// Verify offline on CPU (`0` GPU calls) that `drain_fifo_front_while` enforces strict FIFO
    /// stream-completion ordering, drops resources in exact enqueue sequence, and recycles fence
    /// handles up to `max_pool`.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `drain_fifo_front_while`.
    #[test]
    fn test_keepalive_ring_fifo_retention_and_event_recycling() {
        struct DropRecorder {
            id: usize,
            log: Arc< std::sync::Mutex<Vec<usize>> >,
            live: Arc<AtomicUsize>,
        }
        impl Drop for DropRecorder {
            fn drop(&mut self) {
                self.log.lock().unwrap().push(self.id);
                self.live.fetch_sub(1, Ordering::SeqCst);
            }
        }

        let log = Arc::new(std::sync::Mutex::new(Vec::new()));
        let live = Arc::new(AtomicUsize::new(0));
        let mut ring: VecDeque<(u64, Box<dyn Any + Send + Sync>)> = VecDeque::new();
        let mut free_pool: Vec<u64> = Vec::new();

        for id in 1..=4usize {
            live.fetch_add(1, Ordering::SeqCst);
            ring.push_back((
                id as u64,
                Box::new(DropRecorder {
                    id,
                    log: Arc::clone(&log),
                    live: Arc::clone(&live),
                }),
            ));
        }

        // If GPU has only completed through fence 2 (even if predicate were true for 4), FIFO stops at 3.
        let drained1 = drain_fifo_front_while(&mut ring, &mut free_pool, 2, |&ev| ev <= 2 || ev == 4);
        assert_eq!(drained1, 2);
        assert_eq!(live.load(Ordering::SeqCst), 2);
        assert_eq!(*log.lock().unwrap(), vec![1, 2]);
        assert_eq!(free_pool, vec![1, 2]);

        // Once fence 3 completes, both 3 and 4 drain in order while free_pool caps at max_pool = 3.
        let drained2 = drain_fifo_front_while(&mut ring, &mut free_pool, 3, |&ev| ev <= 4);
        assert_eq!(drained2, 2);
        assert_eq!(live.load(Ordering::SeqCst), 0);
        assert_eq!(*log.lock().unwrap(), vec![1, 2, 3, 4]);
        assert_eq!(free_pool.len(), 3);
    }

    /// Verify offline on CPU (`0` GPU calls) `ColdStagingSlot` `(tensor_unique_id, expert_index, stream_sequence)`
    /// tag hit/miss semantics, partial-table (`2` of `8` slots) cross-step reuse without inflating peak
    /// slot count, full-table same-step multi-expert coexistence, and cross-step capacity reuse preference.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `HipStreamExecWorkspace::select_or_hit_cold_staging_slot`.
    #[test]
    fn test_cold_staging_slot_tag_hit_miss_and_step_reuse() {
        // Case A: Warm only 2 of 8 slots in step 10; steps 11..=14 must reuse slots 0..1 with 0 touches of slots 2..7.
        let mut ws_partial = HipStreamExecWorkspace::default();
        for eid in 0..2u32 {
            let (idx, hit) = ws_partial.select_or_hit_cold_staging_slot((0x1111, eid, 10), 2_048);
            assert!(!hit);
            assert_eq!(idx, eid as usize);
            ws_partial.cold_staging_slots[idx].tag = (0x1111, eid, 10);
            ws_partial.cold_staging_slots[idx].byte_len = 2_048;
            ws_partial.cold_staging_slots[idx].cap_bytes = 4_096;
        }
        for step in 11u64..=14u64 {
            let (idx, hit) =
                ws_partial.select_or_hit_cold_staging_slot((0x2222, (step as u32) % 5, step), 2_048);
            assert!(!hit);
            assert!(
                idx < 2,
                "expected reuse of warmed slots 0..1 instead of allocating slot {}",
                idx
            );
            ws_partial.cold_staging_slots[idx].tag = (0x2222, (step as u32) % 5, step);
            ws_partial.cold_staging_slots[idx].byte_len = 2_048;
        }
        for unalloc_idx in 2..NUM_COLD_STAGING_SLOTS {
            assert_eq!(ws_partial.cold_staging_slots[unalloc_idx].cap_bytes, 0);
        }

        // Case B: Populate all 8 slots in step 1 with varying capacities.
        let mut ws = HipStreamExecWorkspace::default();
        for eid in 0..(NUM_COLD_STAGING_SLOTS as u32) {
            let cap = if eid == 5 { 65_536 } else { 4_096 };
            let (idx, hit) = ws.select_or_hit_cold_staging_slot((0xABCD, eid, 1), 2_048);
            assert!(!hit);
            assert_eq!(idx, eid as usize);
            ws.cold_staging_slots[idx].tag = (0xABCD, eid, 1);
            ws.cold_staging_slots[idx].byte_len = 2_048;
            ws.cold_staging_slots[idx].cap_bytes = cap;
        }

        // Exact (tensor_unique_id, expert_index, stream_sequence) repeat in step 1 hits with 0 uploads.
        let (hit_idx, is_hit) = ws.select_or_hit_cold_staging_slot((0xABCD, 3, 1), 2_048);
        assert!(is_hit);
        assert_eq!(hit_idx, 3);
        assert_eq!(ws.cold_staging_hits, 1);

        // Different expert_index or different byte_len or stream_sequence == 0 must miss.
        let (_, miss_len) = ws.select_or_hit_cold_staging_slot((0xABCD, 3, 1), 1_024);
        assert!(!miss_len);
        let (_, miss_zero_seq) = ws.select_or_hit_cold_staging_slot((0xABCD, 3, 0), 2_048);
        assert!(!miss_zero_seq);

        // Step 2 requesting 32,768 bytes selects slot 5 (cap 65,536 >= 32,768 from prior step 1) to avoid realloc!
        let (reused_idx, hit_step2) = ws.select_or_hit_cold_staging_slot((0xBEEF, 7, 2), 32_768);
        assert!(!hit_step2);
        assert_eq!(reused_idx, 5);
    }
}
