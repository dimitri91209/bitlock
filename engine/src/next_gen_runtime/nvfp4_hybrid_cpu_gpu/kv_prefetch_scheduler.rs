// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic overlapped KV-prefix prefetch staging-pool scheduler
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/kv_prefetch_scheduler.rs`).
//!
//! Ported from the synchronization contract in `Strata-orig/docs/KV_PREFETCH.md` using pure Rust
//! `std` integer epochs (zero CUDA/HIP/Linux syscalls, zero float math, zero extra KV buffers).
//!
//! Reuses a single shared staging pool across attention layers during prefill:
//! - A **release epoch** protects the staging pool's last compute reader before the next upload
//!   can overwrite it.
//! - A **ready epoch** orders the attention consumer after the transfer stream completes the
//!   layer's prefix upload.
//! - Early returns, cancellation, relayout, and teardown **must** drain any in-flight upload so
//!   borrowed expert slots and staging buffers are never overwritten prematurely.
//!
//! Used by: hybrid prefill executor (`nvfp4_hybrid_cpu_gpu`).
//! Calls: pure `std` integer state tracking only.

/// Single-layer QSA host-overflow staging buffer capacity for `NVFP4` SoA `148 B/head`
/// (`2,048` selected tokens × `592 B/tok/layer` = `1,212,416 B` ≈ `1.16 MiB`, `§5.3`).
pub const QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES: usize = 2_048 * 592;

/// Lifecycle state of the single shared KV-prefix staging pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KvPrefetchState {
    /// Staging pool is idle and ready to accept a new layer upload.
    Idle,
    /// An upload for `layer_idx` has been submitted on the transfer stream and awaits `ready_epoch`.
    UploadInFlight {
        layer_idx: usize,
        ready_epoch: u64,
        byte_len: usize,
    },
    /// `layer_idx`'s upload completed and is currently bound for compute consumption.
    ReadyForConsumer {
        layer_idx: usize,
        ready_epoch: u64,
        byte_len: usize,
    },
    /// Compute finished reading `layer_idx`; awaiting `release_epoch` before staging reuse.
    ConsumerDoneAwaitingRelease {
        layer_idx: usize,
        release_epoch: u64,
    },
}

/// Errors returned by [`KvPrefetchScheduler`] when ordering invariants are violated.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum KvPrefetchError {
    ZeroBytes,
    StagingCapacityExceeded { requested_bytes: usize, capacity_bytes: usize },
    StagingBusy { state: KvPrefetchState },
    NoMatchingInFlightUpload { expected_layer: usize, actual_state: KvPrefetchState },
    LayerNotReady { expected_layer: usize, actual_state: KvPrefetchState },
    LayerNotReleased { expected_layer: usize, actual_state: KvPrefetchState },
    BackendFailure(String),
}

impl core::fmt::Display for KvPrefetchError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::ZeroBytes => write!(f, "KV prefetch upload requires byte_len > 0"),
            Self::StagingCapacityExceeded {
                requested_bytes,
                capacity_bytes,
            } => write!(
                f,
                "KV prefetch request {requested_bytes} B exceeds staging pool capacity {capacity_bytes} B"
            ),
            Self::StagingBusy { state } => {
                write!(f, "KV prefetch staging pool is busy in state {state:?}")
            }
            Self::NoMatchingInFlightUpload {
                expected_layer,
                actual_state,
            } => write!(
                f,
                "KV prefetch expected in-flight upload for layer {expected_layer}, found {actual_state:?}"
            ),
            Self::LayerNotReady {
                expected_layer,
                actual_state,
            } => write!(
                f,
                "KV prefetch expected ready buffer for layer {expected_layer}, found {actual_state:?}"
            ),
            Self::LayerNotReleased {
                expected_layer,
                actual_state,
            } => write!(
                f,
                "KV prefetch expected consumer release for layer {expected_layer}, found {actual_state:?}"
            ),
            Self::BackendFailure(msg) => write!(f, "KV prefetch backend failure: {msg}"),
        }
    }
}

impl std::error::Error for KvPrefetchError {}

/// Portable transfer-stream contract backing [`KvPrefetchScheduler`].
///
/// Implementations may wrap Vulkan timeline semaphores / transfer queues or deterministic mocks
/// for CPU-only testing.
pub trait KvPrefetchBackend {
    /// Wait until the compute stream has finished reading the buffer tagged by `release_epoch`,
    /// then enqueue an async upload of `byte_len` bytes for `layer_idx` into the shared staging
    /// pool and return the transfer stream's completion `ready_epoch`.
    fn submit_kv_upload(
        &mut self,
        layer_idx: usize,
        byte_len: usize,
        wait_release_epoch: Option<u64>,
    ) -> Result<u64, String>;

    /// Ensure the compute stream waits for `ready_epoch` before reading the staging buffer.
    fn await_kv_ready(&mut self, layer_idx: usize, ready_epoch: u64) -> Result<(), String>;

    /// Record a release marker on the compute stream once `layer_idx`'s attention consumer finishes
    /// reading the staging buffer, returning `release_epoch`.
    fn record_consumer_release(&mut self, layer_idx: usize) -> Result<u64, String>;

    /// Synchronously drain all pending uploads (used on early return, cancel, relayout, and drop).
    fn drain_pending_uploads(&mut self) -> Result<(), String>;
}

/// Exact integer diagnostics collected by [`KvPrefetchScheduler`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct KvPrefetchStats {
    pub uploads_submitted: u64,
    pub uploads_completed: u64,
    pub drains_executed: u64,
    pub total_bytes_uploaded: u64,
}

/// Single-staging-pool epoch-fenced KV-prefix prefetch coordinator.
///
/// Enforces the exact ordering contract:
/// `submit(layer L)` -> `await_ready(layer L)` -> `release(layer L)` -> `submit(layer L+1)`
/// where `submit(layer L+1)` passes `wait_release_epoch = Some(release_epoch_of_L)` so the
/// transfer stream never clobbers a staging buffer still being read by compute.
pub struct KvPrefetchScheduler {
    enabled: bool,
    staging_capacity_bytes: usize,
    state: KvPrefetchState,
    last_release_epoch: Option<u64>,
    stats: KvPrefetchStats,
}

impl KvPrefetchScheduler {
    /// Construct a new scheduler reusing a single staging pool of `staging_capacity_bytes`.
    pub fn new(enabled: bool, staging_capacity_bytes: usize) -> Self {
        Self {
            enabled,
            staging_capacity_bytes,
            state: KvPrefetchState::Idle,
            last_release_epoch: None,
            stats: KvPrefetchStats::default(),
        }
    }

    /// Construct a scheduler sized for the default QSA `NVFP4` SoA overflow staging buffer
    /// ([`QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES`] = `2,048 * 592 B`).
    #[inline]
    pub fn with_default_qwen4_staging(enabled: bool) -> Self {
        Self::new(enabled, QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES)
    }

    #[inline]
    pub fn is_enabled(&self) -> bool {
        self.enabled
    }

    #[inline]
    pub fn staging_capacity_bytes(&self) -> usize {
        self.staging_capacity_bytes
    }

    #[inline]
    pub fn state(&self) -> KvPrefetchState {
        self.state
    }

    #[inline]
    pub fn stats(&self) -> KvPrefetchStats {
        self.stats
    }

    #[inline]
    pub fn has_pending_work(&self) -> bool {
        !matches!(self.state, KvPrefetchState::Idle)
    }

    /// Return the layer index currently holding or awaiting the staging pool, if any.
    #[inline]
    pub fn active_layer(&self) -> Option<usize> {
        match self.state {
            KvPrefetchState::Idle => None,
            KvPrefetchState::UploadInFlight { layer_idx, .. }
            | KvPrefetchState::ReadyForConsumer { layer_idx, .. }
            | KvPrefetchState::ConsumerDoneAwaitingRelease { layer_idx, .. } => Some(layer_idx),
        }
    }

    /// Return `true` when `layer_idx` has completed upload and is ready for compute consumption.
    #[inline]
    pub fn is_layer_ready(&self, layer_idx: usize) -> bool {
        matches!(
            self.state,
            KvPrefetchState::ReadyForConsumer {
                layer_idx: active_layer,
                ..
            } if active_layer == layer_idx
        )
    }

    /// Enqueue the prefix upload for `layer_idx` into the shared staging pool.
    ///
    /// When `enabled == true`, this can be issued while the previous layer is still running
    /// non-KV compute, gated on `last_release_epoch`.
    pub fn enqueue_layer_upload<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
        byte_len: usize,
    ) -> Result<u64, KvPrefetchError> {
        if byte_len == 0 {
            return Err(KvPrefetchError::ZeroBytes);
        }
        if byte_len > self.staging_capacity_bytes {
            return Err(KvPrefetchError::StagingCapacityExceeded {
                requested_bytes: byte_len,
                capacity_bytes: self.staging_capacity_bytes,
            });
        }

        let wait_release_epoch = match self.state {
            KvPrefetchState::Idle => self.last_release_epoch,
            KvPrefetchState::ConsumerDoneAwaitingRelease { release_epoch, .. } => {
                Some(release_epoch)
            }
            other => return Err(KvPrefetchError::StagingBusy { state: other }),
        };

        let ready_epoch = backend
            .submit_kv_upload(layer_idx, byte_len, wait_release_epoch)
            .map_err(KvPrefetchError::BackendFailure)?;
        self.state = KvPrefetchState::UploadInFlight {
            layer_idx,
            ready_epoch,
            byte_len,
        };
        self.stats.uploads_submitted = self.stats.uploads_submitted.saturating_add(1);
        self.stats.total_bytes_uploaded = self
            .stats
            .total_bytes_uploaded
            .saturating_add(byte_len as u64);
        Ok(ready_epoch)
    }

    /// Wait for `layer_idx`'s in-flight upload to become visible to the attention consumer.
    pub fn acquire_layer_ready<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
    ) -> Result<usize, KvPrefetchError> {
        let (ready_epoch, byte_len) = match self.state {
            KvPrefetchState::UploadInFlight {
                layer_idx: active_layer,
                ready_epoch,
                byte_len,
            } if active_layer == layer_idx => (ready_epoch, byte_len),
            other => {
                return Err(KvPrefetchError::NoMatchingInFlightUpload {
                    expected_layer: layer_idx,
                    actual_state: other,
                });
            }
        };

        backend
            .await_kv_ready(layer_idx, ready_epoch)
            .map_err(KvPrefetchError::BackendFailure)?;
        self.state = KvPrefetchState::ReadyForConsumer {
            layer_idx,
            ready_epoch,
            byte_len,
        };
        self.stats.uploads_completed = self.stats.uploads_completed.saturating_add(1);
        Ok(byte_len)
    }

    /// Record completion of `layer_idx`'s attention consumer so the next upload can wait on the
    /// returned `release_epoch` before reusing the staging pool.
    pub fn release_layer_consumer<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
        layer_idx: usize,
    ) -> Result<u64, KvPrefetchError> {
        match self.state {
            KvPrefetchState::ReadyForConsumer {
                layer_idx: active_layer,
                ..
            } if active_layer == layer_idx => {}
            other => {
                return Err(KvPrefetchError::LayerNotReady {
                    expected_layer: layer_idx,
                    actual_state: other,
                });
            }
        }

        let release_epoch = backend
            .record_consumer_release(layer_idx)
            .map_err(KvPrefetchError::BackendFailure)?;
        self.last_release_epoch = Some(release_epoch);
        self.state = KvPrefetchState::ConsumerDoneAwaitingRelease {
            layer_idx,
            release_epoch,
        };
        Ok(release_epoch)
    }

    /// Drain all pending uploads and reset the scheduler to [`KvPrefetchState::Idle`].
    ///
    /// Must be called on early returns, cancellation, KV cache relayout, and engine shutdown so
    /// borrowed expert slots and staging memory are never reclaimed while a copy is active.
    pub fn drain_and_reset<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<(), KvPrefetchError> {
        if matches!(self.state, KvPrefetchState::Idle) && self.last_release_epoch.is_none() {
            return Ok(());
        }
        backend
            .drain_pending_uploads()
            .map_err(KvPrefetchError::BackendFailure)?;
        self.state = KvPrefetchState::Idle;
        self.last_release_epoch = None;
        self.stats.drains_executed = self.stats.drains_executed.saturating_add(1);
        Ok(())
    }

    /// Drain any pending upload or tracked release epoch on rollback/cancellation, returning
    /// `Ok(true)` if a backend drain executed or `Ok(false)` if the pool was already clean.
    pub fn rollback_and_drain<B: KvPrefetchBackend>(
        &mut self,
        backend: &mut B,
    ) -> Result<bool, KvPrefetchError> {
        if matches!(self.state, KvPrefetchState::Idle) && self.last_release_epoch.is_none() {
            return Ok(false);
        }
        self.drain_and_reset(backend)?;
        Ok(true)
    }

    /// Return the release epoch recorded when `layer_idx` finished consuming, if still tracked.
    pub fn release_epoch_for_layer(&self, layer_idx: usize) -> Option<u64> {
        match self.state {
            KvPrefetchState::ConsumerDoneAwaitingRelease {
                layer_idx: active_layer,
                release_epoch,
            } if active_layer == layer_idx => Some(release_epoch),
            _ => None,
        }
    }
}

/// Pure-integer synchronous [`KvPrefetchBackend`] assigning strictly monotonic `u64` epochs.
///
/// Used when no asynchronous transfer queue is attached (e.g., synchronous host-staging paths or
/// deterministic unit tests). Performs zero allocations, zero syscalls, and zero float arithmetic.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct MonotonicEpochPrefetchBackend {
    next_epoch: u64,
    last_waited_release_epoch: Option<u64>,
    last_drained_epoch: Option<u64>,
    drain_count: u64,
}

impl MonotonicEpochPrefetchBackend {
    /// Construct a fresh synchronous epoch tracker starting at epoch `0`.
    #[inline]
    pub const fn new() -> Self {
        Self {
            next_epoch: 0,
            last_waited_release_epoch: None,
            last_drained_epoch: None,
            drain_count: 0,
        }
    }

    /// Highest epoch issued so far.
    #[inline]
    pub const fn current_epoch(&self) -> u64 {
        self.next_epoch
    }

    /// Last consumer release epoch observed by `submit_kv_upload`.
    #[inline]
    pub const fn last_waited_release_epoch(&self) -> Option<u64> {
        self.last_waited_release_epoch
    }

    /// Epoch value at which the most recent `drain_pending_uploads` completed.
    #[inline]
    pub const fn last_drained_epoch(&self) -> Option<u64> {
        self.last_drained_epoch
    }

    /// Total number of drains executed by this backend.
    #[inline]
    pub const fn drain_count(&self) -> u64 {
        self.drain_count
    }

    #[inline]
    fn allocate_epoch(&mut self) -> Result<u64, String> {
        let next = self
            .next_epoch
            .checked_add(1)
            .ok_or_else(|| "KV prefetch epoch counter exhausted u64::MAX".to_string())?;
        self.next_epoch = next;
        Ok(next)
    }
}

impl KvPrefetchBackend for MonotonicEpochPrefetchBackend {
    fn submit_kv_upload(
        &mut self,
        _layer_idx: usize,
        _byte_len: usize,
        wait_release_epoch: Option<u64>,
    ) -> Result<u64, String> {
        self.last_waited_release_epoch = wait_release_epoch;
        self.allocate_epoch()
    }

    fn await_kv_ready(&mut self, _layer_idx: usize, ready_epoch: u64) -> Result<(), String> {
        if ready_epoch > self.next_epoch {
            return Err(format!(
                "KV prefetch await epoch {ready_epoch} exceeds issued epoch {}",
                self.next_epoch
            ));
        }
        Ok(())
    }

    fn record_consumer_release(&mut self, _layer_idx: usize) -> Result<u64, String> {
        self.allocate_epoch()
    }

    fn drain_pending_uploads(&mut self) -> Result<(), String> {
        self.last_drained_epoch = Some(self.next_epoch);
        self.drain_count = self.drain_count.saturating_add(1);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[derive(Default)]
    struct MockKvPrefetchBackend {
        next_epoch: u64,
        events: Vec<String>,
        fail_next_submit: bool,
    }

    impl KvPrefetchBackend for MockKvPrefetchBackend {
        fn submit_kv_upload(
            &mut self,
            layer_idx: usize,
            byte_len: usize,
            wait_release_epoch: Option<u64>,
        ) -> Result<u64, String> {
            if self.fail_next_submit {
                self.fail_next_submit = false;
                return Err("injected submit error".to_string());
            }
            self.next_epoch += 1;
            let ep = self.next_epoch;
            self.events.push(format!(
                "submit:l={layer_idx}:b={byte_len}:wait={wait_release_epoch:?}:ready={ep}"
            ));
            Ok(ep)
        }

        fn await_kv_ready(&mut self, layer_idx: usize, ready_epoch: u64) -> Result<(), String> {
            self.events
                .push(format!("await:l={layer_idx}:ready={ready_epoch}"));
            Ok(())
        }

        fn record_consumer_release(&mut self, layer_idx: usize) -> Result<u64, String> {
            self.next_epoch += 1;
            let ep = self.next_epoch;
            self.events
                .push(format!("release:l={layer_idx}:rel={ep}"));
            Ok(ep)
        }

        fn drain_pending_uploads(&mut self) -> Result<(), String> {
            self.events.push("drain".to_string());
            Ok(())
        }
    }

    #[test]
    fn test_two_layer_epoch_handoff_orders_release_before_reuse() {
        let mut sched = KvPrefetchScheduler::new(true, 4096);
        let mut backend = MockKvPrefetchBackend::default();

        let r0 = sched.enqueue_layer_upload(&mut backend, 0, 1024).unwrap();
        assert_eq!(r0, 1);
        assert_eq!(sched.acquire_layer_ready(&mut backend, 0).unwrap(), 1024);
        let rel0 = sched.release_layer_consumer(&mut backend, 0).unwrap();
        assert_eq!(rel0, 2);
        assert_eq!(sched.release_epoch_for_layer(0), Some(2));

        // Next layer must explicitly wait on rel0 = 2 before overwriting the shared staging pool.
        let r1 = sched.enqueue_layer_upload(&mut backend, 1, 2048).unwrap();
        assert_eq!(r1, 3);
        assert_eq!(sched.acquire_layer_ready(&mut backend, 1).unwrap(), 2048);
        let rel1 = sched.release_layer_consumer(&mut backend, 1).unwrap();
        assert_eq!(rel1, 4);

        sched.drain_and_reset(&mut backend).unwrap();
        assert_eq!(sched.state(), KvPrefetchState::Idle);
        assert_eq!(
            sched.stats(),
            KvPrefetchStats {
                uploads_submitted: 2,
                uploads_completed: 2,
                drains_executed: 1,
                total_bytes_uploaded: 3072,
            }
        );
        assert_eq!(
            backend.events,
            vec![
                "submit:l=0:b=1024:wait=None:ready=1",
                "await:l=0:ready=1",
                "release:l=0:rel=2",
                "submit:l=1:b=2048:wait=Some(2):ready=3",
                "await:l=1:ready=3",
                "release:l=1:rel=4",
                "drain",
            ]
        );
    }

    #[test]
    fn test_rejects_overlap_overflow_and_drains_on_early_return() {
        let mut sched = KvPrefetchScheduler::new(true, 1024);
        let mut backend = MockKvPrefetchBackend::default();

        assert_eq!(
            sched.enqueue_layer_upload(&mut backend, 0, 0),
            Err(KvPrefetchError::ZeroBytes)
        );
        assert_eq!(
            sched.enqueue_layer_upload(&mut backend, 0, 2048),
            Err(KvPrefetchError::StagingCapacityExceeded {
                requested_bytes: 2048,
                capacity_bytes: 1024,
            })
        );

        let _ = sched.enqueue_layer_upload(&mut backend, 3, 512).unwrap();
        // Cannot enqueue another upload while layer 3 is in flight.
        assert!(matches!(
            sched.enqueue_layer_upload(&mut backend, 4, 256),
            Err(KvPrefetchError::StagingBusy { .. })
        ));
        // Wrong layer acquire fails without advancing state.
        assert!(matches!(
            sched.acquire_layer_ready(&mut backend, 4),
            Err(KvPrefetchError::NoMatchingInFlightUpload {
                expected_layer: 4,
                ..
            })
        ));
        // Early return drains in-flight copy cleanly.
        sched.drain_and_reset(&mut backend).unwrap();
        assert!(!sched.has_pending_work());
        // Calling drain again while idle is a no-op.
        sched.drain_and_reset(&mut backend).unwrap();
        assert_eq!(sched.stats().drains_executed, 1);

        // Backend error leaves state clean.
        backend.fail_next_submit = true;
        assert!(matches!(
            sched.enqueue_layer_upload(&mut backend, 5, 128),
            Err(KvPrefetchError::BackendFailure(_))
        ));
        assert_eq!(sched.state(), KvPrefetchState::Idle);
    }
}
