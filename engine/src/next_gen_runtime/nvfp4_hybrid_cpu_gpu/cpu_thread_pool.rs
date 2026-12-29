// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic persistent worker thread pool with fused two-phase (`gate_up -> down`) work-stealing
//! scheduling for hybrid NVFP4 CPU expert execution (`nvfp4_hybrid_cpu_gpu::cpu_thread_pool`).
//!
//! Ported from `01_deepseek_strata_nvfp4/src/kernels/cpu/nvfp4_modelopt_pool.cpp` (`Nvfp4CpuPool`)
//! with the following architecture invariants:
//! - Standard Rust `std` only (`std::thread`, `std::sync::{Arc, Condvar, Mutex}`,
//!   `std::sync::atomic`): zero `unsafe`, zero Linux-only `/sys` reads, zero OS affinity syscalls.
//! - Cache-line-aligned atomic counters (`#[repr(align(64))]`) eliminate false sharing across
//!   stealing workers during concurrent `gate_up` and `down` phases.
//! - Fused two-phase execution releases a job's `down` tiles immediately into `ready_jobs` as
//!   soon as its last `gate_up` tile completes (zero global barrier between Phase 1 and Phase 2).
//! - Panic-safe and deadlock-free: panics inside any worker task are caught, recorded in `failed`,
//!   unblock waiters on `ready_jobs`, and return `Err(String)` to the caller while preserving
//!   `done_cnt` completion accounting.
//! - Pure integer index arithmetic (`0` floating-point math anywhere).
//!
//! Used by: `hybrid_moe_scheduler`, CPU expert batch runners, and parity tests.
//! Calls: `super::cpu_caps::Nvfp4CpuCaps`.

use std::panic::{catch_unwind, AssertUnwindSafe};
use std::ptr;
use std::sync::atomic::{AtomicBool, AtomicIsize, AtomicPtr, AtomicUsize, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};

use super::cpu_caps::Nvfp4CpuCaps;

/// Default bounded spin iterations before a sleeping worker parks on the `Condvar`.
/// Keeps workers hot across consecutive MoE layers within a decode step (`0` futex wake stalls).
const DEFAULT_WORKER_SPIN_LIMIT: u32 = 2_000_000;

/// Cache-line-padded atomic `usize` to prevent false sharing between concurrent worker cores.
#[repr(align(64))]
struct CacheAlignedAtomicUsize(AtomicUsize);

impl CacheAlignedAtomicUsize {
    const fn new(val: usize) -> Self {
        Self(AtomicUsize::new(val))
    }
}

/// Active work descriptor executed across one generation of the persistent pool.
enum PoolWork {
    /// Single-phase parallel loop over `0..n_tasks`.
    ParallelFor {
        n_tasks: usize,
        task_fn: Arc<dyn Fn(usize) + Send + Sync>,
    },
    /// Fused two-phase MoE expert execution:
    /// Phase 1 runs `(job_idx, p1_tile_idx)` for `job_idx in 0..n_jobs`, `p1_tile_idx in 0..p1_tiles`.
    /// When a job finishes all `p1_tiles`, it publishes `job_idx` into `ready_jobs` so workers
    /// immediately steal `(job_idx, p2_tile_idx)` without waiting for unrelated jobs.
    FusedTwoPhase {
        n_jobs: usize,
        p1_tiles_per_job: usize,
        p2_tiles_per_job: usize,
        p1_fn: Arc<dyn Fn(usize, usize) + Send + Sync>,
        p2_fn: Arc<dyn Fn(usize, usize) + Send + Sync>,
        job_p1_remaining: Vec<CacheAlignedAtomicUsize>,
        ready_jobs: Vec<AtomicIsize>,
    },
}

/// Mutable wake/generation state guarded by `Condvar` solely for sleep/wakeup transitions.
struct WakeState {
    generation: u64,
    stop: bool,
}

/// Shared state owned by the handle and every persistent background worker thread.
struct SharedPoolState {
    wake_lock: Mutex<WakeState>,
    wake_cv: Condvar,
    gen_atomic: CacheAlignedAtomicUsize,
    next_p1_task: CacheAlignedAtomicUsize,
    next_p2_task: CacheAlignedAtomicUsize,
    next_ready_slot: CacheAlignedAtomicUsize,
    done_workers: CacheAlignedAtomicUsize,
    sleeping_workers: CacheAlignedAtomicUsize,
    active_work_ptr: AtomicPtr<PoolWork>,
    failed: AtomicBool,
    stop_atomic: AtomicBool,
    spin_limit: u32,
}

impl SharedPoolState {
    fn new(spin_limit: u32) -> Self {
        Self {
            wake_lock: Mutex::new(WakeState {
                generation: 0,
                stop: false,
            }),
            wake_cv: Condvar::new(),
            gen_atomic: CacheAlignedAtomicUsize::new(0),
            next_p1_task: CacheAlignedAtomicUsize::new(0),
            next_p2_task: CacheAlignedAtomicUsize::new(0),
            next_ready_slot: CacheAlignedAtomicUsize::new(0),
            done_workers: CacheAlignedAtomicUsize::new(0),
            sleeping_workers: CacheAlignedAtomicUsize::new(0),
            active_work_ptr: AtomicPtr::new(ptr::null_mut()),
            failed: AtomicBool::new(false),
            stop_atomic: AtomicBool::new(false),
            spin_limit,
        }
    }

    fn execute_active_work(&self, work: &PoolWork) {
        match work {
            PoolWork::ParallelFor { n_tasks, task_fn } => {
                let total = *n_tasks;
                loop {
                    if self.failed.load(Ordering::Acquire) {
                        break;
                    }
                    let idx = self.next_p1_task.0.fetch_add(1, Ordering::Relaxed);
                    if idx >= total {
                        break;
                    }
                    if catch_unwind(AssertUnwindSafe(|| task_fn(idx))).is_err() {
                        self.failed.store(true, Ordering::Release);
                        break;
                    }
                }
            }
            PoolWork::FusedTwoPhase {
                n_jobs,
                p1_tiles_per_job,
                p2_tiles_per_job,
                p1_fn,
                p2_fn,
                job_p1_remaining,
                ready_jobs,
            } => {
                let total_p1 = (*n_jobs).saturating_mul(*p1_tiles_per_job);
                let total_p2 = (*n_jobs).saturating_mul(*p2_tiles_per_job);

                // Phase 1: steal (job, p1_tile) pairs and publish job readiness on completion.
                if *p1_tiles_per_job > 0 {
                    let p1_tiles = *p1_tiles_per_job;
                    loop {
                        if self.failed.load(Ordering::Acquire) {
                            break;
                        }
                        let idx = self.next_p1_task.0.fetch_add(1, Ordering::Relaxed);
                        if idx >= total_p1 {
                            break;
                        }
                        let job_idx = idx / p1_tiles;
                        let tile_idx = idx % p1_tiles;
                        let ok = catch_unwind(AssertUnwindSafe(|| p1_fn(job_idx, tile_idx))).is_ok();
                        if !ok {
                            self.failed.store(true, Ordering::Release);
                            break;
                        }
                        if job_p1_remaining[job_idx].0.fetch_sub(1, Ordering::AcqRel) == 1 {
                            let slot = self.next_ready_slot.0.fetch_add(1, Ordering::Relaxed);
                            ready_jobs[slot].store(job_idx as isize, Ordering::Release);
                        }
                    }
                }

                // Phase 2: drain ready jobs without a global Phase-1 barrier.
                if *p2_tiles_per_job > 0 {
                    let p2_tiles = *p2_tiles_per_job;
                    let mut cached_slot = usize::MAX;
                    let mut cached_job = 0usize;
                    loop {
                        if self.failed.load(Ordering::Acquire) {
                            break;
                        }
                        let didx = self.next_p2_task.0.fetch_add(1, Ordering::Relaxed);
                        if didx >= total_p2 {
                            break;
                        }
                        let slot = didx / p2_tiles;
                        let tile_idx = didx % p2_tiles;
                        let job_idx = if slot == cached_slot {
                            cached_job
                        } else {
                            let mut resolved = -1isize;
                            while resolved < 0 {
                                if self.failed.load(Ordering::Acquire) {
                                    return;
                                }
                                resolved = ready_jobs[slot].load(Ordering::Acquire);
                                if resolved < 0 {
                                    std::hint::spin_loop();
                                }
                            }
                            let j = resolved as usize;
                            cached_slot = slot;
                            cached_job = j;
                            j
                        };
                        let ok = catch_unwind(AssertUnwindSafe(|| p2_fn(job_idx, tile_idx))).is_ok();
                        if !ok {
                            self.failed.store(true, Ordering::Release);
                            break;
                        }
                    }
                }
            }
        }
    }
}

/// Persistent, OS-agnostic multi-threaded work-stealing pool for hybrid NVFP4 CPU experts.
///
/// Spawns `num_threads - 1` persistent background threads (caller always participates as worker
/// `0`). When `num_threads == 1`, zero background threads are spawned and all tasks run inline.
///
/// Used by: `hybrid_moe_scheduler`, CPU expert batch runners, and parity tests.
/// Calls: `SharedPoolState::execute_active_work`, `Nvfp4CpuCaps::detect`.
pub struct Nvfp4CpuThreadPool {
    num_threads: usize,
    shared: Arc<SharedPoolState>,
    workers: Vec<JoinHandle<()>>,
    next_generation: u64,
}

impl Nvfp4CpuThreadPool {
    /// Construct a persistent worker pool sized automatically from `Nvfp4CpuCaps::detect()`.
    ///
    /// Used by: default hybrid runtime initialization.
    /// Calls: `Nvfp4CpuCaps::detect`, `Self::new`.
    pub fn with_auto_threads() -> Self {
        Self::new(Nvfp4CpuCaps::detect().default_threads)
    }

    /// Construct a persistent worker pool with `requested_threads` total participants (`>= 1`).
    ///
    /// Used by: `Self::with_auto_threads`, `hybrid_moe_scheduler`, and unit tests.
    /// Calls: `std::thread::Builder::spawn`.
    pub fn new(requested_threads: usize) -> Self {
        Self::new_with_spin_limit(requested_threads, DEFAULT_WORKER_SPIN_LIMIT)
    }

    /// Construct a persistent worker pool with a custom bounded spin limit before parking.
    ///
    /// Used by: `Self::new` and unit tests.
    /// Calls: `std::thread::Builder::spawn`.
    pub fn new_with_spin_limit(requested_threads: usize, spin_limit: u32) -> Self {
        let num_threads = requested_threads.max(1);
        let shared = Arc::new(SharedPoolState::new(spin_limit));
        let mut workers = Vec::with_capacity(num_threads.saturating_sub(1));

        for worker_idx in 1..num_threads {
            let shared_ref = Arc::clone(&shared);
            let handle = thread::Builder::new()
                .name(format!("nvfp4-cpu-worker-{worker_idx}"))
                .spawn(move || worker_loop(shared_ref))
                .expect("failed to spawn nvfp4 CPU pool worker thread");
            workers.push(handle);
        }

        Self {
            num_threads,
            shared,
            workers,
            next_generation: 0,
        }
    }

    /// Total number of executing threads (caller + persistent background workers).
    ///
    /// Used by: task granularity planners and diagnostics.
    /// Calls: None.
    #[inline]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Execute `n_tasks` independent units across `0..n_tasks` in parallel using work stealing.
    ///
    /// Returns `Err(String)` if any task panicked (without hanging the pool or leaving workers
    /// wedged). Safe to call repeatedly with zero thread-creation overhead.
    ///
    /// Used by: activation quantization batches, parallel tile prep, and unit tests.
    /// Calls: `Self::dispatch_generation`.
    pub fn run_parallel_for(
        &mut self,
        n_tasks: usize,
        task_fn: Arc<dyn Fn(usize) + Send + Sync>,
    ) -> Result<(), String> {
        if n_tasks == 0 {
            return Ok(());
        }
        if n_tasks == 1 || self.num_threads == 1 {
            for idx in 0..n_tasks {
                if catch_unwind(AssertUnwindSafe(|| task_fn(idx))).is_err() {
                    return Err(format!("nvfp4 CPU pool parallel_for task {idx} panicked"));
                }
            }
            return Ok(());
        }
        let work = Arc::new(PoolWork::ParallelFor { n_tasks, task_fn });
        self.dispatch_generation(work)
    }

    /// Execute fused two-phase expert work (`gate_up` -> `down`) with per-job lock-free handoff.
    ///
    /// Matches `Nvfp4CpuPool::launch_fused_moe`:
    /// - If `n_jobs == 0`, returns `Ok(())` immediately.
    /// - If `p1_tiles_per_job == 0`, all jobs are pre-marked ready so Phase 2 executes immediately.
    /// - Checked arithmetic rejects overflowing `n_jobs * tiles_per_job` before dispatching.
    ///
    /// Used by: `hybrid_moe_scheduler` and parity tests.
    /// Calls: `Self::dispatch_generation`.
    pub fn run_fused_two_phase(
        &mut self,
        n_jobs: usize,
        p1_tiles_per_job: usize,
        p2_tiles_per_job: usize,
        p1_fn: Arc<dyn Fn(usize, usize) + Send + Sync>,
        p2_fn: Arc<dyn Fn(usize, usize) + Send + Sync>,
    ) -> Result<(), String> {
        if n_jobs == 0 || (p1_tiles_per_job == 0 && p2_tiles_per_job == 0) {
            return Ok(());
        }
        let _ = n_jobs
            .checked_mul(p1_tiles_per_job)
            .ok_or_else(|| "nvfp4 CPU pool phase-1 task count overflow".to_string())?;
        let _ = n_jobs
            .checked_mul(p2_tiles_per_job)
            .ok_or_else(|| "nvfp4 CPU pool phase-2 task count overflow".to_string())?;

        let mut job_p1_remaining = Vec::with_capacity(n_jobs);
        let mut ready_jobs = Vec::with_capacity(n_jobs);
        for job_idx in 0..n_jobs {
            job_p1_remaining.push(CacheAlignedAtomicUsize::new(p1_tiles_per_job));
            let initial_ready = if p1_tiles_per_job == 0 {
                job_idx as isize
            } else {
                -1
            };
            ready_jobs.push(AtomicIsize::new(initial_ready));
        }

        let work = Arc::new(PoolWork::FusedTwoPhase {
            n_jobs,
            p1_tiles_per_job,
            p2_tiles_per_job,
            p1_fn,
            p2_fn,
            job_p1_remaining,
            ready_jobs,
        });

        if self.num_threads == 1 {
            self.shared.next_p1_task.0.store(0, Ordering::Relaxed);
            self.shared.next_p2_task.0.store(0, Ordering::Relaxed);
            self.shared.next_ready_slot.0.store(0, Ordering::Relaxed);
            self.shared.failed.store(false, Ordering::Release);
            self.shared.execute_active_work(&work);
            if self.shared.failed.load(Ordering::Acquire) {
                return Err("nvfp4 CPU pool fused two-phase task panicked".to_string());
            }
            return Ok(());
        }

        self.dispatch_generation(work)
    }

    /// Publish a new generation to all workers, participate as worker `0`, and wait for completion.
    /// Lock-free hot path: skips `wake_lock` and `Condvar::notify_all` when all workers are spinning.
    fn dispatch_generation(&mut self, work: Arc<PoolWork>) -> Result<(), String> {
        let worker_count = self.workers.len();
        self.shared.next_p1_task.0.store(0, Ordering::Relaxed);
        self.shared.next_p2_task.0.store(0, Ordering::Relaxed);
        self.shared.next_ready_slot.0.store(0, Ordering::Relaxed);
        self.shared.done_workers.0.store(0, Ordering::Relaxed);
        self.shared.failed.store(false, Ordering::Release);

        // Publish raw pointer kept alive by `work` stack binding until `done_workers == worker_count`.
        let work_ptr = Arc::as_ptr(&work) as *mut PoolWork;
        self.shared
            .active_work_ptr
            .store(work_ptr, Ordering::Release);

        let new_gen = self.next_generation.wrapping_add(1);
        self.next_generation = new_gen;
        // `SeqCst` on both `gen_atomic` store and `sleeping_workers` load prevents x86 TSO
        // Store-Load reordering (classic Dekker lost-wakeup with `worker_loop` parking).
        self.shared
            .gen_atomic
            .0
            .store(new_gen as usize, Ordering::SeqCst);

        if self.shared.sleeping_workers.0.load(Ordering::SeqCst) > 0 {
            let mut wake = self
                .shared
                .wake_lock
                .lock()
                .map_err(|_| "nvfp4 CPU pool wake_lock mutex poisoned".to_string())?;
            wake.generation = new_gen;
            self.shared.wake_cv.notify_all();
        }

        // Caller executes as worker 0 so single-node latency never pays extra wake latency.
        self.shared.execute_active_work(&work);

        // Wait until every background worker completes this generation.
        while self.shared.done_workers.0.load(Ordering::Acquire) < worker_count {
            std::hint::spin_loop();
        }

        // Clear pointer strictly after all workers have finished referencing `work`.
        self.shared
            .active_work_ptr
            .store(ptr::null_mut(), Ordering::Release);
        drop(work);

        if self.shared.failed.load(Ordering::Acquire) {
            Err("nvfp4 CPU pool worker task panicked during generation".to_string())
        } else {
            Ok(())
        }
    }
}

impl Drop for Nvfp4CpuThreadPool {
    fn drop(&mut self) {
        self.shared.stop_atomic.store(true, Ordering::Release);
        if let Ok(mut wake) = self.shared.wake_lock.lock() {
            wake.stop = true;
            wake.generation = wake.generation.wrapping_add(1);
        }
        self.shared.wake_cv.notify_all();
        for handle in self.workers.drain(..) {
            let _ = handle.join();
        }
    }
}

/// Persistent worker entry loop: bounded busy-spin followed by lost-wakeup-proof `Condvar` sleep.
fn worker_loop(shared: Arc<SharedPoolState>) {
    let mut seen_gen = 0usize;
    let mut spins = 0u32;

    loop {
        if shared.stop_atomic.load(Ordering::Acquire) {
            break;
        }
        let observed = shared.gen_atomic.0.load(Ordering::Acquire);
        if observed == seen_gen {
            spins = spins.saturating_add(1);
            if spins < shared.spin_limit {
                std::hint::spin_loop();
            } else {
                shared.sleeping_workers.0.fetch_add(1, Ordering::SeqCst);
                if let Ok(mut wake) = shared.wake_lock.lock() {
                    while !wake.stop && shared.gen_atomic.0.load(Ordering::SeqCst) == seen_gen {
                        match shared.wake_cv.wait(wake) {
                            Ok(guard) => wake = guard,
                            Err(_) => {
                                shared.sleeping_workers.0.fetch_sub(1, Ordering::Release);
                                return;
                            }
                        }
                    }
                    shared.sleeping_workers.0.fetch_sub(1, Ordering::Release);
                    if wake.stop {
                        break;
                    }
                } else {
                    shared.sleeping_workers.0.fetch_sub(1, Ordering::Release);
                    break;
                }
                spins = 0;
            }
            continue;
        }

        spins = 0;
        seen_gen = observed;
        let work_ptr = shared.active_work_ptr.load(Ordering::Acquire);
        if !work_ptr.is_null() {
            // SAFETY: `dispatch_generation` keeps the `Arc<PoolWork>` alive until `done_workers`
            // reaches `worker_count`, which only happens after our `Release` increment below.
            let work: &PoolWork = unsafe { &*work_ptr };
            shared.execute_active_work(work);
        }
        shared.done_workers.0.fetch_add(1, Ordering::Release);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicI64;

    #[test]
    fn test_parallel_for_inline_and_multithreaded_exact_sum() {
        for &threads in &[1usize, 2, 4] {
            let mut pool = Nvfp4CpuThreadPool::new_with_spin_limit(threads, 64);
            assert_eq!(pool.num_threads(), threads);
            let total_tasks = 257usize;
            let acc = Arc::new(AtomicI64::new(0));
            let acc_ref = Arc::clone(&acc);
            pool.run_parallel_for(
                total_tasks,
                Arc::new(move |idx| {
                    acc_ref.fetch_add((idx as i64) + 1, Ordering::Relaxed);
                }),
            )
            .expect("parallel_for must succeed");
            let expected = (total_tasks as i64) * ((total_tasks as i64) + 1) / 2;
            assert_eq!(acc.load(Ordering::SeqCst), expected);
        }
    }

    #[test]
    fn test_fused_two_phase_ordering_and_completion() {
        let mut pool = Nvfp4CpuThreadPool::new_with_spin_limit(4, 32);
        let n_jobs = 12usize;
        let p1_tiles = 5usize;
        let p2_tiles = 8usize;

        let p1_counts: Arc<Vec<AtomicUsize>> =
            Arc::new((0..n_jobs).map(|_| AtomicUsize::new(0)).collect());
        let p2_counts: Arc<Vec<AtomicUsize>> =
            Arc::new((0..n_jobs).map(|_| AtomicUsize::new(0)).collect());

        let p1_ref = Arc::clone(&p1_counts);
        let p1_check = Arc::clone(&p1_counts);
        let p2_ref = Arc::clone(&p2_counts);

        pool.run_fused_two_phase(
            n_jobs,
            p1_tiles,
            p2_tiles,
            Arc::new(move |job, _tile| {
                p1_ref[job].fetch_add(1, Ordering::AcqRel);
            }),
            Arc::new(move |job, _tile| {
                // Invariant: Phase 2 MUST never observe a job before ALL Phase-1 tiles finish.
                assert_eq!(p1_check[job].load(Ordering::Acquire), p1_tiles);
                p2_ref[job].fetch_add(1, Ordering::AcqRel);
            }),
        )
        .expect("fused two-phase must succeed");

        for job in 0..n_jobs {
            assert_eq!(p1_counts[job].load(Ordering::SeqCst), p1_tiles);
            assert_eq!(p2_counts[job].load(Ordering::SeqCst), p2_tiles);
        }
    }

    #[test]
    fn test_fused_two_phase_zero_p1_tiles_runs_p2_only() {
        let mut pool = Nvfp4CpuThreadPool::new_with_spin_limit(3, 16);
        let hits = Arc::new(AtomicUsize::new(0));
        let hits_ref = Arc::clone(&hits);
        pool.run_fused_two_phase(
            4,
            0,
            6,
            Arc::new(|_, _| panic!("phase 1 must not execute")),
            Arc::new(move |_, _| {
                hits_ref.fetch_add(1, Ordering::Relaxed);
            }),
        )
        .expect("p2-only fused run must succeed");
        assert_eq!(hits.load(Ordering::SeqCst), 24);
    }

    #[test]
    fn test_multiple_generations_reuse_persistent_workers() {
        let mut pool = Nvfp4CpuThreadPool::new_with_spin_limit(4, 16);
        for gen_idx in 0..10usize {
            let sum = Arc::new(AtomicI64::new(0));
            let sum_ref = Arc::clone(&sum);
            pool.run_parallel_for(
                32,
                Arc::new(move |i| {
                    sum_ref.fetch_add((gen_idx * 32 + i) as i64, Ordering::Relaxed);
                }),
            )
            .expect("repeated generation must succeed");
            let base = (gen_idx * 32) as i64;
            let expected = 32 * base + (32 * 31) / 2;
            assert_eq!(sum.load(Ordering::SeqCst), expected);
        }
    }

    #[test]
    fn test_panic_surfaces_error_without_deadlock() {
        let mut pool = Nvfp4CpuThreadPool::new_with_spin_limit(3, 16);
        let res = pool.run_fused_two_phase(
            6,
            4,
            4,
            Arc::new(|job, tile| {
                if job == 2 && tile == 1 {
                    panic!("intentional test panic");
                }
            }),
            Arc::new(|_, _| {}),
        );
        assert!(res.is_err());

        // Pool must remain usable on subsequent generations after a caught worker panic.
        let ok_hits = Arc::new(AtomicUsize::new(0));
        let ok_ref = Arc::clone(&ok_hits);
        pool.run_parallel_for(
            16,
            Arc::new(move |_| {
                ok_ref.fetch_add(1, Ordering::Relaxed);
            }),
        )
        .expect("pool must recover after panic");
        assert_eq!(ok_hits.load(Ordering::SeqCst), 16);
    }
}
