// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic cache-line-aligned atomic sequence doorbell for hybrid CPU+GPU MoE execution
//! (`engine/src/next_gen_runtime/nvfp4_hybrid_cpu_gpu/doorbell.rs`).
//!
//! Ported from `01_deepseek_strata_nvfp4/include/strata/core/nvfp4_doorbell.hpp` and its 4 kernel
//! contracts (`doorbell_publish_act`, `doorbell_publish_route`, `doorbell_wait_decode`,
//! `doorbell_wait_and_scatter_batch`) in pure Rust `std`:
//! - Zero HIP/CUDA/Linux-only syscalls or raw device pointers.
//! - Zero float types or float math (`BF16`/`FP32` payloads travel as opaque `u16`/`u32` bits).
//! - Each sequence word sits on its own `64`-byte cache line to avoid false sharing between the
//!   GPU/host producer and CPU MoE worker pool.
//!
//! Used by: hybrid CPU+GPU MoE scheduler, CPU worker pool, parity tests.
//! Calls: `std::sync::atomic`, `std::hint::spin_loop`, `std::thread::yield_now`.

use std::sync::atomic::{AtomicI32, AtomicU32, Ordering};

/// Default maximum tokens per doorbell verification window (`M = 1..=8`).
pub const DOORBELL_MAX_TOKENS: usize = 8;

/// Bit mask selecting the raw expert index inside a packed route entry.
pub const ROUTE_EXPERT_ID_MASK: i32 = 0xFFFF;

/// Flag bit inside a packed route entry forcing CPU execution even when GPU cold offload is enabled.
pub const ROUTE_FLAG_FORCED_CPU: i32 = 1 << 16;

/// Single `u32` atomic isolated onto its own `64`-byte cache line.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct CacheLineAtomicU32(pub AtomicU32);

/// Single `i32` atomic isolated onto its own `64`-byte cache line.
#[repr(align(64))]
#[derive(Debug, Default)]
pub struct CacheLineAtomicI32(pub AtomicI32);

/// Per-expert residency flags consulted by `publish_route` to decide whether CPU must run.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertResidencyHint {
    pub in_vram: bool,
    pub in_gpu_cold: bool,
}

/// Snapshot of a published route handed to the CPU expert pool once `route_seq == step_seq`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedRoute {
    pub n_pairs: usize,
    pub need_cpu: bool,
    pub cpu_miss_pairs: Vec<usize>,
    pub raw_ids: Vec<i32>,
    pub weight_f32_bits: Vec<u32>,
}

/// Errors returned by bounded doorbell payload operations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DoorbellError {
    /// Requested `n_tokens` exceeded `max_tokens` or was zero.
    InvalidTokenCount { n_tokens: usize, max_tokens: usize },
    /// Input activation slice length did not equal `n_tokens * hidden_dim`.
    ActivationLenMismatch { expected: usize, actual: usize },
    /// Route slice exceeded `max_pairs`.
    TooManyRoutePairs { n_pairs: usize, max_pairs: usize },
    /// Output slice length did not match `hidden_dim` or `n_rows * hidden_dim`.
    OutputLenMismatch { expected: usize, actual: usize },
    /// A route entry referenced an expert ID outside `residency.len()`.
    ExpertOutOfRange { expert_id: usize, num_experts: usize },
    /// Spin wait exceeded `max_spins` before the peer advanced the sequence word.
    WaitTimeout { expected_seq: u32, observed_seq: u32 },
}

/// Decode a packed route ID into `(expert_id, forced_cpu)`.
#[inline]
pub const fn decode_route_entry(raw_id: i32) -> (Option<usize>, bool) {
    if raw_id < 0 {
        return (None, false);
    }
    let expert_id = (raw_id & ROUTE_EXPERT_ID_MASK) as usize;
    let forced_cpu = (raw_id & ROUTE_FLAG_FORCED_CPU) != 0;
    (Some(expert_id), forced_cpu)
}

/// Exact CPU-execution predicate matching `doorbell_publish_route_kernel`.
#[inline]
pub const fn route_runs_on_cpu(
    residency: ExpertResidencyHint,
    use_gpu_cold: bool,
    forced_cpu: bool,
) -> bool {
    !residency.in_vram && (!use_gpu_cold || forced_cpu || !residency.in_gpu_cold)
}

/// Spin-wait helper using `std::hint::spin_loop()` then periodic `yield_now()` (OS-agnostic).
fn wait_for_seq_u32(
    word: &AtomicU32,
    expected_seq: u32,
    max_spins: Option<usize>,
) -> Result<(), DoorbellError> {
    const YIELD_AFTER_SPINS: usize = 4096;
    let mut spins = 0usize;
    loop {
        let cur = word.load(Ordering::Acquire);
        if cur == expected_seq {
            return Ok(());
        }
        spins = spins.saturating_add(1);
        if let Some(limit) = max_spins {
            if spins >= limit {
                return Err(DoorbellError::WaitTimeout {
                    expected_seq,
                    observed_seq: cur,
                });
            }
        }
        if spins < YIELD_AFTER_SPINS {
            std::hint::spin_loop();
        } else {
            std::thread::yield_now();
        }
    }
}

/// OS-agnostic per-layer coherent doorbell synchronizing host/GPU activation & route publish
/// against CPU cold-expert completion (`act_seq`, `route_seq`, `cpu_done_seq`).
///
/// Safety invariant for the mutable payload buffers: single-writer-per-phase protocol —
/// the producer writes `act_bf16_bits` before `Release`-storing `act_seq`, and writes
/// `ids`/`weights_f32_bits`/`need_cpu` before `Release`-storing `route_seq`; the CPU side writes
/// `upload_pairs`/`n_cpu_miss`/`output_*_bits` before `Release`-storing `cpu_done_seq`.
pub struct LayerDoorbell {
    act_seq: CacheLineAtomicU32,
    route_seq: CacheLineAtomicU32,
    cpu_done_seq: CacheLineAtomicU32,
    n_cpu_miss: CacheLineAtomicI32,
    need_cpu: CacheLineAtomicI32,
    max_tokens: usize,
    top_k: usize,
    hidden_dim: usize,
    max_pairs: usize,
    payload: std::sync::Mutex<DoorbellPayload>,
}

#[derive(Debug)]
struct DoorbellPayload {
    upload_pairs: Vec<i32>,
    ids: Vec<i32>,
    weights_f32_bits: Vec<u32>,
    act_bf16_bits: Vec<u16>,
    /// Decode (`M == 1`) combined output bits (`[hidden_dim]`, raw `FP32` bit patterns).
    decode_out_f32_bits: Vec<u32>,
    /// Batch/verify (`M >= 2`) per-miss output rows (`[max_pairs * hidden_dim]`, raw `BF16` bits).
    batch_out_bf16_bits: Vec<u16>,
}

impl LayerDoorbell {
    /// Allocate a zero-initialized doorbell sized for `(max_tokens, top_k, hidden_dim)`.
    pub fn new(max_tokens: usize, top_k: usize, hidden_dim: usize) -> Self {
        let max_pairs = max_tokens.saturating_mul(top_k);
        Self {
            act_seq: CacheLineAtomicU32::default(),
            route_seq: CacheLineAtomicU32::default(),
            cpu_done_seq: CacheLineAtomicU32::default(),
            n_cpu_miss: CacheLineAtomicI32::default(),
            need_cpu: CacheLineAtomicI32::default(),
            max_tokens,
            top_k,
            hidden_dim,
            max_pairs,
            payload: std::sync::Mutex::new(DoorbellPayload {
                upload_pairs: vec![-1; max_pairs],
                ids: vec![-1; max_pairs],
                weights_f32_bits: vec![0; top_k],
                act_bf16_bits: vec![0; max_tokens.saturating_mul(hidden_dim)],
                decode_out_f32_bits: vec![0; hidden_dim],
                batch_out_bf16_bits: vec![0; max_pairs.saturating_mul(hidden_dim)],
            }),
        }
    }

    #[inline]
    pub const fn max_tokens(&self) -> usize {
        self.max_tokens
    }

    #[inline]
    pub const fn top_k(&self) -> usize {
        self.top_k
    }

    #[inline]
    pub const fn hidden_dim(&self) -> usize {
        self.hidden_dim
    }

    #[inline]
    pub const fn max_pairs(&self) -> usize {
        self.max_pairs
    }

    /// Observe the latest published activation sequence word (`Acquire`).
    #[inline]
    pub fn act_seq(&self) -> u32 {
        self.act_seq.0.load(Ordering::Acquire)
    }

    /// Observe the latest published route sequence word (`Acquire`).
    #[inline]
    pub fn route_seq(&self) -> u32 {
        self.route_seq.0.load(Ordering::Acquire)
    }

    /// Observe the latest completed CPU sequence word (`Acquire`).
    #[inline]
    pub fn cpu_done_seq(&self) -> u32 {
        self.cpu_done_seq.0.load(Ordering::Acquire)
    }

    /// True iff the latest `publish_route` detected at least one CPU-assigned expert.
    #[inline]
    pub fn need_cpu(&self) -> bool {
        self.need_cpu.0.load(Ordering::Acquire) != 0
    }

    /// Number of CPU-missed pairs published by the latest `complete_batch`.
    #[inline]
    pub fn n_cpu_miss(&self) -> usize {
        self.n_cpu_miss
            .0
            .load(Ordering::Acquire)
            .clamp(0, self.max_pairs as i32) as usize
    }

    /// Producer stage 1 (`doorbell_publish_act`): store `[n_tokens, hidden_dim]` BF16 bit rows
    /// and ring `act_seq = step_seq` with `Release` ordering.
    pub fn publish_act(
        &self,
        act_bf16_bits: &[u16],
        n_tokens: usize,
        step_seq: u32,
    ) -> Result<(), DoorbellError> {
        if n_tokens == 0 || n_tokens > self.max_tokens {
            return Err(DoorbellError::InvalidTokenCount {
                n_tokens,
                max_tokens: self.max_tokens,
            });
        }
        let expected = n_tokens.saturating_mul(self.hidden_dim);
        if act_bf16_bits.len() != expected {
            return Err(DoorbellError::ActivationLenMismatch {
                expected,
                actual: act_bf16_bits.len(),
            });
        }
        {
            let mut guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
            guard.act_bf16_bits[..expected].copy_from_slice(act_bf16_bits);
        }
        self.act_seq.0.store(step_seq, Ordering::Release);
        Ok(())
    }

    /// Producer stage 2 (`doorbell_publish_route`): publish route IDs (+ optional raw `f32` weight
    /// bits), evaluate whether any pair executes on CPU, and ring `route_seq = step_seq`.
    pub fn publish_route(
        &self,
        raw_ids: &[i32],
        weights_f32_bits: Option<&[u32]>,
        residency: &[ExpertResidencyHint],
        use_gpu_cold: bool,
        step_seq: u32,
    ) -> Result<bool, DoorbellError> {
        if raw_ids.len() > self.max_pairs {
            return Err(DoorbellError::TooManyRoutePairs {
                n_pairs: raw_ids.len(),
                max_pairs: self.max_pairs,
            });
        }
        let mut any_cpu = false;
        for &raw_id in raw_ids {
            let (maybe_e, forced_cpu) = decode_route_entry(raw_id);
            if let Some(e) = maybe_e {
                let hint = residency
                    .get(e)
                    .copied()
                    .ok_or(DoorbellError::ExpertOutOfRange {
                        expert_id: e,
                        num_experts: residency.len(),
                    })?;
                if route_runs_on_cpu(hint, use_gpu_cold, forced_cpu) {
                    any_cpu = true;
                }
            }
        }
        {
            let mut guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
            guard.ids[..raw_ids.len()].copy_from_slice(raw_ids);
            for slot in &mut guard.ids[raw_ids.len()..] {
                *slot = -1;
            }
            if let Some(wts) = weights_f32_bits {
                let copy_len = wts.len().min(self.top_k);
                guard.weights_f32_bits[..copy_len].copy_from_slice(&wts[..copy_len]);
                for slot in &mut guard.weights_f32_bits[copy_len..] {
                    *slot = 0;
                }
            }
        }
        self.need_cpu
            .0
            .store(if any_cpu { 1 } else { 0 }, Ordering::Release);
        self.route_seq.0.store(step_seq, Ordering::Release);
        Ok(any_cpu)
    }

    /// CPU consumer wait for activation payload at `step_seq`, returning a copied BF16-bit slice.
    pub fn wait_and_read_act(
        &self,
        n_tokens: usize,
        step_seq: u32,
        max_spins: Option<usize>,
    ) -> Result<Vec<u16>, DoorbellError> {
        if n_tokens == 0 || n_tokens > self.max_tokens {
            return Err(DoorbellError::InvalidTokenCount {
                n_tokens,
                max_tokens: self.max_tokens,
            });
        }
        wait_for_seq_u32(&self.act_seq.0, step_seq, max_spins)?;
        let expected = n_tokens.saturating_mul(self.hidden_dim);
        let guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
        Ok(guard.act_bf16_bits[..expected].to_vec())
    }

    /// CPU consumer wait for route payload at `step_seq`, returning which pairs need CPU compute.
    pub fn wait_and_read_route(
        &self,
        n_pairs: usize,
        residency: &[ExpertResidencyHint],
        use_gpu_cold: bool,
        step_seq: u32,
        max_spins: Option<usize>,
    ) -> Result<PublishedRoute, DoorbellError> {
        if n_pairs > self.max_pairs {
            return Err(DoorbellError::TooManyRoutePairs {
                n_pairs,
                max_pairs: self.max_pairs,
            });
        }
        wait_for_seq_u32(&self.route_seq.0, step_seq, max_spins)?;
        let need_cpu = self.need_cpu.0.load(Ordering::Acquire) != 0;
        let guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
        let raw_ids = guard.ids[..n_pairs].to_vec();
        let weight_f32_bits = guard.weights_f32_bits.clone();
        drop(guard);

        let mut cpu_miss_pairs = Vec::new();
        for (pair_idx, &raw_id) in raw_ids.iter().enumerate() {
            if let (Some(e), forced_cpu) = decode_route_entry(raw_id) {
                let hint = residency
                    .get(e)
                    .copied()
                    .ok_or(DoorbellError::ExpertOutOfRange {
                        expert_id: e,
                        num_experts: residency.len(),
                    })?;
                if route_runs_on_cpu(hint, use_gpu_cold, forced_cpu) {
                    cpu_miss_pairs.push(pair_idx);
                }
            }
        }
        Ok(PublishedRoute {
            n_pairs,
            need_cpu,
            cpu_miss_pairs,
            raw_ids,
            weight_f32_bits,
        })
    }

    /// CPU producer completion for decode (`M == 1`): write combined `FP32` bit vector and ring `cpu_done_seq`.
    pub fn complete_decode(
        &self,
        out_f32_bits: &[u32],
        step_seq: u32,
    ) -> Result<(), DoorbellError> {
        if out_f32_bits.len() != self.hidden_dim {
            return Err(DoorbellError::OutputLenMismatch {
                expected: self.hidden_dim,
                actual: out_f32_bits.len(),
            });
        }
        {
            let mut guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
            guard.decode_out_f32_bits.copy_from_slice(out_f32_bits);
        }
        self.n_cpu_miss.0.store(0, Ordering::Release);
        self.cpu_done_seq.0.store(step_seq, Ordering::Release);
        Ok(())
    }

    /// CPU producer completion for batch/verify (`M >= 2`): write `upload_pairs` and packed BF16
    /// output rows, then ring `cpu_done_seq = step_seq`.
    pub fn complete_batch(
        &self,
        upload_pairs: &[i32],
        out_rows_bf16_bits: &[u16],
        step_seq: u32,
    ) -> Result<(), DoorbellError> {
        if upload_pairs.len() > self.max_pairs {
            return Err(DoorbellError::TooManyRoutePairs {
                n_pairs: upload_pairs.len(),
                max_pairs: self.max_pairs,
            });
        }
        let expected_elems = upload_pairs.len().saturating_mul(self.hidden_dim);
        if out_rows_bf16_bits.len() != expected_elems {
            return Err(DoorbellError::OutputLenMismatch {
                expected: expected_elems,
                actual: out_rows_bf16_bits.len(),
            });
        }
        {
            let mut guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
            guard.upload_pairs[..upload_pairs.len()].copy_from_slice(upload_pairs);
            for slot in &mut guard.upload_pairs[upload_pairs.len()..] {
                *slot = -1;
            }
            guard.batch_out_bf16_bits[..expected_elems].copy_from_slice(out_rows_bf16_bits);
        }
        self.n_cpu_miss
            .0
            .store(upload_pairs.len() as i32, Ordering::Release);
        self.cpu_done_seq.0.store(step_seq, Ordering::Release);
        Ok(())
    }

    /// GPU/host consumer (`doorbell_wait_decode`): waits for `route_seq == step_seq` so
    /// `need_cpu` reflects the current step, zeroes `dst_f32_bits` when `!need_cpu`, else
    /// waits for `cpu_done_seq == step_seq` and copies `decode_out_f32_bits`.
    pub fn wait_decode(
        &self,
        dst_f32_bits: &mut [u32],
        step_seq: u32,
        max_spins: Option<usize>,
    ) -> Result<bool, DoorbellError> {
        if dst_f32_bits.len() != self.hidden_dim {
            return Err(DoorbellError::OutputLenMismatch {
                expected: self.hidden_dim,
                actual: dst_f32_bits.len(),
            });
        }
        wait_for_seq_u32(&self.route_seq.0, step_seq, max_spins)?;
        if !self.need_cpu() {
            dst_f32_bits.fill(0);
            return Ok(false);
        }
        wait_for_seq_u32(&self.cpu_done_seq.0, step_seq, max_spins)?;
        let guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
        dst_f32_bits.copy_from_slice(&guard.decode_out_f32_bits);
        Ok(true)
    }

    /// GPU/host consumer (`doorbell_wait_and_scatter_batch`): waits for `route_seq == step_seq`
    /// so `need_cpu` reflects the current step, exits immediately when `!need_cpu`, else waits
    /// for `cpu_done_seq == step_seq` and scatters each row `r` to `moe_y_bf16_bits[pair]`.
    /// Returns the number of scattered rows.
    pub fn wait_and_scatter_batch(
        &self,
        moe_y_bf16_bits: &mut [u16],
        total_pairs: usize,
        step_seq: u32,
        max_spins: Option<usize>,
    ) -> Result<usize, DoorbellError> {
        let expected_dst = total_pairs.saturating_mul(self.hidden_dim);
        if moe_y_bf16_bits.len() < expected_dst {
            return Err(DoorbellError::OutputLenMismatch {
                expected: expected_dst,
                actual: moe_y_bf16_bits.len(),
            });
        }
        wait_for_seq_u32(&self.route_seq.0, step_seq, max_spins)?;
        if !self.need_cpu() {
            return Ok(0);
        }
        wait_for_seq_u32(&self.cpu_done_seq.0, step_seq, max_spins)?;
        let nm = self.n_cpu_miss();
        let guard = self.payload.lock().unwrap_or_else(|e| e.into_inner());
        let mut scattered = 0usize;
        for row in 0..nm {
            let pair = guard.upload_pairs[row];
            if pair >= 0 && (pair as usize) < total_pairs {
                let src_off = row * self.hidden_dim;
                let dst_off = (pair as usize) * self.hidden_dim;
                moe_y_bf16_bits[dst_off..dst_off + self.hidden_dim]
                    .copy_from_slice(&guard.batch_out_bf16_bits[src_off..src_off + self.hidden_dim]);
                scattered += 1;
            }
        }
        Ok(scattered)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn test_cache_line_alignment() {
        assert_eq!(std::mem::align_of::<CacheLineAtomicU32>(), 64);
        assert_eq!(std::mem::align_of::<CacheLineAtomicI32>(), 64);
    }

    #[test]
    fn test_route_predicate_matches_kernel_contract() {
        let vram = ExpertResidencyHint {
            in_vram: true,
            in_gpu_cold: false,
        };
        let gpu_cold = ExpertResidencyHint {
            in_vram: false,
            in_gpu_cold: true,
        };
        let cpu_only = ExpertResidencyHint {
            in_vram: false,
            in_gpu_cold: false,
        };
        assert!(!route_runs_on_cpu(vram, false, false));
        assert!(!route_runs_on_cpu(vram, true, true));
        assert!(route_runs_on_cpu(gpu_cold, false, false));
        assert!(!route_runs_on_cpu(gpu_cold, true, false));
        assert!(route_runs_on_cpu(gpu_cold, true, true));
        assert!(route_runs_on_cpu(cpu_only, true, false));
        assert_eq!(
            decode_route_entry(42 | ROUTE_FLAG_FORCED_CPU),
            (Some(42), true)
        );
        assert_eq!(decode_route_entry(-1), (None, false));
    }

    #[test]
    fn test_decode_zero_copy_when_all_experts_in_vram() {
        let bell = LayerDoorbell::new(4, 2, 8);
        let residency = [ExpertResidencyHint {
            in_vram: true,
            in_gpu_cold: false,
        }; 4];
        bell.publish_act(&[0x3F80; 8], 1, 1).unwrap();
        let need_cpu = bell
            .publish_route(&[0, 1], Some(&[0x3F00_0000, 0x3F00_0000]), &residency, true, 1)
            .unwrap();
        assert!(!need_cpu);
        let mut out = vec![0xDEAD_BEEF; 8];
        let waited = bell.wait_decode(&mut out, 1, Some(100)).unwrap();
        assert!(!waited);
        assert!(out.iter().all(|&v| v == 0));
    }

    #[test]
    fn test_multithreaded_batch_publish_wait_and_scatter() {
        let bell = Arc::new(LayerDoorbell::new(4, 2, 4));
        let residency = vec![
            ExpertResidencyHint {
                in_vram: true,
                in_gpu_cold: false,
            },
            ExpertResidencyHint {
                in_vram: false,
                in_gpu_cold: false,
            },
            ExpertResidencyHint {
                in_vram: false,
                in_gpu_cold: true,
            },
        ];

        let bell_cpu = Arc::clone(&bell);
        let res_cpu = residency.clone();
        let cpu_worker = std::thread::spawn(move || {
            let act = bell_cpu.wait_and_read_act(2, 7, Some(200_000)).unwrap();
            let route = bell_cpu
                .wait_and_read_route(4, &res_cpu, true, 7, Some(200_000))
                .unwrap();
            assert!(route.need_cpu);
            assert_eq!(route.cpu_miss_pairs, vec![1, 3]);
            let upload_pairs: Vec<i32> = route.cpu_miss_pairs.iter().map(|&i| i as i32).collect();
            let mut out_rows = Vec::new();
            for (r, &p) in route.cpu_miss_pairs.iter().enumerate() {
                let tag = (act[0] ^ ((r as u16) + 1)) | ((p as u16) << 8);
                out_rows.extend_from_slice(&[tag; 4]);
            }
            bell_cpu.complete_batch(&upload_pairs, &out_rows, 7).unwrap();
        });

        let act_in = [0x1111, 0x2222, 0x3333, 0x4444, 0x5555, 0x6666, 0x7777, 0x8888];
        bell.publish_act(&act_in, 2, 7).unwrap();
        // pair 0: e0 (VRAM), pair 1: e1 (CPU), pair 2: e2 (GPU cold), pair 3: e2 forced CPU
        let need_cpu = bell
            .publish_route(&[0, 1, 2, 2 | ROUTE_FLAG_FORCED_CPU], None, &residency, true, 7)
            .unwrap();
        assert!(need_cpu);

        let mut moe_y = vec![0xAAAAu16; 4 * 4];
        let scattered = bell
            .wait_and_scatter_batch(&mut moe_y, 4, 7, Some(200_000))
            .unwrap();
        cpu_worker.join().unwrap();

        assert_eq!(scattered, 2);
        assert_eq!(&moe_y[0..4], &[0xAAAA; 4]);
        assert_eq!(&moe_y[4..8], &[(0x1111 ^ 1) | (1 << 8); 4]);
        assert_eq!(&moe_y[8..12], &[0xAAAA; 4]);
        assert_eq!(&moe_y[12..16], &[(0x1111 ^ 2) | (3 << 8); 4]);
    }

    #[test]
    fn test_out_of_range_expert_and_route_seq_gate() {
        let bell = LayerDoorbell::new(2, 2, 4);
        let residency = [ExpertResidencyHint {
            in_vram: true,
            in_gpu_cold: false,
        }; 2];
        assert!(matches!(
            bell.publish_route(&[5], None, &residency, true, 1),
            Err(DoorbellError::ExpertOutOfRange {
                expert_id: 5,
                num_experts: 2
            })
        ));
        // Before publish_route rings step_seq=9, wait_decode must time out on route_seq.
        let mut out = [0u32; 4];
        assert!(matches!(
            bell.wait_decode(&mut out, 9, Some(32)),
            Err(DoorbellError::WaitTimeout {
                expected_seq: 9,
                observed_seq: 0
            })
        ));
    }
}
