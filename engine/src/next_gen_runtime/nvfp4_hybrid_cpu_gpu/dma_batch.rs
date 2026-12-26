// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Batched independent host-to-device expert copy planner and executor.
//!
//! Ported from `Strata/Strata/include/strata/core/dma_batch.hpp` and
//! `Strata-orig/docs/BATCHED_DMA.md`.
//!
//! Enforces disjoint destination byte ranges, caps each batched submission at
//! [`MAX_DMA_BATCH_SIZE`] (`128`), falls back cleanly to individual copies for
//! singletons, oversized groups, unsupported backends, or failed batch submissions,
//! and stops on the first individual copy error so readiness is never signalled
//! for dropped uploads.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu` (DMA staging & tests).
//! Calls: caller-supplied [`ExpertTransferBackend`] trait only (`std`, zero floats).

/// Maximum number of independent copies grouped into one batched submission, matching
/// `dma_batch.hpp` (`cap = 128`).
pub const MAX_DMA_BATCH_SIZE: usize = 128;

/// Host-to-device copy submission mode (`STRATA_DMA_BATCH` `0`, `1`, `2`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum DmaBatchMode {
    /// One transfer submission per expert blob.
    Individual = 0,
    /// Group `2..=128` independent pinned uploads into one batched submission.
    Batched = 1,
    /// Same as [`DmaBatchMode::Batched`], with an overlap-with-compute scheduling hint.
    BatchedPreferOverlap = 2,
}

impl DmaBatchMode {
    /// Parses a numeric environment-variable mode (`0`, `1`, `2`), defaulting to `Individual`.
    #[inline]
    pub const fn from_u32(raw: u32) -> Self {
        match raw {
            1 => Self::Batched,
            2 => Self::BatchedPreferOverlap,
            _ => Self::Individual,
        }
    }
}

/// One independent pinned-host-to-device copy request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaCopyDescriptor {
    pub dst_offset: u64,
    pub src_id: u64,
    pub byte_len: u64,
}

/// One planned submission chunk referencing `copies[start_index..start_index + count]`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DmaBatchChunk {
    pub mode: DmaBatchMode,
    pub start_index: usize,
    pub count: usize,
}

/// Execution plan produced by [`plan_dma_batches`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DmaBatchPlan {
    pub chunks: Vec<DmaBatchChunk>,
}

/// Cumulative integer counters for [`execute_dma_batches`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct DmaBatchStats {
    pub batches_submitted: u64,
    pub single_copies_submitted: u64,
    pub batch_fallbacks: u64,
    pub total_bytes_copied: u64,
}

/// Backend interface executing batched or individual host-to-device copies.
pub trait ExpertTransferBackend {
    /// Submits a batch of `2..=128` disjoint copies. Returning `Err` triggers a one-time
    /// individual-copy fallback for that chunk.
    fn submit_batch(
        &mut self,
        copies: &[DmaCopyDescriptor],
        prefer_overlap: bool,
    ) -> Result<(), String>;

    /// Submits a single copy. Returning `Err` aborts execution immediately.
    fn submit_single(&mut self, copy: DmaCopyDescriptor) -> Result<(), String>;
}

/// Validates that all non-empty destination spans `[dst_offset, dst_offset + byte_len)`
/// do not overflow `u64` and do not overlap one another.
pub fn validate_disjoint_destinations(copies: &[DmaCopyDescriptor]) -> Result<(), String> {
    let mut spans: Vec<(u64, u64)> = Vec::with_capacity(copies.len());
    for (index, copy) in copies.iter().enumerate() {
        if copy.byte_len == 0 {
            continue;
        }
        let end = copy.dst_offset.checked_add(copy.byte_len).ok_or_else(|| {
            format!(
                "DMA copy {index} overflows destination range: offset={}, len={}",
                copy.dst_offset, copy.byte_len
            )
        })?;
        spans.push((copy.dst_offset, end));
    }
    spans.sort_unstable_by_key(|span| span.0);
    for pair in spans.windows(2) {
        if pair[0].1 > pair[1].0 {
            return Err(format!(
                "DMA destination ranges overlap: [{}..{}) and [{}..{})",
                pair[0].0, pair[0].1, pair[1].0, pair[1].1
            ));
        }
    }
    Ok(())
}

/// Builds a validated submission plan matching `dma_batch.hpp:70,111`.
///
/// Uses a single batched chunk when `mode != Individual`, `backend_supports_batch`, and
/// `2 <= copies.len() <= MAX_DMA_BATCH_SIZE`; otherwise emits individual copy chunks.
pub fn plan_dma_batches(
    copies: &[DmaCopyDescriptor],
    mode: DmaBatchMode,
    backend_supports_batch: bool,
) -> Result<DmaBatchPlan, String> {
    validate_disjoint_destinations(copies)?;
    let count = copies.len();
    if count == 0 {
        return Ok(DmaBatchPlan { chunks: Vec::new() });
    }
    if mode != DmaBatchMode::Individual
        && backend_supports_batch
        && count > 1
        && count <= MAX_DMA_BATCH_SIZE
    {
        return Ok(DmaBatchPlan {
            chunks: vec![DmaBatchChunk {
                mode,
                start_index: 0,
                count,
            }],
        });
    }
    let chunks = (0..count)
        .map(|index| DmaBatchChunk {
            mode: DmaBatchMode::Individual,
            start_index: index,
            count: 1,
        })
        .collect();
    Ok(DmaBatchPlan { chunks })
}

/// Builds descriptors placing `src_ids` back-to-back starting at `dst_base` with uniform
/// `blob_bytes` spacing, matching `copy_expert_blobs` in `dma_batch.hpp:107`.
pub fn build_contiguous_expert_copies(
    dst_base: u64,
    src_ids: &[u64],
    blob_bytes: u64,
) -> Result<Vec<DmaCopyDescriptor>, String> {
    let mut copies = Vec::with_capacity(src_ids.len());
    let mut cursor = dst_base;
    for &src_id in src_ids {
        copies.push(DmaCopyDescriptor {
            dst_offset: cursor,
            src_id,
            byte_len: blob_bytes,
        });
        cursor = cursor
            .checked_add(blob_bytes)
            .ok_or_else(|| {
                "build_contiguous_expert_copies: destination offset overflow".to_string()
            })?;
    }
    Ok(copies)
}

/// Executes `copies` according to [`plan_dma_batches`].
///
/// If a batched call is refused by the backend, retries those copies one by one (never
/// dropping them). Stops immediately on the first individual copy failure.
pub fn execute_dma_batches(
    backend: &mut dyn ExpertTransferBackend,
    copies: &[DmaCopyDescriptor],
    mode: DmaBatchMode,
    backend_supports_batch: bool,
    stats: &mut DmaBatchStats,
) -> Result<(), String> {
    let plan = plan_dma_batches(copies, mode, backend_supports_batch)?;
    for chunk in plan.chunks {
        let slice = &copies[chunk.start_index..chunk.start_index + chunk.count];
        match chunk.mode {
            DmaBatchMode::Batched | DmaBatchMode::BatchedPreferOverlap => {
                let prefer_overlap = chunk.mode == DmaBatchMode::BatchedPreferOverlap;
                if backend.submit_batch(slice, prefer_overlap).is_ok() {
                    stats.batches_submitted += 1;
                    for copy in slice {
                        stats.total_bytes_copied += copy.byte_len;
                    }
                } else {
                    stats.batch_fallbacks += 1;
                    for &copy in slice {
                        backend.submit_single(copy)?;
                        stats.single_copies_submitted += 1;
                        stats.total_bytes_copied += copy.byte_len;
                    }
                }
            }
            DmaBatchMode::Individual => {
                for &copy in slice {
                    backend.submit_single(copy)?;
                    stats.single_copies_submitted += 1;
                    stats.total_bytes_copied += copy.byte_len;
                }
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockTransferBackend {
        fail_batch: bool,
        fail_single_at: Option<u64>,
        batch_calls: Vec<(usize, bool)>,
        single_calls: Vec<u64>,
    }

    impl MockTransferBackend {
        fn new(fail_batch: bool, fail_single_at: Option<u64>) -> Self {
            Self {
                fail_batch,
                fail_single_at,
                batch_calls: Vec::new(),
                single_calls: Vec::new(),
            }
        }
    }

    impl ExpertTransferBackend for MockTransferBackend {
        fn submit_batch(
            &mut self,
            copies: &[DmaCopyDescriptor],
            prefer_overlap: bool,
        ) -> Result<(), String> {
            if self.fail_batch {
                return Err("batch unsupported".into());
            }
            self.batch_calls.push((copies.len(), prefer_overlap));
            Ok(())
        }

        fn submit_single(&mut self, copy: DmaCopyDescriptor) -> Result<(), String> {
            if self.fail_single_at == Some(copy.src_id) {
                return Err("single copy failed".into());
            }
            self.single_calls.push(copy.src_id);
            Ok(())
        }
    }

    #[test]
    fn batch_planner_matches_0_1_4_17_64_128_129_matrix() {
        for count in [0usize, 1, 4, 17, 64, 128, 129] {
            let src_ids: Vec<u64> = (0..count as u64).collect();
            let copies = build_contiguous_expert_copies(0, &src_ids, 4096).expect("copies ok");
            let plan = plan_dma_batches(&copies, DmaBatchMode::BatchedPreferOverlap, true)
                .expect("plan ok");
            if count == 0 {
                assert!(plan.chunks.is_empty());
            } else if count > 1 && count <= MAX_DMA_BATCH_SIZE {
                assert_eq!(plan.chunks.len(), 1);
                assert_eq!(plan.chunks[0].mode, DmaBatchMode::BatchedPreferOverlap);
                assert_eq!(plan.chunks[0].count, count);
            } else {
                assert_eq!(plan.chunks.len(), count);
                assert!(plan
                    .chunks
                    .iter()
                    .all(|chunk| chunk.mode == DmaBatchMode::Individual));
            }
        }
    }

    #[test]
    fn overlapping_and_overflowing_destinations_are_rejected() {
        let overlap = [
            DmaCopyDescriptor {
                dst_offset: 100,
                src_id: 1,
                byte_len: 64,
            },
            DmaCopyDescriptor {
                dst_offset: 150,
                src_id: 2,
                byte_len: 32,
            },
        ];
        assert!(validate_disjoint_destinations(&overlap).is_err());

        let overflow = [DmaCopyDescriptor {
            dst_offset: u64::MAX - 8,
            src_id: 1,
            byte_len: 16,
        }];
        assert!(validate_disjoint_destinations(&overflow).is_err());
    }

    #[test]
    fn batch_failure_falls_back_and_single_failure_stops() {
        let src_ids = [10u64, 20, 30, 40];
        let copies = build_contiguous_expert_copies(0, &src_ids, 128).expect("copies ok");
        let mut backend = MockTransferBackend::new(true, None);
        let mut stats = DmaBatchStats::default();
        execute_dma_batches(&mut backend, &copies, DmaBatchMode::Batched, true, &mut stats)
            .expect("fallback succeeds");
        assert_eq!(stats.batches_submitted, 0);
        assert_eq!(stats.batch_fallbacks, 1);
        assert_eq!(stats.single_copies_submitted, 4);
        assert_eq!(stats.total_bytes_copied, 512);
        assert_eq!(backend.single_calls, vec![10, 20, 30, 40]);

        let mut fail_backend = MockTransferBackend::new(true, Some(30));
        let mut fail_stats = DmaBatchStats::default();
        assert!(execute_dma_batches(
            &mut fail_backend,
            &copies,
            DmaBatchMode::Batched,
            true,
            &mut fail_stats
        )
        .is_err());
        assert_eq!(fail_backend.single_calls, vec![10, 20]);
    }
}
