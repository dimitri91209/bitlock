// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Pure-integer cache-complement planner, `ExpertSource` trait, lend-region sizing,
//! contiguous pin-range merging, and remote-prefill delegation wrapper.
//!
//! Ported from `Strata/Strata/include/strata/core/expert_source.hpp` and
//! `Strata/Strata/src/core/expert_source.cpp` (`detail::make_cache_complement_plan`,
//! `detail::choose_resident_keep_from`, `detail::append_stage_lend_regions`,
//! `detail::exchange_cache_complement`, and pin-by-need range merging), plus
//! `Strata/Strata/include/strata/core/remote_experts.hpp` (`RemotePrefillSource`).
//!
//! All byte accounting uses checked integer arithmetic (`u64`/`usize`), zero floats,
//! and standard Rust `std` only so the planner runs identically on every OS and CPU.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu` (hybrid runtime & tests).
//! Calls: `std::sync::atomic` only (zero GPU/OS/codec duplication).

use std::sync::atomic::{AtomicU64, Ordering};

/// Sentinel offset indicating an expert is absent from the compact host complement copy
/// and must fall back to the backing file mapping (or GPU resident slot).
pub const NO_CACHE_COMPLEMENT: u64 = u64::MAX;

/// Canonical `(layer, expert)` identifier for cache complement and pin-range planning.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ExpertPair {
    pub layer: usize,
    pub expert: usize,
}

impl ExpertPair {
    /// Construct a new `(layer, expert)` coordinate.
    #[inline]
    pub const fn new(layer: usize, expert: usize) -> Self {
        Self { layer, expert }
    }
}

/// Abstract source of serialized NVFP4 expert weight blobs (`[gate|up|down|scales]`).
///
/// Mirrors `strata::core::ExpertSource` without raw C++ pointers or OS-specific mmap calls.
pub trait ExpertSource: Send + Sync {
    /// Returns the exact serialized byte size of every expert blob in `layer`.
    fn blob_bytes(&self, layer: usize) -> Option<u64>;

    /// Copies the serialized blob for `(layer, expert)` into `dst` (`dst.len() == blob_bytes(layer)`).
    fn copy_blob(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String>;

    /// Copies `layers.len()` blobs into matching destination slices.
    /// Backends backed by storage drives may override this to coalesce neighbouring reads.
    fn copy_blobs(
        &self,
        layers: &[usize],
        experts: &[usize],
        dsts: &mut [&mut [u8]],
    ) -> Result<(), String> {
        if layers.len() != experts.len() || layers.len() != dsts.len() {
            return Err(format!(
                "copy_blobs length mismatch: layers={}, experts={}, dsts={}",
                layers.len(),
                experts.len(),
                dsts.len()
            ));
        }
        for index in 0..layers.len() {
            self.copy_blob(layers[index], experts[index], dsts[index])?;
        }
        Ok(())
    }

    /// Returns `true` when `(layer, expert)` resides in page-locked / DMA-ready host memory.
    fn is_pinned(&self, _layer: usize, _expert: usize) -> bool {
        false
    }

    /// Returns `true` when calling `warm` can prefetch future pages or staging slots.
    fn supports_warm(&self) -> bool {
        false
    }

    /// Best-effort advisory hint to start warming `experts` in `layer`. Never alters outputs.
    fn warm(&self, _layer: usize, _experts: &[usize]) {}

    /// Best-effort demand prefetch hint for the experts of `layer` needed immediately.
    fn prefetch_batch(&self, _layer: usize, _experts: &[usize]) {}
}

/// Compact host-RAM offset plan holding every expert absent from the GPU resident tiers
/// (plus any optional prompt-path lend-region tail slots that fit within budget).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct CacheComplementPlan {
    pub num_layers: usize,
    pub num_experts: usize,
    /// Flattened `[layer * num_experts + expert]` byte offsets into the compact host copy,
    /// or [`NO_CACHE_COMPLEMENT`] when the expert is omitted from the compact copy.
    pub offsets: Vec<u64>,
    /// Total compact host-RAM bytes consumed by all included experts.
    pub total_bytes: u64,
}

impl CacheComplementPlan {
    /// Builds compact byte offsets for all experts absent from both `primary_gpu_pairs`
    /// and `additional_gpu_pairs`.
    ///
    /// Rejects invalid geometry, out-of-range pairs, duplicates within either tier,
    /// overlap between the two GPU tiers, zero-sized layer blobs, and byte overflow.
    pub fn build(
        num_layers: usize,
        num_experts: usize,
        layer_blob_bytes: &[u64],
        primary_gpu_pairs: &[ExpertPair],
        additional_gpu_pairs: &[ExpertPair],
    ) -> Result<Self, String> {
        if num_layers == 0 || num_experts == 0 || layer_blob_bytes.len() != num_layers {
            return Err("cache complement: invalid geometry or layer_blob_bytes length".into());
        }
        let total_entries = num_layers
            .checked_mul(num_experts)
            .ok_or_else(|| "cache complement: index table size overflows usize".to_string())?;
        for &blob_len in layer_blob_bytes {
            if blob_len == 0 {
                return Err("cache complement: layer has zero-sized expert blobs".into());
            }
        }

        // Bit 0 marks primary GPU residents; bit 1 marks additional GPU tier residents.
        const PRIMARY_BIT: u8 = 1;
        const ADDITIONAL_BIT: u8 = 2;
        let mut omitted = vec![0u8; total_entries];

        let mut mark_tier = |pairs: &[ExpertPair], bit: u8, label: &str| -> Result<(), String> {
            for &pair in pairs {
                if pair.layer >= num_layers || pair.expert >= num_experts {
                    return Err(format!(
                        "cache complement: {label} pair ({}, {}) is outside geometry {}x{}",
                        pair.layer, pair.expert, num_layers, num_experts
                    ));
                }
                let index = pair.layer * num_experts + pair.expert;
                if (omitted[index] & bit) != 0 {
                    return Err(format!(
                        "cache complement: duplicate {label} pair ({}, {})",
                        pair.layer, pair.expert
                    ));
                }
                if bit == ADDITIONAL_BIT && (omitted[index] & PRIMARY_BIT) != 0 {
                    return Err(format!(
                        "cache complement: primary and additional GPU tiers overlap at ({}, {})",
                        pair.layer, pair.expert
                    ));
                }
                omitted[index] |= bit;
            }
            Ok(())
        };

        mark_tier(primary_gpu_pairs, PRIMARY_BIT, "primary GPU")?;
        mark_tier(additional_gpu_pairs, ADDITIONAL_BIT, "additional GPU")?;

        let mut offsets = vec![NO_CACHE_COMPLEMENT; total_entries];
        let mut total_bytes: u64 = 0;

        for layer in 0..num_layers {
            let blob_len = layer_blob_bytes[layer];
            let row_base = layer * num_experts;
            for expert in 0..num_experts {
                let index = row_base + expert;
                if omitted[index] != 0 {
                    continue;
                }
                offsets[index] = total_bytes;
                total_bytes = total_bytes
                    .checked_add(blob_len)
                    .ok_or_else(|| "cache complement: total byte size overflows u64".to_string())?;
            }
        }

        // Reject sentinel collision so NO_CACHE_COMPLEMENT remains unambiguous.
        if total_bytes == NO_CACHE_COMPLEMENT {
            return Err("cache complement: total byte size collides with sentinel".into());
        }

        Ok(Self {
            num_layers,
            num_experts,
            offsets,
            total_bytes,
        })
    }

    /// Computes the flattened table index for `(layer, expert)`, or `None` if out of bounds.
    #[inline]
    pub fn flat_index(&self, layer: usize, expert: usize) -> Option<usize> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return None;
        }
        layer.checked_mul(self.num_experts)?.checked_add(expert)
    }

    /// Returns the compact-copy byte offset for `(layer, expert)`, or `None` if absent.
    #[inline]
    pub fn offset_of(&self, layer: usize, expert: usize) -> Option<u64> {
        let index = self.flat_index(layer, expert)?;
        resolve_offset_or_fallback(index, &self.offsets)
    }

    /// Returns `true` when `(layer, expert)` is stored in the compact host complement.
    #[inline]
    pub fn has_resident(&self, layer: usize, expert: usize) -> bool {
        self.offset_of(layer, expert).is_some()
    }

    /// Appends each stage's tail lend-region experts that still fit within `cap_bytes`.
    ///
    /// Validates every region before mutating `self`. A pair already present is skipped.
    /// When one stage runs out of room under `cap_bytes`, that stage stops walking and
    /// subsequent stages still attempt their own pairs (matching `expert_source.cpp:239`).
    pub fn append_stage_lend_regions(
        &mut self,
        layer_blob_bytes: &[u64],
        cap_bytes: u64,
        regions: &[&[ExpertPair]],
    ) -> Result<usize, String> {
        if layer_blob_bytes.len() != self.num_layers {
            return Err("append_stage_lend_regions: layer_blob_bytes length mismatch".into());
        }
        if self.total_bytes > cap_bytes {
            return Err("append_stage_lend_regions: existing complement exceeds cap_bytes".into());
        }

        // Validate all regions up front so errors leave the plan completely unchanged.
        let mut scratch = Vec::new();
        for &region in regions {
            scratch.clear();
            scratch.reserve(region.len());
            for &pair in region {
                if pair.layer >= self.num_layers || pair.expert >= self.num_experts {
                    return Err(format!(
                        "append_stage_lend_regions: pair ({}, {}) outside geometry",
                        pair.layer, pair.expert
                    ));
                }
                scratch.push(pair);
            }
            scratch.sort_unstable();
            for window in scratch.windows(2) {
                if window[0] == window[1] {
                    return Err(format!(
                        "append_stage_lend_regions: stage repeats pair ({}, {})",
                        window[0].layer, window[0].expert
                    ));
                }
            }
        }

        let mut added: usize = 0;
        for &region in regions {
            for &pair in region {
                let index = pair.layer * self.num_experts + pair.expert;
                if self.offsets[index] != NO_CACHE_COMPLEMENT {
                    continue;
                }
                let blob_len = layer_blob_bytes[pair.layer];
                if blob_len > cap_bytes - self.total_bytes {
                    break;
                }
                self.offsets[index] = self.total_bytes;
                self.total_bytes += blob_len;
                added += 1;
            }
        }
        Ok(added)
    }

    /// Exchanges residency in-place when `incoming` moves to the GPU cache and `outgoing`
    /// is evicted back into RAM: `outgoing` inherits `incoming`'s compact-copy offset.
    ///
    /// Returns `false` without mutating state unless `incoming` is currently present and
    /// `outgoing` is currently absent and distinct.
    pub fn exchange(&mut self, incoming: ExpertPair, outgoing: ExpertPair) -> bool {
        let (Some(in_idx), Some(out_idx)) = (
            self.flat_index(incoming.layer, incoming.expert),
            self.flat_index(outgoing.layer, outgoing.expert),
        ) else {
            return false;
        };
        exchange_cache_complement_offsets(&mut self.offsets, in_idx, out_idx)
    }
}

/// Resolves an expert's compact-copy byte offset, returning `None` when the caller must
/// use the backing file-mapping fallback instead.
#[inline]
pub fn resolve_offset_or_fallback(index: usize, offsets: &[u64]) -> Option<u64> {
    let &offset = offsets.get(index)?;
    if offset == NO_CACHE_COMPLEMENT {
        None
    } else {
        Some(offset)
    }
}

/// Moves `incoming_index`'s compact-copy offset to `outgoing_index` in place.
///
/// Mirrors `strata::core::detail::exchange_cache_complement`.
pub fn exchange_cache_complement_offsets(
    offsets: &mut [u64],
    incoming_index: usize,
    outgoing_index: usize,
) -> bool {
    if incoming_index == outgoing_index
        || incoming_index >= offsets.len()
        || outgoing_index >= offsets.len()
    {
        return false;
    }
    if offsets[incoming_index] == NO_CACHE_COMPLEMENT
        || offsets[outgoing_index] != NO_CACHE_COMPLEMENT
    {
        return false;
    }
    offsets[outgoing_index] = offsets[incoming_index];
    offsets[incoming_index] = NO_CACHE_COMPLEMENT;
    true
}

/// Chooses the lowest GPU-cache slot index whose expert is mirrored in host RAM too,
/// scanning backward from the tail of `slot_bytes` down to `lend_from`.
///
/// Returns `None` when `base_bytes` alone exceeds `budget`. Returns `Some(slot_bytes.len())`
/// when `base_bytes` fits but no lend-region slot fits.
pub fn choose_resident_keep_from(
    slot_bytes: &[u64],
    base_bytes: u64,
    budget: u64,
    lend_from: usize,
) -> Option<usize> {
    if base_bytes > budget {
        return None;
    }
    let total_slots = slot_bytes.len();
    let clamped_lend_from = lend_from.min(total_slots);
    let mut keep = total_slots;
    let mut used = base_bytes;
    while keep > clamped_lend_from {
        let next_bytes = slot_bytes[keep - 1];
        if next_bytes > budget - used {
            break;
        }
        used += next_bytes;
        keep -= 1;
    }
    Some(keep)
}

/// Contiguous byte extent inside a padded host expert arena, ordered by registration priority.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PinRange {
    pub offset: u64,
    pub length: u64,
}

/// Merges prioritized `(layer, expert)` pairs into contiguous byte ranges for host pinning
/// (`STRATA_PIN_BY_NEED` from `expert_source.cpp:4647-4677`).
///
/// Adjacent blobs inside the same priority tier (`index < first_tier_count` vs tail tier)
/// coalesce into one range carrying the best (lowest) rank of its members, minimizing
/// OS/driver page-registration calls while keeping the hottest experts registered first.
pub fn merge_pin_ranges(
    num_layers: usize,
    num_experts: usize,
    layer_strides: &[u64],
    ranked_pairs: &[ExpertPair],
    first_tier_count: usize,
) -> Result<Vec<PinRange>, String> {
    if num_layers == 0 || num_experts == 0 || layer_strides.len() != num_layers {
        return Err("merge_pin_ranges: invalid geometry or layer_strides length".into());
    }
    let total_entries = num_layers
        .checked_mul(num_experts)
        .ok_or_else(|| "merge_pin_ranges: table size overflows usize".to_string())?;

    let mut layer_base_offsets = Vec::with_capacity(num_layers);
    let mut cursor: u64 = 0;
    for &stride in layer_strides {
        if stride == 0 {
            return Err("merge_pin_ranges: layer stride must be non-zero".into());
        }
        layer_base_offsets.push(cursor);
        let layer_span = stride
            .checked_mul(num_experts as u64)
            .ok_or_else(|| "merge_pin_ranges: layer byte span overflows u64".to_string())?;
        cursor = cursor
            .checked_add(layer_span)
            .ok_or_else(|| "merge_pin_ranges: total arena size overflows u64".to_string())?;
    }

    #[derive(Clone, Copy)]
    struct Extent {
        offset: u64,
        length: u64,
        best_rank: usize,
        tier: u8,
    }

    let mut seen = vec![false; total_entries];
    let mut extents = Vec::with_capacity(ranked_pairs.len());
    for (rank, &pair) in ranked_pairs.iter().enumerate() {
        if pair.layer >= num_layers || pair.expert >= num_experts {
            continue;
        }
        let flat = pair.layer * num_experts + pair.expert;
        if seen[flat] {
            continue;
        }
        seen[flat] = true;
        let stride = layer_strides[pair.layer];
        let offset = layer_base_offsets[pair.layer] + (pair.expert as u64) * stride;
        let tier = if rank < first_tier_count { 0 } else { 1 };
        extents.push(Extent {
            offset,
            length: stride,
            best_rank: rank,
            tier,
        });
    }

    extents.sort_unstable_by_key(|extent| extent.offset);

    let mut merged: Vec<Extent> = Vec::with_capacity(extents.len());
    for extent in extents {
        if let Some(last) = merged.last_mut() {
            if last.offset.saturating_add(last.length) == extent.offset && last.tier == extent.tier {
                last.length += extent.length;
                if extent.best_rank < last.best_rank {
                    last.best_rank = extent.best_rank;
                }
                continue;
            }
        }
        merged.push(extent);
    }

    merged.sort_by_key(|extent| extent.best_rank);
    Ok(merged
        .into_iter()
        .map(|extent| PinRange {
            offset: extent.offset,
            length: extent.length,
        })
        .collect())
}

/// Optional secondary/helper GPU expert cache queried during prefill staging so blobs
/// already resident on an idle helper GPU avoid redundant disk reads.
pub trait RemotePrefillHelper: Send + Sync {
    /// Returns `true` when this helper currently holds `(layer, expert)` in its cache.
    fn holds(&self, layer: usize, expert: usize) -> bool;

    /// Copies every cached `(layers[i], experts[i])` into `dsts[i]` and marks `hits[i] = true`.
    /// Entries already marked `true` in `hits` or absent from this helper are left untouched.
    fn copy_cached_blobs(
        &self,
        layers: &[usize],
        experts: &[usize],
        dsts: &mut [&mut [u8]],
        hits: &mut [bool],
    ) -> Result<(), String>;
}

/// Delegation wrapper implementing `ExpertSource` by pulling hits from idle helper GPUs
/// first and forwarding all remaining misses to `fallback`.
///
/// Mirrors `strata::core::RemotePrefillSource` (`remote_experts.hpp:113-171`).
pub struct RemotePrefillSource<'a, F: ExpertSource> {
    fallback: &'a F,
    helpers: &'a [&'a dyn RemotePrefillHelper],
    helper_blobs: AtomicU64,
    helper_bytes: AtomicU64,
}

impl<'a, F: ExpertSource> RemotePrefillSource<'a, F> {
    /// Wraps `fallback` with an ordered list of helper caches checked before fallback reads.
    pub fn new(fallback: &'a F, helpers: &'a [&'a dyn RemotePrefillHelper]) -> Self {
        Self {
            fallback,
            helpers,
            helper_blobs: AtomicU64::new(0),
            helper_bytes: AtomicU64::new(0),
        }
    }

    /// Returns `true` if any helper currently reports holding `(layer, expert)`.
    pub fn held_by_helper(&self, layer: usize, expert: usize) -> bool {
        self.helpers
            .iter()
            .any(|helper| helper.holds(layer, expert))
    }

    /// Cumulative number of expert blobs served from helper caches.
    pub fn helper_blobs(&self) -> u64 {
        self.helper_blobs.load(Ordering::Relaxed)
    }

    /// Cumulative number of bytes served from helper caches.
    pub fn helper_bytes(&self) -> u64 {
        self.helper_bytes.load(Ordering::Relaxed)
    }
}

impl<'a, F: ExpertSource> ExpertSource for RemotePrefillSource<'a, F> {
    fn blob_bytes(&self, layer: usize) -> Option<u64> {
        self.fallback.blob_bytes(layer)
    }

    fn copy_blob(&self, layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
        let mut hits = [false];
        let layers = [layer];
        let experts = [expert];
        let mut dsts = [dst];
        for helper in self.helpers {
            if helper.holds(layer, expert) {
                helper.copy_cached_blobs(&layers, &experts, &mut dsts, &mut hits)?;
                if hits[0] {
                    self.helper_blobs.fetch_add(1, Ordering::Relaxed);
                    self.helper_bytes
                        .fetch_add(dsts[0].len() as u64, Ordering::Relaxed);
                    return Ok(());
                }
            }
        }
        self.fallback.copy_blob(layer, expert, dsts[0])
    }

    fn copy_blobs(
        &self,
        layers: &[usize],
        experts: &[usize],
        dsts: &mut [&mut [u8]],
    ) -> Result<(), String> {
        if layers.len() != experts.len() || layers.len() != dsts.len() {
            return Err("RemotePrefillSource::copy_blobs length mismatch".into());
        }
        if layers.is_empty() {
            return Ok(());
        }
        let mut hits = vec![false; layers.len()];
        for helper in self.helpers {
            helper.copy_cached_blobs(layers, experts, dsts, &mut hits)?;
        }

        let mut served_blobs: u64 = 0;
        let mut served_bytes: u64 = 0;
        for (index, &was_hit) in hits.iter().enumerate() {
            if was_hit {
                served_blobs += 1;
                served_bytes += dsts[index].len() as u64;
            } else {
                self.fallback
                    .copy_blob(layers[index], experts[index], dsts[index])?;
            }
        }
        if served_blobs > 0 {
            self.helper_blobs.fetch_add(served_blobs, Ordering::Relaxed);
            self.helper_bytes.fetch_add(served_bytes, Ordering::Relaxed);
        }
        Ok(())
    }

    fn is_pinned(&self, layer: usize, expert: usize) -> bool {
        if self.held_by_helper(layer, expert) {
            false
        } else {
            self.fallback.is_pinned(layer, expert)
        }
    }

    fn supports_warm(&self) -> bool {
        self.fallback.supports_warm()
    }

    fn warm(&self, layer: usize, experts: &[usize]) {
        self.fallback.warm(layer, experts);
    }

    fn prefetch_batch(&self, layer: usize, experts: &[usize]) {
        self.fallback.prefetch_batch(layer, experts);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn complement_plan_excludes_gpu_tiers_and_exchanges() {
        let mut plan = CacheComplementPlan::build(
            2,
            3,
            &[100, 200],
            &[ExpertPair::new(0, 1)],
            &[ExpertPair::new(1, 0)],
        )
        .expect("valid plan");

        assert_eq!(plan.total_bytes, 100 + 100 + 200 + 200);
        assert_eq!(plan.offset_of(0, 0), Some(0));
        assert_eq!(plan.offset_of(0, 1), None);
        assert_eq!(plan.offset_of(0, 2), Some(100));
        assert_eq!(plan.offset_of(1, 0), None);
        assert_eq!(plan.offset_of(1, 1), Some(200));
        assert_eq!(plan.offset_of(1, 2), Some(400));

        // Exchange swaps (0, 2) out to GPU and (0, 1) into RAM at offset 100.
        assert!(plan.exchange(ExpertPair::new(0, 2), ExpertPair::new(0, 1)));
        assert_eq!(plan.offset_of(0, 2), None);
        assert_eq!(plan.offset_of(0, 1), Some(100));
        // Repeating the same exchange fails cleanly without mutating state.
        assert!(!plan.exchange(ExpertPair::new(0, 2), ExpertPair::new(0, 1)));
    }

    #[test]
    fn complement_plan_rejects_overlap_duplicates_and_zero_blobs() {
        assert!(CacheComplementPlan::build(
            1,
            2,
            &[64],
            &[ExpertPair::new(0, 0)],
            &[ExpertPair::new(0, 0)],
        )
        .is_err());

        assert!(CacheComplementPlan::build(
            1,
            2,
            &[64],
            &[ExpertPair::new(0, 1), ExpertPair::new(0, 1)],
            &[],
        )
        .is_err());

        assert!(CacheComplementPlan::build(1, 2, &[0], &[], &[]).is_err());
    }

    #[test]
    fn append_stage_lend_regions_skips_present_and_continues_after_cap() {
        let mut plan = CacheComplementPlan::build(
            2,
            3,
            &[100, 50],
            &[
                ExpertPair::new(0, 0),
                ExpertPair::new(0, 1),
                ExpertPair::new(1, 0),
                ExpertPair::new(1, 1),
            ],
            &[],
        )
        .expect("valid plan");
        assert_eq!(plan.total_bytes, 150);

        let stage0 = [
            ExpertPair::new(0, 2), // already present -> skip
            ExpertPair::new(0, 0), // +100 would reach 250 > cap 210 -> stop stage0
            ExpertPair::new(0, 1),
        ];
        let stage1 = [
            ExpertPair::new(1, 0), // +50 fits (200 <= 210)
            ExpertPair::new(1, 1), // +50 exceeds 210 -> stop stage1
        ];
        let added = plan
            .append_stage_lend_regions(&[100, 50], 210, &[&stage0, &stage1])
            .expect("lend regions valid");
        assert_eq!(added, 1);
        assert_eq!(plan.offset_of(1, 0), Some(150));
        assert_eq!(plan.offset_of(0, 0), None);
        assert_eq!(plan.total_bytes, 200);

        // Duplicate pair inside a region must fail without mutating plan.
        let bad = [ExpertPair::new(0, 0), ExpertPair::new(0, 0)];
        assert!(plan
            .append_stage_lend_regions(&[100, 50], 500, &[&bad])
            .is_err());
        assert_eq!(plan.total_bytes, 200);
    }

    #[test]
    fn choose_resident_keep_from_respects_budget_and_lend_floor() {
        let slot_bytes = [100, 100, 100, 100];
        assert_eq!(choose_resident_keep_from(&slot_bytes, 500, 400, 1), None);
        assert_eq!(choose_resident_keep_from(&slot_bytes, 100, 250, 0), Some(3));
        assert_eq!(choose_resident_keep_from(&slot_bytes, 100, 1000, 2), Some(2));
        assert_eq!(choose_resident_keep_from(&slot_bytes, 100, 150, 0), Some(4));
    }

    #[test]
    fn merge_pin_ranges_coalesces_adjacent_same_tier_only() {
        let ranked = [
            ExpertPair::new(0, 1), // off 4096, tier 0, rank 0
            ExpertPair::new(0, 2), // off 8192, tier 0, rank 1 -> merges with (0,1)
            ExpertPair::new(0, 1), // duplicate -> ignored
            ExpertPair::new(0, 3), // off 12288, tier 1, rank 3 -> must NOT merge across tiers
            ExpertPair::new(1, 0), // off 16384, tier 1, rank 4 -> merges with (0,3)
        ];
        let ranges = merge_pin_ranges(2, 4, &[4096, 8192], &ranked, 3).expect("merge ok");
        assert_eq!(
            ranges,
            vec![
                PinRange {
                    offset: 4096,
                    length: 8192
                },
                PinRange {
                    offset: 12288,
                    length: 12288
                },
            ]
        );
    }

    struct StubSource {
        fill: u8,
        blob_len: u64,
    }

    impl ExpertSource for StubSource {
        fn blob_bytes(&self, _layer: usize) -> Option<u64> {
            Some(self.blob_len)
        }

        fn copy_blob(&self, _layer: usize, expert: usize, dst: &mut [u8]) -> Result<(), String> {
            dst.fill(self.fill.wrapping_add(expert as u8));
            Ok(())
        }

        fn is_pinned(&self, _layer: usize, _expert: usize) -> bool {
            true
        }
    }

    struct StubHelper {
        held_expert: usize,
        fill: u8,
    }

    impl RemotePrefillHelper for StubHelper {
        fn holds(&self, _layer: usize, expert: usize) -> bool {
            expert == self.held_expert
        }

        fn copy_cached_blobs(
            &self,
            _layers: &[usize],
            experts: &[usize],
            dsts: &mut [&mut [u8]],
            hits: &mut [bool],
        ) -> Result<(), String> {
            for index in 0..experts.len() {
                if !hits[index] && experts[index] == self.held_expert {
                    dsts[index].fill(self.fill);
                    hits[index] = true;
                }
            }
            Ok(())
        }
    }

    #[test]
    fn remote_prefill_source_serves_helper_hits_and_delegates_misses() {
        let fallback = StubSource {
            fill: 0x10,
            blob_len: 8,
        };
        let helper = StubHelper {
            held_expert: 2,
            fill: 0xEE,
        };
        let helpers: [&dyn RemotePrefillHelper; 1] = [&helper];
        let source = RemotePrefillSource::new(&fallback, &helpers);

        assert!(!source.is_pinned(0, 2));
        assert!(source.is_pinned(0, 1));

        let mut buf0 = [0u8; 8];
        let mut buf1 = [0u8; 8];
        let mut dsts: [&mut [u8]; 2] = [&mut buf0, &mut buf1];
        source
            .copy_blobs(&[0, 0], &[2, 1], &mut dsts)
            .expect("copy_blobs ok");
        assert_eq!(buf0, [0xEE; 8]);
        assert_eq!(buf1, [0x11; 8]);
        assert_eq!(source.helper_blobs(), 1);
        assert_eq!(source.helper_bytes(), 8);
    }
}
