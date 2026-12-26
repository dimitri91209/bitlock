// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! OS-agnostic hot/cold expert residency cache for hybrid CPU+GPU NVFP4 execution.
//!
//! Unifies and ports the pure scheduling/residency state machine from:
//! - `Strata-orig/src/core/expert_cache.cpp` (`residency_`, `layer_slot_range`,
//!   `open_sized` 256-byte aligned slot offsets, `reuse_clock_` / `reuse_resident` /
//!   `commit_reuse`, elastic `slots_within` / `shrink` / `grow`).
//! - `Strata-orig/docs/DISJOINT_EXPERT_CACHE.md` (`PeerOwnershipGuard` live ownership
//!   filter preventing primary promotion of experts already held by a helper GPU).
//! - `Strata-orig/docs/VRAM_ELASTIC.md` (segment-granularity shrink/grow with minimum
//!   slot floor so live prompt-path loans are never unmapped).
//! - `03_strata_flydsl_bridge/include/strata_flydsl.h` (`Placement`-compatible slot
//!   residency queries and batched route classification).
//!
//! Strictly pure Rust `std`, exact integer counters (`u64` timestamps/frequencies,
//! `0` floats), zero OS/CUDA/HIP/Vulkan dependencies so every CPU/OS can test it
//! deterministically without a GPU (`Core Rules 1, 2, 4, 14`).
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::{mod, hybrid_parity_tests}`.
//! Calls: `std` only.

/// Sentinel representing a non-resident `(layer, expert)` pair in the residency table.
pub const NOT_RESIDENT: i32 = -1;

/// Required byte alignment for every expert blob slot (`256 B` for coalesced GPU vector loads).
pub const EXPERT_SLOT_ALIGNMENT_BYTES: u64 = 256;

/// Live peer-GPU ownership check preventing duplicate promotion of helper-owned experts
/// (`Strata-orig/docs/DISJOINT_EXPERT_CACHE.md`).
///
/// Asked live on each promotion candidate rather than via a stale load-time bitmask so
/// dynamic helper tier swaps are respected immediately.
pub trait PeerOwnershipGuard {
    fn holds(&self, layer: u32, expert: u32) -> bool;
}

/// Default no-op ownership guard for single-GPU execution.
#[derive(Clone, Copy, Debug, Default)]
pub struct NoPeerOwnership;

impl PeerOwnershipGuard for NoPeerOwnership {
    #[inline]
    fn holds(&self, _layer: u32, _expert: u32) -> bool {
        false
    }
}

/// Eviction victim selection policy when a layer or global arena is full.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum EvictionPolicy {
    /// Round-robin clock hand per layer matching `Strata-orig::ExpertCache::reuse_resident`.
    #[default]
    Clock,
    /// Evict the resident expert with the smallest integer access sequence number.
    Lru,
    /// Evict the resident expert with the smallest integer hit count (tie-break by oldest sequence).
    Lfu,
}

/// Slot-level layout descriptor backing uniform or variable-size 256-byte-aligned experts.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ExpertSlotLayout {
    total_slots: u32,
    uniform_blob_bytes: u64,
    /// Empty for uniform slots; length `total_slots + 1` with monotonic 256-B aligned ends for sized slots.
    offsets: Vec<u64>,
    total_bytes: u64,
}

impl ExpertSlotLayout {
    /// Construct a uniform slot layout where each slot is rounded up to `EXPERT_SLOT_ALIGNMENT_BYTES`.
    pub fn uniform(total_slots: u32, blob_bytes: u64) -> Result<Self, String> {
        if total_slots == 0 || blob_bytes == 0 {
            return Err("ExpertSlotLayout::uniform: total_slots and blob_bytes must be positive".to_string());
        }
        let aligned = align_up_256(blob_bytes)?;
        let total_bytes = (total_slots as u64)
            .checked_mul(aligned)
            .ok_or_else(|| "ExpertSlotLayout::uniform: total_bytes overflow".to_string())?;
        Ok(Self {
            total_slots,
            uniform_blob_bytes: aligned,
            offsets: Vec::new(),
            total_bytes,
        })
    }

    /// Construct a variable-size slot layout with 256-byte-aligned offsets matching `open_sized`.
    pub fn sized(slot_bytes: &[u64]) -> Result<Self, String> {
        if slot_bytes.is_empty() {
            return Err("ExpertSlotLayout::sized: slot_bytes must not be empty".to_string());
        }
        let total_slots = u32::try_from(slot_bytes.len())
            .map_err(|_| "ExpertSlotLayout::sized: slot count exceeds u32::MAX".to_string())?;
        let mut offsets = Vec::with_capacity(slot_bytes.len() + 1);
        offsets.push(0);
        let mut max_aligned = 0u64;
        let mut cursor = 0u64;
        for &raw in slot_bytes {
            if raw == 0 {
                return Err("ExpertSlotLayout::sized: every slot size must be positive".to_string());
            }
            let aligned = align_up_256(raw)?;
            cursor = cursor
                .checked_add(aligned)
                .ok_or_else(|| "ExpertSlotLayout::sized: total_bytes overflow".to_string())?;
            offsets.push(cursor);
            if aligned > max_aligned {
                max_aligned = aligned;
            }
        }
        Ok(Self {
            total_slots,
            uniform_blob_bytes: max_aligned,
            offsets,
            total_bytes: cursor,
        })
    }

    #[inline]
    pub fn total_slots(&self) -> u32 {
        self.total_slots
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    #[inline]
    pub fn max_slot_bytes(&self) -> u64 {
        self.uniform_blob_bytes
    }

    /// Return the byte offset of `slot` within the cache arena, or `None` if out of range.
    #[inline]
    pub fn slot_offset(&self, slot: u32) -> Option<u64> {
        if slot >= self.total_slots {
            return None;
        }
        if self.offsets.is_empty() {
            Some((slot as u64) * self.uniform_blob_bytes)
        } else {
            Some(self.offsets[slot as usize])
        }
    }

    /// Return the aligned byte length of `slot`, or `None` if out of range.
    #[inline]
    pub fn slot_bytes(&self, slot: u32) -> Option<u64> {
        if slot >= self.total_slots {
            return None;
        }
        if self.offsets.is_empty() {
            Some(self.uniform_blob_bytes)
        } else {
            let idx = slot as usize;
            Some(self.offsets[idx + 1] - self.offsets[idx])
        }
    }

    /// Count how many leading slots end at or before `bytes` (`slots_within`).
    pub fn slots_within(&self, bytes: u64) -> u32 {
        if bytes >= self.total_bytes {
            return self.total_slots;
        }
        if bytes == 0 {
            return 0;
        }
        if self.offsets.is_empty() {
            (bytes / self.uniform_blob_bytes).min(self.total_slots as u64) as u32
        } else {
            // offsets[i + 1] is the exclusive end byte of slot i.
            let ends = &self.offsets[1..];
            ends.partition_point(|&end| end <= bytes) as u32
        }
    }
}

/// Pure segment-resize state machine mirroring `VRAM_ELASTIC.md` without CUDA/Vulkan calls.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ElasticSegmentState {
    segment_bytes: u64,
    total_segments: u32,
    mapped_segments: u32,
    total_reserved_bytes: u64,
}

impl ElasticSegmentState {
    /// Create a fully mapped elastic segment tracker covering `total_bytes`.
    pub fn new(total_bytes: u64, segment_bytes: u64) -> Result<Self, String> {
        if total_bytes == 0 || segment_bytes == 0 {
            return Err("ElasticSegmentState::new: sizes must be positive".to_string());
        }
        let seg_count_u64 = total_bytes.div_ceil(segment_bytes);
        let total_segments = u32::try_from(seg_count_u64)
            .map_err(|_| "ElasticSegmentState::new: segment count exceeds u32::MAX".to_string())?;
        Ok(Self {
            segment_bytes,
            total_segments,
            mapped_segments: total_segments,
            total_reserved_bytes: total_bytes,
        })
    }

    #[inline]
    pub fn mapped_segments(&self) -> u32 {
        self.mapped_segments
    }

    #[inline]
    pub fn total_segments(&self) -> u32 {
        self.total_segments
    }

    #[inline]
    pub fn mapped_bytes(&self) -> u64 {
        if self.mapped_segments >= self.total_segments {
            self.total_reserved_bytes
        } else {
            (self.mapped_segments as u64) * self.segment_bytes
        }
    }

    /// Compute the new mapped segment count when shrinking to retain at least `keep_bytes`.
    /// Never unmaps below `min_keep_bytes` (e.g. `128` slots + smallest prompt-path loan).
    pub fn plan_shrink(&self, keep_bytes: u64, min_keep_bytes: u64) -> (u32, u64) {
        let clamped_keep = keep_bytes.max(min_keep_bytes).min(self.total_reserved_bytes);
        let needed_segs = clamped_keep.div_ceil(self.segment_bytes).min(self.total_segments as u64) as u32;
        let target = needed_segs.min(self.mapped_segments);
        let bytes = if target >= self.total_segments {
            self.total_reserved_bytes
        } else {
            (target as u64) * self.segment_bytes
        };
        (target, bytes)
    }

    /// Compute the new mapped segment count when growing up to `want_bytes`.
    pub fn plan_grow(&self, want_bytes: u64) -> (u32, u64) {
        let mut segs = self.mapped_segments;
        let mut cur = self.mapped_bytes();
        while segs < self.total_segments {
            let next_seg_size = if segs + 1 == self.total_segments {
                self.total_reserved_bytes - (segs as u64) * self.segment_bytes
            } else {
                self.segment_bytes
            };
            if cur.saturating_add(next_seg_size) > want_bytes {
                break;
            }
            cur += next_seg_size;
            segs += 1;
        }
        (segs, cur)
    }

    /// Commit a previously planned segment count (caller already performed device unmap/map).
    pub fn commit_mapped_segments(&mut self, mapped_segments: u32) -> Result<(), String> {
        if mapped_segments > self.total_segments {
            return Err(format!(
                "ElasticSegmentState::commit_mapped_segments: {mapped_segments} > {}",
                self.total_segments
            ));
        }
        self.mapped_segments = mapped_segments;
        Ok(())
    }
}

/// Victim metadata returned by `ExpertCache::select_victim`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct EvictionCandidate {
    pub slot: u32,
    pub victim_expert: u32,
}

/// Promotion action emitted by `ExpertCache::route_and_classify`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ExpertPromotion {
    pub expert: u32,
    pub slot: u32,
    /// Evicted expert ID in the same layer, or `None` when filling a previously empty slot.
    pub evicted_expert: Option<u32>,
}

/// Result of classifying one layer's routed expert IDs against residency and peer ownership.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct RouteClassification {
    pub hits: Vec<(u32, u32)>,
    pub misses: Vec<u32>,
    pub skipped_peer_owned: Vec<u32>,
    pub promotions: Vec<ExpertPromotion>,
}

/// Aggregate integer telemetry counters for the expert cache (`0` floats).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ExpertCacheStats {
    pub hits: u64,
    pub misses: u64,
    pub admissions: u64,
    pub evictions: u64,
    pub skipped_peer_owned: u64,
    pub pinned_skips: u64,
}

/// OS-agnostic hot/cold expert slot cache with per-layer partitioning and integer eviction.
pub struct ExpertCache {
    num_layers: u32,
    num_experts: u32,
    layout: ExpertSlotLayout,
    live_slots: u32,
    per_layer_partition: bool,
    policy: EvictionPolicy,
    /// Flat `[layer * num_experts + expert]` -> slot ID or `NOT_RESIDENT`.
    residency: Vec<i32>,
    /// Flat `[layer * num_experts + expert]` -> `1` if pinned (never evicted), else `0`.
    pinned: Vec<u8>,
    /// Flat `[layer * num_experts + expert]` -> monotonic integer last-access sequence.
    last_access_seq: Vec<u64>,
    /// Flat `[layer * num_experts + expert]` -> integer access count for LFU eviction.
    access_count: Vec<u64>,
    /// Next free slot cursor for global (non-partitioned) admission.
    next_free_global: u32,
    /// Next free slot cursor per layer when `per_layer_partition == true`.
    layer_next_free: Vec<u32>,
    /// Per-layer clock hand matching `Strata-orig::ExpertCache::reuse_clock_`.
    reuse_clock: Vec<u32>,
    /// Reverse mapping `slot -> (layer, expert)` for O(1) elastic shrink invalidation.
    slot_owner: Vec<Option<(u32, u32)>>,
    /// Monotonic integer clock incremented on every lookup hit/admission.
    access_clock: u64,
    stats: ExpertCacheStats,
}

impl ExpertCache {
    /// Create an empty expert cache with the requested slot layout and partitioning mode.
    pub fn new(
        num_layers: u32,
        num_experts: u32,
        layout: ExpertSlotLayout,
        per_layer_partition: bool,
        policy: EvictionPolicy,
    ) -> Result<Self, String> {
        if num_layers == 0 || num_experts == 0 {
            return Err("ExpertCache::new: num_layers and num_experts must be positive".to_string());
        }
        let table_len = (num_layers as usize)
            .checked_mul(num_experts as usize)
            .ok_or_else(|| "ExpertCache::new: residency table overflow".to_string())?;
        let total_slots = layout.total_slots();
        let mut layer_next_free = vec![0u32; num_layers as usize];
        for layer in 0..num_layers {
            let (lo, _hi) = layer_slot_range_for(layer, num_layers, total_slots);
            layer_next_free[layer as usize] = lo;
        }
        Ok(Self {
            num_layers,
            num_experts,
            layout,
            live_slots: total_slots,
            per_layer_partition,
            policy,
            residency: vec![NOT_RESIDENT; table_len],
            pinned: vec![0u8; table_len],
            last_access_seq: vec![0u64; table_len],
            access_count: vec![0u64; table_len],
            next_free_global: 0,
            layer_next_free,
            reuse_clock: vec![0u32; num_layers as usize],
            slot_owner: vec![None; total_slots as usize],
            access_clock: 0,
            stats: ExpertCacheStats::default(),
        })
    }

    #[inline]
    pub fn num_layers(&self) -> u32 {
        self.num_layers
    }

    #[inline]
    pub fn num_experts(&self) -> u32 {
        self.num_experts
    }

    #[inline]
    pub fn layout(&self) -> &ExpertSlotLayout {
        &self.layout
    }

    #[inline]
    pub fn live_slots(&self) -> u32 {
        self.live_slots
    }

    #[inline]
    pub fn stats(&self) -> ExpertCacheStats {
        self.stats
    }

    /// Return the exact fixed slot range `[lo, hi)` owned by `layer` (last layer absorbs remainder).
    /// Partitioned over `layout.total_slots()` so elastic `live_slots` shrink never aliases layers.
    #[inline]
    pub fn layer_slot_range(&self, layer: u32) -> (u32, u32) {
        layer_slot_range_for(layer, self.num_layers, self.layout.total_slots())
    }

    /// Read-only view of one layer's residency slice (`NOT_RESIDENT` or live slot ID).
    #[inline]
    pub fn layer_residency_slice(&self, layer: u32) -> Option<&[i32]> {
        if layer >= self.num_layers {
            return None;
        }
        let start = (layer as usize) * (self.num_experts as usize);
        let end = start + (self.num_experts as usize);
        Some(&self.residency[start..end])
    }

    /// Lookup slot ID for `(layer, expert)` without mutating LRU/LFU counters.
    #[inline]
    pub fn slot_of(&self, layer: u32, expert: u32) -> Option<u32> {
        let idx = self.flat_index(layer, expert)?;
        let slot = self.residency[idx];
        if slot >= 0 {
            Some(slot as u32)
        } else {
            None
        }
    }

    /// Record a lookup access, updating integer hit/miss, LRU sequence, and LFU count.
    pub fn touch(&mut self, layer: u32, expert: u32) -> Option<u32> {
        let idx = self.flat_index(layer, expert)?;
        let slot = self.residency[idx];
        if slot >= 0 {
            self.access_clock = self.access_clock.wrapping_add(1);
            self.last_access_seq[idx] = self.access_clock;
            self.access_count[idx] = self.access_count[idx].saturating_add(1);
            self.stats.hits = self.stats.hits.saturating_add(1);
            Some(slot as u32)
        } else {
            self.stats.misses = self.stats.misses.saturating_add(1);
            None
        }
    }

    /// Pin or unpin an expert so eviction policies never select it as a victim.
    pub fn set_pinned(&mut self, layer: u32, expert: u32, is_pinned: bool) -> bool {
        if let Some(idx) = self.flat_index(layer, expert) {
            self.pinned[idx] = u8::from(is_pinned);
            true
        } else {
            false
        }
    }

    /// Admit `(layer, expert)` into a free slot without evicting any existing resident expert.
    pub fn admit(&mut self, layer: u32, expert: u32) -> Option<u32> {
        let idx = self.flat_index(layer, expert)?;
        if self.residency[idx] >= 0 {
            return Some(self.residency[idx] as u32);
        }
        let slot = if self.per_layer_partition {
            let (_lo, hi) = self.layer_slot_range(layer);
            let live_hi = hi.min(self.live_slots);
            let cursor = &mut self.layer_next_free[layer as usize];
            if *cursor >= live_hi {
                return None;
            }
            let allocated = *cursor;
            *cursor += 1;
            allocated
        } else {
            if self.next_free_global >= self.live_slots {
                return None;
            }
            let allocated = self.next_free_global;
            self.next_free_global += 1;
            allocated
        };

        self.install_slot(idx, layer, expert, slot);
        self.stats.admissions = self.stats.admissions.saturating_add(1);
        Some(slot)
    }

    /// Seed the cache in priority order from a validated expert profile (`STRP` v1).
    /// Skips any pair owned by `peer_guard`. Returns the number of newly admitted experts.
    pub fn seed_from_profile(
        &mut self,
        ranked_pairs: &[(u32, u32)],
        peer_guard: &dyn PeerOwnershipGuard,
    ) -> u32 {
        let mut admitted = 0u32;
        for &(layer, expert) in ranked_pairs {
            if peer_guard.holds(layer, expert) {
                self.stats.skipped_peer_owned = self.stats.skipped_peer_owned.saturating_add(1);
                continue;
            }
            if self.slot_of(layer, expert).is_none() && self.admit(layer, expert).is_some() {
                admitted += 1;
            }
        }
        admitted
    }

    /// Select an unpinned resident victim in `layer` according to `self.policy`.
    ///
    /// Mirrors `Strata-orig::ExpertCache::reuse_resident` for `EvictionPolicy::Clock`,
    /// advancing the layer clock hand so repeated misses cycle fairly through residents.
    pub fn select_victim(&mut self, layer: u32, incoming_expert: u32) -> Option<EvictionCandidate> {
        if layer >= self.num_layers || incoming_expert >= self.num_experts {
            return None;
        }
        let base = (layer as usize) * (self.num_experts as usize);
        match self.policy {
            EvictionPolicy::Clock => {
                let start = self.reuse_clock[layer as usize] % self.num_experts;
                for offset in 0..self.num_experts {
                    let cand = (start + offset) % self.num_experts;
                    if cand == incoming_expert {
                        continue;
                    }
                    let idx = base + (cand as usize);
                    let slot = self.residency[idx];
                    if slot < 0 || (slot as u32) >= self.live_slots {
                        continue;
                    }
                    if self.pinned[idx] != 0 {
                        self.stats.pinned_skips = self.stats.pinned_skips.saturating_add(1);
                        continue;
                    }
                    self.reuse_clock[layer as usize] = (cand + 1) % self.num_experts;
                    return Some(EvictionCandidate {
                        slot: slot as u32,
                        victim_expert: cand,
                    });
                }
                None
            }
            EvictionPolicy::Lru => {
                let mut best: Option<(u64, u32, u32)> = None;
                for cand in 0..self.num_experts {
                    if cand == incoming_expert {
                        continue;
                    }
                    let idx = base + (cand as usize);
                    let slot = self.residency[idx];
                    if slot < 0 || (slot as u32) >= self.live_slots {
                        continue;
                    }
                    if self.pinned[idx] != 0 {
                        self.stats.pinned_skips = self.stats.pinned_skips.saturating_add(1);
                        continue;
                    }
                    let seq = self.last_access_seq[idx];
                    if best.is_none_or(|(best_seq, best_cand, _)| (seq, cand) < (best_seq, best_cand)) {
                        best = Some((seq, cand, slot as u32));
                    }
                }
                best.map(|(_, victim_expert, slot)| EvictionCandidate { slot, victim_expert })
            }
            EvictionPolicy::Lfu => {
                let mut best: Option<(u64, u64, u32, u32)> = None;
                for cand in 0..self.num_experts {
                    if cand == incoming_expert {
                        continue;
                    }
                    let idx = base + (cand as usize);
                    let slot = self.residency[idx];
                    if slot < 0 || (slot as u32) >= self.live_slots {
                        continue;
                    }
                    if self.pinned[idx] != 0 {
                        self.stats.pinned_skips = self.stats.pinned_skips.saturating_add(1);
                        continue;
                    }
                    let key = (self.access_count[idx], self.last_access_seq[idx], cand);
                    if best.is_none_or(|(bc, bs, bca, _)| key < (bc, bs, bca)) {
                        best = Some((key.0, key.1, key.2, slot as u32));
                    }
                }
                best.map(|(_, _, victim_expert, slot)| EvictionCandidate { slot, victim_expert })
            }
        }
    }

    /// Commit replacing `victim_expert` in `slot` with `incoming_expert` (`commit_reuse`).
    pub fn commit_reuse(
        &mut self,
        layer: u32,
        incoming_expert: u32,
        slot: u32,
        victim_expert: u32,
    ) -> Result<(), String> {
        if slot >= self.live_slots {
            return Err(format!(
                "ExpertCache::commit_reuse: slot {slot} >= live_slots {}",
                self.live_slots
            ));
        }
        let victim_idx = self
            .flat_index(layer, victim_expert)
            .ok_or_else(|| "ExpertCache::commit_reuse: victim out of range".to_string())?;
        let incoming_idx = self
            .flat_index(layer, incoming_expert)
            .ok_or_else(|| "ExpertCache::commit_reuse: incoming expert out of range".to_string())?;
        if self.residency[victim_idx] != slot as i32 {
            return Err(format!(
                "ExpertCache::commit_reuse: victim ({layer}, {victim_expert}) does not occupy slot {slot}"
            ));
        }
        self.residency[victim_idx] = NOT_RESIDENT;
        self.install_slot(incoming_idx, layer, incoming_expert, slot);
        self.stats.evictions = self.stats.evictions.saturating_add(1);
        Ok(())
    }

    /// Classify one layer's routed expert IDs, applying live `peer_guard` filtering and optional promotion.
    ///
    /// Designed to drive `Placement::route`-style hybrid dispatch (`03_strata_flydsl_bridge`).
    pub fn route_and_classify(
        &mut self,
        layer: u32,
        routed_ids: &[u32],
        max_promotions: usize,
        peer_guard: &dyn PeerOwnershipGuard,
    ) -> RouteClassification {
        let mut result = RouteClassification::default();
        let mut promoted = 0usize;
        for &expert in routed_ids {
            if let Some(slot) = self.touch(layer, expert) {
                result.hits.push((expert, slot));
                continue;
            }
            if peer_guard.holds(layer, expert) {
                self.stats.skipped_peer_owned = self.stats.skipped_peer_owned.saturating_add(1);
                result.skipped_peer_owned.push(expert);
                continue;
            }
            if promoted < max_promotions {
                if let Some(slot) = self.admit(layer, expert) {
                    result.promotions.push(ExpertPromotion {
                        expert,
                        slot,
                        evicted_expert: None,
                    });
                    promoted += 1;
                    continue;
                }
                if let Some(victim) = self.select_victim(layer, expert) {
                    if self
                        .commit_reuse(layer, expert, victim.slot, victim.victim_expert)
                        .is_ok()
                    {
                        result.promotions.push(ExpertPromotion {
                            expert,
                            slot: victim.slot,
                            evicted_expert: Some(victim.victim_expert),
                        });
                        promoted += 1;
                        continue;
                    }
                }
            }
            result.misses.push(expert);
        }
        result
    }

    /// Update `live_slots` after an elastic shrink/grow (`VRAM_ELASTIC.md`), evicting any expert
    /// whose slot fell at or above the new ceiling and re-clamping free cursors.
    pub fn set_live_slots(&mut self, new_live_slots: u32) -> Result<u32, String> {
        let total = self.layout.total_slots();
        if new_live_slots > total {
            return Err(format!(
                "ExpertCache::set_live_slots: {new_live_slots} exceeds allocated total_slots {total}"
            ));
        }
        let mut evicted = 0u32;
        if new_live_slots < self.live_slots {
            for slot in new_live_slots..self.live_slots {
                if let Some((layer, expert)) = self.slot_owner[slot as usize].take() {
                    if let Some(idx) = self.flat_index(layer, expert) {
                        self.residency[idx] = NOT_RESIDENT;
                    }
                    evicted += 1;
                }
            }
        }
        self.live_slots = new_live_slots;
        self.next_free_global = self.next_free_global.min(self.live_slots);
        for layer in 0..self.num_layers {
            let (lo, hi) = self.layer_slot_range(layer);
            let live_hi = hi.min(self.live_slots).max(lo);
            let cur = &mut self.layer_next_free[layer as usize];
            *cur = (*cur).clamp(lo, live_hi);
        }
        Ok(evicted)
    }

    #[inline]
    fn flat_index(&self, layer: u32, expert: u32) -> Option<usize> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return None;
        }
        Some((layer as usize) * (self.num_experts as usize) + (expert as usize))
    }

    #[inline]
    fn install_slot(&mut self, flat_idx: usize, layer: u32, expert: u32, slot: u32) {
        self.residency[flat_idx] = slot as i32;
        self.slot_owner[slot as usize] = Some((layer, expert));
        self.access_clock = self.access_clock.wrapping_add(1);
        self.last_access_seq[flat_idx] = self.access_clock;
        self.access_count[flat_idx] = self.access_count[flat_idx].saturating_add(1);
    }
}

/// Exact integer byte round-up to `EXPERT_SLOT_ALIGNMENT_BYTES` (`256 B`).
#[inline]
fn align_up_256(bytes: u64) -> Result<u64, String> {
    let mask = EXPERT_SLOT_ALIGNMENT_BYTES - 1;
    bytes
        .checked_add(mask)
        .map(|n| n & !mask)
        .ok_or_else(|| "align_up_256: byte size overflow".to_string())
}

/// Partition `[0, total_slots)` across `num_layers` so the last layer absorbs any remainder.
#[inline]
fn layer_slot_range_for(layer: u32, num_layers: u32, total_slots: u32) -> (u32, u32) {
    if num_layers == 0 || total_slots == 0 || layer >= num_layers {
        return (0, 0);
    }
    let quota = total_slots / num_layers;
    let lo = layer * quota;
    let hi = if layer + 1 == num_layers {
        total_slots
    } else {
        (layer + 1) * quota
    };
    (lo, hi)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeSet;

    struct StaticPeerGuard(BTreeSet<(u32, u32)>);
    impl PeerOwnershipGuard for StaticPeerGuard {
        fn holds(&self, layer: u32, expert: u32) -> bool {
            self.0.contains(&(layer, expert))
        }
    }

    #[test]
    fn slot_layout_uniform_and_sized_alignment_and_slots_within() {
        let uniform = ExpertSlotLayout::uniform(4, 300).expect("uniform");
        assert_eq!(uniform.max_slot_bytes(), 512);
        assert_eq!(uniform.total_bytes(), 2048);
        assert_eq!(uniform.slot_offset(2), Some(1024));
        assert_eq!(uniform.slot_bytes(2), Some(512));
        assert_eq!(uniform.slots_within(0), 0);
        assert_eq!(uniform.slots_within(511), 0);
        assert_eq!(uniform.slots_within(512), 1);
        assert_eq!(uniform.slots_within(1536), 3);
        assert_eq!(uniform.slots_within(9999), 4);

        let sized = ExpertSlotLayout::sized(&[100, 512, 300]).expect("sized");
        assert_eq!(sized.slot_offset(0), Some(0));
        assert_eq!(sized.slot_bytes(0), Some(256));
        assert_eq!(sized.slot_offset(1), Some(256));
        assert_eq!(sized.slot_bytes(1), Some(512));
        assert_eq!(sized.slot_offset(2), Some(768));
        assert_eq!(sized.slot_bytes(2), Some(512));
        assert_eq!(sized.total_bytes(), 1280);
        assert_eq!(sized.slots_within(255), 0);
        assert_eq!(sized.slots_within(256), 1);
        assert_eq!(sized.slots_within(767), 1);
        assert_eq!(sized.slots_within(768), 2);
        assert_eq!(sized.slots_within(1280), 3);
    }

    #[test]
    fn per_layer_partition_covers_all_slots_with_last_layer_remainder() {
        let layout = ExpertSlotLayout::uniform(11, 256).expect("layout");
        let cache = ExpertCache::new(3, 8, layout, true, EvictionPolicy::Clock).expect("cache");
        assert_eq!(cache.layer_slot_range(0), (0, 3));
        assert_eq!(cache.layer_slot_range(1), (3, 6));
        assert_eq!(cache.layer_slot_range(2), (6, 11));
        assert_eq!(cache.layer_slot_range(3), (0, 0));
    }

    #[test]
    fn clock_eviction_and_pinning_match_reuse_resident_semantics() {
        let layout = ExpertSlotLayout::uniform(2, 256).expect("layout");
        let mut cache = ExpertCache::new(1, 4, layout, true, EvictionPolicy::Clock).expect("cache");
        assert_eq!(cache.admit(0, 0), Some(0));
        assert_eq!(cache.admit(0, 1), Some(1));
        assert_eq!(cache.admit(0, 2), None); // full

        // Pin expert 0 so clock skips it and evicts expert 1.
        assert!(cache.set_pinned(0, 0, true));
        let victim = cache.select_victim(0, 2).expect("victim");
        assert_eq!(victim, EvictionCandidate { slot: 1, victim_expert: 1 });
        cache.commit_reuse(0, 2, victim.slot, victim.victim_expert).expect("commit");
        assert_eq!(cache.slot_of(0, 1), None);
        assert_eq!(cache.slot_of(0, 2), Some(1));
        assert_eq!(cache.slot_of(0, 0), Some(0));
        assert_eq!(cache.stats().evictions, 1);
        assert!(cache.stats().pinned_skips >= 1);
    }

    #[test]
    fn lru_and_lfu_evict_expected_integer_counters() {
        let layout = ExpertSlotLayout::uniform(2, 256).expect("layout");
        let mut lru = ExpertCache::new(1, 4, layout.clone(), false, EvictionPolicy::Lru).expect("lru");
        lru.admit(0, 0);
        lru.admit(0, 1);
        lru.touch(0, 0); // 0 is now more recent than 1
        assert_eq!(lru.select_victim(0, 2).unwrap().victim_expert, 1);

        let mut lfu = ExpertCache::new(1, 4, layout, false, EvictionPolicy::Lfu).expect("lfu");
        lfu.admit(0, 0);
        lfu.admit(0, 1);
        lfu.touch(0, 0);
        lfu.touch(0, 0);
        lfu.touch(0, 1);
        // Expert 0 has count 3, expert 1 has count 2 -> evict 1.
        assert_eq!(lfu.select_victim(0, 2).unwrap().victim_expert, 1);
    }

    #[test]
    fn disjoint_peer_guard_blocks_duplicate_promotion() {
        let layout = ExpertSlotLayout::uniform(2, 256).expect("layout");
        let mut cache = ExpertCache::new(1, 4, layout, false, EvictionPolicy::Clock).expect("cache");
        let mut peer_set = BTreeSet::new();
        peer_set.insert((0, 1));
        let peer = StaticPeerGuard(peer_set);

        let res = cache.route_and_classify(0, &[0, 1, 2], 4, &peer);
        assert!(res.hits.is_empty());
        assert_eq!(res.skipped_peer_owned, vec![1]);
        assert_eq!(res.promotions.len(), 2);
        assert_eq!(res.promotions[0].expert, 0);
        assert_eq!(res.promotions[1].expert, 2);
        assert_eq!(cache.slot_of(0, 1), None);
        assert_eq!(cache.stats().skipped_peer_owned, 1);
    }

    #[test]
    fn elastic_segment_shrink_grow_and_live_slot_eviction() {
        let mut segs = ElasticSegmentState::new(1280, 512).expect("segs");
        assert_eq!(segs.total_segments(), 3);
        assert_eq!(segs.mapped_bytes(), 1280);

        // Shrink respects minimum floor (600 B requires 2 segments = 1024 B).
        let (target, bytes) = segs.plan_shrink(100, 600);
        assert_eq!((target, bytes), (2, 1024));
        segs.commit_mapped_segments(target).expect("commit shrink");
        assert_eq!(segs.mapped_bytes(), 1024);

        let layout = ExpertSlotLayout::uniform(5, 256).expect("layout");
        assert_eq!(layout.slots_within(bytes), 4);
        let mut cache = ExpertCache::new(1, 6, layout, false, EvictionPolicy::Clock).expect("cache");
        for e in 0..5 {
            assert_eq!(cache.admit(0, e), Some(e));
        }
        let evicted = cache.set_live_slots(4).expect("shrink cache");
        assert_eq!(evicted, 1);
        assert_eq!(cache.slot_of(0, 4), None);
        assert_eq!(cache.slot_of(0, 3), Some(3));

        // Grow back when VRAM becomes available.
        let (grow_segs, grow_bytes) = segs.plan_grow(2048);
        assert_eq!((grow_segs, grow_bytes), (3, 1280));
        segs.commit_mapped_segments(grow_segs).expect("commit grow");
        assert_eq!(cache.set_live_slots(5).expect("grow cache"), 0);

        // Per-layer partition stays fixed across elastic shrink/grow (zero cross-layer aliasing).
        let part_layout = ExpertSlotLayout::uniform(6, 256).expect("part_layout");
        let mut part = ExpertCache::new(3, 4, part_layout, true, EvictionPolicy::Clock).expect("part");
        for l in 0..3 {
            assert_eq!(part.admit(l, 0), Some(l * 2));
            assert_eq!(part.admit(l, 1), Some(l * 2 + 1));
        }
        assert_eq!(part.set_live_slots(3).expect("shrink part"), 3);
        assert_eq!(part.layer_slot_range(0), (0, 2));
        assert_eq!(part.layer_slot_range(1), (2, 4));
        assert_eq!(part.layer_slot_range(2), (4, 6));
        assert_eq!(part.admit(2, 2), None); // layer 2 entirely above live_slots=3
        assert_eq!(part.slot_of(1, 0), Some(2));
        assert_eq!(part.slot_of(1, 1), None); // slot 3 evicted
        assert_eq!(part.set_live_slots(6).expect("regrow part"), 0);
        assert_eq!(part.admit(1, 2), Some(3));
        assert_eq!(part.admit(2, 2), Some(4));
        assert_eq!(part.admit(2, 3), Some(5));
    }
}
