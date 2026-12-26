// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Depth-window reuse-safe VRAM prefetch swap slot pool (`ForesightSwap`).
//!
//! Ported from `Strata/Strata/include/strata/core/foresight_swap.hpp` and
//! `Strata/Strata/src/core/expert_source.cpp:4949-5181`.
//!
//! Keeps a small per-layer VRAM swap ring separate from the primary expert cache.
//! When an expert misses (or is predicted ahead by router lookahead), the swap pool
//! queues an asynchronous copy into an idle or stale slot and only serves it once its
//! completion token has landed. A slot is never overwritten until `reuse_window_depth`
//! verify windows have completed since any plan last referenced it. `hold`/`unhold`
//! fences experts whose host RAM bytes are being relocated by an adaptive exchange.
//!
//! Used by: `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu` (hybrid scheduler & tests).
//! Calls: caller-supplied [`ForesightCopyBackend`] trait only (`std`, zero floats).

/// Sentinel `where_table` state indicating an exchange is currently moving this expert's bytes.
const WHERE_HELD: i32 = -2;
/// Sentinel `where_table` state indicating the expert is absent from swap slots.
const WHERE_ABSENT: i32 = -1;

/// Configuration parameters matching `STRATA_FS_*` environment controls.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ForesightConfig {
    /// Number of swap slots allocated per layer (`1..=64`).
    pub slots_per_layer: usize,
    /// Maximum H2D prefetch copies allowed per card per verify window (`>= 1`).
    pub max_copies_per_card_per_window: u64,
    /// Miss count required within 4 windows before a demand miss triggers a copy (`>= 1`).
    pub admit_miss_threshold: u8,
    /// Minimum completed windows required before a previously referenced slot may be reused (`>= 2`).
    pub reuse_window_depth: u64,
    /// When `true`, newly landed slots are read back and byte-compared before serving.
    pub verify_readback: bool,
}

impl Default for ForesightConfig {
    fn default() -> Self {
        Self {
            slots_per_layer: 4,
            max_copies_per_card_per_window: 32,
            admit_miss_threshold: 1,
            reuse_window_depth: 4,
            verify_readback: false,
        }
    }
}

/// Pure-integer diagnostic counters matching `ForesightSwap::report`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ForesightStats {
    pub hits: u64,
    pub copies: u64,
    pub predicted: u64,
    pub pending: u64,
    pub busy: u64,
    pub over_budget: u64,
    pub dropped: u64,
    pub verify_ok: u64,
    pub verify_bad: u64,
    pub failed: bool,
}

/// Hardware- and OS-agnostic async copy backend used by [`ForesightSwapState`].
pub trait ForesightCopyBackend {
    /// Queues an asynchronous H2D copy of `byte_len` bytes from host `src_key` into
    /// `device_addr`, returning a completion token.
    fn enqueue_h2d_copy(
        &mut self,
        slot_index: usize,
        device_addr: u64,
        src_key: u64,
        byte_len: u64,
    ) -> Result<u64, String>;

    /// Non-blocking completion check for a copy token returned by `enqueue_h2d_copy`.
    fn poll_copy_complete(&mut self, token: u64) -> Result<bool, String>;

    /// Optional test-mode verification comparing copied device bytes against `src_key`.
    fn verify_slot_bytes(&mut self, device_addr: u64, src_key: u64, byte_len: u64) -> bool;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SlotOccupancy {
    Empty,
    Dropped,
    Occupied { expert: usize },
}

#[derive(Clone, Copy, Debug)]
struct ForesightSlot {
    occupancy: SlotOccupancy,
    ready: bool,
    loading: bool,
    copy_token: Option<u64>,
    last_ref_window: u64,
    device_addr: u64,
    src_key: u64,
    byte_len: u64,
}

/// State machine coordinating per-layer swap slots, copy budgets, reuse-depth safety,
/// and exchange `hold`/`unhold` fencing.
pub struct ForesightSwapState {
    config: ForesightConfig,
    num_layers: usize,
    num_experts: usize,
    slots: Vec<ForesightSlot>,
    where_table: Vec<i32>,
    miss_counts: Vec<u8>,
    miss_windows: Vec<u64>,
    layer_card: Vec<usize>,
    card_round: Vec<u64>,
    card_used: Vec<u64>,
    completed_windows: u64,
    stats: ForesightStats,
}

impl ForesightSwapState {
    /// Builds a new swap-slot state machine using pre-assigned device slot addresses.
    ///
    /// Enforces `slots_per_layer in 1..=64`, `reuse_window_depth >= 2`,
    /// `max_copies_per_card_per_window >= 1`, `admit_miss_threshold >= 1`, and non-zero dims.
    pub fn new(
        config: ForesightConfig,
        num_layers: usize,
        num_experts: usize,
        layer_card: Vec<usize>,
        num_cards: usize,
        layer_blob_bytes: &[u64],
        device_base_addrs: &[u64],
    ) -> Result<Self, String> {
        if config.slots_per_layer == 0 || config.slots_per_layer > 64 {
            return Err("ForesightSwap: slots_per_layer must be in 1..=64".into());
        }
        if config.max_copies_per_card_per_window == 0 {
            return Err("ForesightSwap: max_copies_per_card_per_window must be >= 1".into());
        }
        if config.admit_miss_threshold == 0 {
            return Err("ForesightSwap: admit_miss_threshold must be >= 1".into());
        }
        if config.reuse_window_depth < 2 {
            return Err("ForesightSwap: reuse_window_depth must be >= 2".into());
        }
        if num_layers == 0
            || num_experts == 0
            || num_cards == 0
            || layer_card.len() != num_layers
            || layer_blob_bytes.len() != num_layers
            || device_base_addrs.len() != num_cards
        {
            return Err("ForesightSwap: invalid geometry or card configuration".into());
        }

        let total_experts = num_layers
            .checked_mul(num_experts)
            .ok_or_else(|| "ForesightSwap: expert table overflows usize".to_string())?;
        let total_slots = num_layers
            .checked_mul(config.slots_per_layer)
            .ok_or_else(|| "ForesightSwap: slot count overflows usize".to_string())?;

        let mut card_cursors = device_base_addrs.to_vec();
        let mut slots = Vec::with_capacity(total_slots);
        for layer in 0..num_layers {
            let card = layer_card[layer];
            if card >= num_cards {
                return Err(format!(
                    "ForesightSwap: layer {layer} card index {card} >= num_cards {num_cards}"
                ));
            }
            let blob_len = layer_blob_bytes[layer];
            if blob_len == 0 {
                return Err(format!(
                    "ForesightSwap: layer {layer} blob size must be non-zero"
                ));
            }
            for _ in 0..config.slots_per_layer {
                let device_addr = card_cursors[card];
                card_cursors[card] = card_cursors[card]
                    .checked_add(blob_len)
                    .ok_or_else(|| "ForesightSwap: device address overflows u64".to_string())?;
                slots.push(ForesightSlot {
                    occupancy: SlotOccupancy::Empty,
                    ready: false,
                    loading: false,
                    copy_token: None,
                    last_ref_window: 0,
                    device_addr,
                    src_key: 0,
                    byte_len: blob_len,
                });
            }
        }

        Ok(Self {
            config,
            num_layers,
            num_experts,
            slots,
            where_table: vec![WHERE_ABSENT; total_experts],
            miss_counts: vec![0u8; total_experts],
            miss_windows: vec![0u64; total_experts],
            layer_card,
            card_round: vec![u64::MAX; num_cards],
            card_used: vec![0u64; num_cards],
            completed_windows: 0,
            stats: ForesightStats::default(),
        })
    }

    /// Returns a snapshot of all operational counters.
    #[inline]
    pub const fn stats(&self) -> ForesightStats {
        self.stats
    }

    /// Returns the number of completed verify windows recorded so far.
    #[inline]
    pub const fn completed_windows(&self) -> u64 {
        self.completed_windows
    }

    /// Advances the completed-window clock after a verify window finishes on device.
    #[inline]
    pub fn advance_window(&mut self) {
        self.completed_windows = self.completed_windows.wrapping_add(1);
    }

    /// Returns the device address of `(layer, expert)` if a swap slot holds it and its
    /// copy has completed (and passed optional readback verification).
    pub fn take(
        &mut self,
        layer: usize,
        expert: usize,
        backend: &mut dyn ForesightCopyBackend,
    ) -> Option<u64> {
        let key = self.expert_key(layer, expert)?;
        let slot_in_layer = self.where_table[key];
        if slot_in_layer < 0 {
            return None;
        }
        let global_slot = layer * self.config.slots_per_layer + (slot_in_layer as usize);
        if !self.slots[global_slot].ready {
            if !self.slots[global_slot].loading {
                self.stats.pending += 1;
                return None;
            }
            let Some(token) = self.slots[global_slot].copy_token else {
                self.stats.pending += 1;
                return None;
            };
            let complete = match backend.poll_copy_complete(token) {
                Ok(done) => done,
                Err(_) => {
                    self.stats.pending += 1;
                    return None;
                }
            };
            if !complete {
                self.stats.pending += 1;
                return None;
            }
            self.slots[global_slot].loading = false;
            self.slots[global_slot].ready = true;
            if self.config.verify_readback {
                let slot = self.slots[global_slot];
                if backend.verify_slot_bytes(slot.device_addr, slot.src_key, slot.byte_len) {
                    self.stats.verify_ok += 1;
                } else {
                    self.stats.verify_bad += 1;
                    self.slots[global_slot].ready = false;
                    self.slots[global_slot].occupancy = SlotOccupancy::Empty;
                    self.slots[global_slot].copy_token = None;
                    self.where_table[key] = WHERE_ABSENT;
                    return None;
                }
            }
        }
        self.slots[global_slot].last_ref_window = self.completed_windows;
        self.stats.hits += 1;
        Some(self.slots[global_slot].device_addr)
    }

    /// Records a demand miss for `(layer, expert)` and schedules a prefetch copy once
    /// `admit_miss_threshold` misses occur within a 4-window span.
    pub fn note_miss(
        &mut self,
        layer: usize,
        expert: usize,
        src_key: u64,
        is_pinned: bool,
        backend: &mut dyn ForesightCopyBackend,
    ) -> bool {
        self.request_internal(layer, expert, src_key, is_pinned, false, backend)
    }

    /// Schedules a speculative prefetch copy from router lookahead, bypassing
    /// `admit_miss_threshold` while honoring budgets, pinning, holds, and depth safety.
    pub fn predict(
        &mut self,
        layer: usize,
        expert: usize,
        src_key: u64,
        is_pinned: bool,
        backend: &mut dyn ForesightCopyBackend,
    ) -> bool {
        self.request_internal(layer, expert, src_key, is_pinned, true, backend)
    }

    /// Fences `(layer, expert)` while an adaptive exchange relocates its host bytes.
    ///
    /// Drops any swap slot holding it while keeping `last_ref_window` and `loading` intact
    /// so no in-flight copy or live window can race the slot's reuse.
    pub fn hold(&mut self, layer: usize, expert: usize) {
        let Some(key) = self.expert_key(layer, expert) else {
            return;
        };
        let slot_in_layer = self.where_table[key];
        self.where_table[key] = WHERE_HELD;
        if slot_in_layer >= 0 {
            let global_slot = layer * self.config.slots_per_layer + (slot_in_layer as usize);
            self.slots[global_slot].occupancy = SlotOccupancy::Dropped;
            self.slots[global_slot].ready = false;
            self.stats.dropped += 1;
        }
    }

    /// Clears a previous `hold` once the expert's host bytes sit safely at their new location.
    pub fn unhold(&mut self, layer: usize, expert: usize) {
        let Some(key) = self.expert_key(layer, expert) else {
            return;
        };
        if self.where_table[key] == WHERE_HELD {
            self.where_table[key] = WHERE_ABSENT;
        }
    }

    #[inline]
    fn expert_key(&self, layer: usize, expert: usize) -> Option<usize> {
        if layer >= self.num_layers || expert >= self.num_experts {
            return None;
        }
        Some(layer * self.num_experts + expert)
    }

    fn request_internal(
        &mut self,
        layer: usize,
        expert: usize,
        src_key: u64,
        is_pinned: bool,
        is_predicted: bool,
        backend: &mut dyn ForesightCopyBackend,
    ) -> bool {
        if self.stats.failed {
            return false;
        }
        let Some(key) = self.expert_key(layer, expert) else {
            return false;
        };
        if self.where_table[key] != WHERE_ABSENT {
            return false;
        }
        let now = self.completed_windows;
        if self.config.admit_miss_threshold > 1 && !is_predicted {
            if now > self.miss_windows[key].saturating_add(4) {
                self.miss_counts[key] = 0;
            }
            self.miss_windows[key] = now;
            self.miss_counts[key] = self.miss_counts[key].saturating_add(1);
            if self.miss_counts[key] < self.config.admit_miss_threshold {
                return false;
            }
        }
        let card = self.layer_card[layer];
        if self.card_round[card] != now {
            self.card_round[card] = now;
            self.card_used[card] = 0;
        }
        if self.card_used[card] >= self.config.max_copies_per_card_per_window {
            self.stats.over_budget += 1;
            return false;
        }
        if !is_pinned {
            return false;
        }

        let base_slot = layer * self.config.slots_per_layer;
        let mut chosen: Option<usize> = None;
        let mut oldest_ref = u64::MAX;

        for offset in 0..self.config.slots_per_layer {
            let global_slot = base_slot + offset;
            if self.slots[global_slot].loading {
                if self.slots[global_slot]
                    .last_ref_window
                    .saturating_add(self.config.reuse_window_depth)
                    > now
                {
                    continue;
                }
                let Some(token) = self.slots[global_slot].copy_token else {
                    continue;
                };
                match backend.poll_copy_complete(token) {
                    Ok(true) => {
                        self.slots[global_slot].loading = false;
                        self.slots[global_slot].ready = true;
                    }
                    Ok(false) | Err(_) => continue,
                }
            }
            match self.slots[global_slot].occupancy {
                SlotOccupancy::Empty => {
                    chosen = Some(offset);
                    break;
                }
                SlotOccupancy::Dropped | SlotOccupancy::Occupied { .. } => {
                    if self.slots[global_slot]
                        .last_ref_window
                        .saturating_add(self.config.reuse_window_depth)
                        > now
                    {
                        continue;
                    }
                    if self.slots[global_slot].last_ref_window < oldest_ref {
                        oldest_ref = self.slots[global_slot].last_ref_window;
                        chosen = Some(offset);
                    }
                }
            }
        }

        let Some(slot_offset) = chosen else {
            self.stats.busy += 1;
            return false;
        };

        let global_slot = base_slot + slot_offset;
        let device_addr = self.slots[global_slot].device_addr;
        let byte_len = self.slots[global_slot].byte_len;
        let token = match backend.enqueue_h2d_copy(global_slot, device_addr, src_key, byte_len) {
            Ok(tok) => tok,
            Err(_) => {
                self.stats.failed = true;
                return false;
            }
        };

        if let SlotOccupancy::Occupied { expert: old_expert } = self.slots[global_slot].occupancy {
            let old_key = layer * self.num_experts + old_expert;
            self.where_table[old_key] = WHERE_ABSENT;
        }
        self.slots[global_slot].occupancy = SlotOccupancy::Occupied { expert };
        self.slots[global_slot].ready = false;
        self.slots[global_slot].loading = true;
        self.slots[global_slot].copy_token = Some(token);
        self.slots[global_slot].src_key = src_key;
        self.slots[global_slot].last_ref_window = now;
        self.where_table[key] = slot_offset as i32;
        self.card_used[card] += 1;
        self.stats.copies += 1;
        if is_predicted {
            self.stats.predicted += 1;
        }
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    struct MockCopyBackend {
        complete_all: bool,
        verify_ok: bool,
        fail_enqueue: bool,
        next_token: u64,
    }

    impl MockCopyBackend {
        fn new() -> Self {
            Self {
                complete_all: false,
                verify_ok: true,
                fail_enqueue: false,
                next_token: 1,
            }
        }
    }

    impl ForesightCopyBackend for MockCopyBackend {
        fn enqueue_h2d_copy(
            &mut self,
            _slot_index: usize,
            _device_addr: u64,
            _src_key: u64,
            _byte_len: u64,
        ) -> Result<u64, String> {
            if self.fail_enqueue {
                return Err("copy engine error".into());
            }
            let token = self.next_token;
            self.next_token += 1;
            Ok(token)
        }

        fn poll_copy_complete(&mut self, _token: u64) -> Result<bool, String> {
            Ok(self.complete_all)
        }

        fn verify_slot_bytes(&mut self, _device_addr: u64, _src_key: u64, _byte_len: u64) -> bool {
            self.verify_ok
        }
    }

    #[test]
    fn foresight_enforces_admit_budget_and_depth_reuse() {
        let cfg = ForesightConfig {
            slots_per_layer: 1,
            max_copies_per_card_per_window: 1,
            admit_miss_threshold: 2,
            reuse_window_depth: 3,
            verify_readback: false,
        };
        let mut state =
            ForesightSwapState::new(cfg, 1, 8, vec![0], 1, &[256], &[0x4000]).expect("init ok");
        let mut backend = MockCopyBackend::new();

        // First miss does not meet threshold 2; second miss schedules copy.
        assert!(!state.note_miss(0, 1, 101, true, &mut backend));
        assert!(state.note_miss(0, 1, 101, true, &mut backend));
        assert_eq!(state.stats().copies, 1);

        // Over budget in the same window.
        assert!(!state.predict(0, 2, 102, true, &mut backend));
        assert_eq!(state.stats().over_budget, 1);

        // Pending until copy completes.
        assert_eq!(state.take(0, 1, &mut backend), None);
        assert_eq!(state.stats().pending, 1);

        backend.complete_all = true;
        assert_eq!(state.take(0, 1, &mut backend), Some(0x4000));
        assert_eq!(state.stats().hits, 1);

        // Cannot reuse slot before depth (3) windows pass.
        state.advance_window();
        state.advance_window();
        assert!(!state.predict(0, 2, 102, true, &mut backend));
        assert_eq!(state.stats().busy, 1);

        state.advance_window();
        assert!(state.predict(0, 2, 102, true, &mut backend));
        assert_eq!(state.stats().predicted, 1);
        assert_eq!(state.stats().copies, 2);
        // Old expert was evicted cleanly from where_table.
        assert_eq!(state.take(0, 1, &mut backend), None);
    }

    #[test]
    fn foresight_hold_unhold_and_verify_readback_guard() {
        let cfg = ForesightConfig {
            slots_per_layer: 2,
            max_copies_per_card_per_window: 8,
            admit_miss_threshold: 1,
            reuse_window_depth: 2,
            verify_readback: true,
        };
        let mut state =
            ForesightSwapState::new(cfg, 1, 4, vec![0], 1, &[128], &[0x8000]).expect("init ok");
        let mut backend = MockCopyBackend::new();
        backend.complete_all = true;

        assert!(state.note_miss(0, 0, 10, true, &mut backend));
        assert_eq!(state.take(0, 0, &mut backend), Some(0x8000));
        assert_eq!(state.stats().verify_ok, 1);

        // Hold drops the slot and blocks new copies until unhold.
        state.hold(0, 0);
        assert_eq!(state.stats().dropped, 1);
        assert_eq!(state.take(0, 0, &mut backend), None);
        assert!(!state.predict(0, 0, 10, true, &mut backend));
        state.unhold(0, 0);

        // Failing readback verification must refuse to serve the slot.
        backend.verify_ok = false;
        assert!(state.note_miss(0, 1, 11, true, &mut backend));
        assert_eq!(state.take(0, 1, &mut backend), None);
        assert_eq!(state.stats().verify_bad, 1);

        // Enqueue error latches failed=true and stops future requests.
        backend.fail_enqueue = true;
        assert!(!state.note_miss(0, 2, 12, true, &mut backend));
        assert!(state.stats().failed);
        backend.fail_enqueue = false;
        assert!(!state.note_miss(0, 3, 13, true, &mut backend));
    }
}
