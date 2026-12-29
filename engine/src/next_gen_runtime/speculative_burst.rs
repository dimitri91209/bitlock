// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `4`-graph self-speculative burst state machine, `160 B` `SpecControlState`, and `2`-deep async
//! cooldown submission ring (`engine/src/next_gen_runtime/speculative_burst.rs`).
//!
//! Implements `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §3.3 and `ZERO_TO_ONE_SPEC.md` Piece #4:
//! - Pre-records `4` static command graphs (`cmd_direct_n1`, `cmd_burst_k3`, `cmd_burst_k7`,
//!   `cmd_burst_k15` -> Verify `N in {1, 4, 8, 16}` full-tile `CoopMat`) once at startup (`0`
//!   empty-indirect-dispatch CP/ME overhead).
//! - Maintains `160 B` `SpecControlState` in `DEVICE_LOCAL` VRAM + a 2-slot (`320 B` = `2 * 160 B`)
//!   `HOST_VISIBLE | HOST_COHERENT` ping-pong shadow copy updated at burst end by
//!   `speculative_bf16_verify_and_kv_rollback_core13.comp` / `spec_verify_reject_and_kv_rollback*.comp` + `vkCmdCopyBuffer`.
//! - Pipelines `cmd_direct_n1: [RecordedCommandGraph; 2]` via a race-free `2`-deep timeline ring
//!   (`run_direct_n1_async_ring`) where step `i` writes `host_shadow[i & 1]` while CPU reads
//!   completed step `i - 1` from `host_shadow[(i - 1) & 1]` (`0` DMA races, `0` torn reads).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    clamp_burst_draft_k_for_remaining, MatrixPushConstants, NextGenLayoutKind, SpecControlState,
    SpecThresholdConfig, SPEC_COOLDOWN_PROBE_ACTIVE,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext, RecordedCommandGraph,
};
use std::sync::Arc;

/// Number of ping-pong `160 B` `SpecControlState` slots in `SpecControlBuffers::host_shadow`
/// (`320 B` total) for race-free 2-deep async `N = 1` timeline pipelining.
pub const SPEC_HOST_SHADOW_SLOTS: usize = 2;

/// Size in bytes of the `256 B`-aligned Twin-Tree GPU control block (`Spec 04 §4.3`):
/// - `tree_base + 0..15`: `tree_position_id_u32[16]`
/// - `tree_base + 16..23`: `tree_ancestor_mask_u16[16]` (`2 x u16 / u32`)
/// - `tree_base + 24..27`: `tree_parent_idx_u8[16]` (`4 x u8 / u32`)
/// - `tree_base + 28`: `fork_budget_rem_u32`
/// - `tree_base + 29..32`: `kv_compact_src_slot_u8[16]` (`4 x u8 / u32`)
/// - `tree_base + 33`: `kv_compact_count_u32`
/// - `tree_base + 34`: `compact_old_kv_len_u32`
/// - `tree_base + 36..53`: offline-calibrated `MatroidProphet` `tau_table[3][12]` (`36 x u16` permille, `2 x u16 / u32`)
pub const SPEC_TREE_STATE_BYTES: usize = 256;

/// Word index of `draft_tokens[0]` inside `SpecControlState` (`common_abi.glsl:SPEC_OFF_DRAFT_TOKENS_BASE`).
const SPEC_OFF_DRAFT_TOKENS_BASE_WORD: u32 = 7;
/// Word offset of packed `tree_parent_idx_u8[16]` inside the tree block (`common_abi.glsl:SPEC_TREE_OFF_PARENT_BASE`).
const SPEC_TREE_PARENT_BASE_WORD: u32 = 24;
/// Word offset of packed offline-calibrated `MatroidProphet` `tau_table[3][12]` (`18` `u32` words) inside the tree block.
const SPEC_TREE_TAU_TABLE_BASE_WORD: usize = 36;

/// Offline-calibrated `k`-uniform `MatroidProphet` fork threshold table (`Spec 04 §4.2`), indexed by
/// `[fork_budget_remaining - 1][remaining_steps - 1]` for `fork_budget_remaining in 1..=3` and
/// `remaining_steps in 1..=12`, in permille (`0..=1000`, so `100` = `10.0%` of `max(|logit_top1|, 1)`).
/// Calibrated against `Qwen3-8B` `SPEC_TRACE=2` traces (`#1310`): tighter at early steps (`k_rem 7..12`)
/// to preserve fork budget for late-burst mismatches (`nodes 7..11`), eager at tail steps (`k_rem 1..4`).
pub const MATROID_PROPHET_TAU_TABLE_PERMILLE: [[u16; 12]; 3] = [
    // fork_budget_remaining == 1 (save final fork for tight uncertainty early, spend eagerly at tail)
    [300, 230, 185, 155, 130, 115, 102, 92, 84, 78, 72, 68],
    // fork_budget_remaining == 2
    [420, 320, 250, 205, 175, 150, 132, 118, 108, 100, 92, 86],
    // fork_budget_remaining == 3
    [550, 420, 330, 265, 220, 188, 162, 144, 130, 118, 108, 100],
];

/// Pack `MATROID_PROPHET_TAU_TABLE_PERMILLE` (`3 x 12 = 36` `u16` entries) into `18` `u32` words
/// (`2 x u16` per word, little-endian) for one-time upload into the `256 B` Twin-Tree control block.
pub fn pack_matroid_prophet_tau_table_words(table_permille: &[[u16; 12]; 3]) -> [u32; 18] {
    let mut packed_words = [0u32; 18];
    for budget_idx in 0..3usize {
        for step_idx in 0..12usize {
            let flat_entry_idx = budget_idx * 12 + step_idx;
            let word_idx = flat_entry_idx >> 1;
            let bit_shift = (flat_entry_idx & 1) * 16;
            packed_words[word_idx] |= (table_permille[budget_idx][step_idx] as u32) << bit_shift;
        }
    }
    packed_words
}

pub struct SpecControlBuffers {
    /// `DEVICE_LOCAL`: `[0..160)` = `SpecControlState` (`[0..39]` `u32`), `[160..)` (`[40..]`) =
    /// `output_token_ring[max_tokens]`, followed by `256 B`-aligned `tree_state_word_off` (`256 B`
    /// Twin-Tree block), optional `qk_norm_tail`, `128 B` `SamplingControlBlock`, `seen_token_bitmap`,
    /// and optional `seen_row_bitmap` (for permuted `lm_head`).
    pub device_buf: VulkanDeviceBuffer,
    /// `HOST_VISIBLE | HOST_COHERENT` `320 B` (`2 x 160 B`) ping-pong shadow for race-free
    /// zero-allocation burst-end & 2-deep async `N = 1` ring state reads.
    pub host_shadow: VulkanDeviceBuffer,
    pub max_output_tokens: u32,
    /// `u32` word offset inside `device_buf` of the `256 B` GPU-driven Twin-Tree control block.
    pub tree_state_word_off: u32,
    /// `u32` word offset inside `device_buf` of the `256 B`-aligned `128 B` `SamplingControlBlock`.
    pub sampling_ctrl_word_off: u32,
    /// `u32` word offset inside `device_buf` of the `256 B`-aligned `seen_token_bitmap` (`orig_token_id >> 5`).
    pub seen_token_bitmap_word_off: u32,
    /// `u32` word offset inside `device_buf` of the `256 B`-aligned `seen_row_bitmap` (`row_idx >> 5`;
    /// aliases `seen_token_bitmap_word_off` when `lm_head` is unpermuted).
    pub seen_row_bitmap_word_off: u32,
    /// Diagnostic-only `HOST_VISIBLE` per-burst snapshot (`BITLOCK_NEXTGEN_SPEC_TRACE=2`), `None` otherwise:
    /// `[0..16)` = `draft_tokens[0..16]`, `[16..32)` = Verify argmax tokens, `[32..36)` = packed
    /// `tree_parent_idx_u8[16]`, all copied on GPU just before verify overwrites them.
    pub burst_trace_snapshot: Option<VulkanDeviceBuffer>,
}

/// Number of main-chain Draft steps in a burst of `burst_draft_k` Verify drafts: `BitNest-1R`
/// Twin-Tree bursts (`k7`, `k15`) reserve the last `3` Verify slots for fork leaves, so only
/// `k7 -> 4` / `k15 -> 12` Draft steps form the main chain (`k3 -> 3`, `k0 -> 0` have no forks).
/// Used by: `transformer_runner::record_burst_graph_with_ring`, `SpeculativeBurstBank::run_decode_loop`.
pub const fn main_chain_draft_depth(burst_draft_k: u32, has_twin_tree_trunk: bool) -> u32 {
    if has_twin_tree_trunk && burst_draft_k == 15 {
        12
    } else if has_twin_tree_trunk && burst_draft_k == 7 {
        4
    } else {
        burst_draft_k
    }
}

/// Number of `u32` words in `SpecControlBuffers::burst_trace_snapshot`.
pub const SPEC_BURST_TRACE_SNAPSHOT_WORDS: usize = 36;

/// `true` when `BITLOCK_NEXTGEN_SPEC_TRACE` requests the per-burst snapshot (`=2`).
fn per_burst_trace_requested() -> bool {
    std::env::var("BITLOCK_NEXTGEN_SPEC_TRACE").is_ok_and(|value| value == "2")
}

impl SpecControlBuffers {
    pub fn allocate(ctx: &NextGenVulkanContext, max_output_tokens: u32) -> Result<Self, String> {
        let (control_buffers, _) = Self::allocate_with_tail_bytes(ctx, max_output_tokens, 0)?;
        Ok(control_buffers)
    }

    /// Allocate `SpecControlBuffers` with optional 256-byte-aligned static tail storage
    /// (e.g. load-time fused `q_norm`/`k_norm` weights read via `seq_pos_buf`), returning
    /// `(buffers, tail_word_offset)`.
    pub fn allocate_with_tail_bytes(
        ctx: &NextGenVulkanContext,
        max_output_tokens: u32,
        tail_bytes: usize,
    ) -> Result<(Self, u32), String> {
        Self::allocate_with_sampling_tail(ctx, max_output_tokens, tail_bytes, 0, false)
    }

    /// Allocate `SpecControlBuffers` with optional `qk_norm_tail` followed by the `256 B`-aligned
    /// `128 B` `SamplingControlBlock`, `seen_token_bitmap`, and optional `seen_row_bitmap` (only
    /// when `has_fiber_perm == true`; otherwise aliases `seen_token_bitmap` for `0 B` extra VRAM).
    /// Keeping `qk_norm_tail` before the sampling tail preserves `qk_norm_tail_word_off <= 0xFFFF`
    /// and leaves `[0..160 B)` `SpecControlState` untouched (`0` extra `VkBuffer` objects).
    pub fn allocate_with_sampling_tail(
        ctx: &NextGenVulkanContext,
        max_output_tokens: u32,
        qk_tail_bytes: usize,
        vocab_size: u32,
        has_fiber_perm: bool,
    ) -> Result<(Self, u32), String> {
        let state_bytes = core::mem::size_of::<SpecControlState>();
        let base_bytes = state_bytes + (max_output_tokens as usize).saturating_mul(4).max(256);
        let tree_state_byte_offset = (base_bytes + 255) & !255;
        let qk_tail_byte_offset = tree_state_byte_offset + SPEC_TREE_STATE_BYTES;
        let after_qk_bytes = qk_tail_byte_offset + qk_tail_bytes;
        let sampling_ctrl_byte_offset = (after_qk_bytes + 255) & !255;
        // 128 B SamplingControlBlock padded to 256 B alignment for the seen bitmap.
        let seen_token_bitmap_byte_offset = sampling_ctrl_byte_offset + 256;
        let bitmap_words = (vocab_size as usize).div_ceil(32).max(1);
        let bitmap_bytes_aligned = (bitmap_words * 4 + 255) & !255;
        let (seen_row_bitmap_byte_offset, device_bytes) = if vocab_size == 0 {
            (seen_token_bitmap_byte_offset, seen_token_bitmap_byte_offset + 256)
        } else if has_fiber_perm {
            let row_off = seen_token_bitmap_byte_offset + bitmap_bytes_aligned;
            (row_off, row_off + bitmap_bytes_aligned)
        } else {
            (
                seen_token_bitmap_byte_offset,
                seen_token_bitmap_byte_offset + bitmap_bytes_aligned,
            )
        };
        let device_buf = ctx.allocator.alloc_device_buffer(device_bytes)?;
        let host_shadow = ctx
            .allocator
            .alloc_host_visible_buffer(state_bytes * SPEC_HOST_SHADOW_SLOTS)?;
        let burst_trace_snapshot = if per_burst_trace_requested() {
            Some(
                ctx.allocator
                    .alloc_host_visible_buffer(SPEC_BURST_TRACE_SNAPSHOT_WORDS * 4)?,
            )
        } else {
            None
        };
        Ok((
            Self {
                device_buf,
                host_shadow,
                max_output_tokens,
                tree_state_word_off: (tree_state_byte_offset / 4) as u32,
                sampling_ctrl_word_off: (sampling_ctrl_byte_offset / 4) as u32,
                seen_token_bitmap_word_off: (seen_token_bitmap_byte_offset / 4) as u32,
                seen_row_bitmap_word_off: (seen_row_bitmap_byte_offset / 4) as u32,
                burst_trace_snapshot,
            },
            (qk_tail_byte_offset / 4) as u32,
        ))
    }

    /// Byte offset inside `host_shadow` for ping-pong slot `slot & 1` (`0` or `160`).
    #[inline]
    pub const fn shadow_slot_byte_offset(slot: usize) -> u64 {
        ((slot & 1) * core::mem::size_of::<SpecControlState>()) as u64
    }

    /// Initialize `SpecControlState` (and default linear Twin-Tree metadata) on both GPU and
    /// both `host_shadow` ping-pong slots after prefill finishes.
    pub fn initialize(
        &mut self,
        ctx: &NextGenVulkanContext,
        state: &SpecControlState,
    ) -> Result<(), String> {
        let bytes = bytemuck::bytes_of(state);
        ctx.upload_into_device(&self.device_buf, 0, bytes)?;
        const STATE_BYTES: usize = core::mem::size_of::<SpecControlState>();
        let mut init_shadow = [0u8; STATE_BYTES * SPEC_HOST_SHADOW_SLOTS];
        init_shadow[..STATE_BYTES].copy_from_slice(bytes);
        init_shadow[STATE_BYTES..].copy_from_slice(bytes);
        self.host_shadow.write_host_bytes(&init_shadow)?;
        let mut tree_words = [0u32; SPEC_TREE_STATE_BYTES / 4];
        for node_idx in 0u32..16u32 {
            tree_words[node_idx as usize] = state.kv_len.saturating_add(node_idx);
            let anc_mask: u32 = ((1u32 << (node_idx + 1)) - 1) & 0xFFFF;
            let anc_word_idx = 16 + ((node_idx >> 1) as usize);
            tree_words[anc_word_idx] |= anc_mask << ((node_idx & 1) * 16);
            let parent_idx = node_idx.saturating_sub(1) & 0xFF;
            let parent_word_idx = 24 + ((node_idx >> 2) as usize);
            tree_words[parent_word_idx] |= parent_idx << ((node_idx & 3) * 8);
        }
        tree_words[28] = 3; // default B = 3 Twin-Tree fork budget for N = 16
        let packed_tau_words =
            pack_matroid_prophet_tau_table_words(&MATROID_PROPHET_TAU_TABLE_PERMILLE);
        tree_words[SPEC_TREE_TAU_TABLE_BASE_WORD..SPEC_TREE_TAU_TABLE_BASE_WORD + 18]
            .copy_from_slice(&packed_tau_words);
        ctx.upload_into_device(
            &self.device_buf,
            (self.tree_state_word_off as u64) * 4,
            bytemuck::cast_slice(&tree_words),
        )?;
        Ok(())
    }

    /// Read the `160 B` `SpecControlState` from coherent `host_shadow` ping-pong slot `slot & 1`
    /// (`0` allocs). Call strictly after waiting on the submission that targeted `slot & 1`.
    pub fn read_shadow_slot(&self, slot: usize) -> Result<SpecControlState, String> {
        let state_bytes = core::mem::size_of::<SpecControlState>();
        let byte_off = Self::shadow_slot_byte_offset(slot) as usize;
        let slice = self
            .host_shadow
            .as_mapped_slice()
            .ok_or_else(|| "SpecControlBuffers host_shadow is not host-mapped".to_string())?;
        if byte_off + state_bytes > slice.len() {
            return Err(format!(
                "SpecControlBuffers host_shadow too small ({} B) for slot {} (need {} B)",
                slice.len(),
                slot & 1,
                byte_off + state_bytes
            ));
        }
        Ok(*bytemuck::from_bytes(&slice[byte_off..byte_off + state_bytes]))
    }

    /// Read the latest `160 B` `SpecControlState` from coherent `host_shadow` slot `0` (`0` allocs;
    /// used by synchronous single-shot bursts and prefill).
    #[inline]
    pub fn read_shadow(&self) -> Result<SpecControlState, String> {
        self.read_shadow_slot(0)
    }

    /// Record the canonical `SpecControlState` (`160 B`) compute->transfer copy into coherent
    /// `host_shadow` ping-pong slot `shadow_slot & 1`, followed by a compute barrier ensuring
    /// `device_buf` writes (`kv_len`, `draft_tokens[0]`) are visible to the next async submission.
    pub fn record_copy_state_to_host_shadow_slot(
        &self,
        recorder: &mut NextGenCommandRecorder<'_>,
        shadow_slot: usize,
    ) {
        recorder.compute_to_transfer_barrier();
        recorder.copy_buffer(
            self.device_buf.raw_buffer(),
            self.host_shadow.raw_buffer(),
            0,
            Self::shadow_slot_byte_offset(shadow_slot),
            core::mem::size_of::<SpecControlState>() as u64,
        );
        recorder.compute_barrier();
    }

    /// Record GPU copies of `draft_tokens[0..16]`, Verify argmax tokens, and packed tree parents into
    /// `burst_trace_snapshot` (no-op when per-burst tracing is off). Must be recorded BEFORE
    /// verify overwrites `draft_tokens`.
    pub fn record_burst_trace_snapshot(
        &self,
        recorder: &mut NextGenCommandRecorder<'_>,
        verify_argmax_buf: &VulkanDeviceBuffer,
    ) {
        let Some(snapshot) = self.burst_trace_snapshot.as_ref() else {
            return;
        };
        let word_bytes = 4u64;
        recorder.compute_to_transfer_barrier();
        recorder.copy_buffer(
            self.device_buf.raw_buffer(),
            snapshot.raw_buffer(),
            (SPEC_OFF_DRAFT_TOKENS_BASE_WORD as u64) * word_bytes,
            0,
            16 * word_bytes,
        );
        recorder.copy_buffer(
            verify_argmax_buf.raw_buffer(),
            snapshot.raw_buffer(),
            0,
            16 * word_bytes,
            16 * word_bytes,
        );
        recorder.copy_buffer(
            self.device_buf.raw_buffer(),
            snapshot.raw_buffer(),
            ((self.tree_state_word_off + SPEC_TREE_PARENT_BASE_WORD) as u64) * word_bytes,
            32 * word_bytes,
            4 * word_bytes,
        );
        recorder.transfer_to_compute_barrier();
    }

    /// Read the latest per-burst trace snapshot (`None` when tracing is off).
    pub fn read_burst_trace_snapshot(&self) -> Option<[u32; SPEC_BURST_TRACE_SNAPSHOT_WORDS]> {
        let slice = self.burst_trace_snapshot.as_ref()?.as_mapped_slice()?;
        let mut words = [0u32; SPEC_BURST_TRACE_SNAPSHOT_WORDS];
        for (word_idx, word) in words.iter_mut().enumerate() {
            let byte_idx = word_idx * 4;
            *word = u32::from_le_bytes([
                slice[byte_idx],
                slice[byte_idx + 1],
                slice[byte_idx + 2],
                slice[byte_idx + 3],
            ]);
        }
        Some(words)
    }

    /// Download the generated verified token ring `[0..count)` after generation finishes.
    pub fn download_output_tokens(
        &self,
        ctx: &NextGenVulkanContext,
        count: u32,
    ) -> Result<Vec<u32>, String> {
        let download_count = count.min(self.max_output_tokens) as usize;
        if download_count == 0 {
            return Ok(Vec::new());
        }
        let raw_bytes = ctx.download_from_device(
            &self.device_buf,
            core::mem::size_of::<SpecControlState>() as u64,
            download_count * 4,
        )?;
        Ok(bytemuck::cast_slice(&raw_bytes).to_vec())
    }
}

/// Record `speculative_bf16_verify_and_kv_rollback_core13.comp` (`Layout D`) + `160 B` shadow copy at burst end
/// using default thresholds (`pc.num_blk64 = 0`).
///
/// Synced with `gpu_vulkan/next_gen/bf16/speculative/speculative_bf16_verify_and_kv_rollback_core13.comp`:
/// - `binding 3`: `verify_argmax_buf` (RO)
/// - `binding 4`: `spec_control_and_ring_buf` (RW: `[0..39]` = `160 B` `SpecControlState`, `[40..]` = ring)
/// - `pc.m = eos_token_id`, `pc.n = max_output_tokens`, `pc.k = burst_draft_k`, `pc.aux_word_offset = 0`.
pub fn record_spec_verify_and_kv_rollback(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    verify_argmax_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    burst_draft_k: u32,
    eos_token_id: u32,
) -> Result<(), String> {
    record_spec_verify_and_kv_rollback_with_cfg(
        ctx,
        recorder,
        verify_argmax_buf,
        spec_bufs,
        burst_draft_k,
        eos_token_id,
        None,
    )
}

/// Record `speculative_bf16_verify_and_kv_rollback_core13.comp` (`Layout D`) with optional packed cost-ratio
/// thresholds in `push_constants.num_blk64` (`None` -> `0u` default `(196, 230, 242, 16)`),
/// copying `SpecControlState` into `host_shadow` slot `0`.
pub fn record_spec_verify_and_kv_rollback_with_cfg(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    verify_argmax_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    burst_draft_k: u32,
    eos_token_id: u32,
    threshold_cfg: Option<SpecThresholdConfig>,
) -> Result<(), String> {
    record_spec_verify_and_kv_rollback_with_cfg_slot(
        ctx,
        recorder,
        verify_argmax_buf,
        spec_bufs,
        burst_draft_k,
        eos_token_id,
        threshold_cfg,
        0,
    )
}

/// Same as [`record_spec_verify_and_kv_rollback_with_cfg`], copying `SpecControlState` into
/// ping-pong `host_shadow` slot `shadow_slot & 1` for race-free 2-deep async `N = 1` pipelining.
#[allow(clippy::too_many_arguments)]
pub fn record_spec_verify_and_kv_rollback_with_cfg_slot(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    verify_argmax_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    burst_draft_k: u32,
    eos_token_id: u32,
    threshold_cfg: Option<SpecThresholdConfig>,
    shadow_slot: usize,
) -> Result<(), String> {
    let pipeline = ctx.load_pipeline(
        "speculative_bf16_verify_and_kv_rollback_core13",
        NextGenLayoutKind::LayoutD,
        Some(64),
    )?;
    let mut push_constants = MatrixPushConstants::default();
    push_constants.m = eos_token_id;
    push_constants.n = spec_bufs.max_output_tokens;
    push_constants.k = burst_draft_k;
    push_constants.num_blk64 = threshold_cfg.map_or(0, SpecThresholdConfig::pack_u32);
    push_constants.aux_word_offset = 0;

    let bindings = [
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        verify_argmax_buf,
        BufferBinding::whole(&spec_bufs.device_buf),
    ];
    recorder.dispatch(&pipeline, &bindings, &push_constants, 1, 1, 1)?;
    spec_bufs.record_copy_state_to_host_shadow_slot(recorder, shadow_slot);
    Ok(())
}

/// Outcome of executing up to `max_steps` direct `N = 1` steps on the race-free 2-slot async ring.
#[derive(Clone, Copy, Debug)]
pub struct DirectN1RingOutcome {
    pub submitted_steps: u32,
    pub final_state: SpecControlState,
    /// `true` iff `on_step_complete` returned `Ok(true)` to stop early (EOS, cancel, or target hit).
    pub stopped_early: bool,
}

/// Execute up to `max_steps` direct `N = 1` decode steps via a race-free 2-deep async timeline
/// ring with alternating `host_shadow` ping-pong slots (`cmd_direct_n1[0]` -> slot `0`,
/// `cmd_direct_n1[1]` -> slot `1`).
///
/// While GPU executes step `i` writing `host_shadow[i & 1]`, the host waits on step `i - 1` and
/// reads only `host_shadow[(i - 1) & 1]` (`0` DMA races, `0` torn reads, `0` extra GPU stalls).
/// Every submitted command buffer is waited to completion before returning.
pub fn run_direct_n1_async_ring<F>(
    ctx: &NextGenVulkanContext,
    cmd_direct_n1: &[RecordedCommandGraph; SPEC_HOST_SHADOW_SLOTS],
    spec_bufs: &SpecControlBuffers,
    max_steps: u32,
    initial_state: SpecControlState,
    mut on_step_complete: F,
) -> Result<DirectN1RingOutcome, String>
where
    F: FnMut(SpecControlState) -> Result<bool, String>,
{
    if max_steps == 0 {
        return Ok(DirectN1RingOutcome {
            submitted_steps: 0,
            final_state: initial_state,
            stopped_early: false,
        });
    }
    let mut submitted_steps = 0u32;
    let mut in_flight_prev: Option<(u64, usize)> = None;
    while submitted_steps < max_steps {
        let cur_slot = (submitted_steps as usize) & 1;
        let prev_tl = in_flight_prev.map(|(tl, _)| tl);
        let cur_tl = ctx.submit_async_after(&cmd_direct_n1[cur_slot], prev_tl)?;
        submitted_steps += 1;
        if let Some((wait_tl, prev_slot)) = in_flight_prev {
            ctx.wait_timeline(wait_tl)?;
            let completed_state = spec_bufs.read_shadow_slot(prev_slot)?;
            if on_step_complete(completed_state)? {
                // Drain the already-submitted next step on GPU before returning so no buffer
                // stays in use by an unfinished command buffer.
                ctx.wait_timeline(cur_tl)?;
                return Ok(DirectN1RingOutcome {
                    submitted_steps,
                    final_state: completed_state,
                    stopped_early: true,
                });
            }
        }
        in_flight_prev = Some((cur_tl, cur_slot));
    }
    let Some((last_tl, last_slot)) = in_flight_prev else {
        return Ok(DirectN1RingOutcome {
            submitted_steps,
            final_state: initial_state,
            stopped_early: false,
        });
    };
    ctx.wait_timeline(last_tl)?;
    let completed_state = spec_bufs.read_shadow_slot(last_slot)?;
    let stopped_early = on_step_complete(completed_state)?;
    Ok(DirectN1RingOutcome {
        submitted_steps,
        final_state: completed_state,
        stopped_early,
    })
}

/// Static `4`-graph self-speculative burst bank (`K ∈ {0, 3, 7, 15}` -> `N ∈ {1, 4, 8, 16}` full-tile `CoopMat`).
pub struct SpeculativeBurstBank {
    /// `true` when the trunk is `BitNest-1R` (`k7`/`k15` bursts reserve `3` Verify slots for Twin-Tree forks).
    pub has_twin_tree_trunk: bool,
    /// Dynamic ladder cap (`15` for dense / `< 32`-expert MoE; `7` for `>= 32`-expert `3D` MoE
    /// where `N = 16` activates ~1.35x more unique experts than `N = 8`). Explicit
    /// `BITLOCK_NEXTGEN_PIN_VERIFY_N` still overrides this cap.
    pub max_dynamic_draft_k: u32,
    /// Ping-pong `N = 1` graphs: `[0]` copies `SpecControlState` to `host_shadow` slot `0`,
    /// `[1]` copies to slot `1` for race-free 2-deep async pipelining.
    pub cmd_direct_n1: [RecordedCommandGraph; SPEC_HOST_SHADOW_SLOTS],
    pub cmd_burst_k3: RecordedCommandGraph,
    pub cmd_burst_k7: RecordedCommandGraph,
    pub cmd_burst_k15: RecordedCommandGraph,
    pub cmd_burst_k31: Option<RecordedCommandGraph>,
}

/// Default maximum dynamic speculative draft depth (`K = 15` -> `N = 16` Verify, Spec 04 §4.2 `d = 12 + 3`).
#[cfg(test)]
const DEFAULT_MAX_DYNAMIC_DRAFT_K: u32 = 15;

/// Parse optional `BITLOCK_NEXTGEN_PIN_VERIFY_N` (`4 -> Some(3)`, `8 -> Some(7)`, `16 -> Some(15)`).
/// Returns `None` when unset or unrecognized so the dynamic speculative state machine runs
/// up to `DEFAULT_MAX_DYNAMIC_DRAFT_K` (`15`, `N = 16`).
#[inline]
pub(crate) fn resolve_pinned_draft_k(raw_pin_verify_n: Option<u32>) -> Option<u32> {
    match raw_pin_verify_n {
        Some(4) => Some(3),
        Some(8) => Some(7),
        Some(16) => Some(15),
        Some(32) => Some(31),
        _ => None,
    }
}

/// Resolve the effective speculative draft depth for a burst step:
/// - Non-speculative direct `N = 1` decode (`active_draft_k == 0 && low_accept_cooldown == 0`)
///   always stays at `0`.
/// - Explicit `BITLOCK_NEXTGEN_PIN_VERIFY_N` overrides the ladder (`4 -> 3`, `8 -> 7`, `16 -> 15`).
/// - Default dynamic ladder reaches `DEFAULT_MAX_DYNAMIC_DRAFT_K` (`15`, `N = 16`).
#[inline]
pub(crate) fn select_effective_draft_k_with_cap(
    active_draft_k: u32,
    low_accept_cooldown: u32,
    pinned_draft_k: Option<u32>,
    max_dynamic_draft_k: u32,
) -> u32 {
    if active_draft_k == 0 && low_accept_cooldown == 0 {
        0
    } else if let Some(pinned_k) = pinned_draft_k {
        pinned_k
    } else {
        active_draft_k.min(max_dynamic_draft_k)
    }
}

#[cfg(test)]
#[inline]
fn select_effective_draft_k(
    active_draft_k: u32,
    low_accept_cooldown: u32,
    pinned_draft_k: Option<u32>,
) -> u32 {
    select_effective_draft_k_with_cap(
        active_draft_k,
        low_accept_cooldown,
        pinned_draft_k,
        DEFAULT_MAX_DYNAMIC_DRAFT_K,
    )
}

impl SpeculativeBurstBank {
    /// Select the pre-recorded synchronous command graph matching `active_draft_k ∈ {0, 3, 7, 15}`
    /// (every synchronous graph copies `SpecControlState` into `host_shadow` slot `0`).
    #[inline]
    pub fn graph_for_k(&self, active_draft_k: u32) -> &RecordedCommandGraph {
        match active_draft_k {
            0 => &self.cmd_direct_n1[0],
            3 => &self.cmd_burst_k3,
            7 => &self.cmd_burst_k7,
            31 => self.cmd_burst_k31.as_ref().unwrap_or(&self.cmd_burst_k15),
            _ => &self.cmd_burst_k15,
        }
    }

    /// Execute the autoregressive decode loop up to `max_new_tokens` (or `EOS`), pipelining
    /// `cmd_direct_n1` via a `2`-deep async timeline ring during `low_accept_cooldown` so
    /// low-acceptance decode never stalls per token on CPU-GPU syncs.
    pub fn run_decode_loop(
        &self,
        ctx: &Arc<NextGenVulkanContext>,
        spec_bufs: &SpecControlBuffers,
        max_new_tokens: u32,
    ) -> Result<Vec<u32>, String> {
        let trace_spec = std::env::var("BITLOCK_NEXTGEN_SPEC_TRACE")
            .is_ok_and(|value| value == "1" || value == "2");
        let pinned_draft_k = resolve_pinned_draft_k(
            std::env::var("BITLOCK_NEXTGEN_PIN_VERIFY_N")
                .ok()
                .and_then(|raw_value| raw_value.parse::<u32>().ok()),
        );
        let mut burst_counts_by_tier = [0u32; 5]; // [K=0, K=3, K=7, K=15, K=31]
        let mut total_accepted: u32 = 0;
        let mut total_drafted: u32 = 0;
        let mut total_observed: u32 = 0;
        let mut state = spec_bufs.read_shadow()?;
        while state.eos_hit == 0 && state.generated_count < max_new_tokens {
            // Exact cost-optimal tail clamp (`0` wasted tail drafts, `0` host->GPU writes;
            // `record_spec_verify_and_kv_rollback` passes `push_constants.k = burst_draft_k` matching the selected graph).
            let remaining_tokens = max_new_tokens.saturating_sub(state.generated_count);
            let effective_draft_k = select_effective_draft_k_with_cap(
                state.active_draft_k,
                state.low_accept_cooldown,
                pinned_draft_k,
                self.max_dynamic_draft_k,
            );
            let launched_draft_k =
                clamp_burst_draft_k_for_remaining(effective_draft_k, remaining_tokens);
            if launched_draft_k == 0
                && (state.low_accept_cooldown == 0
                    || (state.low_accept_cooldown > 1
                        && state.low_accept_cooldown != SPEC_COOLDOWN_PROBE_ACTIVE))
            {
                // Pipeline direct N=1 steps (either full non-speculative decode or sustained
                // low-accept cooldown) via the race-free 2-slot ping-pong async timeline ring.
                let batch_steps = if state.low_accept_cooldown == 0 {
                    remaining_tokens
                } else {
                    state.low_accept_cooldown.min(remaining_tokens)
                };
                let outcome = run_direct_n1_async_ring(
                    ctx,
                    &self.cmd_direct_n1,
                    spec_bufs,
                    batch_steps,
                    state,
                    |completed| {
                        Ok(completed.eos_hit != 0 || completed.generated_count >= max_new_tokens)
                    },
                )?;
                burst_counts_by_tier[0] =
                    burst_counts_by_tier[0].saturating_add(outcome.submitted_steps);
                state = outcome.final_state;
                continue;
            }
            let graph = self.graph_for_k(launched_draft_k);
            ctx.submit_and_wait(graph)?;
            let burst_tier_idx = match launched_draft_k {
                0 => 0,
                3 => 1,
                7 => 2,
                15 => 3,
                _ => 4,
            };
            burst_counts_by_tier[burst_tier_idx] =
                burst_counts_by_tier[burst_tier_idx].saturating_add(1);
            total_drafted = total_drafted.saturating_add(main_chain_draft_depth(
                launched_draft_k,
                self.has_twin_tree_trunk,
            ));
            state = spec_bufs.read_shadow_slot(0)?;
            if let Some(snapshot) = spec_bufs.read_burst_trace_snapshot() {
                eprintln!(
                    "[SPEC_BURST] k={} accepted={} draft={:?} verify={:?} parents={:08x?}",
                    launched_draft_k,
                    state.last_accepted,
                    &snapshot[0..16],
                    &snapshot[16..32],
                    &snapshot[32..36]
                );
            }
            if launched_draft_k > 0 {
                total_accepted = total_accepted.saturating_add(state.last_accepted);
                let observed_trials = (state.last_accepted + 1).min(main_chain_draft_depth(
                    launched_draft_k,
                    self.has_twin_tree_trunk,
                ));
                total_observed = total_observed.saturating_add(observed_trials);
            }
        }
        if trace_spec {
            let total_bursts: u32 = burst_counts_by_tier.iter().sum();
            let emitted_count = state.generated_count.min(max_new_tokens);
            eprintln!(
                "[SPEC_TRACE] generated={} total_bursts={} bursts(k0={},k3={},k7={},k15={},k31={}) accepted={}/{} observed={} final_ema_q8={} final_k={}",
                emitted_count,
                total_bursts,
                burst_counts_by_tier[0],
                burst_counts_by_tier[1],
                burst_counts_by_tier[2],
                burst_counts_by_tier[3],
                burst_counts_by_tier[4],
                total_accepted,
                total_drafted,
                total_observed,
                state.ema_accept_q8,
                state.active_draft_k
            );
        }
        let emitted_token_count = state.generated_count.min(max_new_tokens);
        spec_bufs.download_output_tokens(ctx, emitted_token_count)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        main_chain_draft_depth, pack_matroid_prophet_tau_table_words, resolve_pinned_draft_k,
        select_effective_draft_k, SpecControlBuffers, MATROID_PROPHET_TAU_TABLE_PERMILLE,
        SPEC_HOST_SHADOW_SLOTS,
    };
    use crate::next_gen_runtime::abi::SpecControlState;

    #[test]
    fn test_host_shadow_ping_pong_slot_offsets() {
        let state_bytes = core::mem::size_of::<SpecControlState>() as u64;
        assert_eq!(state_bytes, 160);
        assert_eq!(SPEC_HOST_SHADOW_SLOTS, 2);
        assert_eq!(SpecControlBuffers::shadow_slot_byte_offset(0), 0);
        assert_eq!(SpecControlBuffers::shadow_slot_byte_offset(1), 160);
        assert_eq!(SpecControlBuffers::shadow_slot_byte_offset(2), 0);
        assert_eq!(SpecControlBuffers::shadow_slot_byte_offset(3), 160);
    }

    #[test]
    fn test_resolve_pinned_draft_k() {
        assert_eq!(resolve_pinned_draft_k(None), None);
        assert_eq!(resolve_pinned_draft_k(Some(4)), Some(3));
        assert_eq!(resolve_pinned_draft_k(Some(8)), Some(7));
        assert_eq!(resolve_pinned_draft_k(Some(16)), Some(15));
        assert_eq!(resolve_pinned_draft_k(Some(1)), None);
        assert_eq!(resolve_pinned_draft_k(Some(32)), Some(31));
        assert_eq!(resolve_pinned_draft_k(Some(64)), None);
    }

    #[test]
    fn test_select_effective_draft_k_allows_dynamic_k15() {
        // Direct N=1 decode stays at 0 even when pin is set.
        assert_eq!(select_effective_draft_k(0, 0, None), 0);
        assert_eq!(select_effective_draft_k(0, 0, Some(15)), 0);
        // Cooldown stays at 0 under default dynamic mode.
        assert_eq!(select_effective_draft_k(0, 8, None), 0);
        // Default dynamic ladder reaches K=3, K=7, and K=15 (N=16, Spec 04 d=12+3).
        assert_eq!(select_effective_draft_k(3, 0, None), 3);
        assert_eq!(select_effective_draft_k(7, 0, None), 7);
        assert_eq!(select_effective_draft_k(15, 0, None), 15);
        // Explicit BITLOCK_NEXTGEN_PIN_VERIFY_N overrides the dynamic ladder.
        assert_eq!(select_effective_draft_k(7, 0, Some(15)), 15);
        assert_eq!(select_effective_draft_k(15, 0, Some(7)), 7);
    }

    #[test]
    fn test_main_chain_draft_depth() {
        assert_eq!(main_chain_draft_depth(0, true), 0);
        assert_eq!(main_chain_draft_depth(3, true), 3);
        assert_eq!(main_chain_draft_depth(7, true), 4);
        assert_eq!(main_chain_draft_depth(15, true), 12);
        assert_eq!(main_chain_draft_depth(7, false), 7);
        assert_eq!(main_chain_draft_depth(15, false), 15);
    }

    #[test]
    fn test_pack_matroid_prophet_tau_table() {
        let packed_words =
            pack_matroid_prophet_tau_table_words(&MATROID_PROPHET_TAU_TABLE_PERMILLE);
        for budget_idx in 0..3usize {
            for step_idx in 0..12usize {
                let flat_idx = budget_idx * 12 + step_idx;
                let unpacked = ((packed_words[flat_idx >> 1] >> ((flat_idx & 1) * 16)) & 0xFFFF) as u16;
                assert_eq!(unpacked, MATROID_PROPHET_TAU_TABLE_PERMILLE[budget_idx][step_idx]);
                if step_idx > 0 {
                    assert!(
                        MATROID_PROPHET_TAU_TABLE_PERMILLE[budget_idx][step_idx]
                            <= MATROID_PROPHET_TAU_TABLE_PERMILLE[budget_idx][step_idx - 1]
                    );
                }
                if budget_idx > 0 {
                    assert!(
                        MATROID_PROPHET_TAU_TABLE_PERMILLE[budget_idx][step_idx]
                            >= MATROID_PROPHET_TAU_TABLE_PERMILLE[budget_idx - 1][step_idx]
                    );
                }
            }
        }
    }
}
