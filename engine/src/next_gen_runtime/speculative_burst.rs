// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `4`-graph self-speculative burst state machine, `96 B` `SpecControlState`, and `2`-deep async
//! cooldown submission ring (`engine/src/next_gen_runtime/speculative_burst.rs`).
//!
//! Implements `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §3.3 and `ZERO_TO_ONE_SPEC.md` Piece #4:
//! - Pre-records `4` static command graphs (`cmd_direct_n1`, `cmd_burst_k3`, `cmd_burst_k7`,
//!   `cmd_burst_k15` -> Verify `N in {1, 4, 8, 16}` full-tile `CoopMat`) once at startup (`0`
//!   empty-indirect-dispatch CP/ME overhead).
//! - Maintains `96 B` `SpecControlState` in `DEVICE_LOCAL` VRAM + a `96 B`
//!   `HOST_VISIBLE | HOST_COHERENT` shadow copy updated at burst end by
//!   `spec_verify_and_kv_rollback.comp` + `vkCmdCopyBuffer`.
//! - Pipelines `cmd_direct_n1` via a `2`-deep timeline ring during `low_accept_cooldown`
//!   so sustained low-acceptance workloads stay `< 1.5%` overhead vs native `N = 1`.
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

/// GPU-resident `SpecControlState` (`96 B`) + `output_token_ring[]` + coherent host shadow.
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
    /// `DEVICE_LOCAL`: `[0..96)` = `SpecControlState`, `[96..)` = `output_token_ring[max_tokens]`,
    /// followed by `256 B`-aligned `tree_state_word_off` (`256 B` Twin-Tree block) + optional tail.
    pub device_buf: VulkanDeviceBuffer,
    /// `HOST_VISIBLE | HOST_COHERENT` `96 B` shadow for zero-allocation burst-end state read.
    pub host_shadow: VulkanDeviceBuffer,
    pub max_output_tokens: u32,
    /// `u32` word offset inside `device_buf` of the `256 B` GPU-driven Twin-Tree control block.
    pub tree_state_word_off: u32,
    /// Diagnostic-only `HOST_VISIBLE` per-burst snapshot (`LSI4_NEXTGEN_SPEC_TRACE=2`), `None` otherwise:
    /// `[0..16)` = `draft_tokens[0..16]`, `[16..32)` = Verify argmax tokens, `[32..36)` = packed
    /// `tree_parent_idx_u8[16]`, all copied on GPU just before `spec_tree_verify_and_kv_compact` clears them.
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

/// `true` when `LSI4_NEXTGEN_SPEC_TRACE` requests the per-burst snapshot (`=2`).
fn per_burst_trace_requested() -> bool {
    std::env::var("LSI4_NEXTGEN_SPEC_TRACE").is_ok_and(|value| value == "2")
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
        let state_bytes = core::mem::size_of::<SpecControlState>();
        let base_bytes = state_bytes + (max_output_tokens as usize).saturating_mul(4).max(256);
        let tree_state_byte_offset = (base_bytes + 255) & !255;
        let tail_byte_offset = tree_state_byte_offset + SPEC_TREE_STATE_BYTES;
        let device_bytes = if tail_bytes > 0 {
            tail_byte_offset + tail_bytes
        } else {
            tail_byte_offset
        };
        let device_buf = ctx.allocator.alloc_device_buffer(device_bytes)?;
        let host_shadow = ctx.allocator.alloc_host_visible_buffer(state_bytes)?;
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
                burst_trace_snapshot,
            },
            (tail_byte_offset / 4) as u32,
        ))
    }

    /// Initialize `SpecControlState` (and default linear Twin-Tree metadata) on both GPU and host shadow after prefill finishes.
    pub fn initialize(
        &mut self,
        ctx: &NextGenVulkanContext,
        state: &SpecControlState,
    ) -> Result<(), String> {
        let bytes = bytemuck::bytes_of(state);
        ctx.upload_into_device(&self.device_buf, 0, bytes)?;
        self.host_shadow.write_host_bytes(bytes)?;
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

    /// Read the latest `96 B` `SpecControlState` from the coherent host shadow (`0` allocs).
    pub fn read_shadow(&self) -> Result<SpecControlState, String> {
        let slice = self
            .host_shadow
            .as_mapped_slice()
            .ok_or_else(|| "SpecControlBuffers host_shadow is not host-mapped".to_string())?;
        Ok(*bytemuck::from_bytes(&slice[..core::mem::size_of::<SpecControlState>()]))
    }

    /// Record GPU copies of `draft_tokens[0..16]`, Verify argmax tokens, and packed tree parents into
    /// `burst_trace_snapshot` (no-op when per-burst tracing is off). Must be recorded BEFORE
    /// `spec_tree_verify_and_kv_compact` Mode `0` clears the fork-slot draft tokens.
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

/// Record `spec_verify_and_kv_rollback.comp` (`Layout D`) + `96 B` shadow copy at burst end
/// using default thresholds (`pc.num_blk64 = 0`).
///
/// Synced with `gpu_vulkan/next_gen/bf16/speculative/spec_verify_and_kv_rollback.comp`:
/// - `binding 3`: `verify_argmax_buf` (RO)
/// - `binding 4`: `spec_control_and_ring_buf` (RW: `[0..23]` = `SpecControlState`, `[24..]` = ring)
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

/// Record `spec_verify_and_kv_rollback.comp` (`Layout D`) with optional packed cost-ratio
/// thresholds in `push_constants.num_blk64` (`None` -> `0u` default `(196, 230, 242, 16)`).
pub fn record_spec_verify_and_kv_rollback_with_cfg(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    verify_argmax_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    burst_draft_k: u32,
    eos_token_id: u32,
    threshold_cfg: Option<SpecThresholdConfig>,
) -> Result<(), String> {
    let pipeline = ctx.load_pipeline(
        "spec_verify_and_kv_rollback",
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
    recorder.compute_to_transfer_barrier();
    recorder.copy_buffer(
        spec_bufs.device_buf.raw_buffer(),
        spec_bufs.host_shadow.raw_buffer(),
        0,
        0,
        core::mem::size_of::<SpecControlState>() as u64,
    );
    // Ensure `spec_bufs.device_buf` writes (`kv_len`, `draft_tokens[0]`) are visible to the next
    // back-to-back async `cmd_direct_n1` submission on the compute queue (`0` cross-token hazard!).
    recorder.compute_barrier();
    Ok(())
}

// Disabled (unused Twin-Tree helpers, dead_code_audit A4-034 / A4-035):
// Backing shader `spec_tree_verify_and_kv_compact.{comp,spv}` relocated to `gpu_vulkan/dead_shaders/`.
/*
/// Record `spec_tree_verify_and_kv_compact.comp` (`Layout D`) + `96 B` shadow copy at burst end
/// (`Spec 04 §4.3`, `0` intra-burst host syncs).
///
/// Passes `spec_bufs.tree_state_word_off` in `push_constants.aux_word_offset` so the shader reads
/// `tree_position_id_u32[16]` / `tree_ancestor_mask_u16[16]` / `tree_parent_idx_u8[16]` and writes
/// `kv_compact_src_slot_u8[16]` + `kv_compact_count_u32` without clobbering `output_token_ring`.
pub fn record_spec_tree_verify_and_kv_compact(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    verify_argmax_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    burst_draft_k: u32,
    main_chain_draft_depth: u32,
    eos_token_id: u32,
    threshold_cfg: Option<SpecThresholdConfig>,
) -> Result<(), String> {
    let pipeline = ctx.load_pipeline(
        "spec_tree_verify_and_kv_compact",
        NextGenLayoutKind::LayoutD,
        Some(64),
    )?;
    let mut push_constants = MatrixPushConstants::default();
    push_constants.m = eos_token_id;
    push_constants.n = spec_bufs.max_output_tokens;
    push_constants.k = burst_draft_k.saturating_add(1).clamp(1, 16);
    push_constants.num_blk64 = threshold_cfg.map_or(0, SpecThresholdConfig::pack_u32);
    push_constants.aux_word_offset = spec_bufs.tree_state_word_off;
    push_constants.out_row_stride_u32 = main_chain_draft_depth;

    let bindings = [
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        verify_argmax_buf,
        BufferBinding::whole(&spec_bufs.device_buf),
    ];
    recorder.dispatch(&pipeline, &bindings, &push_constants, 1, 1, 1)?;
    recorder.compute_to_transfer_barrier();
    recorder.copy_buffer(
        spec_bufs.device_buf.raw_buffer(),
        spec_bufs.host_shadow.raw_buffer(),
        0,
        0,
        core::mem::size_of::<SpecControlState>() as u64,
    );
    recorder.compute_barrier();
    Ok(())
}

/// Record Mode 1 (`pc.token_offset == 1`) of `spec_tree_verify_and_kv_compact.comp` (`Layout D`):
/// in-place topological KV-cache compaction across all `(layer, kv_head)` head-major slabs
/// (`K/V[layer, num_kv_heads, max_seq_len, head_dim / 2 u32]`, `src_slot >= dst_slot`,
/// `0` traffic when `src_slot == dst_slot`, `0` intra-burst host syncs).
#[allow(clippy::too_many_arguments)]
pub fn record_spec_tree_kv_compact(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    k_cache_buf: BufferBinding,
    v_cache_buf: BufferBinding,
    spec_bufs: &SpecControlBuffers,
    num_layers: u32,
    n_kv_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
) -> Result<(), String> {
    let local_x = ctx.base_spec.local_size_x.max(64);
    let pipeline = ctx.load_pipeline(
        "spec_tree_verify_and_kv_compact",
        NextGenLayoutKind::LayoutD,
        Some(local_x),
    )?;
    let head_dim_u32 = head_dim.div_ceil(2).max(1);
    let total_head_slabs = num_layers.saturating_mul(n_kv_heads.max(1)).max(1);
    let mut push_constants = MatrixPushConstants::default();
    push_constants.m = head_dim_u32;
    push_constants.n = max_seq_len;
    push_constants.k = total_head_slabs;
    push_constants.out_row_stride_u32 = max_seq_len.saturating_mul(head_dim_u32);
    push_constants.token_offset = 1;
    push_constants.aux_word_offset = spec_bufs.tree_state_word_off;

    let bindings = [
        k_cache_buf,
        v_cache_buf,
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        BufferBinding::whole(&spec_bufs.device_buf),
    ];
    recorder.dispatch(
        &pipeline,
        &bindings,
        &push_constants,
        total_head_slabs,
        head_dim_u32.div_ceil(local_x).max(1),
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}
*/

/// Static `4`-graph self-speculative burst bank (`K ∈ {0, 3, 7, 15}` -> `N ∈ {1, 4, 8, 16}` full-tile `CoopMat`).
pub struct SpeculativeBurstBank {
    /// `true` when the trunk is `BitNest-1R` (`k7`/`k15` bursts reserve `3` Verify slots for Twin-Tree forks).
    pub has_twin_tree_trunk: bool,
    /// Dynamic ladder cap (`15` for dense / `< 32`-expert MoE; `7` for `>= 32`-expert `3D` MoE
    /// where `N = 16` activates ~1.35x more unique experts than `N = 8`). Explicit
    /// `LSI4_NEXTGEN_PIN_VERIFY_N` still overrides this cap.
    pub max_dynamic_draft_k: u32,
    pub cmd_direct_n1: RecordedCommandGraph,
    pub cmd_burst_k3: RecordedCommandGraph,
    pub cmd_burst_k7: RecordedCommandGraph,
    pub cmd_burst_k15: RecordedCommandGraph,
}

/// Default maximum dynamic speculative draft depth (`K = 15` -> `N = 16` Verify, Spec 04 §4.2 `d = 12 + 3`).
const DEFAULT_MAX_DYNAMIC_DRAFT_K: u32 = 15;

/// Parse optional `LSI4_NEXTGEN_PIN_VERIFY_N` (`4 -> Some(3)`, `8 -> Some(7)`, `16 -> Some(15)`).
/// Returns `None` when unset or unrecognized so the dynamic speculative state machine runs
/// up to `DEFAULT_MAX_DYNAMIC_DRAFT_K` (`15`, `N = 16`).
#[inline]
fn resolve_pinned_draft_k(raw_pin_verify_n: Option<u32>) -> Option<u32> {
    match raw_pin_verify_n {
        Some(4) => Some(3),
        Some(8) => Some(7),
        Some(16) => Some(15),
        _ => None,
    }
}

/// Resolve the effective speculative draft depth for a burst step:
/// - Non-speculative direct `N = 1` decode (`active_draft_k == 0 && low_accept_cooldown == 0`)
///   always stays at `0`.
/// - Explicit `LSI4_NEXTGEN_PIN_VERIFY_N` overrides the ladder (`4 -> 3`, `8 -> 7`, `16 -> 15`).
/// - Default dynamic ladder reaches `DEFAULT_MAX_DYNAMIC_DRAFT_K` (`15`, `N = 16`).
#[inline]
fn select_effective_draft_k_with_cap(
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
        active_draft_k.min(max_dynamic_draft_k.min(DEFAULT_MAX_DYNAMIC_DRAFT_K))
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
    /// Select the pre-recorded command graph matching `active_draft_k ∈ {0, 3, 7, 15}`.
    #[inline]
    pub fn graph_for_k(&self, active_draft_k: u32) -> &RecordedCommandGraph {
        match active_draft_k {
            0 => &self.cmd_direct_n1,
            3 => &self.cmd_burst_k3,
            7 => &self.cmd_burst_k7,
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
        let trace_spec = std::env::var("LSI4_NEXTGEN_SPEC_TRACE")
            .is_ok_and(|value| value == "1" || value == "2");
        let pinned_draft_k = resolve_pinned_draft_k(
            std::env::var("LSI4_NEXTGEN_PIN_VERIFY_N")
                .ok()
                .and_then(|raw_value| raw_value.parse::<u32>().ok()),
        );
        let mut burst_counts_by_tier = [0u32; 4]; // [K=0, K=3, K=7, K=15]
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
            if launched_draft_k == 0 && state.low_accept_cooldown == 0 {
                // `enable_speculative=false` direct N=1 decode stays at K=0 for the full sequence:
                // keep 2 steps in flight via the async timeline ring to eliminate host-GPU sync bubbles.
                let mut submitted_steps = 0u32;
                let mut previous_timeline_value: Option<u64> = None;
                while submitted_steps < remaining_tokens {
                    let submitted_timeline_value =
                        ctx.submit_async_after(&self.cmd_direct_n1, previous_timeline_value)?;
                    submitted_steps += 1;
                    if let Some(waited_timeline_value) = previous_timeline_value {
                        ctx.wait_timeline(waited_timeline_value)?;
                        state = spec_bufs.read_shadow()?;
                        if state.eos_hit != 0 || state.generated_count >= max_new_tokens {
                            ctx.wait_timeline(submitted_timeline_value)?;
                            previous_timeline_value = None;
                            break;
                        }
                    }
                    previous_timeline_value = Some(submitted_timeline_value);
                }
                if let Some(final_timeline_value) = previous_timeline_value {
                    ctx.wait_timeline(final_timeline_value)?;
                }
                burst_counts_by_tier[0] = burst_counts_by_tier[0].saturating_add(submitted_steps);
                state = spec_bufs.read_shadow()?;
                continue;
            } else if launched_draft_k == 0
                && state.low_accept_cooldown > 1
                && state.low_accept_cooldown != SPEC_COOLDOWN_PROBE_ACTIVE
            {
                // Continuously pipeline ALL remaining cooldown direct N=1 steps via the 2-deep
                // async timeline ring (0 mid-cooldown GPU pipeline drains, stopping immediately on EOS).
                let cooldown_batch_steps = state.low_accept_cooldown.min(remaining_tokens);
                let mut submitted_steps = 0u32;
                let mut previous_timeline_value: Option<u64> = None;
                while submitted_steps < cooldown_batch_steps {
                    let submitted_timeline_value =
                        ctx.submit_async_after(&self.cmd_direct_n1, previous_timeline_value)?;
                    submitted_steps += 1;
                    if let Some(waited_timeline_value) = previous_timeline_value {
                        ctx.wait_timeline(waited_timeline_value)?;
                        state = spec_bufs.read_shadow()?;
                        if state.eos_hit != 0 || state.generated_count >= max_new_tokens {
                            ctx.wait_timeline(submitted_timeline_value)?;
                            previous_timeline_value = None;
                            break;
                        }
                    }
                    previous_timeline_value = Some(submitted_timeline_value);
                }
                if let Some(final_timeline_value) = previous_timeline_value {
                    ctx.wait_timeline(final_timeline_value)?;
                }
                burst_counts_by_tier[0] = burst_counts_by_tier[0].saturating_add(submitted_steps);
            } else {
                let graph = self.graph_for_k(launched_draft_k);
                ctx.submit_and_wait(graph)?;
                let burst_tier_idx = match launched_draft_k {
                    0 => 0,
                    3 => 1,
                    7 => 2,
                    _ => 3,
                };
                burst_counts_by_tier[burst_tier_idx] =
                    burst_counts_by_tier[burst_tier_idx].saturating_add(1);
                total_drafted = total_drafted.saturating_add(main_chain_draft_depth(
                    launched_draft_k,
                    self.has_twin_tree_trunk,
                ));
                if let Some(snapshot) = spec_bufs.read_burst_trace_snapshot() {
                    let burst_state = spec_bufs.read_shadow()?;
                    eprintln!(
                        "[SPEC_BURST] k={} accepted={} draft={:?} verify={:?} parents={:08x?}",
                        launched_draft_k,
                        burst_state.last_accepted,
                        &snapshot[0..16],
                        &snapshot[16..32],
                        &snapshot[32..36]
                    );
                }
            }
            state = spec_bufs.read_shadow()?;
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
                "[SPEC_TRACE] generated={} total_bursts={} bursts(k0={},k3={},k7={},k15={}) accepted={}/{} observed={} final_ema_q8={} final_k={}",
                emitted_count,
                total_bursts,
                burst_counts_by_tier[0],
                burst_counts_by_tier[1],
                burst_counts_by_tier[2],
                burst_counts_by_tier[3],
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
        select_effective_draft_k, MATROID_PROPHET_TAU_TABLE_PERMILLE,
    };

    #[test]
    fn test_resolve_pinned_draft_k() {
        assert_eq!(resolve_pinned_draft_k(None), None);
        assert_eq!(resolve_pinned_draft_k(Some(4)), Some(3));
        assert_eq!(resolve_pinned_draft_k(Some(8)), Some(7));
        assert_eq!(resolve_pinned_draft_k(Some(16)), Some(15));
        assert_eq!(resolve_pinned_draft_k(Some(1)), None);
        assert_eq!(resolve_pinned_draft_k(Some(32)), None);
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
        // Explicit LSI4_NEXTGEN_PIN_VERIFY_N overrides the dynamic ladder.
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
