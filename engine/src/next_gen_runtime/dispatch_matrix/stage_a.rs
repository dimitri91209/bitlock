// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Stage-A activation pre-slicing, deduplication cache, and `MatrixDispatchScratch`
//! (`engine/src/next_gen_runtime/dispatch_matrix/stage_a.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix` (re-exported flat) and sibling dispatch modules.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, splitk_planner, subtractive_seven_octave, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::loader::{VkBuffer, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT};
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1, ACT_LAYOUT_MODE_MOE_PER_TOKEN,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT,
    PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS, PC_FLAG_HAS_COL_SHIFT, PC_FLAG_STAGE_A_KARATSUBA,
    SUBTRACTIVE_ACT_META_GROUP_STRIDE_U32, SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS,
    SUBTRACTIVE_STAGE_A_META_SLOT_MIN_BYTES,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::subtractive_seven_octave::{
    record_subtractive_seven_octave_stage_a, record_subtractive_seven_octave_stage_a_slice_pass,
    subtractive_btile_slots_for_mode,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::collections::HashMap;

/// Crossover batch size where `3`-pass `SINT8` Karatsuba (`N >= 178`) overtakes `4`-pass `BFP16`.
pub const BF16_KARATSUBA_CROSSOVER_N: u32 = 178;

/// Maximum `Stage A` `sliced_activations` stride per `(tok, blk64)` block:
/// - `Karatsuba` mode (`PC_FLAG_STAGE_A_KARATSUBA == 1`, `N >= 178`): `196 u32 = 784 B` (`A0/A1/A2` + `x_raw16` + `col_shift`).
/// - Compact `8`-octave `B0 + B1` split mode (`PC_FLAG_STAGE_A_KARATSUBA == 0`, default `N < 178`):
///   hot `B0` slab `36 u32 = 144 B` at word `0`, rare `B1` slab `32 u32 = 128 B` at `act_b1_or_rem_u32 = n * num_blk64 * 36`,
///   and `x_raw16 + col_shift` `48 u32 = 192 B` at `act_xt_u32 = n * num_blk64 * 68` (total `116 u32 = 464 B <= 784 B`).
pub const STAGE_A_BLK_STRIDE_WORDS: u32 = 196;
pub const STAGE_A_BLK_STRIDE_BYTES: usize = (STAGE_A_BLK_STRIDE_WORDS as usize) * 4;
pub const STAGE_A_B0_STRIDE_WORDS: u32 = 36;
pub const STAGE_A_B1_STRIDE_WORDS: u32 = 32;
pub const STAGE_A_XT_RAW_STRIDE_WORDS: u32 = 48;
pub const STAGE_A_TRANSPOSED_XT_STRIDE_WORDS: u32 = 64;
/// Total Stage-A stride per `(tok, blk64)` block including global transposed `x_T` (`260 u32 = 1,040 B`).
pub const STAGE_A_KARATSUBA_TOTAL_STRIDE_BYTES: usize =
    ((STAGE_A_BLK_STRIDE_WORDS + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS) as usize) * 4;

/// Pre-packed `16 x 16` `CoopMat` `B`-tile stride per `blk64` for `Stage A` `DUAL_COLPACK` / `TRIPLE_COLPACK` (`768 u32 = 3,072 B`).
pub const STAGE_A_COLPACK_BTILE_STRIDE_WORDS: u32 = 768;
pub const STAGE_A_COLPACK_BTILE_STRIDE_BYTES: usize =
    (STAGE_A_COLPACK_BTILE_STRIDE_WORDS as usize) * 4;

/// Cache key for Stage-A activation pre-slicing deduplication within a single layer/graph.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct StageACacheKey {
    pub input_buf: VkBuffer,
    pub input_offset: u64,
    pub shift_buf: VkBuffer,
    pub n: u32,
    pub k: u32,
    pub with_funnel_norms: bool,
    pub is_karatsuba: bool,
    pub is_subtractive_seven_octave: bool,
    pub act_layout_mode: u32,
    pub group_k_blocks: u32,
    pub is_moe_3d: bool,
    pub act_dtype: NextGenDtype,
}

/// Clamp an optional `BITLOCK_NEXTGEN_GROUP_K_BLOCKS` override against `header_group_k_blocks`
/// (decoded automatically from `Buffer1Header.flags` bits `9..=11`) and `num_blk64`, guaranteeing
/// the returned value is a power-of-two divisor of `header_group_k_blocks` so per-`G`-group
/// shared `row_anchor_exp` invariance is never broken.
#[inline]
pub(super) fn resolve_effective_group_k_blocks_with_override(
    header_group_k_blocks: u32,
    num_blk64: u32,
    override_group_k: Option<u32>,
) -> u32 {
    let valid_header_group_k = if header_group_k_blocks.is_power_of_two() && header_group_k_blocks <= 64 {
        header_group_k_blocks
    } else {
        1
    };
    let clamped_header_group_k = valid_header_group_k.min(num_blk64.max(1)).max(1);
    let Some(requested_override) = override_group_k else {
        return clamped_header_group_k;
    };
    if !requested_override.is_power_of_two() || requested_override == 0 || requested_override > 64 {
        return clamped_header_group_k;
    }
    let mut candidate_group_k = requested_override.min(valid_header_group_k).min(num_blk64.max(1)).max(1);
    while candidate_group_k > 1 && (valid_header_group_k % candidate_group_k) != 0 {
        candidate_group_k >>= 1;
    }
    candidate_group_k.max(1)
}

/// Resolve runtime `group_k_blocks` automatically from `Buffer1Header.flags` (zero env vars
/// required), optionally clamped by `BITLOCK_NEXTGEN_GROUP_K_BLOCKS` when explicitly set.
#[inline]
pub(crate) fn resolve_effective_group_k_blocks(header_group_k_blocks: u32, num_blk64: u32) -> u32 {
    let override_group_k = std::env::var("BITLOCK_NEXTGEN_GROUP_K_BLOCKS")
        .ok()
        .and_then(|raw_value| raw_value.parse::<u32>().ok());
    resolve_effective_group_k_blocks_with_override(header_group_k_blocks, num_blk64, override_group_k)
}

/// Optional stage filter for cold-VRAM Verify profiling (`BITLOCK_NEXTGEN_PROFILE_STAGES=1`).
/// Defaults to `All` (`0` runtime overhead when profiling is disabled).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum VerifyStageFilter {
    #[default]
    All,
    StageAOnly,
    Pass1GemmOnly,
    Pass1APrimaryOnly,
    Pass1BDeepOnly,
    Pass2EpilogueOnly,
}

/// Number of concurrent cold-Kulisch ping-pong lanes in `MatrixDispatchScratch::kulisch_cold_buf`.
/// Sized to match the maximum concurrent sibling fan-out (`S_max = 4` across all runtime dispatchers).
pub const KULISCH_COLD_LANES: usize = 4;

/// Scoped lease for one cold-Kulisch indirect worklist lane (`0..KULISCH_COLD_LANES`).
///
/// Used by: all exact/verify/MoE/passthrough matrix dispatchers recording zero-D2H cold Kulisch failover.
#[derive(Clone, Copy, Debug)]
pub struct KulischLaneLease {
    /// Lane index (`0..KULISCH_COLD_LANES`).
    pub lane_index: usize,
    /// Ping-pong slot index (`0` or `1`) inside this lane.
    pub slot_index: usize,
    /// Producer SSBO slice covering `[lane_base .. lane_base + kulisch_lane_stride_bytes)`.
    pub producer_binding: BufferBinding,
    /// Cold consumer SSBO slice covering `[lane_base + 512 .. lane_base + kulisch_lane_stride_bytes)`.
    pub worklist_binding: BufferBinding,
    /// Raw `VkBuffer` handle of `kulisch_cold_buf` for `vkCmdDispatchIndirect`.
    pub indirect_buffer: VkBuffer,
    /// Byte offset of this lane's active `VkDispatchIndirectCommand` (`lane_base + slot_index * 256`).
    pub indirect_offset: u64,
}

impl KulischLaneLease {
    /// Returns `slot_flag_bit` when `slot_index == 1`, or `0` when `slot_index == 0`.
    #[inline]
    pub const fn slot_flag(&self, slot_flag_bit: u32) -> u32 {
        if self.slot_index == 1 {
            slot_flag_bit
        } else {
            0
        }
    }
}

/// Record a batch of `1..=KULISCH_COLD_LANES` concurrent cold-Kulisch indirect dispatches
/// bracketed by a single `compute_to_indirect_barrier()` before and an optional
/// `compute_and_indirect_read_to_compute_barrier()` after.
///
/// No-op when `pending_items` is empty (`0` barriers emitted).
pub fn record_batched_kulisch_indirects<T, F>(
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[T],
    emit_trailing_barrier: bool,
    mut record_one: F,
) -> Result<(), String>
where
    F: FnMut(&mut NextGenCommandRecorder<'_>, &T) -> Result<(), String>,
{
    if pending_items.is_empty() {
        return Ok(());
    }
    rec.compute_to_indirect_barrier();
    for item in pending_items {
        record_one(rec, item)?;
    }
    if emit_trailing_barrier {
        rec.compute_and_indirect_read_to_compute_barrier();
    }
    Ok(())
}

/// Pre-allocated scratch buffers used by Stage A, `Split-K`, and `ExactFunnel` within a dispatch.
pub struct MatrixDispatchScratch {
    pub sliced_act_buf: VulkanDeviceBuffer,
    pub act_subblock_norms_buf: VulkanDeviceBuffer,
    pub splitk_partials_buf: VulkanDeviceBuffer,
    /// Static `256 KiB` scratch buffer for `moe_bf16_group_routes_core13.comp` (`N > 1` batched 3D MoE `CoopMat`).
    pub moe_grouped_routes_buf: VulkanDeviceBuffer,
    /// Pre-initialized `8 x subtractive_meta_slot_bytes` Stage-A `act_meta_buf` + self-resetting
    /// `VkDispatchIndirectCommand` slots (`[groupCountX = 0, groupCountY = 1, groupCountZ = 1, done_wgs = 0]`
    /// at `[0..3]`, deep active token-tile count at `[4]`, `14 x 16 B` indirect command slots at
    /// bytes `32..255`, and per-group activation metadata at bytes `256..`).
    pub subtractive_nonfinite_indirect_buf: VulkanDeviceBuffer,
    /// `256 B`-aligned byte stride of each Stage-A `act_meta_buf` / non-finite indirect slot.
    pub subtractive_meta_slot_bytes: usize,
    /// GPU-resident `KULISCH_COLD_LANES`-lane ping-pong `VkDispatchIndirectCommand` (`0..511 B` per lane)
    /// + dirty Kulisch worklist (`512..` per lane) for zero-D2H exact `640`-bit LDS failover.
    pub kulisch_cold_buf: VulkanDeviceBuffer,
    /// Aligned byte stride of each cold-Kulisch lane (`>= max(minStorageBufferOffsetAlignment, 256)`).
    pub kulisch_lane_stride_bytes: usize,
    /// Active ping-pong slot index (`0` or `1`) per lane inside `kulisch_cold_buf`.
    pub kulisch_cold_slots: [usize; KULISCH_COLD_LANES],
    /// Per-layer deduplication cache mapping `(input, shift, N, K)` -> `act_b1_or_rem_u32` / `act_xt_u32`.
    pub stage_a_done: HashMap<StageACacheKey, (u32, u32)>,
    /// Optional stage filter used exclusively by `BITLOCK_NEXTGEN_PROFILE_STAGES=1`.
    pub verify_stage_filter: VerifyStageFilter,
}

impl MatrixDispatchScratch {
    /// Allocate static scratch buffers sized for `(max_n, max_k, max_m)` at model load time
    /// (`0` per-token allocations, `Core Rule 1`).
    pub fn allocate(
        ctx: &NextGenVulkanContext,
        max_n: u32,
        max_k: u32,
        max_m: u32,
    ) -> Result<Self, String> {
        let num_blk64 = max_k.div_ceil(64) as usize;
        // Exact Stage-A buffer size: per-group 1,040 B (260 u32 = 196 Karatsuba + 64 global x_T)
        // per (token, blk64) plus pre-packed 16x16 CoopMat B-tiles sized via
        // `subtractive_btile_slots_for_mode`, scaled by `3` (plus `16 KiB` alignment slack) so up
        // to `3` concurrent distinct-`column_shift` `{Q, K, V}` sibling groups always fit even
        // when `max_k == K_qkv` (e.g., `OLMoE-1B-7B` where `max_k = 2048 == K_qkv`).
        let max_dual_token_tiles = max_n.div_ceil(8).max(1) as usize;
        let max_single_token_tiles = max_n.div_ceil(16).max(1) as usize;
        let max_btile_multiplier = subtractive_btile_slots_for_mode(
            ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1,
            max_dual_token_tiles,
            max_single_token_tiles,
        )
        .max(subtractive_btile_slots_for_mode(
            ACT_LAYOUT_MODE_STANDARD_A0_A1,
            max_dual_token_tiles,
            max_single_token_tiles,
        ));
        let single_group_sliced_bytes = (max_n as usize)
            .saturating_mul(num_blk64)
            .saturating_mul(STAGE_A_KARATSUBA_TOTAL_STRIDE_BYTES)
            .saturating_add(
                max_btile_multiplier
                    .saturating_mul(num_blk64)
                    .saturating_mul(STAGE_A_COLPACK_BTILE_STRIDE_BYTES),
            );
        let sliced_bytes = single_group_sliced_bytes
            .saturating_mul(3)
            .saturating_add(16384)
            .max(4096);
        // 20 B (5 x u32) per token for ExactFunnel activation sub-block norms.
        let norms_bytes = (max_n as usize).saturating_mul(32).max(1024);
        // Static Split-K scratch: up to 16 MiB for trunk multi-slice Split-K, expanded up to 128 MiB
        // (`>= 96 MiB`) so `max_m = 151,936` at `N = 16` with `2` slices (`1` primary + `1` deep = 74.2 MiB)
        // runs in a single unsplit pass (`256`-row chunking handles extreme batches exceeding `128 MiB`).
        let one_slice_verify_bytes = (max_m as usize)
            .saturating_mul(max_n.max(1) as usize)
            .saturating_mul(16)
            .div_ceil(256)
            .saturating_mul(256);
        let two_slice_verify_bytes = one_slice_verify_bytes.saturating_mul(2);
        let trunk_splitk_cap = (16usize)
            .saturating_mul(max_m as usize)
            .saturating_mul(8)
            .saturating_mul(16)
            .min(16 * 1024 * 1024);
        let splitk_bytes = trunk_splitk_cap
            .max(two_slice_verify_bytes.min(128 * 1024 * 1024))
            .max(4096);

        let subtractive_meta_slot_bytes = ((256usize.saturating_add(
            max_dual_token_tiles
                .saturating_mul(num_blk64)
                .saturating_mul((SUBTRACTIVE_ACT_META_GROUP_STRIDE_U32 as usize) * 4),
        ))
        .max(SUBTRACTIVE_STAGE_A_META_SLOT_MIN_BYTES)
            + 255)
            & !255;
        let indirect_bytes = SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS * subtractive_meta_slot_bytes;
        let subtractive_nonfinite_indirect_buf = ctx.allocator.alloc_device_buffer_with_usage(
            indirect_bytes,
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        )?;
        let mut init_indirect_words = vec![0u32; indirect_bytes / 4];
        for slot in 0..SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS {
            let base = slot * (subtractive_meta_slot_bytes / 4);
            init_indirect_words[base] = 0;
            init_indirect_words[base + 1] = 1;
            init_indirect_words[base + 2] = 1;
            init_indirect_words[base + 3] = 0;
        }
        ctx.upload_into_device(
            &subtractive_nonfinite_indirect_buf,
            0,
            bytemuck::cast_slice(&init_indirect_words),
        )?;

        let lane_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);
        let kulisch_worklist_bytes = (max_m.max(1) as usize)
            .saturating_mul(max_n.max(1) as usize)
            .saturating_mul(16)
            .clamp(4096, 4 * 1024 * 1024);
        let kulisch_lane_stride_bytes =
            (512usize.saturating_add(kulisch_worklist_bytes) + lane_align - 1) & !(lane_align - 1);
        let kulisch_cold_bytes = KULISCH_COLD_LANES.saturating_mul(kulisch_lane_stride_bytes);
        let kulisch_cold_buf = ctx.allocator.alloc_device_buffer_with_usage(
            kulisch_cold_bytes,
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        )?;
        let mut init_kulisch_words = vec![0u32; 128];
        // Slot 0 at byte 0, slot 1 at byte 256: {groupCountX = 0, groupCountY = 1, groupCountZ = 1}.
        init_kulisch_words[1] = 1;
        init_kulisch_words[2] = 1;
        init_kulisch_words[65] = 1;
        init_kulisch_words[66] = 1;
        for lane_index in 0..KULISCH_COLD_LANES {
            ctx.upload_into_device(
                &kulisch_cold_buf,
                (lane_index * kulisch_lane_stride_bytes) as u64,
                bytemuck::cast_slice(&init_kulisch_words),
            )?;
        }

        Ok(Self {
            sliced_act_buf: ctx.allocator.alloc_device_buffer(sliced_bytes)?,
            act_subblock_norms_buf: ctx.allocator.alloc_device_buffer(norms_bytes)?,
            splitk_partials_buf: ctx.allocator.alloc_device_buffer(splitk_bytes)?,
            moe_grouped_routes_buf: ctx.allocator.alloc_device_buffer(256 * 1024)?,
            subtractive_nonfinite_indirect_buf,
            subtractive_meta_slot_bytes,
            kulisch_cold_buf,
            kulisch_lane_stride_bytes,
            kulisch_cold_slots: [0; KULISCH_COLD_LANES],
            stage_a_done: HashMap::new(),
            verify_stage_filter: VerifyStageFilter::All,
        })
    }

    /// Lease one ping-pong cold-Kulisch lane (`0..KULISCH_COLD_LANES`), flipping its slot state
    /// (`0 <-> 1`) and returning the producer/worklist SSBO slices and indirect dispatch address.
    #[inline]
    pub fn lease_kulisch_lane(&mut self, lane_index: usize) -> KulischLaneLease {
        debug_assert!(lane_index < KULISCH_COLD_LANES);
        let slot_index = self.kulisch_cold_slots[lane_index] & 1;
        self.kulisch_cold_slots[lane_index] ^= 1;
        let lane_base = (lane_index * self.kulisch_lane_stride_bytes) as u64;
        let producer_binding = BufferBinding::slice(
            &self.kulisch_cold_buf,
            lane_base,
            self.kulisch_lane_stride_bytes as u64,
        );
        let worklist_binding = BufferBinding::slice(
            &self.kulisch_cold_buf,
            lane_base + 512,
            (self.kulisch_lane_stride_bytes - 512) as u64,
        );
        let indirect_offset = lane_base + (slot_index as u64) * 256;
        KulischLaneLease {
            lane_index,
            slot_index,
            producer_binding,
            worklist_binding,
            indirect_buffer: self.kulisch_cold_buf.raw_buffer(),
            indirect_offset,
        }
    }

    /// Reset all `KULISCH_COLD_LANES` ping-pong slot indices to `0` and clear `groupCountX` of
    /// slot `0` on the GPU (`4 x 4 B` `vkCmdFillBuffer`, preserving `groupCountY = 1, groupCountZ = 1`).
    ///
    /// Must be called at the start of every reusable `RecordedCommandGraph` and top-level command
    /// buffer so baked `PC_FLAG_KULISCH_SLOT_1` replay never collides with a dirty slot `0`.
    /// When `emit_barrier == false`, the caller must emit `transfer_to_compute_barrier()` before
    /// any compute shader reads or writes `kulisch_cold_buf`.
    #[inline]
    pub fn reset_kulisch_lanes_for_graph(
        &mut self,
        rec: &mut NextGenCommandRecorder<'_>,
        emit_barrier: bool,
    ) {
        self.kulisch_cold_slots = [0; KULISCH_COLD_LANES];
        let raw_buf = self.kulisch_cold_buf.raw_buffer();
        for lane_index in 0..KULISCH_COLD_LANES {
            rec.fill_buffer_u32(
                raw_buf,
                (lane_index * self.kulisch_lane_stride_bytes) as u64,
                4,
                0,
            );
        }
        if emit_barrier {
            rec.transfer_to_compute_barrier();
        }
    }

    #[inline]
    pub fn clear_stage_a_cache(&mut self) {
        self.stage_a_done.clear();
    }

    #[inline]
    pub(crate) fn nonfinite_indirect_slot_offset(&self, slot_idx: usize) -> u64 {
        debug_assert!(slot_idx < SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS);
        (slot_idx * self.subtractive_meta_slot_bytes) as u64
    }

    #[inline]
    pub(crate) fn nonfinite_indirect_slot_binding(&self, slot_idx: usize) -> BufferBinding {
        BufferBinding::slice(
            &self.subtractive_nonfinite_indirect_buf,
            self.nonfinite_indirect_slot_offset(slot_idx),
            self.subtractive_meta_slot_bytes as u64,
        )
    }
}

/// Record Stage-A `BF16` activation pre-slicing (`stage_a_bf16_funnel_activation_preslice_core13.comp`, `Layout A`),
/// deduplicating automatically when the identical `(input, shift, N, K, is_karatsuba)` was already pre-sliced.
/// When `with_funnel_norms == true`, sets `PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS` so `stage_a_bf16_funnel_activation_preslice_core13.comp`
/// writes `binding 3` (`act_subblock_norms`) directly in the same single dispatch (`D-18`, `0` extra launch!).
#[allow(clippy::too_many_arguments)]
pub fn record_stage_a_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
) -> Result<(u32, u32), String> {
    record_stage_a_bf16_with_group_k(
        ctx,
        rec,
        scratch,
        input_bf16,
        column_shift,
        n,
        k,
        with_funnel_norms,
        is_karatsuba,
        1,
    )
}

/// Record Stage-A `BF16` activation pre-slicing (`stage_a_bf16_funnel_activation_preslice_core13.comp`, `Layout A`) with
/// optional super-block `group_k_blocks` (`G in {1, 2, 4, 8, 16, 64}`) passed in `pc.group_k_blocks`
/// (`grid_x = num_blk64.div_ceil(effective_group_k)`).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_stage_a_bf16_with_group_k(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    group_k_blocks: u32,
) -> Result<(u32, u32), String> {
    record_stage_a_bf16_with_options(
        ctx,
        rec,
        scratch,
        input_bf16,
        column_shift,
        n,
        k,
        with_funnel_norms,
        is_karatsuba,
        false,
        ACT_LAYOUT_MODE_STANDARD_A0_A1,
        group_k_blocks,
    )
}

/// Record Stage-A `BF16` activation pre-slicing with explicit `SubtractiveSevenOctave`
/// and column-packing layout mode (`0 = standard A0+A1`,
/// `1 = Dual-Window A0|A1 cols 0..7|8..15`).
#[allow(clippy::too_many_arguments)]
pub(super) fn record_stage_a_bf16_with_options(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    is_subtractive_seven_octave: bool,
    act_layout_mode: u32,
    group_k_blocks: u32,
) -> Result<(u32, u32), String> {
    record_stage_a_bf16_with_options_and_barrier(
        ctx,
        rec,
        scratch,
        input_bf16,
        column_shift,
        n,
        k,
        with_funnel_norms,
        is_karatsuba,
        is_subtractive_seven_octave,
        act_layout_mode,
        group_k_blocks,
        true,
        NextGenDtype::Bf16,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn record_stage_a_bf16_with_options_and_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    is_subtractive_seven_octave: bool,
    act_layout_mode: u32,
    group_k_blocks: u32,
    emit_barrier: bool,
    act_dtype: NextGenDtype,
) -> Result<(u32, u32), String> {
    let num_blk64 = k.div_ceil(64).max(1);
    let effective_group_k = if is_karatsuba && !is_subtractive_seven_octave {
        1
    } else {
        group_k_blocks.min(num_blk64).max(1)
    };
    let shift_handle = column_shift.map_or(ctx.dummy_ssbo.raw_buffer(), |b| b.buffer);
    let key = StageACacheKey {
        input_buf: input_bf16.buffer,
        input_offset: input_bf16.offset,
        shift_buf: shift_handle,
        n,
        k,
        with_funnel_norms,
        is_karatsuba,
        is_subtractive_seven_octave,
        act_layout_mode,
        group_k_blocks: effective_group_k,
        is_moe_3d: false,
        act_dtype,
    };
    if let Some(&offsets) = scratch.stage_a_done.get(&key) {
        return Ok(offsets);
    }

    if is_subtractive_seven_octave {
        debug_assert!(!with_funnel_norms && is_karatsuba);
        return record_subtractive_seven_octave_stage_a(
            ctx,
            rec,
            scratch,
            key,
            input_bf16,
            column_shift,
            n,
            k,
            num_blk64,
            effective_group_k,
            act_layout_mode,
            false,
            act_dtype,
        );
    }

    dispatch_legacy_act_preslice_bf16(
        ctx,
        rec,
        scratch,
        key,
        input_bf16,
        column_shift,
        n,
        k,
        num_blk64,
        effective_group_k,
        with_funnel_norms,
        is_karatsuba,
        act_layout_mode,
        emit_barrier,
        act_dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn dispatch_legacy_act_preslice_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    key: StageACacheKey,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    num_blk64: u32,
    effective_group_k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    act_layout_mode: u32,
    emit_barrier: bool,
    act_dtype: NextGenDtype,
) -> Result<(u32, u32), String> {
    let stage_a_shader = if act_dtype == NextGenDtype::Fp16 {
        "stage_a_fp16_activation_preslice_draft_core13"
    } else {
        "stage_a_bf16_funnel_activation_preslice_core13"
    };
    let pipe = ctx.load_pipeline(stage_a_shader, NextGenLayoutKind::LayoutA, Some(64))?;

    let mut pc = MatrixPushConstants::default();
    pc.n = n;
    pc.k = k;
    pc.num_blk64 = num_blk64;
    pc.out_row_stride_u32 = k.div_ceil(2);
    pc.group_k_blocks = effective_group_k;
    pc.flags = (act_dtype.as_u32() << 4)
        | if column_shift.is_some() {
            PC_FLAG_HAS_COL_SHIFT
        } else {
            0
        }
        | if with_funnel_norms {
            PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS
        } else {
            0
        }
        | if is_karatsuba {
            PC_FLAG_STAGE_A_KARATSUBA
        } else {
            0
        }
        | ((act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
    if is_karatsuba {
        pc.act_b1_or_rem_u32 = STAGE_A_BLK_STRIDE_WORDS;
        pc.act_xt_u32 = 148;
    } else {
        let total_blks = n.saturating_mul(num_blk64);
        pc.act_b1_or_rem_u32 = total_blks.saturating_mul(STAGE_A_B0_STRIDE_WORDS);
        pc.act_xt_u32 =
            total_blks.saturating_mul(STAGE_A_B0_STRIDE_WORDS + STAGE_A_B1_STRIDE_WORDS);
    }
    if matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
            | VerifyStageFilter::Pass1BDeepOnly
            | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        let offsets = (pc.act_b1_or_rem_u32, pc.act_xt_u32);
        scratch.stage_a_done.insert(key, offsets);
        return Ok(offsets);
    }

    let bindings = [
        input_bf16,
        column_shift.unwrap_or_else(|| ctx.dummy_binding()),
        BufferBinding::whole(&scratch.sliced_act_buf),
        if with_funnel_norms {
            BufferBinding::whole(&scratch.act_subblock_norms_buf)
        } else {
            ctx.dummy_binding()
        },
    ];

    rec.dispatch(
        &pipe,
        &bindings,
        &pc,
        num_blk64.div_ceil(effective_group_k),
        n,
        1,
    )?;
    if emit_barrier {
        rec.compute_barrier();
    }

    let offsets = (pc.act_b1_or_rem_u32, pc.act_xt_u32);
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(offsets)
}

/// Pre-launch `3D` MoE `Stage A` (`stage_a_bf16_funnel_activation_preslice_core13` in Draft or `stage_a_bf16_activation_preslice_subtractive_seven_octave_core13`
/// `MOE_PER_TOKEN` in Verify) WITHOUT a trailing `compute_barrier()` so it runs concurrently with
/// `moe_topk_router_f32` (whose trailing `compute_barrier()` synchronizes both). Subsequent
/// `record_moe_3d_bf16[_pair]_mode` calls hit `scratch.stage_a_done` with `0` extra barrier.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_stage_a_prefetch_no_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    n_input_tokens: u32,
    is_mode_a_draft: bool,
) -> Result<(), String> {
    if n_input_tokens == 0 {
        return Ok(());
    }
    let is_fp16_sub = weight_slab.format_id == FormatId::Fp16SubtractiveFourOctave
        || weight_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_fp16_subtractive_four_octave());
    let is_subtractive = is_fp16_sub
        || weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || weight_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    if !is_subtractive {
        return Ok(());
    }
    let Some(b1) = weight_slab.buf1_header.as_ref() else {
        return Ok(());
    };
    let eff_act_dtype = if is_fp16_sub {
        NextGenDtype::Fp16
    } else {
        NextGenDtype::Bf16
    };
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);
    if is_mode_a_draft {
        if !is_fp16_sub {
            let _ = crate::next_gen_runtime::subtractive_seven_octave::draft_dispatch::record_bf16_draft_stage_a_cached(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n_input_tokens,
                b1.orig_k,
                false,
            )?;
            return Ok(());
        }
        let _ = record_stage_a_bf16_with_options_and_barrier(
            ctx,
            rec,
            scratch,
            input_bf16,
            shift_binding,
            n_input_tokens,
            b1.orig_k,
            false,
            false,
            false,
            ACT_LAYOUT_MODE_STANDARD_A0_A1,
            1,
            false,
            eff_act_dtype,
        )?;
        return Ok(());
    }
    let num_blk64 = b1.orig_k.div_ceil(64).max(1);
    let req_bytes = (n_input_tokens as usize)
        .saturating_mul(num_blk64 as usize)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS as usize)
        .saturating_mul(4);
    if req_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "FormatId::Bf16SubtractiveSevenOctave 3D MoE Stage A requires {} bytes for N_in={} K={}, exceeding sliced_act_buf capacity {} bytes",
            req_bytes, n_input_tokens, b1.orig_k, scratch.sliced_act_buf.byte_len
        ));
    }
    let effective_group_k = resolve_effective_group_k_blocks(b1.group_k_blocks(), num_blk64);
    let shift_handle = shift_binding.map_or(ctx.dummy_ssbo.raw_buffer(), |b| b.buffer);
    let key = StageACacheKey {
        input_buf: input_bf16.buffer,
        input_offset: input_bf16.offset,
        shift_buf: shift_handle,
        n: n_input_tokens,
        k: b1.orig_k,
        with_funnel_norms: false,
        is_karatsuba: true,
        is_subtractive_seven_octave: true,
        act_layout_mode: ACT_LAYOUT_MODE_MOE_PER_TOKEN,
        group_k_blocks: effective_group_k,
        is_moe_3d: true,
        act_dtype: eff_act_dtype,
    };
    if scratch.stage_a_done.contains_key(&key) {
        return Ok(());
    }
    let base_words = n_input_tokens
        .saturating_mul(num_blk64)
        .saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
    let offsets = (base_words, base_words);
    if !matches!(
        scratch.verify_stage_filter,
        VerifyStageFilter::Pass1GemmOnly
            | VerifyStageFilter::Pass1APrimaryOnly
            | VerifyStageFilter::Pass1BDeepOnly
            | VerifyStageFilter::Pass2EpilogueOnly
    ) {
        record_subtractive_seven_octave_stage_a_slice_pass(
            ctx,
            rec,
            input_bf16,
            shift_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            n_input_tokens,
            b1.orig_k,
            base_words,
            base_words,
            effective_group_k,
            ACT_LAYOUT_MODE_MOE_PER_TOKEN,
            true,
            eff_act_dtype,
        )?;
    }
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(())
}
