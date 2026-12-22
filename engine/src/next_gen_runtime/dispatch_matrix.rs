// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Stage A->D matrix, `Split-K`, and `3D` MoE compute dispatcher
//! (`engine/src/next_gen_runtime/dispatch_matrix.rs`).
//!
//! Implements:
//! - Stage-A activation pre-slicing deduplicated by `(input_vk_buffer, shift_vk_buffer, n, k)`
//!   so sibling projections (`{Q, K, V}`, `{Gate, Up}`, MoE experts) share ONE Stage-A launch.
//! - Mode-A Draft (`gemv_bf16_draft`, Buffer 1 only) & Mode-B Direct / Verify (`gemv_bf16_full`,
//!   `gemm_bf16_bfp16_coop` for `N < 178`, `gemm_bf16_karatsuba_coop` for `N >= 178`).
//! - Deterministic `N <= 4`, `R_WG = 16` 2-pass `Split-K` (`splitk_reduce_sticky_i64`).
//! - `3D [E, M, K]` MoE dispatch (`moe_route_and_pack`, `moe_gemm_3d_bf16`, `moe_combine_sticky_i32`).
//!
//! Used by: `crate::next_gen_runtime::{speculative_burst, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, splitk_planner, subtractive_seven_octave, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::loader::{
    VkBuffer, VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT, VK_WHOLE_SIZE,
};
use crate::next_gen_runtime::abi::{
    compute_umul_hi_recip, FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1,
    ACT_LAYOUT_MODE_MOE_PER_TOKEN, ACT_LAYOUT_MODE_STANDARD_A0_A1,
    ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2, NEXTGEN_STORAGE_FLAG_COOP_MAT,
    NEXTGEN_STORAGE_FLAG_INT_DOT, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_BITNEST_1R,
    PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS, PC_FLAG_HAS_BIAS, PC_FLAG_HAS_COL_SHIFT,
    PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_MOE_3D, PC_FLAG_IS_SPLIT_K_PASS1,
    PC_FLAG_STAGE_A_KARATSUBA, SUBTRACTIVE_ACT_META_GROUP_STRIDE_U32,
    SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS,
    SUBTRACTIVE_STAGE_A_META_SLOT_MIN_BYTES, WORD_OFFSET_ABSENT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::splitk_planner::{SplitKPlan, SPLITK_TILE_STREAM_R_WG};
use crate::next_gen_runtime::subtractive_seven_octave::{
    can_use_subtractive_seven_octave_moe_coop, is_subtractive_seven_octave_coop_eligible,
    is_subtractive_seven_octave_draft_eligible, is_subtractive_seven_octave_verify_eligible,
    plan_subtractive_seven_octave_split_k, plan_subtractive_seven_octave_tier_bc_split_k,
    record_subtractive_seven_octave_draft_gemv, record_subtractive_seven_octave_epilogue,
    record_subtractive_seven_octave_moe_3d, record_subtractive_seven_octave_moe_3d_draft,
    record_subtractive_seven_octave_moe_3d_draft_pair, record_subtractive_seven_octave_moe_3d_pair,
    record_subtractive_seven_octave_nonfinite_fixup, record_subtractive_seven_octave_stage_a,
    record_subtractive_seven_octave_stage_a_slice_pass,
    record_subtractive_seven_octave_verify_jobs, select_subtractive_verify_act_layout_mode,
    subtractive_btile_slots_for_mode, subtractive_coop_active_subgroups,
    subtractive_coop_rows_per_wg, subtractive_coop_wg_size,
    validate_subtractive_seven_octave_capabilities, SubtractiveVerifyJob,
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
    pub is_bitnest1r: bool,
    pub is_subtractive_seven_octave: bool,
    pub act_layout_mode: u32,
    pub group_k_blocks: u32,
    pub is_moe_3d: bool,
}

/// Clamp an optional `LSI4_NEXTGEN_GROUP_K_BLOCKS` override against `header_group_k_blocks`
/// (decoded automatically from `Buffer1Header.flags` bits `9..=11`) and `num_blk64`, guaranteeing
/// the returned value is a power-of-two divisor of `header_group_k_blocks` so per-`G`-group
/// shared `row_anchor_exp` invariance is never broken.
#[inline]
fn resolve_effective_group_k_blocks_with_override(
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
/// required), optionally clamped by `LSI4_NEXTGEN_GROUP_K_BLOCKS` when explicitly set.
#[inline]
pub(crate) fn resolve_effective_group_k_blocks(header_group_k_blocks: u32, num_blk64: u32) -> u32 {
    let override_group_k = std::env::var("LSI4_NEXTGEN_GROUP_K_BLOCKS")
        .ok()
        .and_then(|raw_value| raw_value.parse::<u32>().ok());
    resolve_effective_group_k_blocks_with_override(header_group_k_blocks, num_blk64, override_group_k)
}

/// Optional stage filter for cold-VRAM Verify profiling (`LSI4_NEXTGEN_PROFILE_STAGES=1`).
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

/// Pre-allocated scratch buffers used by Stage A, `Split-K`, and `ExactFunnel` within a dispatch.
pub struct MatrixDispatchScratch {
    pub sliced_act_buf: VulkanDeviceBuffer,
    pub act_subblock_norms_buf: VulkanDeviceBuffer,
    pub splitk_partials_buf: VulkanDeviceBuffer,
    /// Static `256 KiB` scratch buffer for `moe_group_routes_bf16.comp` (`N > 1` batched 3D MoE `CoopMat`).
    pub moe_grouped_routes_buf: VulkanDeviceBuffer,
    /// Pre-initialized `8 x subtractive_meta_slot_bytes` Stage-A `act_meta_buf` + self-resetting
    /// `VkDispatchIndirectCommand` slots (`[groupCountX = 0, groupCountY = 1, groupCountZ = 1, done_wgs = 0]`
    /// at `[0..3]`, deep active token-tile count at `[4]`, `14 x 16 B` indirect command slots at
    /// bytes `32..255`, and per-group activation metadata at bytes `256..`).
    pub subtractive_nonfinite_indirect_buf: VulkanDeviceBuffer,
    /// `256 B`-aligned byte stride of each Stage-A `act_meta_buf` / non-finite indirect slot.
    pub subtractive_meta_slot_bytes: usize,
    /// Per-layer deduplication cache mapping `(input, shift, N, K)` -> `act_b1_or_rem_u32` / `act_xt_u32`.
    pub stage_a_done: HashMap<StageACacheKey, (u32, u32)>,
    /// Optional stage filter used exclusively by `LSI4_NEXTGEN_PROFILE_STAGES=1`.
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

        Ok(Self {
            sliced_act_buf: ctx.allocator.alloc_device_buffer(sliced_bytes)?,
            act_subblock_norms_buf: ctx.allocator.alloc_device_buffer(norms_bytes)?,
            splitk_partials_buf: ctx.allocator.alloc_device_buffer(splitk_bytes)?,
            moe_grouped_routes_buf: ctx.allocator.alloc_device_buffer(256 * 1024)?,
            subtractive_nonfinite_indirect_buf,
            subtractive_meta_slot_bytes,
            stage_a_done: HashMap::new(),
            verify_stage_filter: VerifyStageFilter::All,
        })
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

/// Record Stage-A `BF16` activation pre-slicing (`act_preslice_bf16.comp`, `Layout A`),
/// deduplicating automatically when the identical `(input, shift, N, K, is_karatsuba)` was already pre-sliced.
/// When `with_funnel_norms == true`, sets `PC_FLAG_EMIT_ACT_SUBBLOCK_NORMS` so `act_preslice_bf16.comp`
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

/// Record Stage-A `BF16` activation pre-slicing (`act_preslice_bf16.comp`, `Layout A`) with
/// optional super-block `group_k_blocks` (`G in {1, 2, 4, 8, 16, 64}`) passed in `pc.reserved_pad`
/// (`grid_x = num_blk64.div_ceil(effective_group_k)`).
#[allow(clippy::too_many_arguments)]
fn record_stage_a_bf16_with_group_k(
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
        false,
        ACT_LAYOUT_MODE_STANDARD_A0_A1,
        group_k_blocks,
    )
}

/// Record Stage-A `BF16` activation pre-slicing with explicit `BitNest-1R` /
/// `SubtractiveSevenOctave` and column-packing layout mode (`0 = standard A0+A1`,
/// `1 = Dual-Window A0|A1 cols 0..7|8..15`).
#[allow(clippy::too_many_arguments)]
fn record_stage_a_bf16_with_options(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    is_bitnest1r: bool,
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
        is_bitnest1r,
        is_subtractive_seven_octave,
        act_layout_mode,
        group_k_blocks,
        true,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_stage_a_bf16_with_options_and_barrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    column_shift: Option<BufferBinding>,
    n: u32,
    k: u32,
    with_funnel_norms: bool,
    is_karatsuba: bool,
    is_bitnest1r: bool,
    is_subtractive_seven_octave: bool,
    act_layout_mode: u32,
    group_k_blocks: u32,
    emit_barrier: bool,
) -> Result<(u32, u32), String> {
    let num_blk64 = k.div_ceil(64).max(1);
    let effective_group_k = if is_karatsuba && !is_bitnest1r && !is_subtractive_seven_octave {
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
        is_bitnest1r,
        is_subtractive_seven_octave,
        act_layout_mode,
        group_k_blocks: effective_group_k,
        is_moe_3d: false,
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
        is_bitnest1r,
        act_layout_mode,
        emit_barrier,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_legacy_act_preslice_bf16(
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
    is_bitnest1r: bool,
    act_layout_mode: u32,
    emit_barrier: bool,
) -> Result<(u32, u32), String> {
    let pipe = ctx.load_pipeline("act_preslice_bf16", NextGenLayoutKind::LayoutA, Some(64))?;

    let mut pc = MatrixPushConstants::default();
    pc.n = n;
    pc.k = k;
    pc.num_blk64 = num_blk64;
    pc.out_row_stride_u32 = k.div_ceil(2);
    pc.reserved_pad = effective_group_k;
    pc.flags = (NextGenDtype::Bf16.as_u32() << 4)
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
        | if is_bitnest1r {
            PC_FLAG_BITNEST_1R
        } else {
            0
        }
        | ((act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT);
    if is_karatsuba {
        pc.act_b1_or_rem_u32 = if is_bitnest1r && act_layout_mode != ACT_LAYOUT_MODE_STANDARD_A0_A1
        {
            n.saturating_mul(num_blk64).saturating_mul(
                STAGE_A_BLK_STRIDE_WORDS + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS,
            )
        } else {
            STAGE_A_BLK_STRIDE_WORDS
        };
        pc.act_xt_u32 = if is_bitnest1r {
            n.saturating_mul(num_blk64)
                .saturating_mul(STAGE_A_BLK_STRIDE_WORDS)
        } else {
            148
        };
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

/// Pre-launch `3D` MoE `Stage A` (`act_preslice_bf16` in Draft or `act_preslice_subtractive_seven_octave`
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
    let is_subtractive = weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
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
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);
    if is_mode_a_draft {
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
            false,
            ACT_LAYOUT_MODE_STANDARD_A0_A1,
            1,
            false,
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
        is_bitnest1r: false,
        is_subtractive_seven_octave: true,
        act_layout_mode: ACT_LAYOUT_MODE_MOE_PER_TOKEN,
        group_k_blocks: effective_group_k,
        is_moe_3d: true,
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
        )?;
    }
    scratch.stage_a_done.clear();
    scratch.stage_a_done.insert(key, offsets);
    Ok(())
}

/// Record a `BF16` matrix multiply (`Y = X @ W^T + bias`) covering Passthrough, Mode-A Draft,
/// Mode-B Direct GEMV (`Split-K` when `N <= 4`), and `CoopMat` (`4`-pass BFP16 vs `3`-pass Karatsuba).
#[allow(clippy::too_many_arguments)]
pub fn record_linear_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    bias_bf16: Option<BufferBinding>,
    out_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_linear_bf16_impl(
        ctx,
        rec,
        scratch,
        weight,
        input_bf16,
        bias_bf16,
        out_bf16,
        n,
        is_mode_a_draft,
        out_dtype,
        false,
        true,
        true,
    )
}

#[inline]
pub(crate) fn ctx_has_coop_mat(ctx: &NextGenVulkanContext) -> bool {
    (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0
}

#[inline]
pub(crate) fn ctx_has_int_dot(ctx: &NextGenVulkanContext) -> bool {
    (ctx.base_spec.storage_flags & NEXTGEN_STORAGE_FLAG_INT_DOT) != 0
}

#[inline]
pub(crate) fn clamp_wg_override(ctx: &NextGenVulkanContext, requested_wg: u32) -> u32 {
    requested_wg.min(ctx.caps.max_compute_work_group_invocations.max(64))
}

#[inline]
fn bfp16_coop_wg(ctx: &NextGenVulkanContext, _n: u32) -> u32 {
    // Cooperative WG=256 `gemm_bf16_mode_a_swar_coop` / `gemm_bf16_bfp16_coop` covers ALL `N = 1..16`
    // in 16,384 B LDS with 0 per-blk64 accumulator spills and 32 waves/CU occupancy (`§4.2.3 L146`).
    clamp_wg_override(ctx, 256)
}

/// Return true when `weight` and `ctx` qualify for the `BitNest-1R` zero-shift direct-to-Karatsuba
/// Cooperative-Matrix Verify path (`gemm_bf16_mode_a_bitnest1r_coop` + `epilogue_mode_a_swar_cold_csr_rne`).
#[inline]
fn is_bitnest1r_coop_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
        && buf1.is_bitnest_1r()
        && ctx_has_coop_mat(ctx)
        && ctx_has_int_dot(ctx)
        && ctx.base_spec.subgroup_size == 32
        && ctx.base_spec.cm_m == 16
        && ctx.base_spec.cm_n == 16
        && ctx.base_spec.cm_k == 16
        && clamp_wg_override(ctx, 256) >= 64
}

/// Select `Stage A` / `Pass 1` column-packing layout mode for `BitNest-1R` Verify:
/// - `N <= 4`: Triple-Window Column-Packed `A0|A1|A2` (`cols 0..3 | 4..7 | 8..11`, `-67%` `v_wmma`).
/// - `5 <= N <= 8`: Dual-Window Column-Packed `A0|A1` (`cols 0..7 | 8..15`, `-50%` `v_wmma`).
/// - `N >= 9`: Standard `A0 + if (has_a1)` (`cols 0..15`).
#[inline]
const fn select_bitnest1r_act_layout_mode(token_count: u32) -> u32 {
    if token_count <= 4 {
        ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2
    } else if token_count <= 8 {
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    }
}

/// Select the single-purpose regime-split `BitNest-1R` Pass-1 Verify shader (`Core Rule 2` & Spec 04 §4.1).
#[inline]
const fn select_bitnest1r_verify_shader(act_layout_mode: u32) -> &'static str {
    match act_layout_mode {
        ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2 => "gemm_bitnest1r_colpacked_a0a1a2_verify_coop",
        ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1 => "gemm_bitnest1r_colpacked_a0a1_verify_coop",
        _ => "gemm_bitnest1r_n16_verify_coop",
    }
}

/// Return true when `weight` and `ctx` qualify for the two-pass Wave32 `16x16x16` Mode-A Format-1
/// SWAR Cooperative-Matrix path (`gemm_bf16_mode_a_swar_coop` + `epilogue_mode_a_swar_cold_csr_rne`).
#[inline]
fn is_mode_a_swar_coop_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
) -> bool {
    let Some(buf1) = weight.buf1_header.as_ref() else {
        return false;
    };
    weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_BUF2_HAS_TAIL_CSR) != 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
        && (buf1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
        && ctx.base_spec.subgroup_size == 32
        && ctx.base_spec.cm_m == 16
        && ctx.base_spec.cm_n == 16
        && ctx.base_spec.cm_k == 16
        && clamp_wg_override(ctx, 256) >= 64
}

/// Compute `(split_k_slices, tiles_per_slice, aligned_partials_bytes)` for `BitNest-1R` two-pass
/// Verify (`gemm_bitnest1r_*_verify_coop` + `epilogue_bitnest1r_cold_csr_rne`). Unlike legacy
/// Mode-A SWAR (which falls back to single-pass `gemm_bf16_bfp16_coop` when `base_workgroups >=
/// target_workgroups`), `BitNest-1R` ALWAYS runs its own two-pass pipeline, returning `S = 1`
/// (`tiles_per_slice = num_blk64`) whenever the grid already saturates the GPU (e.g. `lm_head`
/// `M = 151,936` -> `1,187` WGs) as long as `one_slice_aligned <= max_partials_bytes`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn plan_bitnest1r_coop_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    max_partials_bytes: usize,
) -> Option<(u32, u32, usize)> {
    if let Some(plan) = plan_mode_a_swar_coop_split_k(
        original_rows,
        original_cols,
        token_count,
        subgroups_per_workgroup,
        num_compute_units,
        concurrent_workgroups_x,
        group_k_blocks,
        max_partials_bytes,
    ) {
        return Some(plan);
    }
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let one_slice_aligned = (one_slice_bytes + 255) & !255;
    if one_slice_aligned > max_partials_bytes {
        return None;
    }
    let num_blk64 = original_cols.div_ceil(64).max(1);
    Some((1, num_blk64, one_slice_aligned))
}

/// Compute `(split_k_slices, tiles_per_slice, aligned_partials_bytes)` for two-pass
/// `gemm_bf16_mode_a_swar_coop` + `epilogue_mode_a_swar_cold_csr_rne`, saturating `1` full
/// wave (`<= 4 * num_compute_units` workgroups, e.g. `<= 256` WGs on a `64`-CU R9700, capped
/// at `SPLITK_MAX_SLICES = 16` per `ZERO_TO_ONE_SPEC.md` §6.4) without creating 2nd-wave CU
/// tails or trailing-slice load imbalance, strictly bounded by `max_partials_bytes`.
///
/// Returns `None` when `base_workgroups >= target_workgroups` (e.g. large prefill `N > 16`,
/// routing directly to single-pass `gemm_bf16_bfp16_coop`) or when partials exceed capacity.
#[inline]
pub(crate) fn plan_mode_a_swar_coop_split_k(
    original_rows: u32,
    original_cols: u32,
    token_count: u32,
    subgroups_per_workgroup: u32,
    num_compute_units: u32,
    concurrent_workgroups_x: u32,
    group_k_blocks: u32,
    max_partials_bytes: usize,
) -> Option<(u32, u32, usize)> {
    let one_slice_bytes = (token_count as usize)
        .saturating_mul(original_rows as usize)
        .saturating_mul(16)
        .max(256);
    let one_slice_aligned = (one_slice_bytes + 255) & !255;
    if one_slice_aligned > max_partials_bytes {
        return None;
    }
    let rows_per_workgroup = 16u32.saturating_mul(subgroups_per_workgroup.max(1));
    let workgroups_x = original_rows.div_ceil(rows_per_workgroup).max(1);
    let token_tiles = token_count.div_ceil(16).max(1);
    let num_blk64 = original_cols.div_ceil(64).max(1);
    let effective_group_k = group_k_blocks.min(num_blk64).max(1);
    let target_workgroups = num_compute_units.max(1).saturating_mul(4);
    let base_workgroups = concurrent_workgroups_x
        .max(workgroups_x)
        .saturating_mul(token_tiles)
        .max(1);
    if base_workgroups >= target_workgroups {
        return None;
    }
    // Floor division avoids 2nd-wave CU tails (e.g. Qwen3-8B {Q,K,V} base=48 -> S=4 single-wave
    // 192 WGs; {gate,up} base=192 -> S=1 single-wave 192 WGs halving Pass-2 partials traffic;
    // o_proj / down_proj base=32 -> S=8 exact 256 WGs).
    let max_single_wave_slices = (target_workgroups / base_workgroups).max(1);
    let max_slices_by_k = (num_blk64 / 4)
        .clamp(1, crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES);
    let max_slices_by_group = num_blk64.div_ceil(effective_group_k).max(1);
    let max_slices_by_cap = (max_partials_bytes / one_slice_bytes)
        .clamp(1, crate::next_gen_runtime::splitk_planner::SPLITK_MAX_SLICES as usize)
        as u32;
    let mut split_k_slices = max_single_wave_slices
        .min(max_slices_by_k)
        .min(max_slices_by_group)
        .min(max_slices_by_cap)
        .max(1);
    // Prefer an exact divisor of `num_blk64` when it maintains >= 75% CU fill so every slice
    // executes identical `tiles_per_slice` work (e.g. 5 -> 4 for K=4096 -> exact 16 tiles/slice).
    if split_k_slices > 1 && (num_blk64 % split_k_slices) != 0 {
        let min_fill_workgroups = target_workgroups.saturating_mul(3) / 4;
        let mut candidate_slices = split_k_slices - 1;
        while candidate_slices >= 2 {
            if (num_blk64 % candidate_slices) == 0
                && candidate_slices.saturating_mul(base_workgroups) >= min_fill_workgroups
            {
                split_k_slices = candidate_slices;
                break;
            }
            candidate_slices -= 1;
        }
    }
    loop {
        // Align `tiles_per_slice` to a multiple of `effective_group_k` so every Split-K slice
        // starts on a `group_k_blocks`-aligned boundary matching `act_preslice_bf16` 1:1.
        let aligned_tiles_per_slice = num_blk64
            .div_ceil(split_k_slices)
            .div_ceil(effective_group_k)
            .saturating_mul(effective_group_k);
        let actual_slices = num_blk64.div_ceil(aligned_tiles_per_slice).max(1);
        let total_bytes = (token_count as usize)
            .saturating_mul(original_rows as usize)
            .saturating_mul(actual_slices as usize)
            .saturating_mul(16)
            .max(256);
        let aligned_bytes = (total_bytes + 255) & !255;
        if aligned_bytes <= max_partials_bytes {
            return Some((actual_slices, aligned_tiles_per_slice, aligned_bytes));
        }
        if split_k_slices <= 1 {
            return None;
        }
        split_k_slices -= 1;
    }
}

/// Per-sibling Stage-A activation binding descriptor for concurrent Verify.
#[derive(Clone, Copy)]
struct SiblingActBinding {
    act_slice: BufferBinding,
    residual_band_offset: u32,
    transposed_act_offset: u32,
    group_k_blocks: u32,
    nonfinite_indirect_slot: usize,
}

/// Dispatch all `bfp16_coop` sibling projections concurrently using disjoint `256 B`-aligned
/// slices of `scratch.splitk_partials_buf` for 2-pass Mode-A SWAR siblings (`S > 1`), followed
/// by a single compute barrier and concurrent Pass-2 epilogue dispatches (`2` barriers total
/// instead of serializing `{gate, up}` or `{Q, K, V}` with `4–6` barriers).
#[allow(clippy::too_many_arguments)]
fn record_concurrent_bfp16_coop_siblings(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    input_bf16: BufferBinding,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    sibling_act_bindings: &[SiblingActBinding],
    token_count: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    for &(weight, _, _) in siblings {
        validate_subtractive_seven_octave_capabilities(ctx, weight, false)?;
    }
    let coop_workgroup_size = bfp16_coop_wg(ctx, token_count);
    let subgroups_per_workgroup = (coop_workgroup_size / 32).clamp(1, 8);
    let rows_per_workgroup = 16u32.saturating_mul(subgroups_per_workgroup);
    let subtractive_coop_wg = subtractive_coop_wg_size(ctx);
    let subtractive_subgroups_per_wg =
        subtractive_coop_active_subgroups(ctx, subtractive_coop_wg);
    let subtractive_rows_per_wg = subtractive_coop_rows_per_wg(ctx, subtractive_coop_wg);
    let num_compute_units = ctx.estimated_compute_units().max(1);
    let token_tiles = token_count.div_ceil(16).max(1);
    let concurrent_workgroups_x: u32 = siblings
        .iter()
        .filter_map(|&(weight, _, _)| {
            let header = weight.buf1_header.as_ref()?;
            let wg_rows = if is_subtractive_seven_octave_coop_eligible(ctx, weight) {
                subtractive_rows_per_wg
            } else if is_subtractive_seven_octave_verify_eligible(ctx, weight) {
                16
            } else if is_mode_a_swar_coop_eligible(ctx, weight)
                || is_bitnest1r_coop_eligible(ctx, weight)
            {
                rows_per_workgroup
            } else {
                16
            };
            Some(header.orig_m.div_ceil(wg_rows).max(1))
        })
        .fold(0u32, u32::saturating_add);

    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    let total_partials_cap = scratch.splitk_partials_buf.byte_len();
    let sib_min_bytes: Vec<usize> = siblings
        .iter()
        .map(|&(weight, _, _)| {
            let Some(header) = weight.buf1_header.as_ref() else {
                return 0usize;
            };
            let has_subtractive_deep = is_subtractive_seven_octave_coop_eligible(ctx, weight)
                && header.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let min_slices = 1usize + usize::from(has_subtractive_deep);
            let one_slice = (token_count as usize)
                .saturating_mul(header.orig_m as usize)
                .saturating_mul(16)
                .max(256);
            (one_slice.saturating_mul(min_slices) + 255) & !255
        })
        .collect();
    let sib_orig_m: Vec<usize> = siblings
        .iter()
        .map(|&(weight, _, _)| {
            weight
                .buf1_header
                .as_ref()
                .map_or(0usize, |h| h.orig_m as usize)
        })
        .collect();
    let mut partials_cursor = 0usize;
    let mut subtractive_jobs: Vec<SubtractiveVerifyJob<'_>> = Vec::new();
    let mut subtractive_nonfinite_jobs: Vec<(
        &LoadedNextGenWeight,
        BufferBinding,
        BufferBinding,
        SubtractiveSevenOctavePushConstants,
        usize,
    )> = Vec::new();
    let mut epilogue_jobs: Vec<(
        &LoadedNextGenWeight,
        BufferBinding,
        Option<BufferBinding>,
        BufferBinding,
        BufferBinding,
        MatrixPushConstants,
    )> = Vec::new();

    for (sibling_idx, &(weight, bias_binding, output_binding)) in siblings.iter().enumerate() {
        let buf1_header = weight.buf1_header.as_ref().unwrap();
        let SiblingActBinding {
            act_slice,
            residual_band_offset,
            transposed_act_offset,
            group_k_blocks,
            nonfinite_indirect_slot,
        } = sibling_act_bindings[sibling_idx];
        let mut push_constants = MatrixPushConstants::from_headers(
            buf1_header,
            weight.buf2_header.as_ref(),
            token_count,
            NextGenDtype::Bf16,
            out_dtype,
        );
        push_constants.act_b1_or_rem_u32 = residual_band_offset;
        push_constants.act_xt_u32 = transposed_act_offset;
        if bias_binding.is_some() {
            push_constants.flags |= PC_FLAG_HAS_BIAS;
            push_constants.bias_word_offset = 0;
        }
        let weight_buf2_binding = weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding());
        let remaining_partials = total_partials_cap.saturating_sub(partials_cursor);
        let reserved_tail_bytes: usize = sib_min_bytes[(sibling_idx + 1)..].iter().sum();
        let max_safe_for_sibling = remaining_partials.saturating_sub(reserved_tail_bytes);
        let tail_m: usize = sib_orig_m[sibling_idx..].iter().sum::<usize>().max(1);
        let fair_share = (((remaining_partials as u128)
            .saturating_mul(sib_orig_m[sibling_idx] as u128))
            / (tail_m as u128)) as usize;
        let sibling_partials_budget = fair_share
            .max(sib_min_bytes[sibling_idx])
            .min(max_safe_for_sibling)
            & !255;
        let use_subtractive_verify = is_subtractive_seven_octave_verify_eligible(ctx, weight);
        if use_subtractive_verify {
            let use_coop = is_subtractive_seven_octave_coop_eligible(ctx, weight);
            let act_layout_mode = select_subtractive_verify_act_layout_mode(ctx, weight, token_count);
            let has_deep_bands = use_coop
                && buf1_header.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let splitk_plan = if use_coop {
                plan_subtractive_seven_octave_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    subtractive_subgroups_per_wg,
                    num_compute_units,
                    concurrent_workgroups_x,
                    group_k_blocks,
                    has_deep_bands,
                    sibling_partials_budget,
                )
            } else {
                plan_subtractive_seven_octave_tier_bc_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    num_compute_units,
                    concurrent_workgroups_x,
                    group_k_blocks,
                    sibling_partials_budget,
                )
            };
            let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, aligned_bytes)) =
                splitk_plan
            else {
                return Err(format!(
                    "SubtractiveSevenOctave sibling Verify partials ({} rows x {} tokens) exceed splitk_partials_buf remaining capacity ({} bytes)",
                    buf1_header.orig_m, token_count, remaining_partials
                ));
            };
            let partials_slice = BufferBinding::slice(
                &scratch.splitk_partials_buf,
                partials_cursor as u64,
                aligned_bytes as u64,
            );
            partials_cursor += aligned_bytes;
            push_constants.split_k_slices = total_slices;
            push_constants.split_k_tiles_per_slice = tiles_per_slice;
            let mut sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                &push_constants,
                buf1_header,
                weight.buf2_header.as_ref(),
            );
            sub_pc.group_k_blocks = group_k_blocks;
            let wg_rows = if use_coop { subtractive_rows_per_wg } else { 16 };
            let grid_x = buf1_header.orig_m.div_ceil(wg_rows).max(1);
            subtractive_jobs.push(SubtractiveVerifyJob {
                weight,
                act_binding: act_slice,
                act_meta_binding: scratch.nonfinite_indirect_slot_binding(nonfinite_indirect_slot),
                partials_binding: partials_slice,
                base_push_constants: sub_pc,
                primary_slices,
                deep_slices,
                total_slices,
                tiles_per_slice,
                group_k_blocks,
                act_layout_mode,
                grid_x,
                use_coop,
            });
            if matches!(
                scratch.verify_stage_filter,
                VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
            ) {
                epilogue_jobs.push((
                    weight,
                    act_slice,
                    bias_binding,
                    output_binding,
                    partials_slice,
                    push_constants,
                ));
                if scratch.verify_stage_filter == VerifyStageFilter::All {
                    subtractive_nonfinite_jobs.push((
                        weight,
                        act_slice,
                        output_binding,
                        sub_pc,
                        nonfinite_indirect_slot,
                    ));
                }
            }
            continue;
        }
        let use_bitnest1r_coop = is_bitnest1r_coop_eligible(ctx, weight);
        if use_bitnest1r_coop || is_mode_a_swar_coop_eligible(ctx, weight) {
            let splitk_plan_opt = if use_bitnest1r_coop {
                plan_bitnest1r_coop_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    subgroups_per_workgroup,
                    num_compute_units,
                    concurrent_workgroups_x,
                    group_k_blocks,
                    sibling_partials_budget,
                )
            } else {
                plan_mode_a_swar_coop_split_k(
                    buf1_header.orig_m,
                    buf1_header.orig_k,
                    token_count,
                    subgroups_per_workgroup,
                    num_compute_units,
                    concurrent_workgroups_x,
                    group_k_blocks,
                    sibling_partials_budget,
                )
            };
            if let Some((split_k_slices, tiles_per_slice, aligned_bytes)) = splitk_plan_opt {
                let partials_slice = BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    partials_cursor as u64,
                    aligned_bytes as u64,
                );
                partials_cursor += aligned_bytes;
                push_constants.split_k_slices = split_k_slices;
                push_constants.split_k_tiles_per_slice = tiles_per_slice;
                push_constants.reserved_pad = group_k_blocks;
                if split_k_slices > 1 {
                    push_constants.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                }
                let pass1_shader_name = if use_bitnest1r_coop {
                    let act_layout_mode = select_bitnest1r_act_layout_mode(token_count);
                    push_constants.flags |=
                        (act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                    select_bitnest1r_verify_shader(act_layout_mode)
                } else {
                    "gemm_bf16_mode_a_swar_coop"
                };
                let pass1_pipe = ctx.load_pipeline(
                    pass1_shader_name,
                    NextGenLayoutKind::LayoutB,
                    Some(coop_workgroup_size),
                )?;
                let pass1_bindings = [
                    BufferBinding::whole(&weight.weight_buf1),
                    weight_buf2_binding,
                    act_slice,
                    bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
                    partials_slice,
                    ctx.dummy_binding(),
                ];
                let grid_x = buf1_header.orig_m.div_ceil(rows_per_workgroup).max(1);
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass1GemmOnly
                ) {
                    recorder.dispatch(
                        &pass1_pipe,
                        &pass1_bindings,
                        &push_constants,
                        grid_x,
                        split_k_slices,
                        token_tiles,
                    )?;
                }
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    epilogue_jobs.push((
                        weight,
                        act_slice,
                        bias_binding,
                        output_binding,
                        partials_slice,
                        push_constants,
                    ));
                }
                continue;
            } else if use_bitnest1r_coop {
                return Err(format!(
                    "BitNest-1R sibling Verify partials ({} rows x {} tokens) exceed splitk_partials_buf remaining capacity ({} bytes)",
                    buf1_header.orig_m, token_count, remaining_partials
                ));
            }
        }
        let fallback_pipe = ctx.load_pipeline(
            "gemm_bf16_bfp16_coop",
            NextGenLayoutKind::LayoutB,
            Some(coop_workgroup_size),
        )?;
        push_constants.split_k_slices = 1;
        push_constants.split_k_tiles_per_slice = buf1_header.orig_k.div_ceil(64);
        let fallback_bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            weight_buf2_binding,
            act_slice,
            bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
            output_binding,
            ctx.dummy_binding(),
        ];
        recorder.dispatch(
            &fallback_pipe,
            &fallback_bindings,
            &push_constants,
            buf1_header.orig_m.div_ceil(16),
            1,
            token_tiles,
        )?;
    }
    if !subtractive_jobs.is_empty() {
        record_subtractive_seven_octave_verify_jobs(
            ctx,
            recorder,
            scratch,
            &subtractive_jobs,
            token_count,
            subtractive_coop_wg,
        )?;
    }
    recorder.compute_barrier();
    if !epilogue_jobs.is_empty() {
        for (weight, act_slice, bias_binding, output_binding, partials_slice, push_constants) in
            &epilogue_jobs
        {
            if weight.format_id == FormatId::Bf16SubtractiveSevenOctave {
                record_subtractive_seven_octave_epilogue(
                    ctx,
                    recorder,
                    *bias_binding,
                    *output_binding,
                    *partials_slice,
                    push_constants,
                    token_count,
                    out_dtype,
                )?;
            } else {
                record_mode_a_swar_coop_epilogue(
                    ctx,
                    recorder,
                    weight,
                    *act_slice,
                    *bias_binding,
                    *output_binding,
                    *partials_slice,
                    push_constants,
                    token_count,
                )?;
            }
        }
        if !subtractive_nonfinite_jobs.is_empty() {
            recorder.compute_to_indirect_barrier();
            let mut slot_indirect_counts = [0u32; SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS];
            let mut slot_direct_counts = [0u32; SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS];
            for &(weight, _, _, _, slot_idx) in &subtractive_nonfinite_jobs {
                if weight
                    .buf1_header
                    .as_ref()
                    .is_some_and(crate::next_gen_runtime::abi::Buffer1Header::has_nonfinite_exceptions)
                {
                    slot_direct_counts[slot_idx] += 1;
                } else {
                    slot_indirect_counts[slot_idx] += 1;
                }
            }
            for &(weight, act_slice, output_binding, ref sub_pc, slot_idx) in
                &subtractive_nonfinite_jobs
            {
                let is_direct = weight
                    .buf1_header
                    .as_ref()
                    .is_some_and(crate::next_gen_runtime::abi::Buffer1Header::has_nonfinite_exceptions);
                let reset_consumers = if slot_indirect_counts[slot_idx] > 0 {
                    if is_direct {
                        0
                    } else {
                        slot_indirect_counts[slot_idx]
                    }
                } else {
                    slot_direct_counts[slot_idx]
                };
                record_subtractive_seven_octave_nonfinite_fixup(
                    ctx,
                    recorder,
                    scratch,
                    weight,
                    input_bf16,
                    act_slice,
                    output_binding,
                    sub_pc,
                    slot_idx,
                    reset_consumers,
                )?;
            }
            scratch.clear_stage_a_cache();
        }
        recorder.compute_and_indirect_read_to_compute_barrier();
    }
    Ok(())
}

/// Dispatch Pass 2 (`epilogue_mode_a_swar_cold_csr_rne`) using a 2D row×token workgroup
/// (`grid_y = 1` for all `N <= 16`, reading each `Row-CSR` and cold-block weight once across
/// all `N <= 16` tokens) merging `StickySplitKPartI64` partials, rare cold activation lanes,
/// `64K`-chunked `Row-CSR`, and bias before single final IEEE-754 `RNE`.
#[allow(clippy::too_many_arguments)]
fn record_mode_a_swar_coop_epilogue(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_binding: BufferBinding,
    partials_binding: BufferBinding,
    push_constants: &MatrixPushConstants,
    token_count: u32,
) -> Result<(), String> {
    let is_bitnest_1r = (push_constants.flags & PC_FLAG_BITNEST_1R) != 0;
    let epilogue_workgroup_size = if is_bitnest_1r {
        clamp_wg_override(ctx, 256)
    } else {
        clamp_wg_override(ctx, 128)
    };
    let weight_buf2_binding = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or_else(|| ctx.dummy_binding());
    if is_bitnest_1r {
        let cold_pipe = ctx.load_pipeline(
            "epilogue_bitnest1r_cold_only",
            NextGenLayoutKind::LayoutA,
            Some(epilogue_workgroup_size),
        )?;
        let cold_bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            weight_buf2_binding,
            act_binding,
            partials_binding,
        ];
        let cold_rows_per_wg = (epilogue_workgroup_size >> 4).max(1);
        let cold_grid_x = push_constants.m.div_ceil(cold_rows_per_wg).max(1);
        let cold_grid_y = token_count.div_ceil(16).max(1);
        recorder.dispatch(&cold_pipe, &cold_bindings, push_constants, cold_grid_x, cold_grid_y, 1)?;
        recorder.compute_barrier();
    }
    let epilogue_shader_name = if is_bitnest_1r {
        "epilogue_bitnest1r_cold_csr_rne"
    } else {
        "epilogue_mode_a_swar_cold_csr_rne"
    };
    let epilogue_pipe = ctx.load_pipeline(
        epilogue_shader_name,
        NextGenLayoutKind::LayoutB,
        Some(epilogue_workgroup_size),
    )?;
    let epilogue_bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        weight_buf2_binding,
        act_binding,
        bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
        out_binding,
        partials_binding,
    ];
    let token_shift: u32 = if token_count <= 1 {
        0
    } else if token_count <= 2 {
        1
    } else if token_count <= 4 {
        2
    } else if token_count <= 8 {
        3
    } else {
        4
    };
    let token_stride = 1u32 << token_shift;
    let rows_per_workgroup = if is_bitnest_1r {
        (epilogue_workgroup_size >> 4).max(1)
    } else {
        (epilogue_workgroup_size >> token_shift).max(1)
    };
    let grid_x = push_constants.m.div_ceil(rows_per_workgroup).max(1);
    let grid_y = token_count.div_ceil(token_stride).max(1);
    recorder.dispatch(&epilogue_pipe, &epilogue_bindings, push_constants, grid_x, grid_y, 1)
}

#[inline]
fn sibling_uses_bfp16_coop(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    n: u32,
    is_mode_a_draft: bool,
) -> bool {
    if !is_mode_a_draft && is_subtractive_seven_octave_verify_eligible(ctx, weight) {
        return true;
    }
    if !ctx_has_coop_mat(ctx)
        || !ctx_has_int_dot(ctx)
        || ctx.base_spec.subgroup_size != 32
        || ctx.base_spec.cm_m != 16
        || ctx.base_spec.cm_n != 16
        || ctx.base_spec.cm_k != 16
        || ctx.base_spec.local_size_x < 256
        || bfp16_coop_wg(ctx, n) < 256
    {
        return false;
    }
    let Some(b1) = weight.buf1_header.as_ref() else {
        return false;
    };
    let o1_ok = (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
        || weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect;
    (n >= 2 || b1.is_bitnest_1r())
        && n < BF16_KARATSUBA_CROSSOVER_N
        && !is_mode_a_draft
        && (weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
            || weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            || weight.format_id == FormatId::Bf16Swar4Lane12OctDirect)
        && o1_ok
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
}

#[inline]
fn sibling_uses_karatsuba_coop(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    n: u32,
    is_mode_a_draft: bool,
) -> bool {
    if !ctx_has_coop_mat(ctx) || weight.buf1_header.is_none() {
        return false;
    }
    let use_bfp16_coop = sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft);
    !(n == 1 || is_mode_a_draft) && !use_bfp16_coop
}

/// Record a group of independent sibling projections (`{Q, K, V}` or `{gate, up}`) sharing the
/// exact same `input_bf16` and writing pairwise-disjoint output buffers.
///
/// When all quantized siblings share the same `(column_shift_buf, is_karatsuba)` and the combined
/// workgroup count saturates the GPU (`sum_grid_m * n_tiles >= 2 * num_compute_units`), Stage A
/// runs once upfront, `Split-K` is skipped (avoiding `splitk_partials_buf` aliasing & reduce passes),
/// all siblings dispatch concurrently with zero intermediate barriers, and a single trailing
/// `compute_barrier()` synchronizes the whole group (`100%` bit-exact identical output).
#[allow(clippy::too_many_arguments)]
pub fn record_linear_bf16_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    for &(weight, _, _) in siblings {
        validate_subtractive_seven_octave_capabilities(ctx, weight, is_mode_a_draft)?;
    }
    if siblings.len() <= 1 {
        for &(w, bias, out) in siblings {
            record_linear_bf16(ctx, rec, scratch, w, input_bf16, bias, out, n, is_mode_a_draft, out_dtype)?;
        }
        return Ok(());
    }

    // Verify all quantized siblings share one `(shift_buf_handle, orig_k, is_karatsuba, stage_a_flavor)`
    // so Stage A runs once upfront with zero interleaved writes to `scratch.sliced_act_buf` or
    // `scratch.act_subblock_norms_buf`.
    let sibling_stage_a_flavor =
        |weight: &LoadedNextGenWeight, header: &crate::next_gen_runtime::abi::Buffer1Header| -> (u8, u32) {
            if !is_mode_a_draft && is_subtractive_seven_octave_verify_eligible(ctx, weight) {
                let eff_g = resolve_effective_group_k_blocks(
                    header.group_k_blocks(),
                    header.orig_k.div_ceil(64).max(1),
                );
                let tag = if is_subtractive_seven_octave_coop_eligible(ctx, weight) {
                    2u8
                } else {
                    3u8
                };
                (tag, eff_g)
            } else if !is_mode_a_draft && is_bitnest1r_coop_eligible(ctx, weight) {
                let eff_g = resolve_effective_group_k_blocks(
                    header.group_k_blocks(),
                    header.orig_k.div_ceil(64).max(1),
                );
                (1u8, eff_g)
            } else {
                (0u8, 1u32)
            }
        };
    let siblings_fit_concurrent_partials = |max_partials_bytes: usize| -> bool {
        let mut needed_bytes = 0usize;
        for &(weight, _, _) in siblings {
            let Some(header) = weight.buf1_header.as_ref() else {
                return false;
            };
            let has_subtractive_deep = is_subtractive_seven_octave_coop_eligible(ctx, weight)
                && header.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let min_slices = 1usize + usize::from(has_subtractive_deep);
            let one_sib = (n as usize)
                .saturating_mul(header.orig_m as usize)
                .saturating_mul(min_slices)
                .saturating_mul(16)
                .max(256)
                .div_ceil(256)
                .saturating_mul(256);
            needed_bytes = needed_bytes.saturating_add(one_sib);
            if needed_bytes > max_partials_bytes {
                return false;
            }
        }
        true
    };

    let mut first_quant: Option<(&LoadedNextGenWeight, u32, bool)> = None;
    let mut first_flavor: Option<(u8, u32)> = None;
    let mut stage_a_compatible = true;
    let mut sum_grid_m: u32 = 0;

    for &(w, _, _) in siblings {
        let m = if let Some(b1) = w.buf1_header.as_ref() {
            b1.orig_m
        } else {
            w.orig_shape.first().copied().unwrap_or(0) as u32
        };
        sum_grid_m = sum_grid_m.saturating_add(m.div_ceil(SPLITK_TILE_STREAM_R_WG));

        if stage_a_compatible && w.format_id != FormatId::Passthrough {
            let Some(b1) = w.buf1_header.as_ref() else {
                stage_a_compatible = false;
                continue;
            };
            let is_k = sibling_uses_karatsuba_coop(ctx, w, n, is_mode_a_draft);
            let flavor = sibling_stage_a_flavor(w, b1);
            if let Some((fw, fk, fis_k)) = first_quant {
                let s0 = fw.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer);
                let s1 = w.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer);
                if s0 != s1 || fk != b1.orig_k || fis_k != is_k || first_flavor != Some(flavor) {
                    stage_a_compatible = false;
                }
            } else {
                first_quant = Some((w, b1.orig_k, is_k));
                first_flavor = Some(flavor);
            }
        }
    }

    // When siblings split into distinct `(column_shift_buf, orig_k, is_karatsuba, stage_a_flavor)` groups
    // (e.g. Qwen3-8B `SplitQkOnly` where `{Q, K}` share `qk_shift` and `V` has `None`), run ALL Stage-A groups
    // concurrently into disjoint 256B-aligned slices of `scratch.sliced_act_buf`, then ALL siblings
    // concurrently with Split-K into disjoint slices of `scratch.splitk_partials_buf`, then ALL reduces
    // concurrently (`3` GPU barriers instead of `6`, overlapping `V` 100% with `{Q, K}` — bit-identical!).
    if !stage_a_compatible {
        type GroupKey = Option<(Option<VkBuffer>, u32, bool, u8, u32)>;
        let mut group_keys: Vec<GroupKey> = Vec::with_capacity(siblings.len());
        let mut groups: Vec<Vec<(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)>> =
            Vec::with_capacity(siblings.len());
        let mut sib_group_idx: Vec<usize> = Vec::with_capacity(siblings.len());
        for &item in siblings {
            let (w, _, _) = item;
            let key: GroupKey = if w.format_id != FormatId::Passthrough {
                w.buf1_header.as_ref().map(|b1| {
                    let s = w.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer);
                    let is_k = sibling_uses_karatsuba_coop(ctx, w, n, is_mode_a_draft);
                    let (flavor_tag, flavor_g) = sibling_stage_a_flavor(w, b1);
                    (s, b1.orig_k, is_k, flavor_tag, flavor_g)
                })
            } else {
                None
            };
            if let Some(k) = key {
                if let Some(pos) = group_keys.iter().position(|gk| *gk == Some(k)) {
                    groups[pos].push(item);
                    sib_group_idx.push(pos);
                } else {
                    let pos = groups.len();
                    group_keys.push(Some(k));
                    groups.push(vec![item]);
                    sib_group_idx.push(pos);
                }
            } else {
                let pos = groups.len();
                group_keys.push(None);
                groups.push(vec![item]);
                sib_group_idx.push(pos);
            }
        }
        if groups.len() > 1 {
            // Fast concurrent multi-group path for N == 1 quantized non-Karatsuba siblings
            // (BOTH Direct N=1 AND Mode-A Draft, e.g. Qwen3-8B SplitQkOnly `{Q, K}` + `{V}`).
            let all_quant_non_k = n == 1
                && (is_mode_a_draft
                    || siblings.iter().all(|&(weight, _, _)| {
                        !weight.buf1_header.as_ref().is_some_and(|h| {
                            h.is_bitnest_1r() || h.is_subtractive_seven_octave()
                        })
                    }))
                && group_keys.iter().all(|gk| matches!(gk, Some((_, k, false, _, _)) if k.div_ceil(64) >= 64));
            if all_quant_non_k {
                let total_act_cap = scratch.sliced_act_buf.byte_len();
                if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    let total_partials_cap = scratch.splitk_partials_buf.byte_len();
                let num_cus = ctx.estimated_compute_units().max(1);
                let mut act_cursor = 0usize;
                let mut act_slices: Vec<(u64, u64, u32, u32, u32, Option<BufferBinding>)> =
                    Vec::with_capacity(groups.len());
                let mut fits = true;
                for g in &groups {
                    let fw = g[0].0;
                    let fk = fw.buf1_header.as_ref().unwrap().orig_k;
                    let k_blk64 = fk.div_ceil(64);
                    let total_blks = n.saturating_mul(k_blk64);
                    let b1_off = total_blks.saturating_mul(STAGE_A_B0_STRIDE_WORDS);
                    let xt_off = total_blks
                        .saturating_mul(STAGE_A_B0_STRIDE_WORDS + STAGE_A_B1_STRIDE_WORDS);
                    let need_bytes = (total_blks as usize)
                        .saturating_mul(
                            (STAGE_A_B0_STRIDE_WORDS
                                + STAGE_A_B1_STRIDE_WORDS
                                + STAGE_A_XT_RAW_STRIDE_WORDS
                                + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS)
                                as usize,
                        )
                        .saturating_mul(4)
                        .max(256);
                    let aligned_bytes = (need_bytes + 255) & !255;
                    if act_cursor + aligned_bytes > total_act_cap {
                        fits = false;
                        break;
                    }
                    let shift_b = fw.column_shift_buf.as_deref().map(BufferBinding::whole);
                    act_slices.push((
                        act_cursor as u64,
                        aligned_bytes as u64,
                        fk,
                        b1_off,
                        xt_off,
                        shift_b,
                    ));
                    act_cursor += aligned_bytes;
                }
                let mut part_cursor = 0usize;
                let mut plans: Vec<(
                    u64,
                    u64,
                    usize,
                    MatrixPushConstants,
                    Option<BufferBinding>,
                    BufferBinding,
                )> = Vec::with_capacity(siblings.len());
                if fits {
                    for (si, &(w, bias, out)) in siblings.iter().enumerate() {
                        let b1 = w.buf1_header.as_ref().unwrap();
                        let g_idx = sib_group_idx[si];
                        let (_, _, _, b1_off, xt_off, _) = act_slices[g_idx];
                        let k_blk64 = b1.orig_k.div_ceil(64);
                        // Across combined `{Q, K, V}` (`sum_grid_m = 384 >= 256`) and `{gate, up}`,
                        // short-K (`k_blk64 <= 32`, e.g. OLMoE `K = 2048`) Mode-A Draft already
                        // saturates all CUs in 1 direct pass (`s_slices = 1`, `0` Pass-2 epilogue,
                        // `0` extra barrier); longer `K >= 4096` (`Qwen3-8B`) keeps `s_slices = 2`.
                        let s_slices: u32 = if is_mode_a_draft
                            && k_blk64 <= 32
                            && sum_grid_m >= num_cus.saturating_mul(4)
                        {
                            1
                        } else if sum_grid_m >= num_cus.saturating_mul(4) {
                            2
                        } else {
                            (k_blk64 / 16).clamp(2, 4)
                        };
                        let tiles_per_slice = k_blk64.div_ceil(s_slices);
                        let aligned_need = if s_slices > 1 {
                            let need = (b1.orig_m as usize)
                                .saturating_mul(s_slices as usize)
                                .saturating_mul(16)
                                .max(256);
                            let aligned = (need + 255) & !255;
                            if part_cursor + aligned > total_partials_cap {
                                fits = false;
                                break;
                            }
                            aligned
                        } else {
                            0
                        };
                        let mut pc = MatrixPushConstants::from_headers(
                            b1,
                            w.buf2_header.as_ref(),
                            n,
                            NextGenDtype::Bf16,
                            out_dtype,
                        );
                        pc.act_b1_or_rem_u32 = b1_off;
                        pc.act_xt_u32 = xt_off;
                        pc.split_k_slices = s_slices;
                        if b1.is_bitnest_1r() && is_mode_a_draft {
                            pc.reserved_pad = b1.group_k_blocks();
                        }
                        pc.split_k_tiles_per_slice = tiles_per_slice;
                        if s_slices > 1 {
                            pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                        }
                        if is_mode_a_draft {
                            pc.flags |= PC_FLAG_IS_MODE_A_DRAFT;
                        }
                        if bias.is_some() {
                            pc.flags |= PC_FLAG_HAS_BIAS;
                            pc.bias_word_offset = 0;
                        }
                        plans.push((part_cursor as u64, aligned_need as u64, g_idx, pc, bias, out));
                        part_cursor += aligned_need;
                    }
                }
                if fits {
                    // Barrier #1: all Stage-A groups run concurrently into disjoint slices of `sliced_act_buf`.
                    scratch.clear_stage_a_cache();
                    let sa_pipe = ctx.load_pipeline(
                        "act_preslice_bf16",
                        NextGenLayoutKind::LayoutA,
                        Some(64),
                    )?;
                    for &(a_off, a_len, fk, b1_off, xt_off, shift_b) in &act_slices {
                        let k_blk64 = fk.div_ceil(64);
                        let mut sa_pc = MatrixPushConstants::default();
                        sa_pc.n = n;
                        sa_pc.k = fk;
                        sa_pc.num_blk64 = k_blk64;
                        sa_pc.out_row_stride_u32 = fk.div_ceil(2);
                        sa_pc.flags = (NextGenDtype::Bf16.as_u32() << 4)
                            | if shift_b.is_some() {
                                PC_FLAG_HAS_COL_SHIFT
                            } else {
                                0
                            };
                        sa_pc.act_b1_or_rem_u32 = b1_off;
                        sa_pc.act_xt_u32 = xt_off;
                        let sa_bindings = [
                            input_bf16,
                            shift_b.unwrap_or_else(|| ctx.dummy_binding()),
                            BufferBinding::slice(&scratch.sliced_act_buf, a_off, a_len),
                            ctx.dummy_binding(),
                        ];
                        rec.dispatch(&sa_pipe, &sa_bindings, &sa_pc, k_blk64, n, 1)?;
                    }
                    rec.compute_barrier();

                    // Barrier #2: all siblings (`{Q, K, V}`) run concurrently (Split-K when s_slices > 1, else direct to out).
                    let any_splitk = plans.iter().any(|(_, _, _, pc, _, _)| pc.split_k_slices > 1);
                    for (si, &(w, bias, out)) in siblings.iter().enumerate() {
                        let b1 = w.buf1_header.as_ref().unwrap();
                        let (p_off, p_len, g_idx, ref pc, _, _) = plans[si];
                        let (a_off, a_len, _, _, _, _) = act_slices[g_idx];
                        let wg_8sg = clamp_wg_override(
                            ctx,
                            if pc.split_k_tiles_per_slice >= 16 { 256 } else { 128 },
                        );
                        let out_or_part = if pc.split_k_slices > 1 {
                            BufferBinding::slice(&scratch.splitk_partials_buf, p_off, p_len)
                        } else {
                            out
                        };
                        let act_slice = BufferBinding::slice(&scratch.sliced_act_buf, a_off, a_len);
                        if is_subtractive_seven_octave_draft_eligible(ctx, w, is_mode_a_draft) {
                            record_subtractive_seven_octave_draft_gemv(
                                ctx,
                                rec,
                                w,
                                b1,
                                act_slice,
                                bias,
                                out_or_part,
                                pc,
                                b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                                n,
                            )?;
                            continue;
                        }
                        let w2_binding = if is_mode_a_draft {
                            ctx.dummy_binding()
                        } else {
                            w.weight_buf2
                                .as_deref()
                                .map(BufferBinding::whole)
                                .unwrap_or_else(|| ctx.dummy_binding())
                        };
                        let has_int_dot = ctx_has_int_dot(ctx);
                        let use_fast_fmt4 = has_int_dot
                            && !is_mode_a_draft
                            && w.format_id == FormatId::Bf16Swar4Lane12OctDirect
                            && ctx.base_spec.subgroup_size == 32;
                        let use_fast_6p4 = has_int_dot
                            && w.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
                            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
                            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                            && ctx.base_spec.subgroup_size == 32;
                        let use_fast_mode_b_6p4 = has_int_dot
                            && !is_mode_a_draft
                            && w.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                            && ctx.base_spec.subgroup_size == 32;
                        let use_bitnest1r_draft = has_int_dot
                            && is_mode_a_draft
                            && w.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                            && b1.is_bitnest_1r()
                            && ctx.base_spec.subgroup_size == 32;
                        let (shader, wg_ov) = if is_mode_a_draft {
                            if use_bitnest1r_draft {
                                let draft_shader = if n == 2 {
                                    "gemv_bitnest1r_twin_n2_draft"
                                } else {
                                    "gemv_bf16_draft_bitnest1r"
                                };
                                (draft_shader, Some(wg_8sg))
                            } else if use_fast_6p4 {
                                ("gemv_bf16_draft_mode_a_6p4", Some(wg_8sg))
                            } else {
                                ("gemv_bf16_draft", None)
                            }
                        } else if use_fast_fmt4 {
                            ("gemv_bf16_format4_swar", Some(wg_8sg))
                        } else if use_fast_6p4 {
                            ("gemv_bf16_full_mode_a_6p4", Some(wg_8sg))
                        } else if use_fast_mode_b_6p4 {
                            ("moe_gemm_3d_bf16", Some(wg_8sg))
                        } else {
                            ("gemv_bf16_full", None)
                        };
                        let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_ov)?;
                        let bindings = [
                            BufferBinding::whole(&w.weight_buf1),
                            w2_binding,
                            act_slice,
                            bias.unwrap_or_else(|| ctx.dummy_binding()),
                            out_or_part,
                            ctx.dummy_binding(),
                        ];
                        rec.dispatch(
                            &pipe,
                            &bindings,
                            pc,
                            b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                            pc.split_k_slices,
                            n,
                        )?;
                    }
                    rec.compute_barrier();

                    if any_splitk {
                        // Barrier #3: all `splitk_reduce_sticky_i64` passes run concurrently.
                        let red_pipe = ctx.load_pipeline(
                            "splitk_reduce_sticky_i64",
                            NextGenLayoutKind::LayoutC,
                            None,
                        )?;
                        let lx = ctx.base_spec.local_size_x.max(64);
                        for (si, &(w, _, _)) in siblings.iter().enumerate() {
                            let b1 = w.buf1_header.as_ref().unwrap();
                            let (p_off, p_len, _, ref pc, bias, out) = plans[si];
                            if pc.split_k_slices <= 1 {
                                continue;
                            }
                            let part_slice = BufferBinding::slice(&scratch.splitk_partials_buf, p_off, p_len);
                            let red_bindings = [
                                part_slice,
                                bias.unwrap_or_else(|| ctx.dummy_binding()),
                                out,
                            ];
                            let items = if out_dtype == NextGenDtype::Fp32 {
                                b1.orig_m
                            } else {
                                b1.orig_m.div_ceil(2)
                            };
                            rec.dispatch(&red_pipe, &red_bindings, pc, items.div_ceil(lx), n, 1)?;
                        }
                        rec.compute_barrier();
                    }
                    return Ok(());
                }
            }

            // Fast concurrent multi-group path for Batched Verify (`N in 2..177`) AND FormatId 10
            // Direct (`N >= 1`, e.g. Qwen3-8B SplitQkOnly `{Q, K}` + `{V}` at N=1/4/8/16): run all
            // Stage-A groups concurrently into disjoint `sliced_act_buf` slices, then all siblings
            // concurrently (`3` barriers total instead of serializing per-group!).
            let num_cus_v = ctx.estimated_compute_units().max(1);
            let n_tiles_v = n.div_ceil(16);
            let all_siblings_subtractive = siblings
                .iter()
                .all(|&(w, _, _)| is_subtractive_seven_octave_verify_eligible(ctx, w));
            let all_bfp16_coop = (n >= 2 || all_siblings_subtractive)
                && !is_mode_a_draft
                && (all_siblings_subtractive
                    || sum_grid_m.saturating_mul(n_tiles_v) >= num_cus_v.saturating_mul(2))
                && siblings
                    .iter()
                    .all(|&(w, _, _)| sibling_uses_bfp16_coop(ctx, w, n, false))
                && siblings_fit_concurrent_partials(scratch.splitk_partials_buf.byte_len());
            if all_bfp16_coop {
                let total_act_cap = scratch.sliced_act_buf.byte_len();
                let mut act_cursor = 0usize;
                let mut act_slices: Vec<(
                    u64,
                    u64,
                    u32,
                    u32,
                    u32,
                    Option<BufferBinding>,
                    bool,
                    bool,
                    u32,
                    u32,
                )> = Vec::with_capacity(groups.len());
                let mut fits =
                    groups.len() <= SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS && siblings.len() <= 15;
                let max_dual_token_tiles = n.div_ceil(8).max(1) as usize;
                let max_single_token_tiles = n.div_ceil(16).max(1) as usize;
                for g in &groups {
                    let fw = g[0].0;
                    let fk = fw.buf1_header.as_ref().unwrap().orig_k;
                    let k_blk64 = fk.div_ceil(64).max(1);
                    let total_blks = n.saturating_mul(k_blk64);
                    let group_is_subtractive = g.iter().all(|&(weight, _, _)| {
                        is_subtractive_seven_octave_verify_eligible(ctx, weight)
                    });
                    let group_is_bitnest1r = !group_is_subtractive
                        && g.iter()
                            .all(|&(weight, _, _)| is_bitnest1r_coop_eligible(ctx, weight));
                    let group_act_layout_mode = if group_is_subtractive {
                        select_subtractive_verify_act_layout_mode(ctx, fw, n)
                    } else if group_is_bitnest1r {
                        select_bitnest1r_act_layout_mode(n)
                    } else {
                        ACT_LAYOUT_MODE_STANDARD_A0_A1
                    };
                    let group_k_blocks = if group_is_bitnest1r
                        || group_is_subtractive
                        || g.iter()
                            .all(|&(weight, _, _)| is_mode_a_swar_coop_eligible(ctx, weight))
                    {
                        let shared_header_group_k = g
                            .iter()
                            .filter_map(|&(weight, _, _)| weight.buf1_header.as_ref())
                            .map(crate::next_gen_runtime::abi::Buffer1Header::group_k_blocks)
                            .min()
                            .unwrap_or(1);
                        resolve_effective_group_k_blocks(shared_header_group_k, k_blk64)
                    } else {
                        1
                    };
                    let (b1_off, xt_off, need_bytes) = if group_is_subtractive {
                        let base_words = total_blks.saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
                        let btile_tiles = subtractive_btile_slots_for_mode(
                            group_act_layout_mode,
                            max_dual_token_tiles,
                            max_single_token_tiles,
                        );
                        let bytes = (total_blks as usize)
                            .saturating_mul(STAGE_A_BLK_STRIDE_BYTES)
                            .saturating_add(
                                btile_tiles
                                    .saturating_mul(k_blk64 as usize)
                                    .saturating_mul(STAGE_A_COLPACK_BTILE_STRIDE_BYTES),
                            )
                            .max(256);
                        (base_words, base_words, bytes)
                    } else if group_is_bitnest1r {
                        let b1_o = if group_act_layout_mode != ACT_LAYOUT_MODE_STANDARD_A0_A1 {
                            total_blks.saturating_mul(
                                STAGE_A_BLK_STRIDE_WORDS + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS,
                            )
                        } else {
                            STAGE_A_BLK_STRIDE_WORDS
                        };
                        let xt_o = total_blks.saturating_mul(STAGE_A_BLK_STRIDE_WORDS);
                        let bytes = (total_blks as usize)
                            .saturating_mul(STAGE_A_KARATSUBA_TOTAL_STRIDE_BYTES)
                            .saturating_add(
                                (k_blk64 as usize).saturating_mul(STAGE_A_COLPACK_BTILE_STRIDE_BYTES),
                            )
                            .max(256);
                        (b1_o, xt_o, bytes)
                    } else {
                        let b1_o = total_blks.saturating_mul(STAGE_A_B0_STRIDE_WORDS);
                        let xt_o = total_blks
                            .saturating_mul(STAGE_A_B0_STRIDE_WORDS + STAGE_A_B1_STRIDE_WORDS);
                        let bytes = (total_blks as usize)
                            .saturating_mul(
                                (STAGE_A_B0_STRIDE_WORDS
                                    + STAGE_A_B1_STRIDE_WORDS
                                    + STAGE_A_XT_RAW_STRIDE_WORDS
                                    + STAGE_A_TRANSPOSED_XT_STRIDE_WORDS)
                                    as usize,
                            )
                            .saturating_mul(4)
                            .max(256);
                        (b1_o, xt_o, bytes)
                    };
                    let aligned_bytes = (need_bytes + 255) & !255;
                    if act_cursor + aligned_bytes > total_act_cap {
                        fits = false;
                        break;
                    }
                    let shift_b = fw.column_shift_buf.as_deref().map(BufferBinding::whole);
                    act_slices.push((
                        act_cursor as u64,
                        aligned_bytes as u64,
                        fk,
                        b1_off,
                        xt_off,
                        shift_b,
                        group_is_bitnest1r,
                        group_is_subtractive,
                        group_act_layout_mode,
                        group_k_blocks,
                    ));
                    act_cursor += aligned_bytes;
                }
                if fits {
                    scratch.clear_stage_a_cache();
                    let skip_stage_a = matches!(
                        scratch.verify_stage_filter,
                        VerifyStageFilter::Pass1GemmOnly
                            | VerifyStageFilter::Pass1APrimaryOnly
                            | VerifyStageFilter::Pass1BDeepOnly
                            | VerifyStageFilter::Pass2EpilogueOnly
                    );
                    if !skip_stage_a {
                        for (
                            group_idx,
                            &(
                                a_off,
                                a_len,
                                fk,
                                b1_off,
                                xt_off,
                                shift_b,
                                group_is_bitnest1r,
                                group_is_subtractive,
                                group_act_layout_mode,
                                group_k_blocks,
                            ),
                        ) in act_slices.iter().enumerate()
                        {
                            let k_blk64 = fk.div_ceil(64).max(1);
                            if group_is_subtractive {
                                record_subtractive_seven_octave_stage_a_slice_pass(
                                    ctx,
                                    rec,
                                    input_bf16,
                                    shift_b,
                                    BufferBinding::slice(&scratch.sliced_act_buf, a_off, a_len),
                                    scratch.nonfinite_indirect_slot_binding(group_idx),
                                    n,
                                    fk,
                                    b1_off,
                                    xt_off,
                                    group_k_blocks,
                                    group_act_layout_mode,
                                    false,
                                )?;
                            } else {
                                let sa_pipe = ctx.load_pipeline(
                                    "act_preslice_bf16",
                                    NextGenLayoutKind::LayoutA,
                                    Some(64),
                                )?;
                                let mut sa_pc = MatrixPushConstants::default();
                                sa_pc.n = n;
                                sa_pc.k = fk;
                                sa_pc.num_blk64 = k_blk64;
                                sa_pc.out_row_stride_u32 = fk.div_ceil(2);
                                sa_pc.reserved_pad = group_k_blocks;
                                sa_pc.flags = (NextGenDtype::Bf16.as_u32() << 4)
                                    | if shift_b.is_some() {
                                        PC_FLAG_HAS_COL_SHIFT
                                    } else {
                                        0
                                    }
                                    | if group_is_bitnest1r {
                                        PC_FLAG_STAGE_A_KARATSUBA
                                            | PC_FLAG_BITNEST_1R
                                            | ((group_act_layout_mode & 0x3)
                                                << PC_FLAG_ACT_LAYOUT_MODE_SHIFT)
                                    } else {
                                        0
                                    };
                                sa_pc.act_b1_or_rem_u32 = b1_off;
                                sa_pc.act_xt_u32 = xt_off;
                                let sa_bindings = [
                                    input_bf16,
                                    shift_b.unwrap_or_else(|| ctx.dummy_binding()),
                                    BufferBinding::slice(&scratch.sliced_act_buf, a_off, a_len),
                                    ctx.dummy_binding(),
                                ];
                                rec.dispatch(
                                    &sa_pipe,
                                    &sa_bindings,
                                    &sa_pc,
                                    k_blk64.div_ceil(group_k_blocks),
                                    n,
                                    1,
                                )?;
                            }
                        }
                        rec.compute_barrier();
                    }

                    let sibling_act_bindings: Vec<SiblingActBinding> = siblings
                        .iter()
                        .enumerate()
                        .map(|(sibling_idx, _)| {
                            let group_idx = sib_group_idx[sibling_idx];
                            let (
                                act_offset,
                                act_len,
                                _,
                                act_b1_offset,
                                act_xt_offset,
                                _,
                                _,
                                _,
                                _,
                                group_k_blocks,
                            ) = act_slices[group_idx];
                            SiblingActBinding {
                                act_slice: BufferBinding::slice(
                                    &scratch.sliced_act_buf,
                                    act_offset,
                                    act_len,
                                ),
                                residual_band_offset: act_b1_offset,
                                transposed_act_offset: act_xt_offset,
                                group_k_blocks,
                                nonfinite_indirect_slot: group_idx,
                            }
                        })
                        .collect();
                    record_concurrent_bfp16_coop_siblings(
                        ctx,
                        rec,
                        scratch,
                        input_bf16,
                        siblings,
                        &sibling_act_bindings,
                        n,
                        out_dtype,
                    )?;
                    return Ok(());
                }
            }

            for g in &groups {
                record_linear_bf16_siblings(
                    ctx,
                    rec,
                    scratch,
                    g,
                    input_bf16,
                    n,
                    is_mode_a_draft,
                    out_dtype,
                )?;
            }
            return Ok(());
        }
    }

    let num_cus = ctx.estimated_compute_units().max(1);
    let min_wgs = num_cus.saturating_mul(2);
    let n_tiles = if n == 1 || is_mode_a_draft { 1 } else { n.div_ceil(16) };
    let k_blk64 = first_quant.map_or(0u32, |(_, fk, _)| fk.div_ceil(64));
    let k_too_short_for_splitk = k_blk64 < 16;
    // On RDNA 4 (64 CUs -> 512 WGs @ WG=256 = 100% occ), `Qwen3-8B` `{Q,K,V}` has `sum_grid_m = 384 < 512`
    // (`75%` occ with `K/V` at `64` WGs each!). Giving each sibling a disjoint 256B-aligned slice of the
    // 16 MiB `splitk_partials_buf` runs `Split-K=4` (`1,536` WGs = 3 full waves, `1` Stage-A, `2` barriers!)
    // for BOTH Direct N=1 AND Mode-A Draft!
    let sibling_splitk_undersat = stage_a_compatible
        && n == 1
        && k_blk64 >= 64
        && sum_grid_m < num_cus.saturating_mul(8)
        && (is_mode_a_draft
            || siblings.iter().all(|&(w, _, _)| {
                !w.buf1_header
                    .as_ref()
                    .is_some_and(|h| h.is_subtractive_seven_octave())
            }))
        && siblings.iter().all(|&(w, _, _)| w.format_id != FormatId::Passthrough);

    if sibling_splitk_undersat {
        if let Some((fw, fk, fis_k)) = first_quant {
            let shift_binding = fw.column_shift_buf.as_deref().map(BufferBinding::whole);
            let (act_b1_off, act_xt_off) = record_stage_a_bf16(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n,
                fk,
                false,
                fis_k,
            )?;
            if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    let total_partials_cap = scratch.splitk_partials_buf.byte_len();
            let s_slices: u32 = (k_blk64 / 16).clamp(2, 4);
            let tiles_per_slice = k_blk64.div_ceil(s_slices);
            let mut cursor = 0usize;
            let mut plans: Vec<(u64, u64, MatrixPushConstants, Option<BufferBinding>, BufferBinding)> =
                Vec::with_capacity(siblings.len());
            let mut fits = true;
            for &(w, bias, out) in siblings {
                let b1 = w.buf1_header.as_ref().unwrap();
                let need = (b1.orig_m as usize)
                    .saturating_mul(s_slices as usize)
                    .saturating_mul(16)
                    .max(256);
                let aligned_need = (need + 255) & !255;
                if cursor + aligned_need > total_partials_cap {
                    fits = false;
                    break;
                }
                let mut pc = MatrixPushConstants::from_headers(
                    b1,
                    w.buf2_header.as_ref(),
                    n,
                    NextGenDtype::Bf16,
                    out_dtype,
                );
                pc.act_b1_or_rem_u32 = act_b1_off;
                pc.act_xt_u32 = act_xt_off;
                pc.split_k_slices = s_slices;
                pc.split_k_tiles_per_slice = tiles_per_slice;
                pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                if b1.is_bitnest_1r() && is_mode_a_draft {
                    pc.reserved_pad = b1.group_k_blocks();
                }
                if is_mode_a_draft {
                    pc.flags |= PC_FLAG_IS_MODE_A_DRAFT;
                }
                if bias.is_some() {
                    pc.flags |= PC_FLAG_HAS_BIAS;
                    pc.bias_word_offset = 0;
                }
                plans.push((cursor as u64, aligned_need as u64, pc, bias, out));
                cursor += aligned_need;
            }
            if fits {
                for (i, &(w, bias, _)) in siblings.iter().enumerate() {
                    let b1 = w.buf1_header.as_ref().unwrap();
                    let (off, range, ref pc, _, _) = plans[i];
                    let wg_8sg = clamp_wg_override(
                        ctx,
                        if pc.split_k_tiles_per_slice >= 16 { 256 } else { 128 },
                    );
                    let part_slice = BufferBinding::slice(&scratch.splitk_partials_buf, off, range);
                    if is_subtractive_seven_octave_draft_eligible(ctx, w, is_mode_a_draft) {
                        record_subtractive_seven_octave_draft_gemv(
                            ctx,
                            rec,
                            w,
                            b1,
                            BufferBinding::whole(&scratch.sliced_act_buf),
                            bias,
                            part_slice,
                            pc,
                            b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                            n,
                        )?;
                        continue;
                    }
                    let w2_binding = if is_mode_a_draft {
                        ctx.dummy_binding()
                    } else {
                        w.weight_buf2
                            .as_deref()
                            .map(BufferBinding::whole)
                            .unwrap_or_else(|| ctx.dummy_binding())
                    };
                    let has_int_dot = ctx_has_int_dot(ctx);
                    let use_fast_fmt4 = has_int_dot
                        && !is_mode_a_draft
                        && w.format_id == FormatId::Bf16Swar4Lane12OctDirect
                        && ctx.base_spec.subgroup_size == 32;
                    let use_fast_6p4 = has_int_dot
                        && w.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
                        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
                        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                        && ctx.base_spec.subgroup_size == 32;
                    let use_fast_mode_b_6p4 = has_int_dot
                        && !is_mode_a_draft
                        && w.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                        && ctx.base_spec.subgroup_size == 32;
                    let use_bitnest1r_draft = has_int_dot
                        && is_mode_a_draft
                        && w.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                        && b1.is_bitnest_1r()
                        && ctx.base_spec.subgroup_size == 32;
                    let (shader, wg_ov) = if is_mode_a_draft {
                        if use_bitnest1r_draft {
                            let draft_shader = if n == 2 {
                                "gemv_bitnest1r_twin_n2_draft"
                            } else {
                                "gemv_bf16_draft_bitnest1r"
                            };
                            (draft_shader, Some(wg_8sg))
                        } else if use_fast_6p4 {
                            ("gemv_bf16_draft_mode_a_6p4", Some(wg_8sg))
                        } else {
                            ("gemv_bf16_draft", None)
                        }
                    } else if use_fast_fmt4 {
                        ("gemv_bf16_format4_swar", Some(wg_8sg))
                    } else if use_fast_6p4 {
                        ("gemv_bf16_full_mode_a_6p4", Some(wg_8sg))
                    } else if use_fast_mode_b_6p4 {
                        ("moe_gemm_3d_bf16", Some(wg_8sg))
                    } else {
                        ("gemv_bf16_full", None)
                    };
                    let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_ov)?;
                    let bindings = [
                        BufferBinding::whole(&w.weight_buf1),
                        w2_binding,
                        BufferBinding::whole(&scratch.sliced_act_buf),
                        bias.unwrap_or_else(|| ctx.dummy_binding()),
                        part_slice,
                        ctx.dummy_binding(),
                    ];
                    rec.dispatch(
                        &pipe,
                        &bindings,
                        pc,
                        b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                        pc.split_k_slices,
                        n,
                    )?;
                }
                rec.compute_barrier();
                let red_pipe =
                    ctx.load_pipeline("splitk_reduce_sticky_i64", NextGenLayoutKind::LayoutC, None)?;
                let lx = ctx.base_spec.local_size_x.max(64);
                for (i, &(w, _, _)) in siblings.iter().enumerate() {
                    let b1 = w.buf1_header.as_ref().unwrap();
                    let (off, range, ref pc, bias, out) = plans[i];
                    let part_slice = BufferBinding::slice(&scratch.splitk_partials_buf, off, range);
                    let red_bindings = [
                        part_slice,
                        bias.unwrap_or_else(|| ctx.dummy_binding()),
                        out,
                    ];
                    let items = if out_dtype == NextGenDtype::Fp32 {
                        b1.orig_m
                    } else {
                        b1.orig_m.div_ceil(2)
                    };
                    rec.dispatch(&red_pipe, &red_bindings, pc, items.div_ceil(lx), n, 1)?;
                }
                rec.compute_barrier();
                return Ok(());
            }
        }
    }

    let all_subtractive_compatible = !is_mode_a_draft
        && siblings
            .iter()
            .all(|&(w, _, _)| is_subtractive_seven_octave_verify_eligible(ctx, w));
    let no_splitk_saturated = (n >= 8 && !is_mode_a_draft)
        || all_subtractive_compatible
        || k_too_short_for_splitk
        || sum_grid_m.saturating_mul(n_tiles) >= min_wgs;

    if stage_a_compatible && no_splitk_saturated {
        let all_siblings_bfp16_coop_candidate = !is_mode_a_draft
            && siblings
                .iter()
                .all(|&(weight, _, _)| sibling_uses_bfp16_coop(ctx, weight, n, false));
        let all_quant_siblings_bfp16_coop_candidate = !is_mode_a_draft
            && first_quant.is_some()
            && siblings
                .iter()
                .filter(|&&(weight, _, _)| weight.format_id != FormatId::Passthrough)
                .all(|&(weight, _, _)| sibling_uses_bfp16_coop(ctx, weight, n, false));
        let all_quant_siblings_subtractive = all_quant_siblings_bfp16_coop_candidate
            && siblings
                .iter()
                .filter(|&&(weight, _, _)| weight.format_id != FormatId::Passthrough)
                .all(|&(weight, _, _)| is_subtractive_seven_octave_verify_eligible(ctx, weight));
        let all_quant_siblings_bitnest1r = !all_quant_siblings_subtractive
            && all_quant_siblings_bfp16_coop_candidate
            && siblings
                .iter()
                .filter(|&&(weight, _, _)| weight.format_id != FormatId::Passthrough)
                .all(|&(weight, _, _)| is_bitnest1r_coop_eligible(ctx, weight));
        let all_quant_siblings_mode_a_swar = all_quant_siblings_bfp16_coop_candidate
            && siblings
                .iter()
                .filter(|&&(weight, _, _)| weight.format_id != FormatId::Passthrough)
                .all(|&(weight, _, _)| is_mode_a_swar_coop_eligible(ctx, weight));
        let mut shared_act_offsets: Option<(u32, u32)> = None;
        let mut shared_group_k_blocks: u32 = 1;
        if let Some((first_weight, first_cols, first_is_karatsuba)) = first_quant {
            let shift_binding = first_weight.column_shift_buf.as_deref().map(BufferBinding::whole);
            if all_quant_siblings_subtractive
                || all_quant_siblings_bitnest1r
                || (all_quant_siblings_mode_a_swar && !first_is_karatsuba)
            {
                let first_blk64 = first_cols.div_ceil(64).max(1);
                let shared_header_group_k = siblings
                    .iter()
                    .filter_map(|&(weight, _, _)| weight.buf1_header.as_ref())
                    .map(crate::next_gen_runtime::abi::Buffer1Header::group_k_blocks)
                    .min()
                    .unwrap_or(1);
                shared_group_k_blocks =
                    resolve_effective_group_k_blocks(shared_header_group_k, first_blk64);
            }
            let shared_stage_a_karatsuba = first_is_karatsuba
                || all_quant_siblings_bitnest1r
                || all_quant_siblings_subtractive;
            let shared_act_layout_mode = if all_quant_siblings_subtractive {
                select_subtractive_verify_act_layout_mode(ctx, first_weight, n)
            } else if all_quant_siblings_bitnest1r {
                select_bitnest1r_act_layout_mode(n)
            } else {
                ACT_LAYOUT_MODE_STANDARD_A0_A1
            };
            shared_act_offsets = Some(record_stage_a_bf16_with_options(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n,
                first_cols,
                false,
                shared_stage_a_karatsuba,
                all_quant_siblings_bitnest1r,
                all_quant_siblings_subtractive,
                shared_act_layout_mode,
                shared_group_k_blocks,
            )?);
        }
        // When all siblings qualify for `bfp16_coop` (`N in 2..177`, e.g. `{gate, up}` or
        // shared-shift `{Q, K, V}` during Verify), run ALL Pass-1 GEMMs concurrently into
        // disjoint `splitk_partials_buf` slices, then ALL Pass-2 epilogues concurrently
        // (`2` barriers total instead of serializing siblings with `4–6` barriers!).
        let all_siblings_bfp16_coop = all_siblings_bfp16_coop_candidate
            && shared_act_offsets.is_some()
            && siblings.len() <= 15
            && siblings_fit_concurrent_partials(scratch.splitk_partials_buf.byte_len());
        if all_siblings_bfp16_coop {
            let (act_b1_offset, act_xt_offset) = shared_act_offsets.unwrap();
            let whole_act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
            let sibling_act_bindings = vec![
                SiblingActBinding {
                    act_slice: whole_act_binding,
                    residual_band_offset: act_b1_offset,
                    transposed_act_offset: act_xt_offset,
                    group_k_blocks: shared_group_k_blocks,
                    nonfinite_indirect_slot: 0,
                };
                siblings.len()
            ];
            record_concurrent_bfp16_coop_siblings(
                ctx,
                rec,
                scratch,
                input_bf16,
                siblings,
                &sibling_act_bindings,
                n,
                out_dtype,
            )?;
            return Ok(());
        }
        // Fallback when mixed sibling types share Stage A, any sibling uses Mode-A SWAR CoopMat,
        // or an extreme prefill batch exceeds concurrent `splitk_partials_buf` capacity (`256`-row chunked).
        let any_mode_a_swar_coop = siblings.iter().any(|&(weight, _, _)| {
            sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft)
                && is_mode_a_swar_coop_eligible(ctx, weight)
        });
        let serialize_partials_barrier = any_mode_a_swar_coop
            || siblings
                .iter()
                .any(|&(weight, _, _)| sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft));
        let last_subtractive_idx = siblings.iter().rposition(|&(weight, _, _)| {
            !is_mode_a_draft && is_subtractive_seven_octave_verify_eligible(ctx, weight)
        });
        for (sib_idx, &(weight, bias, out)) in siblings.iter().enumerate() {
            record_linear_bf16_impl(
                ctx,
                rec,
                scratch,
                weight,
                input_bf16,
                bias,
                out,
                n,
                is_mode_a_draft,
                out_dtype,
                !any_mode_a_swar_coop,
                serialize_partials_barrier,
                last_subtractive_idx == Some(sib_idx),
            )?;
        }
        if !serialize_partials_barrier {
            rec.compute_barrier();
        }
        return Ok(());
    }

    for &(w, bias, out) in siblings {
        record_linear_bf16(ctx, rec, scratch, w, input_bf16, bias, out, n, is_mode_a_draft, out_dtype)?;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn record_linear_bf16_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    bias_bf16: Option<BufferBinding>,
    out_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
    force_no_splitk: bool,
    emit_trailing_barrier: bool,
    reset_nonfinite_indirect: bool,
) -> Result<(), String> {
    validate_subtractive_seven_octave_capabilities(ctx, weight, is_mode_a_draft)?;
    if weight.format_id == FormatId::Passthrough {
        let m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
        let k: u32 = if weight.orig_shape.len() >= 2 {
            weight.orig_shape[1..].iter().product::<usize>() as u32
        } else {
            0
        };
        let num_blk64 = k.div_ceil(64);
        let num_m_tiles = m.div_ceil(16);
        let is_fp32_out = out_dtype == NextGenDtype::Fp32;
        if n <= 4 || !ctx_has_coop_mat(ctx) {
            let splitk = if force_no_splitk || n > 4 {
                SplitKPlan {
                    grid_m: num_m_tiles,
                    slices: 1,
                    tiles_per_slice: num_blk64,
                    scratch_bytes: 0,
                }
            } else {
                SplitKPlan::plan(
                    m,
                    n,
                    k,
                    SPLITK_TILE_STREAM_R_WG,
                    ctx.estimated_compute_units(),
                    false,
                )
            };
            let pipe = ctx.load_pipeline(
                "gemv_bf16_passthrough",
                NextGenLayoutKind::LayoutB,
                Some(clamp_wg_override(ctx, 256)),
            )?;
            let mut pc = MatrixPushConstants::default();
            pc.m = m;
            pc.n = n;
            pc.k = k;
            pc.num_blk64 = num_blk64;
            pc.num_m_tiles = num_m_tiles;
            pc.split_k_slices = splitk.slices;
            pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
            pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
            pc.flags = out_dtype.as_u32()
                | (NextGenDtype::Bf16.as_u32() << 4)
                | if bias_bf16.is_some() { PC_FLAG_HAS_BIAS } else { 0 }
                | if splitk.is_active() { PC_FLAG_IS_SPLIT_K_PASS1 } else { 0 };
            let out_or_partials = if splitk.is_active() {
                BufferBinding::whole(&scratch.splitk_partials_buf)
            } else {
                out_bf16
            };
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                ctx.dummy_binding(),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_or_partials,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, splitk.slices, n)?;
            if splitk.is_active() {
                rec.compute_barrier();
                let red_pipe = ctx.load_pipeline(
                    "splitk_reduce_sticky_i64",
                    NextGenLayoutKind::LayoutC,
                    None,
                )?;
                let red_bindings = [
                    BufferBinding::whole(&scratch.splitk_partials_buf),
                    bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                    out_bf16,
                ];
                let lx = ctx.base_spec.local_size_x.max(64);
                let items = if is_fp32_out { m } else { m.div_ceil(2) };
                rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
                if emit_trailing_barrier {
                    rec.compute_barrier();
                }
            } else if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else {
            let pipe = ctx.load_pipeline(
                "gemm_bf16_passthrough_coop",
                NextGenLayoutKind::LayoutB,
                Some(128),
            )?;
            let mut pc = MatrixPushConstants::default();
            pc.m = m;
            pc.n = n;
            pc.k = k;
            pc.num_blk64 = num_blk64;
            pc.num_m_tiles = num_m_tiles;
            pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
            pc.flags = out_dtype.as_u32()
                | (NextGenDtype::Bf16.as_u32() << 4)
                | if bias_bf16.is_some() { PC_FLAG_HAS_BIAS } else { 0 };
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                ctx.dummy_binding(),
                input_bf16,
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, num_m_tiles, n.div_ceil(16), 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        }
        return Ok(());
    }

    let b1 = weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for {}", weight.logical_name))?;
    let shift_binding = weight.column_shift_buf.as_deref().map(BufferBinding::whole);

    // Decide GEMV vs Verify-CoopMat vs Karatsuba-CoopMat BEFORE Stage A so `is_karatsuba` is set
    // strictly for `gemm_bf16_karatsuba_coop` (`N >= 178` or Format 3 / O(1) / 8+2 GEMM).
    // Batched Verify (`N >= 2`) runs on CoopMat when `NEXTGEN_STORAGE_FLAG_COOP_MAT != 0`, and falls
    // back cleanly to multi-token GEMV (`gl_WorkGroupID.z = 0..N`) on Core-1.3 devices without CoopMat.
    let use_bfp16_coop = sibling_uses_bfp16_coop(ctx, weight, n, is_mode_a_draft);
    let use_subtractive_verify =
        use_bfp16_coop && is_subtractive_seven_octave_verify_eligible(ctx, weight);
    let use_subtractive_coop =
        use_subtractive_verify && is_subtractive_seven_octave_coop_eligible(ctx, weight);
    let use_bitnest1r_coop =
        !use_subtractive_verify && use_bfp16_coop && is_bitnest1r_coop_eligible(ctx, weight);
    let use_karatsuba_coop =
        ctx_has_coop_mat(ctx) && !(n == 1 || is_mode_a_draft) && !use_bfp16_coop;
    let standalone_group_k_blocks = if use_subtractive_verify
        || use_bitnest1r_coop
        || (use_bfp16_coop && !use_karatsuba_coop && is_mode_a_swar_coop_eligible(ctx, weight))
    {
        resolve_effective_group_k_blocks(b1.group_k_blocks(), b1.orig_k.div_ceil(64).max(1))
    } else {
        1
    };
    let stage_a_karatsuba = use_karatsuba_coop || use_bitnest1r_coop || use_subtractive_verify;
    let stage_a_act_layout_mode = if use_subtractive_verify {
        select_subtractive_verify_act_layout_mode(ctx, weight, n)
    } else if use_bitnest1r_coop {
        select_bitnest1r_act_layout_mode(n)
    } else {
        ACT_LAYOUT_MODE_STANDARD_A0_A1
    };

    // 1. Stage A (deduplicated across siblings sharing input + shift + mode + group_k_blocks).
    let (act_b1_off, act_xt_off) = record_stage_a_bf16_with_options(
        ctx,
        rec,
        scratch,
        input_bf16,
        shift_binding,
        n,
        b1.orig_k,
        false,
        stage_a_karatsuba,
        use_bitnest1r_coop,
        use_subtractive_verify,
        stage_a_act_layout_mode,
        standalone_group_k_blocks,
    )?;
    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        weight.buf2_header.as_ref(),
        n,
        NextGenDtype::Bf16,
        out_dtype,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    if bias_bf16.is_some() {
        pc.flags |= PC_FLAG_HAS_BIAS;
        pc.bias_word_offset = 0;
    }
    if is_mode_a_draft {
        pc.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    }

    let w2_binding = if is_mode_a_draft {
        ctx.dummy_binding()
    } else {
        weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding())
    };

    // 2. Dispatch GEMV (+ optional Split-K) for N == 1, Mode-A Draft, or Core-1.3 non-CoopMat fallback;
    //    else 1x-weight-read 4-pass BFP16 CoopMat (`gemm_bf16_bfp16_coop`) for N in 2..177 (incl. Verify N<=16!);
    //    else 3-pass Karatsuba CoopMat (`gemm_bf16_karatsuba_coop`) for N >= 178 or O(1)/8+2/20-oct GEMM.
    if !use_bfp16_coop && !use_karatsuba_coop {
        let splitk = if force_no_splitk || n > 4 {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        } else {
            // On RDNA 4 (64 CUs × 64 Wave32s/CU = 4,096 max waves = 512 WGs @ WG=256), single-proj
            // `M = 4096` (`grid_m = 256`, e.g. Qwen3-8B `o_proj`/`down_proj`) and standalone `M <= 1024`
            // (`grid_m <= 64`, e.g. Qwen3-8B `v_proj` under `SplitQkOnly`) only fill 50% of the GPU at
            // default `target_wgs = 4 * num_cus`. Boosting `splitk_cus` when `K >= 4096` (`k_blk64 >= 64`)
            // fills 100% of WGP wave slots with L2-hot partials (leaving L3-resident `TinyLlama` `M=2048` untouched).
            let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
            let k_blk64 = b1.orig_k.div_ceil(64);
            // Short-K (`k_blk64 <= 32`) large-M (`>= 1024`, e.g. OLMoE `o_proj` `[2048, 2048]`)
            // Mode-A Draft saturates all CUs in 1 direct pass (`slices = 1`, `0` Pass-2 epilogue,
            // `0` extra barrier; leaves `K >= 4096` `Qwen3-8B` and small-M routers untouched).
            if is_subtractive_seven_octave_draft_eligible(ctx, weight, is_mode_a_draft)
                && n == 1
                && b1.orig_m >= 1024
                && k_blk64 <= 32
            {
                SplitKPlan {
                    slices: 1,
                    tiles_per_slice: k_blk64.max(1),
                    grid_m: b1.orig_m.div_ceil(SPLITK_TILE_STREAM_R_WG).max(1),
                    scratch_bytes: 0,
                }
            } else {
                let splitk_cus = if n == 1 && k_blk64 >= 64 && b1.orig_m >= 4096 {
                    if k_blk64 <= 64 {
                        ctx.estimated_compute_units().saturating_mul(2)
                    } else {
                        ctx.estimated_compute_units().saturating_mul(4)
                    }
                } else if n == 1 && k_blk64 >= 64 && b1.orig_m <= 1024 {
                    ctx.estimated_compute_units().saturating_mul(2)
                } else {
                    ctx.estimated_compute_units()
                };
                let cand = SplitKPlan::plan(
                    b1.orig_m,
                    n,
                    b1.orig_k,
                    SPLITK_TILE_STREAM_R_WG,
                    splitk_cus,
                    false,
                );
                if cand.scratch_bytes <= max_splitk_bytes {
                    cand
                } else {
                    SplitKPlan::plan(
                        b1.orig_m,
                        n,
                        b1.orig_k,
                        SPLITK_TILE_STREAM_R_WG,
                        ctx.estimated_compute_units(),
                        false,
                    )
                }
            }
        };
        pc.split_k_slices = splitk.slices;
        pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
        if splitk.is_active() {
            pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }

        let out_or_partials = if splitk.is_active() {
            BufferBinding::whole(&scratch.splitk_partials_buf)
        } else {
            out_bf16
        };
        if is_subtractive_seven_octave_draft_eligible(ctx, weight, is_mode_a_draft) {
            record_subtractive_seven_octave_draft_gemv(
                ctx,
                rec,
                weight,
                b1,
                BufferBinding::whole(&scratch.sliced_act_buf),
                bias_bf16,
                out_or_partials,
                &pc,
                splitk.grid_m,
                n,
            )?;
        } else {
            let has_int_dot = ctx_has_int_dot(ctx);
            let use_fast_fmt4 = has_int_dot
                && !is_mode_a_draft
                && weight.format_id == FormatId::Bf16Swar4Lane12OctDirect
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_6p4 = has_int_dot
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_USE_SWAR_4LANE) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_8p2_o1 = has_int_dot
                && is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) != 0
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0
                && ctx.base_spec.subgroup_size == 32;
            let use_fast_mode_b_6p4 = has_int_dot
                && !is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctDirect
                && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0
                && ctx.base_spec.subgroup_size == 32;
            let use_bitnest1r_draft = has_int_dot
                && is_mode_a_draft
                && weight.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft
                && b1.is_bitnest_1r()
                && ctx.base_spec.subgroup_size == 32;
            if use_bitnest1r_draft {
                pc.reserved_pad = b1.group_k_blocks();
            }
            let wg_8sg = clamp_wg_override(ctx, if splitk.tiles_per_slice >= 16 { 256 } else { 128 });
            let (shader, wg_override) = if use_bitnest1r_draft {
                let draft_shader = if n == 2 {
                    "gemv_bitnest1r_twin_n2_draft"
                } else {
                    "gemv_bf16_draft_bitnest1r"
                };
                (draft_shader, Some(wg_8sg))
            } else if use_fast_fmt4 {
                ("gemv_bf16_format4_swar", Some(wg_8sg))
            } else {
                match (
                    is_mode_a_draft,
                    use_fast_6p4,
                    use_fast_8p2_o1,
                    use_fast_mode_b_6p4,
                ) {
                    (true, true, _, _) => ("gemv_bf16_draft_mode_a_6p4", Some(wg_8sg)),
                    (false, true, _, _) => ("gemv_bf16_full_mode_a_6p4", Some(wg_8sg)),
                    (true, false, true, _) => ("funnel_pass1_draft_8p2_o1", Some(wg_8sg)),
                    (false, false, _, true) => ("moe_gemm_3d_bf16", Some(wg_8sg)),
                    (true, false, false, _) => ("gemv_bf16_draft", None),
                    (false, false, _, false) => ("gemv_bf16_full", None),
                }
            };
            let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_override)?;
            let bindings = [
                BufferBinding::whole(&weight.weight_buf1),
                w2_binding,
                BufferBinding::whole(&scratch.sliced_act_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_or_partials,
                ctx.dummy_binding(),
            ];
            rec.dispatch(&pipe, &bindings, &pc, splitk.grid_m, splitk.slices, n)?;
        }
        if splitk.is_active() {
            rec.compute_barrier();
            let red_pipe =
                ctx.load_pipeline("splitk_reduce_sticky_i64", NextGenLayoutKind::LayoutC, None)?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
    } else if use_bfp16_coop {
        // 1x-weight-read 4-pass BFP16 SINT8 CoopMat:
        //   - Wave32 16x16x16 Mode-A Format-1 SWAR: two-pass `gemm_bf16_mode_a_swar_coop` +
        //     `epilogue_mode_a_swar_cold_csr_rne` (gated strictly on `partials_buf` capacity).
        //   - Fallback (non-SWAR, non-Wave32, non-16x16x16, or large prefill exceeding `partials_buf`):
        //     single-pass `gemm_bf16_bfp16_coop` (+ optional Split-K + `splitk_reduce_sticky_i64`).
        let max_splitk_bytes = scratch.splitk_partials_buf.byte_len();
        let coop_workgroup_size = bfp16_coop_wg(ctx, n);
        let subgroups_per_workgroup = (coop_workgroup_size / 32).clamp(1, 8);
        let rows_per_workgroup = 16u32.saturating_mul(subgroups_per_workgroup);
        let grid_z = n.div_ceil(16);
        if use_subtractive_verify {
            let subtractive_coop_wg = subtractive_coop_wg_size(ctx);
            let subtractive_subgroups_per_wg =
                subtractive_coop_active_subgroups(ctx, subtractive_coop_wg);
            let wg_rows = if use_subtractive_coop {
                subtractive_coop_rows_per_wg(ctx, subtractive_coop_wg)
            } else {
                16
            };
            let standalone_workgroups_x = b1.orig_m.div_ceil(wg_rows).max(1);
            let weight_has_deep_bands = b1.has_deep_bands()
                && weight
                    .buf2_header
                    .as_ref()
                    .is_some_and(|h| h.has_deep_bands());
            let needs_separate_deep_pass = use_subtractive_coop && weight_has_deep_bands;
            let partials_binding = BufferBinding::whole(&scratch.splitk_partials_buf);
            let act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
            let splitk_plan = if use_subtractive_coop {
                plan_subtractive_seven_octave_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subtractive_subgroups_per_wg,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    needs_separate_deep_pass,
                    max_splitk_bytes,
                )
            } else {
                plan_subtractive_seven_octave_tier_bc_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            };
            if let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, _)) =
                splitk_plan
            {
                pc.split_k_slices = total_slices;
                pc.split_k_tiles_per_slice = tiles_per_slice;
                let mut sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                    &pc,
                    b1,
                    weight.buf2_header.as_ref(),
                );
                sub_pc.group_k_blocks = standalone_group_k_blocks;
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All
                        | VerifyStageFilter::Pass1GemmOnly
                        | VerifyStageFilter::Pass1APrimaryOnly
                        | VerifyStageFilter::Pass1BDeepOnly
                ) {
                    let job = SubtractiveVerifyJob {
                        weight,
                        act_binding,
                        act_meta_binding: scratch.nonfinite_indirect_slot_binding(0),
                        partials_binding,
                        base_push_constants: sub_pc,
                        primary_slices,
                        deep_slices,
                        total_slices,
                        tiles_per_slice,
                        group_k_blocks: standalone_group_k_blocks,
                        act_layout_mode: stage_a_act_layout_mode,
                        grid_x: standalone_workgroups_x,
                        use_coop: use_subtractive_coop,
                    };
                    record_subtractive_seven_octave_verify_jobs(
                        ctx,
                        rec,
                        scratch,
                        &[job],
                        n,
                        subtractive_coop_wg,
                    )?;
                    rec.compute_barrier();
                }
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    record_subtractive_seven_octave_epilogue(
                        ctx,
                        rec,
                        bias_bf16,
                        out_bf16,
                        partials_binding,
                        &pc,
                        n,
                        out_dtype,
                    )?;
                    if scratch.verify_stage_filter == VerifyStageFilter::All {
                        rec.compute_to_indirect_barrier();
                        record_subtractive_seven_octave_nonfinite_fixup(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            input_bf16,
                            act_binding,
                            out_bf16,
                            &sub_pc,
                            0,
                            u32::from(reset_nonfinite_indirect),
                        )?;
                        if reset_nonfinite_indirect {
                            scratch.clear_stage_a_cache();
                        }
                        if emit_trailing_barrier {
                            rec.compute_and_indirect_read_to_compute_barrier();
                        }
                    } else if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                }
                return Ok(());
            }

            // 256-row-aligned (`16` row-tiles) output-row-tile chunking fallback when an extreme
            // `M x N` prefill batch exceeds `splitk_partials_buf` (`Stage A` already ran once!).
            let min_slices = 1usize + usize::from(needs_separate_deep_pass);
            let bytes_per_row = min_slices
                .saturating_mul(n as usize)
                .saturating_mul(16)
                .max(1);
            let max_chunk_rows_usize = (max_splitk_bytes / bytes_per_row) & !255usize;
            if max_chunk_rows_usize < 256 {
                return Err(format!(
                    "SubtractiveSevenOctave Verify row-chunked partials ({} rows x {} tokens, min_slices={}) exceed splitk_partials_buf capacity ({} bytes) even for 256 rows",
                    b1.orig_m, n, min_slices, max_splitk_bytes
                ));
            }
            let max_chunk_rows = max_chunk_rows_usize.min(u32::MAX as usize) as u32;
            let num_blk64 = b1.orig_k.div_ceil(64).max(1);
            let num_groups_per_row = num_blk64.div_ceil(standalone_group_k_blocks).max(1);
            let has_non_primary_modes = b1.has_non_primary_modes();
            let mut row_start: u32 = 0;
            while row_start < b1.orig_m {
                let chunk_rows = (b1.orig_m - row_start).min(max_chunk_rows);
                let m_tile_base = row_start / 16;
                let chunk_workgroups_x = chunk_rows.div_ceil(wg_rows).max(1);
                let chunk_plan = if use_subtractive_coop {
                    plan_subtractive_seven_octave_split_k(
                        chunk_rows,
                        b1.orig_k,
                        n,
                        subtractive_subgroups_per_wg,
                        ctx.estimated_compute_units().max(1),
                        chunk_workgroups_x,
                        standalone_group_k_blocks,
                        needs_separate_deep_pass,
                        max_splitk_bytes,
                    )
                } else {
                    plan_subtractive_seven_octave_tier_bc_split_k(
                        chunk_rows,
                        b1.orig_k,
                        n,
                        ctx.estimated_compute_units().max(1),
                        chunk_workgroups_x,
                        standalone_group_k_blocks,
                        max_splitk_bytes,
                    )
                };
                let Some((primary_slices, deep_slices, total_slices, tiles_per_slice, _)) =
                    chunk_plan
                else {
                    return Err(format!(
                        "SubtractiveSevenOctave Verify row-chunk ({}..{} of {} rows x {} tokens) exceeds splitk_partials_buf capacity ({} bytes)",
                        row_start,
                        row_start + chunk_rows,
                        b1.orig_m,
                        n,
                        max_splitk_bytes
                    ));
                };
                let mut chunk_epilogue_pc = pc;
                chunk_epilogue_pc.m = chunk_rows;
                chunk_epilogue_pc.num_m_tiles = chunk_rows.div_ceil(16);
                chunk_epilogue_pc.split_k_slices = total_slices;
                chunk_epilogue_pc.split_k_tiles_per_slice = tiles_per_slice;
                let row_word_offset = if out_dtype == NextGenDtype::Fp32 {
                    row_start
                } else {
                    row_start / 2
                };
                if bias_bf16.is_some() {
                    chunk_epilogue_pc.bias_word_offset = chunk_epilogue_pc
                        .bias_word_offset
                        .saturating_add(row_word_offset);
                }
                let mut chunk_sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                    &chunk_epilogue_pc,
                    b1,
                    weight.buf2_header.as_ref(),
                );
                chunk_sub_pc.group_k_blocks = standalone_group_k_blocks;
                chunk_sub_pc.buf1_tile_off_u32 = chunk_sub_pc
                    .buf1_tile_off_u32
                    .saturating_add(m_tile_base.saturating_mul(num_blk64));
                if chunk_sub_pc.buf2_tile_off_u32 != WORD_OFFSET_ABSENT {
                    chunk_sub_pc.buf2_tile_off_u32 = chunk_sub_pc
                        .buf2_tile_off_u32
                        .saturating_add(m_tile_base.saturating_mul(num_blk64));
                }
                if has_non_primary_modes {
                    debug_assert_eq!(m_tile_base.saturating_mul(num_groups_per_row) % 16, 0);
                    chunk_sub_pc.aux_word_offset = chunk_sub_pc
                        .aux_word_offset
                        .saturating_add(m_tile_base.saturating_mul(num_groups_per_row) / 16);
                }
                if weight_has_deep_bands && chunk_sub_pc.deep_bands_dir_word_off != WORD_OFFSET_ABSENT {
                    chunk_sub_pc.deep_bands_dir_word_off = chunk_sub_pc
                        .deep_bands_dir_word_off
                        .saturating_add(m_tile_base.saturating_mul(2));
                }
                let row_byte_offset = (row_word_offset as u64) * 4;
                let chunk_out_binding = BufferBinding {
                    buffer: out_bf16.buffer,
                    offset: out_bf16.offset.saturating_add(row_byte_offset),
                    range: if out_bf16.range == VK_WHOLE_SIZE {
                        VK_WHOLE_SIZE
                    } else {
                        out_bf16.range.saturating_sub(row_byte_offset)
                    },
                };
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All
                        | VerifyStageFilter::Pass1GemmOnly
                        | VerifyStageFilter::Pass1APrimaryOnly
                        | VerifyStageFilter::Pass1BDeepOnly
                ) {
                    let job = SubtractiveVerifyJob {
                        weight,
                        act_binding,
                        act_meta_binding: scratch.nonfinite_indirect_slot_binding(0),
                        partials_binding,
                        base_push_constants: chunk_sub_pc,
                        primary_slices,
                        deep_slices,
                        total_slices,
                        tiles_per_slice,
                        group_k_blocks: standalone_group_k_blocks,
                        act_layout_mode: stage_a_act_layout_mode,
                        grid_x: chunk_workgroups_x,
                        use_coop: use_subtractive_coop,
                    };
                    record_subtractive_seven_octave_verify_jobs(
                        ctx,
                        rec,
                        scratch,
                        &[job],
                        n,
                        subtractive_coop_wg,
                    )?;
                    rec.compute_barrier();
                }
                let next_row_start = row_start.saturating_add(chunk_rows);
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    record_subtractive_seven_octave_epilogue(
                        ctx,
                        rec,
                        bias_bf16,
                        chunk_out_binding,
                        partials_binding,
                        &chunk_epilogue_pc,
                        n,
                        out_dtype,
                    )?;
                    if next_row_start < b1.orig_m {
                        rec.compute_barrier();
                    } else if scratch.verify_stage_filter == VerifyStageFilter::All {
                        rec.compute_to_indirect_barrier();
                        let mut full_sub_pc =
                            SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
                                &pc,
                                b1,
                                weight.buf2_header.as_ref(),
                            );
                        full_sub_pc.group_k_blocks = standalone_group_k_blocks;
                        record_subtractive_seven_octave_nonfinite_fixup(
                            ctx,
                            rec,
                            scratch,
                            weight,
                            input_bf16,
                            act_binding,
                            out_bf16,
                            &full_sub_pc,
                            0,
                            u32::from(reset_nonfinite_indirect),
                        )?;
                        if reset_nonfinite_indirect {
                            scratch.clear_stage_a_cache();
                        }
                        if emit_trailing_barrier {
                            rec.compute_and_indirect_read_to_compute_barrier();
                        }
                    } else if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                }
                row_start = next_row_start;
            }
            return Ok(());
        }
        if use_bitnest1r_coop || is_mode_a_swar_coop_eligible(ctx, weight) {
            let standalone_workgroups_x = b1.orig_m.div_ceil(rows_per_workgroup).max(1);
            let splitk_plan_opt = if use_bitnest1r_coop {
                plan_bitnest1r_coop_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subgroups_per_workgroup,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            } else {
                plan_mode_a_swar_coop_split_k(
                    b1.orig_m,
                    b1.orig_k,
                    n,
                    subgroups_per_workgroup,
                    ctx.estimated_compute_units().max(1),
                    standalone_workgroups_x,
                    standalone_group_k_blocks,
                    max_splitk_bytes,
                )
            };
            if let Some((split_k_slices, tiles_per_slice, _)) = splitk_plan_opt {
                pc.split_k_slices = split_k_slices;
                pc.split_k_tiles_per_slice = tiles_per_slice;
                pc.reserved_pad = standalone_group_k_blocks;
                if split_k_slices > 1 {
                    pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                }
                let pass1_shader_name = if use_bitnest1r_coop {
                    pc.flags |=
                        (stage_a_act_layout_mode & 0x3) << PC_FLAG_ACT_LAYOUT_MODE_SHIFT;
                    select_bitnest1r_verify_shader(stage_a_act_layout_mode)
                } else {
                    "gemm_bf16_mode_a_swar_coop"
                };
                let pass1_pipe = ctx.load_pipeline(
                    pass1_shader_name,
                    NextGenLayoutKind::LayoutB,
                    Some(coop_workgroup_size),
                )?;
                let partials_binding = BufferBinding::whole(&scratch.splitk_partials_buf);
                let act_binding = BufferBinding::whole(&scratch.sliced_act_buf);
                let pass1_bindings = [
                    BufferBinding::whole(&weight.weight_buf1),
                    w2_binding,
                    act_binding,
                    bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                    partials_binding,
                    ctx.dummy_binding(),
                ];
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass1GemmOnly
                ) {
                    rec.dispatch(
                        &pass1_pipe,
                        &pass1_bindings,
                        &pc,
                        standalone_workgroups_x,
                        split_k_slices,
                        grid_z,
                    )?;
                    rec.compute_barrier();
                }
                if matches!(
                    scratch.verify_stage_filter,
                    VerifyStageFilter::All | VerifyStageFilter::Pass2EpilogueOnly
                ) {
                    record_mode_a_swar_coop_epilogue(
                        ctx,
                        rec,
                        weight,
                        act_binding,
                        bias_bf16,
                        out_bf16,
                        partials_binding,
                        &pc,
                        n,
                    )?;
                    if emit_trailing_barrier {
                        rec.compute_barrier();
                    }
                }
                return Ok(());
            } else if use_bitnest1r_coop {
                return Err(format!(
                    "BitNest-1R Verify partials ({} rows x {} tokens) exceed splitk_partials_buf capacity ({} bytes)",
                    b1.orig_m, n, max_splitk_bytes
                ));
            }
        }
        let raw_splitk = if n <= 16 && !force_no_splitk {
            SplitKPlan::plan(
                b1.orig_m,
                n.min(4),
                b1.orig_k,
                SPLITK_TILE_STREAM_R_WG,
                ctx.estimated_compute_units(),
                false,
            )
        } else {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(16),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        };
        let needed_bytes = (n as usize)
            .saturating_mul(b1.orig_m as usize)
            .saturating_mul(raw_splitk.slices as usize)
            .saturating_mul(16);
        let splitk = if raw_splitk.is_active() && needed_bytes <= max_splitk_bytes {
            raw_splitk
        } else {
            SplitKPlan {
                grid_m: b1.orig_m.div_ceil(16),
                slices: 1,
                tiles_per_slice: b1.orig_k.div_ceil(64),
                scratch_bytes: 0,
            }
        };
        pc.split_k_slices = splitk.slices;
        pc.split_k_tiles_per_slice = splitk.tiles_per_slice;
        if splitk.is_active() {
            pc.flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        }
        let pipe = ctx.load_pipeline(
            "gemm_bf16_bfp16_coop",
            NextGenLayoutKind::LayoutB,
            Some(coop_workgroup_size),
        )?;
        let out_or_partials = if splitk.is_active() {
            BufferBinding::whole(&scratch.splitk_partials_buf)
        } else {
            out_bf16
        };
        let bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            w2_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
            out_or_partials,
            ctx.dummy_binding(),
        ];
        let grid_x = b1.orig_m.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, grid_x, splitk.slices, grid_z)?;
        if splitk.is_active() {
            rec.compute_barrier();
            let red_pipe =
                ctx.load_pipeline("splitk_reduce_sticky_i64", NextGenLayoutKind::LayoutC, None)?;
            let red_bindings = [
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
                out_bf16,
            ];
            let lx = ctx.base_spec.local_size_x.max(64);
            let items = if out_dtype == NextGenDtype::Fp32 {
                b1.orig_m
            } else {
                b1.orig_m.div_ceil(2)
            };
            rec.dispatch(&red_pipe, &red_bindings, &pc, items.div_ceil(lx), n, 1)?;
            if emit_trailing_barrier {
                rec.compute_barrier();
            }
        } else if emit_trailing_barrier {
            rec.compute_barrier();
        }
    } else {
        // Unified 3-pass SINT8 Karatsuba CoopMat handles Verify (N in {3,5,7}) & Prefill (N >= 8):
        // unpacks Tier-2 ONCE into LDS and runs hardware v_wmma_i32_16x16x16_iu8 across all N tokens
        // in parallel for A0/A1/A2 (WG=128, N_TILE=16, 16 Wave32s/SIMD).
        let pipe = ctx.load_pipeline(
            "gemm_bf16_karatsuba_coop",
            NextGenLayoutKind::LayoutB,
            Some(128),
        )?;
        let bindings = [
            BufferBinding::whole(&weight.weight_buf1),
            w2_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            bias_bf16.unwrap_or_else(|| ctx.dummy_binding()),
            out_bf16,
            ctx.dummy_binding(),
        ];
        let gx = b1.orig_m.div_ceil(16);
        let gy = n.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, gx, gy, 1)?;
        if emit_trailing_barrier {
            rec.compute_barrier();
        }
    }

    Ok(())
}

/// Record `moe_pack_routes_bf16.comp` (`Layout B`, `local_size_x = 64`):
/// reads `topk_ids [N * top_k]` (`b0`) and `topk_vals_f32 [N * top_k]` (`b1`),
/// writes packed `[0..2A) aux_gate_up | [2A..4A) aux_down | [4A..4A+ceil(A/2)) router_weights_bf16`
/// into `packed_routes_out` (`b4`), where `A = n_tokens * top_k` (`0` host syncs, `0` floats).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_pack_routes_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    topk_ids: BufferBinding,
    topk_vals_f32: BufferBinding,
    packed_routes_out: BufferBinding,
    n_tokens: u32,
    top_k: u32,
) -> Result<(), String> {
    let pipe = ctx.load_pipeline("moe_pack_routes_bf16", NextGenLayoutKind::LayoutB, Some(64))?;
    let mut pc = MatrixPushConstants::default();
    pc.n = n_tokens;
    pc.k = top_k;
    if top_k >= 2 {
        let (mul, shift) = compute_umul_hi_recip(top_k);
        pc.recip_num_blk64_mul = mul;
        pc.recip_num_blk64_shift = shift;
    }
    let bindings = [
        topk_ids,
        topk_vals_f32,
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        packed_routes_out,
        ctx.dummy_binding(),
    ];
    let assignments = n_tokens.saturating_mul(top_k).max(1);
    rec.dispatch(&pipe, &bindings, &pc, assignments.div_ceil(64), 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `moe_group_routes_bf16.comp` (`Layout B`, single `WG = 64`) to pack `{act_tok, eid}`
/// routed assignments into expert-grouped `<= 16`-token `CoopMat` tile descriptors in
/// `scratch.moe_grouped_routes_buf` (`0` host syncs!). Returns `max_groups`.
pub(crate) fn record_moe_group_routes_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
) -> Result<u32, String> {
    record_moe_group_routes_bf16_with_cap_shift(
        ctx,
        rec,
        scratch,
        aux_routing_buf,
        aux_word_offset,
        num_experts,
        n_assignments,
        4,
    )
}

/// Record `moe_group_routes_bf16.comp` with `<= 4`-token expert groups (`pc.flags = 2`),
/// guaranteeing `valid_token_count <= 4` across both `gate/up` and `down` projections for all `N`
/// (`dual_window_coop` `SLOT_CAP=2` + `deep_bands_mad` `Pre=26`).
pub(crate) fn record_moe_group_routes_bf16_cap4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
) -> Result<u32, String> {
    record_moe_group_routes_bf16_with_cap_shift(
        ctx,
        rec,
        scratch,
        aux_routing_buf,
        aux_word_offset,
        num_experts,
        n_assignments,
        2,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_moe_group_routes_bf16_with_cap_shift(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    num_experts: u32,
    n_assignments: u32,
    group_cap_shift: u32,
) -> Result<u32, String> {
    let shift = group_cap_shift.clamp(2, 4);
    let max_groups = n_assignments
        .min(num_experts.saturating_add(n_assignments >> shift))
        .max(1);
    let pipe = ctx.load_pipeline("moe_group_routes_bf16", NextGenLayoutKind::LayoutB, Some(64))?;
    let mut pc = MatrixPushConstants::default();
    pc.m = max_groups;
    pc.n = n_assignments;
    pc.num_experts_or_survivors = num_experts;
    pc.aux_word_offset = aux_word_offset;
    pc.flags = match shift {
        2 => 2,
        3 => 1,
        _ => 0,
    };
    let bindings = [
        aux_routing_buf,
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        BufferBinding::whole(&scratch.moe_grouped_routes_buf),
        ctx.dummy_binding(),
    ];
    rec.dispatch(&pipe, &bindings, &pc, 1, 1, 1)?;
    rec.compute_barrier();
    Ok(max_groups)
}

/// True when a `3D [E, M, K]` MoE slab should execute on batched `N > 1` `CoopMat`
/// (`moe_group_routes_bf16` + `moe_gemm_3d_bf16_coop`) per `§4.3.1 L154`.
fn can_use_batched_moe_coop(
    ctx: &NextGenVulkanContext,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    b1: &crate::next_gen_runtime::abi::Buffer1Header,
    n_input_tokens: u32,
    n_assignments: u32,
) -> bool {
    if weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || b1.is_subtractive_seven_octave()
    {
        return can_use_subtractive_seven_octave_moe_coop(
            ctx,
            weight_slab,
            b1,
            n_input_tokens,
            n_assignments,
        );
    }
    // Only batch when multiple tokens share experts (`gate`/`up`: `n_input_tokens > 1 && n_input_tokens < n_assignments`,
    // `down`: `n_assignments >= 16` so `N = 1` `top_k = 8` stays on fast `moe_gemm_3d_bf16` GEMV!).
    let is_batched = n_input_tokens > 1 && (n_input_tokens < n_assignments || n_assignments >= 16);
    if !is_batched
        || !ctx_has_coop_mat(ctx)
        || !ctx_has_int_dot(ctx)
        || ctx.base_spec.cm_m != 16
        || ctx.base_spec.cm_n != 16
        || ctx.base_spec.cm_k < 16
    {
        return false;
    }
    if b1.num_experts == 0 || b1.num_experts > 512 {
        return false;
    }
    let is_supported_fmt = weight_slab.format_id == FormatId::Bf16Swar4Lane12OctDirect
        || (weight_slab.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0);
    if !is_supported_fmt {
        return false;
    }
    let max_groups = n_assignments
        .min(b1.num_experts.saturating_add(n_assignments >> 4))
        .max(1);
    let req_bytes = ((3 * max_groups + 2 * n_assignments) as usize) * 4;
    req_bytes <= scratch.moe_grouped_routes_buf.byte_len
}

/// Record a `3D [E, M, K]` MoE projection (`moe_gemm_3d_bf16.comp` / `moe_gemm_3d_bf16_coop.comp`,
/// `Layout B`) using pre-routed `{act_tok, expert_id}` pairs in `aux_routing_buf`.
///
/// `n_input_tokens` is the number of distinct input rows in `input_bf16` (e.g. `N` for `gate`/`up`,
/// `N * top_k` for `down`), while `n_assignments` is `N * top_k`.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_moe_3d_bf16_mode(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_input_tokens,
        n_assignments,
        false,
        out_dtype,
    )
}

/// Record a single `3D` MoE slab projection with explicit `is_mode_a_draft` selection.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_mode(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_moe_3d_bf16_impl(
        ctx,
        rec,
        scratch,
        weight_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_input_tokens,
        n_assignments,
        is_mode_a_draft,
        out_dtype,
        None,
        true,
    )
}

/// Record `{gate_slab, up_slab}` 3D MoE sibling projections concurrently with a single shared
/// Stage-A barrier (and single shared `moe_group_routes_bf16` when batched on `CoopMat`)
/// plus a single trailing compute barrier when both slabs share shift/mode.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_pair(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out_bf16: BufferBinding,
    up_out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_moe_3d_bf16_pair_mode(
        ctx,
        rec,
        scratch,
        gate_slab,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        up_out_bf16,
        n_input_tokens,
        n_assignments,
        false,
        out_dtype,
    )
}

/// Record `{gate_slab, up_slab}` 3D MoE sibling projections concurrently with explicit
/// `is_mode_a_draft` selection (`Buffer 1`-only Draft vs exact full Verify/Direct).
#[allow(clippy::too_many_arguments)]
pub fn record_moe_3d_bf16_pair_mode(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    gate_slab: &LoadedNextGenWeight,
    up_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    gate_out_bf16: BufferBinding,
    up_out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let gate_is_subtractive = gate_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || gate_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    let up_is_subtractive = up_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || up_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave());
    if gate_is_subtractive && up_is_subtractive {
        if is_mode_a_draft {
            return record_subtractive_seven_octave_moe_3d_draft_pair(
                ctx,
                rec,
                scratch,
                gate_slab,
                up_slab,
                input_bf16,
                aux_routing_buf,
                aux_word_offset,
                gate_out_bf16,
                up_out_bf16,
                n_input_tokens,
                n_assignments,
                out_dtype,
            );
        }
        return record_subtractive_seven_octave_moe_3d_pair(
            ctx,
            rec,
            scratch,
            gate_slab,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
        );
    }

    let same_shift = gate_slab.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer)
        == up_slab.column_shift_buf.as_deref().map(|b| BufferBinding::whole(b).buffer);
    let both_pass = gate_slab.format_id == FormatId::Passthrough
        && up_slab.format_id == FormatId::Passthrough;
    let both_quant = !gate_is_subtractive
        && !up_is_subtractive
        && gate_slab.format_id != FormatId::Passthrough
        && up_slab.format_id != FormatId::Passthrough
        && same_shift
        && gate_slab.buf1_header.as_ref().map(|h| h.orig_k)
            == up_slab.buf1_header.as_ref().map(|h| h.orig_k);

    if both_pass || both_quant {
        let mut shared_max_groups = None;
        if both_quant {
            let b1 = gate_slab
                .buf1_header
                .as_ref()
                .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", gate_slab.logical_name))?;
            let shift_binding = gate_slab
                .column_shift_buf
                .as_deref()
                .map(BufferBinding::whole);
            let _ = record_stage_a_bf16(
                ctx,
                rec,
                scratch,
                input_bf16,
                shift_binding,
                n_input_tokens,
                b1.orig_k,
                false,
                false,
            )?;
            let up_b1 = up_slab
                .buf1_header
                .as_ref()
                .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", up_slab.logical_name))?;
            if can_use_batched_moe_coop(ctx, scratch, gate_slab, b1, n_input_tokens, n_assignments)
                && can_use_batched_moe_coop(ctx, scratch, up_slab, up_b1, n_input_tokens, n_assignments)
                && b1.num_experts == up_b1.num_experts
            {
                shared_max_groups = Some(record_moe_group_routes_bf16(
                    ctx,
                    rec,
                    scratch,
                    aux_routing_buf,
                    aux_word_offset,
                    b1.num_experts,
                    n_assignments,
                )?);
            }
        }
        record_moe_3d_bf16_impl(
            ctx,
            rec,
            scratch,
            gate_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            n_input_tokens,
            n_assignments,
            is_mode_a_draft,
            out_dtype,
            shared_max_groups,
            false,
        )?;
        record_moe_3d_bf16_impl(
            ctx,
            rec,
            scratch,
            up_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            up_out_bf16,
            n_input_tokens,
            n_assignments,
            is_mode_a_draft,
            out_dtype,
            shared_max_groups,
            false,
        )?;
        rec.compute_barrier();
        return Ok(());
    }

    record_moe_3d_bf16_mode(
        ctx,
        rec,
        scratch,
        gate_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        gate_out_bf16,
        n_input_tokens,
        n_assignments,
        is_mode_a_draft,
        out_dtype,
    )?;
    record_moe_3d_bf16_mode(
        ctx,
        rec,
        scratch,
        up_slab,
        input_bf16,
        aux_routing_buf,
        aux_word_offset,
        up_out_bf16,
        n_input_tokens,
        n_assignments,
        is_mode_a_draft,
        out_dtype,
    )
}

#[allow(clippy::too_many_arguments)]
fn record_moe_3d_bf16_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    input_bf16: BufferBinding,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_input_tokens: u32,
    n_assignments: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
    pre_grouped_max_groups: Option<u32>,
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    if weight_slab.format_id == FormatId::Passthrough {
        let m = weight_slab
            .orig_shape
            .get(1)
            .copied()
            .ok_or_else(|| {
                format!(
                    "passthrough 3D MoE slab {} must have shape [E, M, K], got {:?}",
                    weight_slab.logical_name, weight_slab.orig_shape
                )
            })? as u32;
        let k = weight_slab
            .orig_shape
            .get(2)
            .copied()
            .ok_or_else(|| {
                format!(
                    "passthrough 3D MoE slab {} must have shape [E, M, K], got {:?}",
                    weight_slab.logical_name, weight_slab.orig_shape
                )
            })? as u32;
        let is_fp32_out = out_dtype == NextGenDtype::Fp32;
        let pipe = ctx.load_pipeline(
            "moe_gemm_3d_bf16_passthrough",
            NextGenLayoutKind::LayoutB,
            Some(clamp_wg_override(ctx, 256)),
        )?;
        let mut pc = MatrixPushConstants::default();
        pc.m = m;
        pc.n = n_assignments;
        pc.k = k;
        pc.num_blk64 = k.div_ceil(64);
        pc.num_m_tiles = m.div_ceil(16);
        pc.aux_word_offset = aux_word_offset;
        pc.out_row_stride_u32 = if is_fp32_out { m } else { m.div_ceil(2) };
        pc.flags = out_dtype.as_u32() | (NextGenDtype::Bf16.as_u32() << 4) | PC_FLAG_IS_MOE_3D;
        let bindings = [
            BufferBinding::whole(&weight_slab.weight_buf1),
            ctx.dummy_binding(),
            input_bf16,
            ctx.dummy_binding(),
            out_bf16,
            aux_routing_buf,
        ];
        rec.dispatch(&pipe, &bindings, &pc, pc.num_m_tiles, 1, n_assignments)?;
        if emit_trailing_barrier {
            rec.compute_barrier();
        }
        return Ok(());
    }

    if weight_slab.format_id == FormatId::Bf16SubtractiveSevenOctave
        || weight_slab
            .buf1_header
            .as_ref()
            .is_some_and(|h| h.is_subtractive_seven_octave())
    {
        if is_mode_a_draft {
            return record_subtractive_seven_octave_moe_3d_draft(
                ctx,
                rec,
                scratch,
                weight_slab,
                input_bf16,
                aux_routing_buf,
                aux_word_offset,
                out_bf16,
                n_input_tokens,
                n_assignments,
                out_dtype,
                emit_trailing_barrier,
            );
        }
        return record_subtractive_seven_octave_moe_3d(
            ctx,
            rec,
            scratch,
            weight_slab,
            input_bf16,
            aux_routing_buf,
            aux_word_offset,
            out_bf16,
            n_input_tokens,
            n_assignments,
            out_dtype,
            emit_trailing_barrier,
        );
    }

    let b1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", weight_slab.logical_name))?;
    let shift_binding = weight_slab
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);

    let (act_b1_off, act_xt_off) = record_stage_a_bf16(
        ctx,
        rec,
        scratch,
        input_bf16,
        shift_binding,
        n_input_tokens,
        b1.orig_k,
        false,
        false,
    )?;

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        None,
        n_assignments,
        NextGenDtype::Bf16,
        out_dtype,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    pc.aux_word_offset = aux_word_offset;
    pc.flags |= PC_FLAG_IS_MOE_3D;

    // Batched `N > 1` 3D MoE `CoopMat` (`§4.3.1 L154`): expert-group tokens via `moe_group_routes_bf16`
    // and dispatch `moe_gemm_3d_bf16_coop` (`1x` expert weight read per <= 16 tokens!).
    let coop_max_groups = if let Some(mg) = pre_grouped_max_groups {
        Some(mg)
    } else if can_use_batched_moe_coop(ctx, scratch, weight_slab, b1, n_input_tokens, n_assignments) {
        Some(record_moe_group_routes_bf16(
            ctx,
            rec,
            scratch,
            aux_routing_buf,
            aux_word_offset,
            b1.num_experts,
            n_assignments,
        )?)
    } else {
        None
    };
    if let Some(max_groups) = coop_max_groups {
        pc.num_experts_or_survivors = max_groups;
        pc.aux_word_offset = 0;
        let pipe = ctx.load_pipeline("moe_gemm_3d_bf16_coop", NextGenLayoutKind::LayoutB, Some(128))?;
        let bindings = [
            BufferBinding::whole(&weight_slab.weight_buf1),
            ctx.dummy_binding(),
            BufferBinding::whole(&scratch.sliced_act_buf),
            ctx.dummy_binding(),
            out_bf16,
            BufferBinding::whole(&scratch.moe_grouped_routes_buf),
        ];
        let gx = b1.orig_m.div_ceil(16);
        rec.dispatch(&pipe, &bindings, &pc, gx, 1, max_groups)?;
        if emit_trailing_barrier {
            rec.compute_barrier();
        }
        return Ok(());
    }

    // Single-token `N = 1` 3D MoE dispatch: Format 4 (`gemv_bf16_format4_swar`),
    // Format 2 (`moe_gemm_3d_bf16`) on Wave32 (`WG=256` when `num_blk64 >= 8`), or subgroup-agnostic fallback.
    let moe_wg = clamp_wg_override(ctx, if b1.orig_k.div_ceil(64) >= 16 { 256 } else { 128 });
    let has_int_dot = ctx_has_int_dot(ctx);
    let use_fast_moe_fmt4 = has_int_dot
        && ctx.base_spec.subgroup_size == 32
        && weight_slab.format_id == FormatId::Bf16Swar4Lane12OctDirect;
    let use_fast_moe_6p4 = has_int_dot
        && ctx.base_spec.subgroup_size == 32
        && weight_slab.format_id == FormatId::Bf16ChainedPopcount12OctDirect
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) == 0;
    let (shader, wg_override) = if use_fast_moe_fmt4 {
        ("gemv_bf16_format4_swar", Some(moe_wg))
    } else if use_fast_moe_6p4 {
        ("moe_gemm_3d_bf16", Some(moe_wg))
    } else {
        ("gemv_bf16_full", None)
    };
    let pipe = ctx.load_pipeline(shader, NextGenLayoutKind::LayoutB, wg_override)?;
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        ctx.dummy_binding(),
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        out_bf16,
        aux_routing_buf,
    ];
    // Grid: (num_m_tiles, split_k_slices=1, num_assignments).
    let gx = b1.orig_m.div_ceil(16);
    rec.dispatch(&pipe, &bindings, &pc, gx, 1, n_assignments)?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record `moe_combine_sticky_i64.comp` (`Layout B`) combining `top_k` routed expert outputs
/// (plus optional `shared_expert` output) into `out_bf16` via single-step `StickyAccI64 -> RNE`.
#[allow(clippy::too_many_arguments)]
pub fn record_moe_combine_sticky_i64(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    expert_outputs_bf16: BufferBinding,
    shared_expert_bf16: Option<BufferBinding>,
    router_weights_bf16: BufferBinding,
    out_bf16: BufferBinding,
    n_tokens: u32,
    hidden_size: u32,
    top_k: u32,
) -> Result<(), String> {
    // Core Rule 14 (ACCUMULATOR_WIDTH_REFERENCE.md §3.1): OLMoE / bounded top_k <= 8 uses StickyAccI32
    // (0 i64 over-promotion) when no shared expert is present; larger top_k / shared expert uses StickyAccI64.
    let combine_shader = if top_k <= 8 && shared_expert_bf16.is_none() {
        "moe_combine_sticky_i32"
    } else {
        "moe_combine_sticky_i64"
    };
    let pipe = ctx.load_pipeline(combine_shader, NextGenLayoutKind::LayoutB, None)?;
    let mut pc = MatrixPushConstants::default();
    pc.m = hidden_size;
    pc.n = n_tokens;
    pc.num_experts_or_survivors = top_k;
    pc.out_row_stride_u32 = hidden_size.div_ceil(2);
    if shared_expert_bf16.is_some() {
        pc.flags |= PC_FLAG_HAS_BIAS;
    }
    let bindings = [
        expert_outputs_bf16,
        shared_expert_bf16.unwrap_or_else(|| ctx.dummy_binding()),
        router_weights_bf16,
        ctx.dummy_binding(),
        out_bf16,
        ctx.dummy_binding(),
    ];
    let lx = ctx.base_spec.local_size_x.max(64);
    rec.dispatch(
        &pipe,
        &bindings,
        &pc,
        pc.out_row_stride_u32.div_ceil(lx),
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mode_a_swar_coop_split_k_saturates_r9700_compute_units() {
        let max_partials_bytes = 16 * 1024 * 1024;
        let subgroups_per_workgroup = 8u32;
        let r9700_compute_units = 64u32;

        // Qwen3-8B concurrent {Q, K, V} (48 combined WGs, K=4096 -> 64 blk64):
        // single-wave floor 256/48=5 -> exact divisor S=4 (192 WGs, exact 16 tiles/slice, 0 tail).
        let (qkv_slices, qkv_tiles, qkv_query_bytes) = plan_mode_a_swar_coop_split_k(
            4096,
            4096,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            48,
            1,
            max_partials_bytes,
        )
        .expect("Qwen3-8B concurrent QKV should use single-wave Split-K=4");
        assert_eq!((qkv_slices, qkv_tiles, qkv_query_bytes), (4, 16, 4 * 1024 * 1024));

        // Qwen3-8B standalone output/down projection (4096 rows, 4096 cols, 16 tokens):
        // 32 workgroups/slice -> 8 slices (256 workgroups = exact 2,048 Wave32s).
        let (output_slices, output_tiles, output_bytes) = plan_mode_a_swar_coop_split_k(
            4096,
            4096,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            32,
            1,
            max_partials_bytes,
        )
        .expect("Qwen3-8B output projection should use Split-K=8");
        assert_eq!((output_slices, output_tiles, output_bytes), (8, 8, 8 * 1024 * 1024));

        // Qwen3-8B concurrent gate+up projections (12288 rows each, 4096 cols, 16 tokens):
        // 192 combined workgroups -> S=1 single-wave (192 WGs, 0 2nd-wave tail, 3 MiB each = 6 MiB total).
        let (gate_slices, gate_tiles, gate_bytes) = plan_mode_a_swar_coop_split_k(
            12288,
            4096,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            192,
            1,
            max_partials_bytes,
        )
        .expect("Qwen3-8B concurrent gate/up should use single-wave S=1");
        assert_eq!((gate_slices, gate_tiles, gate_bytes), (1, 64, 3 * 1024 * 1024));
        assert!(gate_bytes * 2 <= max_partials_bytes);

        // TinyLlama-1.1B concurrent gate+up projections (5632 rows each, 2048 cols, 16 tokens):
        // 88 combined workgroups -> S=2 single-wave (176 WGs, exact 16 tiles/slice, 0 tail).
        let (tiny_gate_slices, tiny_gate_tiles, tiny_gate_bytes) = plan_mode_a_swar_coop_split_k(
            5632,
            2048,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            88,
            1,
            max_partials_bytes,
        )
        .expect("TinyLlama concurrent gate/up should use single-wave Split-K=2");
        assert_eq!((tiny_gate_slices, tiny_gate_tiles), (2, 16));
        assert!(tiny_gate_bytes * 2 <= max_partials_bytes);

        // TinyLlama-1.1B down projection (2048 rows, 5632 cols -> 88 blk64, 16 tokens):
        // 6 tiles/slice -> ceil(88/6) = 15 active slices (240 WGs, 0 empty trailing slice).
        let (tiny_down_slices, tiny_down_tiles, _) = plan_mode_a_swar_coop_split_k(
            2048,
            5632,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            16,
            1,
            max_partials_bytes,
        )
        .expect("TinyLlama down projection should use 15 active Split-K slices");
        assert_eq!((tiny_down_slices, tiny_down_tiles), (15, 6));

        // Super-block G alignment: Qwen3-8B down_proj (num_blk64=192) at G=16 -> S=6, tiles=32;
        // at G=64 -> S=3, tiles=64; ragged 145x1090 (num_blk64=18) at G=8 -> S=3, tiles=8.
        let (down_g16_slices, down_g16_tiles, _) = plan_mode_a_swar_coop_split_k(
            4096,
            12288,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            32,
            16,
            max_partials_bytes,
        )
        .expect("Qwen3-8B down_proj at G=16 should align tiles_per_slice");
        assert_eq!((down_g16_slices, down_g16_tiles), (6, 32));
        assert_eq!(down_g16_tiles % 16, 0);

        let (down_g64_slices, down_g64_tiles, _) = plan_mode_a_swar_coop_split_k(
            4096,
            12288,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            32,
            64,
            max_partials_bytes,
        )
        .expect("Qwen3-8B down_proj at G=64 should align tiles_per_slice");
        assert_eq!((down_g64_slices, down_g64_tiles), (3, 64));
        assert_eq!(down_g64_tiles % 64, 0);

        let (ragged_g8_slices, ragged_g8_tiles, _) = plan_mode_a_swar_coop_split_k(
            145,
            1090,
            16,
            subgroups_per_workgroup,
            r9700_compute_units,
            2,
            8,
            max_partials_bytes,
        )
        .expect("Ragged 145x1090 at G=8 should align tiles_per_slice");
        assert_eq!((ragged_g8_slices, ragged_g8_tiles), (3, 8));
        assert_eq!(ragged_g8_tiles % 8, 0);

        // Large prefill already saturating >= 256 workgroups (12288 rows, 64 tokens -> 384 WGs):
        // returns None so caller routes directly to single-pass gemm_bf16_bfp16_coop.
        assert_eq!(
            plan_mode_a_swar_coop_split_k(
                12288,
                4096,
                64,
                subgroups_per_workgroup,
                r9700_compute_units,
                96,
                1,
                max_partials_bytes,
            ),
            None
        );
    }

    #[test]
    fn test_resolve_effective_group_k_blocks_respects_header_and_override() {
        // Automatic per-tensor header G (no env var): uses header_group_k_blocks directly.
        assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, None), 16);
        assert_eq!(resolve_effective_group_k_blocks_with_override(8, 32, None), 8);
        assert_eq!(resolve_effective_group_k_blocks_with_override(1, 64, None), 1);

        // Explicit override clamps strictly <= header_group_k_blocks and stays a power-of-2 divisor.
        assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, Some(4)), 4);
        assert_eq!(resolve_effective_group_k_blocks_with_override(16, 64, Some(64)), 16);
        assert_eq!(resolve_effective_group_k_blocks_with_override(1, 64, Some(16)), 1);
        assert_eq!(resolve_effective_group_k_blocks_with_override(8, 64, Some(3)), 8);
    }

    #[test]
    fn test_bitnest1r_regime_layout_mode_and_shader_selection() {
        for token_count in [1u32, 2, 4] {
            let mode = select_bitnest1r_act_layout_mode(token_count);
            assert_eq!(mode, ACT_LAYOUT_MODE_TRIPLE_COLPACKED_A0_A1_A2);
            assert_eq!(
                select_bitnest1r_verify_shader(mode),
                "gemm_bitnest1r_colpacked_a0a1a2_verify_coop"
            );
        }
        for token_count in [5u32, 6, 8] {
            let mode = select_bitnest1r_act_layout_mode(token_count);
            assert_eq!(mode, ACT_LAYOUT_MODE_DUAL_COLPACKED_A0_A1);
            assert_eq!(
                select_bitnest1r_verify_shader(mode),
                "gemm_bitnest1r_colpacked_a0a1_verify_coop"
            );
        }
        for token_count in [9u32, 12, 16] {
            let mode = select_bitnest1r_act_layout_mode(token_count);
            assert_eq!(mode, ACT_LAYOUT_MODE_STANDARD_A0_A1);
            assert_eq!(
                select_bitnest1r_verify_shader(mode),
                "gemm_bitnest1r_n16_verify_coop"
            );
        }
        // Qwen3-8B lm_head (M=151,936, K=4,096 -> 1,187 WGs >= 256) MUST return S=1 under BitNest-1R
        // instead of falling through to legacy gemm_bf16_bfp16_coop.
        let lm_head_max_partials = 40 * 1024 * 1024;
        let (lm_slices, lm_tiles, lm_bytes) = plan_bitnest1r_coop_split_k(
            151_936,
            4096,
            16,
            8,
            64,
            151_936u32.div_ceil(128),
            2,
            lm_head_max_partials,
        )
        .expect("Qwen3-8B BitNest-1R lm_head N=16 must plan S=1 within 40 MiB");
        assert_eq!((lm_slices, lm_tiles, lm_bytes), (1, 64, 38_895_616));
    }
}
