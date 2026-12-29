// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Typed push-constant structs, grid helpers, and `NextGenCommandRecorder` launchers for all
//! `S4` QSA / Lightning Indexer Vulkan shaders (`gpu_vulkan/next_gen/bf16/qwen4_qsa/` +
//! `gpu_vulkan/backbone/qwen4_qsa/`) and `ARGMAX_FLAG_BF16_INPUT` (`lmhead_fp32_argmax_rows_core13.comp`).
//!
//! Pure-integer math on all `next_gen/` entrypoints (`0 OpTypeFloat`, `0 Int64`, `0` div);
//! isolated transcendentals (`rsqrt`, `exp2`, `sigmoid`) strictly inside `backbone/qwen4_qsa/`.
//! Every descriptor layout, push-constant struct size, and dispatch grid matches the compiled
//! `.spv` shaders bit-for-bit.
//!
//! Used by: `engine/src/next_gen_runtime/transformer_runner.rs` (`qwen4_exp` integration).
//! Calls: `crate::next_gen_runtime::abi::{MatrixPushConstants, NextGenLayoutKind}`,
//!        `crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenCommandRecorder, NextGenVulkanContext}`.

use bytemuck::{bytes_of, Pod, Zeroable};

use crate::next_gen_runtime::abi::{MatrixPushConstants, NextGenLayoutKind};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

pub use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::kv_prefetch_scheduler::{
    KvPrefetchBackend, KvPrefetchError, KvPrefetchScheduler, KvPrefetchState, KvPrefetchStats,
    MonotonicEpochPrefetchBackend, QWEN4_NVFP4_KV_OVERFLOW_STAGING_BYTES,
};
pub use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache::{
    overflow_bytes_for_tokens, DynamicKvSlabTable, KvRingRouting, KvSlabEntry, KvSlabTier,
    Nvfp4KvOverflowPool, StaticRopeScalingMode, StaticYarnRopeConfig, NVFP4_KV_HEAD_TOTAL_BYTES,
    NVFP4_KV_SLAB_TOKENS,
};

/// `lmhead_fp32_argmax_rows_core13.comp` flag enabling packed `BF16` pair logits (`b16 << 16u` into `fp32_to_ordered_u32`).
pub const ARGMAX_FLAG_BF16_INPUT: u32 = 1u32 << 3;

/// `qwen4_qsa_bf16_score_blocks_core13.comp` push-constant flags.
pub const QSA_SCORE_FLAG_POS_ARRAY: u32 = 1u32 << 0;
pub const QSA_SCORE_FLAG_USE_HOST: u32 = 1u32 << 1;

/// `qwen4_qsa_bf16_topk_blocks_radix_core13.comp` push-constant flags.
pub const QSA_TOPK_FLAG_POS_ARRAY: u32 = 1u32 << 0;

/// `qsa_prep_and_kv_write_nvfp4.comp` push-constant flags.
pub const QSA_PREP_FLAG_USE_MROPE: u32 = 1u32 << 0;
pub const QSA_PREP_FLAG_MTP_SLAB: u32 = 1u32 << 1;

/// `qsa_attn_g12_nvfp4.comp` push-constant flags.
pub const QSA_ATTN_FLAG_SPARSE: u32 = 1u32 << 0;
/// Launch `grid = (12, num_tokens, 2)` so each WG handles one query head independently (`12x` CU parallelism, bit-exact).
pub const QSA_ATTN_FLAG_HEAD_PARALLEL: u32 = 1u32 << 1;

/// Verified `qwen4_exp` QSA constants (matching `S4` shaders and `S5` `qsa_nvfp4_kv_common.glsl`).
pub const QSA_NUM_Q_HEADS: u32 = 24;
pub const QSA_NUM_KV_HEADS: u32 = 2;
pub const QSA_NUM_IDX_Q_HEADS: u32 = 4;
pub const QSA_PREP_GROUPS_X: u32 = QSA_NUM_Q_HEADS + QSA_NUM_KV_HEADS + QSA_NUM_IDX_Q_HEADS + 1; // 31
pub const QSA_TOPK_BLOCKS_DEFAULT: u32 = 512;
pub const QSA_RATIO: u32 = 4;
pub const QSA_SCORE_LOCAL_X: u32 = 128;
pub const QSA_TOPK_LOCAL_X: u32 = 256;
pub const QSA_PREP_LOCAL_X: u32 = 128;
pub const QSA_BLOCK_KEYS_LOCAL_X: u32 = 128;
pub const QSA_ATTN_G12_LOCAL_X: u32 = 256;
pub const QSA_MTP_SWA_LOCAL_X: u32 = 128;
pub const QSA_SENTINEL_INVALID_BLOCK: u32 = 0xFFFF_FFFF;

/// Push constants for `gpu_vulkan/backbone/qwen4_qsa/qsa_prep_and_kv_write_nvfp4.comp` (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct QsaPrepAndKvWritePush {
    pub pos0: u32,
    pub num_tokens: u32,
    pub vram_prefix: u32,
    pub ring_mask: u32,
    pub ring_guard: u32,
    pub raw_k_mask: u32,
    pub eps_bits: u32,
    pub flags: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_qsa/qsa_block_keys.comp` (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct QsaBlockKeysPush {
    pub pos0: u32,
    pub num_tokens: u32,
    pub block_start: u32,
    pub block_count: u32,
    pub vram_blocks: u32,
    pub raw_k_mask: u32,
    pub eps_bits: u32,
    pub use_host_bk: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_qsa/qsa_attn_g12_nvfp4.comp` (`32 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct QsaAttnG12Push {
    pub pos0: u32,
    pub num_tokens: u32,
    pub vram_prefix: u32,
    pub ring_mask: u32,
    pub ring_guard: u32,
    pub splits: u32,
    pub flags: u32,
    /// Precomputed `ceil(v_total / splits)` on host so the shader emits zero `OpUDiv`.
    pub per_split_hint: u32,
}

/// Push constants for `gpu_vulkan/backbone/qwen4_qsa/qsa_swa_sink_decode_mtp.comp` (`16 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct QsaMtpSwaPush {
    pub pos: u32,
    pub sink_tokens: u32,
    pub window_tokens: u32,
    pub flags: u32,
}

/// Exact number of complete `4`-token indexer blocks visible at token position `pos_t` (`(pos_t + 1) >> 2`).
#[inline]
pub const fn qsa_complete_blocks_at_pos(pos_t: u32) -> u32 {
    (pos_t + 1) >> 2
}

/// Precompute `per_split_hint = ceil(v_total / max(splits, 1))` for `qsa_attn_g12_nvfp4.comp`.
#[inline]
pub const fn qsa_compute_per_split_hint(seq_k: u32, use_sparse: bool, splits: u32) -> u32 {
    let eff_splits = if splits == 0 { 1 } else { splits };
    let sel_tokens = QSA_TOPK_BLOCKS_DEFAULT * QSA_RATIO; // 2048
    let v_total = if use_sparse && seq_k > sel_tokens {
        sel_tokens + (seq_k & 3)
    } else {
        seq_k
    };
    v_total.div_ceil(eff_splits)
}

/// Return `flags | ARGMAX_FLAG_BF16_INPUT` when dispatching `lmhead_fp32_argmax_rows_core13.comp` over packed `BF16` logits.
#[inline]
pub const fn argmax_flags_with_bf16_input(base_flags: u32, is_bf16_input: bool) -> u32 {
    if is_bf16_input {
        base_flags | ARGMAX_FLAG_BF16_INPUT
    } else {
        base_flags
    }
}

/// Return `base_flags | QSA_SCORE_FLAG_USE_HOST` when host-overflow block keys are bound.
#[inline]
pub const fn qsa_score_flags_with_host(base_flags: u32, has_host_bk: bool) -> u32 {
    if has_host_bk {
        base_flags | QSA_SCORE_FLAG_USE_HOST
    } else {
        base_flags
    }
}

/// Host-overflow `NVFP4` SoA KV buffer bindings for `qsa_attn_g12_nvfp4.comp` (bindings `9..15`).
#[derive(Clone, Copy)]
pub struct QsaHostKvBindings {
    pub k_codes_h: BufferBinding,
    pub k_sb_h: BufferBinding,
    pub k_s2_h: BufferBinding,
    pub v_codes_h: BufferBinding,
    pub v_sb_h: BufferBinding,
    pub v_s2_h: BufferBinding,
}

impl QsaHostKvBindings {
    /// Populate all `6` host KV bindings with the context's dummy SSBO (VRAM-only path).
    #[inline]
    pub fn dummy(ctx: &NextGenVulkanContext) -> Self {
        let d = ctx.dummy_binding();
        Self {
            k_codes_h: d,
            k_sb_h: d,
            k_s2_h: d,
            v_codes_h: d,
            v_sb_h: d,
            v_s2_h: d,
        }
    }

    #[inline]
    pub fn as_array(&self) -> [BufferBinding; 6] {
        [
            self.k_codes_h,
            self.k_sb_h,
            self.k_s2_h,
            self.v_codes_h,
            self.v_sb_h,
            self.v_s2_h,
        ]
    }
}

/// Linear ownership ticket proving a staged QSA host-overflow upload was acquired and must be
/// released (or rolled back) before the shared staging pool is reused.
#[derive(Debug, PartialEq, Eq)]
#[must_use = "pass ticket to qsa_release_host_prefetch or call qsa_rollback_kv_overflow"]
pub struct QsaHostPrefetchTicket {
    pub layer_idx: usize,
    pub ready_epoch: u64,
    pub byte_len: usize,
}

/// Grow the split GPU↔RAM KV slab table to cover `needed_tokens`, honoring `vram_reserve_bytes`.
#[inline]
pub fn qsa_ensure_kv_capacity(
    pool: &mut Nvfp4KvOverflowPool,
    needed_tokens: u64,
    vram_free_bytes: &mut u64,
) -> Result<Vec<KvSlabEntry>, String> {
    pool.ensure_capacity_for_tokens(needed_tokens, vram_free_bytes)
}

/// Enqueue an epoch-fenced host-overflow staging upload for `layer_idx`.
/// Returns `Ok(None)` when `host_tokens_needed == 0` (all required KV tokens reside in VRAM).
#[inline]
pub fn qsa_enqueue_host_prefetch<B: KvPrefetchBackend>(
    pool: &mut Nvfp4KvOverflowPool,
    backend: &mut B,
    layer_idx: usize,
    host_tokens_needed: u64,
) -> Result<Option<u64>, KvPrefetchError> {
    pool.begin_host_prefetch(backend, layer_idx, host_tokens_needed)
}

/// Wait on `ready_epoch` for `layer_idx` and return a linear [`QsaHostPrefetchTicket`] that must
/// be released after `record_qsa_attn_g12_nvfp4_with_overflow`.
pub fn qsa_acquire_host_prefetch<B: KvPrefetchBackend>(
    pool: &mut Nvfp4KvOverflowPool,
    backend: &mut B,
    layer_idx: usize,
    ready_epoch: u64,
) -> Result<QsaHostPrefetchTicket, KvPrefetchError> {
    if let KvPrefetchState::UploadInFlight {
        layer_idx: active_layer,
        ready_epoch: active_epoch,
        ..
    } = pool.prefetch_state()
    {
        if active_layer == layer_idx && active_epoch != ready_epoch {
            return Err(KvPrefetchError::NoMatchingInFlightUpload {
                expected_layer: layer_idx,
                actual_state: pool.prefetch_state(),
            });
        }
    }
    let byte_len = pool.acquire_host_ready(backend, layer_idx)?;
    Ok(QsaHostPrefetchTicket {
        layer_idx,
        ready_epoch,
        byte_len,
    })
}

/// Release the staging pool after `layer_idx`'s attention read completes, returning the new
/// `release_epoch` that fences the next layer's upload.
#[inline]
pub fn qsa_release_host_prefetch<B: KvPrefetchBackend>(
    pool: &mut Nvfp4KvOverflowPool,
    backend: &mut B,
    ticket: QsaHostPrefetchTicket,
) -> Result<u64, KvPrefetchError> {
    pool.release_host_consumer(backend, ticket.layer_idx)
}

/// Drain any active host-overflow prefetch, roll back `committed_tokens` to `keep_tokens`, shrink
/// excess KV slabs, and return **only** reclaimed `DeviceLocal` bytes to `*vram_free_bytes`.
pub fn qsa_rollback_kv_overflow<B: KvPrefetchBackend>(
    pool: &mut Nvfp4KvOverflowPool,
    backend: &mut B,
    keep_tokens: u64,
    vram_free_bytes: &mut u64,
) -> Result<Vec<KvSlabEntry>, KvPrefetchError> {
    let reclaimed = pool.rollback_to_tokens(backend, keep_tokens)?;
    let freed_vram = DynamicKvSlabTable::reclaim_vram_after_shrink(&reclaimed);
    *vram_free_bytes = vram_free_bytes.saturating_add(freed_vram);
    Ok(reclaimed)
}

/// Build `MatrixPushConstants` for `qwen4_qsa_bf16_score_blocks_core13.comp` (Layout B, `6` SSBOs, `0 OpTypeFloat`).
#[inline]
pub fn build_qsa_score_blocks_push(
    num_tokens: u32,
    pos0: u32,
    vram_blocks: u32,
    score_stride: u32,
    n_sink: u32,
    n_local: u32,
    flags: u32,
) -> MatrixPushConstants {
    MatrixPushConstants {
        m: num_tokens,
        n: pos0,
        k: vram_blocks,
        num_blk64: score_stride,
        flags,
        buf1_tile_off_u32: n_sink,
        buf1_tiles_data_u32: n_local,
        ..MatrixPushConstants::default()
    }
}

/// Build `MatrixPushConstants` for `qwen4_qsa_bf16_topk_blocks_radix_core13.comp` (Layout C, `3` SSBOs, `0 OpTypeFloat`).
#[inline]
pub fn build_qsa_topk_blocks_push(
    num_tokens: u32,
    pos0: u32,
    topk: u32,
    score_stride: u32,
    flags: u32,
) -> MatrixPushConstants {
    MatrixPushConstants {
        m: num_tokens,
        n: pos0,
        k: topk,
        num_blk64: score_stride,
        flags,
        ..MatrixPushConstants::default()
    }
}

/// Record `qwen4_qsa_bf16_score_blocks_core13.comp` (`0 OpTypeFloat`, Layout B, `6` SSBOs).
/// Bindings: `[idx_q, bk_vram, bk_host, aux_unused, pos_buf, scores_out]`.
#[allow(clippy::too_many_arguments)]
pub fn record_qsa_score_blocks_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 6],
    max_num_blocks: u32,
    num_tokens: u32,
    pos0: u32,
    vram_blocks: u32,
    score_stride: u32,
    n_sink: u32,
    n_local: u32,
    flags: u32,
) -> Result<(), String> {
    if num_tokens == 0 || max_num_blocks == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "qwen4_qsa_bf16_score_blocks_core13",
        NextGenLayoutKind::LayoutB,
        Some(QSA_SCORE_LOCAL_X),
    )?;
    let pc = build_qsa_score_blocks_push(
        num_tokens,
        pos0,
        vram_blocks,
        score_stride,
        n_sink,
        n_local,
        flags,
    );
    let gx = max_num_blocks.div_ceil(QSA_SCORE_LOCAL_X);
    rec.dispatch_raw_pc(&pipe, bindings, bytes_of(&pc), gx, num_tokens, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qwen4_qsa_bf16_topk_blocks_radix_core13.comp` (`0 OpTypeFloat`, Layout C, `3` SSBOs).
/// Bindings: `[scores, pos_buf, selected_blocks_out]`.
#[allow(clippy::too_many_arguments)]
pub fn record_qsa_topk_blocks_radix(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 3],
    num_tokens: u32,
    pos0: u32,
    topk: u32,
    score_stride: u32,
    flags: u32,
) -> Result<(), String> {
    if num_tokens == 0 || topk == 0 {
        return Ok(());
    }
    let pipe = ctx.load_pipeline(
        "qwen4_qsa_bf16_topk_blocks_radix_core13",
        NextGenLayoutKind::LayoutC,
        Some(QSA_TOPK_LOCAL_X),
    )?;
    let pc = build_qsa_topk_blocks_push(num_tokens, pos0, topk, score_stride, flags);
    rec.dispatch_raw_pc(&pipe, bindings, bytes_of(&pc), num_tokens, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qsa_prep_and_kv_write_nvfp4.comp` (`17` SSBOs, `grid = (31, num_tokens, 1)`).
/// Bindings: `[proj, q_norm, k_norm, idx_q_norm, cos_sin, mrope_pos, qg_out, q_out,
/// idx_q_out, idx_k_out, raw_k_cache, k_codes, k_sb, k_s2, v_codes, v_sb, v_s2]`.
pub fn record_qsa_prep_and_kv_write_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 17],
    push: QsaPrepAndKvWritePush,
) -> Result<(), String> {
    if push.num_tokens == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qsa_prep_and_kv_write_nvfp4",
        17,
        core::mem::size_of::<QsaPrepAndKvWritePush>() as u32,
        Some(QSA_PREP_LOCAL_X),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        bindings,
        bytes_of(&push),
        QSA_PREP_GROUPS_X,
        push.num_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qsa_block_keys.comp` (`6` SSBOs, `grid = (block_count, 1, 1)`).
/// Bindings: `[raw_k_cache, idx_k_batch, k_norm_w, cos_sin, bk_vram, bk_host]`.
pub fn record_qsa_block_keys(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 6],
    push: QsaBlockKeysPush,
) -> Result<(), String> {
    if push.block_count == 0 {
        return Ok(());
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        "qsa_block_keys",
        6,
        core::mem::size_of::<QsaBlockKeysPush>() as u32,
        Some(QSA_BLOCK_KEYS_LOCAL_X),
    )?;
    rec.dispatch_raw_pc(&pipe, bindings, bytes_of(&push), push.block_count, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qsa_attn_g12_nvfp4.comp` (`16` SSBOs, `grid = (splits, num_tokens, 2)`).
/// Bindings: `[q, qg, sel_blocks, k_codes_v, k_sb_v, k_s2_v, v_codes_v, v_sb_v, v_s2_v,
/// k_codes_h, k_sb_h, k_s2_h, v_codes_h, v_sb_h, v_s2_h, out]`.
pub fn record_qsa_attn_g12_nvfp4(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 16],
    push: QsaAttnG12Push,
) -> Result<(), String> {
    if push.num_tokens == 0 {
        return Ok(());
    }
    let grid_x = if (push.flags & QSA_ATTN_FLAG_HEAD_PARALLEL) != 0 {
        QSA_NUM_Q_HEADS / QSA_NUM_KV_HEADS // 12 WGs per KV head = 24 total
    } else {
        push.splits.max(1)
    };
    let pipe = ctx.load_backbone_pipeline_wg(
        "qsa_attn_g12_nvfp4",
        16,
        core::mem::size_of::<QsaAttnG12Push>() as u32,
        Some(QSA_ATTN_G12_LOCAL_X),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        bindings,
        bytes_of(&push),
        grid_x,
        push.num_tokens,
        QSA_NUM_KV_HEADS,
    )?;
    rec.compute_barrier();
    Ok(())
}

/// Record `qsa_attn_g12_nvfp4.comp` deriving ring routing and `per_split_hint` directly from
/// [`KvRingRouting`] and binding optional [`QsaHostKvBindings`] (falling back to dummy SSBOs when
/// `host_kv` is `None`).
#[allow(clippy::too_many_arguments)]
pub fn record_qsa_attn_g12_nvfp4_with_overflow(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    q: BufferBinding,
    qg: BufferBinding,
    sel_blocks: BufferBinding,
    vram_kv: &[BufferBinding; 6],
    host_kv: Option<&QsaHostKvBindings>,
    out: BufferBinding,
    routing: &KvRingRouting,
    pos0: u32,
    num_tokens: u32,
    splits: u32,
    use_sparse: bool,
) -> Result<(), String> {
    if num_tokens == 0 {
        return Ok(());
    }
    let eff_splits = splits.max(1);
    let host_arr = match host_kv {
        Some(hk) => hk.as_array(),
        None => QsaHostKvBindings::dummy(ctx).as_array(),
    };
    let bindings = [
        q,
        qg,
        sel_blocks,
        vram_kv[0],
        vram_kv[1],
        vram_kv[2],
        vram_kv[3],
        vram_kv[4],
        vram_kv[5],
        host_arr[0],
        host_arr[1],
        host_arr[2],
        host_arr[3],
        host_arr[4],
        host_arr[5],
        out,
    ];
    let push = QsaAttnG12Push {
        pos0,
        num_tokens,
        vram_prefix: routing.vram_prefix_tokens,
        ring_mask: routing.ring_mask,
        ring_guard: routing.ring_guard,
        splits: eff_splits,
        flags: u32::from(use_sparse) * QSA_ATTN_FLAG_SPARSE,
        per_split_hint: qsa_compute_per_split_hint(pos0 + num_tokens, use_sparse, eff_splits),
    };
    record_qsa_attn_g12_nvfp4(ctx, rec, &bindings, push)
}

/// Record `qsa_swa_sink_decode_mtp.comp` (`9` SSBOs, `grid = (24, 1, 1)`).
/// Bindings: `[q, qg, k_codes, k_sb, k_s2, v_codes, v_sb, v_s2, out]`.
pub fn record_qsa_swa_sink_decode_mtp(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    bindings: &[BufferBinding; 9],
    push: QsaMtpSwaPush,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "qsa_swa_sink_decode_mtp",
        9,
        core::mem::size_of::<QsaMtpSwaPush>() as u32,
        Some(QSA_MTP_SWA_LOCAL_X),
    )?;
    rec.dispatch_raw_pc(
        &pipe,
        bindings,
        bytes_of(&push),
        QSA_NUM_Q_HEADS,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use core::mem::size_of;

    #[test]
    fn qsa_push_constant_sizes_and_abi_bounds() {
        assert_eq!(size_of::<QsaPrepAndKvWritePush>(), 32);
        assert_eq!(size_of::<QsaBlockKeysPush>(), 32);
        assert_eq!(size_of::<QsaAttnG12Push>(), 32);
        assert_eq!(size_of::<QsaMtpSwaPush>(), 16);
        assert_eq!(size_of::<MatrixPushConstants>(), 112);
        assert!(size_of::<MatrixPushConstants>() <= 128);
        assert_eq!(QSA_PREP_GROUPS_X, 31);
        assert_eq!(QSA_NUM_KV_HEADS, 2);
        assert_eq!(QSA_NUM_Q_HEADS, 24);
    }

    #[test]
    fn qsa_block_boundary_and_per_split_helpers_exact() {
        assert_eq!(qsa_complete_blocks_at_pos(0), 0);
        assert_eq!(qsa_complete_blocks_at_pos(2047), 512);
        assert_eq!(qsa_complete_blocks_at_pos(2050), 512);
        assert_eq!(qsa_complete_blocks_at_pos(2051), 513);
        assert_eq!(qsa_complete_blocks_at_pos(174_763), 43_691);

        assert_eq!(qsa_compute_per_split_hint(512, false, 1), 512);
        assert_eq!(qsa_compute_per_split_hint(513, false, 4), 129);
        assert_eq!(qsa_compute_per_split_hint(2051, true, 4), 513);
        assert_eq!(qsa_compute_per_split_hint(2051, true, 0), 2051);
        assert_eq!(argmax_flags_with_bf16_input(1, true), 1 | (1 << 3));
        assert_eq!(argmax_flags_with_bf16_input(1, false), 1);

        let sc = build_qsa_score_blocks_push(2, 2051, 256, 1024, 16, 64, QSA_SCORE_FLAG_USE_HOST);
        assert_eq!(sc.m, 2);
        assert_eq!(sc.n, 2051);
        assert_eq!(sc.k, 256);
        assert_eq!(sc.num_blk64, 1024);
        assert_eq!(sc.buf1_tile_off_u32, 16);
        assert_eq!(sc.buf1_tiles_data_u32, 64);
        assert_eq!(sc.flags, QSA_SCORE_FLAG_USE_HOST);

        let tk = build_qsa_topk_blocks_push(2, 2051, 512, 1024, QSA_TOPK_FLAG_POS_ARRAY);
        assert_eq!(tk.m, 2);
        assert_eq!(tk.n, 2051);
        assert_eq!(tk.k, 512);
        assert_eq!(tk.num_blk64, 1024);
        assert_eq!(tk.flags, QSA_TOPK_FLAG_POS_ARRAY);
    }

    #[test]
    fn qsa_overflow_ticket_lifecycle_and_vram_rollback_credit() {
        assert_eq!(qsa_score_flags_with_host(0, true), QSA_SCORE_FLAG_USE_HOST);
        assert_eq!(
            qsa_score_flags_with_host(QSA_SCORE_FLAG_POS_ARRAY, false),
            QSA_SCORE_FLAG_POS_ARRAY
        );

        let table = DynamicKvSlabTable::new(12, 2, 1_024, 1_048_576, 8_192);
        let one_slab = table.one_slab_all_layers_bytes();
        let routing = KvRingRouting::new(64, 8_192, 64).unwrap();
        let yarn = StaticYarnRopeConfig::for_qwen4_session(262_144);
        let mut pool = Nvfp4KvOverflowPool::new_qwen4_default(table, routing, yarn, true);
        let mut backend = MonotonicEpochPrefetchBackend::new();

        // Enough VRAM for 2 slabs, 3rd spills to host.
        let mut vram_free = 1_024 + 2 * one_slab;
        let added = qsa_ensure_kv_capacity(&mut pool, 24_576, &mut vram_free).unwrap();
        assert_eq!(added.len(), 3);
        assert_eq!(vram_free, 1_024);
        assert_eq!(pool.slab_table.device_local_slab_count(), 2);
        assert_eq!(pool.slab_table.host_overflow_slab_count(), 1);
        pool.commit_tokens(24_576);

        let ready = qsa_enqueue_host_prefetch(&mut pool, &mut backend, 2, 256)
            .unwrap()
            .unwrap();
        // Wrong epoch rejected without transitioning state.
        assert!(matches!(
            qsa_acquire_host_prefetch(&mut pool, &mut backend, 2, ready + 99),
            Err(KvPrefetchError::NoMatchingInFlightUpload { .. })
        ));
        let ticket = qsa_acquire_host_prefetch(&mut pool, &mut backend, 2, ready).unwrap();
        assert_eq!(ticket.byte_len, 256 * 592);
        let rel = qsa_release_host_prefetch(&mut pool, &mut backend, ticket).unwrap();
        assert!(rel > ready);

        // Rollback to 8,192 reclaims 1 DeviceLocal slab + 1 HostVisibleOverflow slab,
        // crediting ONLY the DeviceLocal slab back to vram_free.
        let reclaimed =
            qsa_rollback_kv_overflow(&mut pool, &mut backend, 8_192, &mut vram_free).unwrap();
        assert_eq!(reclaimed.len(), 2);
        assert_eq!(vram_free, 1_024 + one_slab);
        assert_eq!(pool.committed_tokens(), 8_192);
        assert_eq!(pool.prefetch_state(), KvPrefetchState::Idle);
    }
}
