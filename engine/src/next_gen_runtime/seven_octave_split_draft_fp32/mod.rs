// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime Draft (`N = 1`), Verify (`N >= 1` `CoopMat` / `Tier C`), Passthrough (`Format 0`),
//! Embedding Gather, and Non-Finite Epilogue dispatchers for
//! `FormatId::Fp32SevenOctaveSplitDraft = 12` (`engine/src/next_gen_runtime/seven_octave_split_draft_fp32/mod.rs`).
//!
//! All arithmetic is `100%` pure-integer (`0 OpTypeFloat`, `0 OpCapability Int64`, isolated
//! `StickySuperAccI128` per `ACCUMULATOR_WIDTH_REFERENCE.md` §3.4).
//! Backed formally by `BitLock.NextGenFp32SevenOctaveSplitDraftSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, embed_and_lm_head, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind, PC_FLAG_HAS_BIAS,
    PC_FLAG_IS_MODE_A_DRAFT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::ctx_has_int_dot;
use crate::next_gen_runtime::vulkan_context::{
    align_workgroup_local_size_x, BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// `BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS = 1 << 19` from `binary_format.rs`.
const BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS: u32 = 1 << 19;
/// `BUF1_FLAG_HAS_NONFINITE = 1 << 21` from `binary_format.rs`.
const BUF1_FLAG_HAS_NONFINITE: u32 = 1 << 21;
/// `PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES = 1 << 29` from `common_abi.glsl`.
const PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES: u32 = 1 << 29;

/// Return `true` when `weight` uses `FormatId::Fp32SevenOctaveSplitDraft` (`FormatId = 12`).
#[inline]
pub fn is_fp32_seven_octave_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Fp32SevenOctaveSplitDraft
}

/// Return `true` when `weight` is a Verbatim `FP32` Passthrough tensor (`FormatId = 0`, `orig_dtype == "F32"`).
#[inline]
pub fn is_fp32_passthrough_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Passthrough && weight.orig_dtype == "F32"
}

/// Build `112 B` `MatrixPushConstants` for `FormatId::Fp32SevenOctaveSplitDraft = 12` or `FP32` Passthrough.
#[allow(clippy::too_many_arguments)]
fn build_fp32_push_constants(
    weight: &LoadedNextGenWeight,
    n_tokens: u32,
    is_draft: bool,
    has_bias: bool,
    out_dtype: NextGenDtype,
    token_offset: u32,
) -> MatrixPushConstants {
    let orig_m = weight.orig_shape.first().copied().unwrap_or(0) as u32;
    let orig_k: u32 = if weight.orig_shape.len() >= 2 {
        weight.orig_shape[1..].iter().product::<usize>() as u32
    } else {
        0
    };
    let num_blk64 = orig_k.div_ceil(64);
    let num_m_tiles = orig_m.div_ceil(16);

    let (b1_flags, tile_off1, tiles_data1, nf_off, mode_dir_off, group_k_blocks) =
        if let Some(ref h1) = weight.buf1_header {
            let log2_g = ((h1.flags >> 9) & 7).min(6);
            (
                h1.flags,
                h1.tile_off_word_off,
                h1.tiles_data_word_off,
                h1.csr_entries_word_off, // slot 9 = nonfinite_table_word_off
                h1.reserved_zero,        // slot 15 = superblock_mode_dir_word_off
                1u32 << log2_g,
            )
        } else {
            (0u32, 0u32, 0u32, u32::MAX, u32::MAX, 1u32)
        };
    let (tile_off2, tiles_data2) = if let Some(ref h2) = weight.buf2_header {
        (h2.tile_off_word_off, h2.tiles_data_word_off)
    } else {
        (0u32, 0u32)
    };

    let mut flags = (out_dtype as u32 & 0xF)
        | ((NextGenDtype::Fp32 as u32 & 0xF) << 4)
        | ((weight.format_id.as_u32() & 0xF) << 8);
    if is_draft {
        flags |= PC_FLAG_IS_MODE_A_DRAFT;
    }
    if has_bias {
        flags |= PC_FLAG_HAS_BIAS;
    }
    if (b1_flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0 {
        flags |= PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES;
    }

    MatrixPushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: 1,
        buf1_tile_off_u32: tile_off1,
        buf1_tiles_data_u32: tiles_data1,
        buf1_csr_rowptr_u32: 0,
        buf1_csr_entries_u32: nf_off,
        buf2_tile_off_u32: tile_off2,
        buf2_tiles_data_u32: tiles_data2,
        act_b1_or_rem_u32: 0,
        act_xt_u32: orig_k,
        out_row_stride_u32: orig_m,
        bias_word_offset: 0,
        scale_word_offset: 0,
        moe_expert_desc_u32: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        tensor_scale_exp_bias: 0,
        funnel_norms_word_off: 0,
        aux_word_offset: mode_dir_off,
        token_offset,
        group_k_blocks: group_k_blocks.max(1),
    }
}

/// Record Mode-A `N = 1` Draft GEMV without trailing barrier (used by single + concurrent siblings).
#[allow(clippy::too_many_arguments)]
fn record_fp32_seven_octave_draft_nobarrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let pc = build_fp32_push_constants(weight, n_tokens, true, bias_bind.is_some(), out_dtype, 0);
    let sg = ctx.base_spec.subgroup_size;
    let has_dot = ctx_has_int_dot(ctx);
    let (shader_name, local_x) = if has_dot {
        (
            "gemv_fp32_draft_seven_octave_sdot",
            if sg == 32 { 128u32 } else { 64u32 },
        )
    } else {
        ("gemv_fp32_draft_seven_octave_core13", 64u32)
    };
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(local_x))?;
    let dummy = ctx.dummy_binding();
    let b2 = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .unwrap_or(dummy);
    let b_bind = bias_bind.unwrap_or(dummy);
    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight.weight_buf1),
            b2,
            act_bind,
            b_bind,
            out_bind,
            dummy,
        ],
        bytemuck::bytes_of(&pc),
        pc.num_m_tiles,
        1,
        n_tokens,
    )?;
    Ok(())
}

/// Record Mode-A `N = 1` Draft GEMV for `FormatId::Fp32SevenOctaveSplitDraft` (`1 byte/weight` Buffer 1 only).
#[allow(clippy::too_many_arguments)]
pub fn record_fp32_seven_octave_draft(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    record_fp32_seven_octave_draft_nobarrier(
        ctx, rec, weight, act_bind, bias_bind, out_bind, n_tokens, out_dtype,
    )?;
    rec.compute_barrier();
    Ok(())
}


/// Record 100% bit-exact Verify (`N >= 1`) without trailing barrier (for concurrent QKV / Gate+Up siblings).
#[allow(clippy::too_many_arguments)]
fn record_fp32_seven_octave_verify_nobarrier(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<bool, String> {
    let pc = build_fp32_push_constants(weight, n_tokens, false, bias_bind.is_some(), out_dtype, 0);
    let dummy = ctx.dummy_binding();
    let b2 = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .ok_or_else(|| "FormatId 12 Verify requires weight_buf2".to_string())?;
    let b_bind = bias_bind.unwrap_or(dummy);
    if n_tokens == 1 {
        let pipe = ctx.load_pipeline(
            "gemv_fp32_exact_n1_core13",
            NextGenLayoutKind::LayoutB,
            Some(256),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight.weight_buf1),
                b2,
                act_bind,
                b_bind,
                out_bind,
                dummy,
            ],
            bytemuck::bytes_of(&pc),
            pc.num_m_tiles,
            1,
            n_tokens,
        )?;
    } else {
        let desired_local_x = if n_tokens <= 4 {
            128u32
        } else if n_tokens <= 8 {
            128u32
        } else {
            256u32
        };
        let local_x = align_workgroup_local_size_x(
            desired_local_x,
            ctx.base_spec.subgroup_size,
            ctx.caps.max_compute_work_group_invocations,
            ctx.caps.max_compute_work_group_size[0],
        );
        let pipe = ctx.load_pipeline(
            "gemm_fp32_seven_octave_verify_core13",
            NextGenLayoutKind::LayoutB,
            Some(local_x),
        )?;
        let gz = n_tokens.div_ceil(16);
        rec.dispatch_raw_pc(
            &pipe,
            &[
                BufferBinding::whole(&weight.weight_buf1),
                b2,
                act_bind,
                b_bind,
                out_bind,
                dummy,
            ],
            bytemuck::bytes_of(&pc),
            pc.num_m_tiles,
            1,
            gz,
        )?;
    }
    let has_nf = weight
        .buf1_header
        .as_ref()
        .is_some_and(|h| (h.flags & BUF1_FLAG_HAS_NONFINITE) != 0 && h.csr_entries_word_off != u32::MAX);
    Ok(has_nf)
}

/// Record 100% bit-exact Verify (`N >= 1`) for `FormatId::Fp32SevenOctaveSplitDraft` (`Tier A` / `Tier B/C`,
/// plus non-finite epilogue if `BUF1_FLAG_HAS_NONFINITE`).
#[allow(clippy::too_many_arguments)]
pub fn record_fp32_seven_octave_verify(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let has_nf = record_fp32_seven_octave_verify_nobarrier(
        ctx, rec, weight, act_bind, bias_bind, out_bind, n_tokens, out_dtype,
    )?;
    rec.compute_barrier();

    if has_nf {
        if let Some(ref h1) = weight.buf1_header {
            let pc = build_fp32_push_constants(weight, n_tokens, false, bias_bind.is_some(), out_dtype, 0);
            let dummy = ctx.dummy_binding();
            let b2 = weight
                .weight_buf2
                .as_deref()
                .map(BufferBinding::whole)
                .ok_or_else(|| "FormatId 12 Verify requires weight_buf2".to_string())?;
            let b_bind = bias_bind.unwrap_or(dummy);
            let ep_pipe = ctx.load_pipeline(
                "epilogue_fp32_seven_octave_nonfinite_core13",
                NextGenLayoutKind::LayoutB,
                Some(64),
            )?;
            let nf_groups = h1.csr_chunk_count.max(1).div_ceil(64);
            rec.dispatch_raw_pc(
                &ep_pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    b2,
                    act_bind,
                    b_bind,
                    out_bind,
                    dummy,
                ],
                bytemuck::bytes_of(&pc),
                nf_groups,
                n_tokens,
                1,
            )?;
            rec.compute_barrier();
        }
    }
    Ok(())
}

/// Deferred cold-Kulisch indirect dispatch descriptor for `FP32` Passthrough (`gemv_fp32_passthrough_core13`).
struct PendingFp32PassthroughCold {
    weight_binding: BufferBinding,
    act_binding: BufferBinding,
    bias_binding: BufferBinding,
    out_binding: BufferBinding,
    push_constants: MatrixPushConstants,
    lease: crate::next_gen_runtime::dispatch_matrix::KulischLaneLease,
}

/// Record the producer pass for verbatim `FP32` Passthrough GEMV (`FormatId = 0`) on `lane_index`.
#[allow(clippy::too_many_arguments)]
fn record_fp32_passthrough_producer(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
    lane_index: usize,
) -> Result<PendingFp32PassthroughCold, String> {
    let lease = scratch.lease_kulisch_lane(lane_index);
    let mut pc =
        build_fp32_push_constants(weight, n_tokens, false, bias_bind.is_some(), out_dtype, 0);
    pc.flags |= lease.slot_flag(crate::next_gen_runtime::abi::PC_FLAG_KULISCH_SLOT_1);
    let pipe = ctx.load_pipeline(
        "gemv_fp32_passthrough_core13",
        NextGenLayoutKind::LayoutB,
        Some(256),
    )?;
    let dummy = ctx.dummy_binding();
    let weight_binding = BufferBinding::whole(&weight.weight_buf1);
    let bias_binding = bias_bind.unwrap_or(dummy);
    rec.dispatch_raw_pc(
        &pipe,
        &[
            weight_binding,
            lease.producer_binding,
            act_bind,
            bias_binding,
            out_bind,
            dummy,
        ],
        bytemuck::bytes_of(&pc),
        pc.num_m_tiles,
        1,
        n_tokens,
    )?;
    Ok(PendingFp32PassthroughCold {
        weight_binding,
        act_binding: act_bind,
        bias_binding,
        out_binding: out_bind,
        push_constants: pc,
        lease,
    })
}

/// Record one deferred cold-Kulisch indirect dispatch for verbatim `FP32` Passthrough GEMV.
fn record_fp32_passthrough_cold_indirect(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending: &PendingFp32PassthroughCold,
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_fp32_kulisch_cold_passthrough_core13",
        NextGenLayoutKind::LayoutB,
        Some(64),
    )?;
    let dummy = ctx.dummy_binding();
    rec.dispatch_indirect_raw_pc(
        &cold_pipe,
        &[
            pending.weight_binding,
            pending.lease.worklist_binding,
            pending.act_binding,
            pending.bias_binding,
            pending.out_binding,
            dummy,
        ],
        bytemuck::bytes_of(&pending.push_constants),
        pending.lease.indirect_buffer,
        pending.lease.indirect_offset,
    )
}

/// Dispatch sibling FP32 projections (`Q, K, V` or `Gate, Up`) concurrently on the GPU with batched
/// cold-Kulisch lanes (`chunks(KULISCH_COLD_LANES)`) and ONE shared barrier per chunk.
#[allow(clippy::too_many_arguments)]
pub fn record_fp32_seven_octave_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    act_bind: BufferBinding,
    n_tokens: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let mut nf_indices = Vec::new();
    let mut global_idx = 0usize;
    for chunk in siblings.chunks(crate::next_gen_runtime::dispatch_matrix::KULISCH_COLD_LANES) {
        let mut pending_cold = Vec::with_capacity(chunk.len());
        let mut any_non_passthrough = false;
        for (lane_index, &(weight, bias_bind, out_bind)) in chunk.iter().enumerate() {
            let idx = global_idx;
            global_idx += 1;
            if is_fp32_passthrough_weight(weight) {
                pending_cold.push(record_fp32_passthrough_producer(
                    ctx,
                    rec,
                    scratch,
                    weight,
                    act_bind,
                    bias_bind,
                    out_bind,
                    n_tokens,
                    out_dtype,
                    lane_index,
                )?);
            } else {
                any_non_passthrough = true;
                if is_mode_a_draft && n_tokens == 1 {
                    record_fp32_seven_octave_draft_nobarrier(
                        ctx, rec, weight, act_bind, bias_bind, out_bind, n_tokens, out_dtype,
                    )?;
                } else {
                    let has_nf = record_fp32_seven_octave_verify_nobarrier(
                        ctx, rec, weight, act_bind, bias_bind, out_bind, n_tokens, out_dtype,
                    )?;
                    if has_nf {
                        nf_indices.push(idx);
                    }
                }
            }
        }
        if !pending_cold.is_empty() {
            crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
                rec,
                &pending_cold,
                true,
                |rec, pending| record_fp32_passthrough_cold_indirect(ctx, rec, pending),
            )?;
        } else if any_non_passthrough {
            rec.compute_barrier();
        }
    }
    if !nf_indices.is_empty() {
        let ep_pipe = ctx.load_pipeline(
            "epilogue_fp32_seven_octave_nonfinite_core13",
            NextGenLayoutKind::LayoutB,
            Some(64),
        )?;
        let dummy = ctx.dummy_binding();
        for idx in nf_indices {
            let (weight, bias_bind, out_bind) = siblings[idx];
            if let Some(ref h1) = weight.buf1_header {
                let pc = build_fp32_push_constants(weight, n_tokens, false, bias_bind.is_some(), out_dtype, 0);
                let b2 = weight
                    .weight_buf2
                    .as_deref()
                    .map(BufferBinding::whole)
                    .ok_or_else(|| "FormatId 12 Verify requires weight_buf2".to_string())?;
                let nf_groups = h1.csr_chunk_count.max(1).div_ceil(64);
                rec.dispatch_raw_pc(
                    &ep_pipe,
                    &[
                        BufferBinding::whole(&weight.weight_buf1),
                        b2,
                        act_bind,
                        bias_bind.unwrap_or(dummy),
                        out_bind,
                        dummy,
                    ],
                    bytemuck::bytes_of(&pc),
                    nf_groups,
                    n_tokens,
                    1,
                )?;
            }
        }
        rec.compute_barrier();
    }
    Ok(())
}

/// Record 100% pure-integer exact Verbatim `FP32` Passthrough GEMV (`FormatId = 0`, `StickySuperAccI128`).
#[allow(clippy::too_many_arguments)]
pub fn record_fp32_passthrough(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    act_bind: BufferBinding,
    bias_bind: Option<BufferBinding>,
    out_bind: BufferBinding,
    n_tokens: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let pending = record_fp32_passthrough_producer(
        ctx, rec, scratch, weight, act_bind, bias_bind, out_bind, n_tokens, out_dtype, 0,
    )?;
    crate::next_gen_runtime::dispatch_matrix::record_batched_kulisch_indirects(
        rec,
        &[pending],
        true,
        |rec, item| record_fp32_passthrough_cold_indirect(ctx, rec, item),
    )
}


/// Record bit-exact `FP32` embedding gather from `FormatId::Fp32SevenOctaveSplitDraft = 12`.
pub fn record_fp32_seven_octave_embed_gather(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    token_id_bind: BufferBinding,
    aux_word_offset: u32,
    out_bind: BufferBinding,
    n_tokens: u32,
) -> Result<(), String> {
    let mut pc = build_fp32_push_constants(weight, n_tokens, false, false, NextGenDtype::Fp32, 0);
    pc.out_row_stride_u32 = pc.k; // embedding output stride is hidden_size = K
    pc.aux_word_offset = aux_word_offset;
    let pipe = ctx.load_pipeline(
        "embed_fp32_gather_seven_octave_core13",
        NextGenLayoutKind::LayoutB,
        Some(64),
    )?;
    let dummy = ctx.dummy_binding();
    let b2 = weight
        .weight_buf2
        .as_deref()
        .map(BufferBinding::whole)
        .ok_or_else(|| "FormatId 12 embed_bf16_chained_popcount_gather_core13 requires weight_buf2".to_string())?;
    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight.weight_buf1),
            b2,
            dummy,
            dummy,
            out_bind,
            token_id_bind,
        ],
        bytemuck::bytes_of(&pc),
        pc.num_blk64,
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::seven_octave_split_draft_fp32::encode_fp32_seven_octave_split_draft_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header};
    use std::sync::Arc;

    fn fp32_bits_match_or_both_nan(got: u32, expected: u32) -> bool {
        let got_nan = ((got >> 23) & 0xFF) == 0xFF && (got & 0x7F_FFFF) != 0;
        let exp_nan = ((expected >> 23) & 0xFF) == 0xFF && (expected & 0x7F_FFFF) != 0;
        if got_nan && exp_nan {
            true
        } else {
            got == expected
        }
    }

    #[test]
    fn test_fp32_seven_octave_deep_bands_ragged_and_nonfinite_exact() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let (rows, cols) = (19usize, 135usize); // ragged M % 16 != 0 and K % 64 != 0

        // Build weights exercising:
        // - DualDense + deep_bands (>= 18 octaves below row max across BOTH superblocks!)
        // - exact ±0.0, subnormals, normal weights
        let mut w_fp32 = vec![0u32; rows * cols];
        for r in 0..rows {
            for c in 0..cols {
                let bits = if r == 0 && c == 0 {
                    0x0000_0000 // +0.0 (will multiply +Inf in non-finite test -> NaN!)
                } else if r == 1 && c == 0 {
                    0x8000_0000 // -0.0
                } else if r == 2 && c == 5 {
                    0x0000_0015 // tiny +subnormal
                } else if (r + c) % 17 == 0 {
                    // Deep-band escaped weight: 20 octaves below row max (exp 110 vs 130)
                    let sgn = ((r ^ c) & 1) as u32;
                    let mant = ((r * 7919 + c * 104729) as u32) & 0x7F_FFFF;
                    (sgn << 31) | (110u32 << 23) | mant
                } else if (r + c) % 11 == 0 {
                    // Band-1 weight (8..13 octaves below row max)
                    let sgn = ((r + c) & 1) as u32;
                    let exp = 120u32 + ((c % 3) as u32);
                    let mant = ((r * 3571 + c * 4099) as u32) & 0x7F_FFFF;
                    (sgn << 31) | (exp << 23) | mant
                } else {
                    // Band-0 weight (0..6 octaves below row max = 130)
                    let sgn = ((r * 3 + c) & 1) as u32;
                    let exp = 125u32 + ((c % 6) as u32);
                    let mant = ((r * 131 + c * 997) as u32) & 0x7F_FFFF;
                    (sgn << 31) | (exp << 23) | mant
                };
                w_fp32[r * cols + c] = bits;
            }
        }

        let enc = encode_fp32_seven_octave_split_draft_tensor(&w_fp32, rows, cols)
            .expect("encode format 12");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().expect("buf2"));
        let h1 = Buffer1Header::parse_bytes(b1_bytes).expect("buf1 header");
        let h2 = Buffer2Header::parse_bytes(b2_bytes).expect("buf2 header");
        assert!(
            h1.has_deep_bands(),
            "test matrix must exercise deep_bands (Bug A regression check)"
        );

        let w_f12 = LoadedNextGenWeight {
            logical_name: "test.fp32_f12".to_string(),
            format_id: FormatId::Fp32SevenOctaveSplitDraft,
            orig_dtype: "F32".to_string(),
            orig_shape: vec![rows, cols],
            buf1_header: Some(h1),
            buf2_header: Some(h2),
            weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
            weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let w_pt = LoadedNextGenWeight {
            logical_name: "test.fp32_pt".to_string(),
            format_id: FormatId::Passthrough,
            orig_dtype: "F32".to_string(),
            orig_shape: vec![rows, cols],
            buf1_header: None,
            buf2_header: None,
            weight_buf1: Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&w_fp32))
                    .unwrap(),
            ),
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };

        // 5 tokens: tokens 0..3 finite (incl. deep-span activations), token 4 has +Inf at col 0
        // (multiplying w[0,0] = +0.0 -> must yield NaN on ALL exact kernels, Bug C check!)
        let n_tokens = 5usize;
        let mut x_fp32 = vec![0u32; n_tokens * cols];
        for t in 0..n_tokens {
            for c in 0..cols {
                let bits = if t == 4 && c == 0 {
                    0x7F80_0000 // +Inf
                } else if t == 3 && c == 17 {
                    // Deep activation (18 octaves below token max)
                    let mant = ((t * 17 + c * 31) as u32) & 0x7F_FFFF;
                    (108u32 << 23) | mant
                } else {
                    let sgn = ((t + c) & 1) as u32;
                    let exp = 122u32 + (((t * 3 + c) % 7) as u32);
                    let mant = ((t * 503 + c * 257) as u32) & 0x7F_FFFF;
                    (sgn << 31) | (exp << 23) | mant
                };
                x_fp32[t * cols + c] = bits;
            }
        }
        let x_buf = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&x_fp32))
            .unwrap();

        // 1. Reference: pure-integer StickySuperAccI128 Passthrough for N=5
        let out_pt_buf = ctx
            .allocator
            .alloc_device_buffer(n_tokens * rows * 4)
            .unwrap();
        let mut scratch = crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch::allocate(
            &ctx,
            n_tokens as u32,
            cols as u32,
            rows as u32,
        )
        .unwrap();
        {
            let mut rec = ctx.begin_recording(true).unwrap();
            record_fp32_passthrough(
                &ctx,
                &mut rec,
                &mut scratch,
                &w_pt,
                BufferBinding::whole(&x_buf),
                None,
                BufferBinding::whole(&out_pt_buf),
                n_tokens as u32,
                NextGenDtype::Fp32,
            )
            .unwrap();
            let cb = rec.finish().unwrap();
            ctx.submit_and_wait(&cb).unwrap();
        }
        let out_pt_bytes = ctx
            .download_from_device(&out_pt_buf, 0, n_tokens * rows * 4)
            .unwrap();
        let out_pt: &[u32] = bytemuck::cast_slice(&out_pt_bytes);
        // Confirm reference itself produces NaN for (tok=4, row=0) via 0.0 * +Inf
        assert!(
            ((out_pt[4 * rows] >> 23) & 0xFF) == 0xFF && (out_pt[4 * rows] & 0x7F_FFFF) != 0,
            "Passthrough reference must yield NaN for 0.0 * +Inf at tok=4, row=0 (got 0x{:08x})",
            out_pt[4 * rows]
        );

        // 2. Check gemv_fp32_exact_n1_core13 (N=1 for token 0 AND N=1 for token 4 with +Inf)
        for &tok in &[0usize, 4usize] {
            let x_one = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_fp32[tok * cols..(tok + 1) * cols]))
                .unwrap();
            let out_n1_buf = ctx
                .allocator
                .alloc_device_buffer(rows * 4)
                .unwrap();
            {
                let mut rec = ctx.begin_recording(true).unwrap();
                record_fp32_seven_octave_verify(
                    &ctx,
                    &mut rec,
                    &w_f12,
                    BufferBinding::whole(&x_one),
                    None,
                    BufferBinding::whole(&out_n1_buf),
                    1,
                    NextGenDtype::Fp32,
                )
                .unwrap();
                let cb = rec.finish().unwrap();
                ctx.submit_and_wait(&cb).unwrap();
            }
            let got_bytes = ctx
                .download_from_device(&out_n1_buf, 0, rows * 4)
                .unwrap();
            let got: &[u32] = bytemuck::cast_slice(&got_bytes);
            for r in 0..rows {
                assert!(
                    fp32_bits_match_or_both_nan(got[r], out_pt[tok * rows + r]),
                    "gemv_fp32_exact_n1_core13 mismatch at tok={} row={}: got=0x{:08x} expected=0x{:08x}",
                    tok,
                    r,
                    got[r],
                    out_pt[tok * rows + r]
                );
            }
        }

        // 3. Check gemm_fp32_seven_octave_verify_core13 (N=5)
        let out_swar_buf = ctx
            .allocator
            .alloc_device_buffer(n_tokens * rows * 4)
            .unwrap();
        {
            let mut rec = ctx.begin_recording(true).unwrap();
            record_fp32_seven_octave_verify(
                &ctx,
                &mut rec,
                &w_f12,
                BufferBinding::whole(&x_buf),
                None,
                BufferBinding::whole(&out_swar_buf),
                n_tokens as u32,
                NextGenDtype::Fp32,
            )
            .unwrap();
            let cb = rec.finish().unwrap();
            ctx.submit_and_wait(&cb).unwrap();
        }
        let swar_bytes = ctx
            .download_from_device(&out_swar_buf, 0, n_tokens * rows * 4)
            .unwrap();
        let out_swar: &[u32] = bytemuck::cast_slice(&swar_bytes);
        for idx in 0..(n_tokens * rows) {
            assert!(
                fp32_bits_match_or_both_nan(out_swar[idx], out_pt[idx]),
                "verify_swar mismatch at tok={} row={}: got=0x{:08x} expected=0x{:08x}",
                idx / rows,
                idx % rows,
                out_swar[idx],
                out_pt[idx]
            );
        }

        // 5. Check embed_fp32_gather_seven_octave_core13 on ragged rows (incl. row 0, row 2, row 18)
        let tok_ids: [u32; 3] = [0, 2, 18];
        let tok_id_buf = ctx
            .alloc_and_upload_device(bytemuck::cast_slice(&tok_ids))
            .unwrap();
        let emb_out_buf = ctx
            .allocator
            .alloc_device_buffer(tok_ids.len() * cols * 4)
            .unwrap();
        {
            let mut rec = ctx.begin_recording(true).unwrap();
            record_fp32_seven_octave_embed_gather(
                &ctx,
                &mut rec,
                &w_f12,
                BufferBinding::whole(&tok_id_buf),
                0,
                BufferBinding::whole(&emb_out_buf),
                tok_ids.len() as u32,
            )
            .unwrap();
            let cb = rec.finish().unwrap();
            ctx.submit_and_wait(&cb).unwrap();
        }
        let emb_bytes = ctx
            .download_from_device(&emb_out_buf, 0, tok_ids.len() * cols * 4)
            .unwrap();
        let emb_got: &[u32] = bytemuck::cast_slice(&emb_bytes);
        for (ti, &tid_val) in tok_ids.iter().enumerate() {
            let row = tid_val as usize;
            for c in 0..cols {
                assert_eq!(
                    emb_got[ti * cols + c],
                    w_fp32[row * cols + c],
                    "embed_bf16_chained_popcount_gather_core13 ragged+deep_bands mismatch at row={} col={}",
                    row,
                    c
                );
            }
        }
    }
}
