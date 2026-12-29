// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Runtime Draft (`N = 1`) and Exact Verify (`N >= 1`, `Tier A` `CoopMat` + `Tier B` `OpSDot`
//! + `Tier C` `SWAR` + Split-K `RNE` epilogue) dispatchers for
//! `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`
//! (`engine/src/next_gen_runtime/fp8_seven_octave/mod.rs`).
//!
//! Backed formally by `BitLock.NextGenFp8SevenOctaveSpec` (`Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::next_gen_runtime::subtractive_seven_octave::clamp_subtractive_wg_size;
use crate::next_gen_runtime::abi::{
    FormatId, NextGenDtype, NextGenLayoutKind, PC_FLAG_HAS_BIAS, PC_FLAG_IS_MODE_A_DRAFT,
    PC_FLAG_IS_SPLIT_K_PASS1, PC_FLAG_KULISCH_SLOT_1,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_coop_mat, ctx_has_int_dot, record_batched_kulisch_indirects, KulischLaneLease,
    MatrixDispatchScratch, KULISCH_COLD_LANES,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

pub mod moe_dispatch;
pub(crate) use moe_dispatch::{
    can_use_fp8_seven_octave_moe, record_fp8_seven_octave_moe_3d,
    record_fp8_seven_octave_moe_3d_pair,
};

/// Dedicated `112 B` (`28 x u32`) Push Constants matching `gpu_vulkan/next_gen/fp8/include/fp8_seven_octave_abi.glsl`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct Fp8SevenOctavePushConstants {
    pub m: u32,
    pub n: u32,
    pub k: u32,
    pub num_blk64: u32,
    pub flags: u32,
    pub split_k_slices: u32,
    pub split_k_tiles_per_slice: u32,
    pub num_experts_or_survivors: u32,
    pub buf1_tiles_data_u32: u32,
    pub buf2_tile_off_u32: u32,
    pub buf2_tiles_data_u32: u32,
    pub weight_scale_bf16_u32: u32,
    pub act_sliced_base_u32: u32,
    pub act_raw_bf16_base_u32: u32,
    pub out_row_stride_u32: u32,
    pub bias_word_offset: u32,
    pub num_m_tiles: u32,
    pub recip_num_blk64_mul: u32,
    pub recip_num_blk64_shift: u32,
    pub token_offset: u32,
    pub aux_word_offset: u32,
    pub moe_expert_desc_u32: u32,
    pub split_k_output_stride_u32: u32,
    pub extra_control_flags: u32,
    pub raw_act_token_stride_u32: u32,
    pub sliced_act_token_stride_u32: u32,
    pub layer_debug_tag: u32,
    pub unused_zero_guard: u32,
}

const _: () = assert!(std::mem::size_of::<Fp8SevenOctavePushConstants>() == 112);

/// Return `true` when `weight` uses `FormatId::Fp8E4M3SevenOctaveSplitDraft` (`FormatId = 14`).
#[inline]
pub fn is_fp8_seven_octave_weight(weight: &LoadedNextGenWeight) -> bool {
    weight.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
}

#[inline]
pub(crate) const fn pack_fp8_flags(out_dtype: NextGenDtype, act_dtype: NextGenDtype, fmt: FormatId) -> u32 {
    out_dtype.as_u32() | (act_dtype.as_u32() << 4) | (fmt.as_u32() << 8)
}

/// Extract the `BF16` scalar `weight_scale` bits persisted in `Fp8SevenOctaveBuffer1Header` word `8`
/// (mapped onto `Buffer1Header.csr_rowptr_word_off` in shared `Buffer1Header` parsing).
#[inline]
fn fp8_weight_scale_bf16_u32(weight: &LoadedNextGenWeight) -> u32 {
    weight
        .buf1_header
        .map(|h| h.csr_rowptr_word_off & 0xFFFF)
        .filter(|&bits| bits != 0 && bits != 0xFFFF)
        .unwrap_or(0x3F80)
}

/// Record Mode-A `N = 1` Draft GEMV for `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`
/// (`5.0625 bpw` fixed-stride Buffer 1 only, inline raw `BF16` Stage-A, 0 Stage-A launch).
#[allow(clippy::too_many_arguments)]
pub fn record_fp8_seven_octave_draft_n1(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let hdr1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing Fp8SevenOctave Buffer1Header", weight.logical_name))?;
    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16);
    let num_blk64 = orig_k.div_ceil(64);
    let raw_act_token_stride_u32 = orig_k.div_ceil(2);

    let has_int_dot = ctx_has_int_dot(ctx);
    let num_cus = ctx.estimated_compute_units().max(1);
    let desired_wg_x = if num_m_tiles < num_cus.saturating_mul(4) && num_blk64 >= 16 {
        256u32
    } else {
        128u32
    };
    let wg_x = desired_wg_x.min(ctx.profile.default_local_size_x.max(64));
    let shader_name = if has_int_dot {
        "gemv_fp8_draft_seven_octave_sdot"
    } else {
        "gemv_fp8_draft_seven_octave_core13"
    };

    let mut flags = pack_fp8_flags(
        out_dtype,
        NextGenDtype::Bf16,
        FormatId::Fp8E4M3SevenOctaveSplitDraft,
    ) | PC_FLAG_IS_MODE_A_DRAFT;
    if bias.is_some() {
        flags |= PC_FLAG_HAS_BIAS;
    }

    let dummy_binding = BufferBinding::whole(&scratch.act_subblock_norms_buf);
    let (bias_binding, bias_word_offset) = match bias {
        Some((b, off)) => (b, off),
        None => (dummy_binding, 0),
    };
    let buf2_binding = weight
        .weight_buf2
        .as_ref()
        .map(|b| BufferBinding::whole(b))
        .unwrap_or(dummy_binding);
    let aux_binding = dummy_binding;

    let hdr2_tile_off = weight.buf2_header.map(|h| h.tile_off_word_off).unwrap_or(0);
    let hdr2_tiles_data = weight.buf2_header.map(|h| h.tiles_data_word_off).unwrap_or(0);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_x))?;
    let pc = Fp8SevenOctavePushConstants {
        m: orig_m,
        n: n_tokens.max(1),
        k: orig_k,
        num_blk64,
        flags,
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: hdr1.tiles_data_word_off,
        buf2_tile_off_u32: hdr2_tile_off,
        buf2_tiles_data_u32: hdr2_tiles_data,
        weight_scale_bf16_u32: fp8_weight_scale_bf16_u32(weight),
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32,
        bias_word_offset,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset,
        aux_word_offset: 0,
        moe_expert_desc_u32: 0,
        split_k_output_stride_u32: 0,
        extra_control_flags: 0,
        raw_act_token_stride_u32,
        sliced_act_token_stride_u32: 0,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };

    rec.dispatch_raw_pc(
        &pipe,
        &[
            BufferBinding::whole(&weight.weight_buf1),
            buf2_binding,
            input_act,
            bias_binding,
            output,
            aux_binding,
        ],
        bytemuck::bytes_of(&pc),
        num_m_tiles,
        1,
        1,
    )?;
    rec.compute_barrier();
    Ok(())
}


struct PendingFp8DenseCold {
    weight_buf1: BufferBinding,
    weight_buf2: BufferBinding,
    input_act: BufferBinding,
    bias_binding: BufferBinding,
    output_buf: BufferBinding,
    push_constants: Fp8SevenOctavePushConstants,
    kulisch_lane: KulischLaneLease,
}

/// Dispatch one or more `epilogue_fp8_kulisch_cold_seven_octave_core13` (`LayoutB`, `WG=64`)
/// indirect failovers sharing a single `compute_to_indirect` and `compute_and_indirect_read_to_compute`
/// barrier pair.
fn record_fp8_dense_cold_indirects(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    pending_items: &[PendingFp8DenseCold],
) -> Result<(), String> {
    let cold_pipe = ctx.load_pipeline(
        "epilogue_fp8_kulisch_cold_seven_octave_core13",
        NextGenLayoutKind::LayoutB,
        Some(clamp_subtractive_wg_size(ctx, 64)),
    )?;
    record_batched_kulisch_indirects(rec, pending_items, true, |rec, item| {
        rec.dispatch_indirect_raw_pc(
            &cold_pipe,
            &[
                item.weight_buf1,
                item.weight_buf2,
                item.input_act,
                item.bias_binding,
                item.output_buf,
                item.kulisch_lane.worklist_binding,
            ],
            bytemuck::bytes_of(&item.push_constants),
            item.kulisch_lane.indirect_buffer,
            item.kulisch_lane.indirect_offset,
        )
    })
}

/// Concurrent sibling dispatcher for QKV and Gate+Up FP8 projections sharing one `input_act`:
/// eliminates 66 serial `compute_barrier()`s per token in Draft & Exact `N = 1`, and shares
/// a single Stage-A pre-slice across all siblings in Verify `N >= 2`.
#[allow(clippy::too_many_arguments)]
pub fn record_fp8_seven_octave_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_act: BufferBinding,
    n_tokens: u32,
    is_mode_a_draft: bool,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if siblings.is_empty() || n_tokens == 0 {
        return Ok(());
    }
    let dummy_binding = BufferBinding::whole(&scratch.act_subblock_norms_buf);

    // Case 1: Mode-A Draft (N = 1) — dispatch all siblings concurrently with 1 trailing barrier!
    if is_mode_a_draft && n_tokens == 1 {
        let has_int_dot = ctx_has_int_dot(ctx);
        let num_cus = ctx.estimated_compute_units().max(1);
        let (sum_num_m_tiles, min_blk64) =
            siblings.iter().fold((0u32, u32::MAX), |(m_sum, k_min), &(w, _, _)| {
                match w.buf1_header.as_ref() {
                    Some(h) => (
                        m_sum.saturating_add(h.orig_m.div_ceil(16)),
                        k_min.min(h.orig_k.div_ceil(64)),
                    ),
                    None => (m_sum, 0),
                }
            });
        let desired_wg_x = if sum_num_m_tiles < num_cus.saturating_mul(4) && min_blk64 >= 16 {
            256u32
        } else {
            128u32
        };
        let wg_x = desired_wg_x.min(ctx.profile.default_local_size_x.max(64));
        let all_have_buf2 = siblings
            .iter()
            .all(|&(w, _, _)| w.weight_buf2.is_some() && w.buf2_header.is_some());
        let use_sdot_draft = has_int_dot && all_have_buf2;
        let shader_name = if use_sdot_draft {
            "gemv_fp8_draft_seven_octave_sdot"
        } else {
            "gemv_fp8_draft_seven_octave_core13"
        };
        let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_x))?;
        for &(weight, bias_opt, output) in siblings {
            let hdr1 = weight.buf1_header.ok_or_else(|| {
                format!("{}: missing Fp8SevenOctave Buffer1Header", weight.logical_name)
            })?;
            let orig_m = hdr1.orig_m;
            let orig_k = hdr1.orig_k;
            let num_m_tiles = orig_m.div_ceil(16);
            let num_blk64 = orig_k.div_ceil(64);
            let out_row_stride_u32 = match out_dtype {
                NextGenDtype::Fp32 => orig_m,
                _ => orig_m.div_ceil(2),
            };
            let mut flags = pack_fp8_flags(
                out_dtype,
                NextGenDtype::Bf16,
                FormatId::Fp8E4M3SevenOctaveSplitDraft,
            ) | PC_FLAG_IS_MODE_A_DRAFT;
            let bias_binding = match bias_opt {
                Some(b) => {
                    flags |= PC_FLAG_HAS_BIAS;
                    b
                }
                None => dummy_binding,
            };
            let (buf2_binding, hdr2_tile_off, hdr2_tiles_data) = if use_sdot_draft {
                let buf2 = weight.weight_buf2.as_ref().ok_or_else(|| {
                    format!("{}: missing Fp8SevenOctave weight_buf2", weight.logical_name)
                })?;
                let hdr2 = weight.buf2_header.ok_or_else(|| {
                    format!("{}: missing Fp8SevenOctave Buffer2Header", weight.logical_name)
                })?;
                (
                    BufferBinding::whole(buf2),
                    hdr2.tile_off_word_off,
                    hdr2.tiles_data_word_off,
                )
            } else {
                (dummy_binding, 0, 0)
            };
            let pc = Fp8SevenOctavePushConstants {
                m: orig_m,
                n: 1,
                k: orig_k,
                num_blk64,
                flags,
                split_k_slices: 1,
                split_k_tiles_per_slice: num_blk64,
                num_experts_or_survivors: 1,
                buf1_tiles_data_u32: hdr1.tiles_data_word_off,
                buf2_tile_off_u32: hdr2_tile_off,
                buf2_tiles_data_u32: hdr2_tiles_data,
                weight_scale_bf16_u32: fp8_weight_scale_bf16_u32(weight),
                act_sliced_base_u32: 0,
                act_raw_bf16_base_u32: 0,
                out_row_stride_u32,
                bias_word_offset: 0,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                token_offset: 0,
                aux_word_offset: 0,
                moe_expert_desc_u32: 0,
                split_k_output_stride_u32: 0,
                extra_control_flags: 0,
                raw_act_token_stride_u32: orig_k.div_ceil(2),
                sliced_act_token_stride_u32: 0,
                layer_debug_tag: 0,
                unused_zero_guard: 0,
            };
            rec.dispatch_raw_pc(
                &pipe,
                &[
                    BufferBinding::whole(&weight.weight_buf1),
                    buf2_binding,
                    input_act,
                    bias_binding,
                    output,
                    dummy_binding,
                ],
                bytemuck::bytes_of(&pc),
                num_m_tiles,
                1,
                1,
            )?;
        }
        rec.compute_barrier();
        return Ok(());
    }

    // Case 2: Exact N = 1 (Universal OpSDot across S in {8, 16, 32, 64}) — batch siblings in chunks
    // of `KULISCH_COLD_LANES` with 1 batched `compute_to_indirect` + cold indirects +
    // `compute_and_indirect_read_to_compute` per chunk!
    if !is_mode_a_draft && n_tokens == 1 && ctx_has_int_dot(ctx) {
        let exact_wg_x = 256u32.min(ctx.profile.default_local_size_x.max(64));
        let exact_pipe = ctx.load_pipeline(
            "gemv_fp8_exact_n1_sdot",
            NextGenLayoutKind::LayoutE,
            Some(exact_wg_x),
        )?;
        for chunk in siblings.chunks(KULISCH_COLD_LANES) {
            let mut pending_cold = Vec::with_capacity(chunk.len());
            for (lane_index, &(weight, bias_opt, output)) in chunk.iter().enumerate() {
                let hdr1 = weight.buf1_header.ok_or_else(|| {
                    format!("{}: missing Fp8SevenOctave Buffer1Header", weight.logical_name)
                })?;
                let hdr2 = weight.buf2_header.ok_or_else(|| {
                    format!("{}: missing Fp8SevenOctave Buffer2Header", weight.logical_name)
                })?;
                let buf2 = weight.weight_buf2.as_ref().ok_or_else(|| {
                    format!("{}: missing Fp8SevenOctave weight_buf2", weight.logical_name)
                })?;
                let orig_m = hdr1.orig_m;
                let orig_k = hdr1.orig_k;
                let num_m_tiles = orig_m.div_ceil(16);
                let num_blk64 = orig_k.div_ceil(64);
                let out_row_stride_u32 = match out_dtype {
                    NextGenDtype::Fp32 => orig_m,
                    _ => orig_m.div_ceil(2),
                };
                let kulisch_lane = scratch.lease_kulisch_lane(lane_index);
                let mut exact_flags = pack_fp8_flags(
                    out_dtype,
                    NextGenDtype::Bf16,
                    FormatId::Fp8E4M3SevenOctaveSplitDraft,
                ) | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                let bias_binding = match bias_opt {
                    Some(b) => {
                        exact_flags |= PC_FLAG_HAS_BIAS;
                        b
                    }
                    None => dummy_binding,
                };
                let exact_pc = Fp8SevenOctavePushConstants {
                    m: orig_m,
                    n: 1,
                    k: orig_k,
                    num_blk64,
                    flags: exact_flags,
                    split_k_slices: 1,
                    split_k_tiles_per_slice: num_blk64,
                    num_experts_or_survivors: 1,
                    buf1_tiles_data_u32: hdr1.tiles_data_word_off,
                    buf2_tile_off_u32: hdr2.tile_off_word_off,
                    buf2_tiles_data_u32: hdr2.tiles_data_word_off,
                    weight_scale_bf16_u32: fp8_weight_scale_bf16_u32(weight),
                    act_sliced_base_u32: 0,
                    act_raw_bf16_base_u32: 0,
                    out_row_stride_u32,
                    bias_word_offset: 0,
                    num_m_tiles,
                    recip_num_blk64_mul: 0,
                    recip_num_blk64_shift: 0,
                    token_offset: 0,
                    aux_word_offset: 0,
                    moe_expert_desc_u32: 0,
                    split_k_output_stride_u32: 0,
                    extra_control_flags: 0,
                    raw_act_token_stride_u32: orig_k.div_ceil(2),
                    sliced_act_token_stride_u32: 0,
                    layer_debug_tag: 0,
                    unused_zero_guard: 0,
                };
                let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
                let weight_buf2 = BufferBinding::whole(buf2);
                rec.dispatch_raw_pc(
                    &exact_pipe,
                    &[
                        weight_buf1,
                        weight_buf2,
                        input_act,
                        bias_binding,
                        output,
                        dummy_binding,
                        kulisch_lane.producer_binding,
                    ],
                    bytemuck::bytes_of(&exact_pc),
                    num_m_tiles,
                    1,
                    1,
                )?;
                pending_cold.push(PendingFp8DenseCold {
                    weight_buf1,
                    weight_buf2,
                    input_act,
                    bias_binding,
                    output_buf: output,
                    push_constants: exact_pc,
                    kulisch_lane,
                });
            }
            record_fp8_dense_cold_indirects(ctx, rec, &pending_cold)?;
        }
        return Ok(());
    }

    // Case 3: Verify N >= 2 — share ONE Stage-A pre-slice across all siblings sharing `input_act`!
    // Pairwise-disjoint output-buffer guard: if any two siblings alias the same output range,
    // fall back cleanly to serial Verify.
    let outputs_disjoint = {
        let mut ok = true;
        for i in 0..siblings.len() {
            let a = siblings[i].2;
            let a_end = a.offset.saturating_add(a.range);
            for j in (i + 1)..siblings.len() {
                let b = siblings[j].2;
                let b_end = b.offset.saturating_add(b.range);
                if a.buffer == b.buffer && a.offset < b_end && b.offset < a_end {
                    ok = false;
                }
            }
        }
        ok
    };
    if !outputs_disjoint {
        for &(w, bias_opt, out) in siblings {
            let b = bias_opt.map(|bb| (bb, 0u32));
            let stride = match out_dtype {
                NextGenDtype::Fp32 => w.buf1_header.map(|h| h.orig_m).unwrap_or(0),
                _ => w.buf1_header.map(|h| h.orig_m.div_ceil(2)).unwrap_or(0),
            };
            record_fp8_seven_octave_verify(
                ctx, rec, scratch, w, input_act, b, out, n_tokens, 0, stride, out_dtype,
            )?;
        }
        return Ok(());
    }

    let first_hdr1 = siblings[0].0.buf1_header.ok_or_else(|| {
        format!("{}: missing Fp8SevenOctave Buffer1Header", siblings[0].0.logical_name)
    })?;
    let shared_k = first_hdr1.orig_k;
    let shared_num_blk64 = shared_k.div_ceil(64);
    let shared_raw_stride = shared_k.div_ceil(2);
    let needed_sliced_bytes = (n_tokens as usize) * (shared_num_blk64 as usize) * 208usize;
    if needed_sliced_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "FP8 sibling Stage-A requires {} B for N={} K={}, exceeding sliced_act_buf {} B",
            needed_sliced_bytes, n_tokens, shared_k, scratch.sliced_act_buf.byte_len
        ));
    }
    let stage_a_pipe = ctx.load_pipeline(
        "stage_a_fp8_activation_preslice_bf16_verify_core13",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    let stage_a_pc = Fp8SevenOctavePushConstants {
        m: first_hdr1.orig_m,
        n: n_tokens,
        k: shared_k,
        num_blk64: shared_num_blk64,
        flags: pack_fp8_flags(
            out_dtype,
            NextGenDtype::Bf16,
            FormatId::Fp8E4M3SevenOctaveSplitDraft,
        ),
        split_k_slices: 1,
        split_k_tiles_per_slice: shared_num_blk64,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: first_hdr1.tiles_data_word_off,
        buf2_tile_off_u32: 0,
        buf2_tiles_data_u32: 0,
        weight_scale_bf16_u32: 0x3F80,
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32: 0,
        bias_word_offset: 0,
        num_m_tiles: first_hdr1.orig_m.div_ceil(16),
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset: 0,
        aux_word_offset: 0,
        moe_expert_desc_u32: 0,
        split_k_output_stride_u32: 0,
        extra_control_flags: 0,
        raw_act_token_stride_u32: shared_raw_stride,
        sliced_act_token_stride_u32: shared_num_blk64 * 52,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };
    rec.dispatch_raw_pc(
        &stage_a_pipe,
        &[
            input_act,
            dummy_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            dummy_binding,
        ],
        bytemuck::bytes_of(&stage_a_pc),
        shared_num_blk64,
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    scratch.clear_stage_a_cache();

    // Unlock de-uberized Split-K CoopMat (`n4/n8/n16`, `row_deep_72`, `LDS=9,216 B`) across N >= 4.
    // Whenever a sibling falls back to `desired_slices == 1` (`!is_split_k`), dispatch the full
    // `gemm_fp8_seven_octave_verify_coop` pipeline (never a Split-K-only shader with slices == 1).
    let use_coop = n_tokens >= 4
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let (max_tok, coop_splitk_shader) = if use_coop {
        if n_tokens <= 4 {
            (4u32, "gemm_fp8_seven_octave_verify_splitk_n4_coop")
        } else if n_tokens <= 8 {
            (8u32, "gemm_fp8_seven_octave_verify_splitk_n8_coop")
        } else {
            (16u32, "gemm_fp8_seven_octave_verify_splitk_n16_coop")
        }
    } else {
        (16u32, "gemm_fp8_seven_octave_verify_coop")
    };
    let num_token_tiles = n_tokens.div_ceil(max_tok);
    let (verify_shader, wg_x, active_sg) = if use_coop {
        // lx=128 keeps Wave32 LDS=9,216 B / VGPR=96 (no LDS occupancy cliff).
        let coop_wg_x = clamp_subtractive_wg_size(ctx, 128).max(ctx.base_spec.subgroup_size);
        let sg = (coop_wg_x / ctx.base_spec.subgroup_size).min(8).max(1);
        (coop_splitk_shader, coop_wg_x, sg)
    } else if ctx_has_int_dot(ctx) {
        ("gemm_fp8_seven_octave_verify_sdot", 256u32, 1u32)
    } else {
        ("gemm_fp8_seven_octave_verify_core13", 256u32, 1u32)
    };
    let verify_pipe =
        ctx.load_pipeline(verify_shader, NextGenLayoutKind::LayoutE, Some(wg_x))?;
    let ep_pipe = ctx.load_pipeline(
        "epilogue_fp8_splitk_rne_core13",
        NextGenLayoutKind::LayoutA,
        Some(256),
    )?;
    let num_cus = ctx.estimated_compute_units().max(1);
    let fp8_splitk_wg_threshold = num_cus.saturating_mul(6);
    let slice_align = (ctx.caps.min_storage_buffer_offset_alignment as usize).max(256);

    // Sibling-group sum_grid_x prevents useless Split-K on gate+up while scaling Split-K=8..16 on narrow layers.
    let sum_grid_x: u32 = siblings
        .iter()
        .filter_map(|&(w, _, _)| w.buf1_header.as_ref())
        .map(|h| {
            let m_tiles = h.orig_m.div_ceil(16);
            if use_coop {
                m_tiles.div_ceil(active_sg)
            } else {
                m_tiles
            }
        })
        .sum();
    let group_desired_slices = if sum_grid_x.saturating_mul(num_token_tiles)
        <= fp8_splitk_wg_threshold
        && shared_num_blk64 >= 16
    {
        if use_coop
            && sum_grid_x.saturating_mul(num_token_tiles) <= num_cus
            && shared_num_blk64 >= 16
        {
            16u32.min(shared_num_blk64 / 2).max(1)
        } else if use_coop
            && sum_grid_x.saturating_mul(num_token_tiles) <= num_cus.saturating_mul(2)
            && shared_num_blk64 >= 32
        {
            8u32.min(shared_num_blk64 / 4).max(1)
        } else {
            4u32.min(shared_num_blk64 / 4).max(1)
        }
    } else {
        1u32
    };

    struct PendingSplitkEp {
        partials_binding: BufferBinding,
        bias_binding: BufferBinding,
        output_buf: BufferBinding,
        orig_m: u32,
        ep_pc: Fp8SevenOctavePushConstants,
        cold_item: PendingFp8DenseCold,
    }
    for chunk in siblings.chunks(KULISCH_COLD_LANES) {
        let mut partials_cursor = 0usize;
        let mut pending_splitk: Vec<PendingSplitkEp> = Vec::with_capacity(chunk.len());
        let mut pending_direct: Vec<PendingFp8DenseCold> = Vec::with_capacity(chunk.len());

        let flush_chunk = |pending_splitk: &mut Vec<PendingSplitkEp>,
                           pending_direct: &mut Vec<PendingFp8DenseCold>,
                           rec: &mut NextGenCommandRecorder<'_>|
         -> Result<(), String> {
            let mut all_cold: Vec<PendingFp8DenseCold> =
                Vec::with_capacity(pending_splitk.len() + pending_direct.len());
            if !pending_splitk.is_empty() {
                rec.compute_barrier();
                for ep in pending_splitk.drain(..) {
                    rec.dispatch_raw_pc(
                        &ep_pipe,
                        &[
                            ep.partials_binding,
                            ep.bias_binding,
                            ep.output_buf,
                            ep.cold_item.kulisch_lane.producer_binding,
                        ],
                        bytemuck::bytes_of(&ep.ep_pc),
                        ep.orig_m.div_ceil(256),
                        n_tokens,
                        1,
                    )?;
                    all_cold.push(ep.cold_item);
                }
            }
            all_cold.append(pending_direct);
            if !all_cold.is_empty() {
                record_fp8_dense_cold_indirects(ctx, rec, &all_cold)?;
            }
            Ok(())
        };

        for (lane_index, &(weight, bias_opt, output)) in chunk.iter().enumerate() {
            let hdr1 = weight.buf1_header.ok_or_else(|| {
                format!("{}: missing Fp8SevenOctave Buffer1Header", weight.logical_name)
            })?;
            let hdr2 = weight.buf2_header.ok_or_else(|| {
                format!("{}: missing Fp8SevenOctave Buffer2Header", weight.logical_name)
            })?;
            let buf2 = weight.weight_buf2.as_ref().ok_or_else(|| {
                format!("{}: missing Fp8SevenOctave weight_buf2", weight.logical_name)
            })?;
            let orig_m = hdr1.orig_m;
            let orig_k = hdr1.orig_k;
            let num_m_tiles = orig_m.div_ceil(16);
            let num_blk64 = orig_k.div_ceil(64);
            let grid_x = if use_coop {
                num_m_tiles.div_ceil(active_sg)
            } else {
                num_m_tiles
            };
            let out_row_stride_u32 = match out_dtype {
                NextGenDtype::Fp32 => orig_m,
                _ => orig_m.div_ceil(2),
            };
            let per_slice_elems = (n_tokens as usize) * (orig_m as usize);
            let max_slices_here = if per_slice_elems > 0 {
                (scratch.splitk_partials_buf.byte_len / (per_slice_elems * 16)).min(16) as u32
            } else {
                1
            };
            let min_blks_per_slice = if use_coop && group_desired_slices > 8 { 2 } else { 4 };
            let mut desired_slices = group_desired_slices
                .min(num_blk64 / min_blks_per_slice)
                .min(max_slices_here)
                .max(1);
            let mut partials_bytes = if desired_slices > 1 {
                (per_slice_elems * (desired_slices as usize) * 16)
                    .div_ceil(slice_align)
                    .saturating_mul(slice_align)
            } else {
                0
            };
            if desired_slices > 1 && partials_bytes > scratch.splitk_partials_buf.byte_len {
                desired_slices = desired_slices.saturating_sub(1).max(1);
                partials_bytes = if desired_slices > 1 {
                    (per_slice_elems * (desired_slices as usize) * 16)
                        .div_ceil(slice_align)
                        .saturating_mul(slice_align)
                } else {
                    0
                };
            }
            if desired_slices > 1
                && partials_cursor + partials_bytes > scratch.splitk_partials_buf.byte_len
            {
                // Flush in-flight siblings once so this sibling can claim a fresh slice from offset 0.
                flush_chunk(&mut pending_splitk, &mut pending_direct, rec)?;
                partials_cursor = 0;
                if partials_bytes > scratch.splitk_partials_buf.byte_len {
                    desired_slices = 1;
                }
            }
            let is_split_k = desired_slices > 1;
            let split_k_tiles_per_slice = num_blk64.div_ceil(desired_slices);
            let split_k_output_stride_u32 = if is_split_k {
                u32::try_from(per_slice_elems)
                    .map_err(|_| format!("FP8 split-K stride overflow: {}", per_slice_elems))?
            } else {
                0
            };

            let mut verify_flags = pack_fp8_flags(
                out_dtype,
                NextGenDtype::Bf16,
                FormatId::Fp8E4M3SevenOctaveSplitDraft,
            );
            let bias_binding = match bias_opt {
                Some(b) => {
                    verify_flags |= PC_FLAG_HAS_BIAS;
                    b
                }
                None => dummy_binding,
            };
            // Every sibling in the chunk leases its own unique Kulisch lane (partner clear stays disjoint!).
            let kulisch_lane = scratch.lease_kulisch_lane(lane_index);
            let (pass1_out_binding, pass1_kulisch_binding, partials_binding_opt) = if is_split_k {
                verify_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
                let slice_binding = BufferBinding::slice(
                    &scratch.splitk_partials_buf,
                    partials_cursor as u64,
                    partials_bytes as u64,
                );
                partials_cursor += partials_bytes;
                (slice_binding, dummy_binding, Some(slice_binding))
            } else {
                verify_flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                (output, kulisch_lane.producer_binding, None)
            };
            let verify_pc = Fp8SevenOctavePushConstants {
                m: orig_m,
                n: n_tokens,
                k: orig_k,
                num_blk64,
                flags: verify_flags,
                split_k_slices: desired_slices,
                split_k_tiles_per_slice,
                num_experts_or_survivors: 1,
                buf1_tiles_data_u32: hdr1.tiles_data_word_off,
                buf2_tile_off_u32: hdr2.tile_off_word_off,
                buf2_tiles_data_u32: hdr2.tiles_data_word_off,
                weight_scale_bf16_u32: fp8_weight_scale_bf16_u32(weight),
                act_sliced_base_u32: 0,
                act_raw_bf16_base_u32: 0,
                out_row_stride_u32,
                bias_word_offset: 0,
                num_m_tiles,
                recip_num_blk64_mul: 0,
                recip_num_blk64_shift: 0,
                token_offset: 0,
                aux_word_offset: 0,
                moe_expert_desc_u32: 0,
                split_k_output_stride_u32,
                extra_control_flags: 0,
                raw_act_token_stride_u32: shared_raw_stride,
                sliced_act_token_stride_u32: num_blk64 * 52,
                layer_debug_tag: 0,
                unused_zero_guard: 0,
            };
            let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
            let weight_buf2 = BufferBinding::whole(buf2);
            // Explicitly dispatch the full verify_coop pipeline whenever a CoopMat sibling falls back to !is_split_k.
            let direct_coop_pipe = if use_coop && !is_split_k {
                Some(ctx.load_pipeline(
                    "gemm_fp8_seven_octave_verify_coop",
                    NextGenLayoutKind::LayoutE,
                    Some(wg_x),
                )?)
            } else {
                None
            };
            let active_verify_pipe = direct_coop_pipe.as_ref().unwrap_or(&verify_pipe);
            rec.dispatch_raw_pc(
                active_verify_pipe,
                &[
                    weight_buf1,
                    weight_buf2,
                    BufferBinding::whole(&scratch.sliced_act_buf),
                    input_act,
                    pass1_out_binding,
                    bias_binding,
                    pass1_kulisch_binding,
                ],
                bytemuck::bytes_of(&verify_pc),
                grid_x,
                desired_slices,
                num_token_tiles,
            )?;
            let mut cold_pc = verify_pc;
            if let Some(partials_binding) = partials_binding_opt {
                cold_pc.flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
                pending_splitk.push(PendingSplitkEp {
                    partials_binding,
                    bias_binding,
                    output_buf: output,
                    orig_m,
                    ep_pc: cold_pc,
                    cold_item: PendingFp8DenseCold {
                        weight_buf1,
                        weight_buf2,
                        input_act,
                        bias_binding,
                        output_buf: output,
                        push_constants: cold_pc,
                        kulisch_lane,
                    },
                });
            } else {
                pending_direct.push(PendingFp8DenseCold {
                    weight_buf1,
                    weight_buf2,
                    input_act,
                    bias_binding,
                    output_buf: output,
                    push_constants: cold_pc,
                    kulisch_lane,
                });
            }
        }
        flush_chunk(&mut pending_splitk, &mut pending_direct, rec)?;
    }
    Ok(())
}


/// Record Exact Verify (`N >= 1`) for `FormatId::Fp8E4M3SevenOctaveSplitDraft = 14`:
/// Stage-A (`stage_a_fp8_activation_preslice_bf16_verify_core13`) -> `Tier A` `CoopMat` (or `Tier B/C` fallback) ->
/// optional Split-K `epilogue_fp8_splitk_rne_core13` when `split_k_slices > 1`.
#[allow(clippy::too_many_arguments)]
pub fn record_fp8_seven_octave_verify(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    weight: &LoadedNextGenWeight,
    input_act: BufferBinding,
    bias: Option<(BufferBinding, u32)>,
    output: BufferBinding,
    n_tokens: u32,
    token_offset: u32,
    out_row_stride_u32: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Ok(());
    }
    let hdr1 = weight
        .buf1_header
        .ok_or_else(|| format!("{}: missing Fp8SevenOctave Buffer1Header", weight.logical_name))?;
    let hdr2 = weight
        .buf2_header
        .ok_or_else(|| format!("{}: missing Fp8SevenOctave Buffer2Header", weight.logical_name))?;
    let buf2 = weight
        .weight_buf2
        .as_ref()
        .ok_or_else(|| format!("{}: missing Fp8SevenOctave weight_buf2", weight.logical_name))?;

    let orig_m = hdr1.orig_m;
    let orig_k = hdr1.orig_k;
    let num_m_tiles = orig_m.div_ceil(16);
    let num_blk64 = orig_k.div_ceil(64);
    let raw_act_token_stride_u32 = orig_k.div_ceil(2);
    let weight_scale_u32 = fp8_weight_scale_bf16_u32(weight);

    // Fast 1-dispatch universal exact N = 1 GEMV (`LayoutE` + zero-D2H cold Kulisch failover).
    if n_tokens == 1 && ctx_has_int_dot(ctx) {
        let kulisch_lane = scratch.lease_kulisch_lane(0);
        let mut exact_flags = pack_fp8_flags(
            out_dtype,
            NextGenDtype::Bf16,
            FormatId::Fp8E4M3SevenOctaveSplitDraft,
        ) | kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
        if bias.is_some() {
            exact_flags |= PC_FLAG_HAS_BIAS;
        }
        let dummy_binding = BufferBinding::whole(&scratch.act_subblock_norms_buf);
        let (bias_binding, bias_word_offset) = match bias {
            Some((b, off)) => (b, off),
            None => (dummy_binding, 0),
        };
        let exact_wg_x = 256u32.min(ctx.profile.default_local_size_x.max(64));
        let exact_pipe = ctx.load_pipeline(
            "gemv_fp8_exact_n1_sdot",
            NextGenLayoutKind::LayoutE,
            Some(exact_wg_x),
        )?;
        let exact_pc = Fp8SevenOctavePushConstants {
            m: orig_m,
            n: 1,
            k: orig_k,
            num_blk64,
            flags: exact_flags,
            split_k_slices: 1,
            split_k_tiles_per_slice: num_blk64,
            num_experts_or_survivors: 1,
            buf1_tiles_data_u32: hdr1.tiles_data_word_off,
            buf2_tile_off_u32: hdr2.tile_off_word_off,
            buf2_tiles_data_u32: hdr2.tiles_data_word_off,
            weight_scale_bf16_u32: weight_scale_u32,
            act_sliced_base_u32: 0,
            act_raw_bf16_base_u32: 0,
            out_row_stride_u32,
            bias_word_offset,
            num_m_tiles,
            recip_num_blk64_mul: 0,
            recip_num_blk64_shift: 0,
            token_offset,
            aux_word_offset: 0,
            moe_expert_desc_u32: 0,
            split_k_output_stride_u32: 0,
            extra_control_flags: 0,
            raw_act_token_stride_u32,
            sliced_act_token_stride_u32: 0,
            layer_debug_tag: 0,
            unused_zero_guard: 0,
        };
        let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
        let weight_buf2 = BufferBinding::whole(buf2);
        rec.dispatch_raw_pc(
            &exact_pipe,
            &[
                weight_buf1,
                weight_buf2,
                input_act,
                bias_binding,
                output,
                dummy_binding,
                kulisch_lane.producer_binding,
            ],
            bytemuck::bytes_of(&exact_pc),
            num_m_tiles,
            1,
            1,
        )?;
        let pending = PendingFp8DenseCold {
            weight_buf1,
            weight_buf2,
            input_act,
            bias_binding,
            output_buf: output,
            push_constants: exact_pc,
            kulisch_lane,
        };
        record_fp8_dense_cold_indirects(ctx, rec, &[pending])?;
        return Ok(());
    }

    // Ensure Stage-A sliced_act_buf has enough capacity (52 u32 = 208 B per (tok, blk64)).
    let needed_sliced_bytes = (n_tokens as usize) * (num_blk64 as usize) * 208usize;
    if needed_sliced_bytes > scratch.sliced_act_buf.byte_len {
        return Err(format!(
            "FP8 Stage-A requires {} B for N={} K={}, exceeding sliced_act_buf capacity {} B",
            needed_sliced_bytes, n_tokens, orig_k, scratch.sliced_act_buf.byte_len
        ));
    }

    // Step 1: Stage-A exact BF16 -> (x_hi, x_lo, max_exp, deep_mask, flags).
    let stage_a_pipe = ctx.load_pipeline(
        "stage_a_fp8_activation_preslice_bf16_verify_core13",
        NextGenLayoutKind::LayoutA,
        Some(64),
    )?;
    let stage_a_pc = Fp8SevenOctavePushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags: pack_fp8_flags(
            out_dtype,
            NextGenDtype::Bf16,
            FormatId::Fp8E4M3SevenOctaveSplitDraft,
        ),
        split_k_slices: 1,
        split_k_tiles_per_slice: num_blk64,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: hdr1.tiles_data_word_off,
        buf2_tile_off_u32: hdr2.tile_off_word_off,
        buf2_tiles_data_u32: hdr2.tiles_data_word_off,
        weight_scale_bf16_u32: weight_scale_u32,
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32,
        bias_word_offset: 0,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset,
        aux_word_offset: 0,
        moe_expert_desc_u32: 0,
        split_k_output_stride_u32: 0,
        extra_control_flags: 0,
        raw_act_token_stride_u32,
        sliced_act_token_stride_u32: num_blk64 * 52,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };
    let dummy_binding = BufferBinding::whole(&scratch.act_subblock_norms_buf);
    rec.dispatch_raw_pc(
        &stage_a_pipe,
        &[
            input_act,
            dummy_binding,
            BufferBinding::whole(&scratch.sliced_act_buf),
            dummy_binding,
        ],
        bytemuck::bytes_of(&stage_a_pc),
        num_blk64,
        n_tokens,
        1,
    )?;
    rec.compute_barrier();
    scratch.clear_stage_a_cache();

    // Step 2: Unlock de-uberized Tier-A Split-K CoopMat (`n4/n8/n16`, `row_deep_72`, `LDS=9,216 B`)
    // across N >= 4, falling back to full `gemm_fp8_seven_octave_verify_coop` whenever `!is_split_k`.
    let use_coop = n_tokens >= 4
        && ctx_has_coop_mat(ctx)
        && matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64);
    let (max_tok, coop_splitk_shader) = if use_coop {
        if n_tokens <= 4 {
            (4u32, "gemm_fp8_seven_octave_verify_splitk_n4_coop")
        } else if n_tokens <= 8 {
            (8u32, "gemm_fp8_seven_octave_verify_splitk_n8_coop")
        } else {
            (16u32, "gemm_fp8_seven_octave_verify_splitk_n16_coop")
        }
    } else {
        (16u32, "gemm_fp8_seven_octave_verify_coop")
    };
    let num_token_tiles = n_tokens.div_ceil(max_tok);

    let (wg_x, grid_x) = if use_coop {
        // lx=128 keeps Wave32 LDS=9,216 B / VGPR=96 (no LDS occupancy cliff).
        let coop_wg_x = clamp_subtractive_wg_size(ctx, 128).max(ctx.base_spec.subgroup_size);
        let active_sg = (coop_wg_x / ctx.base_spec.subgroup_size).min(8).max(1);
        (coop_wg_x, num_m_tiles.div_ceil(active_sg))
    } else {
        (256u32, num_m_tiles)
    };

    // CU-scaled Split-K = 8..16 on narrow/medium layers for full RDNA 4 wave saturation.
    let per_slice_elems = (n_tokens as usize) * (orig_m as usize);
    let max_slices_by_mem = if per_slice_elems > 0 {
        (scratch.splitk_partials_buf.byte_len / (per_slice_elems * 16)).min(16) as u32
    } else {
        1
    };
    let num_cus = ctx.estimated_compute_units().max(1);
    let fp8_splitk_wg_threshold = num_cus.saturating_mul(6);
    let desired_slices = if grid_x.saturating_mul(num_token_tiles) <= fp8_splitk_wg_threshold
        && num_blk64 >= 16
    {
        let (cap, min_blks) = if use_coop
            && grid_x.saturating_mul(num_token_tiles) <= num_cus
            && num_blk64 >= 16
        {
            (16u32, 2u32)
        } else if use_coop
            && grid_x.saturating_mul(num_token_tiles) <= num_cus.saturating_mul(2)
            && num_blk64 >= 32
        {
            (8u32, 4u32)
        } else {
            (4u32, 4u32)
        };
        cap.min(num_blk64 / min_blks).min(max_slices_by_mem).max(1)
    } else {
        1u32
    };
    let is_split_k = desired_slices > 1;
    let verify_shader = if use_coop {
        if is_split_k {
            coop_splitk_shader
        } else {
            "gemm_fp8_seven_octave_verify_coop"
        }
    } else if ctx_has_int_dot(ctx) {
        "gemm_fp8_seven_octave_verify_sdot"
    } else {
        "gemm_fp8_seven_octave_verify_core13"
    };
    let split_k_tiles_per_slice = num_blk64.div_ceil(desired_slices);
    let split_k_output_stride_u32 = if is_split_k {
        u32::try_from(per_slice_elems)
            .map_err(|_| format!("FP8 split-K stride overflow: {}", per_slice_elems))?
    } else {
        0
    };

    let mut verify_flags = pack_fp8_flags(
        out_dtype,
        NextGenDtype::Bf16,
        FormatId::Fp8E4M3SevenOctaveSplitDraft,
    );
    if bias.is_some() {
        verify_flags |= PC_FLAG_HAS_BIAS;
    }
    let direct_lane_opt = if is_split_k {
        verify_flags |= PC_FLAG_IS_SPLIT_K_PASS1;
        None
    } else {
        let lane = scratch.lease_kulisch_lane(0);
        verify_flags |= lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
        Some(lane)
    };

    let (bias_binding, bias_word_offset) = match bias {
        Some((b, off)) => (b, off),
        None => (dummy_binding, 0),
    };
    let pass1_out_binding = if is_split_k {
        BufferBinding::whole(&scratch.splitk_partials_buf)
    } else {
        output
    };
    let pass1_kulisch_binding = direct_lane_opt
        .map(|lane| lane.producer_binding)
        .unwrap_or(dummy_binding);

    let verify_pipe =
        ctx.load_pipeline(verify_shader, NextGenLayoutKind::LayoutE, Some(wg_x))?;
    let verify_pc = Fp8SevenOctavePushConstants {
        m: orig_m,
        n: n_tokens,
        k: orig_k,
        num_blk64,
        flags: verify_flags,
        split_k_slices: desired_slices,
        split_k_tiles_per_slice,
        num_experts_or_survivors: 1,
        buf1_tiles_data_u32: hdr1.tiles_data_word_off,
        buf2_tile_off_u32: hdr2.tile_off_word_off,
        buf2_tiles_data_u32: hdr2.tiles_data_word_off,
        weight_scale_bf16_u32: weight_scale_u32,
        act_sliced_base_u32: 0,
        act_raw_bf16_base_u32: 0,
        out_row_stride_u32,
        bias_word_offset,
        num_m_tiles,
        recip_num_blk64_mul: 0,
        recip_num_blk64_shift: 0,
        token_offset,
        aux_word_offset: 0,
        moe_expert_desc_u32: 0,
        split_k_output_stride_u32,
        extra_control_flags: 0,
        raw_act_token_stride_u32,
        sliced_act_token_stride_u32: num_blk64 * 52,
        layer_debug_tag: 0,
        unused_zero_guard: 0,
    };
    let weight_buf1 = BufferBinding::whole(&weight.weight_buf1);
    let weight_buf2 = BufferBinding::whole(buf2);

    rec.dispatch_raw_pc(
        &verify_pipe,
        &[
            weight_buf1,
            weight_buf2,
            BufferBinding::whole(&scratch.sliced_act_buf),
            input_act,
            pass1_out_binding,
            bias_binding,
            pass1_kulisch_binding,
        ],
        bytemuck::bytes_of(&verify_pc),
        grid_x,
        desired_slices,
        num_token_tiles,
    )?;

    // Step 3: Split-K epilogue reduction + zero-D2H cold Kulisch indirect failover when split_k_slices > 1,
    // or direct cold Kulisch indirect failover when !is_split_k.
    if is_split_k {
        rec.compute_barrier();
        let kulisch_lane = scratch.lease_kulisch_lane(0);
        let mut ep_pc = verify_pc;
        ep_pc.flags |= kulisch_lane.slot_flag(PC_FLAG_KULISCH_SLOT_1);
        let ep_pipe = ctx.load_pipeline(
            "epilogue_fp8_splitk_rne_core13",
            NextGenLayoutKind::LayoutA,
            Some(256),
        )?;
        let ep_grid_x = orig_m.div_ceil(256);
        rec.dispatch_raw_pc(
            &ep_pipe,
            &[
                BufferBinding::whole(&scratch.splitk_partials_buf),
                bias_binding,
                output,
                kulisch_lane.producer_binding,
            ],
            bytemuck::bytes_of(&ep_pc),
            ep_grid_x,
            n_tokens,
            1,
        )?;
        let pending = PendingFp8DenseCold {
            weight_buf1,
            weight_buf2,
            input_act,
            bias_binding,
            output_buf: output,
            push_constants: ep_pc,
            kulisch_lane,
        };
        record_fp8_dense_cold_indirects(ctx, rec, &[pending])?;
    } else if let Some(kulisch_lane) = direct_lane_opt {
        let pending = PendingFp8DenseCold {
            weight_buf1,
            weight_buf2,
            input_act,
            bias_binding,
            output_buf: output,
            push_constants: verify_pc,
            kulisch_lane,
        };
        record_fp8_dense_cold_indirects(ctx, rec, &[pending])?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::abi::{
        MatrixPushConstants, PC_FLAG_HAS_BIAS, PC_FLAG_HAS_ROW_SCALE,
    };

    fn decode_e4m3_exact_dyadic(raw_byte: u8) -> Result<(i128, i32), ()> {
        let sign = if (raw_byte & 0x80) != 0 { -1i128 } else { 1i128 };
        let exp = (raw_byte >> 3) & 0x0F;
        let mant = raw_byte & 0x07;
        if exp == 15 && mant == 7 {
            return Err(()); // NaN
        }
        if exp == 0 {
            Ok((sign * (mant as i128), -9))
        } else {
            Ok((sign * ((8u8 | mant) as i128), (exp as i32) - 10))
        }
    }

    fn decode_bf16_exact_dyadic(bits: u16) -> Result<(i128, i32), bool> {
        // Err(true) = Inf, Err(false) = NaN
        let sign = if (bits & 0x8000) != 0 { -1i128 } else { 1i128 };
        let exp = (bits >> 7) & 0xFF;
        let mant = bits & 0x7F;
        if exp == 0xFF {
            return Err(mant == 0);
        }
        if exp == 0 {
            Ok((sign * (mant as i128), -133))
        } else {
            Ok((sign * ((0x80u16 | mant) as i128), (exp as i32) - 134))
        }
    }

    fn dyadic_to_bf16_or_fp32_rne(val: i128, exp2: i32, out_fp32: bool) -> u32 {
        let (mant_bits, exp_bias, max_unbiased, inf_bits, sign_shift): (u32, i32, i32, u32, u32) =
            if out_fp32 {
                (23, 127, 127, 0x7F80_0000, 31)
            } else {
                (7, 127, 127, 0x7F80, 15)
            };
        if val == 0 {
            return 0;
        }
        let sign_bit = if val < 0 { 1u32 << sign_shift } else { 0u32 };
        let mag = val.unsigned_abs();
        let msb = 127 - (mag.leading_zeros() as i32);
        let e_unbiased = msb + exp2;
        let min_sub_lsb = (1 - exp_bias) - (mant_bits as i32);
        let target_lsb = (e_unbiased - (mant_bits as i32)).max(min_sub_lsb);
        let shift = target_lsb - exp2;
        let mut rounded = if shift <= 0 {
            mag << ((-shift) as u32)
        } else if shift >= 128 {
            0
        } else {
            let s = shift as u32;
            let q = mag >> s;
            let rem = mag & ((1u128 << s) - 1);
            let half = 1u128 << (s - 1);
            if rem > half || (rem == half && (q & 1) == 1) {
                q + 1
            } else {
                q
            }
        };
        if rounded == 0 {
            return sign_bit;
        }
        let r_msb = 127 - (rounded.leading_zeros() as i32);
        let biased_exp = target_lsb + r_msb + exp_bias;
        if r_msb < (mant_bits as i32) {
            return sign_bit | (rounded as u32);
        }
        if r_msb > (mant_bits as i32) {
            rounded >>= 1;
        }
        if biased_exp > max_unbiased + exp_bias {
            return sign_bit | inf_bits;
        }
        let frac_mask = (1u128 << mant_bits) - 1;
        sign_bit | ((biased_exp as u32) << mant_bits) | ((rounded & frac_mask) as u32)
    }

    fn exact_fp8_row_dot_oracle(
        w_row: &[u8],
        x_row: &[u16],
        scale_bf16: Option<u16>,
        bias_raw: Option<u32>,
        out_fp32: bool,
    ) -> u32 {
        let base_exp: i32 = -32;
        let mut acc: i128 = 0;
        for (&wb, &xb) in w_row.iter().zip(x_row.iter()) {
            let (wm, we) = decode_e4m3_exact_dyadic(wb).expect("finite E4M3 test weight");
            let (xm, xe) = decode_bf16_exact_dyadic(xb).expect("finite BF16 test act");
            if wm != 0 && xm != 0 {
                let sh = (we + xe) - base_exp;
                assert!(sh >= 0 && sh <= 96, "oracle shift out of range: {sh}");
                acc += (wm * xm) << (sh as u32);
            }
        }
        let (sc_m, sc_e) = match scale_bf16 {
            Some(sb) => decode_bf16_exact_dyadic(sb).expect("finite BF16 scale"),
            None => (1, 0),
        };
        let mut scaled = acc * sc_m;
        let mut out_exp = base_exp + sc_e;
        if let Some(br) = bias_raw {
            let (bm, be) = if out_fp32 {
                let sign = if (br & 0x8000_0000) != 0 { -1i128 } else { 1i128 };
                let exp = (br >> 23) & 0xFF;
                let mant = br & 0x007F_FFFF;
                assert!(exp != 0xFF, "finite FP32 bias");
                if exp == 0 {
                    (sign * (mant as i128), -149)
                } else {
                    (sign * ((0x0080_0000u32 | mant) as i128), (exp as i32) - 150)
                }
            } else {
                decode_bf16_exact_dyadic(br as u16).expect("finite BF16 bias")
            };
            if bm != 0 {
                if be >= out_exp {
                    scaled += bm << ((be - out_exp) as u32);
                } else {
                    scaled = (scaled << ((out_exp - be) as u32)) + bm;
                    out_exp = be;
                }
            }
        }
        dyadic_to_bf16_or_fp32_rne(scaled, out_exp, out_fp32)
    }

    #[test]
    fn test_gpu_gemm_fp8_passthrough_coop_exact() {
        let ctx = NextGenVulkanContext::new().expect("init vulkan");
        if !ctx_has_coop_mat(&ctx) || !matches!(ctx.base_spec.subgroup_size, 16 | 32 | 64) {
            eprintln!("skipping CoopMat test on unsupported device/sg={}", ctx.base_spec.subgroup_size);
            return;
        }
        let sample_w: [u8; 16] = [
            0x00, 0x80, 0x01, 0x87, // +0, -0, min subnorm, -max subnorm
            0x08, 0x38, 0xB8, 0x48, // min normal, +1.0, -1.0, +4.0
            0x7E, 0xFE, 0x20, 0xA4, // +448, -448, delta in 4..7, negative
            0x10, 0x18, 0x60, 0x3C, // deep delta >= 8 relative to 448, +1.5
        ];
        let sample_x: [u16; 12] = [
            0x0000, 0x8000, 0x3F80, 0xBF00, // +0, -0, +1.0, -0.5
            0x3E80, 0x4040, 0x3D00, 0x3C00, // 0.25, 3.0, 0.03125, 0.015625 (delta>=6)
            0x4120, 0xC100, 0x3B80, 0x3B00, // 10.0, -8.0, small normals
        ];
        let cases = [
            (1usize, 5usize, 1usize, 0u32, None, false, false),
            (16, 16, 64, 0u32, Some(0x3D80u16), true, false),
            (35, 19, 73, 0u32, Some(0x3FA0u16), true, false),
            (35, 19, 73, 0u32, Some(0x3D80u16), true, true),
            (19, 17, 133, 0u32, Some(0x3FA0u16), true, false),
            (19, 17, 73, 37u32, Some(0x3D80u16), true, false),
        ];
        for (m, n, k, act_xt_u32, scale_opt, with_bias, out_fp32) in cases {
            let mut w_bytes = vec![0u8; m * k];
            for r in 0..m {
                for c in 0..k {
                    w_bytes[r * k + c] = if r == 2 {
                        0x00 // all-zero row block
                    } else if r == 3 {
                        ((c % 7) as u8) + 1 // all-subnormal row block
                    } else {
                        sample_w[(r * 7 + c * 3) % sample_w.len()]
                    };
                }
            }
            let mut x_bf16 = vec![0u16; n * k];
            for t in 0..n {
                for c in 0..k {
                    x_bf16[t * k + c] = sample_x[(t * 5 + c * 7) % sample_x.len()];
                }
            }
            let bias_u32: Vec<u32> = if out_fp32 {
                (0..m)
                    .map(|r| [0x3E80_0000u32, 0xBE00_0000, 0x3F00_0000, 0x0000_0000][r & 3])
                    .collect()
            } else {
                (0..m)
                    .map(|r| [0x3E80u32, 0xBE00, 0x3F00, 0x0000][r & 3])
                    .collect()
            };
            let a_stride_elem = if act_xt_u32 != 0 {
                (act_xt_u32 as usize) * 2
            } else {
                k
            };
            let mut x_raw = vec![0u8; (n * a_stride_elem * 2).next_multiple_of(4)];
            for t in 0..n {
                for c in 0..k {
                    let off = (t * a_stride_elem + c) * 2;
                    let b = x_bf16[t * k + c].to_le_bytes();
                    x_raw[off] = b[0];
                    x_raw[off + 1] = b[1];
                }
            }
            let mut bias_raw = Vec::new();
            if out_fp32 {
                for &b in &bias_u32 {
                    bias_raw.extend_from_slice(&b.to_le_bytes());
                }
            } else {
                for &b in &bias_u32 {
                    bias_raw.extend_from_slice(&(b as u16).to_le_bytes());
                }
            }
            let scale_raw = scale_opt.unwrap_or(0x3F80).to_le_bytes();
            let w_buf = ctx.alloc_and_upload_device(&w_bytes).expect("w_buf");
            let sc_buf = ctx.alloc_and_upload_device(&scale_raw).expect("sc_buf");
            let x_buf = ctx.alloc_and_upload_device(&x_raw).expect("x_buf");
            let b_buf = ctx.alloc_and_upload_device(&bias_raw).expect("b_buf");
            let out_stride_u32 = if out_fp32 { m } else { m.div_ceil(2) };
            let out_len_bytes = n * out_stride_u32 * 4;
            let out_buf = ctx.allocator.alloc_device_buffer(out_len_bytes).expect("out_buf");

            let out_dt = if out_fp32 { NextGenDtype::Fp32 } else { NextGenDtype::Bf16 };
            let mut pc = MatrixPushConstants::default();
            pc.m = m as u32;
            pc.n = n as u32;
            pc.k = k as u32;
            pc.num_blk64 = (k as u32).div_ceil(64);
            pc.act_xt_u32 = act_xt_u32;
            pc.num_m_tiles = (m as u32).div_ceil(16);
            pc.out_row_stride_u32 = out_stride_u32 as u32;
            pc.flags = out_dt.as_u32()
                | (NextGenDtype::Bf16.as_u32() << 4)
                | if scale_opt.is_some() { PC_FLAG_HAS_ROW_SCALE } else { 0 }
                | if with_bias { PC_FLAG_HAS_BIAS } else { 0 };

            // Test multiple local_size_x overrides to stress lds_x / lds_c separation across tile_base loops.
            for wg_x in [64u32, 128u32, 256u32] {
                if wg_x < ctx.base_spec.subgroup_size {
                    continue;
                }
                let pipe = ctx
                    .load_pipeline("gemm_fp8_passthrough_coop", NextGenLayoutKind::LayoutB, Some(wg_x))
                    .expect("load gemm_fp8_passthrough_coop");
                let mut rec = ctx.begin_recording(true).expect("rec");
                let bindings = [
                    BufferBinding::whole(&w_buf),
                    BufferBinding::whole(&sc_buf),
                    BufferBinding::whole(&x_buf),
                    BufferBinding::whole(&b_buf),
                    BufferBinding::whole(&out_buf),
                    ctx.dummy_binding(),
                ];
                rec.dispatch(
                    &pipe,
                    &bindings,
                    &pc,
                    pc.num_m_tiles,
                    (n as u32).div_ceil(16),
                    1,
                )
                .expect("dispatch");
                let g = rec.finish().expect("finish");
                ctx.submit_and_wait(&g).expect("submit");
                let raw_out = ctx.download_from_device(&out_buf, 0, out_len_bytes).expect("download");
                for t in 0..n {
                    for r in 0..m {
                        let got = if out_fp32 {
                            let off = (t * out_stride_u32 + r) * 4;
                            u32::from_le_bytes([raw_out[off], raw_out[off + 1], raw_out[off + 2], raw_out[off + 3]])
                        } else {
                            let off = t * out_stride_u32 * 4 + r * 2;
                            u16::from_le_bytes([raw_out[off], raw_out[off + 1]]) as u32
                        };
                        let exp = exact_fp8_row_dot_oracle(
                            &w_bytes[r * k..(r + 1) * k],
                            &x_bf16[t * k..(t + 1) * k],
                            scale_opt,
                            if with_bias { Some(bias_u32[r]) } else { None },
                            out_fp32,
                        );
                        assert_eq!(
                            got, exp,
                            "gemm_fp8_passthrough_coop mismatch (m={m} n={n} k={k} act_xt={act_xt_u32} wg={wg_x} fp32={out_fp32} t={t} r={r}): got=0x{got:08X} exp=0x{exp:08X}"
                        );
                    }
                }
            }
        }

        // Verify NaN propagation (0x7F E4M3 NaN -> quiet NaN output)
        let (m, n, k) = (16usize, 5usize, 64usize);
        let mut w_nan = vec![0x38u8; m * k];
        w_nan[0 * k + 17] = 0x7F; // E4M3 +NaN
        w_nan[5 * k + 63] = 0xFF; // E4M3 -NaN
        let x_ones_raw: Vec<u8> = std::iter::repeat_n(0x3F80u16.to_le_bytes(), n * k).flatten().collect();
        let w_buf = ctx.alloc_and_upload_device(&w_nan).expect("w_nan");
        let x_buf = ctx.alloc_and_upload_device(&x_ones_raw).expect("x_ones");
        let out_stride_u32 = m / 2;
        let out_buf = ctx.allocator.alloc_device_buffer(n * out_stride_u32 * 4).expect("out_nan");
        let mut pc = MatrixPushConstants::default();
        pc.m = m as u32;
        pc.n = n as u32;
        pc.k = k as u32;
        pc.num_blk64 = 1;
        pc.num_m_tiles = 1;
        pc.out_row_stride_u32 = out_stride_u32 as u32;
        pc.flags = NextGenDtype::Bf16.as_u32() | (NextGenDtype::Bf16.as_u32() << 4);
        let pipe = ctx
            .load_pipeline("gemm_fp8_passthrough_coop", NextGenLayoutKind::LayoutB, Some(256))
            .expect("load gemm_fp8_passthrough_coop");
        let mut rec = ctx.begin_recording(true).expect("rec");
        let bindings = [
            BufferBinding::whole(&w_buf),
            ctx.dummy_binding(),
            BufferBinding::whole(&x_buf),
            ctx.dummy_binding(),
            BufferBinding::whole(&out_buf),
            ctx.dummy_binding(),
        ];
        rec.dispatch(&pipe, &bindings, &pc, 1, 1, 1).expect("dispatch");
        let g = rec.finish().expect("finish");
        ctx.submit_and_wait(&g).expect("submit");
        let raw_out = ctx.download_from_device(&out_buf, 0, n * out_stride_u32 * 4).expect("download");
        for t in 0..n {
            for nan_row in [0usize, 5usize] {
                let off = t * out_stride_u32 * 4 + nan_row * 2;
                let got = u16::from_le_bytes([raw_out[off], raw_out[off + 1]]);
                assert_eq!(got & 0x7F80, 0x7F80, "expected NaN exp bits at t={t} r={nan_row}, got 0x{got:04X}");
                assert_ne!(got & 0x007F, 0, "expected NaN mantissa bits at t={t} r={nan_row}, got 0x{got:04X}");
            }
        }
    }
}
