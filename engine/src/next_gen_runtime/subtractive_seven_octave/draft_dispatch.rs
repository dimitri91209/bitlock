// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Mode-A Draft GEMV dispatcher for `FormatId::Bf16SubtractiveSevenOctave`
//! (`engine/src/next_gen_runtime/subtractive_seven_octave/draft_dispatch.rs`).
//!
//! Consolidates workgroup sizing and `Layout B` Draft GEMV pipeline selection across:
//! - `Wave32 + has_int_dot`: `gemv_bf16_draft_subtractive_seven_octave` (Mode-0 aligned) and
//!   `gemv_bf16_draft_subtractive_seven_octave_multimode_ragged` (multimode/ragged).
//! - Universal Vulkan `1.3+` (`SG in {8, 16, 64}` or `!has_int_dot`): subgroup-agnostic
//!   `gemv_bf16_draft_subtractive_seven_octave_sdot` (`Tier B`) and
//!   `gemv_bf16_draft_subtractive_seven_octave_swar` (`Tier C` Core-1.3 SWAR).
//! Shared by standalone projections and concurrent sibling groups (`Core Rules 2 & 16`).
//!
//! Used by: `crate::next_gen_runtime::{dispatch_matrix, subtractive_seven_octave}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, subtractive_seven_octave, vulkan_context}`.

use crate::next_gen_runtime::abi::{
    Buffer1Header, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_MOE_3D,
    PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES, PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{
    ctx_has_int_dot, record_stage_a_bf16, resolve_effective_group_k_blocks, MatrixDispatchScratch,
    VerifyStageFilter,
};
use crate::next_gen_runtime::subtractive_seven_octave::{
    clamp_subtractive_wg_size, is_subtractive_seven_octave_tier_bc_eligible,
    validate_subtractive_seven_octave_capabilities,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Select the canonical `SubtractiveSevenOctave` Mode-A Draft GEMV shader across `Wave32 + OpSDot`
/// fast paths (`Mode 0` aligned vs `_multimode_ragged`) and universal `Tier B/C` (`_sdot`/`_swar`).
#[inline]
fn select_subtractive_draft_shader(
    ctx: &NextGenVulkanContext,
    buf1_header: &Buffer1Header,
    sub_pc: &SubtractiveSevenOctavePushConstants,
) -> &'static str {
    let has_int_dot = ctx_has_int_dot(ctx);
    if ctx.base_spec.subgroup_size == 32 && has_int_dot {
        let use_multimode_ragged = buf1_header.has_non_primary_modes()
            || buf1_header.has_ragged_zero_pad()
            || (sub_pc.flags
                & (PC_FLAG_SUBTRACTIVE_HAS_NON_PRIMARY_MODES | PC_FLAG_SUBTRACTIVE_RAGGED_ZERO_PAD))
                != 0
            || (sub_pc.m % 16 != 0)
            || (sub_pc.k % 64 != 0);
        if use_multimode_ragged {
            "gemv_bf16_draft_subtractive_seven_octave_multimode_ragged"
        } else {
            "gemv_bf16_draft_subtractive_seven_octave"
        }
    } else if has_int_dot {
        "gemv_bf16_draft_subtractive_seven_octave_sdot"
    } else {
        "gemv_bf16_draft_subtractive_seven_octave_swar"
    }
}

/// Return true when `weight` and `ctx` qualify for `SubtractiveSevenOctave` Mode-A Draft GEMV
/// (either `Wave32 + OpSDot` fast path or universal `Tier B/C` `SG in {8, 16, 32, 64}`).
#[inline]
pub(crate) fn is_subtractive_seven_octave_draft_eligible(
    ctx: &NextGenVulkanContext,
    weight: &LoadedNextGenWeight,
    is_mode_a_draft: bool,
) -> bool {
    is_mode_a_draft && is_subtractive_seven_octave_tier_bc_eligible(ctx, weight)
}

/// Select workgroup size (`64`, `128`, or `256`, clamped to device capabilities and
/// `ctx.base_spec.local_size_x`) for `SubtractiveSevenOctave` Draft GEMV.
#[inline]
pub(crate) fn select_subtractive_draft_wg(
    ctx: &NextGenVulkanContext,
    orig_m: u32,
    orig_k: u32,
    tiles_per_slice: u32,
) -> u32 {
    // Huge-M projections (e.g. stacked `gate_up` with >= 1,024 row tiles) and short-K
    // medium/large-M projections (`K < 4096 && M > 512`, e.g. OLMoE `Q/K/V/O`) already
    // saturate all CUs at 4 waves/WG (`lx = 128`, 1 barrier, 2x longer per-wave ping-pong),
    // while keeping `K >= 4096` (Qwen3-8B) and small-M `M <= 512` (OLMoE router) at `lx = 256`.
    let requested = if orig_m >= 32768 && orig_k < 4096 {
        64
    } else if tiles_per_slice >= 16
        && orig_m.div_ceil(16) < 1024
        && (orig_k >= 4096 || orig_m <= 512)
    {
        256
    } else {
        128
    };
    clamp_subtractive_wg_size(ctx, requested)
}

/// Dispatch `Layout B` Mode-A Draft GEMV using dedicated `SubtractiveSevenOctavePushConstants`
/// (`Buffer 1` only; `Buffer 2` bound as dummy; `1` workgroup = `1` row-tile across `num_subgroups`
/// waves splitting `K`):
/// - `Wave32 + has_int_dot`: `gemv_bf16_draft_subtractive_seven_octave[_multimode_ragged]`.
/// - Otherwise (`SG in {8, 16, 64}` or `!has_int_dot`): `gemv_bf16_draft_subtractive_seven_octave_{sdot,swar}`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_draft_gemv(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    weight: &LoadedNextGenWeight,
    buf1_header: &Buffer1Header,
    act_binding: BufferBinding,
    bias_binding: Option<BufferBinding>,
    out_or_partials: BufferBinding,
    push_constants: &MatrixPushConstants,
    grid_x: u32,
    token_count: u32,
) -> Result<(), String> {
    let wg_size = select_subtractive_draft_wg(
        ctx,
        buf1_header.orig_m,
        buf1_header.orig_k,
        push_constants.split_k_tiles_per_slice,
    );
    let sub_pc = SubtractiveSevenOctavePushConstants::from_matrix_pc_and_headers(
        push_constants,
        buf1_header,
        weight.buf2_header.as_ref(),
    );
    let shader_name = select_subtractive_draft_shader(ctx, buf1_header, &sub_pc);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_size))?;
    let bindings = [
        BufferBinding::whole(&weight.weight_buf1),
        ctx.dummy_binding(),
        act_binding,
        bias_binding.unwrap_or_else(|| ctx.dummy_binding()),
        out_or_partials,
        ctx.dummy_binding(),
    ];
    recorder.dispatch_raw_pc(
        &pipe,
        &bindings,
        sub_pc.as_bytes(),
        grid_x,
        push_constants.split_k_slices,
        token_count,
    )
}

#[allow(clippy::too_many_arguments)]
fn dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &MatrixDispatchScratch,
    weight_slab: &LoadedNextGenWeight,
    b1: &Buffer1Header,
    aux_routing_buf: BufferBinding,
    aux_word_offset: u32,
    out_bf16: BufferBinding,
    n_assignments: u32,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    let num_blk64 = b1.orig_k.div_ceil(64).max(1);
    let grid_x = b1.orig_m.div_ceil(16).max(1);
    let total_wgs = grid_x.saturating_mul(n_assignments);
    // 4 waves/WG (`lx = 128`, 1 barrier in reduction) saturates all CUs on standard MoE
    // (e.g. OLMoE `64*8 = 512` WGs on gate/up, `128*8 = 1024` WGs on down); small-M/low-top_k
    // MoE boosts to `lx = 256`.
    let requested_wg = if total_wgs < 256 && num_blk64 >= 32 {
        256
    } else {
        128
    };
    let wg_size = clamp_subtractive_wg_size(ctx, requested_wg);

    let mut sub_pc = SubtractiveSevenOctavePushConstants::from_headers(
        b1,
        weight_slab.buf2_header.as_ref(),
        n_assignments,
        NextGenDtype::Bf16,
        out_dtype,
    );
    sub_pc.flags |= PC_FLAG_IS_MODE_A_DRAFT | PC_FLAG_IS_MOE_3D;
    sub_pc.split_k_slices = 1;
    sub_pc.split_k_tiles_per_slice = num_blk64;
    sub_pc.aux_word_offset = aux_word_offset;
    sub_pc.token_offset = 0;
    sub_pc.group_k_blocks = resolve_effective_group_k_blocks(b1.group_k_blocks(), num_blk64);

    let shader_name = select_subtractive_draft_shader(ctx, b1, &sub_pc);
    let pipe = ctx.load_pipeline(shader_name, NextGenLayoutKind::LayoutB, Some(wg_size))?;
    let bindings = [
        BufferBinding::whole(&weight_slab.weight_buf1),
        ctx.dummy_binding(),
        BufferBinding::whole(&scratch.sliced_act_buf),
        ctx.dummy_binding(),
        out_bf16,
        aux_routing_buf,
    ];
    rec.dispatch_raw_pc(&pipe, &bindings, sub_pc.as_bytes(), grid_x, 1, n_assignments)
}

/// Record a standalone `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE Mode-A Draft
/// projection (`Buffer 1`-only, direct-route over `aux_routing_buf`, `0` `moe_group_routes_bf16`,
/// `0` `Pass 1B`, `0` `Pass 2` Split-K epilogue).
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d_draft(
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
    emit_trailing_barrier: bool,
) -> Result<(), String> {
    validate_subtractive_seven_octave_capabilities(ctx, weight_slab, true)?;
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }
    let b1 = weight_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", weight_slab.logical_name))?;
    let shift_binding = weight_slab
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
    if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
        return Ok(());
    }
    dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
        ctx,
        rec,
        scratch,
        weight_slab,
        b1,
        aux_routing_buf,
        aux_word_offset,
        out_bf16,
        n_assignments,
        out_dtype,
    )?;
    if emit_trailing_barrier {
        rec.compute_barrier();
    }
    Ok(())
}

/// Record `{gate_slab, up_slab}` `FormatId::Bf16SubtractiveSevenOctave` `3D [E, M, K]` MoE
/// Mode-A Draft sibling projections concurrently with a single shared lightweight `Stage A`
/// (`act_preslice_bf16`) and a single trailing compute barrier when both slabs share shift & `K`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn record_subtractive_seven_octave_moe_3d_draft_pair(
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
    validate_subtractive_seven_octave_capabilities(ctx, gate_slab, true)?;
    validate_subtractive_seven_octave_capabilities(ctx, up_slab, true)?;
    if n_input_tokens == 0 || n_assignments == 0 {
        return Ok(());
    }
    let gate_b1 = gate_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", gate_slab.logical_name))?;
    let up_b1 = up_slab
        .buf1_header
        .as_ref()
        .ok_or_else(|| format!("missing Buffer1Header for MoE slab {}", up_slab.logical_name))?;
    let same_shift = gate_slab
        .column_shift_buf
        .as_deref()
        .map(|b| BufferBinding::whole(b).buffer)
        == up_slab
            .column_shift_buf
            .as_deref()
            .map(|b| BufferBinding::whole(b).buffer);
    if same_shift && gate_b1.orig_k == up_b1.orig_k {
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
            gate_b1.orig_k,
            false,
            false,
        )?;
        if scratch.verify_stage_filter == VerifyStageFilter::StageAOnly {
            return Ok(());
        }
        dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
            ctx,
            rec,
            scratch,
            gate_slab,
            gate_b1,
            aux_routing_buf,
            aux_word_offset,
            gate_out_bf16,
            n_assignments,
            out_dtype,
        )?;
        dispatch_subtractive_seven_octave_moe_3d_draft_kernel(
            ctx,
            rec,
            scratch,
            up_slab,
            up_b1,
            aux_routing_buf,
            aux_word_offset,
            up_out_bf16,
            n_assignments,
            out_dtype,
        )?;
        rec.compute_barrier();
        Ok(())
    } else {
        record_subtractive_seven_octave_moe_3d_draft(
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
            out_dtype,
            true,
        )?;
        record_subtractive_seven_octave_moe_3d_draft(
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
            out_dtype,
            true,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
    use crate::next_gen_codec::binary_format::{
        bf16_pack, pack_column_shifts_i8, FormatId as CodecFormatId,
    };
    use crate::next_gen_codec::column_shift::clamp_column_shifts_for_unbiased_anchor;
    use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
    use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId};
    use crate::next_gen_runtime::dispatch_matrix::record_linear_bf16;
    use std::sync::Arc;

    fn splitmix64(state: &mut u64) -> u64 {
        *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = *state;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[test]
    fn test_subtractive_moe_3d_draft_matches_2d_draft_aligned_ragged_and_tier_bc() {
        let ctx = NextGenVulkanContext::new().expect("NextGenVulkanContext");
        let mut rng = 0xD4AF_73D0_100F_0099u64;

        for (case_name, num_experts, rows, cols, force_multimode) in [
            ("mode0_aligned", 4usize, 32usize, 128usize, false),
            ("multimode_ragged", 4usize, 35usize, 130usize, true),
        ] {
            let mut gate_w = vec![0u16; num_experts * rows * cols];
            let mut up_w = vec![0u16; num_experts * rows * cols];
            let mut shifts: Vec<i8> = (0..cols).map(|c| ((c % 5) as i8) - 2).collect();

            for e in 0..num_experts {
                for r in 0..rows {
                    for c in 0..cols {
                        let hash_gate = splitmix64(&mut rng);
                        let hash_up = splitmix64(&mut rng);
                        let sign_gate = ((hash_gate >> 63) & 1) as u16;
                        let sign_up = ((hash_up >> 63) & 1) as u16;
                        gate_w[(e * rows + r) * cols + c] = bf16_pack(
                            sign_gate,
                            124 + ((hash_gate & 3) as u16),
                            ((hash_gate >> 8) & 0x7F) as u16,
                        );
                        up_w[(e * rows + r) * cols + c] =
                            if force_multimode && e == 1 && r < 16 && c < 128 {
                                0x0000
                            } else if force_multimode && (e + r + c) % 23 == 0 {
                                bf16_pack(sign_up, 108, ((hash_up >> 8) & 0x7F) as u16)
                            } else {
                                bf16_pack(
                                    sign_up,
                                    123 + ((hash_up & 3) as u16),
                                    ((hash_up >> 8) & 0x7F) as u16,
                                )
                            };
                    }
                }
            }
            clamp_column_shifts_for_unbiased_anchor(
                &[(&gate_w, num_experts * rows), (&up_w, num_experts * rows)],
                cols,
                &mut shifts,
            );

            let opts = Bf16EncodeOptions {
                format_id: CodecFormatId::Bf16SubtractiveSevenOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: true,
            };
            let k_pad = cols.div_ceil(64) * 64;
            let shift_buf = Arc::new(
                ctx.alloc_and_upload_device(bytemuck::cast_slice(&pack_column_shifts_i8(
                    &shifts, k_pad,
                )))
                .unwrap(),
            );
            let upload_3d = |name: &str, w: &[u16]| {
                let enc = encode_bf16_subtractive_seven_octave_tensor(
                    w,
                    num_experts,
                    rows,
                    cols,
                    &shifts,
                    opts,
                )
                .unwrap();
                let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
                let b2_bytes: &[u8] = bytemuck::cast_slice(enc.buf2_u32.as_ref().unwrap());
                LoadedNextGenWeight {
                    logical_name: name.to_string(),
                    format_id: FormatId::Bf16SubtractiveSevenOctave,
                    orig_dtype: "BF16".to_string(),
                    orig_shape: vec![num_experts, rows, cols],
                    buf1_header: Some(Buffer1Header::parse_bytes(b1_bytes).unwrap()),
                    buf2_header: Some(Buffer2Header::parse_bytes(b2_bytes).unwrap()),
                    weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_bytes).unwrap()),
                    weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_bytes).unwrap())),
                    column_shift_buf: Some(Arc::clone(&shift_buf)),
                    paired_perm_group: None,
                }
            };
            let gate_slab = upload_3d(&format!("test.moe_draft.{case_name}.gate"), &gate_w);
            let up_slab = upload_3d(&format!("test.moe_draft.{case_name}.up"), &up_w);

            let n_in = 2usize;
            let routes: Vec<(u32, u32)> = vec![(0, 0), (0, 2), (0, 1), (1, 3), (1, 1), (1, 0)];
            let n_assign = routes.len();
            let x_stride_u16 = cols.div_ceil(2) * 2;
            let out_stride_u16 = rows.div_ceil(2) * 2;
            let mut x_padded = vec![0u16; n_in * x_stride_u16];
            for tok in 0..n_in {
                for c in 0..cols {
                    let h = splitmix64(&mut rng);
                    let sign = ((h >> 63) & 1) as u16;
                    x_padded[tok * x_stride_u16 + c] =
                        bf16_pack(sign, 122 + ((h % 8) as u16), ((h >> 8) & 0x7F) as u16);
                }
            }
            let aux_words: Vec<u32> = routes.iter().flat_map(|&(t, e)| [t, e]).collect();
            let x_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&x_padded))
                .unwrap();
            let aux_dev = ctx
                .alloc_and_upload_device(bytemuck::cast_slice(&aux_words))
                .unwrap();
            let out_bf16_bytes = n_assign * out_stride_u16 * 2;
            let gate_out_dev = ctx
                .allocator
                .alloc_device_buffer(out_bf16_bytes.max(256))
                .unwrap();
            let up_out_dev = ctx
                .allocator
                .alloc_device_buffer(out_bf16_bytes.max(256))
                .unwrap();

            // 1. Run 3D MoE Draft Pair (`gate` + `up` concurrent).
            let mut scratch =
                MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                    .unwrap();
            let mut rec = ctx.begin_recording(true).unwrap();
            record_subtractive_seven_octave_moe_3d_draft_pair(
                &ctx,
                &mut rec,
                &mut scratch,
                &gate_slab,
                &up_slab,
                BufferBinding::whole(&x_dev),
                BufferBinding::whole(&aux_dev),
                0,
                BufferBinding::whole(&gate_out_dev),
                BufferBinding::whole(&up_out_dev),
                n_in as u32,
                n_assign as u32,
                NextGenDtype::Bf16,
            )
            .expect("3D MoE Draft pair");
            ctx.submit_and_wait(&rec.finish().unwrap()).unwrap();

            let gate_raw = ctx
                .download_from_device(&gate_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let up_raw = ctx
                .download_from_device(&up_out_dev, 0, out_bf16_bytes)
                .unwrap();
            let gate_u16: &[u16] = bytemuck::cast_slice(&gate_raw);
            let up_u16: &[u16] = bytemuck::cast_slice(&up_raw);

            // 2. Compare bit-for-bit against 2D dense Mode-A Draft on each `(act_tok, expert_id)`.
            for (slab_label, w_all, got_u16) in [
                ("gate", &gate_w, gate_u16),
                ("up", &up_w, up_u16),
            ] {
                for (a_idx, &(tok, eid)) in routes.iter().enumerate() {
                    let e_off = (eid as usize) * rows * cols;
                    let enc_2d = encode_bf16_subtractive_seven_octave_tensor(
                        &w_all[e_off..e_off + rows * cols],
                        1,
                        rows,
                        cols,
                        &shifts,
                        opts,
                    )
                    .unwrap();
                    let b1_2d: &[u8] = bytemuck::cast_slice(&enc_2d.buf1_u32);
                    let b2_2d: &[u8] = bytemuck::cast_slice(enc_2d.buf2_u32.as_ref().unwrap());
                    let w_2d = LoadedNextGenWeight {
                        logical_name: format!("test.2d_ref.{case_name}.{slab_label}.e{eid}"),
                        format_id: FormatId::Bf16SubtractiveSevenOctave,
                        orig_dtype: "BF16".to_string(),
                        orig_shape: vec![rows, cols],
                        buf1_header: Some(Buffer1Header::parse_bytes(b1_2d).unwrap()),
                        buf2_header: Some(Buffer2Header::parse_bytes(b2_2d).unwrap()),
                        weight_buf1: Arc::new(ctx.alloc_and_upload_device(b1_2d).unwrap()),
                        weight_buf2: Some(Arc::new(ctx.alloc_and_upload_device(b2_2d).unwrap())),
                        column_shift_buf: Some(Arc::clone(&shift_buf)),
                        paired_perm_group: None,
                    };
                    let x_tok_off = (tok as usize) * x_stride_u16;
                    let x_tok_dev = ctx
                        .alloc_and_upload_device(bytemuck::cast_slice(
                            &x_padded[x_tok_off..x_tok_off + x_stride_u16],
                        ))
                        .unwrap();
                    let ref_out_dev = ctx
                        .allocator
                        .alloc_device_buffer((out_stride_u16 * 2).max(256))
                        .unwrap();
                    let mut ref_scratch =
                        MatrixDispatchScratch::allocate(&ctx, 1, cols as u32, rows as u32).unwrap();
                    let mut ref_rec = ctx.begin_recording(true).unwrap();
                    record_linear_bf16(
                        &ctx,
                        &mut ref_rec,
                        &mut ref_scratch,
                        &w_2d,
                        BufferBinding::whole(&x_tok_dev),
                        None,
                        BufferBinding::whole(&ref_out_dev),
                        1,
                        true,
                        NextGenDtype::Bf16,
                    )
                    .expect("2D dense Draft ref");
                    ctx.submit_and_wait(&ref_rec.finish().unwrap()).unwrap();
                    let ref_raw = ctx
                        .download_from_device(&ref_out_dev, 0, out_stride_u16 * 2)
                        .unwrap();
                    let ref_u16: &[u16] = bytemuck::cast_slice(&ref_raw);
                    for r in 0..rows {
                        assert_eq!(
                            got_u16[a_idx * out_stride_u16 + r],
                            ref_u16[r],
                            "3D MoE Draft mismatch vs 2D Draft: case={case_name} slab={slab_label} assign={a_idx} tok={tok} eid={eid} row={r}"
                        );
                    }
                }
            }

            // 3. Verify Wave32 fast/multimode at `lx = 64` AND Tier B (`_sdot`) / Tier C (`_swar`)
            //    at `lx = 64` & `128` all match bit-exact.
            let up_b1 = up_slab.buf1_header.as_ref().unwrap();
            let num_blk64 = up_b1.orig_k.div_ceil(64).max(1);
            let grid_x = up_b1.orig_m.div_ceil(16).max(1);
            let mut sub_pc = SubtractiveSevenOctavePushConstants::from_headers(
                up_b1,
                up_slab.buf2_header.as_ref(),
                n_assign as u32,
                NextGenDtype::Bf16,
                NextGenDtype::Bf16,
            );
            sub_pc.flags |= PC_FLAG_IS_MODE_A_DRAFT | PC_FLAG_IS_MOE_3D;
            sub_pc.split_k_slices = 1;
            sub_pc.split_k_tiles_per_slice = num_blk64;
            sub_pc.aux_word_offset = 0;
            sub_pc.token_offset = 0;
            sub_pc.group_k_blocks = resolve_effective_group_k_blocks(up_b1.group_k_blocks(), num_blk64);

            let primary_shader = select_subtractive_draft_shader(&ctx, up_b1, &sub_pc);
            for (tier_shader, req_wg) in [
                (primary_shader, 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_sdot", 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_sdot", 128u32),
                ("gemv_bf16_draft_subtractive_seven_octave_swar", 64u32),
                ("gemv_bf16_draft_subtractive_seven_octave_swar", 128u32),
            ] {
                let tier_out_dev = ctx
                    .allocator
                    .alloc_device_buffer(out_bf16_bytes.max(256))
                    .unwrap();
                let mut tier_scratch =
                    MatrixDispatchScratch::allocate(&ctx, n_assign as u32, cols as u32, rows as u32)
                        .unwrap();
                let mut tier_rec = ctx.begin_recording(true).unwrap();
                let _ = record_stage_a_bf16(
                    &ctx,
                    &mut tier_rec,
                    &mut tier_scratch,
                    BufferBinding::whole(&x_dev),
                    Some(BufferBinding::whole(&shift_buf)),
                    n_in as u32,
                    up_b1.orig_k,
                    false,
                    false,
                )
                .unwrap();
                let wg_size = clamp_subtractive_wg_size(&ctx, req_wg);
                let pipe = ctx
                    .load_pipeline(tier_shader, NextGenLayoutKind::LayoutB, Some(wg_size))
                    .unwrap();
                let bindings = [
                    BufferBinding::whole(&up_slab.weight_buf1),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&tier_scratch.sliced_act_buf),
                    ctx.dummy_binding(),
                    BufferBinding::whole(&tier_out_dev),
                    BufferBinding::whole(&aux_dev),
                ];
                tier_rec
                    .dispatch_raw_pc(&pipe, &bindings, sub_pc.as_bytes(), grid_x, 1, n_assign as u32)
                    .unwrap();
                tier_rec.compute_barrier();
                ctx.submit_and_wait(&tier_rec.finish().unwrap()).unwrap();
                let tier_raw = ctx
                    .download_from_device(&tier_out_dev, 0, out_bf16_bytes)
                    .unwrap();
                let tier_u16: &[u16] = bytemuck::cast_slice(&tier_raw);
                for a_idx in 0..n_assign {
                    for r in 0..rows {
                        assert_eq!(
                            tier_u16[a_idx * out_stride_u16 + r],
                            up_u16[a_idx * out_stride_u16 + r],
                            "3D MoE Draft {tier_shader} (wg={wg_size}) drifted vs Wave32 fast path: case={case_name} assign={a_idx} row={r}"
                        );
                    }
                }
            }
        }
    }
}
