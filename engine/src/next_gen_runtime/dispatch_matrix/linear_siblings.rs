// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Batched sibling linear projection dispatchers (`record_linear_bf16_siblings`,
//! `record_linear_with_dtype_siblings`) sharing Stage-A pre-slicing and barriers
//! (`engine/src/next_gen_runtime/dispatch_matrix/linear_siblings.rs`).
//!
//! Used by: `crate::next_gen_runtime::dispatch_matrix` (re-exported flat),
//! `crate::next_gen_runtime::{transformer_runner, qwen4_layer_dispatch, attention}`.
//! Calls: `super::{concurrent_coop_siblings, linear_single, planning, stage_a}`,
//! `crate::next_gen_runtime::{abi, buffer_arena, fp8_seven_octave, gptq_int4_split_three_bit_core,
//!        int8_split_draft, nvfp4_e2m1_delta4_scales, seven_octave_split_draft_fp32,
//!        subtractive_seven_octave, vulkan_context}`.

use super::concurrent_coop_siblings::{record_concurrent_bfp16_coop_siblings, SiblingActBinding};
use super::linear_single::{record_linear_bf16_impl, record_linear_with_dtype};
use super::planning::{
    clamp_wg_override, ctx_has_int_dot, is_bitnest1r_coop_eligible, is_mode_a_swar_coop_eligible,
    select_bitnest1r_act_layout_mode, sibling_uses_bfp16_coop, sibling_uses_karatsuba_coop,
};
use super::stage_a::{
    record_stage_a_bf16_with_options_and_barrier, resolve_effective_group_k_blocks,
    MatrixDispatchScratch, VerifyStageFilter, STAGE_A_B0_STRIDE_WORDS, STAGE_A_B1_STRIDE_WORDS,
    STAGE_A_BLK_STRIDE_BYTES, STAGE_A_BLK_STRIDE_WORDS, STAGE_A_COLPACK_BTILE_STRIDE_BYTES,
    STAGE_A_KARATSUBA_TOTAL_STRIDE_BYTES, STAGE_A_TRANSPOSED_XT_STRIDE_WORDS,
    STAGE_A_XT_RAW_STRIDE_WORDS,
};
use crate::backends::vulkan::loader::VkBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    ACT_LAYOUT_MODE_STANDARD_A0_A1, PC_FLAG_ACT_LAYOUT_MODE_SHIFT, PC_FLAG_BITNEST_1R,
    PC_FLAG_HAS_BIAS, PC_FLAG_HAS_COL_SHIFT, PC_FLAG_IS_MODE_A_DRAFT, PC_FLAG_IS_SPLIT_K_PASS1,
    PC_FLAG_STAGE_A_KARATSUBA, SUBTRACTIVE_NONFINITE_INDIRECT_SLOTS,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::splitk_planner::SPLITK_TILE_STREAM_R_WG;
use crate::next_gen_runtime::subtractive_seven_octave::{
    draft_dispatch::{
        dispatch_bf16_draft_stage_a_no_barrier, record_bf16_draft_stage_a_cached,
        use_compact_bf16_draft_stage_a,
    },
    is_subtractive_seven_octave_coop_eligible, is_subtractive_seven_octave_draft_eligible,
    is_subtractive_seven_octave_verify_eligible, record_subtractive_seven_octave_draft_gemv,
    record_subtractive_seven_octave_stage_a_slice_pass, select_subtractive_verify_act_layout_mode,
    subtractive_btile_slots_for_mode, validate_subtractive_seven_octave_capabilities,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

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
    record_linear_with_dtype_siblings(
        ctx,
        rec,
        scratch,
        siblings,
        input_bf16,
        n,
        is_mode_a_draft,
        NextGenDtype::Bf16,
        out_dtype,
    )
}

#[allow(clippy::too_many_arguments)]
pub fn record_linear_with_dtype_siblings(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    scratch: &mut MatrixDispatchScratch,
    siblings: &[(&LoadedNextGenWeight, Option<BufferBinding>, BufferBinding)],
    input_bf16: BufferBinding,
    n: u32,
    is_mode_a_draft: bool,
    act_dtype: NextGenDtype,
    out_dtype: NextGenDtype,
) -> Result<(), String> {
    for &(weight, _, _) in siblings {
        validate_subtractive_seven_octave_capabilities(ctx, weight, is_mode_a_draft)?;
    }
    if siblings.iter().any(|&(w, _, _)| {
        crate::next_gen_runtime::seven_octave_split_draft_fp32::is_fp32_seven_octave_weight(w)
            || crate::next_gen_runtime::seven_octave_split_draft_fp32::is_fp32_passthrough_weight(w)
    }) {
        return crate::next_gen_runtime::seven_octave_split_draft_fp32::record_fp32_seven_octave_siblings(
            ctx,
            rec,
            siblings,
            input_bf16,
            n,
            is_mode_a_draft,
            out_dtype,
        );
    }
    if siblings.iter().all(|&(w, _, _)| w.format_id == FormatId::GptqInt4SplitThreeBitCore) {
        let gptq_sibs: Vec<(&LoadedNextGenWeight, BufferBinding)> =
            siblings.iter().map(|&(w, _, out)| (w, out)).collect();
        return crate::next_gen_runtime::gptq_int4_split_three_bit_core::record_gptq_int4_siblings(
            ctx,
            rec,
            &gptq_sibs,
            input_bf16,
            scratch,
            n,
            act_dtype,
            out_dtype,
            0,
            is_mode_a_draft,
        );
    }
    if siblings.iter().any(|&(w, _, _)| crate::next_gen_runtime::int8_split_draft::is_int8_split_draft_weight(w)) {
        for &(w, bias, out) in siblings {
            record_linear_with_dtype(ctx, rec, scratch, w, input_bf16, bias, out, n, is_mode_a_draft, act_dtype, out_dtype)?;
        }
        return Ok(());
    }
    if siblings.iter().all(|&(w, _, _)| w.format_id == FormatId::Nvfp4E2M1Delta4Scales) && !siblings.is_empty() {
        return crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::record_nvfp4_siblings(
            ctx,
            rec,
            scratch,
            siblings,
            input_bf16,
            n,
            is_mode_a_draft,
            out_dtype,
        );
    }
    if siblings.iter().all(|&(w, _, _)| w.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft) && !siblings.is_empty() {
        return crate::next_gen_runtime::fp8_seven_octave::record_fp8_seven_octave_siblings(
            ctx,
            rec,
            scratch,
            siblings,
            input_bf16,
            n,
            is_mode_a_draft,
            out_dtype,
        );
    }
    if siblings.len() <= 1
        || siblings.iter().any(|&(w, _, _)| {
            w.format_id == FormatId::Nvfp4E2M1Delta4Scales
                || w.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft
                || crate::next_gen_runtime::gptq_int4_split_three_bit_core::is_gptq_passthrough_weight(w)
                || crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::is_nvfp4_passthrough_weight(w)
        })
    {
        for &(w, bias, out) in siblings {
            record_linear_with_dtype(ctx, rec, scratch, w, input_bf16, bias, out, n, is_mode_a_draft, act_dtype, out_dtype)?;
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
                            h.is_bitnest_1r()
                                || h.is_subtractive_seven_octave()
                                || h.is_fp16_subtractive_four_octave()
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
                        // Across combined `{Q, K, V}` (`sum_grid_m = 384 >= 256 = 4 * 64 CUs`) and `{gate, up}`,
                        // Mode-A Draft already saturates all RDNA 4 CUs (`3,072+` Wave32s @ `wg=256`) in 1 direct
                        // pass (`s_slices = 1`, `0` Split-K partials/reduce/barrier!).
                        let s_slices: u32 = if is_mode_a_draft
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
                    let all_compact_bf16_draft = is_mode_a_draft
                        && siblings
                            .iter()
                            .all(|&(w, _, _)| use_compact_bf16_draft_stage_a(ctx, w, act_dtype));
                    // Barrier #1: all Stage-A groups run concurrently into disjoint slices of `sliced_act_buf`
                    // (using 0-barrier 68 B/blk64 `act_preslice_bf16_draft` for FormatId 10 Draft!).
                    scratch.clear_stage_a_cache();
                    if all_compact_bf16_draft {
                        for (g_idx, &(a_off, a_len, fk, _, _, shift_b)) in act_slices.iter().enumerate() {
                            let exp_off = dispatch_bf16_draft_stage_a_no_barrier(
                                ctx,
                                rec,
                                input_bf16,
                                shift_b,
                                BufferBinding::slice(&scratch.sliced_act_buf, a_off, a_len),
                                n,
                                fk,
                            )?;
                            for plan in &mut plans {
                                if plan.2 == g_idx {
                                    plan.3.act_b1_or_rem_u32 = exp_off;
                                    plan.3.act_xt_u32 = 0;
                                }
                            }
                        }
                        rec.compute_barrier();
                    } else {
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
                    }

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
                            && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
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
                                    act_dtype,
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
                        act_dtype,
                        out_dtype,
                    )?;
                    return Ok(());
                }
            }

            for g in &groups {
                record_linear_with_dtype_siblings(
                    ctx,
                    rec,
                    scratch,
                    g,
                    input_bf16,
                    n,
                    is_mode_a_draft,
                    act_dtype,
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
                !w.buf1_header.as_ref().is_some_and(|h| {
                    h.is_subtractive_seven_octave() || h.is_fp16_subtractive_four_octave()
                })
            }))
        && siblings.iter().all(|&(w, _, _)| w.format_id != FormatId::Passthrough);

    if sibling_splitk_undersat {
        if let Some((fw, fk, fis_k)) = first_quant {
            let shift_binding = fw.column_shift_buf.as_deref().map(BufferBinding::whole);
            let sib_act_dtype = if fw.format_id == FormatId::Fp16SubtractiveFourOctave
                || fw.orig_dtype == "F16"
            {
                NextGenDtype::Fp16
            } else {
                NextGenDtype::Bf16
            };
            let all_compact_bf16_draft = is_mode_a_draft
                && siblings
                    .iter()
                    .all(|&(w, _, _)| use_compact_bf16_draft_stage_a(ctx, w, sib_act_dtype));
            let (act_b1_off, act_xt_off) = if all_compact_bf16_draft {
                record_bf16_draft_stage_a_cached(
                    ctx,
                    rec,
                    scratch,
                    input_bf16,
                    shift_binding,
                    n,
                    fk,
                    true,
                )?
            } else {
                record_stage_a_bf16_with_options_and_barrier(
                    ctx,
                    rec,
                    scratch,
                    input_bf16,
                    shift_binding,
                    n,
                    fk,
                    false,
                    fis_k,
                    false,
                    false,
                    ACT_LAYOUT_MODE_STANDARD_A0_A1,
                    1,
                    true,
                    sib_act_dtype,
                )?
            };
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
                    sib_act_dtype,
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
                        && (b1.flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) == 0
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
            let sib_act_dtype = if first_weight.format_id == FormatId::Fp16SubtractiveFourOctave
                || first_weight.orig_dtype == "F16"
            {
                NextGenDtype::Fp16
            } else {
                act_dtype
            };
            let all_compact_bf16_draft_saturated = is_mode_a_draft
                && siblings
                    .iter()
                    .all(|&(w, _, _)| use_compact_bf16_draft_stage_a(ctx, w, sib_act_dtype));
            if all_compact_bf16_draft_saturated {
                shared_act_offsets = Some(record_bf16_draft_stage_a_cached(
                    ctx,
                    rec,
                    scratch,
                    input_bf16,
                    shift_binding,
                    n,
                    first_cols,
                    true,
                )?);
            } else {
                shared_act_offsets = Some(record_stage_a_bf16_with_options_and_barrier(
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
                    true,
                    sib_act_dtype,
                )?);
            }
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
                act_dtype,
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
                act_dtype,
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
        record_linear_with_dtype(ctx, rec, scratch, w, input_bf16, bias, out, n, is_mode_a_draft, act_dtype, out_dtype)?;
    }
    Ok(())
}

