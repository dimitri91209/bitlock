// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single-row `embed_gather`, canonical tied VRAM sharing, and `16`-sub-block Cauchy-Schwarz
//! `ExactFunnel` `lm_head` dispatch (`engine/src/next_gen_runtime/embed_and_lm_head.rs`).
//!
//! Implements `ZERO_TO_ONE_SPEC.md` Piece #2 (`embed_gather.comp`) and
//! `NEXT_GEN_LOSSLESS_IMPLEMENTATION_PLAN.md` §4.5 (`Stage E` `ExactFunnel` Pass-1/2/3).
//!
//! Used by: `crate::next_gen_runtime::{speculative_burst, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, buffer_arena, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
    SubtractiveSevenOctavePushConstants, NEXTGEN_STORAGE_FLAG_COOP_MAT,
    NEXTGEN_STORAGE_FLAG_INT_DOT, PC_FLAG_BITNEST_1R, PC_FLAG_IS_FUNNEL_PASS3,
    PC_FLAG_IS_MODE_A_DRAFT,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::dispatch_matrix::{record_stage_a_bf16, MatrixDispatchScratch};
use crate::next_gen_runtime::stochastic_sampling::{
    record_funnel_bitnest1r_pass2_topk_lb, record_funnel_pass2_topk_lb, FunnelTopkPushConstants,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};

/// Static GPU scratch buffers for `lm_head` `16`-sub-block `ExactFunnel` (`Layout D` + `Layout B`).
pub struct ExactFunnelScratch {
    /// Pass-1 draft logits (`[max_n, vocab_size]` in `FP32` word slots; updated in place for survivors).
    pub draft_logits_buf: VulkanDeviceBuffer,
    /// Global indirect header (`16` u32) + per-token self-resetting counters & survivor row indices
    /// (`[16 + max_n * (vocab_size + 16)]` u32 — sized `>= vocab_size` so overflow is impossible!).
    pub survivors_and_counters_buf: VulkanDeviceBuffer,
    /// Final exact `verify_argmax[0..max_n-1]` token IDs (`u32`).
    pub argmax_tokens_buf: VulkanDeviceBuffer,
    /// Per-token stride in `u32` words (`vocab_size + 16`) passed via `pc.num_experts_or_survivors`.
    pub max_survivors_per_token: u32,
    pub max_n: u32,
}

impl ExactFunnelScratch {
    pub fn allocate(
        ctx: &NextGenVulkanContext,
        vocab_size: u32,
        max_n: u32,
    ) -> Result<Self, String> {
        let max_n_safe = max_n.max(1);
        let draft_bytes = (max_n_safe as usize)
            .saturating_mul(vocab_size as usize)
            .saturating_mul(4)
            .max(4096);
        // Full vocab_size capacity + 16 header words per token -> zero silent survivor truncation (D-03).
        let slot_stride_words = vocab_size.saturating_add(16);
        let surv_words = 16usize
            .saturating_add((max_n_safe as usize).saturating_mul(slot_stride_words as usize))
            .max(256);
        let argmax_bytes = (max_n_safe as usize).saturating_mul(4).max(256);

        let surv_buf = ctx.allocator.alloc_device_buffer(surv_words * 4)?;
        // Zero global indirect header [0..15] AND every token's [0..15] self-resetting counter header
        // ONCE at startup in a single command submission; funnel_pass2_filter.comp self-resets thereafter!
        let mut zero_staging = ctx.allocator.alloc_host_visible_buffer(64)?;
        zero_staging.write_host_bytes(&[0u8; 64])?;
        let mut rec = ctx.begin_recording(true)?;
        rec.copy_buffer(zero_staging.raw_buffer(), surv_buf.raw_buffer(), 0, 0, 64);
        for tok in 0..max_n_safe {
            let byte_off = ((16usize + (tok as usize) * (slot_stride_words as usize)) * 4) as u64;
            rec.copy_buffer(zero_staging.raw_buffer(), surv_buf.raw_buffer(), 0, byte_off, 64);
        }
        let init_graph = rec.finish()?;
        ctx.submit_and_wait(&init_graph)?;

        Ok(Self {
            draft_logits_buf: ctx.allocator.alloc_device_buffer(draft_bytes)?,
            survivors_and_counters_buf: surv_buf,
            argmax_tokens_buf: ctx.allocator.alloc_device_buffer(argmax_bytes)?,
            max_survivors_per_token: slot_stride_words,
            max_n: max_n_safe,
        })
    }
}

/// Record `embed_gather.comp` (`Layout B`) to gather `n` token rows from `embed_tokens` into
/// `out_embeddings` (`[n, K]` packed `BF16` pairs).
///
/// `aux_word_offset` indexes into `token_ids_buf` (e.g. `0` for a plain `token_ids[]` buffer, or
/// `7 + d` to read `SpecControlState.draft_tokens[d]` directly on GPU with `0` CPU readback).
#[allow(clippy::too_many_arguments)]
pub fn record_embed_gather_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    embed_weight: &LoadedNextGenWeight,
    token_ids_buf: BufferBinding,
    aux_word_offset: u32,
    out_embeddings: BufferBinding,
    n: u32,
) -> Result<(), String> {
    if crate::next_gen_runtime::seven_octave_split_draft_fp32::is_fp32_seven_octave_weight(
        embed_weight,
    ) {
        return crate::next_gen_runtime::seven_octave_split_draft_fp32::record_fp32_seven_octave_embed_gather(
            ctx,
            rec,
            embed_weight,
            token_ids_buf,
            aux_word_offset,
            out_embeddings,
            n,
        );
    }
    if embed_weight.format_id == FormatId::Passthrough {
        let m = embed_weight.orig_shape.first().copied().unwrap_or(0) as u32;
        let orig_k = embed_weight.orig_shape.get(1).copied().unwrap_or(0) as u32;
        let is_fp32 = embed_weight.orig_dtype == "F32";
        let k = if is_fp32 { orig_k * 2 } else { orig_k };
        let num_blk64 = k.div_ceil(64);
        let embed_wg = 64u32.min(ctx.caps.max_compute_work_group_invocations.max(64));
        let pipe = ctx.load_pipeline("embed_gather_passthrough", NextGenLayoutKind::LayoutB, Some(embed_wg))?;
        let mut pc = MatrixPushConstants::default();
        pc.m = m;
        pc.n = n;
        pc.k = k;
        pc.num_blk64 = num_blk64;
        pc.out_row_stride_u32 = k.div_ceil(2);
        pc.aux_word_offset = aux_word_offset;
        let bindings = [
            BufferBinding::whole(&embed_weight.weight_buf1),
            ctx.dummy_binding(),
            ctx.dummy_binding(),
            ctx.dummy_binding(),
            out_embeddings,
            token_ids_buf,
        ];
        rec.dispatch(&pipe, &bindings, &pc, num_blk64, n, 1)?;
        rec.compute_barrier();
        return Ok(());
    }

    let b1 = embed_weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| "embed_tokens missing Buffer1Header".to_string())?;
    let embed_wg = 64u32.min(ctx.caps.max_compute_work_group_invocations.max(64));
    let bindings = [
        BufferBinding::whole(&embed_weight.weight_buf1),
        embed_weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding()),
        embed_weight
            .column_shift_buf
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding()),
        ctx.dummy_binding(),
        out_embeddings,
        token_ids_buf,
    ];
    if b1.is_subtractive_seven_octave() || b1.is_fp16_subtractive_four_octave() {
        let dtype = if b1.is_fp16_subtractive_four_octave() {
            NextGenDtype::Fp16
        } else {
            NextGenDtype::Bf16
        };
        let shader_name = if b1.is_fp16_subtractive_four_octave() {
            "embed_gather_fp16_subtractive_four_octave"
        } else {
            "embed_gather_subtractive_seven_octave"
        };
        let mut sub_pc = SubtractiveSevenOctavePushConstants::from_headers(
            b1,
            embed_weight.buf2_header.as_ref(),
            n,
            dtype,
            dtype,
        );
        // embed_gather writes [n, ceil(K/2)] packed 16-bit u32 pairs per token!
        sub_pc.out_row_stride_u32 = b1.orig_k.div_ceil(2);
        sub_pc.aux_word_offset = aux_word_offset;
        let pipe = ctx.load_pipeline(
            shader_name,
            NextGenLayoutKind::LayoutB,
            Some(embed_wg),
        )?;
        rec.dispatch_raw_pc(
            &pipe,
            &bindings,
            sub_pc.as_bytes(),
            b1.orig_k.div_ceil(64),
            n,
            1,
        )?;
    } else {
        let mut pc = MatrixPushConstants::from_headers(
            b1,
            embed_weight.buf2_header.as_ref(),
            n,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        );
        // embed_gather writes [n, ceil(K/2)] packed BF16 u32 pairs per token!
        pc.out_row_stride_u32 = b1.orig_k.div_ceil(2);
        pc.aux_word_offset = aux_word_offset;
        let pipe = ctx.load_pipeline("embed_gather", NextGenLayoutKind::LayoutB, Some(embed_wg))?;
        rec.dispatch(&pipe, &bindings, &pc, b1.orig_k.div_ceil(64), n, 1)?;
    }
    rec.compute_barrier();
    Ok(())
}

/// Pure hardware-capability dispatch selector for `Stage E` `ExactFunnel` Pass-1 (`Core Rule 16` +
/// `ZERO_TO_ONE_SPEC.md` §3.1 Core Vulkan `1.3+` fallback guarantees).
pub(crate) fn select_funnel_pass1_dispatch(
    format_id: FormatId,
    b1_flags: u32,
    orig_k: u32,
    n: u32,
    storage_flags: u32,
    subgroup_size: u32,
    cm_m: u32,
    cm_n: u32,
    cm_k: u32,
    max_wg_invocations: u32,
) -> (&'static str, Option<u32>, u32) {
    let max_wg = max_wg_invocations.max(64);
    let has_int_dot = (storage_flags & NEXTGEN_STORAGE_FLAG_INT_DOT) != 0;
    let has_coop_mat = (storage_flags & NEXTGEN_STORAGE_FLAG_COOP_MAT) != 0;
    let use_fast_8p2_o1 = format_id == FormatId::Bf16ChainedPopcount12OctDirect
        && (b1_flags & crate::next_gen_runtime::abi::BUF1_FLAG_HAS_O1_ROW_OFFSETS) != 0
        && (b1_flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_8BIT) != 0
        && (b1_flags & crate::next_gen_runtime::abi::BUF1_FLAG_PLANE_A_IS_S8) != 0
        && has_int_dot
        && subgroup_size == 32;
    let use_fast_8p2_coop = n >= 2
        && use_fast_8p2_o1
        && has_coop_mat
        && cm_m == 16
        && cm_n == 16
        && cm_k >= 16;
    if use_fast_8p2_coop {
        (
            "funnel_pass1_draft_8p2_coop",
            Some(256u32.min(max_wg)),
            n.div_ceil(16),
        )
    } else if use_fast_8p2_o1 {
        let wg = if orig_k.div_ceil(64) >= 16 { 256 } else { 128 };
        ("funnel_pass1_draft_8p2_o1", Some(wg.min(max_wg)), n)
    } else {
        ("gemv_bf16_draft", None, n)
    }
}

/// Record the `4`-step `16`-sub-block Cauchy-Schwarz `ExactFunnel` `lm_head` (`Stage E`):
/// 1. `Stage A` with `act_subblock_norms` enabled (`binding 3`).
/// 2. Pass-1: `8`-bit `Plane-A` Draft logits (`gemv_bf16_draft` / `PLANE_A_IS_8BIT`).
/// 3. Pass-2 (`funnel_pass2_filter.comp`, `Layout D`): `4` `OpUDot`s + survivor compaction.
/// 4. Pass-3 (`funnel_pass3_survivors.comp`, `Layout B`): exact `Plane-B` + `Row-CSR` on survivors
///    only -> canonical exact greedy argmax in `funnel_scratch.argmax_tokens_buf`.
#[allow(clippy::too_many_arguments)]
pub fn record_lm_head_exact_funnel_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    hidden_bf16: BufferBinding,
    spec_control_buf: BufferBinding,
    n: u32,
) -> Result<(), String> {
    record_lm_head_exact_funnel_bf16_impl(
        ctx,
        rec,
        mat_scratch,
        funnel_scratch,
        lm_head_weight,
        hidden_bf16,
        spec_control_buf,
        n,
        None,
    )
}

/// Record stochastic `ExactFunnel` `lm_head` (`§3.5`): shares Stage A, Pass-1 Draft, Phase-1
/// filter, and Pass-3 exact survivor evaluation with [`record_lm_head_exact_funnel_bf16`],
/// replacing only Phase 0 with unseen-witness `funnel_pass2_topk_lb.comp` and skipping
/// `argmax_f32_rows` (`sample_logits_f32` scans `draft_logits_buf` directly).
#[allow(clippy::too_many_arguments)]
pub fn record_lm_head_exact_funnel_topk_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    hidden_bf16: BufferBinding,
    spec_control_buf: BufferBinding,
    sampling_ctrl_word_off: u32,
    n: u32,
) -> Result<(), String> {
    record_lm_head_exact_funnel_bf16_impl(
        ctx,
        rec,
        mat_scratch,
        funnel_scratch,
        lm_head_weight,
        hidden_bf16,
        spec_control_buf,
        n,
        Some(sampling_ctrl_word_off),
    )
}

#[allow(clippy::too_many_arguments)]
fn record_lm_head_exact_funnel_bf16_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    hidden_bf16: BufferBinding,
    spec_control_buf: BufferBinding,
    n: u32,
    topk_sampling_ctrl_word_off: Option<u32>,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    if n > funnel_scratch.max_n {
        return Err(format!(
            "ExactFunnel batch n={n} exceeds allocated max_n={}",
            funnel_scratch.max_n
        ));
    }
    let b1 = lm_head_weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| "lm_head missing Buffer1Header for ExactFunnel".to_string())?;
    let shift_binding = lm_head_weight
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);

    // Step 1: Stage A with fused 16-sub-block activation norms enabled (`binding 3`, 0 extra dispatch!).
    let (act_b1_off, act_xt_off) = record_stage_a_bf16(
        ctx,
        rec,
        mat_scratch,
        hidden_bf16,
        shift_binding,
        n,
        b1.orig_k,
        true,
        false,
    )?;

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        lm_head_weight.buf2_header.as_ref(),
        n,
        NextGenDtype::Bf16,
        NextGenDtype::Fp32,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    pc.num_experts_or_survivors = funnel_scratch.max_survivors_per_token;

    // Step 2: Pass-1 Draft logits (8-bit Plane-A):
    //   - N >= 2 (`K = 3, 7, 15` Verify / prefill): 1x-weight-read `CoopMat` (`funnel_pass1_draft_8p2_coop`,
    //     cuts `Qwen3-8B` `K=15` `lm_head` VRAM traffic `16x`: `9.96 GB -> 0.62 GB`!)
    //   - N == 1: 0-weight-LDS 8-octave `funnel_pass1_draft_8p2_o1` (`WG=256` when `num_blk64 >= 8`)
    let max_wg_invocations = ctx.caps.max_compute_work_group_invocations.max(64);
    let mut pc_p1 = pc;
    pc_p1.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    let (p1_shader, p1_wg, p1_gz) = select_funnel_pass1_dispatch(
        lm_head_weight.format_id,
        b1.flags,
        b1.orig_k,
        n,
        ctx.base_spec.storage_flags,
        ctx.base_spec.subgroup_size,
        ctx.base_spec.cm_m,
        ctx.base_spec.cm_n,
        ctx.base_spec.cm_k,
        max_wg_invocations,
    );
    let p1_pipe = ctx.load_pipeline(p1_shader, NextGenLayoutKind::LayoutB, p1_wg)?;
    let p1_bindings = [
        BufferBinding::whole(&lm_head_weight.weight_buf1),
        ctx.dummy_binding(),
        BufferBinding::whole(&mat_scratch.sliced_act_buf),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        ctx.dummy_binding(),
    ];
    rec.dispatch(&p1_pipe, &p1_bindings, &pc_p1, b1.orig_m.div_ceil(16), 1, p1_gz)?;
    rec.compute_barrier();

    // Step 3: Pass-2 16-sub-block Cauchy-Schwarz filter (Layout D, 4 OpUDots, 2 phases):
    //   Phase 0: greedy top-1 `funnel_pass2_filter` (`bit 19 == 0`) or unseen-witness stochastic
    //            top-`K` lower bound `funnel_pass2_topk_lb.comp` (`Some(sampling_ctrl_word_off)`).
    //   Phase 1 (`bit 19 != 0`): compact survivor_rows[] where draft + err >= threshold.
    let p2_pipe = ctx.load_pipeline("funnel_pass2_filter", NextGenLayoutKind::LayoutD, None)?;
    let p2_bindings = [
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        BufferBinding::whole(&lm_head_weight.weight_buf1),
        BufferBinding::whole(&mat_scratch.act_subblock_norms_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
        spec_control_buf,
    ];
    let lx = ctx.base_spec.local_size_x.max(64);
    let rows_per_wg = lx.saturating_mul(4);
    if let Some(sampling_ctrl_word_off) = topk_sampling_ctrl_word_off {
        let topk_pc = FunnelTopkPushConstants {
            vocab_rows: b1.orig_m,
            num_tokens: n,
            out_row_stride_u32: b1.orig_m,
            survivor_slot_stride_u32: funnel_scratch.max_survivors_per_token,
            funnel_norms_word_off: b1.funnel_norms_word_off,
            sampling_ctrl_word_off,
            reserved_pad0: 0,
            reserved_pad1: 0,
        };
        record_funnel_pass2_topk_lb(
            ctx,
            rec,
            BufferBinding::whole(&funnel_scratch.draft_logits_buf),
            BufferBinding::whole(&lm_head_weight.weight_buf1),
            BufferBinding::whole(&mat_scratch.act_subblock_norms_buf),
            BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
            spec_control_buf,
            &topk_pc,
        )?;
    } else {
        let mut pc_p2_phase0 = pc;
        pc_p2_phase0.flags &= !PC_FLAG_IS_FUNNEL_PASS3;
        rec.dispatch(
            &p2_pipe,
            &p2_bindings,
            &pc_p2_phase0,
            b1.orig_m.div_ceil(rows_per_wg),
            n,
            1,
        )?;
        rec.compute_barrier();
    }

    let mut pc_p2_phase1 = pc;
    pc_p2_phase1.flags |= PC_FLAG_IS_FUNNEL_PASS3;
    // Batch-deduplicated Phase 1: grid Y = 1 reads `wn0..wn4` once across all `n` tokens!
    rec.dispatch(
        &p2_pipe,
        &p2_bindings,
        &pc_p2_phase1,
        b1.orig_m.div_ceil(rows_per_wg),
        1,
        1,
    )?;
    rec.compute_to_indirect_barrier();

    // Step 4: Pass-3 Exact survivor evaluation (Layout B, O(1) row offsets, vkCmdDispatchIndirect).
    // Grid `(dedup_surv_count, 1, 1)` is written by Pass-2 Phase 1 at `surv_buf[0..2]`;
    // each WG splits `num_blk64` across up to 8..16 independent subgroups (`p3_wg <= max_wg_invocations`).
    let mut pc_p3 = pc;
    pc_p3.flags |= PC_FLAG_IS_FUNNEL_PASS3;
    let p3_wg = ctx
        .base_spec
        .subgroup_size
        .saturating_mul(4)
        .clamp(64, 128)
        .min(max_wg_invocations);
    let p3_pipe = ctx.load_pipeline("funnel_pass3_survivors", NextGenLayoutKind::LayoutB, Some(p3_wg))?;
    let p3_bindings = [
        BufferBinding::whole(&lm_head_weight.weight_buf1),
        lm_head_weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding()),
        BufferBinding::whole(&mat_scratch.sliced_act_buf),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
    ];
    rec.dispatch_indirect(
        &p3_pipe,
        &p3_bindings,
        &pc_p3,
        funnel_scratch.survivors_and_counters_buf.raw_buffer(),
        0,
    )?;
    rec.compute_barrier();

    if topk_sampling_ctrl_word_off.is_some() {
        return Ok(());
    }

    // Step 5: Canonical min-index greedy argmax over exact survivor-updated logits -> argmax_tokens_buf.
    // Scans strictly `survivor_rows[0..cnt]` (`PC_FLAG_IS_FUNNEL_PASS3`) when `0 < cnt < max_cap`,
    // falling back to `0..M` on overflow or empty survivor list (`100%` Lean-proved exact!).
    // Respect Universal Vulkan 1.3+ `SPEC_LOCAL_SIZE_X` cap (`<= 256` desktop / `<= 128` Core-1.3).
    let argmax_workgroup_size = ctx
        .base_spec
        .local_size_x
        .min(256)
        .min(max_wg_invocations);
    let argmax_pipe = ctx.load_pipeline(
        "argmax_f32_rows",
        NextGenLayoutKind::LayoutD,
        Some(argmax_workgroup_size),
    )?;
    let mut pc_argmax = MatrixPushConstants::default();
    pc_argmax.m = b1.orig_m;
    pc_argmax.n = n;
    pc_argmax.out_row_stride_u32 = b1.orig_m;
    pc_argmax.num_experts_or_survivors = funnel_scratch.max_survivors_per_token;
    pc_argmax.aux_word_offset = 0;
    pc_argmax.flags = PC_FLAG_IS_FUNNEL_PASS3;
    let argmax_bindings = [
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
        ctx.dummy_binding(),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.argmax_tokens_buf),
    ];
    rec.dispatch(&argmax_pipe, &argmax_bindings, &pc_argmax, n, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

/// Record the `4`-step `FlashProve` Ball-and-Box `BitNest-1R` `lm_head` Verify pipeline (`Spec 04 §§1.4, 5.3`)
/// without fiber permutation remapping (wrapper around [`record_lm_head_bitnest1r_flashprove_with_perm_bf16`]).
#[allow(clippy::too_many_arguments)]
pub fn record_lm_head_bitnest1r_flashprove_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    residual_norm_ceil_buf: BufferBinding,
    max_anchor_exp_buf: BufferBinding,
    hidden_bf16: BufferBinding,
    n: u32,
) -> Result<(), String> {
    record_lm_head_bitnest1r_flashprove_with_perm_bf16(
        ctx,
        rec,
        mat_scratch,
        funnel_scratch,
        lm_head_weight,
        residual_norm_ceil_buf,
        max_anchor_exp_buf,
        None,
        hidden_bf16,
        n,
    )
}

/// Record the `4`-step `FlashProve` Ball-and-Box `BitNest-1R` `lm_head` Verify pipeline (`Spec 04 §§1.4, 5.3`):
/// 1. Stage A (`act_preslice_bf16.comp`, `with_funnel_norms = true`, `is_karatsuba = false`):
///    writes `B0_HI + B0_LO + B1 + cold` + `act_subblock_norms_buf`.
/// 2. Pass-1 (`funnel_bitnest1r_pass1_draft_coop`, `Layout B`): reads `Buffer 1` (`415 MB`) ONCE
///    across up to `16` tokens -> `FP32` draft logits in `funnel_scratch.draft_logits_buf`.
/// 3. Pass-2 (`funnel_bitnest1r_pass2_filter`, `Layout D`, `2` phases): exact integer Cauchy–Schwarz
///    Ball-and-Box filter using `(row_residual_norm_ceil_u16, row_max_anchor_exp_u8)` -> `surv_buf`.
/// 4. Pass-3 (`funnel_bitnest1r_pass3_survivors`, `Layout B`, `vkCmdDispatchIndirect`): exact
///    `BitNest-1R` (`Buf1 + Buf2 + Tail16 + Row-CSR`) on surviving rows ONLY, followed by
///    `argmax_f32_rows` -> canonical exact greedy argmax (with GPU `lm_head_fiber_perm_u32` remap when present)
///    in `funnel_scratch.argmax_tokens_buf`.
#[allow(clippy::too_many_arguments)]
pub fn record_lm_head_bitnest1r_flashprove_with_perm_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    residual_norm_ceil_buf: BufferBinding,
    max_anchor_exp_buf: BufferBinding,
    lm_head_fiber_perm_buf: Option<BufferBinding>,
    hidden_bf16: BufferBinding,
    n: u32,
) -> Result<(), String> {
    record_lm_head_bitnest1r_flashprove_impl(
        ctx,
        rec,
        mat_scratch,
        funnel_scratch,
        lm_head_weight,
        residual_norm_ceil_buf,
        max_anchor_exp_buf,
        lm_head_fiber_perm_buf,
        hidden_bf16,
        n,
        None,
    )
}

/// Record stochastic `BitNest-1R` `FlashProve` `lm_head` (`§3.5`): shares Stage A, Pass-1 Draft,
/// Phase-1 filter, and Pass-3 exact survivor evaluation with [`record_lm_head_bitnest1r_flashprove_with_perm_bf16`],
/// replacing Phase 0 with unseen-witness `funnel_bitnest1r_pass2_topk_lb.comp` (`Layout B`, `6` SSBOs)
/// and skipping `argmax_f32_rows` (`sample_logits_f32` scans `draft_logits_buf` directly).
#[allow(clippy::too_many_arguments)]
pub fn record_lm_head_bitnest1r_flashprove_topk_bf16(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    residual_norm_ceil_buf: BufferBinding,
    max_anchor_exp_buf: BufferBinding,
    spec_control_buf: BufferBinding,
    sampling_ctrl_word_off: u32,
    hidden_bf16: BufferBinding,
    n: u32,
) -> Result<(), String> {
    record_lm_head_bitnest1r_flashprove_impl(
        ctx,
        rec,
        mat_scratch,
        funnel_scratch,
        lm_head_weight,
        residual_norm_ceil_buf,
        max_anchor_exp_buf,
        None,
        hidden_bf16,
        n,
        Some((spec_control_buf, sampling_ctrl_word_off)),
    )
}

#[allow(clippy::too_many_arguments)]
fn record_lm_head_bitnest1r_flashprove_impl(
    ctx: &NextGenVulkanContext,
    rec: &mut NextGenCommandRecorder<'_>,
    mat_scratch: &mut MatrixDispatchScratch,
    funnel_scratch: &ExactFunnelScratch,
    lm_head_weight: &LoadedNextGenWeight,
    residual_norm_ceil_buf: BufferBinding,
    max_anchor_exp_buf: BufferBinding,
    lm_head_fiber_perm_buf: Option<BufferBinding>,
    hidden_bf16: BufferBinding,
    n: u32,
    topk_spec_ctrl: Option<(BufferBinding, u32)>,
) -> Result<(), String> {
    if n == 0 {
        return Ok(());
    }
    if n > funnel_scratch.max_n {
        return Err(format!(
            "record_lm_head_bitnest1r_flashprove_bf16: n={n} exceeds max_n={}",
            funnel_scratch.max_n
        ));
    }
    let b1 = lm_head_weight
        .buf1_header
        .as_ref()
        .ok_or_else(|| "lm_head missing Buffer1Header for BitNest-1R FlashProve".to_string())?;
    if !b1.is_bitnest_1r() {
        return Err("record_lm_head_bitnest1r_flashprove_bf16 requires BUF1_FLAG_BITNEST_1R".to_string());
    }
    let shift_binding = lm_head_weight
        .column_shift_buf
        .as_deref()
        .map(BufferBinding::whole);

    // Step 1: Stage A with `with_funnel_norms = true` (`B0_HI + B0_LO + B1 + cold` + `act_subblock_norms_buf`).
    let (act_b1_off, act_xt_off) = record_stage_a_bf16(
        ctx,
        rec,
        mat_scratch,
        hidden_bf16,
        shift_binding,
        n,
        b1.orig_k,
        true,
        false,
    )?;

    let mut pc = MatrixPushConstants::from_headers(
        b1,
        lm_head_weight.buf2_header.as_ref(),
        n,
        NextGenDtype::Bf16,
        NextGenDtype::Fp32,
    );
    pc.act_b1_or_rem_u32 = act_b1_off;
    pc.act_xt_u32 = act_xt_off;
    pc.num_experts_or_survivors = funnel_scratch.max_survivors_per_token;
    pc.reserved_pad = b1.group_k_blocks();

    let max_wg_invocations = ctx.caps.max_compute_work_group_invocations.max(64);

    // Step 2: Pass-1 `funnel_bitnest1r_pass1_draft_coop` (`Layout B`, `WG=256`, `grid=(ceil(M/16), 1, ceil(N/16))`).
    let mut pc_p1 = pc;
    pc_p1.flags |= PC_FLAG_IS_MODE_A_DRAFT;
    let p1_wg = 256u32.min(max_wg_invocations);
    let p1_pipe = ctx.load_pipeline(
        "funnel_bitnest1r_pass1_draft_coop",
        NextGenLayoutKind::LayoutB,
        Some(p1_wg),
    )?;
    let p1_bindings = [
        BufferBinding::whole(&lm_head_weight.weight_buf1),
        ctx.dummy_binding(),
        BufferBinding::whole(&mat_scratch.sliced_act_buf),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        ctx.dummy_binding(),
    ];
    rec.dispatch(
        &p1_pipe,
        &p1_bindings,
        &pc_p1,
        b1.orig_m.div_ceil(16),
        1,
        n.div_ceil(16),
    )?;
    rec.compute_barrier();

    // Step 3: Pass-2 `funnel_bitnest1r_pass2_filter` (`Layout D`) or stochastic unseen-witness
    // Phase 0 `funnel_bitnest1r_pass2_topk_lb` (`Layout B`, `6` SSBOs) followed by unchanged Phase 1.
    let p2_pipe = ctx.load_pipeline(
        "funnel_bitnest1r_pass2_filter",
        NextGenLayoutKind::LayoutD,
        None,
    )?;
    let p2_bindings = [
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        residual_norm_ceil_buf,
        BufferBinding::whole(&mat_scratch.act_subblock_norms_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
        max_anchor_exp_buf,
    ];
    let local_x = ctx.base_spec.local_size_x.max(64);
    let rows_per_wg = local_x.saturating_mul(4);
    if let Some((spec_control_buf, sampling_ctrl_word_off)) = topk_spec_ctrl {
        let topk_pc = FunnelTopkPushConstants {
            vocab_rows: b1.orig_m,
            num_tokens: n,
            out_row_stride_u32: b1.orig_m,
            survivor_slot_stride_u32: funnel_scratch.max_survivors_per_token,
            funnel_norms_word_off: 0,
            sampling_ctrl_word_off,
            reserved_pad0: 0,
            reserved_pad1: 0,
        };
        record_funnel_bitnest1r_pass2_topk_lb(
            ctx,
            rec,
            BufferBinding::whole(&funnel_scratch.draft_logits_buf),
            residual_norm_ceil_buf,
            BufferBinding::whole(&mat_scratch.act_subblock_norms_buf),
            BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
            max_anchor_exp_buf,
            spec_control_buf,
            &topk_pc,
        )?;
    } else {
        let mut pc_p2_phase0 = pc;
        pc_p2_phase0.flags &= !PC_FLAG_IS_FUNNEL_PASS3;
        rec.dispatch(
            &p2_pipe,
            &p2_bindings,
            &pc_p2_phase0,
            b1.orig_m.div_ceil(rows_per_wg),
            n,
            1,
        )?;
        rec.compute_barrier();
    }

    let mut pc_p2_phase1 = pc;
    pc_p2_phase1.flags |= PC_FLAG_IS_FUNNEL_PASS3;
    rec.dispatch(
        &p2_pipe,
        &p2_bindings,
        &pc_p2_phase1,
        b1.orig_m.div_ceil(rows_per_wg),
        1,
        1,
    )?;
    rec.compute_to_indirect_barrier();

    // Step 4: Pass-3 `funnel_bitnest1r_pass3_survivors` (`Layout B`, `vkCmdDispatchIndirect`).
    let mut pc_p3 = pc;
    pc_p3.flags |= PC_FLAG_IS_FUNNEL_PASS3;
    let p3_wg = ctx
        .base_spec
        .subgroup_size
        .saturating_mul(4)
        .clamp(64, 128)
        .min(max_wg_invocations);
    let p3_pipe = ctx.load_pipeline(
        "funnel_bitnest1r_pass3_survivors",
        NextGenLayoutKind::LayoutB,
        Some(p3_wg),
    )?;
    let p3_bindings = [
        BufferBinding::whole(&lm_head_weight.weight_buf1),
        lm_head_weight
            .weight_buf2
            .as_deref()
            .map(BufferBinding::whole)
            .unwrap_or_else(|| ctx.dummy_binding()),
        BufferBinding::whole(&mat_scratch.sliced_act_buf),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
    ];
    rec.dispatch_indirect(
        &p3_pipe,
        &p3_bindings,
        &pc_p3,
        funnel_scratch.survivors_and_counters_buf.raw_buffer(),
        0,
    )?;
    rec.compute_barrier();

    if topk_spec_ctrl.is_some() {
        return Ok(());
    }

    // Step 5: Canonical min-index greedy argmax over exact survivor-updated logits -> argmax_tokens_buf.
    let argmax_workgroup_size = ctx
        .base_spec
        .local_size_x
        .min(256)
        .min(max_wg_invocations);
    let argmax_pipe = ctx.load_pipeline(
        "argmax_f32_rows",
        NextGenLayoutKind::LayoutD,
        Some(argmax_workgroup_size),
    )?;
    let mut pc_argmax = MatrixPushConstants::default();
    pc_argmax.m = b1.orig_m;
    pc_argmax.n = n;
    pc_argmax.out_row_stride_u32 = b1.orig_m;
    pc_argmax.num_experts_or_survivors = funnel_scratch.max_survivors_per_token;
    pc_argmax.aux_word_offset = 0;
    pc_argmax.flags = PC_FLAG_IS_FUNNEL_PASS3
        | if lm_head_fiber_perm_buf.is_some() {
            PC_FLAG_BITNEST_1R
        } else {
            0
        };
    let argmax_bindings = [
        BufferBinding::whole(&funnel_scratch.draft_logits_buf),
        BufferBinding::whole(&funnel_scratch.survivors_and_counters_buf),
        lm_head_fiber_perm_buf.unwrap_or_else(|| ctx.dummy_binding()),
        ctx.dummy_binding(),
        BufferBinding::whole(&funnel_scratch.argmax_tokens_buf),
    ];
    rec.dispatch(&argmax_pipe, &argmax_bindings, &pc_argmax, n, 1, 1)?;
    rec.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod exact_funnel_tests {
    use super::*;
    use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
    use crate::next_gen_codec::binary_format::FormatId as CodecFormatId;
    use crate::next_gen_runtime::abi::Buffer1Header;
    use std::sync::Arc;

    #[test]
    fn test_funnel_pass1_core13_fallback_and_wg_clamp() {
        use crate::next_gen_runtime::abi::{
            BUF1_FLAG_HAS_O1_ROW_OFFSETS, BUF1_FLAG_PLANE_A_IS_8BIT, BUF1_FLAG_PLANE_A_IS_S8,
        };
        let s8_flags =
            BUF1_FLAG_HAS_O1_ROW_OFFSETS | BUF1_FLAG_PLANE_A_IS_8BIT | BUF1_FLAG_PLANE_A_IS_S8;
        // Full desktop Vulkan 1.3 + CoopMat + IntDot: uses CoopMat at N=16 with WG=256.
        assert_eq!(
            select_funnel_pass1_dispatch(
                FormatId::Bf16ChainedPopcount12OctDirect,
                s8_flags,
                4096,
                16,
                NEXTGEN_STORAGE_FLAG_COOP_MAT | NEXTGEN_STORAGE_FLAG_INT_DOT,
                32,
                16,
                16,
                16,
                256,
            ),
            ("funnel_pass1_draft_8p2_coop", Some(256), 1)
        );
        // Core-1.3 without CoopMat (but with IntDot + max_wg=128): falls back to 8p2_o1 clamped to 128.
        assert_eq!(
            select_funnel_pass1_dispatch(
                FormatId::Bf16ChainedPopcount12OctDirect,
                s8_flags,
                4096,
                16,
                NEXTGEN_STORAGE_FLAG_INT_DOT,
                32,
                16,
                16,
                16,
                128,
            ),
            ("funnel_pass1_draft_8p2_o1", Some(128), 16)
        );
        // Core-1.3 without IntDot: falls back to pure-ALU gemv_bf16_draft.
        assert_eq!(
            select_funnel_pass1_dispatch(
                FormatId::Bf16ChainedPopcount12OctDirect,
                s8_flags,
                4096,
                16,
                0,
                32,
                16,
                16,
                16,
                128,
            ),
            ("gemv_bf16_draft", None, 16)
        );
    }

    #[test]
    fn test_l2_gpu_batched_exact_funnel_tok_mask_n16_exact() {
        let spv_dir = NextGenVulkanContext::resolve_nextgen_spv_dir();
        if !spv_dir.join("funnel_pass2_filter.spv").is_file()
            || !spv_dir.join("funnel_pass3_survivors.spv").is_file()
        {
            return;
        }
        let ctx = NextGenVulkanContext::new().expect("vk ctx");
        let vocab: usize = 128;
        let k: usize = 130; // ragged K % 64 != 0
        let n: usize = 16;
        let x_stride_u16 = (k + 1) & !1;

        // Distinct per-token hidden vectors & distinct planted winners so tok_mask has sparse 1-bit & multi-bit rows!
        let mut weights = vec![0u16; vocab * k];
        for r in 0..vocab {
            for c in 0..k {
                let sign = if ((r.wrapping_mul(3) + c) & 1) != 0 { 0x8000u16 } else { 0u16 };
                let exp = 121u16 + (((r + c) % 4) as u16);
                let mant = ((r * 11 + c * 5) & 0x7F) as u16;
                weights[r * k + c] = sign | (exp << 7) | mant;
            }
        }
        let mut x_bf16 = vec![0u16; n * x_stride_u16];
        let mut expected_winners = Vec::with_capacity(n);
        for t in 0..n {
            // Plant a unique dominant block of 8 columns per token on row `winner_row`
            let winner_row = (t * 7 + 5) % vocab;
            expected_winners.push(winner_row as u32);
            for c in 0..k {
                let is_tok_band = (c / 8) == t;
                let val = if is_tok_band {
                    (129u16 << 7) | ((c & 0x7F) as u16)
                } else {
                    (123u16 << 7) | (((t * 13 + c * 7) & 0x7F) as u16)
                };
                x_bf16[t * x_stride_u16 + c] = val;
                if is_tok_band {
                    weights[winner_row * k + c] = (128u16 << 7) | ((c & 0x7F) as u16);
                }
            }
        }

        let opts = Bf16EncodeOptions {
            format_id: CodecFormatId::Bf16ChainedPopcount12OctDirect,
            has_o1_row_offsets: true,
            plane_a_is_8bit: true,
            emit_funnel_norms: true,
            has_column_shift: false,
        };
        let enc = encode_bf16_tensor(&weights, 1, vocab, k, &[], opts).expect("encode");
        let b1_bytes: &[u8] = bytemuck::cast_slice(&enc.buf1_u32);
        let b1_hdr = Buffer1Header::parse_bytes(b1_bytes).expect("parse b1");
        let w1_dev = Arc::new(ctx.alloc_and_upload_device(b1_bytes).expect("upload b1"));
        let lm_head = LoadedNextGenWeight {
            logical_name: "lm_head.weight".to_string(),
            format_id: FormatId::Bf16ChainedPopcount12OctDirect,
            orig_dtype: "BF16".to_string(),
            orig_shape: vec![vocab, k],
            buf1_header: Some(b1_hdr),
            buf2_header: None,
            weight_buf1: w1_dev,
            weight_buf2: None,
            column_shift_buf: None,
            paired_perm_group: None,
        };
        let x_dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&x_bf16)).expect("X");
        let mut mat_scratch =
            MatrixDispatchScratch::allocate(&ctx, n as u32, k as u32, vocab as u32).expect("mat");
        let funnel_scratch =
            ExactFunnelScratch::allocate(&ctx, vocab as u32, n as u32).expect("funnel");

        let mut rec = ctx.begin_recording(false).expect("rec");
        record_lm_head_exact_funnel_bf16(
            &ctx,
            &mut rec,
            &mut mat_scratch,
            &funnel_scratch,
            &lm_head,
            BufferBinding::whole(&x_dev),
            ctx.dummy_binding(),
            n as u32,
        )
        .expect("record N=16");
        let graph = rec.finish().expect("finish");
        // Replay twice with 0 buffer clears to verify self-resetting counters + tok_mask!
        ctx.submit_and_wait(&graph).expect("submit 1");
        ctx.submit_and_wait(&graph).expect("submit 2");

        let argmax_raw = ctx
            .download_from_device(&funnel_scratch.argmax_tokens_buf, 0, n * 4)
            .expect("dl argmax");
        let argmax_u32: &[u32] = bytemuck::cast_slice(&argmax_raw);
        assert_eq!(
            argmax_u32,
            expected_winners.as_slice(),
            "Batched N=16 ExactFunnel tok_mask argmax mismatch"
        );
    }
}
