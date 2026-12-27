// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal Vulkan `1.3+` GPU-resident stochastic sampling scratch buffers, push-constant ABIs,
//! per-request history seeding, unseen-witness `ExactFunnel`/`FlashProve` top-`K` launchers,
//! and workgroup-parallel verify/rollback command recorders
//! (`engine/src/next_gen_runtime/stochastic_sampling.rs`).
//!
//! What this module computes:
//!   - Defines request-invariant Vulkan push-constant blocks (`SampleLogitsPushConstants` `36 B`,
//!     `StochasticVerifyPushConstants` `32 B`, `StochasticTreeVerifyPushConstants` `32 B`, and
//!     `FunnelTopkPushConstants` `32 B`).
//!   - Maps `(SamplerInputDtype, has_fiber_perm, SamplerEmitMode)` to the `14` single-purpose
//!     `gpu_vulkan/backbone/sample_logits_*.comp` entrypoints (`0` unused SSBO bindings) and
//!     aligns workgroup sizes dynamically via `align_workgroup_local_size_x` (`Core Rule 16`).
//!   - Manages lazily-allocated `StochasticSamplingScratch` (`0` VRAM overhead on pure-greedy
//!     requests) and `CachedStochasticDecodeGraphs` with `None -> Some` descriptor-binding
//!     invalidation for optional `recent_counts_buf` / `logit_bias_buf`.
//!   - Seeds `SamplingControlBlock`, `seen_token_bitmap`, `seen_row_bitmap`, `recent_counts_buf`,
//!     and sparse `logit_bias_buf` from `full_prompt_ids` (`0..prompt_len`) in a single submission.
//!
//! Why its math is exact:
//!   Imports all sampling configuration, `FP32 -> Q30` RNE, and `128 B` `SamplingControlBlock`
//!   encoding once from `crate::common::sampling_config` (`Core Rules 2, 13 & 14`; `0` `f64`).
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, model_families::decode_graphs,
//!          embed_and_lm_head, qwen4_layer_dispatch}`.
//! Calls:   `crate::common::sampling_config`, `crate::next_gen_runtime::{abi, speculative_burst,
//!          vulkan_context, model_families::decode_graphs}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::device_caps::VulkanStorageProfile;
use crate::common::sampling_config::{canonicalize_f32_zero_bits, SamplingParams};
use crate::next_gen_runtime::abi::NextGenLayoutKind;
use crate::next_gen_runtime::model_families::decode_graphs::CachedDecodeGraphs;
use crate::next_gen_runtime::speculative_burst::SpecControlBuffers;
use crate::next_gen_runtime::vulkan_context::{
    align_workgroup_local_size_x, BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};
use std::collections::BTreeMap;

/// `36 B` (`<= 128 B`) static push-constant block for `gpu_vulkan/backbone/sample_logits_*.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SampleLogitsPushConstants {
    pub vocab_size: u32,
    pub raw_row_stride_u32: u32,
    /// `0` on Decode/Draft/Verify; `last_row_idx * raw_row_stride_u32` on multi-token Prefill.
    pub raw_base_word_off: u32,
    pub q30_row_stride_u32: u32,
    pub q30_base_word_off: u32,
    pub sampling_ctrl_word_off: u32,
    pub out_token_word_off: u32,
    pub draft_step: u32,
    /// `0` = read `spec_buf[SPEC_OFF_KV_LEN] + 1` on GPU; `> 0` = explicit `(target_seq_pos + 1)`.
    pub target_seq_pos_plus_one: u32,
}
const _: () = assert!(core::mem::size_of::<SampleLogitsPushConstants>() == 36);

/// `32 B` (`<= 128 B`) static push-constant block for
/// `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StochasticVerifyPushConstants {
    pub vocab_size: u32,
    pub row_stride_u32: u32,
    /// `0` for direct `N = 1` / prefill commit; `3`/`7`/`15`/`31` for coupled burst (`0xFFFFFFFF` -> `active_draft_k`).
    pub burst_draft_k: u32,
    pub max_ring_tokens: u32,
    pub sampling_ctrl_word_off: u32,
    pub threshold_cfg_packed: u32,
    /// `0` on standard/MoE decoders; non-zero on `qwen4_exp` GDN conv ping-pong parity.
    pub gdn_conv_parity_word_off: u32,
    pub reserved_zero: u32,
}
const _: () = assert!(core::mem::size_of::<StochasticVerifyPushConstants>() == 32);

/// `32 B` (`<= 128 B`) static push-constant block for
/// `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback_tree.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct StochasticTreeVerifyPushConstants {
    pub vocab_size: u32,
    pub child_count: u32,
    pub max_ring_tokens: u32,
    pub sampling_ctrl_word_off: u32,
    pub gdn_conv_parity_word_off: u32,
    pub target_row_word_off: u32,
    pub tree_children_word_off: u32,
    pub reserved_zero: u32,
}
const _: () = assert!(core::mem::size_of::<StochasticTreeVerifyPushConstants>() == 32);

/// `32 B` (`<= 128 B`) static push-constant block shared by
/// `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_{,bitnest1r_}pass2_topk_lb.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct FunnelTopkPushConstants {
    pub vocab_rows: u32,
    pub num_tokens: u32,
    pub out_row_stride_u32: u32,
    pub survivor_slot_stride_u32: u32,
    pub funnel_norms_word_off: u32,
    pub sampling_ctrl_word_off: u32,
    pub reserved_pad0: u32,
    pub reserved_pad1: u32,
}
const _: () = assert!(core::mem::size_of::<FunnelTopkPushConstants>() == 32);

/// Input logit element encoding consumed by `sample_logits_*.comp`.
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerInputDtype {
    Fp32 = 0,
    PackedBf16 = 1,
    PackedFp16 = 2,
}

/// Output mode of `sample_logits_*.comp` (each maps to single-purpose `.comp` wrappers with `0` unused bindings).
#[repr(u32)]
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum SamplerEmitMode {
    DirectDraw = 0,
    DraftDrawAndQ30 = 1,
    VerifyQ30 = 2,
}

/// Select the canonical single-purpose `gpu_vulkan/backbone/sample_logits_*.comp` stem.
#[inline]
pub const fn select_sampler_shader_stem(
    input_dtype: SamplerInputDtype,
    has_fiber_perm: bool,
    emit_mode: SamplerEmitMode,
) -> Result<&'static str, &'static str> {
    match (input_dtype, has_fiber_perm, emit_mode) {
        (SamplerInputDtype::Fp32, false, SamplerEmitMode::VerifyQ30) => {
            Ok("sample_logits_f32_verify_q30")
        }
        (SamplerInputDtype::Fp32, true, SamplerEmitMode::VerifyQ30) => {
            Ok("sample_logits_f32_permuted_verify_q30")
        }
        (SamplerInputDtype::Fp32, false, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_f32_draft")
        }
        (SamplerInputDtype::Fp32, true, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_f32_permuted_draft")
        }
        (SamplerInputDtype::PackedBf16, false, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_bf16_draft")
        }
        (SamplerInputDtype::PackedBf16, true, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_bf16_permuted_draft")
        }
        (SamplerInputDtype::PackedFp16, false, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_fp16_draft")
        }
        (SamplerInputDtype::PackedFp16, true, SamplerEmitMode::DraftDrawAndQ30) => {
            Ok("sample_logits_fp16_permuted_draft")
        }
        (SamplerInputDtype::Fp32, false, SamplerEmitMode::DirectDraw) => Ok("sample_logits_f32"),
        (SamplerInputDtype::Fp32, true, SamplerEmitMode::DirectDraw) => {
            Ok("sample_logits_f32_permuted")
        }
        (SamplerInputDtype::PackedBf16, false, SamplerEmitMode::DirectDraw) => {
            Ok("sample_logits_bf16")
        }
        (SamplerInputDtype::PackedBf16, true, SamplerEmitMode::DirectDraw) => {
            Ok("sample_logits_bf16_permuted")
        }
        (SamplerInputDtype::PackedFp16, false, SamplerEmitMode::DirectDraw) => {
            Ok("sample_logits_fp16")
        }
        (SamplerInputDtype::PackedFp16, true, SamplerEmitMode::DirectDraw) => {
            Ok("sample_logits_fp16_permuted")
        }
        _ => Err("VerifyQ30 consumes exact FP32 lm_head logits only"),
    }
}

/// Compute the subgroup-aligned workgroup width (`<= 256` Full / `<= 128` Core13, exact multiple
/// of `target_subgroup_size`, `<= 32` subgroups/WG) for stochastic sampler & verify pipelines.
#[inline]
pub fn compute_sampler_workgroup_size(ctx: &NextGenVulkanContext) -> u32 {
    let profile_cap = match ctx.profile.storage_profile {
        VulkanStorageProfile::Full => 256u32,
        VulkanStorageProfile::Core13 => 128u32,
    };
    align_workgroup_local_size_x(
        ctx.profile.default_local_size_x.min(profile_cap),
        ctx.profile.target_subgroup_size,
        ctx.caps.max_compute_work_group_invocations,
        ctx.caps.max_compute_work_group_size[0],
    )
}

/// Compute `grid_x` for `funnel_{,bitnest1r_}pass2_topk_lb.comp` (`4 * aligned_local_x` rows/WG).
#[inline]
pub const fn funnel_topk_grid_x(vocab_rows: u32, aligned_local_x: u32) -> u32 {
    let rows_per_wg = aligned_local_x.saturating_mul(4);
    if vocab_rows == 0 || rows_per_wg == 0 {
        0
    } else {
        vocab_rows.div_ceil(rows_per_wg)
    }
}

/// Lazily-allocated GPU scratch buffers for stochastic sampling (`0` VRAM on pure-greedy models).
pub struct StochasticSamplingScratch {
    pub vocab_size: u32,
    pub max_draft_k: u32,
    /// Optional `[vocab_size]` u32 committed occurrence counts, allocated lazily ONLY when a
    /// request sets `frequency_penalty != 0.0` (`SCTRL_FLAG_HAS_FREQ_PENALTY`).
    pub recent_counts_buf: Option<VulkanDeviceBuffer>,
    /// Optional `[vocab_size]` f32 logit-bias words, allocated lazily ONLY when `logit_bias` is used.
    pub logit_bias_buf: Option<VulkanDeviceBuffer>,
    /// Sparse list of `orig_token_id` slots written by the previous request's `logit_bias`.
    pub dirty_logit_bias_tokens: Vec<u32>,
    /// `[max_draft_k.max(1), vocab_size]` normalized Q30 draft distributions `q_draft`.
    pub draft_probs_q30_buf: VulkanDeviceBuffer,
    /// `[max_draft_k + 1, vocab_size]` normalized Q30 target distributions `p_target`.
    pub target_probs_q30_buf: VulkanDeviceBuffer,
    /// Optional `[vocab_size]` u32 inverse permutation `inv_fiber_perm[orig_token_id] = row_idx`.
    pub inv_fiber_perm_buf: Option<VulkanDeviceBuffer>,
    /// Host copy of `inv_fiber_perm` for `O(|prompt|)` `seen_row_bitmap` seeding (`0` D2H).
    pub inv_fiber_perm_host: Option<Vec<u32>>,
    /// Persistent host-visible staging buffer for single-copy `SamplingControlBlock` + bitmaps upload.
    pub control_and_bitmap_stage: VulkanDeviceBuffer,
}

impl StochasticSamplingScratch {
    /// Allocate persistent stochastic sampling buffers on first non-greedy request.
    pub fn allocate(
        ctx: &NextGenVulkanContext,
        vocab_size: u32,
        max_draft_k: u32,
        lm_head_fiber_perm_host: Option<&[u32]>,
    ) -> Result<Self, String> {
        let vocab_usize = vocab_size as usize;
        let draft_rows = max_draft_k.max(1) as usize;
        let verify_rows = (max_draft_k as usize).saturating_add(1).max(1);
        let draft_bytes = draft_rows
            .saturating_mul(vocab_usize)
            .saturating_mul(4)
            .max(256);
        let target_bytes = verify_rows
            .saturating_mul(vocab_usize)
            .saturating_mul(4)
            .max(256);
        let draft_probs_q30_buf = ctx.allocator.alloc_device_buffer(draft_bytes)?;
        let target_probs_q30_buf = ctx.allocator.alloc_device_buffer(target_bytes)?;

        let (inv_fiber_perm_buf, inv_fiber_perm_host) = if let Some(perm) = lm_head_fiber_perm_host
        {
            if perm.len() != vocab_usize {
                return Err(format!(
                    "StochasticSamplingScratch::allocate: fiber_perm len {} != vocab_size {}",
                    perm.len(),
                    vocab_size
                ));
            }
            let mut inv = vec![0u32; vocab_usize];
            for (row_idx, &orig_tok) in perm.iter().enumerate() {
                if (orig_tok as usize) < vocab_usize {
                    inv[orig_tok as usize] = row_idx as u32;
                }
            }
            let dev = ctx.alloc_and_upload_device(bytemuck::cast_slice(&inv))?;
            (Some(dev), Some(inv))
        } else {
            (None, None)
        };

        let bitmap_words = vocab_usize.div_ceil(32).max(1);
        let bitmap_bytes_aligned = (bitmap_words * 4 + 255) & !255;
        let stage_bytes = (256 + 2 * bitmap_bytes_aligned).max(4096);
        let control_and_bitmap_stage = ctx.allocator.alloc_host_visible_buffer(stage_bytes)?;

        Ok(Self {
            vocab_size,
            max_draft_k,
            recent_counts_buf: None,
            logit_bias_buf: None,
            dirty_logit_bias_tokens: Vec::new(),
            draft_probs_q30_buf,
            target_probs_q30_buf,
            inv_fiber_perm_buf,
            inv_fiber_perm_host,
            control_and_bitmap_stage,
        })
    }

    /// Return `recent_counts_buf` binding if allocated, else `None` (launchers bind `dummy_binding()`).
    #[inline]
    pub fn recent_counts_binding(&self) -> Option<BufferBinding> {
        self.recent_counts_buf.as_ref().map(BufferBinding::whole)
    }

    /// Return `logit_bias_buf` binding if allocated, else `None` (launchers bind `dummy_binding()`).
    #[inline]
    pub fn logit_bias_binding(&self) -> Option<BufferBinding> {
        self.logit_bias_buf.as_ref().map(BufferBinding::whole)
    }

    /// Return `inv_fiber_perm_buf` binding if allocated, else `None` (launchers bind `dummy_binding()`).
    #[inline]
    pub fn inv_fiber_perm_binding(&self) -> Option<BufferBinding> {
        self.inv_fiber_perm_buf.as_ref().map(BufferBinding::whole)
    }
}

/// Cached stochastic decode command graphs reusing canonical [`CachedDecodeGraphs`] (`DirectOnly`
/// on `Tier B/C` / `Passthrough`, `FullBank` on `Tier A`) while tracking lazy optional buffer
/// bindings so `None -> Some` promotions trigger a single one-time graph rebuild (`0` OOB reads).
pub struct CachedStochasticDecodeGraphs {
    pub graphs: CachedDecodeGraphs,
    pub bound_recent_counts: bool,
    pub bound_logit_bias: bool,
}

impl CachedStochasticDecodeGraphs {
    /// Returns `true` iff every currently-allocated optional buffer in `scratch` is bound in `graphs`.
    #[inline]
    pub fn matches_scratch(&self, scratch: &StochasticSamplingScratch) -> bool {
        self.bound_recent_counts == scratch.recent_counts_buf.is_some()
            && self.bound_logit_bias == scratch.logit_bias_buf.is_some()
    }
}

/// Upload the `128 B` `SamplingControlBlock` and seed `seen_token_bitmap`, optional
/// `seen_row_bitmap`, optional `recent_counts_buf` (only when `sampling.has_frequency_penalty()`),
/// and sparse `logit_bias_buf` from **`100%` of `full_prompt_ids`** (`0..prompt_len`, fixing
/// multi-turn KV disk-cache prefix truncation) in a single command submission.
#[allow(clippy::too_many_arguments)]
pub fn initialize_stochastic_request_on_gpu(
    ctx: &NextGenVulkanContext,
    scratch: &mut StochasticSamplingScratch,
    spec_bufs: &SpecControlBuffers,
    full_prompt_ids: &[u32],
    sampling: &SamplingParams,
    logit_bias: Option<&[(u32, f32)]>,
    vocab_size: u32,
    request_max_new_tokens: u32,
    eos_token_ids: &[u32],
    ignore_eos: bool,
) -> Result<(), String> {
    if vocab_size != scratch.vocab_size {
        return Err(format!(
            "initialize_stochastic_request_on_gpu: vocab_size {} != scratch.vocab_size {}",
            vocab_size, scratch.vocab_size
        ));
    }
    let has_logit_bias = logit_bias.is_some_and(|entries| !entries.is_empty());
    let ctrl_words = sampling.to_control_block_words(
        vocab_size,
        request_max_new_tokens,
        eos_token_ids,
        ignore_eos,
        has_logit_bias,
        spec_bufs.seen_token_bitmap_word_off,
        spec_bufs.seen_row_bitmap_word_off,
    );

    let bitmap_words = (vocab_size as usize).div_ceil(32).max(1);
    let bitmap_bytes = bitmap_words * 4;
    let seen_tok_rel_byte_off = ((spec_bufs
        .seen_token_bitmap_word_off
        .checked_sub(spec_bufs.sampling_ctrl_word_off)
        .ok_or_else(|| "invalid SpecControlBuffers seen_token_bitmap_word_off".to_string())?)
        as usize)
        * 4;
    let has_separate_row_bitmap =
        spec_bufs.seen_row_bitmap_word_off != spec_bufs.seen_token_bitmap_word_off;
    let seen_row_rel_byte_off = ((spec_bufs
        .seen_row_bitmap_word_off
        .checked_sub(spec_bufs.sampling_ctrl_word_off)
        .ok_or_else(|| "invalid SpecControlBuffers seen_row_bitmap_word_off".to_string())?)
        as usize)
        * 4;
    let total_stage_bytes = if has_separate_row_bitmap {
        seen_row_rel_byte_off + bitmap_bytes
    } else {
        seen_tok_rel_byte_off + bitmap_bytes
    };
    let sampling_ctrl_byte_off = (spec_bufs.sampling_ctrl_word_off as u64) * 4;
    if total_stage_bytes > scratch.control_and_bitmap_stage.byte_len
        || sampling_ctrl_byte_off + (total_stage_bytes as u64) > spec_bufs.device_buf.byte_len as u64
    {
        return Err(format!(
            "SpecControlBuffers tail too small for stochastic sampling (need {} B at offset {}, device_buf={} B)",
            total_stage_bytes, sampling_ctrl_byte_off, spec_bufs.device_buf.byte_len
        ));
    }

    // Build contiguous `[128 B SamplingControlBlock | pad | seen_token_bitmap | optional seen_row_bitmap]`.
    let mut stage_host = vec![0u8; total_stage_bytes];
    stage_host[..128].copy_from_slice(bytemuck::cast_slice(&ctrl_words));
    {
        let seen_tok_words: &mut [u32] = bytemuck::cast_slice_mut(
            &mut stage_host[seen_tok_rel_byte_off..seen_tok_rel_byte_off + bitmap_bytes],
        );
        for &tok in full_prompt_ids {
            if tok < vocab_size {
                seen_tok_words[(tok >> 5) as usize] |= 1u32 << (tok & 31);
            }
        }
    }
    if has_separate_row_bitmap {
        if let Some(ref inv_perm) = scratch.inv_fiber_perm_host {
            let seen_row_words: &mut [u32] = bytemuck::cast_slice_mut(
                &mut stage_host[seen_row_rel_byte_off..seen_row_rel_byte_off + bitmap_bytes],
            );
            for &tok in full_prompt_ids {
                if let Some(&row_idx) = inv_perm.get(tok as usize) {
                    if row_idx < vocab_size {
                        seen_row_words[(row_idx >> 5) as usize] |= 1u32 << (row_idx & 31);
                    }
                }
            }
        }
    }
    scratch
        .control_and_bitmap_stage
        .write_host_bytes(&stage_host)?;

    // Keep any temporary dense frequency-count staging buffer alive until submit_and_wait completes.
    let mut dense_counts_stage_opt: Option<VulkanDeviceBuffer> = None;

    let mut rec = ctx.begin_recording(true)?;
    rec.copy_buffer(
        scratch.control_and_bitmap_stage.raw_buffer(),
        spec_bufs.device_buf.raw_buffer(),
        0,
        sampling_ctrl_byte_off,
        total_stage_bytes as u64,
    );

    // Lazily allocate and seed `recent_counts_buf` strictly when `frequency_penalty != 0.0`.
    if sampling.has_frequency_penalty() {
        let counts_bytes = ((vocab_size as usize).saturating_mul(4)).max(256);
        if scratch.recent_counts_buf.is_none() {
            scratch.recent_counts_buf = Some(ctx.allocator.alloc_device_buffer(counts_bytes)?);
        }
        let counts_buf = scratch.recent_counts_buf.as_ref().unwrap();
        let mut unique_counts: BTreeMap<u32, u32> = BTreeMap::new();
        for &tok in full_prompt_ids {
            if tok < vocab_size {
                let entry = unique_counts.entry(tok).or_insert(0);
                *entry = entry.saturating_add(1);
            }
        }
        if unique_counts.len() <= 64 {
            rec.fill_buffer_u32(counts_buf.raw_buffer(), 0, counts_bytes as u64, 0u32);
            if !unique_counts.is_empty() {
                rec.transfer_barrier();
                for (tok, cnt) in unique_counts {
                    rec.fill_buffer_u32(counts_buf.raw_buffer(), (tok as u64) * 4, 4, cnt);
                }
            }
        } else {
            let mut dense_counts = vec![0u32; vocab_size as usize];
            for (tok, cnt) in unique_counts {
                dense_counts[tok as usize] = cnt;
            }
            let mut stage = ctx
                .allocator
                .alloc_host_visible_buffer((vocab_size as usize) * 4)?;
            stage.write_host_bytes(bytemuck::cast_slice(&dense_counts))?;
            rec.copy_buffer(
                stage.raw_buffer(),
                counts_buf.raw_buffer(),
                0,
                0,
                (vocab_size as u64) * 4,
            );
            dense_counts_stage_opt = Some(stage);
        }
    }

    // Lazily allocate / clear previous dirty slots / scatter sparse `logit_bias` entries.
    if has_logit_bias || !scratch.dirty_logit_bias_tokens.is_empty() {
        let mut need_bias_barrier = false;
        if has_logit_bias && scratch.logit_bias_buf.is_none() {
            let bias_bytes = ((vocab_size as usize).saturating_mul(4)).max(256);
            let bias_buf = ctx.allocator.alloc_device_buffer(bias_bytes)?;
            rec.fill_buffer_u32(bias_buf.raw_buffer(), 0, bias_bytes as u64, 0u32);
            scratch.logit_bias_buf = Some(bias_buf);
            need_bias_barrier = true;
        }
        if let Some(ref bias_buf) = scratch.logit_bias_buf {
            if !scratch.dirty_logit_bias_tokens.is_empty() {
                for dirty_tok in scratch.dirty_logit_bias_tokens.drain(..) {
                    if dirty_tok < vocab_size {
                        rec.fill_buffer_u32(
                            bias_buf.raw_buffer(),
                            (dirty_tok as u64) * 4,
                            4,
                            0u32,
                        );
                    }
                }
                if has_logit_bias {
                    need_bias_barrier = true;
                }
            }
            if need_bias_barrier {
                rec.transfer_barrier();
            }
            if let Some(entries) = logit_bias {
                let mut unique_bias: BTreeMap<u32, u32> = BTreeMap::new();
                for &(tok, bias_val) in entries {
                    if tok < vocab_size {
                        unique_bias.insert(tok, canonicalize_f32_zero_bits(bias_val.to_bits()));
                    }
                }
                for (tok, bits) in unique_bias {
                    rec.fill_buffer_u32(bias_buf.raw_buffer(), (tok as u64) * 4, 4, bits);
                    scratch.dirty_logit_bias_tokens.push(tok);
                }
            }
        }
    }

    rec.transfer_to_compute_barrier();
    let cmd = rec.finish()?;
    ctx.submit_and_wait(&cmd)?;
    drop(dense_counts_stage_opt);
    Ok(())
}

/// Patch word `12` (`SCTRL_OFF_REQUEST_MAX_TOKENS`) of `SamplingControlBlock` in place via a
/// zero-allocation `4 B` `vkCmdFillBuffer` (e.g. updating from prefill `max_new_tokens.max(1)`
/// to the remaining decode target before entering the graphed decode loop).
pub fn patch_request_max_new_tokens_on_gpu(
    ctx: &NextGenVulkanContext,
    spec_bufs: &SpecControlBuffers,
    request_max_new_tokens: u32,
) -> Result<(), String> {
    let byte_off = ((spec_bufs.sampling_ctrl_word_off + 12) as u64) * 4;
    let mut rec = ctx.begin_recording(true)?;
    rec.fill_buffer_u32(
        spec_bufs.device_buf.raw_buffer(),
        byte_off,
        4,
        request_max_new_tokens,
    );
    rec.transfer_to_compute_barrier();
    let cmd = rec.finish()?;
    ctx.submit_and_wait(&cmd)
}

/// Record one of the `14` single-purpose `gpu_vulkan/backbone/sample_logits_*.comp` entrypoints
/// (`5..7` packed SSBO bindings, `0` unused bindings, `36 B` `SampleLogitsPushConstants`).
#[allow(clippy::too_many_arguments)]
pub fn record_sample_logits(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    input_dtype: SamplerInputDtype,
    fiber_perm_buf: Option<BufferBinding>,
    emit_mode: SamplerEmitMode,
    raw_logits: BufferBinding,
    logit_bias_buf: Option<BufferBinding>,
    recent_counts_buf: Option<BufferBinding>,
    work_q30_buf: BufferBinding,
    spec_control_buf: BufferBinding,
    out_tokens_or_pos_buf: Option<BufferBinding>,
    push: &SampleLogitsPushConstants,
    n_tokens: u32,
) -> Result<(), String> {
    if n_tokens == 0 {
        return Ok(());
    }
    let stem = select_sampler_shader_stem(input_dtype, fiber_perm_buf.is_some(), emit_mode)?;
    let mut bindings = Vec::with_capacity(7);
    bindings.push(raw_logits);
    if let Some(perm) = fiber_perm_buf {
        bindings.push(perm);
    }
    bindings.push(logit_bias_buf.unwrap_or_else(|| ctx.dummy_binding()));
    bindings.push(recent_counts_buf.unwrap_or_else(|| ctx.dummy_binding()));
    bindings.push(work_q30_buf);
    bindings.push(spec_control_buf);
    if emit_mode != SamplerEmitMode::VerifyQ30 {
        let out_buf = out_tokens_or_pos_buf.ok_or_else(|| {
            "record_sample_logits: DirectDraw/DraftDrawAndQ30 requires out_tokens_or_pos_buf"
                .to_string()
        })?;
        bindings.push(out_buf);
    }
    let pipe = ctx.load_backbone_pipeline_wg(
        stem,
        bindings.len() as u32,
        core::mem::size_of::<SampleLogitsPushConstants>() as u32,
        Some(compute_sampler_workgroup_size(ctx)),
    )?;
    recorder.dispatch_raw_pc(&pipe, &bindings, bytemuck::bytes_of(push), n_tokens, 1, 1)?;
    recorder.compute_barrier();
    Ok(())
}

/// Record workgroup-parallel pure-integer `spec_verify_reject_and_kv_rollback.comp` (`5` SSBOs,
/// `32 B` `StochasticVerifyPushConstants`) + `160 B` `SpecControlState` `host_shadow` copy into slot `0`.
#[allow(clippy::too_many_arguments)]
pub fn record_spec_verify_reject_and_kv_rollback(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    target_probs_q30: BufferBinding,
    draft_probs_q30: Option<BufferBinding>,
    recent_counts_buf: Option<BufferBinding>,
    inv_fiber_perm_buf: Option<BufferBinding>,
    spec_bufs: &SpecControlBuffers,
    push: &StochasticVerifyPushConstants,
) -> Result<(), String> {
    record_spec_verify_reject_and_kv_rollback_to_slot(
        ctx,
        recorder,
        target_probs_q30,
        draft_probs_q30,
        recent_counts_buf,
        inv_fiber_perm_buf,
        spec_bufs,
        push,
        0,
    )
}

/// Same as [`record_spec_verify_reject_and_kv_rollback`], copying the resulting `160 B`
/// `SpecControlState` into ping-pong `host_shadow` slot `shadow_slot & 1` for race-free
/// 2-deep async `N = 1` timeline pipelining.
#[allow(clippy::too_many_arguments)]
pub fn record_spec_verify_reject_and_kv_rollback_to_slot(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    target_probs_q30: BufferBinding,
    draft_probs_q30: Option<BufferBinding>,
    recent_counts_buf: Option<BufferBinding>,
    inv_fiber_perm_buf: Option<BufferBinding>,
    spec_bufs: &SpecControlBuffers,
    push: &StochasticVerifyPushConstants,
    shadow_slot: usize,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "spec_verify_reject_and_kv_rollback",
        5,
        core::mem::size_of::<StochasticVerifyPushConstants>() as u32,
        Some(compute_sampler_workgroup_size(ctx)),
    )?;
    let bindings = [
        target_probs_q30,
        draft_probs_q30.unwrap_or_else(|| ctx.dummy_binding()),
        recent_counts_buf.unwrap_or_else(|| ctx.dummy_binding()),
        inv_fiber_perm_buf.unwrap_or_else(|| ctx.dummy_binding()),
        BufferBinding::whole(&spec_bufs.device_buf),
    ];
    recorder.dispatch_raw_pc(&pipe, &bindings, bytemuck::bytes_of(push), 1, 1, 1)?;
    spec_bufs.record_copy_state_to_host_shadow_slot(recorder, shadow_slot);
    Ok(())
}

/// Record single-purpose workgroup-parallel pure-integer `spec_verify_reject_and_kv_rollback_tree.comp`
/// (`5` SSBOs, `32 B` `StochasticTreeVerifyPushConstants`) + `160 B` `SpecControlState` `host_shadow` copy.
#[allow(clippy::too_many_arguments)]
pub fn record_spec_verify_reject_and_kv_rollback_tree(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    target_probs_q30: BufferBinding,
    tree_children_buf: BufferBinding,
    recent_counts_buf: Option<BufferBinding>,
    inv_fiber_perm_buf: Option<BufferBinding>,
    spec_bufs: &SpecControlBuffers,
    push: &StochasticTreeVerifyPushConstants,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "spec_verify_reject_and_kv_rollback_tree",
        5,
        core::mem::size_of::<StochasticTreeVerifyPushConstants>() as u32,
        Some(compute_sampler_workgroup_size(ctx)),
    )?;
    let bindings = [
        target_probs_q30,
        tree_children_buf,
        recent_counts_buf.unwrap_or_else(|| ctx.dummy_binding()),
        inv_fiber_perm_buf.unwrap_or_else(|| ctx.dummy_binding()),
        BufferBinding::whole(&spec_bufs.device_buf),
    ];
    recorder.dispatch_raw_pc(&pipe, &bindings, bytemuck::bytes_of(push), 1, 1, 1)?;
    spec_bufs.record_copy_state_to_host_shadow_slot(recorder, 0);
    Ok(())
}

/// Record unseen-witness pure-integer `funnel_pass2_topk_lb.comp` (`Layout D`, `5` SSBOs, `32 B`
/// `FunnelTopkPushConstants`) reading `SamplingControlBlock` + `seen_row_bitmap` directly from `spec_buf`.
#[allow(clippy::too_many_arguments)]
pub fn record_funnel_pass2_topk_lb(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    draft_logits: BufferBinding,
    weight_buf1: BufferBinding,
    act_norms: BufferBinding,
    survivor_buf: BufferBinding,
    spec_control_buf: BufferBinding,
    push: &FunnelTopkPushConstants,
) -> Result<(), String> {
    if push.num_tokens == 0 || push.vocab_rows == 0 {
        return Ok(());
    }
    let aligned_wg = align_workgroup_local_size_x(
        128,
        ctx.base_spec.subgroup_size,
        ctx.caps.max_compute_work_group_invocations,
        ctx.caps.max_compute_work_group_size[0],
    );
    let pipe = ctx.load_pipeline(
        "funnel_pass2_topk_lb",
        NextGenLayoutKind::LayoutD,
        Some(aligned_wg),
    )?;
    let grid_x = funnel_topk_grid_x(push.vocab_rows, aligned_wg);
    let bindings = [
        draft_logits,
        weight_buf1,
        act_norms,
        survivor_buf,
        spec_control_buf,
    ];
    recorder.dispatch_raw_pc(
        &pipe,
        &bindings,
        bytemuck::bytes_of(push),
        grid_x,
        push.num_tokens,
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}

/// Record unseen-witness pure-integer `funnel_bitnest1r_pass2_topk_lb.comp` (`Layout B`, `6` SSBOs,
/// `32 B` `FunnelTopkPushConstants`) for `BitNest-1R` `FlashProve` `lm_head`.
#[allow(clippy::too_many_arguments)]
pub fn record_funnel_bitnest1r_pass2_topk_lb(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    draft_logits: BufferBinding,
    row_residual_norm_ceil_buf: BufferBinding,
    act_norms: BufferBinding,
    survivor_buf: BufferBinding,
    row_max_anchor_exp_buf: BufferBinding,
    spec_control_buf: BufferBinding,
    push: &FunnelTopkPushConstants,
) -> Result<(), String> {
    if push.num_tokens == 0 || push.vocab_rows == 0 {
        return Ok(());
    }
    let aligned_wg = align_workgroup_local_size_x(
        128,
        ctx.base_spec.subgroup_size,
        ctx.caps.max_compute_work_group_invocations,
        ctx.caps.max_compute_work_group_size[0],
    );
    let pipe = ctx.load_pipeline(
        "funnel_bitnest1r_pass2_topk_lb",
        NextGenLayoutKind::LayoutB,
        Some(aligned_wg),
    )?;
    let grid_x = funnel_topk_grid_x(push.vocab_rows, aligned_wg);
    let bindings = [
        draft_logits,
        row_residual_norm_ceil_buf,
        act_norms,
        survivor_buf,
        row_max_anchor_exp_buf,
        spec_control_buf,
    ];
    recorder.dispatch_raw_pc(
        &pipe,
        &bindings,
        bytemuck::bytes_of(push),
        grid_x,
        push.num_tokens,
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::prng::{
        encode_universal_rng_counter, universal_rng_uniform_q30, SAMPLING_RNG_STREAM_TOKEN_PICK,
    };
    use crate::common::sampling_config::{
        f32_prob_bits_to_q30_rne, fp32_to_ordered_u32, ordered_u32_to_fp32_bits, SAMPLING_Q30_ONE,
    };

    /// Pure-integer simulator of the GPU `16`-bit limb-split `subgroupAdd` (`wg_reduce_sum_u64`),
    /// `O(1)` `R60` reciprocal normalization + argmax-leader remainder absorption, and `lid`-ordered
    /// winning-tile CDF draw across arbitrary `(subgroup_size, workgroup_size)` pairs (`Gate G2`).
    fn simulate_gpu_sampler_q30_and_draw(
        weights_q30: &[u32],
        argmax_tok: u32,
        u_pick: u32,
        subgroup_size: usize,
        workgroup_size: usize,
    ) -> (Vec<u32>, u32) {
        assert_eq!(workgroup_size % subgroup_size, 0);
        let num_subgroups = workgroup_size / subgroup_size;
        assert!(num_subgroups <= 32);
        let vocab = weights_q30.len();

        // Step A: Per-lane partial sums & leader min.
        let mut lane_sums = vec![0u64; workgroup_size];
        let mut lane_leaders = vec![u32::MAX; workgroup_size];
        for lid in 0..workgroup_size {
            let mut sum = 0u64;
            let mut leader = u32::MAX;
            let mut tok = lid;
            while tok < vocab {
                let w = weights_q30[tok];
                sum += w as u64;
                if w == SAMPLING_Q30_ONE && (tok as u32) < leader {
                    leader = tok as u32;
                }
                tok += workgroup_size;
            }
            lane_sums[lid] = sum;
            lane_leaders[lid] = leader;
        }

        // Step B: 16-bit limb-split `subgroupAdd` (strictly u32-bounded for SG <= 128).
        let mut total = 0u64;
        let mut q30_leader = argmax_tok;
        for sg_idx in 0..num_subgroups {
            let mut sg_lo16 = 0u32;
            let mut sg_hi16 = 0u32;
            let mut sg_up32 = 0u32;
            let mut sg_lead = u32::MAX;
            for lane in 0..subgroup_size {
                let lid = sg_idx * subgroup_size + lane;
                let lo = lane_sums[lid] as u32;
                let hi = (lane_sums[lid] >> 32) as u32;
                sg_lo16 = sg_lo16.checked_add(lo & 0xFFFF).expect("lo16 u32 overflow");
                sg_hi16 = sg_hi16.checked_add(lo >> 16).expect("hi16 u32 overflow");
                sg_up32 = sg_up32.checked_add(hi).expect("up32 u32 overflow");
                sg_lead = sg_lead.min(lane_leaders[lid]);
            }
            let term = (sg_lo16 as u64)
                + (((sg_up32 + (sg_hi16 >> 16)) as u64) << 32)
                + ((sg_hi16.wrapping_shl(16)) as u64);
            total += term;
            q30_leader = q30_leader.min(sg_lead);
        }

        // Step C: Row-uniform R60 reciprocal (`floor(2^60 / total)`).
        let recip_q60: u32 = if total == SAMPLING_Q30_ONE as u64 {
            SAMPLING_Q30_ONE
        } else if (total >> 32) < (1u64 << 28) {
            let mut r60 = 0u32;
            let mut rem = SAMPLING_Q30_ONE as u64;
            for bit in (0..30).rev() {
                rem <<= 1;
                if rem >= total {
                    rem -= total;
                    r60 |= 1u32 << bit;
                }
            }
            r60
        } else {
            0u32
        };

        // Step D: O(1) per-element normalization + argmax leader remainder absorption.
        let mut probs = vec![0u32; vocab];
        let mut total_floor = 0u32;
        for tok in 0..vocab {
            let w = weights_q30[tok];
            let p = if w == 0 {
                0
            } else if total == SAMPLING_Q30_ONE as u64 {
                w
            } else {
                let prod = (w as u64) * (recip_q60 as u64);
                let q0 = (prod >> 30) as u32;
                let check = total * ((q0 + 1) as u64);
                q0 + u32::from(((w as u64) << 30) >= check)
            };
            probs[tok] = p;
            total_floor += p;
        }
        probs[q30_leader as usize] += SAMPLING_Q30_ONE - total_floor;

        // Step E: Coalesced `lid`-ordered winning-tile CDF draw.
        let mut running_cum = 0u32;
        let mut winner = q30_leader;
        let mut tile_base = 0usize;
        while tile_base < vocab {
            let mut tile_sum = 0u32;
            for idx in 0..workgroup_size {
                if tile_base + idx < vocab {
                    tile_sum += probs[tile_base + idx];
                }
            }
            let prev_cum = running_cum;
            running_cum += tile_sum;
            if running_cum > u_pick {
                let mut run = prev_cum;
                for idx in 0..workgroup_size {
                    if tile_base + idx < vocab {
                        let w_i = probs[tile_base + idx];
                        if w_i > 0 {
                            winner = (tile_base + idx) as u32;
                            run += w_i;
                            if run > u_pick {
                                break;
                            }
                        }
                    }
                }
                break;
            }
            tile_base += workgroup_size;
        }
        (probs, winner)
    }

    #[test]
    fn test_push_constant_sizes_shader_stems_and_grids() {
        assert_eq!(core::mem::size_of::<SampleLogitsPushConstants>(), 36);
        assert_eq!(core::mem::size_of::<StochasticVerifyPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<StochasticTreeVerifyPushConstants>(), 32);
        assert_eq!(core::mem::size_of::<FunnelTopkPushConstants>(), 32);

        assert_eq!(
            select_sampler_shader_stem(SamplerInputDtype::Fp32, false, SamplerEmitMode::VerifyQ30),
            Ok("sample_logits_f32_verify_q30")
        );
        assert_eq!(
            select_sampler_shader_stem(SamplerInputDtype::Fp32, true, SamplerEmitMode::VerifyQ30),
            Ok("sample_logits_f32_permuted_verify_q30")
        );
        assert!(select_sampler_shader_stem(
            SamplerInputDtype::PackedBf16,
            false,
            SamplerEmitMode::VerifyQ30
        )
        .is_err());
        assert!(select_sampler_shader_stem(
            SamplerInputDtype::PackedFp16,
            true,
            SamplerEmitMode::VerifyQ30
        )
        .is_err());
        assert_eq!(
            select_sampler_shader_stem(
                SamplerInputDtype::PackedBf16,
                true,
                SamplerEmitMode::DraftDrawAndQ30
            ),
            Ok("sample_logits_bf16_permuted_draft")
        );
        assert_eq!(
            select_sampler_shader_stem(
                SamplerInputDtype::PackedFp16,
                false,
                SamplerEmitMode::DirectDraw
            ),
            Ok("sample_logits_fp16")
        );
        assert_eq!(funnel_topk_grid_x(248_320, 128), 485);
        assert_eq!(funnel_topk_grid_x(513, 128), 2);
        assert_eq!(funnel_topk_grid_x(0, 128), 0);
    }

    #[test]
    fn test_gate_g2_all_14_sg_wg_pairs_exact_invariance_and_edge_cases() {
        // Build a pathological 2,560-token distribution with a 2,048-way BF16 tie + single leader.
        let mut weights = vec![0u32; 2560];
        weights[17] = SAMPLING_Q30_ONE;
        for w in &mut weights[100..2148] {
            *w = 1 << 22;
        }
        weights[2559] = 1;

        let u_pick = universal_rng_uniform_q30(
            0x1234_5678_9ABC_DEF0,
            42,
            0,
            0,
            SAMPLING_RNG_STREAM_TOKEN_PICK,
        );
        // Single-lane serial reference (WG=1, SG=1 equivalent via exact u128 floor).
        let exact_total: u64 = weights.iter().map(|&w| w as u64).sum();
        let mut ref_probs: Vec<u32> = weights
            .iter()
            .map(|&w| (((w as u128) << 30) / (exact_total as u128)) as u32)
            .collect();
        let ref_floor_sum: u32 = ref_probs.iter().copied().sum();
        ref_probs[17] += SAMPLING_Q30_ONE - ref_floor_sum;
        let mut ref_cum = 0u32;
        let mut ref_winner = 17u32;
        for (tok, &p) in ref_probs.iter().enumerate() {
            if p > 0 {
                ref_winner = tok as u32;
                ref_cum += p;
                if ref_cum > u_pick {
                    break;
                }
            }
        }

        // Verify 0 bit differences across all 14 valid (SG in {8,16,32,64,128}, WG in {64,128,256}, WG >= SG).
        let mut pair_count = 0usize;
        for sg in [8usize, 16, 32, 64, 128] {
            for wg in [64usize, 128, 256] {
                if wg < sg {
                    continue;
                }
                pair_count += 1;
                let (probs, winner) =
                    simulate_gpu_sampler_q30_and_draw(&weights, 17, u_pick, sg, wg);
                assert_eq!(probs, ref_probs, "Q30 mismatch at SG={sg}, WG={wg}");
                assert_eq!(winner, ref_winner, "CDF winner mismatch at SG={sg}, WG={wg}");
                let sum: u32 = probs.iter().copied().sum();
                assert_eq!(sum, SAMPLING_Q30_ONE, "sum != 2^30 at SG={sg}, WG={wg}");
            }
        }
        assert_eq!(pair_count, 14);

        // Verify Gemma-3 > 2^18 token IDs have strictly distinct 64-bit RNG counters.
        let ids = [262_143u32, 262_144, 262_207, 1_000_000];
        let mut counters = std::collections::BTreeSet::new();
        for &tok in &ids {
            assert!(counters.insert(encode_universal_rng_counter(tok, 123, 0, 2)));
        }

        // Verify subnormal positive temperature, NaN/-Inf ordering, and 8-way multi-EOS control block.
        use crate::common::sampling_config::SamplingDecimal;
        let tiny_t = SamplingParams {
            temperature: SamplingDecimal::new(1, 40), // 1e-40 subnormal f32 -> inv_temp clamps to FLT_MAX
            top_p: SamplingDecimal::new(1, 40),       // tiny top_p must clamp >= 1u in Q30
            top_k: 20,
            min_p: SamplingDecimal::new(5, 2),
            repetition_penalty: SamplingDecimal::new(11, 1),
            frequency_penalty: SamplingDecimal::new(25, 2),
            presence_penalty: SamplingDecimal::new(5, 1),
            seed: 0xDEAD_BEEF_CAFE_BABE,
        };
        let eos = [1u32, 2, 3, 4, 5, 6, 7, 8, 9];
        let ctrl = tiny_t.to_control_block_words(151_936, 128, &eos, false, false, 512, 512);
        assert_eq!(ctrl[0], 0x7F7F_FFFFu32, "subnormal T must clamp inv_temp <= FLT_MAX");
        assert!(ctrl[2] >= 1, "tiny positive top_p must clamp >= 1 in Q30");
        assert_eq!(ctrl[13], 8, "device EOS count capped at 8");
        assert_eq!(&ctrl[14..22], &[1, 2, 3, 4, 5, 6, 7, 8]);
        assert_eq!(fp32_to_ordered_u32(f32::NAN.to_bits()), 0);
        assert_eq!(fp32_to_ordered_u32(f32::NEG_INFINITY.to_bits()), 0);
        assert_eq!(
            ordered_u32_to_fp32_bits(fp32_to_ordered_u32((-0.0f32).to_bits())),
            0
        );
        assert_eq!(f32_prob_bits_to_q30_rne(1.0f32.to_bits()), SAMPLING_Q30_ONE);
    }
}
