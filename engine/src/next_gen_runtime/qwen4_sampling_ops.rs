// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Typed push constants and command-recorder launchers for the `S6` (`§6.4`) exact stochastic
//! sampling, top-`K` `ExactFunnel` Phase-0 threshold, and speculative rejection-sampling shaders:
//! - `gpu_vulkan/next_gen/bf16/embed_funnel/funnel_pass2_topk_lb.comp` (`0 OpTypeFloat`, Layout D)
//! - `gpu_vulkan/backbone/sample_logits_f32.comp` (`_core13` / `_full`, `6` SSBOs, `48 B` PC)
//! - `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp` (`_core13` / `_full`, `5` SSBOs, `48 B` PC)
//!
//! Backed formally by `BitLock.Qwen4SpecAndSamplingSpec` (`L6`, `Core Rule 13`).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner` (`qwen4_exp` single entrypoint).
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`.

use crate::next_gen_runtime::abi::{MatrixPushConstants, NextGenLayoutKind};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};

/// Default workgroup size (`SpecId 5`) used by `S6` sampling and verify shaders.
pub const QWEN4_SAMPLING_LOCAL_X: u32 = 128;

/// Push-constant flag bits for `sample_logits_f32.comp`.
pub const SAMPLE_FLAG_HAS_LOGIT_BIAS: u32 = 1 << 0;
pub const SAMPLE_FLAG_HAS_PENALTIES: u32 = 1 << 1;
pub const SAMPLE_FLAG_IS_BF16_INPUT: u32 = 1 << 2;

/// Exact Q30 denominator (`2^30`).
pub const SAMPLE_Q30_ONE: u32 = 1 << 30;

/// Verification mode selectors for `spec_verify_reject_and_kv_rollback.comp`.
pub const VERIFY_MODE_COUPLED: u32 = 0;
pub const VERIFY_MODE_TREE_POINT: u32 = 1;

/// Canonical sampling parameters matching OpenAI-compatible `bitlock serve` requests (`§6.4`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct StochasticSamplingParams {
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: u32,
    pub min_p: f32,
    pub repetition_penalty: f32,
    pub seed: u64,
}

impl Default for StochasticSamplingParams {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_p: 1.0,
            top_k: 0,
            min_p: 0.0,
            repetition_penalty: 1.0,
            seed: 0,
        }
    }
}

impl StochasticSamplingParams {
    /// Returns `true` when sampling reduces strictly to exact deterministic greedy argmax.
    #[inline]
    pub fn is_pure_greedy(&self) -> bool {
        (self.temperature <= 0.0 || self.top_k == 1) && (self.repetition_penalty - 1.0).abs() == 0.0
    }

    /// Validate sampling bounds (`Err(String)` maps cleanly to HTTP `400`).
    pub fn validate(&self) -> Result<(), String> {
        if !self.temperature.is_finite() || self.temperature < 0.0 {
            return Err("temperature must be a finite number >= 0.0".to_string());
        }
        if !self.top_p.is_finite() || self.top_p <= 0.0 || self.top_p > 1.0 {
            return Err("top_p must be a finite number in (0.0, 1.0]".to_string());
        }
        if !self.min_p.is_finite() || self.min_p < 0.0 || self.min_p > 1.0 {
            return Err("min_p must be a finite number in [0.0, 1.0]".to_string());
        }
        if !self.repetition_penalty.is_finite() || self.repetition_penalty <= 0.0 {
            return Err("repetition_penalty must be a finite number > 0.0".to_string());
        }
        Ok(())
    }

    /// Deterministic pure-integer `§6.4` token sampler over full-vocab `FP32` logits:
    /// - Bitwise non-finite sanitize (`-Inf`/`NaN` -> `-Inf`).
    /// - Repetition penalty over `seen_tokens` (read-only).
    /// - Exact `fp32_to_ordered_u32` argmax (`temperature <= 0.0` or `top_k == 1`).
    /// - Single transcendental `f32::exp` with FTZ-safe clamp `>= -22.0` -> integer `w_q30` in `[0, 2^30]`.
    /// - Pure-integer `min_p`, `top_k`, `top_p`, Q30 normalization with remainder absorbed into
    ///   argmax (`L6`: `q30_argmax_remainder_exact`), and stateless `SplitMix64` draw.
    pub fn sample_from_f32_logits_cpu(
        &self,
        logits: &[f32],
        abs_pos: u32,
        seen_tokens: &[u32],
    ) -> u32 {
        if logits.is_empty() {
            return 0;
        }
        let has_rep = (self.repetition_penalty - 1.0).abs() > 0.0 && !seen_tokens.is_empty();
        let inv_rep = if self.repetition_penalty > 0.0 {
            1.0f32 / self.repetition_penalty
        } else {
            1.0f32
        };

        let mut adjusted: Vec<f32> = Vec::with_capacity(logits.len());
        let mut best_ord = 0u32;
        let mut argmax_idx = 0usize;
        for (idx, &raw) in logits.iter().enumerate() {
            let bits = raw.to_bits();
            let exp_f = (bits >> 23) & 0xFF;
            let mant = bits & 0x7F_FFFF;
            let mut v = if exp_f == 0xFF && (mant != 0 || (bits >> 31) != 0) {
                f32::NEG_INFINITY
            } else {
                raw
            };
            if has_rep && v.is_finite() && seen_tokens.contains(&(idx as u32)) {
                v = if v <= 0.0 {
                    v * self.repetition_penalty
                } else {
                    v * inv_rep
                };
            }
            let v_bits = if v.is_nan() {
                0xFF80_0000u32
            } else if v.to_bits() == 0x8000_0000u32 {
                0u32
            } else {
                v.to_bits()
            };
            let mask = (((v_bits as i32) >> 31) as u32) | 0x8000_0000u32;
            let ord = v_bits ^ mask;
            if idx == 0 || ord > best_ord {
                best_ord = ord;
                argmax_idx = idx;
            }
            adjusted.push(v);
        }

        if self.temperature <= 0.0 || self.top_k == 1 {
            return argmax_idx as u32;
        }

        let max_logit = adjusted[argmax_idx];
        if !max_logit.is_finite() {
            return argmax_idx as u32;
        }
        let inv_t = 1.0f32 / self.temperature;
        let min_p_q30 = if self.min_p > 0.0 {
            ((self.min_p as f64) * (SAMPLE_Q30_ONE as f64)).round() as u32
        } else {
            0u32
        };

        // Compute integer w_q30 weights in [0, 2^30] (single transcendental `exp`, FTZ-safe >= -22.0).
        let mut candidates: Vec<(u32, u32)> = Vec::new();
        for (idx, &v) in adjusted.iter().enumerate() {
            let w_q30 = if idx == argmax_idx {
                SAMPLE_Q30_ONE
            } else if !v.is_finite() {
                0u32
            } else {
                let shifted = (v - max_logit) * inv_t;
                if shifted < -22.0 {
                    0u32
                } else {
                    let prob = shifted.min(0.0).exp();
                    let q = ((prob as f64) * (SAMPLE_Q30_ONE as f64) + 0.5) as u64;
                    q.min(SAMPLE_Q30_ONE as u64) as u32
                }
            };
            if w_q30 == 0 || (idx != argmax_idx && w_q30 < min_p_q30) {
                continue;
            }
            candidates.push((idx as u32, w_q30));
        }
        if candidates.is_empty() {
            return argmax_idx as u32;
        }

        // Deterministic sort: descending w_q30, ascending token_id tie-break.
        candidates.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        if self.top_k > 0 && candidates.len() > self.top_k as usize {
            candidates.truncate(self.top_k as usize);
        }

        // Pure-integer top_p cumulative mass cutoff (always keep >= 1 token).
        if self.top_p < 1.0 && candidates.len() > 1 {
            let total_before: u64 = candidates.iter().map(|&(_, w)| w as u64).sum();
            let top_p_q30 = ((self.top_p as f64) * (SAMPLE_Q30_ONE as f64)).round() as u64;
            let target = ((total_before as u128) * (top_p_q30.min(SAMPLE_Q30_ONE as u64) as u128))
                .div_ceil(SAMPLE_Q30_ONE as u128) as u64;
            let mut cum: u64 = 0;
            let mut keep = 1usize;
            for (pos, &(_, w)) in candidates.iter().enumerate() {
                cum += w as u64;
                keep = pos + 1;
                if cum >= target {
                    break;
                }
            }
            candidates.truncate(keep);
        }

        let weights: Vec<u32> = candidates.iter().map(|&(_, w)| w).collect();
        let normed = crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::spec_tree::normalize_weights_q30(
            &weights, 0,
        );
        if normed.is_empty() {
            return argmax_idx as u32;
        }
        let u_pick = crate::common::prng::spec_rng_uniform_q30(
            self.seed,
            abs_pos,
            0,
            0,
            crate::common::prng::SPEC_RNG_STREAM_PICK,
        );
        let mut cum: u64 = 0;
        let mut chosen = candidates[candidates.len() - 1].0;
        for (i, &p) in normed.iter().enumerate() {
            cum += p as u64;
            if cum > u_pick as u64 {
                chosen = candidates[i].0;
                break;
            }
        }
        chosen
    }
}

/// Exact `48 B` push-constant block matching `SampleLogitsPush` in
/// `gpu_vulkan/backbone/sample_logits_f32.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SampleLogitsPush {
    pub vocab_size: u32,
    pub row_stride_u32: u32,
    pub inv_temp_bits: u32,
    pub repeat_penalty_bits: u32,
    pub inv_repeat_penalty_bits: u32,
    pub freq_penalty_bits: u32,
    pub pres_penalty_bits: u32,
    pub top_p_q30: u32,
    pub min_p_q30: u32,
    pub flags: u32,
    pub out_argmax_off_u32: u32,
    pub pad0: u32,
}

/// Exact `48 B` push-constant block matching `SpecVerifyRejectPush` in
/// `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp`.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Pod, Zeroable)]
pub struct SpecVerifyRejectPush {
    pub vocab_size: u32,
    pub row_stride_u32: u32,
    pub draft_k: u32,
    pub mode: u32,
    pub eos_token_id: u32,
    pub max_new_tokens: u32,
    pub rng_seed_lo: u32,
    pub rng_seed_hi: u32,
    pub abs_pos: u32,
    pub gdn_conv_parity_word_off: u32,
    pub ema_cfg_packed: u32,
    pub n_children_cur: u32,
}

/// Compute `grid_x` for `funnel_pass2_topk_lb.comp` (`4 * local_x` rows per workgroup).
#[inline]
pub const fn funnel_topk_grid_x(vocab_size: u32, local_x: u32) -> u32 {
    let rows_per_wg = local_x * 4;
    if vocab_size == 0 || rows_per_wg == 0 {
        0
    } else {
        vocab_size.div_ceil(rows_per_wg)
    }
}

/// Record `funnel_pass2_topk_lb.comp` (pure integer, `0 OpTypeFloat`, Layout D) to compute the
/// sound per-token lower-bound threshold for top-`K` `ExactFunnel` (`top_k in [1, 64]`, or `0`/
/// `> 64`/`>= M` for exact all-survive fast exit).
#[allow(clippy::too_many_arguments)]
pub fn record_funnel_pass2_topk_lb(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    draft_logits: BufferBinding,
    weight_buf1: BufferBinding,
    act_norms: BufferBinding,
    survivor_buf: BufferBinding,
    spec_control_buf: BufferBinding,
    vocab_size: u32,
    n_tokens: u32,
    out_row_stride_u32: u32,
    slot_stride_u32: u32,
    funnel_norms_word_off: u32,
    top_k: u32,
) -> Result<(), String> {
    let pipe = ctx.load_pipeline(
        "funnel_pass2_topk_lb",
        NextGenLayoutKind::LayoutD,
        Some(QWEN4_SAMPLING_LOCAL_X),
    )?;
    let mut pc = MatrixPushConstants::default();
    pc.m = vocab_size;
    pc.n = n_tokens;
    pc.num_experts_or_survivors = slot_stride_u32;
    pc.out_row_stride_u32 = out_row_stride_u32;
    pc.funnel_norms_word_off = funnel_norms_word_off;
    pc.aux_word_offset = top_k;
    let fast_exit = top_k == 0 || top_k > 64 || top_k >= vocab_size;
    let grid_x = if fast_exit {
        1
    } else {
        funnel_topk_grid_x(vocab_size, QWEN4_SAMPLING_LOCAL_X)
    };
    recorder.dispatch_raw_pc(
        &pipe,
        &[
            draft_logits,
            weight_buf1,
            act_norms,
            survivor_buf,
            spec_control_buf,
        ],
        bytemuck::bytes_of(&pc),
        grid_x,
        n_tokens,
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}

/// Record `gpu_vulkan/backbone/sample_logits_f32.comp` (`1` workgroup per token row) to sanitize,
/// apply `logit_bias` before penalties, scale temperature, apply optional `top_p` Radix-Sum and
/// `min_p`, and emit exact normalized Q30 weights (`Σ p_q30 == 2^30`).
#[allow(clippy::too_many_arguments)]
pub fn record_sample_logits_f32(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    raw_logits: BufferBinding,
    logit_bias: BufferBinding,
    seen_bitmap: BufferBinding,
    recent_counts: BufferBinding,
    out_q30: BufferBinding,
    summary: BufferBinding,
    push: &SampleLogitsPush,
    n_tokens: u32,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "sample_logits_f32",
        6,
        core::mem::size_of::<SampleLogitsPush>() as u32,
        Some(QWEN4_SAMPLING_LOCAL_X),
    )?;
    recorder.dispatch_raw_pc(
        &pipe,
        &[
            raw_logits,
            logit_bias,
            seen_bitmap,
            recent_counts,
            out_q30,
            summary,
        ],
        bytemuck::bytes_of(push),
        n_tokens,
        1,
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}

/// Record `gpu_vulkan/backbone/spec_verify_reject_and_kv_rollback.comp` (`grid = (1, 1, 1)`) for
/// exact Q30 coupled Leviathan/Chen (`VERIFY_MODE_COUPLED`) or multi-branch point-mass cascade
/// (`VERIFY_MODE_TREE_POINT`) verification, EOS truncation, commit-only `seen_bitmap` updates,
/// and `n_adv > 0` GDN conv ping-pong swap guard.
#[allow(clippy::too_many_arguments)]
pub fn record_spec_verify_reject_and_kv_rollback(
    ctx: &NextGenVulkanContext,
    recorder: &mut NextGenCommandRecorder<'_>,
    target_probs_q30: BufferBinding,
    draft_probs_q30: BufferBinding,
    tree_children: BufferBinding,
    seen_bitmap: BufferBinding,
    spec_control_buf: BufferBinding,
    push: &SpecVerifyRejectPush,
) -> Result<(), String> {
    let pipe = ctx.load_backbone_pipeline_wg(
        "spec_verify_reject_and_kv_rollback",
        5,
        core::mem::size_of::<SpecVerifyRejectPush>() as u32,
        Some(QWEN4_SAMPLING_LOCAL_X),
    )?;
    recorder.dispatch_raw_pc(
        &pipe,
        &[
            target_probs_q30,
            draft_probs_q30,
            tree_children,
            seen_bitmap,
            spec_control_buf,
        ],
        bytemuck::bytes_of(push),
        1,
        1,
        1,
    )?;
    recorder.compute_barrier();
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_s6_push_constant_abi_sizes_and_grids() {
        assert_eq!(core::mem::size_of::<SampleLogitsPush>(), 48);
        assert_eq!(core::mem::size_of::<SpecVerifyRejectPush>(), 48);
        assert!(core::mem::size_of::<SampleLogitsPush>() <= 128);
        assert!(core::mem::size_of::<SpecVerifyRejectPush>() <= 128);
        assert_eq!(funnel_topk_grid_x(248_320, 128), 485);
        assert_eq!(funnel_topk_grid_x(513, 128), 2);
        assert_eq!(funnel_topk_grid_x(0, 128), 0);
        assert_eq!(SAMPLE_Q30_ONE, 1 << 30);
    }

    #[test]
    fn test_stochastic_sampling_greedy_topk_topp_rep_and_seed_replay() {
        let logits = [1.0f32, 2.0, 2.5, 2.4, 2.3, f32::NAN, f32::NEG_INFINITY];
        let greedy = StochasticSamplingParams::default();
        assert!(greedy.is_pure_greedy());
        assert_eq!(greedy.sample_from_f32_logits_cpu(&logits, 10, &[]), 2);

        let topk1 = StochasticSamplingParams {
            temperature: 1.5,
            top_k: 1,
            ..Default::default()
        };
        assert!(topk1.is_pure_greedy());
        assert_eq!(topk1.sample_from_f32_logits_cpu(&logits, 10, &[]), 2);

        // Repetition penalty pushes token 2 down so argmax shifts to token 3.
        let rep = StochasticSamplingParams {
            temperature: 0.0,
            repetition_penalty: 2.0,
            ..Default::default()
        };
        assert!(!rep.is_pure_greedy());
        assert_eq!(rep.sample_from_f32_logits_cpu(&logits, 10, &[2]), 3);

        // Deterministic replay for identical seed, and top_k=2 strictly restricts support to {2, 3}.
        let stoch = StochasticSamplingParams {
            temperature: 1.2,
            top_k: 2,
            top_p: 1.0,
            seed: 42,
            ..Default::default()
        };
        assert!(stoch.validate().is_ok());
        let first = stoch.sample_from_f32_logits_cpu(&logits, 17, &[]);
        assert_eq!(first, stoch.sample_from_f32_logits_cpu(&logits, 17, &[]));
        let mut saw = std::collections::BTreeSet::new();
        for pos in 0..64 {
            let tok = stoch.sample_from_f32_logits_cpu(&logits, pos, &[]);
            assert!(tok == 2 || tok == 3, "unexpected token {tok} outside top_k=2");
            saw.insert(tok);
        }
        assert_eq!(saw.len(), 2, "expected stochastic sampling to visit both top_k=2 tokens");

        // Validation catches bad values.
        assert!(StochasticSamplingParams { temperature: -0.1, ..Default::default() }.validate().is_err());
        assert!(StochasticSamplingParams { top_p: 0.0, ..Default::default() }.validate().is_err());
        assert!(StochasticSamplingParams { top_p: 1.5, ..Default::default() }.validate().is_err());
    }
}
