// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Full-model Vulkan execution facade (`engine/src/runtime/model_runner.rs`) wrapping
//! `NextGenTransformerRunner` for both unmodified `.safetensors` passthrough checkpoints and
//! BitLock quantized checkpoints with zero intra-layer host synchronizations.
//!
//! Ordered chronologically:
//! 1. Process-wide file-descriptor limit guard (`ensure_process_rlimit_nofile_once`).
//! 2. Fixed-size C-ABI metadata and telemetry records (`BitLockModelRunnerInfo`,
//!    `BitLockRuntimeTelemetry`).
//! 3. Public generation, streaming, KV-cache, and benchmark result structures (`FinishReason`,
//!    `StreamGenerateResult`, `KvCacheGeometry`, `ModelGenerateResult`, `ModelBenchResult`).
//! 4. Internal `NextGenRunnerAdapter` translating `BitLockModelRunner` calls into
//!    `NextGenTransformerRunner` operations.
//! 5. Public thread-safe `BitLockModelRunner` handle exposed to `c_abi_exports` and `crate::cli`.
//!
//! Used by: `crate::runtime::c_abi_exports`, `crate::cli::{mod, commands_serve, commands_bench}`,
//! `crate::next_gen_runtime::{transformer_runner, multimodal_tests}`, and `crate::runtime`.
//! Calls: `crate::common::{binary_io, sampling_config, BITLOCK_BACKEND_VULKAN, BITLOCK_DTYPE_*}`
//! and `crate::next_gen_runtime::{abi, multimodal_audio, multimodal_vlm, transformer_runner,
//! vulkan_context}`.

use crate::common::binary_io::ensure_rlimit_nofile_4096;
use crate::common::sampling_config::{
    CheckpointSamplingDefaults, SamplingParams, BITLOCK_FINISH_REASON_ABORT,
    BITLOCK_FINISH_REASON_LENGTH, BITLOCK_FINISH_REASON_STOP,
};
use crate::common::{
    BITLOCK_BACKEND_VULKAN, BITLOCK_DTYPE_BF16, BITLOCK_DTYPE_F16, BITLOCK_DTYPE_F32,
};
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::multimodal_audio::AudioMelInput;
use crate::next_gen_runtime::multimodal_vlm::VlmMediaInput;
use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use std::mem::{align_of, offset_of, size_of};
use std::path::Path;
use std::sync::atomic::AtomicBool;
use std::sync::{Mutex, Once};
use std::time::Instant;

// ============================================================================
// 1. Process File-Descriptor Limit Guard
// ============================================================================

/// Process-wide idempotent guard raising the open file-descriptor soft limit (`RLIMIT_NOFILE`) to at
/// least `4096` (clamped to `rlim_max`) exactly once across library (`libbitlock`) and CLI entrypoints.
///
/// Exactness: Executes `ensure_rlimit_nofile_4096()` via `std::sync::Once` with zero logging or side
/// effects beyond raising undersized soft limits, preventing `EMFILE` (`Too many open files`) failures
/// when opening multi-shard `.safetensors` checkpoints in Python, C-ABI, or CLI processes.
///
/// Used by: `BitLockModelRunner::open` and `crate::cli::run_cli_from_args`.
/// Calls: `Once::call_once` and `crate::common::binary_io::ensure_rlimit_nofile_4096`.
pub(crate) fn ensure_process_rlimit_nofile_once() {
    static RLIMIT_NOFILE_ONCE: Once = Once::new();
    RLIMIT_NOFILE_ONCE.call_once(|| {
        ensure_rlimit_nofile_4096();
    });
}

// ============================================================================
// 2. Fixed-Size C-ABI Metadata & Telemetry Records
// ============================================================================

/// Fixed `64`-byte C-ABI metadata record describing a loaded `BitLockModelRunner` instance.
///
/// ABI exactness: Ten `u32` fields followed by three `u64` fields (`40 + 24 = 64` bytes, 8-byte
/// aligned), verified at compile time via `size_of`, `align_of`, and `offset_of!`.
///
/// Used by: `BitLockModelRunner::info`, `crate::runtime::c_abi_exports::bitlock_model_runner_info`,
/// and `integrations/bitlock/engine_runner.py`.
/// Calls: None (plain `#[repr(C)]` record).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct BitLockModelRunnerInfo {
    /// Active GPU backend code (`BITLOCK_BACKEND_VULKAN = 3`).
    pub active_backend: u32,
    /// Architecture code (`0=Llama, 1=GPTNeoX, 2=Olmoe, 3=UniversalVlm, 4=UniversalAudio, 5=UniversalDiverseMoe`).
    pub arch_code: u32,
    /// `1` when checkpoint uses BitLock quantized tensors, `0` for unmodified passthrough `.safetensors`.
    pub is_bitlock_checkpoint: u32,
    /// Activation/hidden-state `BITLOCK_DTYPE_*` code (`BF16 = 3`, `F16 = 4`, `F32 = 5`).
    pub act_dtype: u32,
    /// Vocabulary size (`M` of language-model head).
    pub vocab_size: u32,
    /// Hidden width (`H`).
    pub hidden_size: u32,
    /// Number of decoder transformer layers.
    pub num_layers: u32,
    /// Maximum KV-cache sequence length allocated for this runner.
    pub max_seq_len: u32,
    /// Number of quantized BitLock zero-unpack operator plans bound.
    pub bitlock_plan_count: u32,
    /// Number of unmodified passthrough operator bindings.
    pub native_raw_op_count: u32,
    /// Total weight `VRAM` bytes uploaded/bound (excluding KV cache and activation scratch).
    pub weight_vram_bytes: u64,
    /// Total on-disk `.safetensors` checkpoint bytes across all shards.
    pub checkpoint_disk_bytes: u64,
    /// Reserved zero-initialized padding for forward ABI stability.
    pub reserved: u64,
}

const _: () = {
    assert!(size_of::<BitLockModelRunnerInfo>() == 64);
    assert!(align_of::<BitLockModelRunnerInfo>() == 8);
    assert!(offset_of!(BitLockModelRunnerInfo, active_backend) == 0);
    assert!(offset_of!(BitLockModelRunnerInfo, weight_vram_bytes) == 40);
    assert!(offset_of!(BitLockModelRunnerInfo, checkpoint_disk_bytes) == 48);
};

/// Exact `56`-byte `#[repr(C)]` kernel-launch and synchronization telemetry counters matching
/// `include/bitlock_runtime.h::BitLockRuntimeTelemetry`.
///
/// ABI exactness: Seven consecutive `u64` fields (`7 * 8 = 56` bytes, 8-byte aligned) verified at
/// compile time via `size_of`, `align_of`, and `offset_of!`.
///
/// Used by: `BitLockModelRunner::get_telemetry`,
/// `crate::runtime::c_abi_exports::bitlock_model_runner_get_telemetry`, and
/// `integrations/bitlock/engine_runner.py`.
/// Calls: None.
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitLockRuntimeTelemetry {
    pub matrix_core_launches: u64,
    pub h64_act_quant_launches: u64,
    pub act_cache_hits: u64,
    pub embed_gpu_launches: u64,
    pub hipblaslt_float_launches: u64,
    pub scratch_unpack_launches: u64,
    pub stream_sync_calls: u64,
}

const _: () = {
    assert!(size_of::<BitLockRuntimeTelemetry>() == 56);
    assert!(align_of::<BitLockRuntimeTelemetry>() == 8);
    assert!(offset_of!(BitLockRuntimeTelemetry, matrix_core_launches) == 0);
    assert!(offset_of!(BitLockRuntimeTelemetry, h64_act_quant_launches) == 8);
    assert!(offset_of!(BitLockRuntimeTelemetry, act_cache_hits) == 16);
    assert!(offset_of!(BitLockRuntimeTelemetry, embed_gpu_launches) == 24);
    assert!(offset_of!(BitLockRuntimeTelemetry, hipblaslt_float_launches) == 32);
    assert!(offset_of!(BitLockRuntimeTelemetry, scratch_unpack_launches) == 40);
    assert!(offset_of!(BitLockRuntimeTelemetry, stream_sync_calls) == 48);
};

// ============================================================================
// 3. Public Execution Metadata & Result Types
// ============================================================================

/// Reason autoregressive streaming generation stopped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FinishReason {
    /// Hit one of `eos_token_ids`.
    Stop,
    /// Reached `max_new_tokens` or `max_seq_len`.
    Length,
    /// Cancelled via `cancel_flag` or `on_token` returning `false`.
    Abort,
}

impl FinishReason {
    /// OpenAI-compatible `finish_reason` string.
    #[inline]
    pub fn as_openai_str(self) -> &'static str {
        match self {
            Self::Stop => "stop",
            Self::Length => "length",
            Self::Abort => "abort",
        }
    }

    /// C-ABI `BITLOCK_FINISH_REASON_*` numeric code (`Length = 0`, `Stop = 1`, `Abort = 2`).
    #[inline]
    pub const fn as_c_abi_u32(self) -> u32 {
        match self {
            Self::Length => BITLOCK_FINISH_REASON_LENGTH,
            Self::Stop => BITLOCK_FINISH_REASON_STOP,
            Self::Abort => BITLOCK_FINISH_REASON_ABORT,
        }
    }
}

/// Result and telemetry returned by `BitLockModelRunner::generate_*_stream*`.
#[derive(Clone, Debug)]
pub struct StreamGenerateResult {
    /// All generated token IDs (including a matching EOS token when `finish_reason == Stop`).
    pub generated_tokens: Vec<u32>,
    /// Total prompt token count (`prompt_ids.len()`).
    pub prompt_tokens: u32,
    /// Number of emitted completion tokens (`generated_tokens.len()`).
    pub completion_tokens: u32,
    /// Elapsed wall-clock milliseconds for prefill (`0.0` if aborted before prefill).
    pub prefill_ms: f64,
    /// Elapsed wall-clock milliseconds for autoregressive decode steps after prefill.
    pub decode_ms: f64,
    /// Decode throughput (`max(completion_tokens - 1, 0) * 1000 / decode_ms`).
    pub decode_tok_s: f64,
    /// Why generation terminated (`Stop`, `Length`, or `Abort`).
    pub finish_reason: FinishReason,
}

/// Active KV-cache geometry and native dtype metadata for disk checkpointing and UI display.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KvCacheGeometry {
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    /// `BITLOCK_DTYPE_*` (`BF16 = 3`, `F16 = 4`, `F32 = 5`).
    pub kv_dtype: u8,
    pub kv_dtype_bytes: u32,
    pub max_seq_len: u32,
    /// Canonical linear per-token record size: `2 * num_layers * num_kv_heads * head_dim * kv_dtype_bytes`.
    pub tok_record_bytes: u64,
    pub rope_theta_bits: u32,
    pub rms_norm_eps_bits: u32,
}

/// Result of greedy autoregressive generation on GPU (`0` intra-layer host syncs).
#[derive(Clone, Debug)]
pub struct ModelGenerateResult {
    /// Generated token identifiers (`len == max_new_tokens`).
    pub generated_tokens: Vec<u32>,
    /// Optional FP32 prompt-end vocabulary logits (`len == vocab_size` when requested).
    pub first_step_logits: Option<Vec<f32>>,
    /// Elapsed wall-clock milliseconds for prefill.
    pub prefill_ms: f64,
    /// Elapsed wall-clock milliseconds for autoregressive decode steps.
    pub decode_ms: f64,
}

/// Result of symmetrical warmed single-token decode throughput benchmarking.
#[derive(Clone, Debug, Default)]
pub struct ModelBenchResult {
    /// Median decode throughput in tokens/second across timed iterations.
    pub tok_per_sec: f64,
    /// Mean decode throughput in tokens/second across timed iterations.
    pub mean_tok_per_sec: f64,
    /// Median wall-clock milliseconds per iteration (`gen_tokens` steps).
    pub median_iter_ms: f64,
    /// Number of timed iterations executed.
    pub timed_iters: u32,
    /// Number of generated tokens per timed iteration.
    pub gen_tokens: u32,
}

// ============================================================================
// 4. Internal `NextGenRunnerAdapter`
// ============================================================================

/// Classify C-ABI `BitLockModelRunnerInfo::arch_code` (`0=Llama, 1=GPTNeoX, 2=Olmoe,
/// 3=UniversalVlm, 4=UniversalAudio, 5=UniversalDiverseMoe`) from runner architecture flags.
pub(crate) fn classify_runner_arch_code(
    model_type: &str,
    is_qwen4_exp: bool,
    is_universal_vlm: bool,
    is_universal_audio: bool,
    num_experts: u32,
) -> u32 {
    let model_type_lower = model_type.to_ascii_lowercase();
    if is_qwen4_exp {
        5u32
    } else if is_universal_vlm {
        3u32
    } else if is_universal_audio {
        4u32
    } else if model_type_lower.contains("olmoe") {
        2u32
    } else if num_experts > 0 {
        5u32
    } else if model_type_lower.contains("gpt_neox") || model_type_lower.contains("gptneox") {
        1u32
    } else {
        0u32
    }
}

/// Adapter translating `BitLockModelRunner` operations onto the pure-integer Vulkan
/// `NextGenTransformerRunner` backend.
struct NextGenRunnerAdapter {
    runner: NextGenTransformerRunner,
    info: BitLockModelRunnerInfo,
    use_self_spec: bool,
    matrix_core_launches: u64,
    embed_gpu_launches: u64,
}

impl NextGenRunnerAdapter {
    /// Load a checkpoint directory into `NextGenTransformerRunner` and build its C-ABI metadata record.
    fn open(model_dir: &Path, max_seq_len: u32) -> Result<Self, String> {
        let vk_ctx = NextGenVulkanContext::new()?;
        let eff_max_batch_n = max_seq_len.clamp(1, 128);
        let runner = NextGenTransformerRunner::load(
            vk_ctx,
            model_dir,
            max_seq_len,
            eff_max_batch_n,
        )?;
        let arch_code = classify_runner_arch_code(
            &runner.config.model_type,
            runner.qwen4_state.is_some(),
            runner.config.is_universal_vlm,
            runner.config.is_universal_audio,
            runner.config.num_experts,
        );
        let encoded_plans = runner
            .arena
            .weights
            .values()
            .filter(|weight| weight.format_id != FormatId::Passthrough)
            .count() as u32;
        let native_raw = runner
            .arena
            .weights
            .values()
            .filter(|weight| weight.format_id == FormatId::Passthrough)
            .count() as u32;
        let use_self_spec = runner.resolved.supports_mode_a_speculative
            && std::env::var("BITLOCK_SELF_SPEC").ok().as_deref() != Some("0");
        let runner_act_dtype = match runner.config.act_dtype {
            NextGenDtype::Fp16 => u32::from(BITLOCK_DTYPE_F16),
            NextGenDtype::Fp32 => u32::from(BITLOCK_DTYPE_F32),
            _ => u32::from(BITLOCK_DTYPE_BF16),
        };
        let info = BitLockModelRunnerInfo {
            active_backend: u32::from(BITLOCK_BACKEND_VULKAN),
            arch_code,
            is_bitlock_checkpoint: u32::from(runner.arena.is_nextgen_quantized),
            act_dtype: runner_act_dtype,
            vocab_size: runner.config.vocab_size,
            hidden_size: runner.config.hidden_size,
            num_layers: runner.config.num_hidden_layers,
            max_seq_len,
            bitlock_plan_count: encoded_plans.max(u32::from(runner.arena.is_nextgen_quantized)),
            native_raw_op_count: native_raw,
            weight_vram_bytes: runner.arena.vram_weight_bytes,
            checkpoint_disk_bytes: runner.arena.total_file_bytes,
            reserved: 0,
        };
        Ok(Self {
            runner,
            info,
            use_self_spec,
            matrix_core_launches: 0,
            embed_gpu_launches: 0,
        })
    }

    fn reset_telemetry(&mut self) {
        self.matrix_core_launches = 0;
        self.embed_gpu_launches = 0;
    }

    fn get_telemetry(&self) -> BitLockRuntimeTelemetry {
        BitLockRuntimeTelemetry {
            matrix_core_launches: self.matrix_core_launches,
            h64_act_quant_launches: 0,
            act_cache_hits: 0,
            embed_gpu_launches: self.embed_gpu_launches,
            hipblaslt_float_launches: 0,
            scratch_unpack_launches: 0,
            stream_sync_calls: 0,
        }
    }

    /// Construct a zero-token streaming result when `max_new_tokens == 0`.
    fn empty_stream_result(prompt_len: usize) -> StreamGenerateResult {
        StreamGenerateResult {
            generated_tokens: Vec::new(),
            prompt_tokens: prompt_len as u32,
            completion_tokens: 0,
            prefill_ms: 0.0,
            decode_ms: 0.0,
            decode_tok_s: 0.0,
            finish_reason: FinishReason::Length,
        }
    }

    /// Validate `kv_prefix_len < prompt_ids.len()` without slicing away cached prefix tokens
    /// (preserving `prompt_ids[0..kv_prefix_len]` for GPU penalty history seeding).
    fn validate_prompt_prefix(prompt_ids: &[u32], kv_prefix_len: u32) -> Result<(), String> {
        let prefix_usize = kv_prefix_len as usize;
        if prefix_usize >= prompt_ids.len() {
            return Err(format!(
                "kv_prefix_len ({}) must be strictly less than prompt_ids.len() ({})",
                kv_prefix_len,
                prompt_ids.len()
            ));
        }
        Ok(())
    }

    /// Update launch telemetry counters and compute streaming decode throughput from raw timings.
    fn finalize_stream_result(
        &mut self,
        generated_tokens: Vec<u32>,
        prompt_len: usize,
        prefill_ms: f64,
        decode_ms: f64,
        finish_reason: FinishReason,
    ) -> StreamGenerateResult {
        let num_layers = self.runner.config.num_hidden_layers as u64;
        let step_count = generated_tokens.len().max(1) as u64;
        self.matrix_core_launches += num_layers * step_count;
        self.embed_gpu_launches += step_count;
        let decode_steps = generated_tokens.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && decode_steps > 0 {
            (decode_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        StreamGenerateResult {
            completion_tokens: generated_tokens.len() as u32,
            generated_tokens,
            prompt_tokens: prompt_len as u32,
            prefill_ms,
            decode_ms,
            decode_tok_s,
            finish_reason,
        }
    }

    fn generate_greedy(
        &mut self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        use_graph: bool,
        return_first_logits: bool,
    ) -> Result<ModelGenerateResult, String> {
        if max_new_tokens == 0 {
            return Ok(ModelGenerateResult {
                generated_tokens: Vec::new(),
                first_step_logits: None,
                prefill_ms: 0.0,
                decode_ms: 0.0,
            });
        }
        let num_layers = self.runner.config.num_hidden_layers as u64;
        if max_new_tokens == 1 {
            let prefill_start = Instant::now();
            let (first_token, first_step_logits) = self.runner.prefill_prompt_from_pos_with_logits(
                prompt_ids,
                0,
                return_first_logits,
            )?;
            let prefill_ms = prefill_start.elapsed().as_secs_f64() * 1000.0;
            self.matrix_core_launches += num_layers;
            self.embed_gpu_launches += 1;
            return Ok(ModelGenerateResult {
                generated_tokens: vec![first_token],
                first_step_logits,
                prefill_ms,
                decode_ms: 0.0,
            });
        }
        let total_start = Instant::now();
        let (tokens, decode_tok_s, first_step_logits) = if use_graph {
            self.runner.generate_greedy_graphed_with_logits(
                prompt_ids,
                max_new_tokens,
                self.use_self_spec,
                return_first_logits,
            )?
        } else {
            self.runner.generate_greedy_eager_with_logits(
                prompt_ids,
                max_new_tokens,
                return_first_logits,
            )?
        };
        let total_ms = total_start.elapsed().as_secs_f64() * 1000.0;
        let decode_steps = tokens.len().saturating_sub(1);
        let decode_ms = if decode_tok_s > 0.0 && decode_steps > 0 {
            (decode_steps as f64) * 1000.0 / decode_tok_s
        } else {
            0.0
        };
        let prefill_ms = (total_ms - decode_ms).max(0.0);
        let step_count = tokens.len().max(1) as u64;
        self.matrix_core_launches += num_layers * step_count;
        self.embed_gpu_launches += step_count;
        Ok(ModelGenerateResult {
            generated_tokens: tokens,
            first_step_logits,
            prefill_ms,
            decode_ms,
        })
    }

    /// Unified streaming generation entrypoint forwarding the full `prompt_ids` + `kv_prefix_len`
    /// to `NextGenTransformerRunner::generate_with_sampling_stream` (`0`-overhead pure-greedy fast
    /// path when `sampling.is_pure_greedy_with_bias(has_logit_bias)`).
    #[allow(clippy::too_many_arguments)]
    fn generate_with_sampling_stream<F>(
        &mut self,
        prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        use_self_spec: Option<bool>,
        sampling: &SamplingParams,
        logit_bias: Option<&[(u32, f32)]>,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new_tokens == 0 {
            return Ok(Self::empty_stream_result(prompt_ids.len()));
        }
        Self::validate_prompt_prefix(prompt_ids, kv_prefix_len)?;
        // `self.use_self_spec` acts as the hard ceiling (honoring `BITLOCK_SELF_SPEC=0` and
        // `supports_mode_a_speculative`), while `Some(false)` forces N=1 per request.
        let eff_use_self_spec = use_self_spec.unwrap_or(true) && self.use_self_spec;
        let (tokens, prefill_ms, decode_ms, finish_reason) =
            self.runner.generate_with_sampling_stream(
                prompt_ids,
                kv_prefix_len,
                max_new_tokens,
                eos_token_ids,
                use_graph,
                eff_use_self_spec,
                sampling,
                logit_bias,
                vlm_media,
                audio_mel,
                mrope_positions,
                cancel_flag,
                on_token,
            )?;
        Ok(self.finalize_stream_result(tokens, prompt_ids.len(), prefill_ms, decode_ms, finish_reason))
    }

    fn kv_cache_geometry(&self) -> Option<KvCacheGeometry> {
        if self.runner.qwen4_state.is_some() {
            return None;
        }
        let num_layers = self.runner.config.num_hidden_layers;
        let num_kv_heads = self.runner.config.num_key_value_heads;
        let head_dim = self.runner.config.head_dim;
        let kv_dtype_bytes = 2u32;
        let tok_record_bytes = 2u64
            * (num_layers as u64)
            * (num_kv_heads as u64)
            * (head_dim as u64)
            * (kv_dtype_bytes as u64);
        Some(KvCacheGeometry {
            num_layers,
            num_kv_heads,
            head_dim,
            kv_dtype: if self.runner.config.act_dtype == NextGenDtype::Fp16 {
                BITLOCK_DTYPE_F16
            } else {
                BITLOCK_DTYPE_BF16
            },
            kv_dtype_bytes,
            max_seq_len: self.runner.max_seq_len,
            tok_record_bytes,
            rope_theta_bits: self.runner.config.rope_theta_bits,
            rms_norm_eps_bits: self.runner.config.rms_norm_eps_bits,
        })
    }

    fn benchmark_decode(
        &mut self,
        prompt_ids: &[u32],
        gen_tokens: u32,
        warmup_ms: u32,
        min_iters: u32,
        use_graph: bool,
    ) -> Result<ModelBenchResult, String> {
        let steps = gen_tokens.max(1);
        let max_new = steps + 1;
        let num_layers = self.runner.config.num_hidden_layers as u64;
        let warmup_start = Instant::now();
        let warm_goal_ms = warmup_ms.max(150) as f64;
        let mut warmup_count = 0u32;
        while warmup_count < 2 || warmup_start.elapsed().as_secs_f64() * 1000.0 < warm_goal_ms {
            if use_graph {
                let _ = self
                    .runner
                    .generate_greedy_graphed(prompt_ids, max_new, self.use_self_spec)?;
            } else {
                let _ = self.runner.generate_greedy_eager(prompt_ids, max_new)?;
            }
            warmup_count += 1;
            if warmup_count >= 64 {
                break;
            }
        }
        let required_iters = min_iters.max(5);
        let mut iter_ms: Vec<f64> = Vec::with_capacity(required_iters as usize);
        let bench_start = Instant::now();
        while (iter_ms.len() as u32) < required_iters
            || (bench_start.elapsed().as_secs_f64() * 1000.0 < 150.0 && iter_ms.len() < 128)
        {
            let (tokens, tok_s) = if use_graph {
                self.runner
                    .generate_greedy_graphed(prompt_ids, max_new, self.use_self_spec)?
            } else {
                self.runner.generate_greedy_eager(prompt_ids, max_new)?
            };
            let decode_count = tokens.len().saturating_sub(1).max(1) as f64;
            let elapsed_ms = if tok_s > 0.0 {
                (decode_count * 1000.0) / tok_s
            } else {
                1e-6
            };
            iter_ms.push(elapsed_ms);
            let step_count = tokens.len().max(1) as u64;
            self.matrix_core_launches += num_layers * step_count;
            self.embed_gpu_launches += step_count;
        }
        let mut sorted = iter_ms.clone();
        sorted.sort_by(|left, right| left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal));
        let median_ms = sorted[sorted.len() / 2].max(1e-6);
        let mean_ms = (iter_ms.iter().sum::<f64>() / (iter_ms.len() as f64)).max(1e-6);
        Ok(ModelBenchResult {
            tok_per_sec: (steps as f64) / (median_ms / 1000.0),
            mean_tok_per_sec: (steps as f64) / (mean_ms / 1000.0),
            median_iter_ms: median_ms,
            timed_iters: iter_ms.len() as u32,
            gen_tokens: steps,
        })
    }
}

// ============================================================================
// 5. Public Top-Level `BitLockModelRunner` Handle
// ============================================================================

/// Public thread-safe full-model execution runner backed by the pure-integer Vulkan
/// `NextGenTransformerRunner`.
///
/// Used by: `crate::runtime::c_abi_exports` (`bitlock_model_runner_*`), `crate::cli`,
/// `crate::next_gen_runtime::multimodal_tests`, and `integrations/bitlock/engine_runner.py`.
/// Calls: `NextGenRunnerAdapter`.
pub struct BitLockModelRunner {
    adapter: Mutex<NextGenRunnerAdapter>,
}

impl BitLockModelRunner {
    /// Open a HuggingFace `.safetensors` directory (either unmodified `.safetensors` passthrough
    /// or BitLock quantized checkpoint) on Vulkan (`backend_pref == 0` for Auto or
    /// `BITLOCK_BACKEND_VULKAN = 3`).
    pub fn open(
        model_dir: &Path,
        backend_pref: u32,
        max_seq_len: u32,
        _vram_budget_bytes: u64,
    ) -> Result<Self, String> {
        ensure_process_rlimit_nofile_once();
        if backend_pref != 0 && backend_pref != u32::from(BITLOCK_BACKEND_VULKAN) {
            return Err(format!(
                "BitLockModelRunner supports Vulkan ({}) or Auto (0) only; got backend_pref={}",
                BITLOCK_BACKEND_VULKAN, backend_pref
            ));
        }
        let adapter = NextGenRunnerAdapter::open(model_dir, max_seq_len)?;
        Ok(Self {
            adapter: Mutex::new(adapter),
        })
    }

    /// Return the fixed `64`-byte runner metadata record.
    pub fn info(&self) -> BitLockModelRunnerInfo {
        self.adapter.lock().unwrap().info
    }

    /// Return the resolved 4-tier checkpoint sampling and special-token defaults.
    pub fn sampling_defaults(&self) -> CheckpointSamplingDefaults {
        self.adapter
            .lock()
            .unwrap()
            .runner
            .config
            .sampling_defaults
            .clone()
    }

    /// Reset all underlying runtime telemetry counters to zero.
    pub fn reset_telemetry(&self) {
        self.adapter.lock().unwrap().reset_telemetry();
    }

    /// Drop cached Vulkan decode command graphs so live runtime configuration updates (such as
    /// changing GPU Compute Units from the Web UI) take effect on the next decode step without
    /// unloading model weights or resetting conversation KV state.
    ///
    /// Used by: `crate::cli::serve::engine::BitLockServeEngine`.
    /// Calls: `NextGenTransformerRunner::invalidate_cached_decode_graphs`.
    pub fn invalidate_cached_decode_graphs(&self) {
        self.adapter
            .lock()
            .unwrap()
            .runner
            .invalidate_cached_decode_graphs();
    }

    /// Snapshot current runtime telemetry counters (`stream_sync_calls`, `scratch_unpack_launches`, etc.).
    pub fn get_telemetry(&self) -> BitLockRuntimeTelemetry {
        self.adapter.lock().unwrap().get_telemetry()
    }

    /// Execute prompt prefill and autoregressive greedy decoding (`0` intra-layer host syncs).
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        use_graph: bool,
        return_first_logits: bool,
    ) -> Result<ModelGenerateResult, String> {
        self.adapter.lock().unwrap().generate_greedy(
            prompt_ids,
            max_new_tokens,
            use_graph,
            return_first_logits,
        )
    }

    /// Measure warmed single-token decode throughput (`tok/s`) using Eager or Graph replay.
    pub fn benchmark_decode(
        &self,
        prompt_ids: &[u32],
        gen_tokens: u32,
        warmup_ms: u32,
        min_iters: u32,
        use_graph: bool,
    ) -> Result<ModelBenchResult, String> {
        self.adapter.lock().unwrap().benchmark_decode(
            prompt_ids,
            gen_tokens,
            warmup_ms,
            min_iters,
            use_graph,
        )
    }

    /// Execute prompt prefill and token-by-token streaming greedy decode (`eos_token_ids` slice,
    /// lock-free `cancel_flag`, and `on_token(tok) -> bool` callback). Calls `on_token` for every
    /// generated token (including a matching EOS token so `streamed == generated_tokens`).
    pub fn generate_greedy_stream<F>(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_greedy_stream_with_prefix(
            prompt_ids,
            0,
            max_new_tokens,
            eos_token_ids,
            use_graph,
            cancel_flag,
            on_token,
        )
    }

    /// Return `(supports_multimodal_backend, has_vlm_frontend, has_audio_frontend)`.
    pub fn multimodal_frontend_flags(&self) -> (bool, bool, bool) {
        let guard = self.adapter.lock().unwrap();
        (
            true,
            guard.runner.has_vlm_frontend(),
            guard.runner.has_audio_frontend(),
        )
    }

    /// Streaming greedy decode reusing `kv_prefix_len` tokens already populated in the KV cache.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream_with_prefix<F>(
        &self,
        prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_greedy_stream_with_prefix_and_media(
            prompt_ids,
            kv_prefix_len,
            max_new_tokens,
            eos_token_ids,
            use_graph,
            None,
            None,
            None,
            cancel_flag,
            on_token,
        )
    }

    /// Non-streaming universal generation entrypoint (pure-greedy or GPU-resident stochastic).
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampling(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        use_self_spec: Option<bool>,
        sampling: &SamplingParams,
        logit_bias: Option<&[(u32, f32)]>,
    ) -> Result<StreamGenerateResult, String> {
        self.generate_with_sampling_stream(
            prompt_ids,
            0,
            max_new_tokens,
            eos_token_ids,
            use_graph,
            use_self_spec,
            sampling,
            logit_bias,
            None,
            None,
            None,
            None,
            |_| true,
        )
    }

    /// Unified streaming generation entrypoint reusing `kv_prefix_len` cached KV tokens while
    /// seeding penalty history from `100%` of `prompt_ids`. Takes the unmodified `0`-overhead
    /// pure-greedy fast path whenever `sampling.is_pure_greedy_with_bias(has_logit_bias)`.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_sampling_stream<F>(
        &self,
        prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        use_self_spec: Option<bool>,
        sampling: &SamplingParams,
        logit_bias: Option<&[(u32, f32)]>,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        self.adapter.lock().unwrap().generate_with_sampling_stream(
            prompt_ids,
            kv_prefix_len,
            max_new_tokens,
            eos_token_ids,
            use_graph,
            use_self_spec,
            sampling,
            logit_bias,
            vlm_media,
            audio_mel,
            mrope_positions,
            cancel_flag,
            on_token,
        )
    }

    /// Streaming greedy decode reusing `kv_prefix_len` tokens with optional multimodal payloads
    /// (`vlm_media`, `audio_mel`) and dynamic 3D `M-RoPE` coordinates.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_greedy_stream_with_prefix_and_media<F>(
        &self,
        prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        vlm_media: Option<&VlmMediaInput>,
        audio_mel: Option<&AudioMelInput>,
        mrope_positions: Option<&[[u32; 3]]>,
        cancel_flag: Option<&AtomicBool>,
        on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        self.generate_with_sampling_stream(
            prompt_ids,
            kv_prefix_len,
            max_new_tokens,
            eos_token_ids,
            use_graph,
            None,
            &SamplingParams::greedy(),
            None,
            vlm_media,
            audio_mel,
            mrope_positions,
            cancel_flag,
            on_token,
        )
    }

    /// Prefill `tokens` starting at `start_kv_pos` without running decode steps, returning the
    /// greedy next token ID at the end of `tokens`.
    pub fn prefill_tokens_only(&self, tokens: &[u32], start_kv_pos: u32) -> Result<u32, String> {
        self.adapter
            .lock()
            .unwrap()
            .runner
            .prefill_prompt_from_pos(tokens, start_kv_pos)
    }

    /// Return the active dense static KV-cache geometry, or `None` for hybrid `qwen4_exp`
    /// checkpoints whose GDN/QSA state has no flat static KV cache.
    pub fn kv_cache_geometry(&self) -> Option<KvCacheGeometry> {
        self.adapter.lock().unwrap().kv_cache_geometry()
    }

    /// Bulk-gather KV cache range `[start_tok..end_tok)` into a canonical linear per-token buffer.
    pub fn gather_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let guard = self.adapter.lock().unwrap();
        if guard.runner.qwen4_state.is_some() {
            return Err(
                "gather_kv_range is unsupported for qwen4_exp hybrid GDN/QSA checkpoints (no dense static KV cache)"
                    .to_string(),
            );
        }
        guard.runner.gather_kv_range(start_tok, end_tok, dst)
    }

    /// Bulk-scatter canonical linear per-token KV bytes back into `[start_tok..end_tok)`.
    pub fn scatter_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        let guard = self.adapter.lock().unwrap();
        if guard.runner.qwen4_state.is_some() {
            return Err(
                "scatter_kv_range is unsupported for qwen4_exp hybrid GDN/QSA checkpoints (no dense static KV cache)"
                    .to_string(),
            );
        }
        guard.runner.scatter_kv_range(start_tok, end_tok, src)
    }

    /// Return whether self-speculative burst decode is currently enabled for this runner.
    pub fn use_self_spec(&self) -> bool {
        self.adapter.lock().unwrap().use_self_spec
    }

    /// Toggle self-speculative burst decode at runtime (only takes effect if the model supports it).
    pub fn set_use_self_spec(&self, enabled: bool) {
        let mut guard = self.adapter.lock().unwrap();
        guard.use_self_spec = enabled && guard.runner.resolved.supports_mode_a_speculative;
    }

    /// Return the active native KV-cache dtype name (`"bf16"`, `"fp16"`, or `"fp32"`).
    pub fn active_kv_dtype_name(&self) -> &'static str {
        let dtype_code = self
            .kv_cache_geometry()
            .map(|geom| u32::from(geom.kv_dtype))
            .unwrap_or_else(|| self.info().act_dtype);
        match dtype_code {
            code if code == u32::from(BITLOCK_DTYPE_BF16) => "bf16",
            code if code == u32::from(BITLOCK_DTYPE_F16) => "fp16",
            _ => "fp32",
        }
    }
}

#[cfg(test)]
mod tests {
    use super::classify_runner_arch_code;

    #[test]
    fn classify_runner_arch_code_covers_all_families() {
        assert_eq!(classify_runner_arch_code("llama", false, false, false, 0), 0);
        assert_eq!(classify_runner_arch_code("gpt_neox", false, false, false, 0), 1);
        assert_eq!(classify_runner_arch_code("olmoe", false, false, false, 64), 2);
        assert_eq!(classify_runner_arch_code("qwen2_vl", false, true, false, 0), 3);
        assert_eq!(classify_runner_arch_code("qwen2_audio", false, false, true, 0), 4);
        assert_eq!(classify_runner_arch_code("qwen4_exp", true, false, false, 512), 5);
        assert_eq!(classify_runner_arch_code("deepseek_v3", false, false, false, 256), 5);
        assert_eq!(classify_runner_arch_code("qwen3_moe", false, false, false, 128), 5);
    }
}
