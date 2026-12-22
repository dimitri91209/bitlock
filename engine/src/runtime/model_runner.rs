// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared backend-agnostic full-model execution engine (`engine/src/runtime/model_runner.rs`)
//! executing both unmodified `.safetensors` native baselines and compressed BitLock checkpoints
//! across Vulkan `1.3+` (`VulkanBackend`) and AMD RDNA 4 `HIP` (`HipBackend`) with zero Python
//! per-layer loops and zero intra-layer host synchronizations.
//!
//! Ordered chronologically:
//! 1. C-ABI runner metadata (`Lsi4ModelRunnerInfo`, `64` bytes).
//! 2. Architecture & checkpoint indexing (`ModelArch`, `ModelConfig`, `SafetensorsCheckpointIndex`).
//! 3. Shared `BackendRunnerOps` trait extending `GpuBackboneBackend` for backend-agnostic forward,
//!    prefill, single-token decode, reusable graph capture/replay, and benchmark execution.
//! 4. Concrete `VulkanBackend` and `HipBackend` operator handles (native raw `.safetensors` buffers
//!    and shaders/hipBLASLt with zero BitLock `Passthrough` self-comparisons; compressed BitLock
//!    zero-unpack plans with zero duplicate `VRAM` uploads on tied embeddings).
//! 5. Generic `ModelRunnerCore<B>` forward/prefill/decode/graph engine (`Llama`, `GPTNeoX`, `Olmoe`,
//!    `UniversalVlm`, `UniversalAudio`, `UniversalDiverseMoe{2d,3dFused,3dSeparate}`).
//! 6. Top-level `Lsi4ModelRunner` handle exposed to C-ABI (`c_abi_exports.rs`) and `bitlock` CLI.
//!
//! Used by: `crate::runtime::c_abi_exports`, `crate::cli`, and `engine/tests/`.
//! Calls: `crate::backends::{traits, vulkan, hip}`, `crate::common::{dtypes, float_formats,
//! gpu_abi_layout, safetensors_header}`, `crate::packaging::safetensors_io::detect_all_companions`,
//! and `crate::runtime::{plan_binder, moe_executor, conv_executor}`.

use crate::backends::hip::{
    HipBackend, HipBuffer, HIP_R_16BF, HIP_R_16F, HIP_R_32F, MC_CALL_FLAG_RAW_MODE,
};
use crate::backends::traits::{BackboneBufSlice, GpuBackboneBackend};
use crate::backends::vulkan::loader::VkBuffer;
use crate::backends::vulkan::{
    VulkanBackend, VulkanCommandGraph, VulkanDeviceBuffer, VulkanMoeExpertEntry, VulkanMoeFamily,
    VulkanMoeProjDesc, VulkanMoeSlabBuilder, VK_MOE_AUX_BIAS, VK_MOE_AUX_G_IDX,
    VK_MOE_AUX_PASSTHROUGH, VK_MOE_AUX_QZEROS, VK_MOE_AUX_SCALE, VK_MOE_DTYPE_TORCH_N1,
    VK_MOE_DTYPE_TORCH_STAGE_RNE, VK_MOE_PROJ_FLAG_ACTIVE, VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU,
    VK_MOE_PROJ_FLAG_IS_PASSTHROUGH, VK_MOE_W_BIAS_LO, VK_MOE_W_DTYPES_PK, VK_MOE_W_GROUP_SIZE_PK,
    VK_MOE_W_G_IDX_LO, VK_MOE_W_K_COLS, VK_MOE_W_M_TOTAL_ROWS, VK_MOE_W_PLANES_BYTES,
    VK_MOE_W_PLANES_LO, VK_MOE_W_PROJ_FLAGS, VK_MOE_W_POST_SCALE_EXP_FLAGS, VK_MOE_W_POST_SCALE_SIG32,
    VK_MOE_W_QZEROS_LO, VK_MOE_W_ROW_OFFSET, VK_MOE_W_SCALE2_BITS, VK_MOE_W_SCALE_CFG,
    VK_MOE_W_SCALE_COLS, VK_MOE_W_SCALE_LO,
};
use crate::codec::gpu_execution_metadata::encode_runtime_int_post_scale_sig32;
use crate::common::binary_io::{read_f32_le, read_u32_le};
use crate::common::dtypes::{
    dtype_byte_len, safetensors_dtype_to_code, LSI4_DTYPE_BF16, LSI4_DTYPE_F16, LSI4_DTYPE_F32,
    LSI4_DTYPE_F8_E4M3, LSI4_DTYPE_F8_E5M2, LSI4_DTYPE_I32, LSI4_DTYPE_I4_PACKED, LSI4_DTYPE_I8,
    LSI4_DTYPE_NVFP4, LSI4_DTYPE_U32, LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8, LSI4_DTYPE_UE4M3,
};
use crate::common::float_formats::{
    f16_bits_to_f32, f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe,
};
use crate::common::gpu_abi_layout::{
    Lsi4AuxTensors, Lsi4Conv3dShapeC, Lsi4ConvTransposeParams, Lsi4RuntimeOpts,
    RuntimeIntPrecisionTier, TensorRuntimeDesc, DESC_FLAG_HAS_BIAS, DESC_FLAG_HAS_QZEROS,
    DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_USE_24BIT_ACT_LOW, LSI4_AUX_MEM_HOST,
    LSI4_BACKEND_HIP, LSI4_BACKEND_VULKAN, LSI4_CONV_PAD_ZERO, LSI4_MEM_ALL_HIP_DEVICE,
    LSI4_MEM_ALL_HOST, LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE, LSI4_SCALE_BLOCK2D_INV,
    LSI4_SCALE_GROUP_WISE, LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW, LSI4_SCALE_SCALAR,
    LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
};
use crate::common::safetensors_header::{read_safetensors_header_from_file, TensorMeta};
use crate::packaging::safetensors_io::{detect_all_companions, CompanionInfo};
use crate::runtime::conv_executor::{derive_runtime_conv_params, Lsi4ConvPlan};
use crate::runtime::linear_executor::MEM_FLAG_HIP_N1_FAST_K2048;
use crate::runtime::moe_executor::{
    combine_vulkan_moe_families, select_raw_vulkan_moe_family, vulkan_moe_family_id,
    Bf16TwoPlaneMoeExpertEntry, Bf16TwoPlaneMoeProjWeight, Lsi4MoeExpertTriplet, Lsi4MoeExpertsPlan,
    Lsi4MoeProjInput, VulkanBf16TwoPlaneMoeExpertsPlan, VulkanMoeScratch,
};
use crate::runtime::plan_binder::{
    Lsi4EmbedPlan, Lsi4LinearPlan, Lsi4Runtime, Lsi4RuntimeTelemetry, PrecompiledLinearFast,
    RawMcHipPlan, ACT_VIEW_NONE, MC_CALL_COMPACT_MODE, MC_CALL_WRITE_ROWMAJOR_TYPED,
};
use crate::runtime::pointer_and_aux::{
    PtrLocation, ResolvedAux, COMP_SCALE_BLOCK2D_INV, COMP_SCALE_GROUP_KMAJ,
    COMP_SCALE_GROUP_ROWMAJ, COMP_SCALE_NONE, COMP_SCALE_PER_BLK16, COMP_SCALE_PER_ROW,
};
use serde_json::Value;
use std::collections::HashMap;
use std::ffi::c_void;
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

// ============================================================================
// 1. C-ABI Metadata Record & Architecture Config
// ============================================================================

/// Fixed `64`-byte C-ABI metadata record describing a loaded `Lsi4ModelRunner` instance.
///
/// Used by: `Lsi4ModelRunner::info`, `crate::runtime::c_abi_exports::lsi4_model_runner_info`,
/// and `integrations/lsi4_hf/abi.py`.
/// Calls: None (plain `#[repr(C)]` record).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct Lsi4ModelRunnerInfo {
    /// Active GPU backend code (`LSI4_BACKEND_VULKAN = 3` or `LSI4_BACKEND_HIP = 2`).
    pub active_backend: u32,
    /// Architecture code (`0=Llama, 1=GPTNeoX, 2=Olmoe, 3=UniversalVlm, 4=UniversalAudio, 5=UniversalDiverseMoe`).
    pub arch_code: u32,
    /// `1` when checkpoint uses BitLock compressed `.lsi4_desc`/`.lsi4_planes`, `0` for raw native `.safetensors`.
    pub is_bitlock_checkpoint: u32,
    /// Activation/hidden-state `LSI4_DTYPE_*` code (`BF16=1`, `F16=2`, `F32=3`).
    pub act_dtype: u32,
    /// Vocabulary size (`M` of language-model head).
    pub vocab_size: u32,
    /// Hidden width (`H`).
    pub hidden_size: u32,
    /// Number of decoder transformer layers.
    pub num_layers: u32,
    /// Maximum KV-cache sequence length allocated for this runner.
    pub max_seq_len: u32,
    /// Number of compressed BitLock zero-unpack operator plans bound (`linear + funnel + embed + moe + conv`).
    pub bitlock_plan_count: u32,
    /// Number of raw native operator bindings (`0` BitLock `Passthrough` wrapper).
    pub native_raw_op_count: u32,
    /// Total weight `VRAM` bytes uploaded/bound (excluding KV cache and activation scratch).
    pub weight_vram_bytes: u64,
    /// Total on-disk `.safetensors` checkpoint bytes across all shards.
    pub checkpoint_disk_bytes: u64,
    /// Reserved zero-initialized padding for forward ABI stability.
    pub reserved: u64,
}

const _: () = {
    use std::mem::{align_of, offset_of, size_of};
    assert!(size_of::<Lsi4ModelRunnerInfo>() == 64);
    assert!(align_of::<Lsi4ModelRunnerInfo>() == 8);
    assert!(offset_of!(Lsi4ModelRunnerInfo, active_backend) == 0);
    assert!(offset_of!(Lsi4ModelRunnerInfo, weight_vram_bytes) == 40);
    assert!(offset_of!(Lsi4ModelRunnerInfo, checkpoint_disk_bytes) == 48);
};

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
}

/// Result and telemetry returned by `Lsi4ModelRunner::generate_greedy_stream*`.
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
    /// `LSI4_DTYPE_*` (`BF16 = 1`, `F16 = 2`, `F32 = 3`).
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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum MoeLayout {
    PerExpert2d,
    Fused3d,
    Separate3d,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum ModelArch {
    Llama,
    GptNeoX,
    Olmoe,
    UniversalVlm,
    UniversalAudio,
    UniversalDiverseMoe(MoeLayout),
}

impl ModelArch {
    fn code(self) -> u32 {
        match self {
            ModelArch::Llama => 0,
            ModelArch::GptNeoX => 1,
            ModelArch::Olmoe => 2,
            ModelArch::UniversalVlm => 3,
            ModelArch::UniversalAudio => 4,
            ModelArch::UniversalDiverseMoe(_) => 5,
        }
    }
}

#[derive(Clone, Debug)]
struct ModelConfig {
    arch: ModelArch,
    act_dtype: u8,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_hidden_layers: usize,
    num_attention_heads: usize,
    num_key_value_heads: usize,
    head_dim: usize,
    rotary_dim: usize,
    max_position_embeddings: usize,
    norm_eps: f32,
    rope_theta: f32,
    use_parallel_residual: bool,
    tie_word_embeddings: bool,
    rmsnorm_cast_before_weight: bool,
    // MoE fields
    num_local_experts: usize,
    num_experts_per_tok: usize,
    norm_topk_prob: bool,
    moe_intermediate_size: usize,
    shared_expert_intermediate_size: usize,
    // VLM fields
    vision_hidden_size: usize,
    vision_intermediate_size: usize,
    vision_num_heads: usize,
    vision_image_size: usize,
    vision_patch_size: usize,
    video_temporal_patch_size: usize,
    // Audio fields
    num_mel_bins: usize,
    audio_hidden_size: usize,
    audio_intermediate_size: usize,
    audio_num_heads: usize,
    audio_conv_groups: usize,
    // Layer naming prefixes
    backbone_prefix: String,
    lm_head_prefix: String,
    embed_prefix: String,
    final_norm_prefix: String,
}

// ============================================================================
// 2. Safetensors Checkpoint Index & Companion Materialization
// ============================================================================

#[derive(Clone)]
struct ShardTensorLoc {
    file_path: PathBuf,
    data_start: u64,
    byte_len: usize,
    meta: TensorMeta,
}

struct SafetensorsCheckpointIndex {
    dir: PathBuf,
    config_json: Value,
    tensors: HashMap<String, ShardTensorLoc>,
    companions: HashMap<String, CompanionInfo>,
    is_bitlock: bool,
    total_disk_bytes: u64,
}

impl SafetensorsCheckpointIndex {
    fn open(model_dir: &Path) -> Result<Self, String> {
        let cfg_path = model_dir.join("config.json");
        let cfg_str = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed to read {}: {}", cfg_path.display(), e))?;
        let config_json: Value = serde_json::from_str(&cfg_str)
            .map_err(|e| format!("failed to parse {}: {}", cfg_path.display(), e))?;

        let mut shard_paths: Vec<PathBuf> = Vec::new();
        let index_path = model_dir.join("model.safetensors.index.json");
        if index_path.exists() {
            let idx_str = fs::read_to_string(&index_path)
                .map_err(|e| format!("failed to read {}: {}", index_path.display(), e))?;
            let idx_val: Value = serde_json::from_str(&idx_str)
                .map_err(|e| format!("failed to parse {}: {}", index_path.display(), e))?;
            let mut seen = std::collections::BTreeSet::new();
            if let Some(wmap) = idx_val.get("weight_map").and_then(|v| v.as_object()) {
                for v in wmap.values() {
                    if let Some(fname) = v.as_str() {
                        seen.insert(fname.to_string());
                    }
                }
            }
            for fname in seen {
                shard_paths.push(model_dir.join(fname));
            }
        }
        if shard_paths.is_empty() {
            let entries = fs::read_dir(model_dir)
                .map_err(|e| format!("failed to list {}: {}", model_dir.display(), e))?;
            for entry in entries.flatten() {
                let p = entry.path();
                if p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                    shard_paths.push(p);
                }
            }
            shard_paths.sort();
        }
        if shard_paths.is_empty() {
            return Err(format!("no .safetensors shards found in {}", model_dir.display()));
        }

        let mut tensors = HashMap::new();
        let mut all_metas = Vec::new();
        let mut total_disk_bytes = 0u64;
        for sp in &shard_paths {
            let file_len = fs::metadata(sp)
                .map_err(|e| format!("stat {} failed: {}", sp.display(), e))?
                .len();
            total_disk_bytes = total_disk_bytes.saturating_add(file_len);
            let (hlen_usize, _hdr_raw, metas, _metadata) =
                read_safetensors_header_from_file(sp)?;
            let data_base = 8u64 + (hlen_usize as u64);
            for m in metas {
                let byte_len = m.data_end.saturating_sub(m.data_start) as usize;
                let data_start = data_base + m.data_start;
                all_metas.push(m.clone());
                tensors.insert(
                    m.name.clone(),
                    ShardTensorLoc {
                        file_path: sp.clone(),
                        data_start,
                        byte_len,
                        meta: m,
                    },
                );
            }
        }

        let quant_method = config_json
            .get("quantization_config")
            .and_then(|q| q.get("quant_method"))
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let is_bitlock = quant_method.eq_ignore_ascii_case("lsi4")
            || tensors.keys().any(|k| k.ends_with(".lsi4_desc"));

        let companions = detect_all_companions(&all_metas, Some(&config_json));
        Ok(Self {
            dir: model_dir.to_path_buf(),
            config_json,
            tensors,
            companions,
            is_bitlock,
            total_disk_bytes,
        })
    }

    fn has_tensor(&self, name: &str) -> bool {
        self.tensors.contains_key(name)
    }

    fn get_loc(&self, name: &str) -> Option<&ShardTensorLoc> {
        self.tensors.get(name)
    }

    fn read_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let loc = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}' in {}", name, self.dir.display()))?;
        let mut f = File::open(&loc.file_path)
            .map_err(|e| format!("open {} failed: {}", loc.file_path.display(), e))?;
        f.seek(SeekFrom::Start(loc.data_start))
            .map_err(|e| format!("seek {} failed: {}", loc.file_path.display(), e))?;
        let mut buf = vec![0u8; loc.byte_len];
        f.read_exact(&mut buf)
            .map_err(|e| format!("read '{}' ({} bytes) failed: {}", name, loc.byte_len, e))?;
        Ok(buf)
    }

    fn read_desc(&self, desc_name: &str) -> Result<TensorRuntimeDesc, String> {
        let raw = self.read_bytes(desc_name)?;
        if raw.len() != std::mem::size_of::<TensorRuntimeDesc>() {
            return Err(format!(
                "invalid TensorRuntimeDesc byte length {} for '{}'",
                raw.len(),
                desc_name
            ));
        }
        let mut desc = TensorRuntimeDesc::default();
        unsafe {
            ptr::copy_nonoverlapping(
                raw.as_ptr(),
                (&mut desc as *mut TensorRuntimeDesc) as *mut u8,
                std::mem::size_of::<TensorRuntimeDesc>(),
            );
        }
        Ok(desc)
    }

    fn parse_config(&self) -> Result<ModelConfig, String> {
        let cfg = &self.config_json;
        let model_type = cfg
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let arch_str = cfg
            .get("architectures")
            .and_then(|a| a.as_array())
            .and_then(|arr| arr.first())
            .and_then(|v| v.as_str())
            .unwrap_or("");

        let arch = if model_type == "gpt_neox" || arch_str.contains("GPTNeoX") {
            ModelArch::GptNeoX
        } else if model_type == "olmoe"
            || model_type == "qwen3_moe"
            || arch_str.contains("Olmoe")
            || arch_str.contains("Qwen3Moe")
        {
            ModelArch::Olmoe
        } else if model_type == "universal_vlm" || arch_str.contains("UniversalVlm") {
            ModelArch::UniversalVlm
        } else if model_type == "universal_audio" || arch_str.contains("UniversalAudio") {
            ModelArch::UniversalAudio
        } else if model_type.starts_with("universal_diverse_moe")
            || arch_str.contains("UniversalDiverseMoe")
        {
            let layout_s = cfg
                .get("moe_layout")
                .and_then(|v| v.as_str())
                .unwrap_or("");
            let layout = if layout_s == "per_expert_2d" || arch_str.contains("2d") {
                MoeLayout::PerExpert2d
            } else if layout_s == "separate_3d" || arch_str.contains("3dSeparate") {
                MoeLayout::Separate3d
            } else {
                MoeLayout::Fused3d
            };
            ModelArch::UniversalDiverseMoe(layout)
        } else {
            ModelArch::Llama
        };

        let text_cfg = if matches!(arch, ModelArch::UniversalVlm) {
            cfg.get("text_config").unwrap_or(cfg)
        } else {
            cfg
        };

        let get_usize = |v: &Value, k: &str, def: usize| -> usize {
            v.get(k).and_then(|x| x.as_u64()).map(|u| u as usize).unwrap_or(def)
        };
        let get_f32 = |v: &Value, k: &str, def: f32| -> f32 {
            v.get(k).and_then(|x| x.as_f64()).map(|f| f as f32).unwrap_or(def)
        };

        let hidden_size = get_usize(text_cfg, "hidden_size", 2048);
        let intermediate_size = get_usize(text_cfg, "intermediate_size", hidden_size * 4);
        let num_hidden_layers = get_usize(text_cfg, "num_hidden_layers", 1);
        let num_attention_heads = get_usize(text_cfg, "num_attention_heads", 16);
        let num_key_value_heads =
            get_usize(text_cfg, "num_key_value_heads", num_attention_heads);
        let head_dim = get_usize(text_cfg, "head_dim", hidden_size / num_attention_heads.max(1));
        let rotary_pct = get_f32(text_cfg, "rotary_pct", 1.0);
        let rotary_dim = if matches!(arch, ModelArch::GptNeoX) {
            ((head_dim as f32) * rotary_pct).round() as usize
        } else {
            head_dim
        };
        let vocab_size = get_usize(text_cfg, "vocab_size", 32000);
        let max_position_embeddings = get_usize(text_cfg, "max_position_embeddings", 2048);
        let norm_eps = if matches!(arch, ModelArch::GptNeoX) {
            get_f32(text_cfg, "layer_norm_eps", 1e-5)
        } else {
            get_f32(text_cfg, "rms_norm_eps", 1e-5)
        };
        let rope_theta = text_cfg
            .get("rope_theta")
            .and_then(|x| x.as_f64())
            .or_else(|| {
                text_cfg
                    .get("rope_parameters")
                    .and_then(|p| p.get("rope_theta"))
                    .and_then(|x| x.as_f64())
            })
            .or_else(|| {
                text_cfg
                    .get("rotary_emb_base")
                    .and_then(|x| x.as_f64())
            })
            .map(|f| f as f32)
            .unwrap_or(10000.0);
        let use_parallel_residual = text_cfg
            .get("use_parallel_residual")
            .and_then(|x| x.as_bool())
            .unwrap_or(matches!(arch, ModelArch::GptNeoX));
        let tie_word_embeddings = text_cfg
            .get("tie_word_embeddings")
            .and_then(|x| x.as_bool())
            .or_else(|| cfg.get("tie_word_embeddings").and_then(|x| x.as_bool()))
            .unwrap_or(matches!(
                arch,
                ModelArch::UniversalVlm | ModelArch::UniversalAudio | ModelArch::UniversalDiverseMoe(_)
            ));

        let (backbone_prefix, embed_prefix, final_norm_prefix, lm_head_prefix) = match arch {
            ModelArch::GptNeoX => (
                "gpt_neox".to_string(),
                "gpt_neox.embed_in".to_string(),
                "gpt_neox.final_layer_norm".to_string(),
                "embed_out".to_string(),
            ),
            ModelArch::UniversalVlm => (
                "language_model.model".to_string(),
                "language_model.model.embed_tokens".to_string(),
                "language_model.model.norm".to_string(),
                "language_model.lm_head".to_string(),
            ),
            ModelArch::UniversalAudio => (
                "model.decoder".to_string(),
                "model.decoder.embed_tokens".to_string(),
                "model.decoder.norm".to_string(),
                "proj_out".to_string(),
            ),
            _ => (
                "model".to_string(),
                "model.embed_tokens".to_string(),
                "model.norm".to_string(),
                "lm_head".to_string(),
            ),
        };

        // Infer exact activation/hidden dtype from actual embed_tokens or norm weight in checkpoint.
        let mut act_dtype = 0u8;
        for cand_desc in [
            format!("{}.weight.lsi4_desc", embed_prefix),
            format!("{}.lsi4_desc", embed_prefix),
        ] {
            if self.has_tensor(&cand_desc) {
                if let Ok(d) = self.read_desc(&cand_desc) {
                    if matches!(d.native_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32) {
                        act_dtype = d.native_dtype;
                        break;
                    }
                }
            }
        }
        let embed_w_k = format!("{}.weight", embed_prefix);
        let norm_w_k = format!("{}.weight", final_norm_prefix);
        if act_dtype == 0 {
            if let Some(loc) = self.get_loc(&embed_w_k).or_else(|| self.get_loc(&norm_w_k)) {
                let dt = safetensors_dtype_to_code(&loc.meta.dtype);
                if matches!(dt, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32) {
                    act_dtype = dt;
                }
            }
        }
        if act_dtype == 0 {
            let td = text_cfg
                .get("torch_dtype")
                .or_else(|| text_cfg.get("dtype"))
                .or_else(|| cfg.get("torch_dtype"))
                .or_else(|| cfg.get("dtype"))
                .and_then(|v| v.as_str())
                .unwrap_or("bfloat16");
            act_dtype = match td {
                "float16" | "F16" => LSI4_DTYPE_F16,
                "float32" | "F32" => LSI4_DTYPE_F32,
                _ => LSI4_DTYPE_BF16,
            };
        }

        let num_local_experts = get_usize(
            text_cfg,
            "num_experts",
            get_usize(text_cfg, "num_local_experts", 0),
        );
        let num_experts_per_tok = get_usize(text_cfg, "num_experts_per_tok", 2);
        let norm_topk_prob = text_cfg
            .get("norm_topk_prob")
            .and_then(|v| v.as_bool())
            .unwrap_or(matches!(arch, ModelArch::UniversalDiverseMoe(_)));
        let moe_intermediate_size =
            get_usize(text_cfg, "moe_intermediate_size", intermediate_size);
        let shared_expert_intermediate_size =
            get_usize(text_cfg, "shared_expert_intermediate_size", 0);

        Ok(ModelConfig {
            arch,
            act_dtype,
            vocab_size,
            hidden_size,
            intermediate_size,
            num_hidden_layers,
            num_attention_heads,
            num_key_value_heads,
            head_dim,
            rotary_dim,
            max_position_embeddings,
            norm_eps,
            rope_theta,
            use_parallel_residual,
            tie_word_embeddings,
            rmsnorm_cast_before_weight: matches!(arch, ModelArch::Llama | ModelArch::Olmoe),
            num_local_experts,
            num_experts_per_tok,
            norm_topk_prob,
            moe_intermediate_size,
            shared_expert_intermediate_size,
            vision_hidden_size: get_usize(cfg, "vision_hidden_size", 1152),
            vision_intermediate_size: get_usize(cfg, "vision_intermediate_size", 4304),
            vision_num_heads: get_usize(cfg, "vision_num_heads", 16),
            vision_image_size: get_usize(cfg, "vision_image_size", 56),
            vision_patch_size: get_usize(cfg, "vision_patch_size", 14),
            video_temporal_patch_size: get_usize(cfg, "video_temporal_patch_size", 2),
            num_mel_bins: get_usize(cfg, "num_mel_bins", 80),
            audio_hidden_size: get_usize(cfg, "audio_hidden_size", 512),
            audio_intermediate_size: get_usize(cfg, "audio_intermediate_size", 1024),
            audio_num_heads: get_usize(cfg, "audio_num_heads", 8),
            audio_conv_groups: get_usize(cfg, "audio_conv_groups", 16),
            backbone_prefix,
            lm_head_prefix,
            embed_prefix,
            final_norm_prefix,
        })
    }
}

/// Owned host companion tensors materialized once during model load (dropped immediately after
/// GPU upload / plan binding completes).
#[derive(Default)]
struct LoadedHostAux {
    scale_bytes: Option<Vec<u8>>,
    scale_dtype: u8,
    scale_mode: u8,
    scale_rows: usize,
    scale_cols: usize,
    group_size: u32,
    block_k: u32,
    block_n: u32,
    tensor_scale_secondary: f32,
    qzeros_bytes: Option<Vec<u8>>,
    zero_dtype: u8,
    g_idx_bytes: Option<Vec<u8>>,
    bias_bytes: Option<Vec<u8>>,
    bias_dtype: u8,
    gptq_k_major: bool,
    gptq_v1_plus_one: bool,
}

impl LoadedHostAux {
    #[inline]
    fn bf16_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn read_scalar_f32(bytes: &[u8], dtype: u8) -> f32 {
        match dtype {
            LSI4_DTYPE_F32 if bytes.len() >= 4 => read_f32_le(bytes, 0),
            LSI4_DTYPE_BF16 if bytes.len() >= 2 => {
                Self::bf16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
            }
            LSI4_DTYPE_F16 if bytes.len() >= 2 => {
                f16_bits_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]))
            }
            _ => 1.0,
        }
    }

    fn from_index(
        idx: &SafetensorsCheckpointIndex,
        primary_weight_name: &str,
        prefix: &str,
        m_rows: usize,
        k_cols: usize,
        native_dtype: u8,
        gptq_k_major: bool,
    ) -> Result<Self, String> {
        let mut out = Self {
            tensor_scale_secondary: 1.0,
            gptq_k_major,
            ..Default::default()
        };

        let cinfo = idx.companions.get(primary_weight_name).cloned().unwrap_or_default();
        let bias_key = cinfo
            .bias_name
            .clone()
            .unwrap_or_else(|| format!("{}.bias", prefix));
        if let Some(bloc) = idx.get_loc(&bias_key) {
            out.bias_dtype = safetensors_dtype_to_code(&bloc.meta.dtype);
            out.bias_bytes = Some(idx.read_bytes(&bias_key)?);
        }

        // Secondary global tensor scale (NVFP4 weight_global_scale or weight_scale_2)
        let s2_candidates = [
            cinfo.weight_scale_2_name.clone(),
            Some(format!("{}.weight_scale_2", prefix)),
            Some(format!("{}.weight_global_scale", prefix)),
        ];
        for cand in s2_candidates.into_iter().flatten() {
            if let Some(sloc) = idx.get_loc(&cand) {
                let sbytes = idx.read_bytes(&cand)?;
                let sdt = safetensors_dtype_to_code(&sloc.meta.dtype);
                let raw_s2 = Self::read_scalar_f32(&sbytes, sdt);
                let is_inv = cand.ends_with(".weight_global_scale") || cinfo.weight_scale_2_is_inv;
                out.tensor_scale_secondary = if is_inv && raw_s2 != 0.0 {
                    (1.0f64 / (raw_s2 as f64)) as f32
                } else {
                    raw_s2
                };
                break;
            }
        }

        // Primary scale tensor (weight_scale_inv, weight_scale, scales)
        let scale_inv_key = cinfo
            .weight_scale_inv_name
            .clone()
            .unwrap_or_else(|| format!("{}.weight_scale_inv", prefix));
        let scale_key = cinfo
            .weight_scale_name
            .clone()
            .or_else(|| {
                let k1 = format!("{}.weight_scale", prefix);
                if idx.has_tensor(&k1) {
                    Some(k1)
                } else {
                    let k2 = format!("{}.scales", prefix);
                    if idx.has_tensor(&k2) {
                        Some(k2)
                    } else {
                        None
                    }
                }
            });

        if let Some(iloc) = idx.get_loc(&scale_inv_key) {
            let sbytes = idx.read_bytes(&scale_inv_key)?;
            out.scale_dtype = safetensors_dtype_to_code(&iloc.meta.dtype);
            let sshape = &iloc.meta.shape;
            if sshape.len() == 2 && sshape[0] > 0 && sshape[1] > 0 {
                out.scale_mode = LSI4_SCALE_BLOCK2D_INV;
                out.block_n = m_rows.div_ceil(sshape[0]) as u32;
                out.block_k = k_cols.div_ceil(sshape[1]) as u32;
                out.scale_rows = sshape[0];
                out.scale_cols = sshape[1];
                out.scale_bytes = Some(sbytes);
            } else {
                out.scale_mode = LSI4_SCALE_SCALAR;
                out.tensor_scale_secondary *= Self::read_scalar_f32(&sbytes, out.scale_dtype);
            }
        } else if let Some(sk) = scale_key {
            if let Some(sloc) = idx.get_loc(&sk) {
                let sbytes = idx.read_bytes(&sk)?;
                let mut sdt = safetensors_dtype_to_code(&sloc.meta.dtype);
                if native_dtype == LSI4_DTYPE_NVFP4
                    && matches!(sdt, LSI4_DTYPE_U8 | LSI4_DTYPE_F8_E4M3 | LSI4_DTYPE_UE4M3)
                {
                    sdt = LSI4_DTYPE_UE4M3;
                }
                out.scale_dtype = sdt;
                let sshape = &sloc.meta.shape;
                let total_el: usize = sshape.iter().product();
                if total_el <= 1 {
                    out.scale_mode = LSI4_SCALE_SCALAR;
                    out.tensor_scale_secondary *= Self::read_scalar_f32(&sbytes, sdt);
                } else if native_dtype == LSI4_DTYPE_NVFP4
                    || (sshape.len() == 2 && sshape[0] == m_rows && sshape[1] * 16 == k_cols)
                {
                    out.scale_mode = LSI4_SCALE_PER_BLK16;
                    out.group_size = 16;
                    out.scale_rows = m_rows;
                    out.scale_cols = k_cols / 16;
                    out.scale_bytes = Some(sbytes);
                } else if (sshape.len() == 1 && sshape[0] == m_rows)
                    || (sshape.len() == 2 && sshape[0] == m_rows && sshape[1] == 1)
                {
                    out.scale_mode = LSI4_SCALE_PER_ROW;
                    out.scale_rows = m_rows;
                    out.scale_cols = 1;
                    out.scale_bytes = Some(sbytes);
                } else if sshape.len() == 2 {
                    out.scale_mode = LSI4_SCALE_GROUP_WISE;
                    let g_cnt = if sshape[1] == m_rows {
                        sshape[0]
                    } else {
                        sshape[1]
                    };
                    out.group_size = if cinfo.group_size > 0 {
                        cinfo.group_size
                    } else {
                        (k_cols / g_cnt.max(1)) as u32
                    };
                    out.scale_rows = sshape[0];
                    out.scale_cols = sshape[1];
                    out.scale_bytes = Some(sbytes);
                }
            }
        }

        let qz_key = cinfo
            .qzeros_name
            .clone()
            .unwrap_or_else(|| format!("{}.qzeros", prefix));
        if let Some(qloc) = idx.get_loc(&qz_key) {
            out.zero_dtype = safetensors_dtype_to_code(&qloc.meta.dtype);
            out.qzeros_bytes = Some(idx.read_bytes(&qz_key)?);
            let qm = idx
                .config_json
                .get("quantization_config")
                .and_then(|q| q.get("quant_method"))
                .and_then(|s| s.as_str())
                .unwrap_or("");
            let is_v2 = idx
                .config_json
                .get("quantization_config")
                .and_then(|q| q.get("checkpoint_format"))
                .and_then(|s| s.as_str())
                .is_some_and(|s| s.eq_ignore_ascii_case("gptq_v2"));
            out.gptq_v1_plus_one =
                (qm.eq_ignore_ascii_case("gptq") || gptq_k_major) && !is_v2;
        }

        let gi_key = cinfo
            .g_idx_name
            .clone()
            .unwrap_or_else(|| format!("{}.g_idx", prefix));
        if idx.has_tensor(&gi_key) {
            out.g_idx_bytes = Some(idx.read_bytes(&gi_key)?);
        }

        Ok(out)
    }

    fn to_lsi4_aux(&self) -> Lsi4AuxTensors {
        let mut aux = Lsi4AuxTensors::default();
        aux.aux_mem_flags = LSI4_AUX_MEM_HOST;
        aux.scale_kind = self.scale_mode as u8;
        aux.group_size = self.group_size;
        aux.scale_rows = self.scale_rows as u32;
        aux.scale_cols = self.scale_cols as u32;
        aux.scale_inv_block_n = self.block_n as u16;
        aux.scale_inv_block_k = self.block_k as u16;
        if let Some(ref b) = self.scale_bytes {
            aux.weight_scale_ptr = b.as_ptr() as *const c_void;
            aux.scale_dtype = self.scale_dtype;
        }
        if (self.tensor_scale_secondary - 1.0).abs() > 0.0 {
            aux.weight_scale_2_ptr = (&self.tensor_scale_secondary as *const f32) as *const c_void;
        }
        if let Some(ref b) = self.qzeros_bytes {
            aux.qzeros_ptr = b.as_ptr() as *const c_void;
            aux.zero_dtype = self.zero_dtype;
        }
        if let Some(ref b) = self.g_idx_bytes {
            aux.g_idx_ptr = b.as_ptr() as *const c_void;
        }
        if let Some(ref b) = self.bias_bytes {
            aux.bias_ptr = b.as_ptr() as *const c_void;
            aux.bias_dtype = self.bias_dtype;
        }
        aux
    }

    fn has_any(&self) -> bool {
        self.scale_bytes.is_some()
            || self.qzeros_bytes.is_some()
            || self.g_idx_bytes.is_some()
            || self.bias_bytes.is_some()
            || (self.tensor_scale_secondary - 1.0).abs() > 0.0
            || self.gptq_k_major
            || self.gptq_v1_plus_one
    }

    fn to_vk_scale_cfg(&self, m_rows: usize) -> (u32, u32, u32, bool) {
        let comp_mode: u32 = match self.scale_mode {
            LSI4_SCALE_PER_ROW => COMP_SCALE_PER_ROW,
            LSI4_SCALE_PER_BLK16 => COMP_SCALE_PER_BLK16,
            LSI4_SCALE_BLOCK2D_INV => COMP_SCALE_BLOCK2D_INV,
            LSI4_SCALE_GROUP_WISE => {
                if self.gptq_k_major {
                    COMP_SCALE_GROUP_KMAJ
                } else {
                    COMP_SCALE_GROUP_ROWMAJ
                }
            }
            _ => COMP_SCALE_NONE,
        };
        let eff_zero_dtype =
            if matches!(self.zero_dtype, LSI4_DTYPE_I32 | LSI4_DTYPE_U32) && (m_rows % 8 == 0) {
                LSI4_DTYPE_U4_PACKED
            } else {
                self.zero_dtype
            };
        let scale_cfg = (self.scale_dtype as u32)
            | ((eff_zero_dtype as u32) << 8)
            | ((comp_mode & 0xFF) << 16)
            | (if self.gptq_v1_plus_one { 1u32 << 24 } else { 0 });
        let group_size_pk = if comp_mode == COMP_SCALE_BLOCK2D_INV {
            (self.block_k & 0xFFFF) | ((self.block_n & 0xFFFF) << 16)
        } else {
            self.group_size & 0xFFFF
        };
        let use_u128 = self.scale_bytes.is_some()
            && !matches!(
                comp_mode,
                COMP_SCALE_NONE
                    | COMP_SCALE_PER_ROW
                    | COMP_SCALE_GROUP_KMAJ
                    | COMP_SCALE_GROUP_ROWMAJ
            );
        (scale_cfg, group_size_pk, self.scale_cols as u32, use_u128)
    }
}

/// Repack AutoGPTQ `[K/8, M]` `i32` `qweight` into row-major `[M, K/2]` `U4_PACKED` in original
/// `0..K` column order (matching `plan_binder.rs` and `gptq_k_major` kernels).
fn repack_gptq_qweight_to_rowmajor_u4(raw_host: &[u8], m: usize, k: usize) -> Result<Vec<u8>, String> {
    if m % 8 != 0 || k % 8 != 0 || raw_host.len() < (m * k) / 2 {
        return Err(format!(
            "invalid AutoGPTQ qweight shape ({}x{}) or byte len {}",
            m,
            k,
            raw_host.len()
        ));
    }
    let mut repacked = vec![0u8; (m * k) / 2];
    for r in 0..m {
        let row_off = r * (k / 2);
        for col in 0..k {
            let w = read_u32_le(raw_host, (col >> 3) * m + r);
            let nib = ((w >> ((col & 7) * 4)) & 0xF) as u8;
            let dst = row_off + (col >> 1);
            if (col & 1) == 0 {
                repacked[dst] |= nib;
            } else {
                repacked[dst] |= nib << 4;
            }
        }
    }
    Ok(repacked)
}

/// Inspect a raw (non-BitLock) linear prefix inside `idx`, returning
/// `(primary_tensor_name, m_rows, k_cols, native_dtype, gptq_k_major)`.
fn resolve_raw_linear_meta(
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
) -> Result<(String, usize, usize, u8, bool), String> {
    let qw_name = format!("{}.qweight", prefix);
    if let Some(loc) = idx.get_loc(&qw_name) {
        if loc.meta.shape.len() != 2 {
            return Err(format!("expected 2D qweight at '{}'", qw_name));
        }
        let k = loc.meta.shape[0] * 8;
        let m = loc.meta.shape[1];
        return Ok((qw_name, m, k, LSI4_DTYPE_U4_PACKED, true));
    }
    let wp_name = format!("{}.weight_packed", prefix);
    if let Some(loc) = idx.get_loc(&wp_name) {
        if loc.meta.shape.len() != 2 {
            return Err(format!("expected 2D weight_packed at '{}'", wp_name));
        }
        let m = loc.meta.shape[0];
        let k = loc.meta.shape[1] * 2;
        let is_nvfp4 = idx
            .companions
            .get(&wp_name)
            .is_some_and(|c| c.is_nvfp4)
            || idx.has_tensor(&format!("{}.weight_global_scale", prefix));
        let dt = if is_nvfp4 {
            LSI4_DTYPE_NVFP4
        } else {
            LSI4_DTYPE_U4_PACKED
        };
        return Ok((wp_name, m, k, dt, false));
    }
    let w_name = format!("{}.weight", prefix);
    if let Some(loc) = idx.get_loc(&w_name) {
        if loc.meta.shape.len() < 2 {
            return Err(format!("expected >=2D weight at '{}'", w_name));
        }
        let m = loc.meta.shape[0];
        let k: usize = loc.meta.shape[1..].iter().product();
        let mut dt = safetensors_dtype_to_code(&loc.meta.dtype);
        if dt == LSI4_DTYPE_U8 && idx.companions.get(&w_name).is_some_and(|c| c.is_nvfp4) {
            dt = LSI4_DTYPE_NVFP4;
            return Ok((w_name, m, k * 2, dt, false));
        }
        return Ok((w_name, m, k, dt, false));
    }
    Err(format!("missing weight tensor for prefix '{}'", prefix))
}

/// Convert host byte slice (`BF16`/`F16`/`F32`) to `Vec<f32>`.
fn decode_host_f32_vec(bytes: &[u8], dtype: u8, count: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(count);
    match dtype {
        LSI4_DTYPE_F32 => {
            for i in 0..count {
                out.push(read_f32_le(bytes, i));
            }
        }
        LSI4_DTYPE_BF16 => {
            for i in 0..count {
                let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out.push(f32::from_bits((b as u32) << 16));
            }
        }
        LSI4_DTYPE_F16 => {
            for i in 0..count {
                let b = u16::from_le_bytes([bytes[i * 2], bytes[i * 2 + 1]]);
                out.push(f16_bits_to_f32(b));
            }
        }
        _ => out.resize(count, 0.0),
    }
    out
}

/// Encode `f32` values into target `LSI4_DTYPE_*` (`BF16`/`F16`/`F32`) host bytes.
fn encode_host_f32_to_dtype(vals: &[f32], dtype: u8) -> Vec<u8> {
    match dtype {
        LSI4_DTYPE_F32 => bytemuck::cast_slice(vals).to_vec(),
        LSI4_DTYPE_BF16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
            }
            out
        }
        LSI4_DTYPE_F16 => {
            let mut out = Vec::with_capacity(vals.len() * 2);
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits_rne_safe(v).to_le_bytes());
            }
            out
        }
        _ => bytemuck::cast_slice(vals).to_vec(),
    }
}

// ============================================================================
// 3. Shared Backend-Agnostic Runner Operator Trait
// ============================================================================

/// Internal extension of `GpuBackboneBackend` unifying BitLock and NativeRaw operator recording
/// across Vulkan (`VulkanCommandGraph`) and HIP (`HipBackboneRecorder`) so 100% of the model
/// forward, prefill, KV-cache, decode, graph capture/replay, and benchmark logic lives once.
trait BackendRunnerOps: GpuBackboneBackend + Sized {
    type LinearOp;
    type EmbedOp;
    type MoeOp;
    type ConvOp;

    fn backend_code(&self) -> u32;

    fn load_linear(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        sibling_tag: u32,
        stats: &mut LoadStats,
    ) -> Result<Self::LinearOp, String>;

    fn load_embed_and_tied_head(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        embed_prefix: &str,
        head_prefix: &str,
        tied: bool,
        stats: &mut LoadStats,
    ) -> Result<(Self::EmbedOp, Self::LinearOp), String>;

    fn load_moe_experts(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        experts_prefix: &str,
        arch: ModelArch,
        num_experts: usize,
        inter_dim: usize,
        hidden_dim: usize,
        stats: &mut LoadStats,
    ) -> Result<Self::MoeOp, String>;

    fn load_conv(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        shape_template: &Lsi4Conv3dShapeC,
        stats: &mut LoadStats,
    ) -> Result<Self::ConvOp, String>;

    #[allow(clippy::too_many_arguments)]
    fn record_linear(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String>;

    /// Record a batch of sibling linear projections (`Q+K+V` or `gate+up`) sharing one activation
    /// input `x`. Callers follow this call with `record_barrier(rec)` (so backends may omit a
    /// duplicate trailing compute barrier). Default falls back to sequential `record_linear` or
    /// `record_linear_prefill`.
    #[allow(clippy::too_many_arguments)]
    fn record_linear_batch_shared_x(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        pairs: &[(&Self::LinearOp, BackboneBufSlice)],
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        use_prefill_gemm: bool,
    ) -> Result<(), String> {
        for &(op, y) in pairs {
            if use_prefill_gemm {
                self.record_linear_prefill(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)?;
            } else {
                self.record_linear(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)?;
            }
        }
        Ok(())
    }

    fn supports_bf16_plane_a_draft(&self, _op: &Self::LinearOp) -> bool {
        false
    }

    fn prefers_bf16_self_spec_default(&self, _op: &Self::LinearOp) -> bool {
        false
    }

    fn allows_speculative_15tok_stack(&self, op: &Self::LinearOp) -> bool {
        self.prefers_bf16_self_spec_default(op)
    }

    fn supports_batch8_exact_verify(&self, _op: &Self::LinearOp) -> bool {
        false
    }

    #[allow(clippy::too_many_arguments)]
    fn record_linear_draft(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_linear(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_linear_prefill(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_linear(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_embed(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::EmbedOp,
        ids: BackboneBufSlice,
        id_dtype: u8,
        y: BackboneBufSlice,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String>;

    #[allow(clippy::too_many_arguments)]
    fn record_moe_experts(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::MoeOp,
        x: BackboneBufSlice,
        top_ids: BackboneBufSlice,
        top_w: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        torch_stage_rne: bool,
    ) -> Result<(), String>;

    #[allow(clippy::too_many_arguments)]
    fn record_conv(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::ConvOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        shape: &Lsi4Conv3dShapeC,
        act_dtype: u8,
        out_dtype: u8,
    ) -> Result<(), String>;

    fn record_matrix_transpose(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        rows: u32,
        cols: u32,
        elem_bytes: u32,
    ) -> Result<(), String>;

    /// Record in-place residual `add2` (`residual_inout += delta`) fused with `RMSNorm` into `out`
    /// (`1` launch on Vulkan via `backbone_add2_rmsnorm`; `2`-launch fallback on HIP).
    #[allow(clippy::too_many_arguments)]
    fn record_add2_rmsnorm(
        &self,
        rec: &mut Self::Recorder,
        residual_inout: BackboneBufSlice,
        delta: BackboneBufSlice,
        weight: BackboneBufSlice,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        let dt_pk4 = (in_dtype as u32)
            | ((in_dtype as u32) << 8)
            | ((in_dtype as u32) << 16)
            | ((in_dtype as u32) << 24);
        self.record_elem_residual_and_fusion(
            rec,
            residual_inout,
            Some(delta),
            None,
            residual_inout,
            0,
            n_rows * d_cols,
            0,
            0,
            0,
            dt_pk4,
            0,
            0,
            0,
            1.0,
            1.0,
        )?;
        self.record_barrier(rec);
        self.record_rmsnorm(
            rec,
            residual_inout,
            weight,
            out,
            n_rows,
            d_cols,
            in_dtype,
            w_dtype,
            out_dtype,
            flags,
            eps,
            row_stride,
        )
    }
}

#[derive(Default)]
struct LoadStats {
    bitlock_plans: u32,
    native_raw_ops: u32,
    weight_vram_bytes: u64,
}

// ============================================================================
// 4. Concrete VulkanBackend Operator Implementations (Zero ROCm/HIP)
// ============================================================================

struct NativeRawVkLinear {
    w_buf: Arc<VulkanDeviceBuffer>,
    scale_buf: Option<VulkanDeviceBuffer>,
    qzeros_buf: Option<VulkanDeviceBuffer>,
    g_idx_buf: Option<VulkanDeviceBuffer>,
    bias_buf: Option<VulkanDeviceBuffer>,
    bias_dtype: u8,
    native_dtype: u8,
    tensor_scale_secondary: f32,
    m: u32,
    k: u32,
    scale_cfg: u32,
    group_size_pk: u32,
    scale_cols: u32,
    use_u128_companion: bool,
}

impl NativeRawVkLinear {
    #[allow(clippy::too_many_arguments)]
    fn record_into_graph(
        &self,
        vk: &VulkanBackend,
        graph: &mut VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        self.record_into_graph_ex(vk, graph, x_bind, y_bind, act_d, out_d, n_tokens, false)
    }

    #[allow(clippy::too_many_arguments)]
    fn record_into_graph_ex(
        &self,
        vk: &VulkanBackend,
        graph: &mut VulkanCommandGraph,
        x_bind: (VkBuffer, u64, u64),
        y_bind: (VkBuffer, u64, u64),
        act_d: u8,
        out_d: u8,
        n_tokens: u32,
        is_prefill_gemm: bool,
    ) -> Result<(), String> {
        let (ps_sig32, ps_ef) = encode_runtime_int_post_scale_sig32(self.tensor_scale_secondary, 1.0);
        let dtypes_packed = (act_d as u32)
            | ((out_d as u32) << 8)
            | ((self.bias_dtype as u32) << 16)
            | ((self.native_dtype as u32) << 24);
        let call_flags = MC_CALL_WRITE_ROWMAJOR_TYPED;
        let p_bind = VulkanBackend::buf_binding(&self.w_buf);
        let sc_bind = self.scale_buf.as_ref().map(VulkanBackend::buf_binding);
        let qz_bind = self.qzeros_buf.as_ref().map(VulkanBackend::buf_binding);
        let gi_bind = self.g_idx_buf.as_ref().map(VulkanBackend::buf_binding);
        let b_bind = self.bias_buf.as_ref().map(VulkanBackend::buf_binding);
        let d = self.native_dtype;
        let m = self.m;
        let k = self.k;
        let unscaled_half16 = matches!(d, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
            && sc_bind.is_none()
            && qz_bind.is_none()
            && gi_bind.is_none();

        // Route unscaled BF16 -> BF16 Passthrough prefill (`n_tokens > 4`) through the
        // Lean-certified 0-OpTypeFloat dual-BFP16 SINT8 CoopMat path
        // (`gemv_gemm_bf16_passthrough_int.comp`, `StickyAccI64` -> single final RNE) instead of
        // hardware float BF16 CoopMat, while keeping fast `StickyAccI64` `gemv_passthrough_native`
        // for `n_tokens <= 4` decode.
        if d == LSI4_DTYPE_BF16
            && unscaled_half16
            && n_tokens > 4
            && self.tensor_scale_secondary.to_bits() == 1.0f32.to_bits()
            && act_d == LSI4_DTYPE_BF16
            && out_d == LSI4_DTYPE_BF16
        {
            return vk.record_gemv_gemm_bf16_passthrough_bf16_two_plane(
                graph,
                p_bind,
                x_bind,
                b_bind,
                y_bind,
                m,
                n_tokens,
                k,
                0,
                0,
                0,
                self.bias_dtype,
                m,
            );
        }

        if d == LSI4_DTYPE_F32 && sc_bind.is_none() {
            if n_tokens <= 4 {
                vk.record_gemv_strict(
                    graph,
                    true,
                    true,
                    p_bind,
                    None,
                    None,
                    x_bind,
                    None,
                    None,
                    None,
                    b_bind,
                    y_bind,
                    ps_sig32,
                    ps_ef,
                    1.0,
                    m,
                    n_tokens,
                    k,
                    dtypes_packed,
                    call_flags,
                    m,
                )
            } else {
                vk.record_gemm_dyadic_strict(
                    graph,
                    true,
                    true,
                    p_bind,
                    None,
                    None,
                    x_bind,
                    None,
                    None,
                    None,
                    b_bind,
                    y_bind,
                    ps_sig32,
                    ps_ef,
                    1.0,
                    m,
                    n_tokens,
                    k,
                    dtypes_packed,
                    call_flags,
                    m,
                )
            }
        } else if d == LSI4_DTYPE_BF16
            && unscaled_half16
            && n_tokens > 4
            && (is_prefill_gemm || n_tokens > 16)
        {
            vk.record_gemm_passthrough_bf16(
                graph,
                p_bind,
                x_bind,
                b_bind,
                y_bind,
                ps_sig32,
                ps_ef,
                m,
                n_tokens,
                k,
                dtypes_packed,
                call_flags,
                m,
            )
        } else if d == LSI4_DTYPE_F16
            && unscaled_half16
            && n_tokens > 4
            && (is_prefill_gemm || n_tokens > 16)
        {
            vk.record_gemm_passthrough_fp16(
                graph,
                p_bind,
                x_bind,
                b_bind,
                y_bind,
                ps_sig32,
                ps_ef,
                m,
                n_tokens,
                k,
                dtypes_packed,
                call_flags,
                m,
            )
        } else if n_tokens <= 4 || (!is_prefill_gemm && unscaled_half16 && n_tokens <= 16) {
            if matches!(
                d,
                LSI4_DTYPE_I8
                    | LSI4_DTYPE_U8
                    | LSI4_DTYPE_I4_PACKED
                    | LSI4_DTYPE_U4_PACKED
                    | LSI4_DTYPE_NVFP4
                    | LSI4_DTYPE_F8_E4M3
                    | LSI4_DTYPE_F8_E5M2
            ) {
                vk.record_gemv_prequant_raw(
                    graph,
                    p_bind,
                    sc_bind,
                    qz_bind,
                    gi_bind,
                    x_bind,
                    b_bind,
                    y_bind,
                    ps_sig32,
                    ps_ef,
                    1.0,
                    m,
                    n_tokens,
                    k,
                    d as u32,
                    act_d as u32,
                    out_d as u32,
                    self.scale_cfg,
                    self.group_size_pk,
                    self.scale_cols,
                    m,
                    self.bias_dtype as u32,
                    call_flags,
                )
            } else {
                vk.record_gemv_passthrough_native(
                    graph,
                    p_bind,
                    sc_bind,
                    qz_bind,
                    gi_bind,
                    x_bind,
                    b_bind,
                    y_bind,
                    ps_sig32,
                    ps_ef,
                    1.0,
                    m,
                    n_tokens,
                    k,
                    d as u32,
                    act_d as u32,
                    out_d as u32,
                    self.scale_cfg,
                    self.group_size_pk,
                    self.scale_cols,
                    m,
                    self.bias_dtype as u32,
                    call_flags,
                )
            }
        } else {
            let use_u128 =
                self.use_u128_companion || RuntimeIntPrecisionTier::select(d, act_d).uses_bfp24();
            vk.record_gemm_direct_int(
                graph,
                use_u128,
                true,
                p_bind,
                None,
                None,
                x_bind,
                sc_bind,
                qz_bind,
                gi_bind,
                None,
                None,
                None,
                b_bind,
                y_bind,
                ps_sig32,
                ps_ef,
                1.0,
                m,
                n_tokens,
                k,
                dtypes_packed,
                call_flags,
                m,
                self.scale_cfg,
                self.group_size_pk,
                self.scale_cols,
            )
        }
    }
}

enum VkLinearOp {
    BitLock(Arc<Lsi4LinearPlan>),
    NativeRaw(NativeRawVkLinear),
}

enum VkEmbedOp {
    BitLock(Arc<Lsi4EmbedPlan>),
    /// Zero-duplicate-VRAM tied embedding sharing `lm_head`'s `Lsi4LinearPlan` buffers directly.
    BitLockTied(Arc<Lsi4LinearPlan>),
    NativeRaw {
        w_buf: Arc<VulkanDeviceBuffer>,
        v_rows: u32,
        k: u32,
        native_dtype: u8,
    },
}

struct NativeRawVkMoe {
    expert_table_buf: VulkanDeviceBuffer,
    slab_buf: Option<VulkanDeviceBuffer>,
    _owned_bufs: Vec<VulkanDeviceBuffer>,
    scratch: Mutex<VulkanMoeScratch>,
    num_experts: u32,
    inter_dim: u32,
    hidden_dim: u32,
    gu_family: VulkanMoeFamily,
    down_family: VulkanMoeFamily,
}

enum VkMoeOp {
    BitLock(Arc<Lsi4MoeExpertsPlan>),
    NativeBf16TwoPlane(VulkanBf16TwoPlaneMoeExpertsPlan),
    NativeRaw(NativeRawVkMoe),
}

struct NativeRawVkConv {
    shape_template: Lsi4Conv3dShapeC,
    group_linears: Vec<NativeRawVkLinear>,
    col_buf: Mutex<Option<VulkanDeviceBuffer>>,
    nhwc_buf: Mutex<Option<VulkanDeviceBuffer>>,
    grp_tmp: Mutex<Option<VulkanDeviceBuffer>>,
    col_g_tmp: Mutex<Option<VulkanDeviceBuffer>>,
}

enum VkConvOp {
    BitLock(Arc<Lsi4ConvPlan>),
    NativeRaw(NativeRawVkConv),
}

#[inline]
fn vk_slice_binding(s: BackboneBufSlice) -> (VkBuffer, u64, u64) {
    (s.raw_handle as VkBuffer, s.byte_offset, s.byte_len)
}

#[inline]
fn read_buf_vec<B: GpuBackboneBackend>(
    b: &B,
    src: &B::Buffer,
    off: u64,
    len: usize,
) -> Result<Vec<u8>, String> {
    let mut out = vec![0u8; len];
    b.read_buf(src, off, &mut out)?;
    Ok(out)
}

fn find_bitlock_desc_planes_keys(
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
) -> Option<(String, String)> {
    let dk1 = format!("{}.weight.lsi4_desc", prefix);
    let pk1 = format!("{}.weight.lsi4_planes", prefix);
    if idx.has_tensor(&dk1) && idx.has_tensor(&pk1) {
        return Some((dk1, pk1));
    }
    let dk2 = format!("{}.lsi4_desc", prefix);
    let pk2 = format!("{}.lsi4_planes", prefix);
    if idx.has_tensor(&dk2) && idx.has_tensor(&pk2) {
        return Some((dk2, pk2));
    }
    None
}

fn load_bitlock_linear_plan(
    rt: &Lsi4Runtime,
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
    sibling_tag: u32,
    stats: &mut LoadStats,
) -> Result<Option<Arc<Lsi4LinearPlan>>, String> {
    let Some((dk, pk)) = find_bitlock_desc_planes_keys(idx, prefix) else {
        return Ok(None);
    };
    let desc = idx.read_desc(&dk)?;
    let planes = idx.read_bytes(&pk)?;
    let host_aux = LoadedHostAux::from_index(
        idx,
        &format!("{}.weight", prefix),
        prefix,
        desc.m_rows as usize,
        desc.k_cols as usize,
        desc.native_dtype,
        false,
    )?;
    let aux_c = host_aux.to_lsi4_aux();
    let aux_opt = if host_aux.has_any() { Some(&aux_c) } else { None };
    let fit_full_vram = rt.vram_budget_bytes > 0
        && stats
            .weight_vram_bytes
            .saturating_add(planes.len() as u64)
            <= rt.vram_budget_bytes
        && (planes.len() as u64) <= (rt.vram_budget_bytes / 2);
    let mut plan = if let Some((b_off, b_len)) = rt.query_v3_plane_b_split(&desc, &planes) {
        if rt.active_backend == crate::common::gpu_abi_layout::LSI4_BACKEND_HIP && fit_full_vram {
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(planes.len() as u64);
            rt.create_linear_plan(
                &desc,
                planes.as_ptr() as *const c_void,
                planes.len(),
                aux_opt,
                LSI4_MEM_ALL_HOST,
                sibling_tag,
            )?
        } else {
            let vram_b = if rt.active_backend == crate::common::gpu_abi_layout::LSI4_BACKEND_VULKAN
                && fit_full_vram
            {
                (b_off + b_len) as u64
            } else {
                b_off as u64
            };
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(vram_b);
            rt.create_linear_plan_with_plane_b(
                &desc,
                planes[..b_off].as_ptr() as *const c_void,
                b_off,
                aux_opt,
                planes[b_off..].as_ptr() as *const c_void,
                planes.len() - b_off,
                b_off,
                LSI4_MEM_ALL_HOST,
                sibling_tag,
            )?
        }
    } else {
        stats.weight_vram_bytes = stats
            .weight_vram_bytes
            .saturating_add(rt.query_v3_vram_bytes(&desc, &planes));
        rt.create_linear_plan(
            &desc,
            planes.as_ptr() as *const c_void,
            planes.len(),
            aux_opt,
            LSI4_MEM_ALL_HOST,
            sibling_tag,
        )?
    };
    apply_vulkan_runner_decode_sticky_parity(rt.active_backend, &mut plan);
    stats.bitlock_plans += 1;
    Ok(Some(Arc::new(plan)))
}

fn build_native_raw_vk_linear_from_bytes(
    vk: &VulkanBackend,
    raw_w_bytes: &[u8],
    m: usize,
    k: usize,
    native_dtype: u8,
    host_aux: &LoadedHostAux,
    stats: &mut LoadStats,
) -> Result<NativeRawVkLinear, String> {
    let mut eff_dtype = native_dtype;
    let keep_gptq_kmaj = host_aux.gptq_k_major
        && host_aux.g_idx_bytes.is_some()
        && (m % 8 == 0)
        && (k % 8 == 0)
        && raw_w_bytes.len() >= (m * k) / 2;
    let w_buf = if keep_gptq_kmaj {
        eff_dtype = LSI4_DTYPE_U4_PACKED;
        stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw_w_bytes.len() as u64);
        Arc::new(vk.create_ro_bytes_padded("vk_native_gptq_kmaj_w", raw_w_bytes)?)
    } else if host_aux.gptq_k_major {
        let repacked = repack_gptq_qweight_to_rowmajor_u4(raw_w_bytes, m, k)?;
        eff_dtype = LSI4_DTYPE_U4_PACKED;
        stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(repacked.len() as u64);
        Arc::new(vk.create_ro_bytes_padded("vk_native_gptq_w", &repacked)?)
    } else {
        stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw_w_bytes.len() as u64);
        Arc::new(vk.create_ro_bytes_padded("vk_native_raw_w", raw_w_bytes)?)
    };
    let scale_buf = match host_aux.scale_bytes {
        Some(ref b) => Some(vk.create_ro_bytes_padded("vk_native_raw_sc", b)?),
        None => None,
    };
    let qzeros_buf = match host_aux.qzeros_bytes {
        Some(ref b) => Some(vk.create_ro_bytes_padded("vk_native_raw_qz", b)?),
        None => None,
    };
    let g_idx_buf = match host_aux.g_idx_bytes {
        Some(ref b) => Some(vk.create_ro_bytes_padded("vk_native_raw_gi", b)?),
        None => None,
    };
    let bias_buf = match host_aux.bias_bytes {
        Some(ref b) => Some(vk.create_ro_bytes_padded("vk_native_raw_bias", b)?),
        None => None,
    };
    let (mut scale_cfg, group_size_pk, scale_cols, use_u128_companion) = host_aux.to_vk_scale_cfg(m);
    if keep_gptq_kmaj {
        scale_cfg |= 1u32 << 25;
    }
    stats.native_raw_ops += 1;
    Ok(NativeRawVkLinear {
        w_buf,
        scale_buf,
        qzeros_buf,
        g_idx_buf,
        bias_buf,
        bias_dtype: host_aux.bias_dtype,
        native_dtype: eff_dtype,
        tensor_scale_secondary: host_aux.tensor_scale_secondary,
        m: m as u32,
        k: k as u32,
        scale_cfg,
        group_size_pk,
        scale_cols,
        use_u128_companion,
    })
}

fn load_native_raw_vk_linear(
    vk: &VulkanBackend,
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
    stats: &mut LoadStats,
) -> Result<NativeRawVkLinear, String> {
    let (w_name, m, k, native_dtype, gptq_k_major) = resolve_raw_linear_meta(idx, prefix)?;
    let raw_bytes = idx.read_bytes(&w_name)?;
    let host_aux = LoadedHostAux::from_index(idx, &w_name, prefix, m, k, native_dtype, gptq_k_major)?;
    build_native_raw_vk_linear_from_bytes(
        vk,
        &raw_bytes,
        m,
        k,
        native_dtype,
        &host_aux,
        stats,
    )
}

fn load_bitlock_moe_plan(
    rt: &Lsi4Runtime,
    idx: &SafetensorsCheckpointIndex,
    experts_prefix: &str,
    arch: ModelArch,
    num_experts: usize,
    inter_dim: usize,
    hidden_dim: usize,
    stats: &mut LoadStats,
) -> Result<Option<Arc<Lsi4MoeExpertsPlan>>, String> {
    let gu_desc_k = format!("{}.gate_up_proj.lsi4_desc", experts_prefix);
    let gu_planes_k = format!("{}.gate_up_proj.lsi4_planes", experts_prefix);
    let dn_desc_k = format!("{}.down_proj.lsi4_desc", experts_prefix);
    let dn_planes_k = format!("{}.down_proj.lsi4_planes", experts_prefix);
    if idx.has_tensor(&gu_desc_k) && idx.has_tensor(&dn_desc_k) {
        let gu_desc = idx.read_desc(&gu_desc_k)?;
        let gu_planes = idx.read_bytes(&gu_planes_k)?;
        let dn_desc = idx.read_desc(&dn_desc_k)?;
        let dn_planes = idx.read_bytes(&dn_planes_k)?;
        let gu_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.gate_up_proj", experts_prefix),
            &format!("{}.gate_up_proj", experts_prefix),
            num_experts * 2 * inter_dim,
            hidden_dim,
            gu_desc.native_dtype,
            false,
        )?;
        let dn_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.down_proj", experts_prefix),
            &format!("{}.down_proj", experts_prefix),
            num_experts * hidden_dim,
            inter_dim,
            dn_desc.native_dtype,
            false,
        )?;
        let gu_aux_c = gu_aux.to_lsi4_aux();
        let dn_aux_c = dn_aux.to_lsi4_aux();
        let gu_in = Lsi4MoeProjInput {
            desc: &gu_desc,
            planes_ptr: gu_planes.as_ptr() as *const c_void,
            planes_len: gu_planes.len(),
            aux: if gu_aux.has_any() { Some(&gu_aux_c) } else { None },
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        let dn_in = Lsi4MoeProjInput {
            desc: &dn_desc,
            planes_ptr: dn_planes.as_ptr() as *const c_void,
            planes_len: dn_planes.len(),
            aux: if dn_aux.has_any() { Some(&dn_aux_c) } else { None },
            mem_flags: LSI4_MEM_ALL_HOST,
        };
        stats.weight_vram_bytes = stats
            .weight_vram_bytes
            .saturating_add((gu_planes.len() + dn_planes.len()) as u64);
        let plan = rt.create_moe_experts_plan_stacked(gu_in, gu_in, dn_in)?;
        stats.bitlock_plans += 1;
        return Ok(Some(Arc::new(plan)));
    }

    let g_desc_k = format!("{}.gate_proj.lsi4_desc", experts_prefix);
    let u_desc_k = format!("{}.up_proj.lsi4_desc", experts_prefix);
    if idx.has_tensor(&g_desc_k) && idx.has_tensor(&u_desc_k) && idx.has_tensor(&dn_desc_k) {
        let g_desc = idx.read_desc(&g_desc_k)?;
        let g_planes = idx.read_bytes(&format!("{}.gate_proj.lsi4_planes", experts_prefix))?;
        let u_desc = idx.read_desc(&u_desc_k)?;
        let u_planes = idx.read_bytes(&format!("{}.up_proj.lsi4_planes", experts_prefix))?;
        let d_desc = idx.read_desc(&dn_desc_k)?;
        let d_planes = idx.read_bytes(&dn_planes_k)?;
        let g_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.gate_proj", experts_prefix),
            &format!("{}.gate_proj", experts_prefix),
            num_experts * inter_dim,
            hidden_dim,
            g_desc.native_dtype,
            false,
        )?;
        let u_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.up_proj", experts_prefix),
            &format!("{}.up_proj", experts_prefix),
            num_experts * inter_dim,
            hidden_dim,
            u_desc.native_dtype,
            false,
        )?;
        let d_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.down_proj", experts_prefix),
            &format!("{}.down_proj", experts_prefix),
            num_experts * hidden_dim,
            inter_dim,
            d_desc.native_dtype,
            false,
        )?;
        let (ga, ua, da) = (g_aux.to_lsi4_aux(), u_aux.to_lsi4_aux(), d_aux.to_lsi4_aux());
        stats.weight_vram_bytes = stats
            .weight_vram_bytes
            .saturating_add((g_planes.len() + u_planes.len() + d_planes.len()) as u64);
        let plan = rt.create_moe_experts_plan_stacked(
            Lsi4MoeProjInput {
                desc: &g_desc,
                planes_ptr: g_planes.as_ptr() as *const c_void,
                planes_len: g_planes.len(),
                aux: if g_aux.has_any() { Some(&ga) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &u_desc,
                planes_ptr: u_planes.as_ptr() as *const c_void,
                planes_len: u_planes.len(),
                aux: if u_aux.has_any() { Some(&ua) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            Lsi4MoeProjInput {
                desc: &d_desc,
                planes_ptr: d_planes.as_ptr() as *const c_void,
                planes_len: d_planes.len(),
                aux: if d_aux.has_any() { Some(&da) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        )?;
        stats.bitlock_plans += 1;
        return Ok(Some(Arc::new(plan)));
    }

    // Per-expert 2D layout (`w1/w3/w2` for UniversalDiverseMoe2d, `gate_proj/up_proj/down_proj` for Olmoe)
    let (gn, un, dn) = if matches!(arch, ModelArch::UniversalDiverseMoe(MoeLayout::PerExpert2d)) {
        ("w1", "w3", "w2")
    } else {
        ("gate_proj", "up_proj", "down_proj")
    };
    let probe_p = format!("{}.0.{}", experts_prefix, gn);
    if find_bitlock_desc_planes_keys(idx, &probe_p).is_none() {
        return Ok(None);
    }
    struct PerExpOwned {
        g_desc: TensorRuntimeDesc,
        g_planes: Vec<u8>,
        g_aux: LoadedHostAux,
        g_aux_c: Lsi4AuxTensors,
        u_desc: TensorRuntimeDesc,
        u_planes: Vec<u8>,
        u_aux: LoadedHostAux,
        u_aux_c: Lsi4AuxTensors,
        d_desc: TensorRuntimeDesc,
        d_planes: Vec<u8>,
        d_aux: LoadedHostAux,
        d_aux_c: Lsi4AuxTensors,
    }
    let mut owned = Vec::with_capacity(num_experts);
    for e in 0..num_experts {
        let gp = format!("{}.{}.{}", experts_prefix, e, gn);
        let up = format!("{}.{}.{}", experts_prefix, e, un);
        let dp = format!("{}.{}.{}", experts_prefix, e, dn);
        let (gdk, gpk) = find_bitlock_desc_planes_keys(idx, &gp)
            .ok_or_else(|| format!("missing BitLock gate keys for '{}'", gp))?;
        let (udk, upk) = find_bitlock_desc_planes_keys(idx, &up)
            .ok_or_else(|| format!("missing BitLock up keys for '{}'", up))?;
        let (ddk, dpk) = find_bitlock_desc_planes_keys(idx, &dp)
            .ok_or_else(|| format!("missing BitLock down keys for '{}'", dp))?;
        let g_desc = idx.read_desc(&gdk)?;
        let g_planes = idx.read_bytes(&gpk)?;
        let u_desc = idx.read_desc(&udk)?;
        let u_planes = idx.read_bytes(&upk)?;
        let d_desc = idx.read_desc(&ddk)?;
        let d_planes = idx.read_bytes(&dpk)?;
        let g_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.weight", gp),
            &gp,
            inter_dim,
            hidden_dim,
            g_desc.native_dtype,
            false,
        )?;
        let u_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.weight", up),
            &up,
            inter_dim,
            hidden_dim,
            u_desc.native_dtype,
            false,
        )?;
        let d_aux = LoadedHostAux::from_index(
            idx,
            &format!("{}.weight", dp),
            &dp,
            hidden_dim,
            inter_dim,
            d_desc.native_dtype,
            false,
        )?;
        let g_aux_c = g_aux.to_lsi4_aux();
        let u_aux_c = u_aux.to_lsi4_aux();
        let d_aux_c = d_aux.to_lsi4_aux();
        stats.weight_vram_bytes = stats
            .weight_vram_bytes
            .saturating_add((g_planes.len() + u_planes.len() + d_planes.len()) as u64);
        owned.push(PerExpOwned {
            g_desc,
            g_planes,
            g_aux,
            g_aux_c,
            u_desc,
            u_planes,
            u_aux,
            u_aux_c,
            d_desc,
            d_planes,
            d_aux,
            d_aux_c,
        });
    }
    let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = owned
        .iter()
        .map(|o| Lsi4MoeExpertTriplet {
            gate: Lsi4MoeProjInput {
                desc: &o.g_desc,
                planes_ptr: o.g_planes.as_ptr() as *const c_void,
                planes_len: o.g_planes.len(),
                aux: if o.g_aux.has_any() { Some(&o.g_aux_c) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            up: Lsi4MoeProjInput {
                desc: &o.u_desc,
                planes_ptr: o.u_planes.as_ptr() as *const c_void,
                planes_len: o.u_planes.len(),
                aux: if o.u_aux.has_any() { Some(&o.u_aux_c) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
            down: Lsi4MoeProjInput {
                desc: &o.d_desc,
                planes_ptr: o.d_planes.as_ptr() as *const c_void,
                planes_len: o.d_planes.len(),
                aux: if o.d_aux.has_any() { Some(&o.d_aux_c) } else { None },
                mem_flags: LSI4_MEM_ALL_HOST,
            },
        })
        .collect();
    let plan = rt.create_moe_experts_plan_per_expert(&triplets)?;
    stats.bitlock_plans += 1;
    Ok(Some(Arc::new(plan)))
}

/// Helper to build a raw (non-BitLock) Vulkan `VulkanMoeExpertEntry` table directly from unmodified
/// `.safetensors` expert tensors (`0` BitLock `Passthrough` container wrapper).
/// Try to load an unquantized `BF16` Mixture-of-Experts layer directly onto the pure-integer
/// `0 OpTypeFloat` `VulkanBf16TwoPlaneMoeExpertsPlan` (`Bf16TwoPlaneMoeProjWeight::Bf16Passthrough` ->
/// `gemv_gemm_bf16_passthrough_int.comp` + `moe_topk_route_combine.comp`, `StickyAccI64` ->
/// single final RNE). Returns `Ok(None)` if any expert is non-`BF16` or has quantization scales.
#[allow(clippy::too_many_arguments)]
fn try_load_native_bf16_two_plane_moe(
    vk: &VulkanBackend,
    idx: &SafetensorsCheckpointIndex,
    experts_prefix: &str,
    arch: ModelArch,
    num_experts: usize,
    inter_dim: usize,
    hidden_dim: usize,
    stats: &mut LoadStats,
) -> Result<Option<VulkanBf16TwoPlaneMoeExpertsPlan>, String> {
    let gu_k = format!("{}.gate_up_proj", experts_prefix);
    let dn_k = format!("{}.down_proj", experts_prefix);
    let g_k = format!("{}.gate_proj", experts_prefix);
    let u_k = format!("{}.up_proj", experts_prefix);

    let mut experts: Vec<Bf16TwoPlaneMoeExpertEntry> = Vec::with_capacity(num_experts);
    let mut added_vram: u64 = 0;

    if idx.has_tensor(&gu_k) && idx.has_tensor(&dn_k) {
        let gu_dt = safetensors_dtype_to_code(&idx.get_loc(&gu_k).unwrap().meta.dtype);
        let dn_dt = safetensors_dtype_to_code(&idx.get_loc(&dn_k).unwrap().meta.dtype);
        if gu_dt != LSI4_DTYPE_BF16 || dn_dt != LSI4_DTYPE_BF16 {
            return Ok(None);
        }
        let gu_bytes = idx.read_bytes(&gu_k)?;
        let dn_bytes = idx.read_bytes(&dn_k)?;
        let gu_exp_elems = 2usize.saturating_mul(inter_dim).saturating_mul(hidden_dim);
        let dn_exp_elems = hidden_dim.saturating_mul(inter_dim);
        if gu_bytes.len() < num_experts.saturating_mul(gu_exp_elems).saturating_mul(2)
            || dn_bytes.len() < num_experts.saturating_mul(dn_exp_elems).saturating_mul(2)
        {
            return Ok(None);
        }
        added_vram = added_vram
            .saturating_add(gu_bytes.len() as u64)
            .saturating_add(dn_bytes.len() as u64);
        let gu_buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_gu", &gu_bytes)?);
        let dn_buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_dn", &dn_bytes)?);
        let gu_bind = VulkanBackend::buf_binding(&gu_buf);
        let dn_bind = VulkanBackend::buf_binding(&dn_buf);
        let gu_half_elems = inter_dim.saturating_mul(hidden_dim);
        for e in 0..num_experts {
            let g_off = e.saturating_mul(gu_exp_elems) as u32;
            let u_off = g_off.saturating_add(gu_half_elems as u32);
            let d_off = e.saturating_mul(dn_exp_elems) as u32;
            experts.push(Bf16TwoPlaneMoeExpertEntry {
                gate: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&gu_buf)),
                    _backing_dma: None,
                    raw_bind: gu_bind,
                    lhs_offset_elems: g_off,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: inter_dim as u32,
                    k: hidden_dim as u32,
                    post_scale: 1.0f32,
                },
                up: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&gu_buf)),
                    _backing_dma: None,
                    raw_bind: gu_bind,
                    lhs_offset_elems: u_off,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: inter_dim as u32,
                    k: hidden_dim as u32,
                    post_scale: 1.0f32,
                },
                down: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&dn_buf)),
                    _backing_dma: None,
                    raw_bind: dn_bind,
                    lhs_offset_elems: d_off,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: hidden_dim as u32,
                    k: inter_dim as u32,
                    post_scale: 1.0f32,
                },
            });
        }
    } else if idx.has_tensor(&g_k) && idx.has_tensor(&u_k) && idx.has_tensor(&dn_k) {
        let g_dt = safetensors_dtype_to_code(&idx.get_loc(&g_k).unwrap().meta.dtype);
        let u_dt = safetensors_dtype_to_code(&idx.get_loc(&u_k).unwrap().meta.dtype);
        let d_dt = safetensors_dtype_to_code(&idx.get_loc(&dn_k).unwrap().meta.dtype);
        if g_dt != LSI4_DTYPE_BF16 || u_dt != LSI4_DTYPE_BF16 || d_dt != LSI4_DTYPE_BF16 {
            return Ok(None);
        }
        let g_bytes = idx.read_bytes(&g_k)?;
        let u_bytes = idx.read_bytes(&u_k)?;
        let d_bytes = idx.read_bytes(&dn_k)?;
        let gu_elems = inter_dim.saturating_mul(hidden_dim);
        let dn_elems = hidden_dim.saturating_mul(inter_dim);
        if g_bytes.len() < num_experts.saturating_mul(gu_elems).saturating_mul(2)
            || u_bytes.len() < num_experts.saturating_mul(gu_elems).saturating_mul(2)
            || d_bytes.len() < num_experts.saturating_mul(dn_elems).saturating_mul(2)
        {
            return Ok(None);
        }
        added_vram = added_vram
            .saturating_add(g_bytes.len() as u64)
            .saturating_add(u_bytes.len() as u64)
            .saturating_add(d_bytes.len() as u64);
        let g_buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_g", &g_bytes)?);
        let u_buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_u", &u_bytes)?);
        let d_buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_d", &d_bytes)?);
        let g_bind = VulkanBackend::buf_binding(&g_buf);
        let u_bind = VulkanBackend::buf_binding(&u_buf);
        let d_bind = VulkanBackend::buf_binding(&d_buf);
        for e in 0..num_experts {
            experts.push(Bf16TwoPlaneMoeExpertEntry {
                gate: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&g_buf)),
                    _backing_dma: None,
                    raw_bind: g_bind,
                    lhs_offset_elems: e.saturating_mul(gu_elems) as u32,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: inter_dim as u32,
                    k: hidden_dim as u32,
                    post_scale: 1.0f32,
                },
                up: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&u_buf)),
                    _backing_dma: None,
                    raw_bind: u_bind,
                    lhs_offset_elems: e.saturating_mul(gu_elems) as u32,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: inter_dim as u32,
                    k: hidden_dim as u32,
                    post_scale: 1.0f32,
                },
                down: Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(Arc::clone(&d_buf)),
                    _backing_dma: None,
                    raw_bind: d_bind,
                    lhs_offset_elems: e.saturating_mul(dn_elems) as u32,
                    bias_buf: None,
                    bias_dtype: 0,
                    m: hidden_dim as u32,
                    k: inter_dim as u32,
                    post_scale: 1.0f32,
                },
            });
        }
    } else {
        let (gn, un, dn) =
            if matches!(arch, ModelArch::UniversalDiverseMoe(MoeLayout::PerExpert2d)) {
                ("w1", "w3", "w2")
            } else {
                ("gate_proj", "up_proj", "down_proj")
            };
        // Pre-screen metadata cheaply before uploading any buffers.
        for e in 0..num_experts {
            for sub in [gn, un, dn] {
                let pfx = format!("{}.{}.{}", experts_prefix, e, sub);
                let (w_name, m, k, dt, gptq_km) = resolve_raw_linear_meta(idx, &pfx)?;
                if dt != LSI4_DTYPE_BF16 || gptq_km {
                    return Ok(None);
                }
                let aux = LoadedHostAux::from_index(idx, &w_name, &pfx, m, k, dt, false)?;
                if aux.scale_bytes.is_some()
                    || aux.qzeros_bytes.is_some()
                    || aux.g_idx_bytes.is_some()
                    || aux.tensor_scale_secondary.to_bits() != 1.0f32.to_bits()
                {
                    return Ok(None);
                }
            }
        }
        for e in 0..num_experts {
            let mut load_one = |sub: &str, m_exp: usize, k_exp: usize| -> Result<Bf16TwoPlaneMoeProjWeight, String> {
                let pfx = format!("{}.{}.{}", experts_prefix, e, sub);
                let (w_name, m, k, dt, _) = resolve_raw_linear_meta(idx, &pfx)?;
                let raw = idx.read_bytes(&w_name)?;
                let aux = LoadedHostAux::from_index(idx, &w_name, &pfx, m, k, dt, false)?;
                added_vram = added_vram.saturating_add(raw.len() as u64);
                let buf = Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_2d_w", &raw)?);
                let raw_bind = VulkanBackend::buf_binding(&buf);
                let bias_buf = match aux.bias_bytes {
                    Some(ref b) => Some(Arc::new(vk.create_ro_bytes_padded("vk_nat_bf16_two_plane_moe_2d_bi", b)?)),
                    None => None,
                };
                Ok(Bf16TwoPlaneMoeProjWeight::Bf16Passthrough {
                    _backing_buf: Some(buf),
                    _backing_dma: None,
                    raw_bind,
                    lhs_offset_elems: 0,
                    bias_buf,
                    bias_dtype: aux.bias_dtype,
                    m: m_exp as u32,
                    k: k_exp as u32,
                    post_scale: 1.0f32,
                })
            };
            let gate = load_one(gn, inter_dim, hidden_dim)?;
            let up = load_one(un, inter_dim, hidden_dim)?;
            let down = load_one(dn, hidden_dim, inter_dim)?;
            experts.push(Bf16TwoPlaneMoeExpertEntry { gate, up, down });
        }
    }

    let plan = VulkanBf16TwoPlaneMoeExpertsPlan::new_with_preinit(
        vk,
        experts,
        num_experts as u32,
        inter_dim as u32,
        hidden_dim as u32,
    )?;
    stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(added_vram);
    stats.native_raw_ops += 1;
    Ok(Some(plan))
}

fn load_native_raw_vk_moe(
    vk: &VulkanBackend,
    idx: &SafetensorsCheckpointIndex,
    experts_prefix: &str,
    arch: ModelArch,
    num_experts: usize,
    inter_dim: usize,
    hidden_dim: usize,
    stats: &mut LoadStats,
) -> Result<NativeRawVkMoe, String> {
    let use_bda = vk.profile().use_bda;
    let mut slab = if use_bda {
        None
    } else {
        Some(VulkanMoeSlabBuilder::new())
    };
    let mut owned_bufs: Vec<VulkanDeviceBuffer> = Vec::new();
    let mut bind_bytes = |bytes: &[u8], label: &str| -> Result<(u32, u32), String> {
        if bytes.is_empty() {
            return Ok((0, 0));
        }
        stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(bytes.len() as u64);
        if use_bda {
            let b = vk.create_ro_bytes_padded(label, bytes)?;
            let a = b.device_address();
            owned_bufs.push(b);
            Ok((a as u32, (a >> 32) as u32))
        } else {
            Ok(slab.as_mut().unwrap().push_host_bytes(0, bytes))
        }
    };
    let offset_ref = |base: (u32, u32), off: usize| -> (u32, u32) {
        if base == (0, 0) || off == 0 {
            return base;
        }
        if use_bda {
            let a = ((base.0 as u64) | ((base.1 as u64) << 32)).wrapping_add(off as u64);
            (a as u32, (a >> 32) as u32)
        } else {
            (base.0.wrapping_add((off / 4) as u32), 0)
        }
    };
    let build_proj_words = |p_ref: (u32, u32),
                            p_bytes: usize,
                            sc_ref: (u32, u32),
                            qz_ref: (u32, u32),
                            gi_ref: (u32, u32),
                            bi_ref: (u32, u32),
                            m_total: usize,
                            row_offset: usize,
                            k_cols: usize,
                            native_dtype: u8,
                            aux: &LoadedHostAux,
                            has_up_flag: bool|
     -> ([u32; 32], VulkanMoeFamily) {
        let mut w = [0u32; 32];
        let (scale_cfg, group_size_pk, scale_cols, _) = aux.to_vk_scale_cfg(m_total);
        let (ps_sig32, ps_ef) = encode_runtime_int_post_scale_sig32(aux.tensor_scale_secondary, 1.0);
        let has_companion = sc_ref != (0, 0) || qz_ref != (0, 0);
        let fam = select_raw_vulkan_moe_family(native_dtype, false, has_companion);
        let eff_bias_dt = if bi_ref != (0, 0) { aux.bias_dtype } else { 0 };
        let mut pflags = VK_MOE_PROJ_FLAG_ACTIVE | VK_MOE_PROJ_FLAG_IS_PASSTHROUGH;
        if has_up_flag {
            pflags |= VK_MOE_PROJ_FLAG_HAS_UP_SWIGLU;
        }
        let mut aux_fl = VK_MOE_AUX_PASSTHROUGH;
        if sc_ref != (0, 0) {
            aux_fl |= VK_MOE_AUX_SCALE;
        }
        if qz_ref != (0, 0) {
            aux_fl |= VK_MOE_AUX_QZEROS;
        }
        if gi_ref != (0, 0) {
            aux_fl |= VK_MOE_AUX_G_IDX;
        }
        if bi_ref != (0, 0) && eff_bias_dt != 0 {
            aux_fl |= VK_MOE_AUX_BIAS;
        }
        w[VK_MOE_W_PLANES_LO] = p_ref.0;
        w[VK_MOE_W_PLANES_LO + 1] = p_ref.1;
        w[VK_MOE_W_SCALE_LO] = sc_ref.0;
        w[VK_MOE_W_SCALE_LO + 1] = sc_ref.1;
        w[VK_MOE_W_QZEROS_LO] = qz_ref.0;
        w[VK_MOE_W_QZEROS_LO + 1] = qz_ref.1;
        w[VK_MOE_W_G_IDX_LO] = gi_ref.0;
        w[VK_MOE_W_G_IDX_LO + 1] = gi_ref.1;
        w[VK_MOE_W_BIAS_LO] = bi_ref.0;
        w[VK_MOE_W_BIAS_LO + 1] = bi_ref.1;
        w[VK_MOE_W_PLANES_BYTES] = p_bytes as u32;
        w[VK_MOE_W_M_TOTAL_ROWS] = m_total as u32;
        w[VK_MOE_W_K_COLS] = k_cols as u32;
        w[VK_MOE_W_ROW_OFFSET] = row_offset as u32;
        w[VK_MOE_W_PROJ_FLAGS] = pflags;
        w[VK_MOE_W_DTYPES_PK] = (native_dtype as u32)
            | ((eff_bias_dt as u32) << 8)
            | (vulkan_moe_family_id(fam) << 16)
            | (aux_fl << 24);
        w[VK_MOE_W_POST_SCALE_SIG32] = ps_sig32;
        w[VK_MOE_W_POST_SCALE_EXP_FLAGS] = ps_ef;
        w[VK_MOE_W_SCALE2_BITS] = 1.0f32.to_bits();
        w[VK_MOE_W_SCALE_CFG] = scale_cfg;
        w[VK_MOE_W_GROUP_SIZE_PK] = group_size_pk;
        w[VK_MOE_W_SCALE_COLS] = scale_cols;
        (w, fam)
    };

    let mut entries: Vec<VulkanMoeExpertEntry> = Vec::with_capacity(num_experts);
    let mut gu_family_opt: Option<VulkanMoeFamily> = None;
    let mut down_family_opt: Option<VulkanMoeFamily> = None;
    let merge_fam = |slot: &mut Option<VulkanMoeFamily>, f: VulkanMoeFamily| {
        *slot = Some(match *slot {
            Some(prev) => combine_vulkan_moe_families(prev, f),
            None => f,
        });
    };

    let gu_k = format!("{}.gate_up_proj", experts_prefix);
    let dn_k = format!("{}.down_proj", experts_prefix);
    if idx.has_tensor(&gu_k) && idx.has_tensor(&dn_k) {
        let gu_loc = idx.get_loc(&gu_k).unwrap();
        let dn_loc = idx.get_loc(&dn_k).unwrap();
        let gu_dt = safetensors_dtype_to_code(&gu_loc.meta.dtype);
        let dn_dt = safetensors_dtype_to_code(&dn_loc.meta.dtype);
        let gu_bytes = idx.read_bytes(&gu_k)?;
        let dn_bytes = idx.read_bytes(&dn_k)?;
        let gu_ref = bind_bytes(&gu_bytes, "vk_nat_moe_gu")?;
        let dn_ref = bind_bytes(&dn_bytes, "vk_nat_moe_dn")?;
        let gu_exp_bytes = gu_bytes.len() / num_experts;
        let gu_half_bytes = gu_exp_bytes / 2;
        let dn_exp_bytes = dn_bytes.len() / num_experts;
        let empty_aux = LoadedHostAux {
            tensor_scale_secondary: 1.0,
            ..Default::default()
        };
        for e in 0..num_experts {
            let g_ref = offset_ref(gu_ref, e * gu_exp_bytes);
            let u_ref = offset_ref(gu_ref, e * gu_exp_bytes + gu_half_bytes);
            let d_ref = offset_ref(dn_ref, e * dn_exp_bytes);
            let (gw, gf) = build_proj_words(
                g_ref,
                gu_half_bytes,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                inter_dim,
                0,
                hidden_dim,
                gu_dt,
                &empty_aux,
                true,
            );
            let (uw, uf) = build_proj_words(
                u_ref,
                gu_half_bytes,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                inter_dim,
                0,
                hidden_dim,
                gu_dt,
                &empty_aux,
                false,
            );
            let (dw, df) = build_proj_words(
                d_ref,
                dn_exp_bytes,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                hidden_dim,
                0,
                inter_dim,
                dn_dt,
                &empty_aux,
                false,
            );
            merge_fam(&mut gu_family_opt, gf);
            merge_fam(&mut gu_family_opt, uf);
            merge_fam(&mut down_family_opt, df);
            entries.push(VulkanMoeExpertEntry {
                projs: [
                    VulkanMoeProjDesc { words: gw },
                    VulkanMoeProjDesc { words: uw },
                    VulkanMoeProjDesc { words: dw },
                ],
            });
        }
    } else if idx.has_tensor(&format!("{}.gate_proj", experts_prefix))
        && idx.has_tensor(&format!("{}.up_proj", experts_prefix))
        && idx.has_tensor(&dn_k)
    {
        let g_k = format!("{}.gate_proj", experts_prefix);
        let u_k = format!("{}.up_proj", experts_prefix);
        let g_dt = safetensors_dtype_to_code(&idx.get_loc(&g_k).unwrap().meta.dtype);
        let u_dt = safetensors_dtype_to_code(&idx.get_loc(&u_k).unwrap().meta.dtype);
        let d_dt = safetensors_dtype_to_code(&idx.get_loc(&dn_k).unwrap().meta.dtype);
        let g_bytes = idx.read_bytes(&g_k)?;
        let u_bytes = idx.read_bytes(&u_k)?;
        let d_bytes = idx.read_bytes(&dn_k)?;
        let g_ref = bind_bytes(&g_bytes, "vk_nat_moe_g")?;
        let u_ref = bind_bytes(&u_bytes, "vk_nat_moe_u")?;
        let d_ref = bind_bytes(&d_bytes, "vk_nat_moe_d")?;
        let g_eb = g_bytes.len() / num_experts;
        let u_eb = u_bytes.len() / num_experts;
        let d_eb = d_bytes.len() / num_experts;
        let empty_aux = LoadedHostAux {
            tensor_scale_secondary: 1.0,
            ..Default::default()
        };
        for e in 0..num_experts {
            let (gw, gf) = build_proj_words(
                offset_ref(g_ref, e * g_eb),
                g_eb,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                inter_dim,
                0,
                hidden_dim,
                g_dt,
                &empty_aux,
                true,
            );
            let (uw, uf) = build_proj_words(
                offset_ref(u_ref, e * u_eb),
                u_eb,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                inter_dim,
                0,
                hidden_dim,
                u_dt,
                &empty_aux,
                false,
            );
            let (dw, df) = build_proj_words(
                offset_ref(d_ref, e * d_eb),
                d_eb,
                (0, 0),
                (0, 0),
                (0, 0),
                (0, 0),
                hidden_dim,
                0,
                inter_dim,
                d_dt,
                &empty_aux,
                false,
            );
            merge_fam(&mut gu_family_opt, gf);
            merge_fam(&mut gu_family_opt, uf);
            merge_fam(&mut down_family_opt, df);
            entries.push(VulkanMoeExpertEntry {
                projs: [
                    VulkanMoeProjDesc { words: gw },
                    VulkanMoeProjDesc { words: uw },
                    VulkanMoeProjDesc { words: dw },
                ],
            });
        }
    } else {
        let (gn, un, dn) =
            if matches!(arch, ModelArch::UniversalDiverseMoe(MoeLayout::PerExpert2d)) {
                ("w1", "w3", "w2")
            } else {
                ("gate_proj", "up_proj", "down_proj")
            };
        for e in 0..num_experts {
            let mut load_one =
                |sub: &str, m_exp: usize, k_exp: usize, has_up: bool| -> Result<([u32; 32], VulkanMoeFamily), String> {
                    let pfx = format!("{}.{}.{}", experts_prefix, e, sub);
                    let (w_name, m, k, mut dt, gptq_km) = resolve_raw_linear_meta(idx, &pfx)?;
                    let mut raw = idx.read_bytes(&w_name)?;
                    let aux = LoadedHostAux::from_index(idx, &w_name, &pfx, m, k, dt, gptq_km)?;
                    if aux.gptq_k_major {
                        raw = repack_gptq_qweight_to_rowmajor_u4(&raw, m, k)?;
                        dt = LSI4_DTYPE_U4_PACKED;
                    }
                    let p_ref = bind_bytes(&raw, "vk_nat_moe_2d_w")?;
                    let sc_ref = match aux.scale_bytes {
                        Some(ref b) => bind_bytes(b, "vk_nat_moe_2d_sc")?,
                        None => (0, 0),
                    };
                    let qz_ref = match aux.qzeros_bytes {
                        Some(ref b) => bind_bytes(b, "vk_nat_moe_2d_qz")?,
                        None => (0, 0),
                    };
                    let gi_ref = match aux.g_idx_bytes {
                        Some(ref b) => bind_bytes(b, "vk_nat_moe_2d_gi")?,
                        None => (0, 0),
                    };
                    let bi_ref = match aux.bias_bytes {
                        Some(ref b) => bind_bytes(b, "vk_nat_moe_2d_bi")?,
                        None => (0, 0),
                    };
                    Ok(build_proj_words(
                        p_ref,
                        raw.len(),
                        sc_ref,
                        qz_ref,
                        gi_ref,
                        bi_ref,
                        m_exp,
                        0,
                        k_exp,
                        dt,
                        &aux,
                        has_up,
                    ))
                };
            let (gw, gf) = load_one(gn, inter_dim, hidden_dim, true)?;
            let (uw, uf) = load_one(un, inter_dim, hidden_dim, false)?;
            let (dw, df) = load_one(dn, hidden_dim, inter_dim, false)?;
            merge_fam(&mut gu_family_opt, gf);
            merge_fam(&mut gu_family_opt, uf);
            merge_fam(&mut down_family_opt, df);
            entries.push(VulkanMoeExpertEntry {
                projs: [
                    VulkanMoeProjDesc { words: gw },
                    VulkanMoeProjDesc { words: uw },
                    VulkanMoeProjDesc { words: dw },
                ],
            });
        }
    }

    let slab_buf = match slab {
        Some(sb) => Some(sb.finalize(vk, "vk_nat_moe_slab")?),
        None => None,
    };
    let expert_table_buf = vk.create_ro_bytes_padded(
        "vk_nat_moe_table",
        bytemuck::cast_slice(&entries),
    )?;
    let scratch = VulkanMoeScratch::new(vk)?;
    stats.native_raw_ops += 1;
    Ok(NativeRawVkMoe {
        expert_table_buf,
        slab_buf,
        _owned_bufs: owned_bufs,
        scratch: Mutex::new(scratch),
        num_experts: num_experts as u32,
        inter_dim: inter_dim as u32,
        hidden_dim: hidden_dim as u32,
        gu_family: gu_family_opt.unwrap_or(VulkanMoeFamily::IntQuant),
        down_family: down_family_opt.unwrap_or(VulkanMoeFamily::IntQuant),
    })
}

/// Internal `ModelRunnerCore` tag bit stripped in `BackendRunnerOps::load_linear` (`0` leak into
/// `sibling_tag` group IDs): marks non-`Olmoe` `BF16` (`hidden >= 2048`) projections so HIP runs
/// full `8`-wave `gemv_bf16_fast_n1` on `K <= 2048` at `n_tokens == 1` while keeping `TORCH_STAGE_RNE`
/// active on `N >= 2` prefill and on `K > 2048` (`down_proj`, `M/16` WGs via `dyadic_bf16_mc_gemm_f32`).
const SIBLING_TAG_HIP_N1_FAST_K2048: u32 = 1 << 30;

impl BackendRunnerOps for VulkanBackend {
    type LinearOp = VkLinearOp;
    type EmbedOp = VkEmbedOp;
    type MoeOp = VkMoeOp;
    type ConvOp = VkConvOp;

    fn backend_code(&self) -> u32 {
        LSI4_BACKEND_VULKAN as u32
    }

    fn load_linear(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        sibling_tag: u32,
        stats: &mut LoadStats,
    ) -> Result<Self::LinearOp, String> {
        let clean_tag = sibling_tag & !SIBLING_TAG_HIP_N1_FAST_K2048;
        if let Some(plan) = load_bitlock_linear_plan(rt, idx, prefix, clean_tag, stats)? {
            return Ok(VkLinearOp::BitLock(plan));
        }
        Ok(VkLinearOp::NativeRaw(load_native_raw_vk_linear(
            self, idx, prefix, stats,
        )?))
    }

    fn load_embed_and_tied_head(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        embed_prefix: &str,
        head_prefix: &str,
        tied: bool,
        stats: &mut LoadStats,
    ) -> Result<(Self::EmbedOp, Self::LinearOp), String> {
        let head_exists = find_bitlock_desc_planes_keys(idx, head_prefix).is_some()
            || idx.has_tensor(&format!("{}.weight", head_prefix))
            || idx.has_tensor(&format!("{}.qweight", head_prefix))
            || idx.has_tensor(&format!("{}.weight_packed", head_prefix));

        if tied && !head_exists {
            // Load once from embed_prefix; share VRAM buffers with zero duplicate uploads!
            if let Some(head_plan) = load_bitlock_linear_plan(rt, idx, embed_prefix, 0, stats)? {
                return Ok((
                    VkEmbedOp::BitLockTied(Arc::clone(&head_plan)),
                    VkLinearOp::BitLock(head_plan),
                ));
            }
            let raw_lin = load_native_raw_vk_linear(self, idx, embed_prefix, stats)?;
            let embed = VkEmbedOp::NativeRaw {
                w_buf: Arc::clone(&raw_lin.w_buf),
                v_rows: raw_lin.m,
                k: raw_lin.k,
                native_dtype: raw_lin.native_dtype,
            };
            return Ok((embed, VkLinearOp::NativeRaw(raw_lin)));
        }

        // Untied: load embed and head independently
        let embed = if let Some((dk, pk)) = find_bitlock_desc_planes_keys(idx, embed_prefix) {
            let desc = idx.read_desc(&dk)?;
            let planes = idx.read_bytes(&pk)?;
            stats.weight_vram_bytes = stats
                .weight_vram_bytes
                .saturating_add(rt.query_v3_vram_bytes(&desc, &planes));
            let ep = rt.create_embed_plan(
                &desc,
                planes.as_ptr() as *const c_void,
                planes.len(),
                None,
                LSI4_MEM_ALL_HOST,
            )?;
            if !matches!(
                ep.fast,
                crate::runtime::plan_binder::PrecompiledEmbedFast::VulkanEmbed(_)
                    | crate::runtime::plan_binder::PrecompiledEmbedFast::VulkanMultiChunkEmbed(_)
            ) {
                let head_hex: String = planes
                    .iter()
                    .take(24)
                    .map(|b| format!("{:02x}", b))
                    .collect();
                return Err(format!(
                    "Vulkan embed '{}' fell back: active_backend={} flags={:#x} dt={} m={} k={} plen={} ptr_align={} has_v03={} hdr24={}",
                    embed_prefix,
                    rt.active_backend,
                    desc.flags,
                    desc.native_dtype,
                    desc.m_rows,
                    desc.k_cols,
                    planes.len(),
                    (planes.as_ptr() as usize) & 7,
                    self.has_v03_linear_shaders(),
                    head_hex,
                ));
            }
            stats.bitlock_plans += 1;
            VkEmbedOp::BitLock(Arc::new(ep))
        } else {
            let w_name = format!("{}.weight", embed_prefix);
            let loc = idx
                .get_loc(&w_name)
                .ok_or_else(|| format!("missing embedding tensor '{}'", w_name))?;
            let raw = idx.read_bytes(&w_name)?;
            let dt = safetensors_dtype_to_code(&loc.meta.dtype);
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw.len() as u64);
            let w_buf = Arc::new(self.create_ro_bytes_padded("vk_native_embed_w", &raw)?);
            stats.native_raw_ops += 1;
            VkEmbedOp::NativeRaw {
                w_buf,
                v_rows: loc.meta.shape[0] as u32,
                k: loc.meta.shape[1] as u32,
                native_dtype: dt,
            }
        };
        let head = self.load_linear(rt, idx, head_prefix, 0, stats)?;
        Ok((embed, head))
    }

    fn load_moe_experts(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        experts_prefix: &str,
        arch: ModelArch,
        num_experts: usize,
        inter_dim: usize,
        hidden_dim: usize,
        stats: &mut LoadStats,
    ) -> Result<Self::MoeOp, String> {
        if let Some(plan) = load_bitlock_moe_plan(
            rt,
            idx,
            experts_prefix,
            arch,
            num_experts,
            inter_dim,
            hidden_dim,
            stats,
        )? {
            return Ok(VkMoeOp::BitLock(plan));
        }
        if let Some(plan) = try_load_native_bf16_two_plane_moe(
            self,
            idx,
            experts_prefix,
            arch,
            num_experts,
            inter_dim,
            hidden_dim,
            stats,
        )? {
            return Ok(VkMoeOp::NativeBf16TwoPlane(plan));
        }
        Ok(VkMoeOp::NativeRaw(load_native_raw_vk_moe(
            self,
            idx,
            experts_prefix,
            arch,
            num_experts,
            inter_dim,
            hidden_dim,
            stats,
        )?))
    }

    fn load_conv(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        shape_template: &Lsi4Conv3dShapeC,
        stats: &mut LoadStats,
    ) -> Result<Self::ConvOp, String> {
        if let Some((dk, pk)) = find_bitlock_desc_planes_keys(idx, prefix) {
            let desc = idx.read_desc(&dk)?;
            let planes = idx.read_bytes(&pk)?;
            let host_aux = LoadedHostAux::from_index(
                idx,
                &format!("{}.weight", prefix),
                prefix,
                desc.m_rows as usize,
                desc.k_cols as usize,
                desc.native_dtype,
                false,
            )?;
            let aux_c = host_aux.to_lsi4_aux();
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(planes.len() as u64);
            let plan = rt.create_conv_plan(
                &desc,
                planes.as_ptr() as *const c_void,
                planes.len(),
                if host_aux.has_any() { Some(&aux_c) } else { None },
                shape_template,
                LSI4_MEM_ALL_HOST,
            )?;
            stats.bitlock_plans += 1;
            return Ok(VkConvOp::BitLock(Arc::new(plan)));
        }

        // Native raw unmodified Conv1d/2d/3d weight tensor -> split by groups into raw Vulkan linears.
        let w_name = format!("{}.weight", prefix);
        let loc = idx
            .get_loc(&w_name)
            .ok_or_else(|| format!("missing conv weight '{}'", w_name))?;
        let raw_w = idx.read_bytes(&w_name)?;
        let dt = safetensors_dtype_to_code(&loc.meta.dtype);
        let groups = shape_template.groups.max(1) as usize;
        let out_c = shape_template.out_channels as usize;
        let m_g = out_c / groups;
        let k_patch = ((shape_template.in_channels / shape_template.groups)
            * shape_template.k_d
            * shape_template.k_h
            * shape_template.k_w) as usize;
        let host_aux = LoadedHostAux::from_index(idx, &w_name, prefix, out_c, k_patch, dt, false)?;
        let row_bytes = dtype_byte_len(dt, k_patch);
        let bias_elem_bytes = if host_aux.bias_bytes.is_some() {
            dtype_byte_len(host_aux.bias_dtype, 1)
        } else {
            0
        };
        let mut group_linears = Vec::with_capacity(groups);
        for g in 0..groups {
            let w_slice = &raw_w[g * m_g * row_bytes..(g + 1) * m_g * row_bytes];
            let mut g_aux = LoadedHostAux {
                tensor_scale_secondary: host_aux.tensor_scale_secondary,
                bias_dtype: host_aux.bias_dtype,
                ..Default::default()
            };
            if let Some(ref bb) = host_aux.bias_bytes {
                g_aux.bias_bytes =
                    Some(bb[g * m_g * bias_elem_bytes..(g + 1) * m_g * bias_elem_bytes].to_vec());
            }
            group_linears.push(build_native_raw_vk_linear_from_bytes(
                self,
                w_slice,
                m_g,
                k_patch,
                dt,
                &g_aux,
                stats,
            )?);
        }
        Ok(VkConvOp::NativeRaw(NativeRawVkConv {
            shape_template: *shape_template,
            group_linears,
            col_buf: Mutex::new(None),
            nhwc_buf: Mutex::new(None),
            grp_tmp: Mutex::new(None),
            col_g_tmp: Mutex::new(None),
        }))
    }

    fn record_linear(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let bx = vk_slice_binding(x);
        let by = vk_slice_binding(y);
        match op {
            VkLinearOp::BitLock(plan) => match &plan.fast {
                PrecompiledLinearFast::VulkanLinear(vkl) => {
                    vkl.record_dispatch(self, rec, bx, by, act_dtype, out_dtype, n_tokens)
                }
                PrecompiledLinearFast::ExactFunnelVulkan(vkf) => {
                    vkf.record_into_graph(self, rec, bx, by, act_dtype, out_dtype, n_tokens)
                }
                PrecompiledLinearFast::VulkanMultiChunk(vkmc) => {
                    vkmc.record_into_graph(self, rec, bx, by, act_dtype, out_dtype, n_tokens)
                }
                _ => Err(
                    "Vulkan runner expected VulkanLinear, ExactFunnelVulkan, or VulkanMultiChunk plan"
                        .to_string(),
                ),
            },
            VkLinearOp::NativeRaw(raw) => {
                raw.record_into_graph_ex(self, rec, bx, by, act_dtype, out_dtype, n_tokens, true)
            }
        }
    }

    fn record_linear_batch_shared_x(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        x: BackboneBufSlice,
        pairs: &[(&Self::LinearOp, BackboneBufSlice)],
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        use_prefill_gemm: bool,
    ) -> Result<(), String> {
        let use_fused = self.bf16_two_plane_use_fused_path(n_tokens);
        let use_coop = !use_fused && self.bf16_two_plane_can_use_coop_path(n_tokens);
        if pairs.len() >= 2 && (use_fused || use_coop) {
            let mut items = Vec::with_capacity(pairs.len());
            let mut shared_k: Option<u32> = None;
            let mut all_ok = true;
            for &(op, y) in pairs {
                let by = vk_slice_binding(y);
                match op {
                    VkLinearOp::BitLock(plan) => match &plan.fast {
                        PrecompiledLinearFast::VulkanLinear(vkl) => {
                            if let Some((k, it)) =
                                vkl.try_bf16_two_plane_batch_item(self, by, act_dtype, out_dtype, n_tokens)
                            {
                                if shared_k.is_some_and(|sk| sk != k) {
                                    all_ok = false;
                                    break;
                                }
                                shared_k = Some(k);
                                items.push(it);
                            } else {
                                all_ok = false;
                                break;
                            }
                        }
                        _ => {
                            all_ok = false;
                            break;
                        }
                    },
                    VkLinearOp::NativeRaw(_) => {
                        all_ok = false;
                        break;
                    }
                }
            }
            if all_ok {
                if let Some(k) = shared_k {
                    let bx = vk_slice_binding(x);
                    return if use_fused {
                        self.record_linear_bf16_two_plane_bf16_batch_fused(
                            rec, bx, &items, n_tokens, k, false,
                        )
                    } else {
                        self.record_linear_bf16_two_plane_bf16_batch_coop(
                            rec, bx, &items, n_tokens, k, false,
                        )
                    };
                }
            }
        }
        for &(op, y) in pairs {
            if use_prefill_gemm {
                self.record_linear_prefill(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)?;
            } else {
                self.record_linear(rt, rec, op, x, y, act_dtype, out_dtype, n_tokens)?;
            }
        }
        Ok(())
    }

    fn supports_bf16_plane_a_draft(&self, op: &Self::LinearOp) -> bool {
        match op {
            VkLinearOp::BitLock(plan) => match &plan.fast {
                PrecompiledLinearFast::VulkanLinear(vkl) => vkl.supports_bf16_plane_a_draft,
                PrecompiledLinearFast::VulkanMultiChunk(vkmc) => {
                    !vkmc.chunks.is_empty()
                        && vkmc.chunks.iter().all(|(_, _, item)| match item {
                            crate::runtime::plan_binder::VulkanLinearChunkItem::Linear(vkl) => {
                                vkl.supports_bf16_plane_a_draft
                            }
                            _ => false,
                        })
                }
                _ => false,
            },
            VkLinearOp::NativeRaw(_) => false,
        }
    }

    fn prefers_bf16_self_spec_default(&self, _op: &Self::LinearOp) -> bool {
        false
    }

    fn allows_speculative_15tok_stack(&self, op: &Self::LinearOp) -> bool {
        match op {
            VkLinearOp::BitLock(_) => self.prefers_bf16_self_spec_default(op),
            VkLinearOp::NativeRaw(raw) => {
                matches!(raw.native_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
                    && raw.scale_buf.is_none()
                    && raw.qzeros_buf.is_none()
                    && raw.g_idx_buf.is_none()
            }
        }
    }

    fn supports_batch8_exact_verify(&self, op: &Self::LinearOp) -> bool {
        use crate::runtime::plan_binder::{VulkanLinearChunkItem, VulkanLinearFamily};
        match op {
            VkLinearOp::BitLock(plan) => match &plan.fast {
                PrecompiledLinearFast::VulkanLinear(vkl) => matches!(
                    vkl.family,
                    VulkanLinearFamily::Bf16Fast | VulkanLinearFamily::PrequantInt
                ),
                PrecompiledLinearFast::VulkanMultiChunk(vkmc) => {
                    !vkmc.chunks.is_empty()
                        && vkmc.chunks.iter().all(|(_, _, item)| match item {
                            VulkanLinearChunkItem::Linear(vkl) => matches!(
                                vkl.family,
                                VulkanLinearFamily::Bf16Fast | VulkanLinearFamily::PrequantInt
                            ),
                            _ => false,
                        })
                }
                _ => false,
            },
            VkLinearOp::NativeRaw(raw) => {
                matches!(raw.native_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16)
                    && raw.scale_buf.is_none()
                    && raw.qzeros_buf.is_none()
                    && raw.g_idx_buf.is_none()
            }
        }
    }

    fn record_linear_draft(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let bx = vk_slice_binding(x);
        let by = vk_slice_binding(y);
        match op {
            VkLinearOp::BitLock(plan) => match &plan.fast {
                PrecompiledLinearFast::VulkanLinear(vkl) => vkl.record_into_graph_ex(
                    self, rec, bx, by, act_dtype, out_dtype, n_tokens, true, false,
                ),
                PrecompiledLinearFast::ExactFunnelVulkan(vkf) => {
                    vkf.record_into_graph_ex(self, rec, bx, by, act_dtype, out_dtype, n_tokens, true)
                }
                PrecompiledLinearFast::VulkanMultiChunk(vkmc) => vkmc.record_into_graph_ex(
                    self, rec, bx, by, act_dtype, out_dtype, n_tokens, true, false,
                ),
                _ => Err(
                    "Vulkan runner expected VulkanLinear, ExactFunnelVulkan, or VulkanMultiChunk plan"
                        .to_string(),
                ),
            },
            VkLinearOp::NativeRaw(raw) => {
                raw.record_into_graph_ex(self, rec, bx, by, act_dtype, out_dtype, n_tokens, true)
            }
        }
    }

    fn record_linear_prefill(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let bx = vk_slice_binding(x);
        let by = vk_slice_binding(y);
        match op {
            VkLinearOp::BitLock(plan) => match &plan.fast {
                PrecompiledLinearFast::VulkanLinear(vkl) => vkl.record_into_graph_ex(
                    self, rec, bx, by, act_dtype, out_dtype, n_tokens, false, true,
                ),
                PrecompiledLinearFast::ExactFunnelVulkan(vkf) => {
                    vkf.record_into_graph(self, rec, bx, by, act_dtype, out_dtype, n_tokens)
                }
                PrecompiledLinearFast::VulkanMultiChunk(vkmc) => vkmc.record_into_graph_ex(
                    self, rec, bx, by, act_dtype, out_dtype, n_tokens, false, true,
                ),
                _ => Err(
                    "Vulkan runner expected VulkanLinear, ExactFunnelVulkan, or VulkanMultiChunk plan"
                        .to_string(),
                ),
            },
            VkLinearOp::NativeRaw(raw) => {
                raw.record_into_graph_ex(self, rec, bx, by, act_dtype, out_dtype, n_tokens, true)
            }
        }
    }

    fn record_embed(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::EmbedOp,
        ids: BackboneBufSlice,
        id_dtype: u8,
        y: BackboneBufSlice,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let b_ids = vk_slice_binding(ids);
        let b_y = vk_slice_binding(y);
        match op {
            VkEmbedOp::BitLock(ep) => match &ep.fast {
                crate::runtime::plan_binder::PrecompiledEmbedFast::VulkanEmbed(vke) => {
                    vke.record_into_graph(self, rec, b_ids, id_dtype, b_y, out_dtype, n_tokens)
                }
                crate::runtime::plan_binder::PrecompiledEmbedFast::VulkanMultiChunkEmbed(vkmce) => {
                    vkmce.record_into_graph(self, rec, b_ids, id_dtype, b_y, out_dtype, n_tokens)
                }
                _ => Err("Vulkan runner expected VulkanEmbed or VulkanMultiChunkEmbed plan".to_string()),
            },
            VkEmbedOp::BitLockTied(lp) => {
                let id_is_i64 = u32::from(id_dtype == crate::common::dtypes::LSI4_DTYPE_I64);
                match &lp.fast {
                    PrecompiledLinearFast::ExactFunnelVulkan(vkf) => {
                        if let Some(ref two_plane_bf16) = vkf.bf16_two_plane {
                            return crate::runtime::plan_binder::Bf16TwoPlaneEmbedScratch::record_gather(
                                &vkf.bf16_two_plane_embed_scratch,
                                self,
                                rec,
                                vkf.planes_binding(),
                                two_plane_bf16,
                                vkf.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkf.bias_dtype,
                                b_ids,
                                id_dtype,
                                b_y,
                                out_dtype,
                                vkf.m,
                                vkf.k,
                                n_tokens,
                                vkf.tensor_scale_secondary * vkf.post_scale_f32,
                            );
                        }
                        let (tot_sig32, tot_exp_flags) = encode_runtime_int_post_scale_sig32(
                            vkf.tensor_scale_secondary,
                            vkf.post_scale_f32,
                        );
                        let dtypes_packed = (vkf.native_dtype as u32)
                            | ((out_dtype as u32) << 8)
                            | ((vkf.bias_dtype as u32) << 16)
                            | (id_is_i64 << 24);
                        let mc_buf = vkf
                            .mc_plan_buf
                            .as_ref()
                            .ok_or_else(|| "missing mc_plan_buf on tied VulkanFunnelPlan".to_string())?;
                        self.record_embed_gather_v3(
                            rec,
                            b_ids,
                            vkf.planes_binding(),
                            VulkanBackend::buf_binding(mc_buf),
                            None,
                            Some(vkf.plane_b_binding()),
                            vkf.row_scale_buf.as_ref().map(VulkanBackend::buf_binding),
                            None,
                            None,
                            None,
                            None,
                            None,
                            vkf.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                            b_y,
                            vkf.m,
                            vkf.k,
                            n_tokens,
                            dtypes_packed,
                            false,
                            0,
                            0,
                            0,
                            tot_sig32,
                            tot_exp_flags,
                            vkf.k,
                            0,
                            0,
                            vkf.plane_b_byte_len,
                        )
                    }
                    PrecompiledLinearFast::VulkanLinear(vkl) => {
                        if matches!(
                            vkl.family,
                            crate::runtime::plan_binder::VulkanLinearFamily::Bf16TwoPlane4Bit
                        ) {
                            let two_plane_bf16 = vkl.bf16_two_plane.as_ref().ok_or_else(|| {
                                "missing bf16_two_plane buffers on tied Bf16TwoPlane4Bit".to_string()
                            })?;
                            return crate::runtime::plan_binder::Bf16TwoPlaneEmbedScratch::record_gather(
                                &vkl.bf16_two_plane_embed_scratch,
                                self,
                                rec,
                                vkl.planes_binding(),
                                two_plane_bf16,
                                vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.bias_dtype,
                                b_ids,
                                id_dtype,
                                b_y,
                                out_dtype,
                                vkl.m,
                                vkl.k,
                                n_tokens,
                                vkl.tensor_scale_secondary * vkl.post_scale_f32,
                            );
                        }
                        let (tot_sig32, tot_exp_flags) = encode_runtime_int_post_scale_sig32(
                            vkl.tensor_scale_secondary,
                            vkl.post_scale_f32,
                        );
                        let dtypes_packed = (vkl.native_dtype as u32)
                            | ((out_dtype as u32) << 8)
                            | ((vkl.bias_dtype as u32) << 16)
                            | (id_is_i64 << 24);
                        if matches!(
                            vkl.family,
                            crate::runtime::plan_binder::VulkanLinearFamily::RawPassthrough
                        ) {
                            self.record_embed_gather_raw(
                                rec,
                                b_ids,
                                vkl.planes_binding(),
                                vkl.scale_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.qzeros_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.g_idx_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                                b_y,
                                vkl.m,
                                vkl.k,
                                n_tokens,
                                dtypes_packed,
                                vkl.gidx_g16,
                                vkl.scale_cfg,
                                vkl.group_size_pk,
                                vkl.scale_cols,
                                tot_sig32,
                                tot_exp_flags,
                                vkl.k,
                            )
                        } else {
                            let mc = VulkanBackend::buf_binding(
                                vkl.mc_plan_buf
                                    .as_ref()
                                    .ok_or_else(|| "missing mc_plan_buf on tied VulkanLinear".to_string())?,
                            );
                            self.record_embed_gather_v3(
                                rec,
                                b_ids,
                                vkl.planes_binding(),
                                mc,
                                vkl.tile_dir_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.plane_b_binding(),
                                vkl.scale_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.qzeros_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.g_idx_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.csr_ro_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.csr_col_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.csr_val_buf.as_ref().map(VulkanBackend::buf_binding),
                                vkl.bias_buf.as_ref().map(VulkanBackend::buf_binding),
                                b_y,
                                vkl.m,
                                vkl.k,
                                n_tokens,
                                dtypes_packed,
                                vkl.gidx_g16,
                                vkl.scale_cfg,
                                vkl.group_size_pk,
                                vkl.scale_cols,
                                tot_sig32,
                                tot_exp_flags,
                                vkl.k,
                                vkl.transform_kind,
                                vkl.sign_seed_u64,
                                vkl.plane_b_byte_len,
                            )
                        }
                    }
                    PrecompiledLinearFast::VulkanMultiChunk(vkmc) => {
                        vkmc.record_tied_embed_into_graph(
                            self, rec, b_ids, id_dtype, b_y, out_dtype, n_tokens,
                        )
                    }
                    _ => Err("unsupported tied Vulkan lm_head plan".to_string()),
                }
            }
            VkEmbedOp::NativeRaw {
                w_buf,
                v_rows,
                k,
                native_dtype,
            } => {
                let (tot_sig32, tot_exp_flags) = encode_runtime_int_post_scale_sig32(1.0, 1.0);
                let id_is_i64 = u32::from(id_dtype == crate::common::dtypes::LSI4_DTYPE_I64);
                let dtypes_packed = (*native_dtype as u32)
                    | ((out_dtype as u32) << 8)
                    | (id_is_i64 << 24);
                self.record_embed_gather_raw(
                    rec,
                    b_ids,
                    VulkanBackend::buf_binding(w_buf),
                    None,
                    None,
                    None,
                    None,
                    b_y,
                    *v_rows,
                    *k,
                    n_tokens,
                    dtypes_packed,
                    false,
                    0,
                    0,
                    0,
                    tot_sig32,
                    tot_exp_flags,
                    *k,
                )
            }
        }
    }

    fn record_moe_experts(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::MoeOp,
        x: BackboneBufSlice,
        top_ids: BackboneBufSlice,
        top_w: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        torch_stage_rne: bool,
    ) -> Result<(), String> {
        let bx = vk_slice_binding(x);
        let bi = vk_slice_binding(top_ids);
        let bw = Some(vk_slice_binding(top_w));
        let by = vk_slice_binding(y);
        match op {
            VkMoeOp::BitLock(plan) => {
                let vkm = plan
                    .vk_plan
                    .as_ref()
                    .ok_or_else(|| "missing VulkanMoeExpertsPlan".to_string())?;
                vkm.record_into_graph(
                    self,
                    rec,
                    bx,
                    bi,
                    bw,
                    by,
                    act_dtype,
                    act_dtype,
                    out_dtype,
                    n_tokens,
                    top_k,
                    torch_stage_rne,
                )
            }
            VkMoeOp::NativeBf16TwoPlane(plan) => plan.record_into_graph(
                self,
                rec,
                bx,
                bi,
                bw,
                by,
                act_dtype,
                out_dtype,
                n_tokens,
                top_k,
            ),
            VkMoeOp::NativeRaw(raw) => {
                let total_routes = (n_tokens as usize) * (top_k as usize);
                let stage_flag = if torch_stage_rne {
                    VK_MOE_DTYPE_TORCH_STAGE_RNE
                } else {
                    0
                };
                let n1_flag = if n_tokens == 1 {
                    VK_MOE_DTYPE_TORCH_N1
                } else {
                    0
                };
                let inter_fl = (act_dtype as u32) | stage_flag | n1_flag;
                let out_fl = (out_dtype as u32) | stage_flag | n1_flag;
                let mut sc = raw.scratch.lock().unwrap();
                sc.ensure_capacity(
                    self,
                    raw.num_experts as usize,
                    total_routes,
                    raw.inter_dim as usize,
                    raw.hidden_dim as usize,
                    true,
                    true,
                )?;
                self.record_moe_4launch_pipeline(
                    rec,
                    raw.gu_family,
                    raw.down_family,
                    n_tokens <= 4,
                    false,
                    false,
                    VulkanBackend::buf_binding(&raw.expert_table_buf),
                    raw.slab_buf.as_ref().map(VulkanBackend::buf_binding),
                    bi,
                    bw,
                    VulkanBackend::buf_binding(sc.expert_counts.as_ref().unwrap()),
                    VulkanBackend::buf_binding(sc.sorted_routes.as_ref().unwrap()),
                    VulkanBackend::buf_binding(sc.worklist.as_ref().unwrap()),
                    VulkanBackend::buf_binding(&sc.counters),
                    bx,
                    VulkanBackend::buf_binding(sc.inter_buf.as_ref().unwrap()),
                    VulkanBackend::buf_binding(sc.route_sticky.as_ref().unwrap()),
                    by,
                    raw.num_experts,
                    n_tokens,
                    top_k,
                    raw.inter_dim,
                    raw.hidden_dim,
                    act_dtype,
                    inter_fl,
                    out_fl,
                    1.0f32.to_bits(),
                )
            }
        }
    }

    fn record_conv(
        &self,
        _rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::ConvOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        shape: &Lsi4Conv3dShapeC,
        act_dtype: u8,
        out_dtype: u8,
    ) -> Result<(), String> {
        let bx = vk_slice_binding(x);
        let by = vk_slice_binding(y);
        match op {
            VkConvOp::BitLock(plan) => plan.record_vulkan_into_graph(
                self,
                rec,
                bx,
                by,
                act_dtype,
                out_dtype,
                shape.batch_size,
                shape.d_in,
                shape.h_in,
                shape.w_in,
            ),
            VkConvOp::NativeRaw(raw) => {
                let (st, p, tp, bs) = derive_runtime_conv_params(shape, 0, 0, 0, 0)?;
                let b = p.batch_size;
                let g = st.groups;
                let m_g = st.m_g;
                let k_patch = st.k_patch;
                let s_out = p.spatial_out_elems;
                let elem_bytes = dtype_byte_len(act_dtype, 1) as u32;
                let out_eb = dtype_byte_len(out_dtype, 1);
                let col_bytes = ((g * bs * k_patch) as usize * (elem_bytes as usize)).max(16);
                let nhwc_bytes = ((b * s_out * st.out_channels) as usize * out_eb).max(16);

                let mut col_g = raw.col_buf.lock().unwrap();
                if col_g.as_ref().is_none_or(|buf| buf.byte_len() < col_bytes) {
                    *col_g = Some(self.create_rw_uninit_buf("vk_nat_conv_col", col_bytes)?);
                }
                let mut nhwc_g = raw.nhwc_buf.lock().unwrap();
                if nhwc_g.as_ref().is_none_or(|buf| buf.byte_len() < nhwc_bytes) {
                    *nhwc_g = Some(self.create_rw_uninit_buf("vk_nat_conv_nhwc", nhwc_bytes)?);
                }
                let b_col = VulkanBackend::buf_binding(col_g.as_ref().unwrap());
                let b_nhwc = VulkanBackend::buf_binding(nhwc_g.as_ref().unwrap());

                self.record_conv3d_im2col(rec, act_dtype == LSI4_DTYPE_F32, bx, b_col, &p)?;
                rec.cmd_barrier_compute_rw();

                if g == 1 {
                    raw.group_linears[0].record_into_graph(
                        self, rec, b_col, b_nhwc, act_dtype, out_dtype, bs,
                    )?;
                    rec.cmd_barrier_compute_rw();
                    self.record_conv_nhwc_to_nchw(
                        rec,
                        out_dtype == LSI4_DTYPE_F32,
                        b_nhwc,
                        by,
                        &tp,
                    )?;
                } else {
                    let col_g_bytes = (bs as usize * k_patch as usize * elem_bytes as usize).max(16);
                    let grp_out_bytes = (bs as usize * m_g as usize * out_eb).max(16);
                    let mut cgt = raw.col_g_tmp.lock().unwrap();
                    if cgt.as_ref().is_none_or(|buf| buf.byte_len() < col_g_bytes) {
                        *cgt = Some(self.create_rw_uninit_buf("vk_nat_conv_cg", col_g_bytes)?);
                    }
                    let mut gt = raw.grp_tmp.lock().unwrap();
                    if gt.as_ref().is_none_or(|buf| buf.byte_len() < grp_out_bytes) {
                        *gt = Some(self.create_rw_uninit_buf("vk_nat_conv_gt", grp_out_bytes)?);
                    }
                    let b_cg = VulkanBackend::buf_binding(cgt.as_ref().unwrap());
                    let b_gt = VulkanBackend::buf_binding(gt.as_ref().unwrap());
                    let grp_col_stride = (bs as u64) * (k_patch as u64) * (elem_bytes as u64);
                    let grp_y_stride = (m_g as u64) * (s_out as u64) * (out_eb as u64);
                    let tp_g = Lsi4ConvTransposeParams {
                        out_channels_per_group: m_g,
                        groups: 1,
                        spatial_out_elems: s_out,
                        batch_size: b,
                    };
                    for grp in 0..(g as usize) {
                        rec.cmd_barrier_compute_to_transfer();
                        rec.cmd_copy_buffer_regions(
                            b_col.0,
                            b_cg.0,
                            &[crate::backends::vulkan::loader::VkBufferCopy {
                                src_offset: (grp as u64) * grp_col_stride,
                                dst_offset: 0,
                                size: grp_col_stride,
                            }],
                        );
                        rec.cmd_barrier_transfer_to_compute();
                        raw.group_linears[grp].record_into_graph(
                            self, rec, b_cg, b_gt, act_dtype, out_dtype, bs,
                        )?;
                        rec.cmd_barrier_compute_rw();
                        self.record_conv_nhwc_to_nchw(
                            rec,
                            out_dtype == LSI4_DTYPE_F32,
                            b_gt,
                            b_nhwc,
                            &tp_g,
                        )?;
                        rec.cmd_barrier_compute_to_transfer();
                        rec.cmd_copy_buffer_regions(
                            b_nhwc.0,
                            by.0,
                            &[crate::backends::vulkan::loader::VkBufferCopy {
                                src_offset: 0,
                                dst_offset: by.1 + (grp as u64) * grp_y_stride,
                                size: grp_y_stride,
                            }],
                        );
                        rec.cmd_barrier_transfer_to_compute();
                    }
                }
                let _ = raw.shape_template;
                Ok(())
            }
        }
    }

    fn record_matrix_transpose(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        rows: u32,
        cols: u32,
        elem_bytes: u32,
    ) -> Result<(), String> {
        let tp = Lsi4ConvTransposeParams {
            out_channels_per_group: cols,
            groups: 1,
            spatial_out_elems: rows,
            batch_size: 1,
        };
        self.record_conv_nhwc_to_nchw(
            rec,
            elem_bytes == 4,
            vk_slice_binding(src),
            vk_slice_binding(dst),
            &tp,
        )
    }

    fn record_add2_rmsnorm(
        &self,
        rec: &mut Self::Recorder,
        residual_inout: BackboneBufSlice,
        delta: BackboneBufSlice,
        weight: BackboneBufSlice,
        out: BackboneBufSlice,
        n_rows: u32,
        d_cols: u32,
        in_dtype: u8,
        w_dtype: u8,
        out_dtype: u8,
        flags: u32,
        eps: f32,
        row_stride: u32,
    ) -> Result<(), String> {
        self.record_backbone_add2_rmsnorm(
            rec,
            vk_slice_binding(residual_inout),
            vk_slice_binding(delta),
            vk_slice_binding(weight),
            vk_slice_binding(out),
            n_rows,
            d_cols,
            in_dtype,
            w_dtype,
            out_dtype,
            flags,
            eps,
            row_stride,
        )
    }
}

// ============================================================================
// 5. Concrete HipBackend Operator Implementations (RDNA 4 Wave32 + hipBLASLt)
// ============================================================================

struct NativeRawHipDense {
    w_buf: Arc<HipBuffer<u8>>,
    bias_buf: Option<HipBuffer<u8>>,
    bias_dtype: u8,
    native_dtype: u8,
    m: usize,
    k: usize,
}

struct NativeRawHipPrequant {
    w_buf: Arc<HipBuffer<u8>>,
    bias_buf: Option<HipBuffer<u8>>,
    bias_dtype: u8,
    native_dtype: u8,
    m: usize,
    k: usize,
    tensor_scale_secondary: f32,
    rplan: Arc<RawMcHipPlan>,
    k16_bit: u32,
}

enum HipLinearOp {
    BitLock {
        plan: Arc<Lsi4LinearPlan>,
        n1_fast_k2048: bool,
    },
    NativeRawDense(NativeRawHipDense),
    NativeRawPrequant(NativeRawHipPrequant),
}

enum HipEmbedOp {
    BitLock(Arc<Lsi4EmbedPlan>),
    /// Zero-duplicate-VRAM tied embedding sharing `lm_head`'s `Lsi4LinearPlan` device buffers.
    BitLockTied(Arc<Lsi4LinearPlan>),
    NativeRaw {
        w_buf: Arc<HipBuffer<u8>>,
        v_rows: u32,
        k: u32,
        native_dtype: u8,
    },
}

struct NativeRawHipMoe {
    num_experts: usize,
    inter_dim: usize,
    hidden_dim: usize,
    gate_ops: Vec<HipLinearOp>,
    up_ops: Vec<HipLinearOp>,
    down_ops: Vec<HipLinearOp>,
    // Pre-allocated scratch buffers for zero-sync graph-capturable native MoE baseline
    d_gate: Mutex<Option<HipBuffer<u8>>>,
    d_up: Mutex<Option<HipBuffer<u8>>>,
    d_inter: Mutex<Option<HipBuffer<u8>>>,
    d_down_dt: Mutex<Option<HipBuffer<u8>>>,
    d_nat_f32: Mutex<Option<HipBuffer<u8>>>,
    d_exp_tab: HipBuffer<crate::common::gpu_abi_layout::Lsi4MoeExpertPtrs>,
}

enum HipMoeOp {
    BitLock(Arc<Lsi4MoeExpertsPlan>),
    NativeRaw(NativeRawHipMoe),
}

struct NativeRawHipConv {
    group_linears: Vec<HipLinearOp>,
    col_buf: Mutex<Option<HipBuffer<u8>>>,
    nhwc_buf: Mutex<Option<HipBuffer<u8>>>,
    grp_tmp: Mutex<Option<HipBuffer<u8>>>,
    col_g_tmp: Mutex<Option<HipBuffer<u8>>>,
}

enum HipConvOp {
    BitLock(Arc<Lsi4ConvPlan>),
    NativeRaw(NativeRawHipConv),
}

#[inline]
fn hip_slice_ptr(s: BackboneBufSlice) -> *mut c_void {
    s.device_ptr_u64() as usize as *mut c_void
}

fn build_native_raw_hip_linear_from_bytes(
    hip: &HipBackend,
    rt: &Lsi4Runtime,
    raw_w_bytes: &[u8],
    m: usize,
    k: usize,
    native_dtype: u8,
    host_aux: &LoadedHostAux,
    stats: &mut LoadStats,
) -> Result<HipLinearOp, String> {
    let is_dense_float = matches!(native_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16 | LSI4_DTYPE_F32)
        && host_aux.scale_bytes.is_none()
        && host_aux.qzeros_bytes.is_none()
        && host_aux.g_idx_bytes.is_none()
        && !host_aux.gptq_k_major
        && (host_aux.tensor_scale_secondary - 1.0).abs() == 0.0;

    let bias_buf = match host_aux.bias_bytes {
        Some(ref b) => Some(HipBuffer::<u8>::upload_raw(&hip.api_arc(), b)?.0),
        None => None,
    };

    if is_dense_float {
        let (wb, _) = HipBuffer::<u8>::upload_raw(&hip.api_arc(), raw_w_bytes)?;
        stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw_w_bytes.len() as u64);
        stats.native_raw_ops += 1;
        return Ok(HipLinearOp::NativeRawDense(NativeRawHipDense {
            w_buf: Arc::new(wb),
            bias_buf,
            bias_dtype: host_aux.bias_dtype,
            native_dtype,
            m,
            k,
        }));
    }

    // Pre-quantized raw unmodified `.safetensors` (`GPTQ`, `NVFP4`, `FP8`, `W8A8 INT8`) via raw HIP plan.
    let mut desc = TensorRuntimeDesc::default();
    desc.m_rows = m as u32;
    desc.k_cols = k as u32;
    desc.native_dtype = native_dtype;
    if RuntimeIntPrecisionTier::select(native_dtype, native_dtype).uses_bfp24() {
        desc.flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
    }
    if host_aux.scale_bytes.is_some() {
        desc.flags |= DESC_FLAG_HAS_SCALE;
    }
    if (host_aux.tensor_scale_secondary - 1.0).abs() > 0.0 {
        desc.flags |= DESC_FLAG_HAS_SCALE2;
    }
    if host_aux.qzeros_bytes.is_some() {
        desc.flags |= DESC_FLAG_HAS_QZEROS;
    }
    if host_aux.bias_bytes.is_some() {
        desc.flags |= DESC_FLAG_HAS_BIAS;
    }
    let aux_c = host_aux.to_lsi4_aux();
    let resolved: ResolvedAux = rt.resolve_aux_bundle(
        &desc,
        if host_aux.has_any() { Some(&aux_c) } else { None },
        LSI4_MEM_ALL_HOST,
        ptr::null_mut(),
    )?;
    let rplan = rt
        .try_get_or_build_raw_mc_hip_plan(
            &desc,
            raw_w_bytes.as_ptr() as *const c_void,
            raw_w_bytes.len(),
            PtrLocation::Host,
            &resolved,
            hip,
            ptr::null_mut(),
        )?
        .ok_or_else(|| {
            format!(
                "failed to bind raw HIP prequant plan for native_dtype={} ({}x{})",
                native_dtype, m, k
            )
        })?;
    let w_buf = if rplan.resident_w_buf.is_some() {
        // rplan already holds repacked resident weight in VRAM; allocate tiny 16B placeholder
        Arc::new(HipBuffer::<u8>::alloc_raw(&hip.api_arc(), 16)?)
    } else {
        let (wb, _) = HipBuffer::<u8>::upload_raw(&hip.api_arc(), raw_w_bytes)?;
        Arc::new(wb)
    };
    stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw_w_bytes.len() as u64);
    stats.native_raw_ops += 1;
    let k16_bit = Lsi4Runtime::choose_k16_anchor_bit(&desc, &resolved);
    Ok(HipLinearOp::NativeRawPrequant(NativeRawHipPrequant {
        w_buf,
        bias_buf,
        bias_dtype: host_aux.bias_dtype,
        native_dtype,
        m,
        k,
        tensor_scale_secondary: host_aux.tensor_scale_secondary,
        rplan,
        k16_bit,
    }))
}

fn load_native_raw_hip_linear(
    hip: &HipBackend,
    rt: &Lsi4Runtime,
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
    stats: &mut LoadStats,
) -> Result<HipLinearOp, String> {
    let (w_name, m, k, native_dtype, gptq_k_major) = resolve_raw_linear_meta(idx, prefix)?;
    let raw_bytes = idx.read_bytes(&w_name)?;
    let host_aux = LoadedHostAux::from_index(idx, &w_name, prefix, m, k, native_dtype, gptq_k_major)?;
    build_native_raw_hip_linear_from_bytes(hip, rt, &raw_bytes, m, k, native_dtype, &host_aux, stats)
}

fn exec_hip_linear_op(
    hip: &HipBackend,
    rt: &Lsi4Runtime,
    op: &HipLinearOp,
    x_ptr: *const c_void,
    y_ptr: *mut c_void,
    act_dtype: u8,
    out_dtype: u8,
    n_tokens: u32,
    stream: *mut c_void,
) -> Result<(), String> {
    match op {
        HipLinearOp::BitLock {
            plan,
            n1_fast_k2048,
        } => {
            let mem_flags = if *n1_fast_k2048 && n_tokens == 1 {
                LSI4_MEM_ALL_HIP_DEVICE | MEM_FLAG_HIP_N1_FAST_K2048
            } else {
                LSI4_MEM_ALL_HIP_DEVICE
            };
            rt.exec_linear_plan_with_mem(
                plan,
                x_ptr,
                y_ptr,
                act_dtype,
                out_dtype,
                n_tokens,
                mem_flags,
                stream,
            )
        }
        HipLinearOp::NativeRawDense(d) => {
            let hip_dt = match d.native_dtype {
                LSI4_DTYPE_BF16 => HIP_R_16BF,
                LSI4_DTYPE_F16 => HIP_R_16F,
                _ => HIP_R_32F,
            };
            let hip_bias_dt = match d.bias_dtype {
                LSI4_DTYPE_BF16 => HIP_R_16BF,
                LSI4_DTYPE_F16 => HIP_R_16F,
                _ => HIP_R_32F,
            };
            let bias_ptr = d
                .bias_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or(ptr::null());
            let n = n_tokens as usize;
            let cd_type = if out_dtype == LSI4_DTYPE_F32 {
                HIP_R_32F
            } else {
                hip_dt
            };
            let bias_type = if bias_ptr.is_null() {
                cd_type
            } else {
                hip_bias_dt
            };
            // Fuse bias directly inside hipBLASLt (each biased layer caches its own immutable mdesc
            // keyed by bias_ptr_key + no_workspace in HipBlasLtAlgoKey -> 0 mid-capture mutation,
            // 0 two-pass c_f32 -> BF16/FP16 double-rounding under Core Rule 14).
            let can_fuse = act_dtype == d.native_dtype
                && ((out_dtype == d.native_dtype
                    && (bias_ptr.is_null() || d.bias_dtype == d.native_dtype))
                    || out_dtype == LSI4_DTYPE_F32);
            // Match PyTorch F.linear default hipBLASLt workspace (`st.ws_buf` pre-warmed before
            // hipStreamBeginCapture in `ensure_decode_graph`; 0 double-rounding under Core Rule 14).
            let ws_override = None;
            let mut st = hip.blaslt_lock();
            if can_fuse
                && hip.hipblaslt_matmul_with_state_ws_cap(
                    &mut st,
                    d.w_buf.as_raw_ptr() as *const c_void,
                    x_ptr,
                    y_ptr,
                    bias_ptr,
                    d.m,
                    n,
                    d.k,
                    d.m,
                    hip_dt,
                    cd_type,
                    bias_type,
                    rt.vram_budget_bytes,
                    ws_override,
                    stream,
                )?
            {
                return Ok(());
            }
            // Strictly F32-output biased fallback (directly into y_ptr, 0 c_f32 scratch alloc,
            // 0 c_f32 -> BF16/FP16 double-rounding) if hipBLASLt declines mixed-dtype bias fusion
            // into F32 logits.
            if act_dtype == d.native_dtype && out_dtype == LSI4_DTYPE_F32 && !bias_ptr.is_null() {
                if hip.hipblaslt_matmul_with_state_ws_cap(
                    &mut st,
                    d.w_buf.as_raw_ptr() as *const c_void,
                    x_ptr,
                    y_ptr,
                    ptr::null(),
                    d.m,
                    n,
                    d.k,
                    d.m,
                    hip_dt,
                    HIP_R_32F,
                    HIP_R_32F,
                    rt.vram_budget_bytes,
                    ws_override,
                    stream,
                )? {
                    return hip.launch_epilogue_f32_to_out(
                        y_ptr as *const c_void,
                        bias_ptr,
                        y_ptr,
                        1.0,
                        d.m as u32,
                        n as u32,
                        d.bias_dtype as u32,
                        LSI4_DTYPE_F32 as u32,
                        1,
                        stream,
                    );
                }
            }
            Err(format!(
                "hipBLASLt raw baseline launch failed (zero-double-rounding gate: no c_f32 -> BF16/FP16 fallback) for ({}x{}, n={}, w_dt={}, act_dt={}, out_dt={}, has_bias={})",
                d.m, d.k, n, d.native_dtype, act_dtype, out_dtype, !bias_ptr.is_null()
            ))
        }
        HipLinearOp::NativeRawPrequant(p) => {
            let w_dev = p
                .rplan
                .resident_w_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or_else(|| p.w_buf.as_raw_ptr() as *const c_void);
            let perm_k_dev = p
                .rplan
                .perm_k_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or(ptr::null());
            let bias_dev = p
                .bias_buf
                .as_ref()
                .map(|b| b.as_raw_ptr() as *const c_void)
                .unwrap_or(ptr::null());
            let raw_flag = if p.rplan.is_raw_mode {
                MC_CALL_FLAG_RAW_MODE
            } else {
                0
            };
            let call_flags = MC_CALL_WRITE_ROWMAJOR_TYPED
                | MC_CALL_COMPACT_MODE
                | raw_flag
                | p.rplan.mc_fam_flags;
            rt.exec_mc_single_on_hip(
                w_dev,
                p.rplan.mc_plan_buf.as_raw_ptr() as *const c_void,
                perm_k_dev,
                ptr::null(),
                0,
                p.k16_bit,
                true,
                false,
                p.rplan.nat_views,
                ACT_VIEW_NONE,
                false,
                x_ptr,
                true,
                bias_dev,
                p.bias_dtype,
                y_ptr,
                p.tensor_scale_secondary,
                1.0,
                p.m as u32,
                n_tokens,
                p.k as u32,
                p.native_dtype,
                act_dtype,
                out_dtype,
                call_flags,
                p.rplan.fused_gemv_mode,
                0,
                None,
                hip,
                stream,
            )
        }
    }
}

impl BackendRunnerOps for HipBackend {
    type LinearOp = HipLinearOp;
    type EmbedOp = HipEmbedOp;
    type MoeOp = HipMoeOp;
    type ConvOp = HipConvOp;

    fn backend_code(&self) -> u32 {
        LSI4_BACKEND_HIP as u32
    }

    fn load_linear(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        sibling_tag: u32,
        stats: &mut LoadStats,
    ) -> Result<Self::LinearOp, String> {
        let n1_fast_k2048 = (sibling_tag & SIBLING_TAG_HIP_N1_FAST_K2048) != 0;
        let clean_tag = sibling_tag & !SIBLING_TAG_HIP_N1_FAST_K2048;
        if let Some(plan) = load_bitlock_linear_plan(rt, idx, prefix, clean_tag, stats)? {
            return Ok(HipLinearOp::BitLock {
                plan,
                n1_fast_k2048,
            });
        }
        load_native_raw_hip_linear(self, rt, idx, prefix, stats)
    }

    fn load_embed_and_tied_head(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        embed_prefix: &str,
        head_prefix: &str,
        tied: bool,
        stats: &mut LoadStats,
    ) -> Result<(Self::EmbedOp, Self::LinearOp), String> {
        let head_exists = find_bitlock_desc_planes_keys(idx, head_prefix).is_some()
            || idx.has_tensor(&format!("{}.weight", head_prefix))
            || idx.has_tensor(&format!("{}.qweight", head_prefix))
            || idx.has_tensor(&format!("{}.weight_packed", head_prefix));

        if tied && !head_exists {
            if let Some(head_plan) = load_bitlock_linear_plan(rt, idx, embed_prefix, 0, stats)? {
                return Ok((
                    HipEmbedOp::BitLockTied(Arc::clone(&head_plan)),
                    HipLinearOp::BitLock {
                        plan: head_plan,
                        n1_fast_k2048: false,
                    },
                ));
            }
            let head = load_native_raw_hip_linear(self, rt, idx, embed_prefix, stats)?;
            let embed = match &head {
                HipLinearOp::NativeRawDense(d) => HipEmbedOp::NativeRaw {
                    w_buf: Arc::clone(&d.w_buf),
                    v_rows: d.m as u32,
                    k: d.k as u32,
                    native_dtype: d.native_dtype,
                },
                _ => return Err("tied native HIP embedding must be dense float".to_string()),
            };
            return Ok((embed, head));
        }

        let embed = if let Some((dk, pk)) = find_bitlock_desc_planes_keys(idx, embed_prefix) {
            let desc = idx.read_desc(&dk)?;
            let planes = idx.read_bytes(&pk)?;
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(planes.len() as u64);
            let ep = rt.create_embed_plan(
                &desc,
                planes.as_ptr() as *const c_void,
                planes.len(),
                None,
                LSI4_MEM_ALL_HOST,
            )?;
            stats.bitlock_plans += 1;
            HipEmbedOp::BitLock(Arc::new(ep))
        } else {
            let w_name = format!("{}.weight", embed_prefix);
            let loc = idx
                .get_loc(&w_name)
                .ok_or_else(|| format!("missing embedding tensor '{}'", w_name))?;
            let raw = idx.read_bytes(&w_name)?;
            let dt = safetensors_dtype_to_code(&loc.meta.dtype);
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(raw.len() as u64);
            let (wb, _) = HipBuffer::<u8>::upload_raw(&self.api_arc(), &raw)?;
            stats.native_raw_ops += 1;
            HipEmbedOp::NativeRaw {
                w_buf: Arc::new(wb),
                v_rows: loc.meta.shape[0] as u32,
                k: loc.meta.shape[1] as u32,
                native_dtype: dt,
            }
        };
        let head = self.load_linear(rt, idx, head_prefix, 0, stats)?;
        Ok((embed, head))
    }

    fn load_moe_experts(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        experts_prefix: &str,
        arch: ModelArch,
        num_experts: usize,
        inter_dim: usize,
        hidden_dim: usize,
        stats: &mut LoadStats,
    ) -> Result<Self::MoeOp, String> {
        if let Some(plan) = load_bitlock_moe_plan(
            rt,
            idx,
            experts_prefix,
            arch,
            num_experts,
            inter_dim,
            hidden_dim,
            stats,
        )? {
            return Ok(HipMoeOp::BitLock(plan));
        }

        // Native raw unmodified MoE experts on HIP (`hipBLASLt` / `RawMcHipPlan` + `moe_combine_rne`).
        let mut gate_ops = Vec::with_capacity(num_experts);
        let mut up_ops = Vec::with_capacity(num_experts);
        let mut down_ops = Vec::with_capacity(num_experts);
        let empty_aux = LoadedHostAux {
            tensor_scale_secondary: 1.0,
            ..Default::default()
        };

        let gu_k = format!("{}.gate_up_proj", experts_prefix);
        let dn_k = format!("{}.down_proj", experts_prefix);
        if idx.has_tensor(&gu_k) && idx.has_tensor(&dn_k) {
            let gu_dt = safetensors_dtype_to_code(&idx.get_loc(&gu_k).unwrap().meta.dtype);
            let dn_dt = safetensors_dtype_to_code(&idx.get_loc(&dn_k).unwrap().meta.dtype);
            let gu_bytes = idx.read_bytes(&gu_k)?;
            let dn_bytes = idx.read_bytes(&dn_k)?;
            let gu_eb = gu_bytes.len() / num_experts;
            let gu_hb = gu_eb / 2;
            let dn_eb = dn_bytes.len() / num_experts;
            for e in 0..num_experts {
                gate_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &gu_bytes[e * gu_eb..e * gu_eb + gu_hb],
                    inter_dim,
                    hidden_dim,
                    gu_dt,
                    &empty_aux,
                    stats,
                )?);
                up_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &gu_bytes[e * gu_eb + gu_hb..(e + 1) * gu_eb],
                    inter_dim,
                    hidden_dim,
                    gu_dt,
                    &empty_aux,
                    stats,
                )?);
                down_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &dn_bytes[e * dn_eb..(e + 1) * dn_eb],
                    hidden_dim,
                    inter_dim,
                    dn_dt,
                    &empty_aux,
                    stats,
                )?);
            }
        } else if idx.has_tensor(&format!("{}.gate_proj", experts_prefix))
            && idx.has_tensor(&format!("{}.up_proj", experts_prefix))
            && idx.has_tensor(&dn_k)
        {
            let g_k = format!("{}.gate_proj", experts_prefix);
            let u_k = format!("{}.up_proj", experts_prefix);
            let g_dt = safetensors_dtype_to_code(&idx.get_loc(&g_k).unwrap().meta.dtype);
            let u_dt = safetensors_dtype_to_code(&idx.get_loc(&u_k).unwrap().meta.dtype);
            let d_dt = safetensors_dtype_to_code(&idx.get_loc(&dn_k).unwrap().meta.dtype);
            let g_bytes = idx.read_bytes(&g_k)?;
            let u_bytes = idx.read_bytes(&u_k)?;
            let d_bytes = idx.read_bytes(&dn_k)?;
            let g_eb = g_bytes.len() / num_experts;
            let u_eb = u_bytes.len() / num_experts;
            let d_eb = d_bytes.len() / num_experts;
            for e in 0..num_experts {
                gate_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &g_bytes[e * g_eb..(e + 1) * g_eb],
                    inter_dim,
                    hidden_dim,
                    g_dt,
                    &empty_aux,
                    stats,
                )?);
                up_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &u_bytes[e * u_eb..(e + 1) * u_eb],
                    inter_dim,
                    hidden_dim,
                    u_dt,
                    &empty_aux,
                    stats,
                )?);
                down_ops.push(build_native_raw_hip_linear_from_bytes(
                    self,
                    rt,
                    &d_bytes[e * d_eb..(e + 1) * d_eb],
                    hidden_dim,
                    inter_dim,
                    d_dt,
                    &empty_aux,
                    stats,
                )?);
            }
        } else {
            let (gn, un, dn) =
                if matches!(arch, ModelArch::UniversalDiverseMoe(MoeLayout::PerExpert2d)) {
                    ("w1", "w3", "w2")
                } else {
                    ("gate_proj", "up_proj", "down_proj")
                };
            for e in 0..num_experts {
                gate_ops.push(load_native_raw_hip_linear(
                    self,
                    rt,
                    idx,
                    &format!("{}.{}.{}", experts_prefix, e, gn),
                    stats,
                )?);
                up_ops.push(load_native_raw_hip_linear(
                    self,
                    rt,
                    idx,
                    &format!("{}.{}.{}", experts_prefix, e, un),
                    stats,
                )?);
                down_ops.push(load_native_raw_hip_linear(
                    self,
                    rt,
                    idx,
                    &format!("{}.{}.{}", experts_prefix, e, dn),
                    stats,
                )?);
            }
        }

        // Build `Lsi4MoeExpertPtrs` mapping each expert `e` to its native F32 slot `e` in `d_nat_f32`
        // so `launch_rdna4_moe_combine_rne` performs exact zero-sync routing combine!
        let mut host_tab = Vec::with_capacity(num_experts);
        for e in 0..num_experts {
            let mut ep = crate::common::gpu_abi_layout::Lsi4MoeExpertPtrs::default();
            ep.expert_index_u32 = e as u32;
            ep.expert_flags_u32 = crate::common::gpu_abi_layout::LSI4_MOE_EXPERT_FLAG_ACTIVE
                | crate::common::gpu_abi_layout::LSI4_MOE_EXPERT_FLAG_NATIVE_HIPBLASLT;
            ep.down.m_total_rows_u32 = e as u32;
            host_tab.push(ep);
        }
        let (d_exp_tab, _) = HipBuffer::upload_raw(&self.api_arc(), &host_tab)?;
        Ok(HipMoeOp::NativeRaw(NativeRawHipMoe {
            num_experts,
            inter_dim,
            hidden_dim,
            gate_ops,
            up_ops,
            down_ops,
            d_gate: Mutex::new(None),
            d_up: Mutex::new(None),
            d_inter: Mutex::new(None),
            d_down_dt: Mutex::new(None),
            d_nat_f32: Mutex::new(None),
            d_exp_tab,
        }))
    }

    fn load_conv(
        &self,
        rt: &Lsi4Runtime,
        idx: &SafetensorsCheckpointIndex,
        prefix: &str,
        shape_template: &Lsi4Conv3dShapeC,
        stats: &mut LoadStats,
    ) -> Result<Self::ConvOp, String> {
        if let Some((dk, pk)) = find_bitlock_desc_planes_keys(idx, prefix) {
            let desc = idx.read_desc(&dk)?;
            let planes = idx.read_bytes(&pk)?;
            let host_aux = LoadedHostAux::from_index(
                idx,
                &format!("{}.weight", prefix),
                prefix,
                desc.m_rows as usize,
                desc.k_cols as usize,
                desc.native_dtype,
                false,
            )?;
            let aux_c = host_aux.to_lsi4_aux();
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(planes.len() as u64);
            let plan = rt.create_conv_plan(
                &desc,
                planes.as_ptr() as *const c_void,
                planes.len(),
                if host_aux.has_any() { Some(&aux_c) } else { None },
                shape_template,
                LSI4_MEM_ALL_HOST,
            )?;
            stats.bitlock_plans += 1;
            return Ok(HipConvOp::BitLock(Arc::new(plan)));
        }

        let w_name = format!("{}.weight", prefix);
        let loc = idx
            .get_loc(&w_name)
            .ok_or_else(|| format!("missing conv weight '{}'", w_name))?;
        let raw_w = idx.read_bytes(&w_name)?;
        let dt = safetensors_dtype_to_code(&loc.meta.dtype);
        let groups = shape_template.groups.max(1) as usize;
        let out_c = shape_template.out_channels as usize;
        let m_g = out_c / groups;
        let k_patch = ((shape_template.in_channels / shape_template.groups)
            * shape_template.k_d
            * shape_template.k_h
            * shape_template.k_w) as usize;
        let host_aux = LoadedHostAux::from_index(idx, &w_name, prefix, out_c, k_patch, dt, false)?;
        let row_bytes = dtype_byte_len(dt, k_patch);
        let bias_elem_bytes = if host_aux.bias_bytes.is_some() {
            dtype_byte_len(host_aux.bias_dtype, 1)
        } else {
            0
        };
        let mut group_linears = Vec::with_capacity(groups);
        for g in 0..groups {
            let w_slice = &raw_w[g * m_g * row_bytes..(g + 1) * m_g * row_bytes];
            let mut g_aux = LoadedHostAux {
                tensor_scale_secondary: host_aux.tensor_scale_secondary,
                bias_dtype: host_aux.bias_dtype,
                ..Default::default()
            };
            if let Some(ref bb) = host_aux.bias_bytes {
                g_aux.bias_bytes =
                    Some(bb[g * m_g * bias_elem_bytes..(g + 1) * m_g * bias_elem_bytes].to_vec());
            }
            group_linears.push(build_native_raw_hip_linear_from_bytes(
                self, rt, w_slice, m_g, k_patch, dt, &g_aux, stats,
            )?);
        }
        Ok(HipConvOp::NativeRaw(NativeRawHipConv {
            group_linears,
            col_buf: Mutex::new(None),
            nhwc_buf: Mutex::new(None),
            grp_tmp: Mutex::new(None),
            col_g_tmp: Mutex::new(None),
        }))
    }

    fn record_linear(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::LinearOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        exec_hip_linear_op(
            self,
            rt,
            op,
            hip_slice_ptr(x) as *const c_void,
            hip_slice_ptr(y),
            act_dtype,
            out_dtype,
            n_tokens,
            rec.stream,
        )
    }

    fn record_embed(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::EmbedOp,
        ids: BackboneBufSlice,
        id_dtype: u8,
        y: BackboneBufSlice,
        out_dtype: u8,
        n_tokens: u32,
    ) -> Result<(), String> {
        let ids_ptr = hip_slice_ptr(ids) as *const c_void;
        let y_ptr = hip_slice_ptr(y);
        match op {
            HipEmbedOp::BitLock(ep) => rt.exec_embed_plan(
                ep,
                ids_ptr,
                id_dtype,
                y_ptr,
                out_dtype,
                n_tokens,
                LSI4_MEM_ALL_HIP_DEVICE,
                rec.stream,
            ),
            HipEmbedOp::BitLockTied(lp) => {
                let dtypes_flags = (lp.desc.native_dtype as u32)
                    | ((out_dtype as u32) << 8)
                    | ((id_dtype as u32) << 16);
                match &lp.fast {
                    PrecompiledLinearFast::ExactFunnelHip { chunks, .. } => {
                        for (row_start, m_chunk, planes_dev, _, v3p) in chunks {
                            self.launch_v3_embed_gather_gpu(
                                *planes_dev,
                                v3p.plan_desc_buf.as_raw_ptr() as *const c_void,
                                ids_ptr,
                                ptr::null(),
                                0,
                                y_ptr,
                                lp.resolved_aux.tensor_scale_secondary,
                                lp.resolved_aux.post_scale_f32,
                                *m_chunk as u32,
                                lp.desc.k_cols,
                                n_tokens,
                                dtypes_flags,
                                *row_start as u32,
                                rec.stream,
                            )?;
                        }
                        Ok(())
                    }
                    PrecompiledLinearFast::MatrixCoreSingle {
                        planes_dev,
                        sign_mask_dev,
                        sign_seed_u64,
                        m,
                        k,
                        tensor_scale_secondary,
                        post_scale_f32,
                        _keep_v3: Some(ref v3p),
                        ..
                    } => self.launch_v3_embed_gather_gpu(
                        *planes_dev,
                        v3p.plan_desc_buf.as_raw_ptr() as *const c_void,
                        ids_ptr,
                        *sign_mask_dev,
                        *sign_seed_u64,
                        y_ptr,
                        *tensor_scale_secondary,
                        *post_scale_f32,
                        *m,
                        *k,
                        n_tokens,
                        dtypes_flags,
                        0,
                        rec.stream,
                    ),
                    PrecompiledLinearFast::NativeFloatHipBlasLt {
                        w_dev,
                        native_dtype,
                        m,
                        k,
                        post_scale_f32,
                        ..
                    } => {
                        let raw_fl = (*native_dtype as u32)
                            | ((out_dtype as u32) << 8)
                            | ((id_dtype as u32) << 16)
                            | (1u32 << 31);
                        self.launch_v3_embed_gather_gpu(
                            *w_dev,
                            ptr::null(),
                            ids_ptr,
                            ptr::null(),
                            0,
                            y_ptr,
                            1.0,
                            *post_scale_f32,
                            *m as u32,
                            *k as u32,
                            n_tokens,
                            raw_fl,
                            0,
                            rec.stream,
                        )
                    }
                    _ => Err("unsupported tied HIP lm_head plan for embed gather".to_string()),
                }
            }
            HipEmbedOp::NativeRaw {
                w_buf,
                v_rows,
                k,
                native_dtype,
            } => {
                let dtypes_flags = (*native_dtype as u32)
                    | ((out_dtype as u32) << 8)
                    | ((id_dtype as u32) << 16)
                    | (1u32 << 31);
                self.launch_v3_embed_gather_gpu(
                    w_buf.as_raw_ptr() as *const c_void,
                    ptr::null(),
                    ids_ptr,
                    ptr::null(),
                    0,
                    y_ptr,
                    1.0,
                    1.0,
                    *v_rows,
                    *k,
                    n_tokens,
                    dtypes_flags,
                    0,
                    rec.stream,
                )
            }
        }
    }

    fn record_moe_experts(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::MoeOp,
        x: BackboneBufSlice,
        top_ids: BackboneBufSlice,
        top_w: BackboneBufSlice,
        y: BackboneBufSlice,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        torch_stage_rne: bool,
    ) -> Result<(), String> {
        let x_ptr = hip_slice_ptr(x) as *const c_void;
        let ids_ptr = hip_slice_ptr(top_ids) as *const c_void;
        let w_ptr = hip_slice_ptr(top_w) as *const c_void;
        let y_ptr = hip_slice_ptr(y);
        match op {
            HipMoeOp::BitLock(plan) => {
                let mut mfl = LSI4_MEM_ALL_HIP_DEVICE;
                if torch_stage_rne {
                    mfl |= LSI4_MEM_FLAG_MOE_TORCH_STAGE_RNE;
                }
                rt.exec_moe_experts_plan(
                    plan, x_ptr, ids_ptr, w_ptr, y_ptr, act_dtype, out_dtype, n_tokens, top_k, mfl,
                    rec.stream,
                )
            }
            HipMoeOp::NativeRaw(raw) => {
                let n = n_tokens as usize;
                let inter_bytes = dtype_byte_len(act_dtype, n * raw.inter_dim).max(16);
                let nat_f32_bytes = (raw.num_experts * n * raw.hidden_dim * 4).max(16);
                let is_capturing = rec.is_capturing;
                let ensure_hip = |slot: &Mutex<Option<HipBuffer<u8>>>, need: usize| -> Result<(*mut c_void, usize), String> {
                    let mut g = slot.lock().unwrap();
                    if g.as_ref().is_none_or(|b| b.byte_len() < need) {
                        if is_capturing {
                            return Err(format!(
                                "NativeRawHipMoe scratch buffer undersized ({} bytes needed) during hipGraph capture — pre-warm before hipStreamBeginCapture",
                                need
                            ));
                        }
                        *g = Some(HipBuffer::<u8>::alloc_raw(&self.api_arc(), need)?);
                    }
                    let b = g.as_ref().unwrap();
                    Ok((b.as_raw_ptr() as *mut c_void, b.byte_len()))
                };
                let (dg, dg_len) = ensure_hip(&raw.d_gate, inter_bytes)?;
                let (du, du_len) = ensure_hip(&raw.d_up, inter_bytes)?;
                let (di, di_len) = ensure_hip(&raw.d_inter, inter_bytes)?;
                let down_dt_bytes = dtype_byte_len(act_dtype, n * raw.hidden_dim).max(16);
                let stage_direct_dt =
                    torch_stage_rne && matches!(act_dtype, LSI4_DTYPE_BF16 | LSI4_DTYPE_F16);
                let (ddt, ddt_len) = if stage_direct_dt {
                    ensure_hip(&raw.d_down_dt, down_dt_bytes)?
                } else {
                    (ptr::null_mut(), 0)
                };
                let (dn, dn_len) = ensure_hip(&raw.d_nat_f32, nat_f32_bytes)?;
                let g_slice = BackboneBufSlice {
                    raw_handle: dg as usize as u64,
                    byte_offset: 0,
                    byte_len: dg_len as u64,
                };
                let u_slice = BackboneBufSlice {
                    raw_handle: du as usize as u64,
                    byte_offset: 0,
                    byte_len: du_len as u64,
                };
                let i_slice = BackboneBufSlice {
                    raw_handle: di as usize as u64,
                    byte_offset: 0,
                    byte_len: di_len as u64,
                };
                let slot_stride_bytes = n * raw.hidden_dim * 4;
                let ddt_slice = BackboneBufSlice {
                    raw_handle: ddt as usize as u64,
                    byte_offset: 0,
                    byte_len: ddt_len as u64,
                };
                let widen_dt_pk = (act_dtype as u32) | ((LSI4_DTYPE_F32 as u32) << 24);
                let widen_elems = (n * raw.hidden_dim) as u32;
                for e in 0..raw.num_experts {
                    exec_hip_linear_op(
                        self,
                        rt,
                        &raw.gate_ops[e],
                        x_ptr,
                        dg,
                        act_dtype,
                        act_dtype,
                        n_tokens,
                        rec.stream,
                    )?;
                    exec_hip_linear_op(
                        self,
                        rt,
                        &raw.up_ops[e],
                        x_ptr,
                        du,
                        act_dtype,
                        act_dtype,
                        n_tokens,
                        rec.stream,
                    )?;
                    self.record_elem_swiglu_mul(
                        rec,
                        g_slice,
                        u_slice,
                        None,
                        i_slice,
                        (n * raw.inter_dim) as u32,
                        raw.inter_dim as u32,
                        act_dtype,
                        act_dtype,
                        0,
                        0,
                    )?;
                    let dst_e = unsafe { (dn as *mut u8).add(e * slot_stride_bytes) as *mut c_void };
                    if stage_direct_dt {
                        // Single-step RNE directly into dedicated d_down_dt (act_dtype = BF16/FP16)
                        // with 0 intermediate FP32 double-rounding, then exact bit-widen (op_kind=3,
                        // S=1, 1 load/elem, exact -0.0/Inf/NaN preservation) into the FP32 combine slot (Core Rule 14).
                        exec_hip_linear_op(
                            self,
                            rt,
                            &raw.down_ops[e],
                            di as *const c_void,
                            ddt,
                            act_dtype,
                            act_dtype,
                            n_tokens,
                            rec.stream,
                        )?;
                        let dst_slice = BackboneBufSlice {
                            raw_handle: dn as usize as u64,
                            byte_offset: (e * slot_stride_bytes) as u64,
                            byte_len: dn_len.saturating_sub(e * slot_stride_bytes) as u64,
                        };
                        self.record_elem_residual_and_fusion(
                            rec,
                            ddt_slice,
                            None,
                            None,
                            dst_slice,
                            3,
                            widen_elems,
                            1,
                            widen_elems,
                            0,
                            widen_dt_pk,
                            0,
                            0,
                            0,
                            1.0,
                            0.0,
                        )?;
                    } else {
                        exec_hip_linear_op(
                            self,
                            rt,
                            &raw.down_ops[e],
                            di as *const c_void,
                            dst_e,
                            act_dtype,
                            LSI4_DTYPE_F32,
                            n_tokens,
                            rec.stream,
                        )?;
                    }
                }
                let combine_dt = (out_dtype as u32)
                    | if torch_stage_rne {
                        crate::common::gpu_abi_layout::LSI4_MOE_DTYPE_FLAG_TORCH_STAGE_RNE
                    } else {
                        0
                    };
                self.launch_rdna4_moe_combine_rne(
                    act_dtype == LSI4_DTYPE_F32 || out_dtype == LSI4_DTYPE_F32,
                    raw.d_exp_tab.as_raw_ptr() as *const c_void,
                    ids_ptr,
                    w_ptr,
                    ptr::null(),
                    dn as *const c_void,
                    y_ptr,
                    raw.num_experts as u32,
                    n_tokens,
                    top_k,
                    raw.hidden_dim as u32,
                    combine_dt,
                    rec.stream,
                )
            }
        }
    }

    fn record_conv(
        &self,
        rt: &Lsi4Runtime,
        rec: &mut Self::Recorder,
        op: &Self::ConvOp,
        x: BackboneBufSlice,
        y: BackboneBufSlice,
        shape: &Lsi4Conv3dShapeC,
        act_dtype: u8,
        out_dtype: u8,
    ) -> Result<(), String> {
        let x_ptr = hip_slice_ptr(x) as *const c_void;
        let y_ptr = hip_slice_ptr(y);
        match op {
            HipConvOp::BitLock(plan) => rt.exec_conv_plan(
                plan,
                x_ptr,
                y_ptr,
                act_dtype,
                out_dtype,
                shape.batch_size,
                shape.d_in,
                shape.h_in,
                shape.w_in,
                LSI4_MEM_ALL_HIP_DEVICE,
                rec.stream,
            ),
            HipConvOp::NativeRaw(raw) => {
                let (st, p, tp, bs) = derive_runtime_conv_params(shape, 0, 0, 0, 0)?;
                let b = p.batch_size;
                let g = st.groups;
                let m_g = st.m_g;
                let k_patch = st.k_patch;
                let s_out = p.spatial_out_elems;
                let elem_bytes = dtype_byte_len(act_dtype, 1) as u32;
                let out_eb = dtype_byte_len(out_dtype, 1) as u32;
                let col_bytes = ((g * bs * k_patch) as usize * elem_bytes as usize).max(16);
                let nhwc_bytes = ((b * s_out * st.out_channels) as usize * out_eb as usize).max(16);
                let is_capturing = rec.is_capturing;
                let ensure = |slot: &Mutex<Option<HipBuffer<u8>>>, need: usize| -> Result<*mut c_void, String> {
                    let mut guard = slot.lock().unwrap();
                    if guard.as_ref().is_none_or(|buf| buf.byte_len() < need) {
                        if is_capturing {
                            return Err(format!(
                                "NativeRawHipConv scratch buffer undersized ({} bytes needed) during hipGraph capture",
                                need
                            ));
                        }
                        *guard = Some(HipBuffer::<u8>::alloc_raw(&self.api_arc(), need)?);
                    }
                    Ok(guard.as_ref().unwrap().as_raw_ptr() as *mut c_void)
                };
                let col_ptr = ensure(&raw.col_buf, col_bytes)?;
                let nhwc_ptr = ensure(&raw.nhwc_buf, nhwc_bytes)?;

                self.launch_rdna4_conv3d_im2col(
                    act_dtype == LSI4_DTYPE_F32,
                    x_ptr,
                    col_ptr,
                    &p,
                    rec.stream,
                )?;
                if g == 1 {
                    exec_hip_linear_op(
                        self,
                        rt,
                        &raw.group_linears[0],
                        col_ptr as *const c_void,
                        nhwc_ptr,
                        act_dtype,
                        out_dtype,
                        bs,
                        rec.stream,
                    )?;
                    self.launch_rdna4_conv_nhwc_to_nchw(
                        out_dtype == LSI4_DTYPE_F32,
                        nhwc_ptr as *const c_void,
                        y_ptr,
                        &tp,
                        rec.stream,
                    )
                } else {
                    let grp_col_stride = (bs as usize) * (k_patch as usize) * (elem_bytes as usize);
                    let grp_y_stride = (m_g as usize) * (s_out as usize) * (out_eb as usize);
                    let gt_ptr = ensure(&raw.grp_tmp, grp_y_stride.max(16))?;
                    let _ = &raw.col_g_tmp;
                    let tp_g = Lsi4ConvTransposeParams {
                        out_channels_per_group: m_g,
                        groups: 1,
                        spatial_out_elems: s_out,
                        batch_size: b,
                    };
                    for grp in 0..(g as usize) {
                        let c_src = unsafe { (col_ptr as *const u8).add(grp * grp_col_stride) as *const c_void };
                        let y_dst = unsafe { (y_ptr as *mut u8).add(grp * grp_y_stride) as *mut c_void };
                        exec_hip_linear_op(
                            self,
                            rt,
                            &raw.group_linears[grp],
                            c_src,
                            gt_ptr,
                            act_dtype,
                            out_dtype,
                            bs,
                            rec.stream,
                        )?;
                        self.launch_rdna4_conv_nhwc_to_nchw(
                            out_dtype == LSI4_DTYPE_F32,
                            gt_ptr as *const c_void,
                            y_dst,
                            &tp_g,
                            rec.stream,
                        )?;
                    }
                    Ok(())
                }
            }
        }
    }

    fn record_matrix_transpose(
        &self,
        rec: &mut Self::Recorder,
        src: BackboneBufSlice,
        dst: BackboneBufSlice,
        rows: u32,
        cols: u32,
        elem_bytes: u32,
    ) -> Result<(), String> {
        let tp = Lsi4ConvTransposeParams {
            out_channels_per_group: cols,
            groups: 1,
            spatial_out_elems: rows,
            batch_size: 1,
        };
        self.launch_rdna4_conv_nhwc_to_nchw(
            elem_bytes == 4,
            hip_slice_ptr(src) as *const c_void,
            hip_slice_ptr(dst),
            &tp,
            rec.stream,
        )
    }
}

// ============================================================================
// 6. Generic Backend-Agnostic Model Representation & Forward/Decode/Graph Core
// ============================================================================

struct NormWeights<B: GpuBackboneBackend> {
    weight: B::Buffer,
    weight_dtype: u8,
    num_elems: usize,
    bias: Option<(B::Buffer, u8)>,
}

enum AttnBlock<B: BackendRunnerOps> {
    SplitQkv {
        q_proj: B::LinearOp,
        k_proj: B::LinearOp,
        v_proj: B::LinearOp,
        o_proj: B::LinearOp,
        q_norm: Option<NormWeights<B>>,
        k_norm: Option<NormWeights<B>>,
    },
    FusedGptNeoX {
        qkv_proj: B::LinearOp,
        dense: B::LinearOp,
    },
}

enum MlpBlock<B: BackendRunnerOps> {
    SwiGlu {
        gate_proj: B::LinearOp,
        up_proj: B::LinearOp,
        down_proj: B::LinearOp,
    },
    Gelu {
        up_proj: B::LinearOp,
        down_proj: B::LinearOp,
        tanh_approx: bool,
    },
    SparseMoe {
        router_gate: B::LinearOp,
        experts: B::MoeOp,
        shared_expert: Option<(B::LinearOp, B::LinearOp, B::LinearOp, B::LinearOp)>,
    },
}

struct DecoderLayer<B: BackendRunnerOps> {
    input_norm: NormWeights<B>,
    attn: AttnBlock<B>,
    post_attn_norm: NormWeights<B>,
    mlp: MlpBlock<B>,
}

struct VisionEncoderLayer<B: BackendRunnerOps> {
    norm1: NormWeights<B>,
    q_proj: B::LinearOp,
    k_proj: B::LinearOp,
    v_proj: B::LinearOp,
    out_proj: B::LinearOp,
    norm2: NormWeights<B>,
    fc1: B::LinearOp,
    fc2: B::LinearOp,
}

struct VlmFrontend<B: BackendRunnerOps> {
    patch_embed: B::ConvOp,
    patch_shape: Lsi4Conv3dShapeC,
    cls_token: B::Buffer,
    cls_dtype: u8,
    pos_embed: B::Buffer,
    pos_dtype: u8,
    encoder_layers: Vec<VisionEncoderLayer<B>>,
    post_norm: NormWeights<B>,
    video_proj: B::ConvOp,
    video_shape: Lsi4Conv3dShapeC,
    proj_linear_1: B::LinearOp,
    proj_linear_2: B::LinearOp,
    // Pre-allocated input & scratch buffers (`0` runtime allocs / `0` stream syncs in `run_prefill`)
    pv_buf: B::Buffer,
    pvv_buf: B::Buffer,
    b_patch_nchw: B::Buffer,
    b_patch_seq: B::Buffer,
    b_vis: B::Buffer,
    b_vnorm: B::Buffer,
    b_vq: B::Buffer,
    b_vk: B::Buffer,
    b_vv: B::Buffer,
    b_vattn: B::Buffer,
    b_vproj: B::Buffer,
    b_vfc1: B::Buffer,
    b_vid_nchw: B::Buffer,
    b_vid_seq: B::Buffer,
    b_vis_mean: B::Buffer,
    b_vid_mean: B::Buffer,
    b_mm_pool: B::Buffer,
    b_mm_l1: B::Buffer,
    b_mm_proj: B::Buffer,
}

struct AudioFrontend<B: BackendRunnerOps> {
    conv1: B::ConvOp,
    conv1_shape: Lsi4Conv3dShapeC,
    conv2: B::ConvOp,
    conv2_shape: Lsi4Conv3dShapeC,
    grouped_conv: B::ConvOp,
    grouped_shape: Lsi4Conv3dShapeC,
    depthwise_w: B::Buffer,
    depthwise_dtype: u8,
    embed_positions: B::Buffer,
    embed_pos_dtype: u8,
    enc_norm1: NormWeights<B>,
    enc_q: B::LinearOp,
    enc_k: B::LinearOp,
    enc_v: B::LinearOp,
    enc_out: B::LinearOp,
    enc_norm2: NormWeights<B>,
    enc_fc1: B::LinearOp,
    enc_fc2: B::LinearOp,
    enc_final_norm: NormWeights<B>,
    audio_projector: B::LinearOp,
    // Pre-allocated input & scratch buffers (`0` runtime allocs / `0` stream syncs in `run_prefill`)
    mel_buf: B::Buffer,
    b_c1: B::Buffer,
    b_c2: B::Buffer,
    b_cg: B::Buffer,
    b_dw: B::Buffer,
    b_seq: B::Buffer,
    b_anorm: B::Buffer,
    b_aq: B::Buffer,
    b_ak: B::Buffer,
    b_av: B::Buffer,
    b_aattn: B::Buffer,
    b_aproj: B::Buffer,
    b_afc1: B::Buffer,
    b_amean: B::Buffer,
    b_asum: B::Buffer,
}

struct ModelWorkspace<B: GpuBackboneBackend> {
    max_seq_len: usize,
    max_prefill_n: usize,
    // Static KV cache: [num_layers] of [n_kv_heads, max_seq_len, head_dim]
    k_caches: Vec<B::Buffer>,
    v_caches: Vec<B::Buffer>,
    // Decode control buffers (all offset 0, zero alignment hazards!)
    prompt_ids_buf: B::Buffer,
    cur_tok_buf: B::Buffer,
    spec_tokens_buf: B::Buffer,
    gen_tokens_buf: B::Buffer,
    decode_state_buf: B::Buffer,
    // Decoder activation scratch (resized to max_prefill_n >= 8)
    hidden_buf: B::Buffer,
    norm_buf: B::Buffer,
    q_buf: B::Buffer,
    k_buf: B::Buffer,
    v_buf: B::Buffer,
    qkv_buf: B::Buffer,
    q_rot_buf: B::Buffer,
    attn_out_buf: B::Buffer,
    proj_out_buf: B::Buffer,
    mlp_norm_buf: B::Buffer,
    gate_buf: B::Buffer,
    up_buf: B::Buffer,
    inter_buf: B::Buffer,
    mlp_out_buf: B::Buffer,
    // MoE scratch
    router_logits_buf: B::Buffer,
    top_ids_buf: B::Buffer,
    top_w_buf: B::Buffer,
    shared_inter_buf: B::Buffer,
    shared_out_buf: B::Buffer,
    shared_gate_buf: B::Buffer,
    // Logits scratch (up to 16 rows for zero-flip K <= 15 self-speculative verification)
    last_hidden_buf: B::Buffer,
    logits_buf: B::Buffer,
    // Reusable captured decode graphs (N=1 chunks, K_draft <= 15 self-spec, and K_tail in 2..=14)
    decode_graph_chunks: Vec<B::Graph>,
    spec_decode_graph: Option<B::Graph>,
    spec_tail_graphs: [Option<B::Graph>; 16],
}

struct ModelRunnerCore<B: BackendRunnerOps> {
    rt: Arc<Lsi4Runtime>,
    cfg: ModelConfig,
    info: Lsi4ModelRunnerInfo,
    embed: B::EmbedOp,
    layers: Vec<DecoderLayer<B>>,
    final_norm: NormWeights<B>,
    lm_head: B::LinearOp,
    vlm_frontend: Option<VlmFrontend<B>>,
    audio_frontend: Option<AudioFrontend<B>>,
    can_bf16_self_spec: bool,
    spec_enabled: AtomicBool,
    spec_k_draft: u32,
    ws: Mutex<ModelWorkspace<B>>,
}

/// Select default `BF16` self-speculative draft token count `K`: returns `7` (`N_ver = 8`,
/// filling one exact `N_TILE_COOP = 8` `SINT8 CoopMat` verification tile while keeping
/// `LSI4_SELF_SPEC_K` `clamp(3, 15)` and `N <= 16` Verify support intact).
///
/// Used by: `ModelRunnerImpl::load` and `model_runner` unit tests.
/// Calls: None.
#[inline]
fn select_default_bf16_self_spec_k(_all_bf16_draft_eligible: bool) -> u32 {
    7u32
}

fn load_norm_weights<B: GpuBackboneBackend>(
    b: &B,
    idx: &SafetensorsCheckpointIndex,
    prefix: &str,
    with_bias: bool,
    stats: &mut LoadStats,
) -> Result<NormWeights<B>, String> {
    let wk = format!("{}.weight", prefix);
    let wloc = idx
        .get_loc(&wk)
        .ok_or_else(|| format!("missing norm weight '{}'", wk))?;
    let wdt = safetensors_dtype_to_code(&wloc.meta.dtype);
    let wbytes = idx.read_bytes(&wk)?;
    let num_elems = wbytes.len() / dtype_byte_len(wdt, 1).max(1);
    stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(wbytes.len() as u64);
    let weight = b.upload_bytes_buf("norm_w", &wbytes)?;
    let bias = if with_bias {
        let bk = format!("{}.bias", prefix);
        if let Some(bloc) = idx.get_loc(&bk) {
            let bdt = safetensors_dtype_to_code(&bloc.meta.dtype);
            let bbytes = idx.read_bytes(&bk)?;
            stats.weight_vram_bytes = stats.weight_vram_bytes.saturating_add(bbytes.len() as u64);
            Some((b.upload_bytes_buf("norm_b", &bbytes)?, bdt))
        } else {
            None
        }
    } else {
        None
    };
    Ok(NormWeights {
        weight,
        weight_dtype: wdt,
        num_elems,
        bias,
    })
}

fn alloc_workspace<B: GpuBackboneBackend>(
    b: &B,
    cfg: &ModelConfig,
    max_seq_len: usize,
    max_prefill_n: usize,
) -> Result<ModelWorkspace<B>, String> {
    let eb = dtype_byte_len(cfg.act_dtype, 1);
    let n_max = max_prefill_n.max(16);
    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg
        .intermediate_size
        .max(cfg.moe_intermediate_size)
        .max(cfg.shared_expert_intermediate_size)
        .max(h);
    let kv_bytes = (cfg.num_key_value_heads * max_seq_len * cfg.head_dim * eb).max(16);
    let mut k_caches = Vec::with_capacity(cfg.num_hidden_layers);
    let mut v_caches = Vec::with_capacity(cfg.num_hidden_layers);
    for _ in 0..cfg.num_hidden_layers {
        k_caches.push(b.alloc_zero_buf("kv_k_cache", kv_bytes)?);
        v_caches.push(b.alloc_zero_buf("kv_v_cache", kv_bytes)?);
    }
    let n_exp = cfg.num_local_experts.max(1);
    let top_k = cfg.num_experts_per_tok.max(1);
    Ok(ModelWorkspace {
        max_seq_len,
        max_prefill_n: n_max,
        k_caches,
        v_caches,
        prompt_ids_buf: b.alloc_zero_buf("prompt_ids", (n_max * 4).max(16))?,
        cur_tok_buf: b.alloc_zero_buf("cur_tok", 16)?,
        spec_tokens_buf: b.alloc_zero_buf("spec_tokens", 128)?,
        gen_tokens_buf: b.alloc_zero_buf("gen_tokens", (max_seq_len * 4).max(64))?,
        decode_state_buf: b.alloc_zero_buf("decode_state", 128)?,
        hidden_buf: b.alloc_zero_buf("hidden", (n_max * h * eb).max(16))?,
        norm_buf: b.alloc_zero_buf("norm", (n_max * h * eb).max(16))?,
        q_buf: b.alloc_zero_buf("q", (n_max * q_dim * eb).max(16))?,
        k_buf: b.alloc_zero_buf("k", (n_max * kv_dim * eb).max(16))?,
        v_buf: b.alloc_zero_buf("v", (n_max * kv_dim * eb).max(16))?,
        qkv_buf: b.alloc_zero_buf("qkv", (n_max * 3 * q_dim * eb).max(16))?,
        q_rot_buf: b.alloc_zero_buf("q_rot", (n_max * q_dim * eb).max(16))?,
        attn_out_buf: b.alloc_zero_buf("attn_out", (n_max * q_dim * eb).max(16))?,
        proj_out_buf: b.alloc_zero_buf("proj_out", (n_max * h * eb).max(16))?,
        mlp_norm_buf: b.alloc_zero_buf("mlp_norm", (n_max * h * eb).max(16))?,
        gate_buf: b.alloc_zero_buf("gate", (n_max * inter * eb).max(16))?,
        up_buf: b.alloc_zero_buf("up", (n_max * inter * eb).max(16))?,
        inter_buf: b.alloc_zero_buf("inter", (n_max * inter * eb).max(16))?,
        mlp_out_buf: b.alloc_zero_buf("mlp_out", (n_max * h * eb).max(16))?,
        router_logits_buf: b.alloc_zero_buf("router_logits", (n_max * n_exp * 4).max(16))?,
        top_ids_buf: b.alloc_zero_buf("top_ids", (n_max * top_k * 4).max(16))?,
        top_w_buf: b.alloc_zero_buf("top_w", (n_max * top_k * 4).max(16))?,
        shared_inter_buf: b.alloc_zero_buf("shared_inter", (n_max * inter * eb).max(16))?,
        shared_out_buf: b.alloc_zero_buf("shared_out", (n_max * h * eb).max(16))?,
        shared_gate_buf: b.alloc_zero_buf("shared_gate", (n_max * eb).max(16))?,
        last_hidden_buf: b.alloc_zero_buf("last_hidden", (16 * h * eb).max(16))?,
        logits_buf: b.alloc_zero_buf("logits", (16 * cfg.vocab_size * 4).max(16))?,
        decode_graph_chunks: Vec::new(),
        spec_decode_graph: None,
        spec_tail_graphs: std::array::from_fn(|_| None),
    })
}

/// Return `true` strictly on non-speculative prompt prefill (`!is_decode_step && !causal_from_state_pos
/// && !draft_plane_a && n_tokens > 4`), keeping self-speculative verify (`causal_from_state_pos == true`)
/// on `StickyAccI64` `gemv_bf16_int_peel` (`0`-flip decode parity per `Primary Theorem 5 / 15`).
#[inline]
const fn should_use_prefill_linear_gemm(
    is_decode_step: bool,
    causal_from_state_pos: bool,
    draft_plane_a: bool,
    n_tokens: u32,
) -> bool {
    !is_decode_step && !causal_from_state_pos && !draft_plane_a && n_tokens > 4
}

/// Choose the per-submit decoder layer chunk count during prompt prefill so `FP32`, `>= 512`-token,
/// and `SparseMoe` (`num_local_experts > 1`) prefills stay well below OS/driver `2.0s` TDR watchdogs.
#[inline]
const fn compute_prefill_chunk_layers(
    dt: u8,
    p_len: usize,
    num_layers: usize,
    has_sparse_moe: bool,
) -> usize {
    if (dt == LSI4_DTYPE_F32 && p_len > 8) || p_len >= 512 {
        2usize
    } else if (has_sparse_moe && p_len > 8) || (num_layers >= 28 && p_len > 8) {
        8usize
    } else {
        if num_layers == 0 {
            1usize
        } else {
            num_layers
        }
    }
}

/// Return `true` when a `VulkanLinearPlan` loaded inside `Lsi4ModelRunner` on Pure Vulkan should
/// clear `LSI4_MC_CALL_TORCH_STAGE_RNE` at `n_tokens <= 4` decode (`StickyAccI64` -> single `RNE`
/// matching `gemv_passthrough_int.comp`) while preserving `LSI4_MC_CALL_TORCH_STAGE_RNE` at
/// `n_tokens > 4` prefill (`pre_csr_active = true` inline pre-`CoopMat` `BF16` sparse outlier patching).
///
/// Used by: `apply_vulkan_runner_decode_sticky_parity` and `model_runner` unit tests.
/// Calls: None.
#[inline]
fn should_force_vulkan_runner_bf16_decode_sticky(
    active_backend: u8,
    family: crate::runtime::plan_binder::VulkanLinearFamily,
) -> bool {
    active_backend == LSI4_BACKEND_VULKAN
        && matches!(family, crate::runtime::plan_binder::VulkanLinearFamily::Bf16Fast)
}

/// Enable `N <= 4` `StickyAccI64` decode parity on Pure Vulkan `Bf16Fast` linear plans loaded by
/// `Lsi4ModelRunner` (`vkl.eff_is_strict = true`, read solely at `plan_binder.rs:2441`), keeping
/// `vkl.torch_stage_rne` intact for `N > 4` `gemm_bf16_fast_coop.comp` inline `BF16` outlier patching.
///
/// Used by: `load_bitlock_linear_plan` and `model_runner` unit tests.
/// Calls: `should_force_vulkan_runner_bf16_decode_sticky`, `Arc::get_mut`.
#[inline]
fn apply_vulkan_runner_decode_sticky_parity(active_backend: u8, plan: &mut Lsi4LinearPlan) {
    match &mut plan.fast {
        PrecompiledLinearFast::VulkanLinear(vkl) => {
            let vkl_mut = Arc::get_mut(vkl)
                .expect("fresh VulkanLinearPlan Arc must have unique ownership");
            if should_force_vulkan_runner_bf16_decode_sticky(active_backend, vkl_mut.family) {
                vkl_mut.eff_is_strict = true;
            }
        }
        PrecompiledLinearFast::VulkanMultiChunk(vkmc) => {
            let vkmc_mut = Arc::get_mut(vkmc)
                .expect("fresh VulkanMultiChunkLinearPlan Arc must have unique ownership");
            for (_, _, item) in &mut vkmc_mut.chunks {
                if let crate::runtime::plan_binder::VulkanLinearChunkItem::Linear(vkl) = item {
                    let vkl_mut = Arc::get_mut(vkl)
                        .expect("fresh chunk VulkanLinearPlan Arc must have unique ownership");
                    if should_force_vulkan_runner_bf16_decode_sticky(active_backend, vkl_mut.family)
                    {
                        vkl_mut.eff_is_strict = true;
                    }
                }
            }
        }
        _ => {}
    }
}

/// Compute the `sibling_tag` stage-rounding bits passed to `BackendRunnerOps::load_linear`.
///
/// Preserves `LSI4_SIBLING_TAG_TORCH_STAGE_RNE` across both Vulkan and HIP so `VulkanLinearPlan`
/// certifies `BF16`-exact sparse outliers for `N > 4` `gemm_bf16_fast_coop.comp` inline pre-`CoopMat`
/// patching (`pre_csr_active = true`), while `apply_vulkan_runner_decode_sticky_parity` clears
/// `LSI4_MC_CALL_TORCH_STAGE_RNE` strictly at `N <= 4` decode on Vulkan (`StickyAccI64` -> single `RNE`).
///
/// Used by: `ModelRunnerCore::open` and `model_runner` unit tests.
/// Calls: None.
#[inline]
fn compute_linear_stage_rne_tag(
    arch: ModelArch,
    act_dtype: u8,
    hidden_size: usize,
) -> u32 {
    if matches!(arch, ModelArch::Olmoe) {
        LSI4_SIBLING_TAG_TORCH_STAGE_RNE
    } else if act_dtype == LSI4_DTYPE_BF16 && hidden_size >= 2048 {
        LSI4_SIBLING_TAG_TORCH_STAGE_RNE | SIBLING_TAG_HIP_N1_FAST_K2048
    } else {
        0u32
    }
}

impl<B: BackendRunnerOps> ModelRunnerCore<B> {
    fn open(
        b: &B,
        rt: Arc<Lsi4Runtime>,
        model_dir: &Path,
        max_seq_len_req: u32,
    ) -> Result<Self, String> {
        let idx = SafetensorsCheckpointIndex::open(model_dir)?;
        let cfg = idx.parse_config()?;
        let max_seq_len = if max_seq_len_req == 0 {
            cfg.max_position_embeddings.min(2048).max(128)
        } else {
            (max_seq_len_req as usize)
                .min(cfg.max_position_embeddings.max(max_seq_len_req as usize))
                .max(64)
        };
        let mut stats = LoadStats::default();

        let (embed, lm_head) = b.load_embed_and_tied_head(
            &rt,
            &idx,
            &cfg.embed_prefix,
            &cfg.lm_head_prefix,
            cfg.tie_word_embeddings,
            &mut stats,
        )?;
        let final_norm = load_norm_weights(
            b,
            &idx,
            &cfg.final_norm_prefix,
            matches!(cfg.arch, ModelArch::GptNeoX),
            &mut stats,
        )?;

        let mut layers = Vec::with_capacity(cfg.num_hidden_layers);
        let stage_rne_tag =
            compute_linear_stage_rne_tag(cfg.arch, cfg.act_dtype, cfg.hidden_size);

        for li in 0..cfg.num_hidden_layers {
            let lp = format!("{}.layers.{}", cfg.backbone_prefix, li);
            let is_ln = matches!(cfg.arch, ModelArch::GptNeoX);
            let input_norm =
                load_norm_weights(b, &idx, &format!("{}.input_layernorm", lp), is_ln, &mut stats)?;
            let post_attn_norm = load_norm_weights(
                b,
                &idx,
                &format!("{}.post_attention_layernorm", lp),
                is_ln,
                &mut stats,
            )?;

            let qkv_gid = ((li * 2 + 1) as u32) << 4;
            let attn = if matches!(cfg.arch, ModelArch::GptNeoX) {
                AttnBlock::FusedGptNeoX {
                    qkv_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.attention.query_key_value", lp),
                        0,
                        &mut stats,
                    )?,
                    dense: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.attention.dense", lp),
                        0,
                        &mut stats,
                    )?,
                }
            } else {
                let q_norm = if idx.has_tensor(&format!("{}.self_attn.q_norm.weight", lp)) {
                    Some(load_norm_weights(
                        b,
                        &idx,
                        &format!("{}.self_attn.q_norm", lp),
                        false,
                        &mut stats,
                    )?)
                } else {
                    None
                };
                let k_norm = if idx.has_tensor(&format!("{}.self_attn.k_norm.weight", lp)) {
                    Some(load_norm_weights(
                        b,
                        &idx,
                        &format!("{}.self_attn.k_norm", lp),
                        false,
                        &mut stats,
                    )?)
                } else {
                    None
                };
                AttnBlock::SplitQkv {
                    q_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.q_proj", lp),
                        qkv_gid | 1 | stage_rne_tag,
                        &mut stats,
                    )?,
                    k_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.k_proj", lp),
                        qkv_gid | 2 | stage_rne_tag,
                        &mut stats,
                    )?,
                    v_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.v_proj", lp),
                        qkv_gid | 3 | stage_rne_tag,
                        &mut stats,
                    )?,
                    o_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.o_proj", lp),
                        stage_rne_tag,
                        &mut stats,
                    )?,
                    q_norm,
                    k_norm,
                }
            };

            let gu_gid = ((li * 2 + 2) as u32) << 4;
            let mlp = if matches!(cfg.arch, ModelArch::GptNeoX) {
                MlpBlock::Gelu {
                    up_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.dense_h_to_4h", lp),
                        0,
                        &mut stats,
                    )?,
                    down_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.dense_4h_to_h", lp),
                        0,
                        &mut stats,
                    )?,
                    tanh_approx: false,
                }
            } else if matches!(
                cfg.arch,
                ModelArch::Olmoe | ModelArch::UniversalDiverseMoe(_)
            ) {
                let router_gate = b.load_linear(
                    &rt,
                    &idx,
                    &format!("{}.mlp.gate", lp),
                    stage_rne_tag,
                    &mut stats,
                )?;
                let experts = b.load_moe_experts(
                    &rt,
                    &idx,
                    &format!("{}.mlp.experts", lp),
                    cfg.arch,
                    cfg.num_local_experts,
                    cfg.moe_intermediate_size,
                    cfg.hidden_size,
                    &mut stats,
                )?;
                let shared_expert = if cfg.shared_expert_intermediate_size > 0
                    && (idx.has_tensor(&format!("{}.mlp.shared_expert.gate_proj.weight", lp))
                        || find_bitlock_desc_planes_keys(
                            &idx,
                            &format!("{}.mlp.shared_expert.gate_proj", lp),
                        )
                        .is_some())
                {
                    let sg = b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.shared_expert.gate_proj", lp),
                        gu_gid | 1 | stage_rne_tag,
                        &mut stats,
                    )?;
                    let su = b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.shared_expert.up_proj", lp),
                        gu_gid | 2 | stage_rne_tag,
                        &mut stats,
                    )?;
                    let sd = b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.shared_expert.down_proj", lp),
                        stage_rne_tag,
                        &mut stats,
                    )?;
                    let sgate = b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.shared_expert_gate", lp),
                        stage_rne_tag,
                        &mut stats,
                    )?;
                    Some((sg, su, sd, sgate))
                } else {
                    None
                };
                MlpBlock::SparseMoe {
                    router_gate,
                    experts,
                    shared_expert,
                }
            } else {
                MlpBlock::SwiGlu {
                    gate_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.gate_proj", lp),
                        gu_gid | 1 | stage_rne_tag,
                        &mut stats,
                    )?,
                    up_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.up_proj", lp),
                        gu_gid | 2 | stage_rne_tag,
                        &mut stats,
                    )?,
                    down_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.mlp.down_proj", lp),
                        stage_rne_tag,
                        &mut stats,
                    )?,
                }
            };

            layers.push(DecoderLayer {
                input_norm,
                attn,
                post_attn_norm,
                mlp,
            });
        }

        // Optional VLM frontend
        let vlm_frontend = if matches!(cfg.arch, ModelArch::UniversalVlm) {
            let ps = cfg.vision_patch_size as u32;
            let tp = cfg.video_temporal_patch_size as u32;
            let vd = cfg.vision_hidden_size as u32;
            let patch_shape = Lsi4Conv3dShapeC {
                batch_size: 1,
                in_channels: 3,
                out_channels: vd,
                groups: 1,
                d_in: 1,
                h_in: cfg.vision_image_size as u32,
                w_in: cfg.vision_image_size as u32,
                k_d: 1,
                k_h: ps,
                k_w: ps,
                stride_d: 1,
                stride_h: ps,
                stride_w: ps,
                pad_d: 0,
                pad_h: 0,
                pad_w: 0,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            };
            let video_shape = Lsi4Conv3dShapeC {
                batch_size: 1,
                in_channels: 3,
                out_channels: vd,
                groups: 1,
                d_in: 4,
                h_in: 28,
                w_in: 28,
                k_d: tp,
                k_h: ps,
                k_w: ps,
                stride_d: tp,
                stride_h: ps,
                stride_w: ps,
                pad_d: 0,
                pad_h: 0,
                pad_w: 0,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            };
            let patch_embed = b.load_conv(
                &rt,
                &idx,
                "vision_tower.embeddings.patch_embedding",
                &patch_shape,
                &mut stats,
            )?;
            let cls_k = "vision_tower.embeddings.cls_token";
            let cls_dt = safetensors_dtype_to_code(&idx.get_loc(cls_k).unwrap().meta.dtype);
            let cls_b = idx.read_bytes(cls_k)?;
            let cls_token = b.upload_bytes_buf("vlm_cls", &cls_b)?;
            let pos_k = "vision_tower.embeddings.pos_embed";
            let pos_dt = safetensors_dtype_to_code(&idx.get_loc(pos_k).unwrap().meta.dtype);
            let pos_b = idx.read_bytes(pos_k)?;
            let pos_embed = b.upload_bytes_buf("vlm_pos", &pos_b)?;
            let mut encoder_layers = Vec::new();
            let mut eli = 0usize;
            while idx.has_tensor(&format!(
                "vision_tower.encoder.layers.{}.layernorm1.weight",
                eli
            )) {
                let ep = format!("vision_tower.encoder.layers.{}", eli);
                encoder_layers.push(VisionEncoderLayer {
                    norm1: load_norm_weights(
                        b,
                        &idx,
                        &format!("{}.layernorm1", ep),
                        false,
                        &mut stats,
                    )?,
                    q_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.q_proj", ep),
                        0,
                        &mut stats,
                    )?,
                    k_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.k_proj", ep),
                        0,
                        &mut stats,
                    )?,
                    v_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.v_proj", ep),
                        0,
                        &mut stats,
                    )?,
                    out_proj: b.load_linear(
                        &rt,
                        &idx,
                        &format!("{}.self_attn.out_proj", ep),
                        0,
                        &mut stats,
                    )?,
                    norm2: load_norm_weights(
                        b,
                        &idx,
                        &format!("{}.layernorm2", ep),
                        false,
                        &mut stats,
                    )?,
                    fc1: b.load_linear(&rt, &idx, &format!("{}.mlp.fc1", ep), 0, &mut stats)?,
                    fc2: b.load_linear(&rt, &idx, &format!("{}.mlp.fc2", ep), 0, &mut stats)?,
                });
                eli += 1;
            }
            let post_norm =
                load_norm_weights(b, &idx, "vision_tower.post_layernorm", false, &mut stats)?;
            let video_proj =
                b.load_conv(&rt, &idx, "visual.patch_embed.proj", &video_shape, &mut stats)?;
            let proj_linear_1 =
                b.load_linear(&rt, &idx, "multi_modal_projector.linear_1", 0, &mut stats)?;
            let proj_linear_2 =
                b.load_linear(&rt, &idx, "multi_modal_projector.linear_2", 0, &mut stats)?;
            let eb = dtype_byte_len(cfg.act_dtype, 1);
            let vd_sz = cfg.vision_hidden_size;
            let vi_sz = cfg.vision_intermediate_size;
            let grid = cfg.vision_image_size / cfg.vision_patch_size;
            let n_patches = grid * grid;
            let n_vis = n_patches + 1;
            let n_vid = (4 / cfg.video_temporal_patch_size)
                * (28 / cfg.vision_patch_size)
                * (28 / cfg.vision_patch_size);
            let n_pv = (3 * cfg.vision_image_size * cfg.vision_image_size).max(3 * 56 * 56);
            let n_pvv = 3 * 4 * 28 * 28;
            Some(VlmFrontend {
                patch_embed,
                patch_shape,
                cls_token,
                cls_dtype: cls_dt,
                pos_embed,
                pos_dtype: pos_dt,
                encoder_layers,
                post_norm,
                video_proj,
                video_shape,
                proj_linear_1,
                proj_linear_2,
                pv_buf: b.alloc_zero_buf("vlm_pv", n_pv * eb)?,
                pvv_buf: b.alloc_zero_buf("vlm_pvv", n_pvv * eb)?,
                b_patch_nchw: b.alloc_zero_buf("vlm_patch_nchw", n_patches * vd_sz * eb)?,
                b_patch_seq: b.alloc_zero_buf("vlm_patch_seq", n_patches * vd_sz * eb)?,
                b_vis: b.alloc_zero_buf("vlm_vis", n_vis * vd_sz * eb)?,
                b_vnorm: b.alloc_zero_buf("vlm_vnorm", n_vis * vd_sz * eb)?,
                b_vq: b.alloc_zero_buf("vlm_vq", n_vis * vd_sz * eb)?,
                b_vk: b.alloc_zero_buf("vlm_vk", n_vis * vd_sz * eb)?,
                b_vv: b.alloc_zero_buf("vlm_vv", n_vis * vd_sz * eb)?,
                b_vattn: b.alloc_zero_buf("vlm_vattn", n_vis * vd_sz * eb)?,
                b_vproj: b.alloc_zero_buf("vlm_vproj", n_vis * vd_sz * eb)?,
                b_vfc1: b.alloc_zero_buf("vlm_vfc1", n_vis * vi_sz * eb)?,
                b_vid_nchw: b.alloc_zero_buf("vlm_vid_nchw", n_vid * vd_sz * eb)?,
                b_vid_seq: b.alloc_zero_buf("vlm_vid_seq", n_vid * vd_sz * eb)?,
                b_vis_mean: b.alloc_zero_buf("vlm_vis_mean", vd_sz * eb)?,
                b_vid_mean: b.alloc_zero_buf("vlm_vid_mean", vd_sz * eb)?,
                b_mm_pool: b.alloc_zero_buf("vlm_mm_pool", vd_sz * eb)?,
                b_mm_l1: b.alloc_zero_buf("vlm_mm_l1", cfg.hidden_size * eb)?,
                b_mm_proj: b.alloc_zero_buf("vlm_mm_proj", cfg.hidden_size * eb)?,
            })
        } else {
            None
        };

        // Optional Audio frontend
        let audio_frontend = if matches!(cfg.arch, ModelArch::UniversalAudio) {
            let ad = cfg.audio_hidden_size as u32;
            let mb = cfg.num_mel_bins as u32;
            let ag = cfg.audio_conv_groups as u32;
            let conv1_shape = Lsi4Conv3dShapeC {
                batch_size: 1,
                in_channels: mb,
                out_channels: ad,
                groups: 1,
                d_in: 1,
                h_in: 1,
                w_in: 70,
                k_d: 1,
                k_h: 1,
                k_w: 3,
                stride_d: 1,
                stride_h: 1,
                stride_w: 1,
                pad_d: 0,
                pad_h: 0,
                pad_w: 1,
                dil_d: 1,
                dil_h: 1,
                dil_w: 1,
                padding_mode: LSI4_CONV_PAD_ZERO,
            };
            let conv2_shape = Lsi4Conv3dShapeC {
                in_channels: ad,
                stride_w: 2,
                ..conv1_shape
            };
            let grouped_shape = Lsi4Conv3dShapeC {
                in_channels: ad,
                groups: ag,
                w_in: 35,
                stride_w: 1,
                ..conv1_shape
            };
            let conv1 = b.load_conv(&rt, &idx, "audio_tower.conv1", &conv1_shape, &mut stats)?;
            let conv2 = b.load_conv(&rt, &idx, "audio_tower.conv2", &conv2_shape, &mut stats)?;
            let grouped_conv =
                b.load_conv(&rt, &idx, "audio_tower.grouped_conv", &grouped_shape, &mut stats)?;
            let dw_k = "audio_tower.depthwise_conv.weight";
            let dw_dt = safetensors_dtype_to_code(&idx.get_loc(dw_k).unwrap().meta.dtype);
            let dw_b = idx.read_bytes(dw_k)?;
            let depthwise_w = b.upload_bytes_buf("audio_dw_w", &dw_b)?;
            let ep_k = "model.encoder.embed_positions.weight";
            let ep_dt = safetensors_dtype_to_code(&idx.get_loc(ep_k).unwrap().meta.dtype);
            let ep_b = idx.read_bytes(ep_k)?;
            let embed_positions = b.upload_bytes_buf("audio_pos", &ep_b)?;
            let eb = dtype_byte_len(cfg.act_dtype, 1);
            let ad_sz = cfg.audio_hidden_size;
            let ai_sz = cfg.audio_intermediate_size;
            let n_mel = cfg.num_mel_bins.max(80) * 70;
            Some(AudioFrontend {
                conv1,
                conv1_shape,
                conv2,
                conv2_shape,
                grouped_conv,
                grouped_shape,
                depthwise_w,
                depthwise_dtype: dw_dt,
                embed_positions,
                embed_pos_dtype: ep_dt,
                enc_norm1: load_norm_weights(b, &idx, "model.encoder.layernorm1", false, &mut stats)?,
                enc_q: b.load_linear(&rt, &idx, "model.encoder.self_attn.q_proj", 0, &mut stats)?,
                enc_k: b.load_linear(&rt, &idx, "model.encoder.self_attn.k_proj", 0, &mut stats)?,
                enc_v: b.load_linear(&rt, &idx, "model.encoder.self_attn.v_proj", 0, &mut stats)?,
                enc_out: b.load_linear(&rt, &idx, "model.encoder.self_attn.out_proj", 0, &mut stats)?,
                enc_norm2: load_norm_weights(b, &idx, "model.encoder.layernorm2", false, &mut stats)?,
                enc_fc1: b.load_linear(&rt, &idx, "model.encoder.fc1", 0, &mut stats)?,
                enc_fc2: b.load_linear(&rt, &idx, "model.encoder.fc2", 0, &mut stats)?,
                enc_final_norm: load_norm_weights(b, &idx, "model.encoder.layer_norm", false, &mut stats)?,
                audio_projector: b.load_linear(&rt, &idx, "audio_projector", 0, &mut stats)?,
                mel_buf: b.alloc_zero_buf("aud_mel", n_mel * eb)?,
                b_c1: b.alloc_zero_buf("aud_c1", ad_sz * 70 * eb)?,
                b_c2: b.alloc_zero_buf("aud_c2", ad_sz * 35 * eb)?,
                b_cg: b.alloc_zero_buf("aud_cg", ad_sz * 35 * eb)?,
                b_dw: b.alloc_zero_buf("aud_dw", ad_sz * 32 * eb)?,
                b_seq: b.alloc_zero_buf("aud_seq", 32 * ad_sz * eb)?,
                b_anorm: b.alloc_zero_buf("aud_norm", 32 * ad_sz * eb)?,
                b_aq: b.alloc_zero_buf("aud_q", 32 * ad_sz * eb)?,
                b_ak: b.alloc_zero_buf("aud_k", 32 * ad_sz * eb)?,
                b_av: b.alloc_zero_buf("aud_v", 32 * ad_sz * eb)?,
                b_aattn: b.alloc_zero_buf("aud_attn", 32 * ad_sz * eb)?,
                b_aproj: b.alloc_zero_buf("aud_proj", 32 * ad_sz * eb)?,
                b_afc1: b.alloc_zero_buf("aud_fc1", 32 * ai_sz * eb)?,
                b_amean: b.alloc_zero_buf("aud_mean", ad_sz * eb)?,
                b_asum: b.alloc_zero_buf("aud_sum", cfg.hidden_size * eb)?,
            })
        } else {
            None
        };

        let self_spec_env = std::env::var("LSI4_SELF_SPEC").ok();
        let (all_n8_exact, any_plane_a_draft, any_bf16_draft_default, all_bf16_draft_eligible) = {
            let mut all_n8 = true;
            let mut any_pa = false;
            let mut any_s31 = false;
            let mut all_s31 = !layers.is_empty();
            for l in &layers {
                let attn_ops: [&B::LinearOp; 4];
                let attn_slice: &[&B::LinearOp] = match &l.attn {
                    AttnBlock::SplitQkv {
                        q_proj,
                        k_proj,
                        v_proj,
                        o_proj,
                        ..
                    } => {
                        attn_ops = [q_proj, k_proj, v_proj, o_proj];
                        &attn_ops
                    }
                    AttnBlock::FusedGptNeoX { qkv_proj, dense } => {
                        attn_ops = [qkv_proj, dense, qkv_proj, dense];
                        &attn_ops[..2]
                    }
                };
                for op in attn_slice {
                    if !b.supports_batch8_exact_verify(op) {
                        all_n8 = false;
                    }
                    if b.supports_bf16_plane_a_draft(op) {
                        any_pa = true;
                    }
                    if b.prefers_bf16_self_spec_default(op) {
                        any_s31 = true;
                    }
                    if !b.allows_speculative_15tok_stack(op) {
                        all_s31 = false;
                    }
                }
                match &l.mlp {
                    MlpBlock::SwiGlu {
                        gate_proj,
                        up_proj,
                        down_proj,
                    } => {
                        for op in [gate_proj, up_proj, down_proj] {
                            if !b.supports_batch8_exact_verify(op) {
                                all_n8 = false;
                            }
                            if b.supports_bf16_plane_a_draft(op) {
                                any_pa = true;
                            }
                            if b.prefers_bf16_self_spec_default(op) {
                                any_s31 = true;
                            }
                            if !b.allows_speculative_15tok_stack(op) {
                                all_s31 = false;
                            }
                        }
                    }
                    MlpBlock::Gelu {
                        up_proj, down_proj, ..
                    } => {
                        for op in [up_proj, down_proj] {
                            if !b.supports_batch8_exact_verify(op) {
                                all_n8 = false;
                            }
                            if b.supports_bf16_plane_a_draft(op) {
                                any_pa = true;
                            }
                            if b.prefers_bf16_self_spec_default(op) {
                                any_s31 = true;
                            }
                            if !b.allows_speculative_15tok_stack(op) {
                                all_s31 = false;
                            }
                        }
                    }
                    MlpBlock::SparseMoe { .. } => {
                        all_n8 = false;
                        all_s31 = false;
                    }
                }
            }
            (all_n8, any_pa, any_s31, any_s31 && all_s31)
        };
        let default_spec_k = select_default_bf16_self_spec_k(all_bf16_draft_eligible);
        let spec_k_draft = std::env::var("LSI4_SELF_SPEC_K")
            .ok()
            .and_then(|s| s.parse::<u32>().ok())
            .unwrap_or(default_spec_k)
            .clamp(3, 15);
        let can_bf16_self_spec = cfg.act_dtype == LSI4_DTYPE_BF16
            && vlm_frontend.is_none()
            && audio_frontend.is_none()
            && !layers.is_empty()
            && self_spec_env.as_deref() != Some("0")
            && all_n8_exact
            && any_plane_a_draft
            && (any_bf16_draft_default || self_spec_env.as_deref() == Some("1"));

        let ws = alloc_workspace(b, &cfg, max_seq_len, 64.max(max_seq_len.min(256)))?;
        let info = Lsi4ModelRunnerInfo {
            active_backend: b.backend_code(),
            arch_code: cfg.arch.code(),
            is_bitlock_checkpoint: u32::from(idx.is_bitlock),
            act_dtype: cfg.act_dtype as u32,
            vocab_size: cfg.vocab_size as u32,
            hidden_size: cfg.hidden_size as u32,
            num_layers: cfg.num_hidden_layers as u32,
            max_seq_len: max_seq_len as u32,
            bitlock_plan_count: stats.bitlock_plans,
            native_raw_op_count: stats.native_raw_ops,
            weight_vram_bytes: stats.weight_vram_bytes,
            checkpoint_disk_bytes: idx.total_disk_bytes,
            reserved: 0,
        };
        Ok(Self {
            rt,
            cfg,
            info,
            embed,
            layers,
            final_norm,
            lm_head,
            vlm_frontend,
            audio_frontend,
            can_bf16_self_spec,
            spec_enabled: AtomicBool::new(true),
            spec_k_draft,
            ws: Mutex::new(ws),
        })
    }

    /// Record a decoder stack layer slice (`N >= 1` prefill or `N = 1..=16` decode/verify) into `rec`
    /// with `0` host syncs.
    #[allow(clippy::too_many_arguments)]
    fn record_decoder_stack_range(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        rec: &mut B::Recorder,
        n_tokens: u32,
        is_decode_step: bool,
        pos_override: u32,
        layer_range: std::ops::Range<usize>,
    ) -> Result<(), String> {
        let _ = self.record_decoder_stack_range_ex(
            b,
            ws,
            rec,
            n_tokens,
            is_decode_step,
            pos_override,
            layer_range,
            false,
            false,
            false,
        )?;
        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn record_decoder_stack_range_ex(
        &self,
        backend: &B,
        workspace: &ModelWorkspace<B>,
        recorder: &mut B::Recorder,
        n_tokens: u32,
        is_decode_step: bool,
        pos_override: u32,
        layer_range: std::ops::Range<usize>,
        causal_from_state_pos: bool,
        draft_plane_a: bool,
        fuse_final_rmsnorm: bool,
    ) -> Result<bool, String> {
        let act_dtype = self.cfg.act_dtype;
        let hidden_size = self.cfg.hidden_size as u32;
        let n_qh = self.cfg.num_attention_heads as u32;
        let n_kvh = self.cfg.num_key_value_heads as u32;
        let hd = self.cfg.head_dim as u32;
        let rdim = self.cfg.rotary_dim as u32;
        let max_seq = workspace.max_seq_len as u32;
        let attn_scale = 1.0f32 / (hd as f32).sqrt();
        let rms_flags = if self.cfg.rmsnorm_cast_before_weight { 2u32 } else { 0u32 };
        let can_fuse_add2_rms =
            !self.cfg.use_parallel_residual && !matches!(self.cfg.arch, ModelArch::GptNeoX);
        let dt_pk4 = (act_dtype as u32)
            | ((act_dtype as u32) << 8)
            | ((act_dtype as u32) << 16)
            | ((act_dtype as u32) << 24);
        // RoPE bit0: 0=read seq_pos_buf[0] (decode/self-spec verify), 1=use pos_override (prefill)
        let rope_flags = if is_decode_step || causal_from_state_pos {
            0u32
        } else {
            1u32
        };
        // Batched causal StaticCache attention flags: bit0=causal, bit1=0 (StaticCache),
        // bit2=0 read seq_pos_buf[0] (self-spec verify), bit2=1 use pos_override (prefill).
        let attn_batch_flags = if causal_from_state_pos { 1u32 } else { 5u32 };
        let stage_rne = matches!(self.cfg.arch, ModelArch::Olmoe);
        let use_prefill_gemm = should_use_prefill_linear_gemm(
            is_decode_step,
            causal_from_state_pos,
            draft_plane_a,
            n_tokens,
        );
        let run_lin = |recorder: &mut B::Recorder,
                       op: &B::LinearOp,
                       x: BackboneBufSlice,
                       y: BackboneBufSlice|
         -> Result<(), String> {
            if draft_plane_a {
                backend.record_linear_draft(&self.rt, recorder, op, x, y, act_dtype, act_dtype, n_tokens)
            } else if use_prefill_gemm {
                backend.record_linear_prefill(&self.rt, recorder, op, x, y, act_dtype, act_dtype, n_tokens)
            } else {
                backend.record_linear(&self.rt, recorder, op, x, y, act_dtype, act_dtype, n_tokens)
            }
        };

        let hidden_s = backend.buf_slice(&workspace.hidden_buf);
        let norm_s = backend.buf_slice(&workspace.norm_buf);
        let q_slice = backend.buf_slice(&workspace.q_buf);
        let k_slice = backend.buf_slice(&workspace.k_buf);
        let v_slice = backend.buf_slice(&workspace.v_buf);
        let qkv_slice = backend.buf_slice(&workspace.qkv_buf);
        let q_rot_s = backend.buf_slice(&workspace.q_rot_buf);
        let attn_s = backend.buf_slice(&workspace.attn_out_buf);
        let proj_s = backend.buf_slice(&workspace.proj_out_buf);
        let mlp_norm_s = backend.buf_slice(&workspace.mlp_norm_buf);
        let gate_s = backend.buf_slice(&workspace.gate_buf);
        let up_s = backend.buf_slice(&workspace.up_buf);
        let inter_s = backend.buf_slice(&workspace.inter_buf);
        let mlp_out_s = backend.buf_slice(&workspace.mlp_out_buf);
        let state_s = backend.buf_slice(&workspace.decode_state_buf);
        let last_hidden_s = backend.buf_slice(&workspace.last_hidden_buf);

        let range_end = layer_range.end;
        let total_layers = self.layers.len();
        let mut norm_already_computed = false;
        let mut did_fuse_final_norm = false;

        for layer_idx in layer_range {
            let layer = &self.layers[layer_idx];
            let k_cache_slice = backend.buf_slice(&workspace.k_caches[layer_idx]);
            let v_cache_slice = backend.buf_slice(&workspace.v_caches[layer_idx]);

            // 1. Input norm (skipped when already fused into layer `layer_idx - 1`'s post-MLP residual)
            if !norm_already_computed {
                if matches!(self.cfg.arch, ModelArch::GptNeoX) {
                    backend.record_layernorm(
                        recorder,
                        hidden_s,
                        backend.buf_slice(&layer.input_norm.weight),
                        layer.input_norm.bias.as_ref().map(|(bb, _)| backend.buf_slice(bb)),
                        norm_s,
                        n_tokens,
                        hidden_size,
                        act_dtype,
                        layer.input_norm.weight_dtype,
                        act_dtype,
                        layer.input_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                        self.cfg.norm_eps,
                        hidden_size,
                    )?;
                } else {
                    backend.record_rmsnorm(
                        recorder,
                        hidden_s,
                        backend.buf_slice(&layer.input_norm.weight),
                        norm_s,
                        n_tokens,
                        hidden_size,
                        act_dtype,
                        layer.input_norm.weight_dtype,
                        act_dtype,
                        rms_flags,
                        self.cfg.norm_eps,
                        hidden_size,
                    )?;
                }
                backend.record_barrier(recorder);
            }
            norm_already_computed = false;

            // 2. Attention QKV + RoPE + StaticCache update + Attention + O-proj
            match &layer.attn {
                AttnBlock::SplitQkv {
                    q_proj,
                    k_proj,
                    v_proj,
                    o_proj,
                    q_norm,
                    k_norm,
                } => {
                    if !draft_plane_a {
                        backend.record_linear_batch_shared_x(
                            &self.rt,
                            recorder,
                            norm_s,
                            &[(q_proj, q_slice), (k_proj, k_slice), (v_proj, v_slice)],
                            act_dtype,
                            act_dtype,
                            n_tokens,
                            use_prefill_gemm,
                        )?;
                    } else {
                        run_lin(recorder, q_proj, norm_s, q_slice)?;
                        run_lin(recorder, k_proj, norm_s, k_slice)?;
                        run_lin(recorder, v_proj, norm_s, v_slice)?;
                    }
                    backend.record_barrier(recorder);

                    if let Some(qn) = q_norm {
                        let (qn_rows, qn_cols) = if qn.num_elems == (hd as usize) {
                            (n_tokens * n_qh, hd)
                        } else {
                            (n_tokens, n_qh * hd)
                        };
                        backend.record_rmsnorm(
                            recorder,
                            q_slice,
                            backend.buf_slice(&qn.weight),
                            q_slice,
                            qn_rows,
                            qn_cols,
                            act_dtype,
                            qn.weight_dtype,
                            act_dtype,
                            rms_flags,
                            self.cfg.norm_eps,
                            qn_cols,
                        )?;
                    }
                    if let Some(kn) = k_norm {
                        let (kn_rows, kn_cols) = if kn.num_elems == (hd as usize) {
                            (n_tokens * n_kvh, hd)
                        } else {
                            (n_tokens, n_kvh * hd)
                        };
                        backend.record_rmsnorm(
                            recorder,
                            k_slice,
                            backend.buf_slice(&kn.weight),
                            k_slice,
                            kn_rows,
                            kn_cols,
                            act_dtype,
                            kn.weight_dtype,
                            act_dtype,
                            rms_flags,
                            self.cfg.norm_eps,
                            kn_cols,
                        )?;
                    }
                    if q_norm.is_some() || k_norm.is_some() {
                        backend.record_barrier(recorder);
                    }

                    backend.record_rope_split_qkv_cache(
                        recorder,
                        q_slice,
                        k_slice,
                        v_slice,
                        state_s,
                        q_rot_s,
                        k_cache_slice,
                        v_cache_slice,
                        n_tokens,
                        n_qh,
                        n_kvh,
                        hd,
                        rdim,
                        max_seq,
                        act_dtype,
                        act_dtype,
                        rope_flags,
                        self.cfg.rope_theta,
                        1.0,
                        pos_override,
                    )?;
                    backend.record_barrier(recorder);

                    if is_decode_step {
                        // attn_decode_n1_gqa flags=0 reads kv_len = seq_pos_buf[0] + 1
                        backend.record_attn_decode_n1_gqa(
                            recorder,
                            q_rot_s,
                            k_cache_slice,
                            v_cache_slice,
                            state_s,
                            attn_s,
                            n_qh,
                            n_kvh,
                            hd,
                            max_seq,
                            act_dtype,
                            act_dtype,
                            act_dtype,
                            0,
                            attn_scale,
                            0,
                        )?;
                    } else {
                        // Causal StaticCache prefill or self-spec verify (`attn_batch_flags` = 5 or 1)
                        backend.record_attn_batched(
                            recorder,
                            q_rot_s,
                            k_cache_slice,
                            v_cache_slice,
                            state_s,
                            attn_s,
                            n_tokens,
                            n_tokens,
                            n_qh,
                            n_kvh,
                            hd,
                            max_seq,
                            act_dtype,
                            act_dtype,
                            act_dtype,
                            attn_batch_flags,
                            attn_scale,
                            pos_override,
                        )?;
                    }
                    backend.record_barrier(recorder);
                    run_lin(recorder, o_proj, attn_s, proj_s)?;
                    backend.record_barrier(recorder);
                }
                AttnBlock::FusedGptNeoX { qkv_proj, dense } => {
                    run_lin(recorder, qkv_proj, norm_s, qkv_slice)?;
                    backend.record_barrier(recorder);
                    backend.record_rope_gptneox_qkv_cache(
                        recorder,
                        qkv_slice,
                        state_s,
                        q_rot_s,
                        k_cache_slice,
                        v_cache_slice,
                        n_tokens,
                        n_qh,
                        hd,
                        rdim,
                        max_seq,
                        act_dtype,
                        act_dtype,
                        rope_flags,
                        self.cfg.rope_theta,
                        1.0,
                        pos_override,
                    )?;
                    backend.record_barrier(recorder);
                    if is_decode_step {
                        backend.record_attn_decode_n1_gqa(
                            recorder,
                            q_rot_s,
                            k_cache_slice,
                            v_cache_slice,
                            state_s,
                            attn_s,
                            n_qh,
                            n_qh,
                            hd,
                            max_seq,
                            act_dtype,
                            act_dtype,
                            act_dtype,
                            0,
                            attn_scale,
                            0,
                        )?;
                    } else {
                        backend.record_attn_batched(
                            recorder,
                            q_rot_s,
                            k_cache_slice,
                            v_cache_slice,
                            state_s,
                            attn_s,
                            n_tokens,
                            n_tokens,
                            n_qh,
                            n_qh,
                            hd,
                            max_seq,
                            act_dtype,
                            act_dtype,
                            act_dtype,
                            attn_batch_flags,
                            attn_scale,
                            pos_override,
                        )?;
                    }
                    backend.record_barrier(recorder);
                    run_lin(recorder, dense, attn_s, proj_s)?;
                    backend.record_barrier(recorder);
                }
            }

            // 3. Residual / Post-Attention Norm
            if self.cfg.use_parallel_residual {
                // GPTNeoX parallel residual: post_attention_layernorm reads pre-attention `hidden_s`!
                backend.record_layernorm(
                    recorder,
                    hidden_s,
                    backend.buf_slice(&layer.post_attn_norm.weight),
                    layer.post_attn_norm.bias.as_ref().map(|(bb, _)| backend.buf_slice(bb)),
                    mlp_norm_s,
                    n_tokens,
                    hidden_size,
                    act_dtype,
                    layer.post_attn_norm.weight_dtype,
                    act_dtype,
                    layer.post_attn_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                    self.cfg.norm_eps,
                    hidden_size,
                )?;
                backend.record_barrier(recorder);
            } else if can_fuse_add2_rms {
                backend.record_add2_rmsnorm(
                    recorder,
                    hidden_s,
                    proj_s,
                    backend.buf_slice(&layer.post_attn_norm.weight),
                    mlp_norm_s,
                    n_tokens,
                    hidden_size,
                    act_dtype,
                    layer.post_attn_norm.weight_dtype,
                    act_dtype,
                    rms_flags,
                    self.cfg.norm_eps,
                    hidden_size,
                )?;
                backend.record_barrier(recorder);
            } else {
                backend.record_elem_residual_and_fusion(
                    recorder,
                    hidden_s,
                    Some(proj_s),
                    None,
                    hidden_s,
                    0,
                    n_tokens * hidden_size,
                    0,
                    0,
                    0,
                    dt_pk4,
                    0,
                    0,
                    0,
                    1.0,
                    1.0,
                )?;
                backend.record_barrier(recorder);
                backend.record_layernorm(
                    recorder,
                    hidden_s,
                    backend.buf_slice(&layer.post_attn_norm.weight),
                    layer.post_attn_norm.bias.as_ref().map(|(bb, _)| backend.buf_slice(bb)),
                    mlp_norm_s,
                    n_tokens,
                    hidden_size,
                    act_dtype,
                    layer.post_attn_norm.weight_dtype,
                    act_dtype,
                    layer.post_attn_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                    self.cfg.norm_eps,
                    hidden_size,
                )?;
                backend.record_barrier(recorder);
            }

            // 4. MLP / MoE + Final Layer Residual (fused into next `input_norm` or `final_norm` when eligible)
            let mut emit_mlp_add2_tail = |recorder: &mut B::Recorder| -> Result<(), String> {
                if can_fuse_add2_rms && layer_idx + 1 < range_end {
                    let next_in_norm = &self.layers[layer_idx + 1].input_norm;
                    backend.record_add2_rmsnorm(
                        recorder,
                        hidden_s,
                        mlp_out_s,
                        backend.buf_slice(&next_in_norm.weight),
                        norm_s,
                        n_tokens,
                        hidden_size,
                        act_dtype,
                        next_in_norm.weight_dtype,
                        act_dtype,
                        rms_flags,
                        self.cfg.norm_eps,
                        hidden_size,
                    )?;
                    backend.record_barrier(recorder);
                    norm_already_computed = true;
                } else if can_fuse_add2_rms
                    && fuse_final_rmsnorm
                    && layer_idx + 1 == total_layers
                    && layer_idx + 1 == range_end
                {
                    backend.record_add2_rmsnorm(
                        recorder,
                        hidden_s,
                        mlp_out_s,
                        backend.buf_slice(&self.final_norm.weight),
                        last_hidden_s,
                        n_tokens,
                        hidden_size,
                        act_dtype,
                        self.final_norm.weight_dtype,
                        act_dtype,
                        rms_flags,
                        self.cfg.norm_eps,
                        hidden_size,
                    )?;
                    backend.record_barrier(recorder);
                    did_fuse_final_norm = true;
                } else {
                    backend.record_elem_residual_and_fusion(
                        recorder,
                        hidden_s,
                        Some(mlp_out_s),
                        None,
                        hidden_s,
                        0,
                        n_tokens * hidden_size,
                        0,
                        0,
                        0,
                        dt_pk4,
                        0,
                        0,
                        0,
                        1.0,
                        1.0,
                    )?;
                    backend.record_barrier(recorder);
                }
                Ok(())
            };

            match &layer.mlp {
                MlpBlock::SwiGlu {
                    gate_proj,
                    up_proj,
                    down_proj,
                } => {
                    let inter_w = self.cfg.intermediate_size as u32;
                    if !draft_plane_a {
                        backend.record_linear_batch_shared_x(
                            &self.rt,
                            recorder,
                            mlp_norm_s,
                            &[(gate_proj, gate_s), (up_proj, up_s)],
                            act_dtype,
                            act_dtype,
                            n_tokens,
                            use_prefill_gemm,
                        )?;
                    } else {
                        run_lin(recorder, gate_proj, mlp_norm_s, gate_s)?;
                        run_lin(recorder, up_proj, mlp_norm_s, up_s)?;
                    }
                    backend.record_barrier(recorder);
                    backend.record_elem_swiglu_mul(
                        recorder,
                        gate_s,
                        up_s,
                        None,
                        inter_s,
                        n_tokens * inter_w,
                        inter_w,
                        act_dtype,
                        act_dtype,
                        0,
                        0,
                    )?;
                    backend.record_barrier(recorder);
                    run_lin(recorder, down_proj, inter_s, mlp_out_s)?;
                    backend.record_barrier(recorder);
                    emit_mlp_add2_tail(recorder)?;
                }
                MlpBlock::Gelu {
                    up_proj,
                    down_proj,
                    tanh_approx,
                } => {
                    let inter_w = self.cfg.intermediate_size as u32;
                    run_lin(recorder, up_proj, mlp_norm_s, up_s)?;
                    backend.record_barrier(recorder);
                    backend.record_elem_gelu(
                        recorder,
                        up_s,
                        inter_s,
                        n_tokens * inter_w,
                        act_dtype,
                        act_dtype,
                        *tanh_approx,
                    )?;
                    backend.record_barrier(recorder);
                    run_lin(recorder, down_proj, inter_s, mlp_out_s)?;
                    backend.record_barrier(recorder);
                    if self.cfg.use_parallel_residual {
                        backend.record_elem_residual_and_fusion(
                            recorder,
                            hidden_s,
                            Some(proj_s),
                            Some(mlp_out_s),
                            hidden_s,
                            1,
                            n_tokens * hidden_size,
                            0,
                            0,
                            0,
                            dt_pk4,
                            0,
                            0,
                            0,
                            1.0,
                            1.0,
                        )?;
                        backend.record_barrier(recorder);
                    } else {
                        emit_mlp_add2_tail(recorder)?;
                    }
                }
                MlpBlock::SparseMoe {
                    router_gate,
                    experts,
                    shared_expert,
                } => {
                    let r_logits = backend.buf_slice(&workspace.router_logits_buf);
                    let t_ids = backend.buf_slice(&workspace.top_ids_buf);
                    let t_w = backend.buf_slice(&workspace.top_w_buf);
                    if draft_plane_a {
                        backend.record_linear_draft(
                            &self.rt,
                            recorder,
                            router_gate,
                            mlp_norm_s,
                            r_logits,
                            act_dtype,
                            LSI4_DTYPE_F32,
                            n_tokens,
                        )?;
                    } else if use_prefill_gemm {
                        backend.record_linear_prefill(
                            &self.rt,
                            recorder,
                            router_gate,
                            mlp_norm_s,
                            r_logits,
                            act_dtype,
                            LSI4_DTYPE_F32,
                            n_tokens,
                        )?;
                    } else {
                        backend.record_linear(
                            &self.rt,
                            recorder,
                            router_gate,
                            mlp_norm_s,
                            r_logits,
                            act_dtype,
                            LSI4_DTYPE_F32,
                            n_tokens,
                        )?;
                    }
                    backend.record_barrier(recorder);
                    backend.record_moe_router_or_argmax(
                        recorder,
                        r_logits,
                        t_ids,
                        t_w,
                        state_s,
                        0,
                        n_tokens,
                        self.cfg.num_local_experts as u32,
                        self.cfg.num_experts_per_tok as u32,
                        LSI4_DTYPE_F32,
                        u32::from(self.cfg.norm_topk_prob),
                        0,
                        0,
                    )?;
                    backend.record_barrier(recorder);
                    backend.record_moe_experts(
                        &self.rt,
                        recorder,
                        experts,
                        mlp_norm_s,
                        t_ids,
                        t_w,
                        mlp_out_s,
                        act_dtype,
                        act_dtype,
                        n_tokens,
                        self.cfg.num_experts_per_tok as u32,
                        stage_rne,
                    )?;
                    backend.record_barrier(recorder);

                    if let Some((sg_proj, su_proj, sd_proj, s_gate_lin)) = shared_expert {
                        let sh_inter_w = self.cfg.shared_expert_intermediate_size as u32;
                        let sh_inter = backend.buf_slice(&workspace.shared_inter_buf);
                        let sh_out = backend.buf_slice(&workspace.shared_out_buf);
                        let sh_gate = backend.buf_slice(&workspace.shared_gate_buf);
                        run_lin(recorder, sg_proj, mlp_norm_s, gate_s)?;
                        run_lin(recorder, su_proj, mlp_norm_s, up_s)?;
                        run_lin(recorder, s_gate_lin, mlp_norm_s, sh_gate)?;
                        backend.record_barrier(recorder);
                        backend.record_elem_swiglu_mul(
                            recorder,
                            gate_s,
                            up_s,
                            None,
                            sh_inter,
                            n_tokens * sh_inter_w,
                            sh_inter_w,
                            act_dtype,
                            act_dtype,
                            0,
                            0,
                        )?;
                        backend.record_barrier(recorder);
                        run_lin(recorder, sd_proj, sh_inter, sh_out)?;
                        backend.record_barrier(recorder);
                        // shared = sigmoid(shared_expert_gate(x)) * shared_out (`flags = 4`: mul_sigmoid_only)
                        backend.record_elem_swiglu_mul(
                            recorder,
                            sh_out,
                            sh_out,
                            Some(sh_gate),
                            sh_out,
                            n_tokens * hidden_size,
                            hidden_size,
                            act_dtype,
                            act_dtype,
                            act_dtype,
                            4,
                        )?;
                        backend.record_barrier(recorder);
                        backend.record_elem_residual_and_fusion(
                            recorder,
                            hidden_s,
                            Some(mlp_out_s),
                            Some(sh_out),
                            hidden_s,
                            1,
                            n_tokens * hidden_size,
                            0,
                            0,
                            0,
                            dt_pk4,
                            0,
                            0,
                            0,
                            1.0,
                            1.0,
                        )?;
                        backend.record_barrier(recorder);
                    } else {
                        emit_mlp_add2_tail(recorder)?;
                    }
                }
            }
        }
        Ok(did_fuse_final_norm)
    }

    /// Execute optional deterministic `UniversalVlm` or `UniversalAudio` multimodal prefill frontend
    /// on GPU (`0` PyTorch loops), adding the projected multimodal summary directly into `ws.hidden_buf`.
    fn run_multimodal_prefill_frontend(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        first_prompt_tok: u32,
        prompt_len: u32,
    ) -> Result<(), String> {
        let dt = self.cfg.act_dtype;
        let eb = dtype_byte_len(dt, 1);
        let dt_pk4 = (dt as u32)
            | ((dt as u32) << 8)
            | ((dt as u32) << 16)
            | ((dt as u32) << 24);
        let h = self.cfg.hidden_size as u32;

        if let Some(ref vlm) = self.vlm_frontend {
            let vd = self.cfg.vision_hidden_size;
            let vi = self.cfg.vision_intermediate_size;
            let vh = self.cfg.vision_num_heads as u32;
            let vhd = (vd / self.cfg.vision_num_heads) as u32;
            let grid = self.cfg.vision_image_size / self.cfg.vision_patch_size;
            let n_patches = grid * grid;
            let n_vis = n_patches + 1;
            let n_vid = (4 / self.cfg.video_temporal_patch_size)
                * (28 / self.cfg.vision_patch_size)
                * (28 / self.cfg.vision_patch_size);

            // Deterministic synthesis matching `UniversalVlmForCausalLM._synthesize_multimodal_inputs`
            let seed_f = (((first_prompt_tok as f32) % 17.0) - 8.0) * 0.0625;
            let n_pv = 3 * 56 * 56;
            let pv_f32: Vec<f32> = (0..n_pv)
                .map(|i| -0.5 + (i as f32) / ((n_pv - 1) as f32) + seed_f)
                .collect();
            let n_pvv = 3 * 4 * 28 * 28;
            let pvv_f32: Vec<f32> = (0..n_pvv)
                .map(|i| -0.5 + (i as f32) / ((n_pvv - 1) as f32) - seed_f)
                .collect();
            b.write_buf(&vlm.pv_buf, 0, &encode_host_f32_to_dtype(&pv_f32, dt))?;
            b.write_buf(&vlm.pvv_buf, 0, &encode_host_f32_to_dtype(&pvv_f32, dt))?;

            let mut rec = b.begin_eager()?;
            b.record_conv(
                &self.rt,
                &mut rec,
                &vlm.patch_embed,
                b.buf_slice(&vlm.pv_buf),
                b.buf_slice(&vlm.b_patch_nchw),
                &vlm.patch_shape,
                dt,
                dt,
            )?;
            b.record_barrier(&mut rec);
            b.record_matrix_transpose(
                &mut rec,
                b.buf_slice(&vlm.b_patch_nchw),
                b.buf_slice(&vlm.b_patch_seq),
                vd as u32,
                n_patches as u32,
                eb as u32,
            )?;
            b.record_barrier(&mut rec);
            // Prepend cls_token (`c`) to patch_seq (`a`) + add pos_embed (`b`) (`op_kind = 4`)
            let cls_pos_dt = (dt as u32)
                | ((vlm.pos_dtype as u32) << 8)
                | ((vlm.cls_dtype as u32) << 16)
                | ((dt as u32) << 24);
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&vlm.b_patch_seq),
                Some(b.buf_slice(&vlm.pos_embed)),
                Some(b.buf_slice(&vlm.cls_token)),
                b.buf_slice(&vlm.b_vis),
                4,
                (n_vis * vd) as u32,
                n_patches as u32,
                vd as u32,
                0,
                cls_pos_dt,
                0,
                0,
                0,
                1.0,
                1.0,
            )?;
            b.record_barrier(&mut rec);

            let v_scale = 1.0f32 / (vhd as f32).sqrt();
            for el in &vlm.encoder_layers {
                b.record_rmsnorm(
                    &mut rec,
                    b.buf_slice(&vlm.b_vis),
                    b.buf_slice(&el.norm1.weight),
                    b.buf_slice(&vlm.b_vnorm),
                    n_vis as u32,
                    vd as u32,
                    dt,
                    el.norm1.weight_dtype,
                    dt,
                    0,
                    1e-5,
                    vd as u32,
                )?;
                b.record_barrier(&mut rec);
                b.record_linear_prefill(&self.rt, &mut rec, &el.q_proj, b.buf_slice(&vlm.b_vnorm), b.buf_slice(&vlm.b_vq), dt, dt, n_vis as u32)?;
                b.record_linear_prefill(&self.rt, &mut rec, &el.k_proj, b.buf_slice(&vlm.b_vnorm), b.buf_slice(&vlm.b_vk), dt, dt, n_vis as u32)?;
                b.record_linear_prefill(&self.rt, &mut rec, &el.v_proj, b.buf_slice(&vlm.b_vnorm), b.buf_slice(&vlm.b_vv), dt, dt, n_vis as u32)?;
                b.record_barrier(&mut rec);
                b.record_attn_batched(
                    &mut rec,
                    b.buf_slice(&vlm.b_vq),
                    b.buf_slice(&vlm.b_vk),
                    b.buf_slice(&vlm.b_vv),
                    b.buf_slice(&ws.decode_state_buf),
                    b.buf_slice(&vlm.b_vattn),
                    n_vis as u32,
                    n_vis as u32,
                    vh,
                    vh,
                    vhd,
                    n_vis as u32,
                    dt,
                    dt,
                    dt,
                    2, // bidirectional (bit0=0), flat [N, H, D] (bit1=1)
                    v_scale,
                    0,
                )?;
                b.record_barrier(&mut rec);
                b.record_linear_prefill(&self.rt, &mut rec, &el.out_proj, b.buf_slice(&vlm.b_vattn), b.buf_slice(&vlm.b_vproj), dt, dt, n_vis as u32)?;
                b.record_barrier(&mut rec);
                b.record_elem_residual_and_fusion(
                    &mut rec,
                    b.buf_slice(&vlm.b_vis),
                    Some(b.buf_slice(&vlm.b_vproj)),
                    None,
                    b.buf_slice(&vlm.b_vis),
                    0,
                    (n_vis * vd) as u32,
                    0,
                    0,
                    0,
                    dt_pk4,
                    0,
                    0,
                    0,
                    1.0,
                    1.0,
                )?;
                b.record_barrier(&mut rec);
                b.record_rmsnorm(
                    &mut rec,
                    b.buf_slice(&vlm.b_vis),
                    b.buf_slice(&el.norm2.weight),
                    b.buf_slice(&vlm.b_vnorm),
                    n_vis as u32,
                    vd as u32,
                    dt,
                    el.norm2.weight_dtype,
                    dt,
                    0,
                    1e-5,
                    vd as u32,
                )?;
                b.record_barrier(&mut rec);
                b.record_linear_prefill(&self.rt, &mut rec, &el.fc1, b.buf_slice(&vlm.b_vnorm), b.buf_slice(&vlm.b_vfc1), dt, dt, n_vis as u32)?;
                b.record_barrier(&mut rec);
                b.record_elem_gelu(&mut rec, b.buf_slice(&vlm.b_vfc1), b.buf_slice(&vlm.b_vfc1), (n_vis * vi) as u32, dt, dt, true)?;
                b.record_barrier(&mut rec);
                b.record_linear_prefill(&self.rt, &mut rec, &el.fc2, b.buf_slice(&vlm.b_vfc1), b.buf_slice(&vlm.b_vproj), dt, dt, n_vis as u32)?;
                b.record_barrier(&mut rec);
                b.record_elem_residual_and_fusion(
                    &mut rec,
                    b.buf_slice(&vlm.b_vis),
                    Some(b.buf_slice(&vlm.b_vproj)),
                    None,
                    b.buf_slice(&vlm.b_vis),
                    0,
                    (n_vis * vd) as u32,
                    0,
                    0,
                    0,
                    dt_pk4,
                    0,
                    0,
                    0,
                    1.0,
                    1.0,
                )?;
                b.record_barrier(&mut rec);
            }
            b.record_rmsnorm(
                &mut rec,
                b.buf_slice(&vlm.b_vis),
                b.buf_slice(&vlm.post_norm.weight),
                b.buf_slice(&vlm.b_vis),
                n_vis as u32,
                vd as u32,
                dt,
                vlm.post_norm.weight_dtype,
                dt,
                0,
                1e-5,
                vd as u32,
            )?;
            b.record_barrier(&mut rec);
            // Video Conv3d + transpose
            b.record_conv(
                &self.rt,
                &mut rec,
                &vlm.video_proj,
                b.buf_slice(&vlm.pvv_buf),
                b.buf_slice(&vlm.b_vid_nchw),
                &vlm.video_shape,
                dt,
                dt,
            )?;
            b.record_barrier(&mut rec);
            b.record_matrix_transpose(
                &mut rec,
                b.buf_slice(&vlm.b_vid_nchw),
                b.buf_slice(&vlm.b_vid_seq),
                vd as u32,
                n_vid as u32,
                eb as u32,
            )?;
            b.record_barrier(&mut rec);
            // Mean pool both streams + 0.5*(vis_mean + vid_mean) + projector + broadcast add * 0.125
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&vlm.b_vis),
                None,
                None,
                b.buf_slice(&vlm.b_vis_mean),
                3,
                vd as u32,
                n_vis as u32,
                vd as u32,
                0,
                dt_pk4,
                0,
                0,
                0,
                1.0,
                0.0,
            )?;
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&vlm.b_vid_seq),
                None,
                None,
                b.buf_slice(&vlm.b_vid_mean),
                3,
                vd as u32,
                n_vid as u32,
                vd as u32,
                0,
                dt_pk4,
                0,
                0,
                0,
                1.0,
                0.0,
            )?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&vlm.b_vis_mean),
                Some(b.buf_slice(&vlm.b_vid_mean)),
                None,
                b.buf_slice(&vlm.b_mm_pool),
                2,
                vd as u32,
                1,
                vd as u32,
                0,
                dt_pk4,
                0,
                0,
                0,
                0.5,
                0.5,
            )?;
            b.record_barrier(&mut rec);
            b.record_linear(&self.rt, &mut rec, &vlm.proj_linear_1, b.buf_slice(&vlm.b_mm_pool), b.buf_slice(&vlm.b_mm_l1), dt, dt, 1)?;
            b.record_barrier(&mut rec);
            b.record_elem_swiglu_mul(&mut rec, b.buf_slice(&vlm.b_mm_l1), b.buf_slice(&vlm.b_mm_l1), None, b.buf_slice(&vlm.b_mm_l1), h, h, dt, dt, 0, 2)?;
            b.record_barrier(&mut rec);
            b.record_linear(&self.rt, &mut rec, &vlm.proj_linear_2, b.buf_slice(&vlm.b_mm_l1), b.buf_slice(&vlm.b_mm_proj), dt, dt, 1)?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&ws.hidden_buf),
                Some(b.buf_slice(&vlm.b_mm_proj)),
                None,
                b.buf_slice(&ws.hidden_buf),
                2,
                prompt_len * h,
                prompt_len,
                h,
                0,
                dt_pk4,
                1, // broadcast_b
                0,
                0,
                1.0,
                0.125,
            )?;
            b.submit_eager_and_wait(rec)?;
        }

        if let Some(ref aud) = self.audio_frontend {
            let ad = self.cfg.audio_hidden_size;
            let ai = self.cfg.audio_intermediate_size;
            let ah = self.cfg.audio_num_heads as u32;
            let ahd = (ad / self.cfg.audio_num_heads) as u32;
            let seed_f = (((first_prompt_tok as f32) % 19.0) - 9.0) * 0.0625;
            let n_mel = 80 * 70;
            let mel_f32: Vec<f32> = (0..n_mel)
                .map(|i| -0.5 + (i as f32) / ((n_mel - 1) as f32) + seed_f)
                .collect();
            b.write_buf(&aud.mel_buf, 0, &encode_host_f32_to_dtype(&mel_f32, dt))?;

            let mut rec = b.begin_eager()?;
            b.record_conv(&self.rt, &mut rec, &aud.conv1, b.buf_slice(&aud.mel_buf), b.buf_slice(&aud.b_c1), &aud.conv1_shape, dt, dt)?;
            b.record_barrier(&mut rec);
            b.record_elem_gelu(&mut rec, b.buf_slice(&aud.b_c1), b.buf_slice(&aud.b_c1), (ad * 70) as u32, dt, dt, true)?;
            b.record_barrier(&mut rec);
            b.record_conv(&self.rt, &mut rec, &aud.conv2, b.buf_slice(&aud.b_c1), b.buf_slice(&aud.b_c2), &aud.conv2_shape, dt, dt)?;
            b.record_barrier(&mut rec);
            b.record_elem_gelu(&mut rec, b.buf_slice(&aud.b_c2), b.buf_slice(&aud.b_c2), (ad * 35) as u32, dt, dt, true)?;
            b.record_barrier(&mut rec);
            b.record_conv(&self.rt, &mut rec, &aud.grouped_conv, b.buf_slice(&aud.b_c2), b.buf_slice(&aud.b_cg), &aud.grouped_shape, dt, dt)?;
            b.record_barrier(&mut rec);
            b.record_elem_gelu(&mut rec, b.buf_slice(&aud.b_cg), b.buf_slice(&aud.b_cg), (ad * 35) as u32, dt, dt, true)?;
            b.record_barrier(&mut rec);
            // Depthwise conv1d (`[ad, 35]` * `[ad, 4]` -> `[ad, 32]`, op_kind = 5: dim1=L_in, dim2=K_sz, param0=L_out, param1=stride)
            let dw_dt_pk = (dt as u32)
                | ((aud.depthwise_dtype as u32) << 8)
                | ((dt as u32) << 24);
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&aud.b_cg),
                Some(b.buf_slice(&aud.depthwise_w)),
                None,
                b.buf_slice(&aud.b_dw),
                5,
                (ad * 32) as u32,
                ad as u32,
                35,
                4,
                dw_dt_pk,
                0,
                32, // L_out
                1,  // stride | (pad << 16)
                1.0,
                0.0,
            )?;
            b.record_barrier(&mut rec);
            b.record_matrix_transpose(&mut rec, b.buf_slice(&aud.b_dw), b.buf_slice(&aud.b_seq), ad as u32, 32, eb as u32)?;
            b.record_barrier(&mut rec);
            // Add learned positional embedding `[32, ad]`
            let pos_add_dt = (dt as u32)
                | ((aud.embed_pos_dtype as u32) << 8)
                | ((dt as u32) << 24);
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&aud.b_seq),
                Some(b.buf_slice(&aud.embed_positions)),
                None,
                b.buf_slice(&aud.b_seq),
                0,
                (32 * ad) as u32,
                0,
                0,
                0,
                pos_add_dt,
                0,
                0,
                0,
                1.0,
                1.0,
            )?;
            b.record_barrier(&mut rec);
            // Audio encoder self-attention + MLP
            b.record_rmsnorm(&mut rec, b.buf_slice(&aud.b_seq), b.buf_slice(&aud.enc_norm1.weight), b.buf_slice(&aud.b_anorm), 32, ad as u32, dt, aud.enc_norm1.weight_dtype, dt, 0, 1e-5, ad as u32)?;
            b.record_barrier(&mut rec);
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_q, b.buf_slice(&aud.b_anorm), b.buf_slice(&aud.b_aq), dt, dt, 32)?;
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_k, b.buf_slice(&aud.b_anorm), b.buf_slice(&aud.b_ak), dt, dt, 32)?;
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_v, b.buf_slice(&aud.b_anorm), b.buf_slice(&aud.b_av), dt, dt, 32)?;
            b.record_barrier(&mut rec);
            b.record_attn_batched(
                &mut rec,
                b.buf_slice(&aud.b_aq),
                b.buf_slice(&aud.b_ak),
                b.buf_slice(&aud.b_av),
                b.buf_slice(&ws.decode_state_buf),
                b.buf_slice(&aud.b_aattn),
                32,
                32,
                ah,
                ah,
                ahd,
                32,
                dt,
                dt,
                dt,
                2,
                1.0f32 / (ahd as f32).sqrt(),
                0,
            )?;
            b.record_barrier(&mut rec);
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_out, b.buf_slice(&aud.b_aattn), b.buf_slice(&aud.b_aproj), dt, dt, 32)?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(&mut rec, b.buf_slice(&aud.b_seq), Some(b.buf_slice(&aud.b_aproj)), None, b.buf_slice(&aud.b_seq), 0, (32 * ad) as u32, 0, 0, 0, dt_pk4, 0, 0, 0, 1.0, 1.0)?;
            b.record_barrier(&mut rec);
            b.record_rmsnorm(&mut rec, b.buf_slice(&aud.b_seq), b.buf_slice(&aud.enc_norm2.weight), b.buf_slice(&aud.b_anorm), 32, ad as u32, dt, aud.enc_norm2.weight_dtype, dt, 0, 1e-5, ad as u32)?;
            b.record_barrier(&mut rec);
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_fc1, b.buf_slice(&aud.b_anorm), b.buf_slice(&aud.b_afc1), dt, dt, 32)?;
            b.record_barrier(&mut rec);
            b.record_elem_gelu(&mut rec, b.buf_slice(&aud.b_afc1), b.buf_slice(&aud.b_afc1), (32 * ai) as u32, dt, dt, true)?;
            b.record_barrier(&mut rec);
            b.record_linear_prefill(&self.rt, &mut rec, &aud.enc_fc2, b.buf_slice(&aud.b_afc1), b.buf_slice(&aud.b_aproj), dt, dt, 32)?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(&mut rec, b.buf_slice(&aud.b_seq), Some(b.buf_slice(&aud.b_aproj)), None, b.buf_slice(&aud.b_seq), 0, (32 * ad) as u32, 0, 0, 0, dt_pk4, 0, 0, 0, 1.0, 1.0)?;
            b.record_barrier(&mut rec);
            b.record_rmsnorm(&mut rec, b.buf_slice(&aud.b_seq), b.buf_slice(&aud.enc_final_norm.weight), b.buf_slice(&aud.b_seq), 32, ad as u32, dt, aud.enc_final_norm.weight_dtype, dt, 0, 1e-5, ad as u32)?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(&mut rec, b.buf_slice(&aud.b_seq), None, None, b.buf_slice(&aud.b_amean), 3, ad as u32, 32, ad as u32, 0, dt_pk4, 0, 0, 0, 1.0, 0.0)?;
            b.record_barrier(&mut rec);
            b.record_linear(&self.rt, &mut rec, &aud.audio_projector, b.buf_slice(&aud.b_amean), b.buf_slice(&aud.b_asum), dt, dt, 1)?;
            b.record_barrier(&mut rec);
            b.record_elem_residual_and_fusion(&mut rec, b.buf_slice(&ws.hidden_buf), Some(b.buf_slice(&aud.b_asum)), None, b.buf_slice(&ws.hidden_buf), 2, prompt_len * h, prompt_len, h, 0, dt_pk4, 1, 0, 0, 1.0, 0.125)?;
            b.submit_eager_and_wait(rec)?;
        }
        Ok(())
    }

    /// Return per-submission layer chunk size for BitLock Vulkan ultra-high-expert (`>= 256` experts)
    /// `MoE` models so each `vkQueueSubmit2` command buffer stays well under the `~2.0s` AMDGPU
    /// compute ring TDR watchdog while `<= 128`-expert sparse-indirect MoE (e.g. `OLMoE` `64E`,
    /// `~25 ms/tok`) and all dense checkpoints remain single-submit (`layers.len()`).
    #[inline]
    fn decode_chunk_layers(&self, b: &B) -> usize {
        if b.backend_code() == (LSI4_BACKEND_VULKAN as u32)
            && self.info.is_bitlock_checkpoint != 0
            && self.cfg.num_local_experts >= 256
            && self
                .layers
                .iter()
                .any(|l| matches!(l.mlp, MlpBlock::SparseMoe { .. }))
        {
            4usize
        } else {
            self.layers.len().max(1)
        }
    }

    /// Record one chunk (`layer_range`, optional leading embed, optional trailing final norm +
    /// `lm_head` + `argmax_step`) of a single-token decode step into `rec`.
    fn record_decode_step_chunk(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        rec: &mut B::Recorder,
        max_gen_tokens: u32,
        layer_range: std::ops::Range<usize>,
        include_embed: bool,
        include_tail: bool,
    ) -> Result<(), String> {
        let dt = self.cfg.act_dtype;
        let h = self.cfg.hidden_size as u32;
        let rms_flags = if self.cfg.rmsnorm_cast_before_weight { 2u32 } else { 0u32 };

        if include_embed {
            b.record_embed(
                &self.rt,
                rec,
                &self.embed,
                b.buf_slice(&ws.cur_tok_buf),
                LSI4_DTYPE_U32,
                b.buf_slice(&ws.hidden_buf),
                dt,
                1,
            )?;
            b.record_barrier(rec);
        }
        let fused_final = if !layer_range.is_empty() {
            self.record_decoder_stack_range_ex(
                b,
                ws,
                rec,
                1,
                true,
                0,
                layer_range,
                false,
                false,
                include_tail,
            )?
        } else {
            false
        };

        if !include_tail {
            return Ok(());
        }

        // Final norm (when not already fused into last layer post-MLP residual) -> lm_head -> GPU argmax_step
        if !fused_final {
            if matches!(self.cfg.arch, ModelArch::GptNeoX) {
                b.record_layernorm(
                    rec,
                    b.buf_slice(&ws.hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    self.final_norm.bias.as_ref().map(|(bb, _)| b.buf_slice(bb)),
                    b.buf_slice(&ws.last_hidden_buf),
                    1,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    self.final_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                    self.cfg.norm_eps,
                    h,
                )?;
            } else {
                b.record_rmsnorm(
                    rec,
                    b.buf_slice(&ws.hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    b.buf_slice(&ws.last_hidden_buf),
                    1,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    rms_flags,
                    self.cfg.norm_eps,
                    h,
                )?;
            }
            b.record_barrier(rec);
        }
        b.record_linear(
            &self.rt,
            rec,
            &self.lm_head,
            b.buf_slice(&ws.last_hidden_buf),
            b.buf_slice(&ws.logits_buf),
            dt,
            LSI4_DTYPE_F32,
            1,
        )?;
        b.record_barrier(rec);
        b.record_moe_router_or_argmax(
            rec,
            b.buf_slice(&ws.logits_buf),
            b.buf_slice(&ws.cur_tok_buf),
            b.buf_slice(&ws.gen_tokens_buf),
            b.buf_slice(&ws.decode_state_buf),
            1, // argmax_step
            1, // pos_inc = 1
            self.cfg.vocab_size as u32,
            1,
            LSI4_DTYPE_F32,
            2, // bit1 = advance state_buf[0] & state_buf[1]
            0,
            max_gen_tokens,
        )?;
        b.record_barrier(rec);
        Ok(())
    }

    fn run_eager_decode_step(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        let total = self.layers.len();
        let chunk = self.decode_chunk_layers(b).max(1);
        if total == 0 {
            let mut rec = b.begin_eager()?;
            self.record_decode_step_chunk(b, ws, &mut rec, max_gen_tokens, 0..0, true, true)?;
            return b.submit_eager_and_wait(rec);
        }
        let mut l_start = 0usize;
        while l_start < total {
            let l_end = (l_start + chunk).min(total);
            let mut rec = b.begin_eager()?;
            self.record_decode_step_chunk(
                b,
                ws,
                &mut rec,
                max_gen_tokens,
                l_start..l_end,
                l_start == 0,
                l_end == total,
            )?;
            b.submit_eager_and_wait(rec)?;
            l_start = l_end;
        }
        Ok(())
    }

    fn run_prefill(
        &self,
        b: &B,
        ws: &mut ModelWorkspace<B>,
        prompt_ids: &[u32],
        max_gen_tokens: u32,
    ) -> Result<f64, String> {
        self.run_prefill_from_pos(b, ws, prompt_ids, 0, max_gen_tokens)
    }

    fn run_prefill_from_pos(
        &self,
        b: &B,
        ws: &mut ModelWorkspace<B>,
        prompt_ids: &[u32],
        start_kv_pos: u32,
        max_gen_tokens: u32,
    ) -> Result<f64, String> {
        let p_len = prompt_ids.len();
        if p_len == 0 {
            return Err("prompt_ids must be non-empty".to_string());
        }
        let end_pos = (start_kv_pos as usize)
            .checked_add(p_len)
            .ok_or_else(|| "prompt KV position overflow".to_string())?;
        if end_pos > ws.max_seq_len {
            return Err(format!(
                "prompt range [{}..{}) exceeds max_seq_len {}",
                start_kv_pos, end_pos, ws.max_seq_len
            ));
        }
        if p_len > ws.max_prefill_n {
            let new_n = p_len.next_power_of_two().min(ws.max_seq_len);
            if start_kv_pos > 0 {
                return Err(format!(
                    "prefill tail length {} exceeds allocated max_prefill_n {} while reusing KV prefix {}",
                    p_len, ws.max_prefill_n, start_kv_pos
                ));
            }
            *ws = alloc_workspace(b, &self.cfg, ws.max_seq_len, new_n)?;
        }

        let t0 = Instant::now();
        b.write_buf(&ws.prompt_ids_buf, 0, bytemuck::cast_slice(prompt_ids))?;
        let init_state: [u32; 4] = [start_kv_pos, 0, prompt_ids[p_len - 1], 0];
        b.write_buf(&ws.decode_state_buf, 0, bytemuck::cast_slice(&init_state))?;

        let dt = self.cfg.act_dtype;
        let eb = dtype_byte_len(dt, 1);
        let h = self.cfg.hidden_size as u32;
        let rms_flags = if self.cfg.rmsnorm_cast_before_weight { 2u32 } else { 0u32 };

        // Step A: Embed prompt tokens into `ws.hidden_buf`
        {
            let mut rec = b.begin_eager()?;
            b.record_embed(
                &self.rt,
                &mut rec,
                &self.embed,
                b.buf_slice(&ws.prompt_ids_buf),
                LSI4_DTYPE_U32,
                b.buf_slice(&ws.hidden_buf),
                dt,
                p_len as u32,
            )?;
            b.submit_eager_and_wait(rec)?;
        }

        // Step B: Optional multimodal frontend (`UniversalVlm`/`UniversalAudio`, when prompt_len > 1)
        if p_len > 1
            && start_kv_pos == 0
            && (self.vlm_frontend.is_some() || self.audio_frontend.is_some())
        {
            self.run_multimodal_prefill_frontend(b, ws, prompt_ids[0], p_len as u32)?;
        }

        // Step C: Decoder stack (chunked every 2 layers on multi-token FP32, >= 512-token prompts,
        // or multi-expert MoE models with > 8 tokens, or every 8 layers on >= 28-layer models with
        // > 8 tokens, so single Vulkan command buffers stay well below OS/driver ~2.0s TDR watchdogs)
        // + last-token final norm + lm_head + GPU argmax.
        let base_chunk_layers = compute_prefill_chunk_layers(
            dt,
            p_len,
            self.layers.len(),
            self.cfg.num_local_experts > 1
                || self
                    .layers
                    .iter()
                    .any(|l| matches!(l.mlp, MlpBlock::SparseMoe { .. })),
        );
        let chunk_layers = if self.decode_chunk_layers(b) == 1 {
            1usize
        } else {
            base_chunk_layers
        };
        {
            let total_layers = self.layers.len();
            let mut l_start = 0usize;
            while l_start + chunk_layers < total_layers {
                let l_end = l_start + chunk_layers;
                let mut rec = b.begin_eager()?;
                self.record_decoder_stack_range(
                    b,
                    ws,
                    &mut rec,
                    p_len as u32,
                    false,
                    start_kv_pos,
                    l_start..l_end,
                )?;
                b.submit_eager_and_wait(rec)?;
                l_start = l_end;
            }
            let mut rec = b.begin_eager()?;
            if l_start < total_layers {
                self.record_decoder_stack_range(
                    b,
                    ws,
                    &mut rec,
                    p_len as u32,
                    false,
                    start_kv_pos,
                    l_start..total_layers,
                )?;
            }
            // Copy last token hidden vector `[p_len - 1, H]` -> `last_hidden_buf[0, H]` (offset 0!)
            let last_off = ((p_len - 1) * self.cfg.hidden_size * eb) as u64;
            let row_bytes = (self.cfg.hidden_size * eb) as u64;
            let src_last = b.buf_slice(&ws.hidden_buf).subslice(last_off, row_bytes);
            b.record_copy_buf(&mut rec, src_last, b.buf_slice(&ws.last_hidden_buf), row_bytes)?;
            b.record_barrier(&mut rec);

            if matches!(self.cfg.arch, ModelArch::GptNeoX) {
                b.record_layernorm(
                    &mut rec,
                    b.buf_slice(&ws.last_hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    self.final_norm.bias.as_ref().map(|(bb, _)| b.buf_slice(bb)),
                    b.buf_slice(&ws.last_hidden_buf),
                    1,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    self.final_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                    self.cfg.norm_eps,
                    h,
                )?;
            } else {
                b.record_rmsnorm(
                    &mut rec,
                    b.buf_slice(&ws.last_hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    b.buf_slice(&ws.last_hidden_buf),
                    1,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    rms_flags,
                    self.cfg.norm_eps,
                    h,
                )?;
            }
            b.record_barrier(&mut rec);
            b.record_linear(
                &self.rt,
                &mut rec,
                &self.lm_head,
                b.buf_slice(&ws.last_hidden_buf),
                b.buf_slice(&ws.logits_buf),
                dt,
                LSI4_DTYPE_F32,
                1,
            )?;
            b.record_barrier(&mut rec);
            b.record_moe_router_or_argmax(
                &mut rec,
                b.buf_slice(&ws.logits_buf),
                b.buf_slice(&ws.cur_tok_buf),
                b.buf_slice(&ws.gen_tokens_buf),
                b.buf_slice(&ws.decode_state_buf),
                1,
                p_len as u32, // advances state[0] from 0 -> p_len, state[1] from 0 -> 1
                self.cfg.vocab_size as u32,
                1,
                LSI4_DTYPE_F32,
                2,
                0,
                max_gen_tokens,
            )?;
            b.submit_eager_and_wait(rec)?;
        }
        Ok(t0.elapsed().as_secs_f64() * 1000.0)
    }

    fn ensure_decode_graph(
        &self,
        b: &B,
        ws: &mut ModelWorkspace<B>,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        if !ws.decode_graph_chunks.is_empty() {
            return Ok(());
        }
        // Warm up backend plan/allocator/hipBLASLt caches with one eager step before capture
        // (mandatory for `hipStreamBeginCapture` so zero lazy mallocs occur inside graph capture).
        let saved_state_bytes = read_buf_vec(b, &ws.decode_state_buf, 0, 16)?;
        let saved_tok_bytes = read_buf_vec(b, &ws.cur_tok_buf, 0, 4)?;
        self.run_eager_decode_step(b, ws, max_gen_tokens)?;
        b.write_buf(&ws.decode_state_buf, 0, &saved_state_bytes)?;
        b.write_buf(&ws.cur_tok_buf, 0, &saved_tok_bytes)?;

        let total = self.layers.len();
        let chunk = self.decode_chunk_layers(b).max(1);
        let mut graphs = Vec::new();
        if total == 0 {
            let mut rec = b.begin_graph_capture()?;
            if let Err(e) =
                self.record_decode_step_chunk(b, ws, &mut rec, max_gen_tokens, 0..0, true, true)
            {
                let _ = b.end_graph_capture(rec);
                return Err(e);
            }
            graphs.push(b.end_graph_capture(rec)?);
        } else {
            let mut l_start = 0usize;
            while l_start < total {
                let l_end = (l_start + chunk).min(total);
                let mut rec = b.begin_graph_capture()?;
                if let Err(e) = self.record_decode_step_chunk(
                    b,
                    ws,
                    &mut rec,
                    max_gen_tokens,
                    l_start..l_end,
                    l_start == 0,
                    l_end == total,
                ) {
                    let _ = b.end_graph_capture(rec);
                    return Err(e);
                }
                graphs.push(b.end_graph_capture(rec)?);
                l_start = l_end;
            }
        }
        ws.decode_graph_chunks = graphs;
        Ok(())
    }

    /// Record one complete zero-flip separated-mantissa self-speculative decode cycle:
    /// `k_draft` `N = 1` `Plane-A`-only draft steps (`op_kind = 2`, rewinding `seq_pos` on GPU
    /// on step `k_draft - 1`) followed by one batched `N = k_draft + 1` exact `Plane-A | Plane-B`
    /// verification step (`op_kind = 3`, accepting `1..=k_draft + 1` exact greedy tokens matching
    /// `N = 1` token-for-token with `0` flips and `0` host syncs inside the cycle).
    fn record_spec_decode_cycle(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        rec: &mut B::Recorder,
        k_draft: u32,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        let dt = self.cfg.act_dtype;
        let h = self.cfg.hidden_size as u32;
        let rms_flags = if self.cfg.rmsnorm_cast_before_weight {
            2u32
        } else {
            0u32
        };

        // Phase A: `k_draft` Plane-A-only N = 1 draft steps
        for s in 0..k_draft {
            b.record_embed(
                &self.rt,
                rec,
                &self.embed,
                b.buf_slice(&ws.cur_tok_buf),
                LSI4_DTYPE_U32,
                b.buf_slice(&ws.hidden_buf),
                dt,
                1,
            )?;
            b.record_barrier(rec);
            let fused_final_a = self.record_decoder_stack_range_ex(
                b,
                ws,
                rec,
                1,
                true,
                0,
                0..self.layers.len(),
                false,
                true,
                true,
            )?;
            if !fused_final_a {
                if matches!(self.cfg.arch, ModelArch::GptNeoX) {
                    b.record_layernorm(
                        rec,
                        b.buf_slice(&ws.hidden_buf),
                        b.buf_slice(&self.final_norm.weight),
                        self.final_norm.bias.as_ref().map(|(bb, _)| b.buf_slice(bb)),
                        b.buf_slice(&ws.last_hidden_buf),
                        1,
                        h,
                        dt,
                        self.final_norm.weight_dtype,
                        dt,
                        self.final_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                        self.cfg.norm_eps,
                        h,
                    )?;
                } else {
                    b.record_rmsnorm(
                        rec,
                        b.buf_slice(&ws.hidden_buf),
                        b.buf_slice(&self.final_norm.weight),
                        b.buf_slice(&ws.last_hidden_buf),
                        1,
                        h,
                        dt,
                        self.final_norm.weight_dtype,
                        dt,
                        rms_flags,
                        self.cfg.norm_eps,
                        h,
                    )?;
                }
                b.record_barrier(rec);
            }
            b.record_linear_draft(
                &self.rt,
                rec,
                &self.lm_head,
                b.buf_slice(&ws.last_hidden_buf),
                b.buf_slice(&ws.logits_buf),
                dt,
                LSI4_DTYPE_F32,
                1,
            )?;
            b.record_barrier(rec);
            let draft_flags = if s + 1 == k_draft { 8u32 } else { 0u32 };
            b.record_moe_router_or_argmax(
                rec,
                b.buf_slice(&ws.logits_buf),
                b.buf_slice(&ws.cur_tok_buf),
                b.buf_slice(&ws.spec_tokens_buf),
                b.buf_slice(&ws.decode_state_buf),
                2, // spec_draft_argmax_step
                1,
                self.cfg.vocab_size as u32,
                s,
                LSI4_DTYPE_F32,
                draft_flags,
                0,
                max_gen_tokens,
            )?;
            b.record_barrier(rec);
        }

        // Phase B: single batched `N = k_draft + 1` exact Plane-A | Plane-B verification pass
        let n_ver = k_draft + 1;
        b.record_embed(
            &self.rt,
            rec,
            &self.embed,
            b.buf_slice(&ws.spec_tokens_buf),
            LSI4_DTYPE_U32,
            b.buf_slice(&ws.hidden_buf),
            dt,
            n_ver,
        )?;
        b.record_barrier(rec);
        let fused_final_b = self.record_decoder_stack_range_ex(
            b,
            ws,
            rec,
            n_ver,
            false,
            0,
            0..self.layers.len(),
            true,
            false,
            true,
        )?;
        if !fused_final_b {
            if matches!(self.cfg.arch, ModelArch::GptNeoX) {
                b.record_layernorm(
                    rec,
                    b.buf_slice(&ws.hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    self.final_norm.bias.as_ref().map(|(bb, _)| b.buf_slice(bb)),
                    b.buf_slice(&ws.last_hidden_buf),
                    n_ver,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    self.final_norm.bias.as_ref().map(|(_, d)| *d).unwrap_or(0),
                    self.cfg.norm_eps,
                    h,
                )?;
            } else {
                b.record_rmsnorm(
                    rec,
                    b.buf_slice(&ws.hidden_buf),
                    b.buf_slice(&self.final_norm.weight),
                    b.buf_slice(&ws.last_hidden_buf),
                    n_ver,
                    h,
                    dt,
                    self.final_norm.weight_dtype,
                    dt,
                    rms_flags,
                    self.cfg.norm_eps,
                    h,
                )?;
            }
            b.record_barrier(rec);
        }
        b.record_linear(
            &self.rt,
            rec,
            &self.lm_head,
            b.buf_slice(&ws.last_hidden_buf),
            b.buf_slice(&ws.logits_buf),
            dt,
            LSI4_DTYPE_F32,
            n_ver,
        )?;
        b.record_barrier(rec);
        b.record_moe_router_or_argmax(
            rec,
            b.buf_slice(&ws.logits_buf),
            b.buf_slice(&ws.cur_tok_buf),
            b.buf_slice(&ws.gen_tokens_buf),
            b.buf_slice(&ws.decode_state_buf),
            3, // spec_verify_accept_step
            n_ver,
            self.cfg.vocab_size as u32,
            1,
            LSI4_DTYPE_F32,
            0,
            0,
            max_gen_tokens,
        )?;
        b.record_barrier(rec);
        Ok(())
    }

    fn capture_spec_cycle_graph_restoring_state(
        &self,
        b: &B,
        ws: &ModelWorkspace<B>,
        k_draft: u32,
        max_gen_tokens: u32,
    ) -> Result<B::Graph, String> {
        let saved_state_bytes = read_buf_vec(b, &ws.decode_state_buf, 0, 128)?;
        let saved_tok_bytes = read_buf_vec(b, &ws.cur_tok_buf, 0, 4)?;
        let saved_gen_step = read_u32_le(&saved_state_bytes, 1) as usize;
        let gen_off = (saved_gen_step * 4) as u64;
        let gen_save_len = ws
            .max_seq_len
            .saturating_sub(saved_gen_step)
            .min(20)
            * 4;
        let saved_gen_bytes = if gen_save_len > 0 {
            read_buf_vec(b, &ws.gen_tokens_buf, gen_off, gen_save_len)?
        } else {
            Vec::new()
        };
        {
            let mut rec = b.begin_eager()?;
            self.record_spec_decode_cycle(b, ws, &mut rec, k_draft, max_gen_tokens)?;
            b.submit_eager_and_wait(rec)?;
        }
        b.write_buf(&ws.decode_state_buf, 0, &saved_state_bytes)?;
        b.write_buf(&ws.cur_tok_buf, 0, &saved_tok_bytes)?;
        if !saved_gen_bytes.is_empty() {
            b.write_buf(&ws.gen_tokens_buf, gen_off, &saved_gen_bytes)?;
        }
        let mut rec = b.begin_graph_capture()?;
        if let Err(e) = self.record_spec_decode_cycle(b, ws, &mut rec, k_draft, max_gen_tokens) {
            let _ = b.end_graph_capture(rec);
            return Err(e);
        }
        b.end_graph_capture(rec)
    }

    fn ensure_spec_decode_graphs(
        &self,
        b: &B,
        ws: &mut ModelWorkspace<B>,
        max_gen_tokens: u32,
    ) -> Result<(), String> {
        self.ensure_decode_graph(b, ws, max_gen_tokens)?;
        let k_rem63 = (63 % (self.spec_k_draft + 1)).saturating_sub(1);
        let need_rem63 = k_rem63 >= 2
            && (k_rem63 as usize) < ws.spec_tail_graphs.len()
            && ws.spec_tail_graphs[k_rem63 as usize].is_none();
        if ws.spec_decode_graph.is_some()
            && ws.spec_tail_graphs[2].is_some()
            && !need_rem63
        {
            return Ok(());
        }
        if ws.spec_decode_graph.is_none() {
            let g = self.capture_spec_cycle_graph_restoring_state(
                b,
                ws,
                self.spec_k_draft,
                max_gen_tokens,
            )?;
            ws.spec_decode_graph = Some(g);
        }
        if ws.spec_tail_graphs[2].is_none() {
            let g = self.capture_spec_cycle_graph_restoring_state(b, ws, 2, max_gen_tokens)?;
            ws.spec_tail_graphs[2] = Some(g);
        }
        if need_rem63 && ws.spec_tail_graphs[k_rem63 as usize].is_none() {
            let g =
                self.capture_spec_cycle_graph_restoring_state(b, ws, k_rem63, max_gen_tokens)?;
            ws.spec_tail_graphs[k_rem63 as usize] = Some(g);
        }
        Ok(())
    }

    fn run_spec_decode_until(
        &self,
        b: &B,
        ws: &mut ModelWorkspace<B>,
        start_gen: u32,
        target_gen: u32,
        max_gen_tokens: u32,
        use_graph: bool,
    ) -> Result<(), String> {
        let n_ver = self.spec_k_draft + 1;
        let print_stats =
            std::env::var("LSI4_PRINT_SPEC_STATS").ok().as_deref() == Some("1");
        let mut total_main_cycles = 0u32;
        let mut total_tail_cycles = 0u32;
        let mut total_tail_draft_steps = 0u32;
        let mut total_n1_steps = 0u32;
        let mut cur_gen = start_gen;
        while cur_gen < target_gen {
            let rem = target_gen - cur_gen;
            if rem >= n_ver {
                let n_cyc = rem / n_ver;
                if use_graph {
                    let g = ws.spec_decode_graph.as_ref().unwrap();
                    b.replay_graph_steps(g, n_cyc)?;
                } else {
                    for _ in 0..n_cyc {
                        let mut rec = b.begin_eager()?;
                        self.record_spec_decode_cycle(
                            b,
                            ws,
                            &mut rec,
                            self.spec_k_draft,
                            max_gen_tokens,
                        )?;
                        b.submit_eager_and_wait(rec)?;
                    }
                }
                total_main_cycles += n_cyc;
                let st = read_buf_vec(b, &ws.decode_state_buf, 0, 8)?;
                let next_gen = read_u32_le(&st, 1);
                if next_gen <= cur_gen {
                    return Err(format!(
                        "self-spec decode made no progress (cur_gen={}, next_gen={})",
                        cur_gen, next_gen
                    ));
                }
                cur_gen = next_gen;
            } else if rem >= 3 {
                let k_tail = (rem - 1).min(self.spec_k_draft);
                if use_graph {
                    let tail_idx = k_tail as usize;
                    if ws.spec_tail_graphs[tail_idx].is_none() {
                        let g = self.capture_spec_cycle_graph_restoring_state(
                            b,
                            ws,
                            k_tail,
                            max_gen_tokens,
                        )?;
                        ws.spec_tail_graphs[tail_idx] = Some(g);
                    }
                    let g = ws.spec_tail_graphs[tail_idx].as_ref().unwrap();
                    b.replay_graph_steps(g, 1)?;
                } else {
                    let mut rec = b.begin_eager()?;
                    self.record_spec_decode_cycle(b, ws, &mut rec, k_tail, max_gen_tokens)?;
                    b.submit_eager_and_wait(rec)?;
                }
                total_tail_cycles += 1;
                total_tail_draft_steps += k_tail;
                let st = read_buf_vec(b, &ws.decode_state_buf, 0, 8)?;
                let next_gen = read_u32_le(&st, 1);
                if next_gen <= cur_gen {
                    return Err(format!(
                        "self-spec tail decode made no progress (cur_gen={}, next_gen={})",
                        cur_gen, next_gen
                    ));
                }
                cur_gen = next_gen;
            } else {
                if use_graph {
                    b.replay_graph_chunks(&ws.decode_graph_chunks, rem)?;
                } else {
                    for _ in 0..rem {
                        self.run_eager_decode_step(b, ws, max_gen_tokens)?;
                    }
                }
                total_n1_steps += rem;
                cur_gen = target_gen;
            }
        }
        if print_stats {
            let emitted = cur_gen.saturating_sub(start_gen);
            let plane_b_loads = total_main_cycles + total_tail_cycles + total_n1_steps;
            let draft_steps =
                total_main_cycles * self.spec_k_draft + total_tail_draft_steps;
            let avg_per_cyc = if plane_b_loads > 0 {
                (emitted as f64) / (plane_b_loads as f64)
            } else {
                0.0
            };
            eprintln!(
                "[LSI4_SPEC_STATS] k_draft={} emitted={} main_cyc={} tail_cyc={} n1={} draft_steps={} plane_b_loads={} avg_tok_per_plane_b={:.3}",
                self.spec_k_draft,
                emitted,
                total_main_cycles,
                total_tail_cycles,
                total_n1_steps,
                draft_steps,
                plane_b_loads,
                avg_per_cyc
            );
        }
        Ok(())
    }

    fn generate_greedy(
        &self,
        b: &B,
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
        let mut ws = self.ws.lock().unwrap();
        let spec_needed_seq = prompt_ids.len() + (max_new_tokens as usize) + 20;
        if self.can_bf16_self_spec && spec_needed_seq > ws.max_seq_len {
            let new_max_seq = (spec_needed_seq + 8).max(ws.max_seq_len);
            *ws = alloc_workspace(b, &self.cfg, new_max_seq, ws.max_prefill_n)?;
        }
        let max_gen = (ws.max_seq_len as u32).max(max_new_tokens);
        let prefill_ms = self.run_prefill(b, &mut ws, prompt_ids, max_gen)?;

        let first_step_logits = if return_first_logits {
            let logits_bytes = dtype_byte_len(LSI4_DTYPE_F32, self.cfg.vocab_size);
            let raw = read_buf_vec(b, &ws.logits_buf, 0, logits_bytes)?;
            Some(decode_host_f32_vec(&raw, LSI4_DTYPE_F32, self.cfg.vocab_size))
        } else {
            None
        };

        let rem_steps = max_new_tokens.saturating_sub(1);
        let t_dec = Instant::now();
        if rem_steps > 0 {
            if self.can_bf16_self_spec && rem_steps >= 3 {
                if use_graph {
                    self.ensure_spec_decode_graphs(b, &mut ws, max_gen)?;
                }
                self.run_spec_decode_until(b, &mut ws, 1, max_new_tokens, max_gen, use_graph)?;
            } else if use_graph {
                self.ensure_decode_graph(b, &mut ws, max_gen)?;
                b.replay_graph_chunks(&ws.decode_graph_chunks, rem_steps)?;
            } else {
                for _ in 0..rem_steps {
                    self.run_eager_decode_step(b, &ws, max_gen)?;
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;

        let raw_toks = read_buf_vec(b, &ws.gen_tokens_buf, 0, (max_new_tokens as usize) * 4)?;
        let generated_tokens: Vec<u32> = (0..max_new_tokens as usize)
            .map(|i| read_u32_le(&raw_toks, i))
            .collect();

        Ok(ModelGenerateResult {
            generated_tokens,
            first_step_logits,
            prefill_ms,
            decode_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_stream_with_prefix<F>(
        &self,
        b: &B,
        prompt_ids: &[u32],
        kv_prefix_len: u32,
        max_new_tokens: u32,
        eos_token_ids: &[u32],
        use_graph: bool,
        cancel_flag: Option<&AtomicBool>,
        mut on_token: F,
    ) -> Result<StreamGenerateResult, String>
    where
        F: FnMut(u32) -> bool,
    {
        if max_new_tokens == 0 {
            return Ok(StreamGenerateResult {
                generated_tokens: Vec::new(),
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Length,
            });
        }
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(StreamGenerateResult {
                generated_tokens: Vec::new(),
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Abort,
            });
        }
        let prefix_usize = kv_prefix_len as usize;
        if prefix_usize >= prompt_ids.len() {
            return Err(format!(
                "kv_prefix_len ({}) must be strictly less than prompt_ids.len() ({})",
                kv_prefix_len,
                prompt_ids.len()
            ));
        }
        let tail_ids = &prompt_ids[prefix_usize..];
        let mut ws = self.ws.lock().unwrap();
        let use_spec = self.can_bf16_self_spec && self.spec_enabled.load(Ordering::Relaxed);
        let spec_needed_seq = prompt_ids.len() + (max_new_tokens as usize) + 20;
        if use_spec && kv_prefix_len == 0 && spec_needed_seq > ws.max_seq_len {
            let new_max_seq = (spec_needed_seq + 8).max(ws.max_seq_len);
            *ws = alloc_workspace(b, &self.cfg, new_max_seq, ws.max_prefill_n)?;
        }
        let max_gen = (ws.max_seq_len as u32).max(max_new_tokens);
        let prefill_ms =
            self.run_prefill_from_pos(b, &mut ws, tail_ids, kv_prefix_len, max_gen)?;
        if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(StreamGenerateResult {
                generated_tokens: Vec::new(),
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 0,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Abort,
            });
        }

        let first_raw = read_buf_vec(b, &ws.gen_tokens_buf, 0, 4)?;
        let first_tok = read_u32_le(&first_raw, 0);
        let mut generated = Vec::with_capacity(max_new_tokens as usize);
        generated.push(first_tok);
        let keep_first = on_token(first_tok);
        if eos_token_ids.contains(&first_tok) {
            return Ok(StreamGenerateResult {
                completion_tokens: generated.len() as u32,
                generated_tokens: generated,
                prompt_tokens: prompt_ids.len() as u32,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Stop,
            });
        }
        if !keep_first || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
            return Ok(StreamGenerateResult {
                completion_tokens: generated.len() as u32,
                generated_tokens: generated,
                prompt_tokens: prompt_ids.len() as u32,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Abort,
            });
        }
        if max_new_tokens == 1 {
            return Ok(StreamGenerateResult {
                completion_tokens: generated.len() as u32,
                generated_tokens: generated,
                prompt_tokens: prompt_ids.len() as u32,
                prefill_ms,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Length,
            });
        }

        let seq_room = (ws.max_seq_len as u32).saturating_sub(prompt_ids.len() as u32);
        let target_gen = max_new_tokens.min(seq_room.saturating_add(1));
        let rem_steps = target_gen.saturating_sub(1);
        let mut cur_gen = 1u32;
        let mut finish_reason = FinishReason::Length;

        let t_dec = Instant::now();
        if rem_steps > 0 {
            if use_spec && rem_steps >= 3 {
                if use_graph {
                    self.ensure_spec_decode_graphs(b, &mut ws, max_gen)?;
                }
                let n_ver = self.spec_k_draft + 1;
                'spec_loop: while cur_gen < target_gen {
                    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        finish_reason = FinishReason::Abort;
                        break 'spec_loop;
                    }
                    let rem = target_gen - cur_gen;
                    if rem >= n_ver {
                        if use_graph {
                            let g = ws.spec_decode_graph.as_ref().unwrap();
                            b.replay_graph_steps(g, 1)?;
                        } else {
                            let mut rec = b.begin_eager()?;
                            self.record_spec_decode_cycle(
                                b,
                                &ws,
                                &mut rec,
                                self.spec_k_draft,
                                max_gen,
                            )?;
                            b.submit_eager_and_wait(rec)?;
                        }
                    } else if rem >= 3 {
                        let k_tail = (rem - 1).min(self.spec_k_draft);
                        if use_graph {
                            let tail_idx = k_tail as usize;
                            if ws.spec_tail_graphs[tail_idx].is_none() {
                                let g = self.capture_spec_cycle_graph_restoring_state(
                                    b,
                                    &mut ws,
                                    k_tail,
                                    max_gen,
                                )?;
                                ws.spec_tail_graphs[tail_idx] = Some(g);
                            }
                            let g = ws.spec_tail_graphs[tail_idx].as_ref().unwrap();
                            b.replay_graph_steps(g, 1)?;
                        } else {
                            let mut rec = b.begin_eager()?;
                            self.record_spec_decode_cycle(b, &ws, &mut rec, k_tail, max_gen)?;
                            b.submit_eager_and_wait(rec)?;
                        }
                    } else if use_graph {
                        self.ensure_decode_graph(b, &mut ws, max_gen)?;
                        b.replay_graph_chunks(&ws.decode_graph_chunks, 1)?;
                    } else {
                        self.run_eager_decode_step(b, &ws, max_gen)?;
                    }
                    let st = read_buf_vec(b, &ws.decode_state_buf, 0, 8)?;
                    let next_gen = read_u32_le(&st, 1).min(target_gen);
                    if next_gen <= cur_gen {
                        return Err(format!(
                            "self-spec stream decode made no progress (cur_gen={}, next_gen={})",
                            cur_gen, next_gen
                        ));
                    }
                    let n_new = (next_gen - cur_gen) as usize;
                    let raw_new = read_buf_vec(b, &ws.gen_tokens_buf, (cur_gen as u64) * 4, n_new * 4)?;
                    for i in 0..n_new {
                        let tok = read_u32_le(&raw_new, i);
                        generated.push(tok);
                        let keep = on_token(tok);
                        if eos_token_ids.contains(&tok) {
                            finish_reason = FinishReason::Stop;
                            break 'spec_loop;
                        }
                        if !keep || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                            finish_reason = FinishReason::Abort;
                            break 'spec_loop;
                        }
                    }
                    cur_gen = next_gen;
                }
            } else {
                if use_graph {
                    self.ensure_decode_graph(b, &mut ws, max_gen)?;
                }
                while cur_gen < target_gen {
                    if cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        finish_reason = FinishReason::Abort;
                        break;
                    }
                    if use_graph {
                        b.replay_graph_chunks(&ws.decode_graph_chunks, 1)?;
                    } else {
                        self.run_eager_decode_step(b, &ws, max_gen)?;
                    }
                    let raw_tok = read_buf_vec(b, &ws.gen_tokens_buf, (cur_gen as u64) * 4, 4)?;
                    let tok = read_u32_le(&raw_tok, 0);
                    generated.push(tok);
                    cur_gen += 1;
                    let keep = on_token(tok);
                    if eos_token_ids.contains(&tok) {
                        finish_reason = FinishReason::Stop;
                        break;
                    }
                    if !keep || cancel_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
                        finish_reason = FinishReason::Abort;
                        break;
                    }
                }
            }
        }
        let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
        let dec_steps = generated.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && dec_steps > 0 {
            (dec_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        Ok(StreamGenerateResult {
            completion_tokens: generated.len() as u32,
            generated_tokens: generated,
            prompt_tokens: prompt_ids.len() as u32,
            prefill_ms,
            decode_ms,
            decode_tok_s,
            finish_reason,
        })
    }

    fn prefill_tokens_only(&self, b: &B, tokens: &[u32], start_kv_pos: u32) -> Result<u32, String> {
        let mut ws = self.ws.lock().unwrap();
        let max_gen = ws.max_seq_len as u32;
        let _ = self.run_prefill_from_pos(b, &mut ws, tokens, start_kv_pos, max_gen)?;
        let raw = read_buf_vec(b, &ws.gen_tokens_buf, 0, 4)?;
        Ok(read_u32_le(&raw, 0))
    }

    fn kv_cache_geometry(&self) -> KvCacheGeometry {
        let ws = self.ws.lock().unwrap();
        let eb = dtype_byte_len(self.cfg.act_dtype, 1) as u32;
        let num_layers = self.cfg.num_hidden_layers as u32;
        let num_kv_heads = self.cfg.num_key_value_heads as u32;
        let head_dim = self.cfg.head_dim as u32;
        let tok_record_bytes = 2u64
            * (num_layers as u64)
            * (num_kv_heads as u64)
            * (head_dim as u64)
            * (eb as u64);
        KvCacheGeometry {
            num_layers,
            num_kv_heads,
            head_dim,
            kv_dtype: self.cfg.act_dtype,
            kv_dtype_bytes: eb,
            max_seq_len: ws.max_seq_len as u32,
            tok_record_bytes,
            rope_theta_bits: self.cfg.rope_theta.to_bits(),
            rms_norm_eps_bits: self.cfg.norm_eps.to_bits(),
        }
    }

    fn gather_kv_range(
        &self,
        b: &B,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let ws = self.ws.lock().unwrap();
        let max_seq = ws.max_seq_len;
        if start_tok > end_tok || (end_tok as usize) > max_seq {
            return Err(format!(
                "invalid KV gather range [{}..{}) for max_seq_len {}",
                start_tok, end_tok, max_seq
            ));
        }
        let n_tok = (end_tok - start_tok) as usize;
        if n_tok == 0 {
            return Ok(());
        }
        let eb = dtype_byte_len(self.cfg.act_dtype, 1);
        let num_layers = self.cfg.num_hidden_layers;
        let n_kv = self.cfg.num_key_value_heads;
        let head_bytes = self.cfg.head_dim * eb;
        let tok_record_bytes = 2 * num_layers * n_kv * head_bytes;
        let need = n_tok
            .checked_mul(tok_record_bytes)
            .ok_or_else(|| "KV gather byte length overflow".to_string())?;
        if dst.len() < need {
            return Err(format!(
                "KV gather buffer too small: got {} bytes, need {}",
                dst.len(),
                need
            ));
        }
        let span_bytes = n_tok * head_bytes;
        for layer in 0..num_layers {
            for head in 0..n_kv {
                let src_off = ((head * max_seq + start_tok as usize) * head_bytes) as u64;
                let k_raw = read_buf_vec(b, &ws.k_caches[layer], src_off, span_bytes)?;
                let v_raw = read_buf_vec(b, &ws.v_caches[layer], src_off, span_bytes)?;
                let k_in_tok = (layer * 2 * n_kv + head) * head_bytes;
                let v_in_tok = ((layer * 2 + 1) * n_kv + head) * head_bytes;
                for t in 0..n_tok {
                    let s = t * head_bytes;
                    let d_base = t * tok_record_bytes;
                    dst[d_base + k_in_tok..d_base + k_in_tok + head_bytes]
                        .copy_from_slice(&k_raw[s..s + head_bytes]);
                    dst[d_base + v_in_tok..d_base + v_in_tok + head_bytes]
                        .copy_from_slice(&v_raw[s..s + head_bytes]);
                }
            }
        }
        Ok(())
    }

    fn scatter_kv_range(
        &self,
        b: &B,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        let ws = self.ws.lock().unwrap();
        let max_seq = ws.max_seq_len;
        if start_tok > end_tok || (end_tok as usize) > max_seq {
            return Err(format!(
                "invalid KV scatter range [{}..{}) for max_seq_len {}",
                start_tok, end_tok, max_seq
            ));
        }
        let n_tok = (end_tok - start_tok) as usize;
        if n_tok == 0 {
            return Ok(());
        }
        let eb = dtype_byte_len(self.cfg.act_dtype, 1);
        let num_layers = self.cfg.num_hidden_layers;
        let n_kv = self.cfg.num_key_value_heads;
        let head_bytes = self.cfg.head_dim * eb;
        let tok_record_bytes = 2 * num_layers * n_kv * head_bytes;
        let need = n_tok
            .checked_mul(tok_record_bytes)
            .ok_or_else(|| "KV scatter byte length overflow".to_string())?;
        if src.len() < need {
            return Err(format!(
                "KV scatter buffer too small: got {} bytes, need {}",
                src.len(),
                need
            ));
        }
        let span_bytes = n_tok * head_bytes;
        let mut k_tmp = vec![0u8; span_bytes];
        let mut v_tmp = vec![0u8; span_bytes];
        for layer in 0..num_layers {
            for head in 0..n_kv {
                let dst_off = ((head * max_seq + start_tok as usize) * head_bytes) as u64;
                let k_in_tok = (layer * 2 * n_kv + head) * head_bytes;
                let v_in_tok = ((layer * 2 + 1) * n_kv + head) * head_bytes;
                for t in 0..n_tok {
                    let s_base = t * tok_record_bytes;
                    let d = t * head_bytes;
                    k_tmp[d..d + head_bytes]
                        .copy_from_slice(&src[s_base + k_in_tok..s_base + k_in_tok + head_bytes]);
                    v_tmp[d..d + head_bytes]
                        .copy_from_slice(&src[s_base + v_in_tok..s_base + v_in_tok + head_bytes]);
                }
                b.write_buf(&ws.k_caches[layer], dst_off, &k_tmp)?;
                b.write_buf(&ws.v_caches[layer], dst_off, &v_tmp)?;
            }
        }
        Ok(())
    }

    fn benchmark_decode(
        &self,
        b: &B,
        prompt_ids: &[u32],
        gen_tokens: u32,
        warmup_ms: u32,
        min_iters: u32,
        use_graph: bool,
    ) -> Result<ModelBenchResult, String> {
        let steps = gen_tokens.max(1);
        let mut ws = self.ws.lock().unwrap();
        let p_len = prompt_ids.len() as u32;
        let use_self_spec = self.can_bf16_self_spec && steps >= 3;
        let pad_seq = if use_self_spec { 20u32 } else { 2u32 };
        if (p_len + steps + pad_seq) as usize > ws.max_seq_len {
            if use_self_spec {
                let new_max_seq = (p_len + steps + 24) as usize;
                *ws = alloc_workspace(b, &self.cfg, new_max_seq, ws.max_prefill_n)?;
            } else {
                return Err(format!(
                    "benchmark prompt ({}) + gen_tokens ({}) exceeds max_seq_len ({})",
                    p_len, steps, ws.max_seq_len
                ));
            }
        }
        let max_gen = ws.max_seq_len as u32;
        let _ = self.run_prefill(b, &mut ws, prompt_ids, max_gen)?;
        let saved_state_bytes = read_buf_vec(b, &ws.decode_state_buf, 0, 128)?;
        let saved_tok_bytes = read_buf_vec(b, &ws.cur_tok_buf, 0, 4)?;
        let start_gen = read_u32_le(&saved_state_bytes, 1);
        let target_gen = start_gen + steps;
        if use_graph {
            if use_self_spec {
                self.ensure_spec_decode_graphs(b, &mut ws, max_gen)?;
            } else {
                self.ensure_decode_graph(b, &mut ws, max_gen)?;
            }
        }

        // Symmetrical warmup (>= warmup_ms and >= 2 iterations)
        let t_warm = Instant::now();
        let warm_goal_ms = (warmup_ms.max(150)) as f64;
        let mut warm_cnt = 0u32;
        while warm_cnt < 2 || t_warm.elapsed().as_secs_f64() * 1000.0 < warm_goal_ms {
            b.write_buf(&ws.decode_state_buf, 0, &saved_state_bytes)?;
            b.write_buf(&ws.cur_tok_buf, 0, &saved_tok_bytes)?;
            if use_self_spec {
                self.run_spec_decode_until(b, &mut ws, start_gen, target_gen, max_gen, use_graph)?;
            } else if use_graph {
                b.replay_graph_chunks(&ws.decode_graph_chunks, steps)?;
            } else {
                for _ in 0..steps {
                    self.run_eager_decode_step(b, &ws, max_gen)?;
                }
            }
            warm_cnt += 1;
            if warm_cnt >= 64 {
                break;
            }
        }

        // Timed iterations (>= min_iters and >= 150 ms)
        let min_it = min_iters.max(5);
        let mut iter_ms: Vec<f64> = Vec::with_capacity(min_it as usize);
        let t_all = Instant::now();
        while (iter_ms.len() as u32) < min_it
            || (t_all.elapsed().as_secs_f64() * 1000.0 < 150.0 && iter_ms.len() < 128)
        {
            b.write_buf(&ws.decode_state_buf, 0, &saved_state_bytes)?;
            b.write_buf(&ws.cur_tok_buf, 0, &saved_tok_bytes)?;
            let t0 = Instant::now();
            if use_self_spec {
                self.run_spec_decode_until(b, &mut ws, start_gen, target_gen, max_gen, use_graph)?;
            } else if use_graph {
                b.replay_graph_chunks(&ws.decode_graph_chunks, steps)?;
            } else {
                for _ in 0..steps {
                    self.run_eager_decode_step(b, &ws, max_gen)?;
                }
            }
            let dt_ms = t0.elapsed().as_secs_f64() * 1000.0;
            iter_ms.push(dt_ms);
        }

        let mut sorted = iter_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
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
// 7. Public Top-Level `Lsi4ModelRunner` Handle
// ============================================================================

struct NextGenRunnerAdapter {
    runner: crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner,
    info: Lsi4ModelRunnerInfo,
    use_self_spec: bool,
    matrix_core_launches: u64,
    embed_gpu_launches: u64,
}

impl NextGenRunnerAdapter {
    fn open(model_dir: &Path, max_seq_len: u32) -> Result<Self, String> {
        let ctx = crate::next_gen_runtime::vulkan_context::NextGenVulkanContext::new()?;
        let eff_max_batch_n = max_seq_len.min(128).max(1);
        let runner =
            crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner::load_with_eos_override(
                ctx,
                model_dir,
                max_seq_len,
                eff_max_batch_n,
                Some(u32::MAX),
            )?;
        let mt = runner.config.model_type.to_ascii_lowercase();
        let arch_code = if mt.contains("olmoe") {
            2u32
        } else if mt.contains("gpt_neox") || mt.contains("gptneox") {
            1u32
        } else {
            0u32
        };
        let encoded_plans = runner
            .arena
            .weights
            .values()
            .filter(|w| w.format_id != crate::next_gen_runtime::abi::FormatId::Passthrough)
            .count() as u32;
        let native_raw = runner
            .arena
            .weights
            .values()
            .filter(|w| w.format_id == crate::next_gen_runtime::abi::FormatId::Passthrough)
            .count() as u32;
        let use_self_spec = runner.resolved.supports_mode_a_speculative
            && std::env::var("LSI4_SELF_SPEC").ok().as_deref() != Some("0");
        let info = Lsi4ModelRunnerInfo {
            active_backend: LSI4_BACKEND_VULKAN as u32,
            arch_code,
            is_bitlock_checkpoint: u32::from(runner.arena.is_nextgen_quantized),
            act_dtype: LSI4_DTYPE_BF16 as u32,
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

    fn get_telemetry(&self) -> Lsi4RuntimeTelemetry {
        Lsi4RuntimeTelemetry {
            matrix_core_launches: self.matrix_core_launches,
            h64_act_quant_launches: 0,
            act_cache_hits: 0,
            embed_gpu_launches: self.embed_gpu_launches,
            hipblaslt_float_launches: 0,
            scratch_unpack_launches: 0,
            stream_sync_calls: 0,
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
        let n_layers = self.runner.config.num_hidden_layers as u64;
        if max_new_tokens == 1 {
            let t_pre = Instant::now();
            let first_tok = self.runner.prefill_prompt(prompt_ids)?;
            let prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
            self.matrix_core_launches += n_layers;
            self.embed_gpu_launches += 1;
            let _ = return_first_logits;
            return Ok(ModelGenerateResult {
                generated_tokens: vec![first_tok],
                first_step_logits: None,
                prefill_ms,
                decode_ms: 0.0,
            });
        }
        let t_total = Instant::now();
        let (toks, dec_tok_s) = if use_graph {
            self.runner
                .generate_greedy_graphed(prompt_ids, max_new_tokens, self.use_self_spec)?
        } else {
            self.runner
                .generate_greedy_eager(prompt_ids, max_new_tokens)?
        };
        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let dec_steps = toks.len().saturating_sub(1);
        let decode_ms = if dec_tok_s > 0.0 && dec_steps > 0 {
            (dec_steps as f64) * 1000.0 / dec_tok_s
        } else {
            0.0
        };
        let prefill_ms = (total_ms - decode_ms).max(0.0);
        self.matrix_core_launches += n_layers * (toks.len().max(1) as u64);
        self.embed_gpu_launches += toks.len().max(1) as u64;
        let _ = return_first_logits;
        Ok(ModelGenerateResult {
            generated_tokens: toks,
            first_step_logits: None,
            prefill_ms,
            decode_ms,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_greedy_stream_with_prefix<F>(
        &mut self,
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
        if max_new_tokens == 0 {
            return Ok(StreamGenerateResult {
                generated_tokens: Vec::new(),
                prompt_tokens: prompt_ids.len() as u32,
                completion_tokens: 0,
                prefill_ms: 0.0,
                decode_ms: 0.0,
                decode_tok_s: 0.0,
                finish_reason: FinishReason::Length,
            });
        }
        let prefix_usize = kv_prefix_len as usize;
        if prefix_usize >= prompt_ids.len() {
            return Err(format!(
                "kv_prefix_len ({}) must be strictly less than prompt_ids.len() ({})",
                kv_prefix_len,
                prompt_ids.len()
            ));
        }
        let tail_ids = &prompt_ids[prefix_usize..];
        let (toks, prefill_ms, decode_ms, finish_reason) = if use_graph {
            self.runner.generate_greedy_graphed_stream(
                tail_ids,
                kv_prefix_len,
                max_new_tokens,
                self.use_self_spec,
                eos_token_ids,
                cancel_flag,
                on_token,
            )?
        } else {
            self.runner.generate_greedy_eager_stream(
                tail_ids,
                kv_prefix_len,
                max_new_tokens,
                eos_token_ids,
                cancel_flag,
                on_token,
            )?
        };
        let n_layers = self.runner.config.num_hidden_layers as u64;
        self.matrix_core_launches += n_layers * (toks.len().max(1) as u64);
        self.embed_gpu_launches += toks.len().max(1) as u64;
        let dec_steps = toks.len().saturating_sub(1);
        let decode_tok_s = if decode_ms > 0.0 && dec_steps > 0 {
            (dec_steps as f64) * 1000.0 / decode_ms
        } else {
            0.0
        };
        Ok(StreamGenerateResult {
            completion_tokens: toks.len() as u32,
            generated_tokens: toks,
            prompt_tokens: prompt_ids.len() as u32,
            prefill_ms,
            decode_ms,
            decode_tok_s,
            finish_reason,
        })
    }

    fn kv_cache_geometry(&self) -> KvCacheGeometry {
        let num_layers = self.runner.config.num_hidden_layers;
        let num_kv_heads = self.runner.config.num_key_value_heads;
        let head_dim = self.runner.config.head_dim;
        let kv_dtype_bytes = 2u32;
        let tok_record_bytes = 2u64
            * (num_layers as u64)
            * (num_kv_heads as u64)
            * (head_dim as u64)
            * (kv_dtype_bytes as u64);
        KvCacheGeometry {
            num_layers,
            num_kv_heads,
            head_dim,
            kv_dtype: LSI4_DTYPE_BF16,
            kv_dtype_bytes,
            max_seq_len: self.runner.max_seq_len,
            tok_record_bytes,
            rope_theta_bits: self.runner.config.rope_theta_bits,
            rms_norm_eps_bits: self.runner.config.rms_norm_eps_bits,
        }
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
        let n_layers = self.runner.config.num_hidden_layers as u64;
        let t_warm = Instant::now();
        let warm_goal_ms = (warmup_ms.max(150)) as f64;
        let mut warm_cnt = 0u32;
        while warm_cnt < 2 || t_warm.elapsed().as_secs_f64() * 1000.0 < warm_goal_ms {
            if use_graph {
                let _ = self.runner.generate_greedy_graphed(
                    prompt_ids,
                    max_new,
                    self.use_self_spec,
                )?;
            } else {
                let _ = self.runner.generate_greedy_eager(prompt_ids, max_new)?;
            }
            warm_cnt += 1;
            if warm_cnt >= 64 {
                break;
            }
        }
        let min_it = min_iters.max(5);
        let mut iter_ms: Vec<f64> = Vec::with_capacity(min_it as usize);
        let t_all = Instant::now();
        while (iter_ms.len() as u32) < min_it
            || (t_all.elapsed().as_secs_f64() * 1000.0 < 150.0 && iter_ms.len() < 128)
        {
            let (toks, tok_s) = if use_graph {
                self.runner
                    .generate_greedy_graphed(prompt_ids, max_new, self.use_self_spec)?
            } else {
                self.runner.generate_greedy_eager(prompt_ids, max_new)?
            };
            let dec_n = toks.len().saturating_sub(1).max(1) as f64;
            let dt_ms = if tok_s > 0.0 {
                (dec_n * 1000.0) / tok_s
            } else {
                1e-6
            };
            iter_ms.push(dt_ms);
            self.matrix_core_launches += n_layers * (toks.len().max(1) as u64);
            self.embed_gpu_launches += toks.len().max(1) as u64;
        }
        let mut sorted = iter_ms.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));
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

enum RunnerInner {
    Vulkan(ModelRunnerCore<VulkanBackend>),
    NextGenVulkan(std::sync::Mutex<NextGenRunnerAdapter>),
    Hip(ModelRunnerCore<HipBackend>),
}

/// Public backend-agnostic full-model execution runner (`VulkanBackend` or `HipBackend`).
///
/// Used by: `crate::runtime::c_abi_exports` (`lsi4_model_runner_*`), `crate::cli`, and
/// `integrations/lsi4_hf/engine_runner.py`.
/// Calls: `Lsi4Runtime::new`, `ModelRunnerCore::{open, generate_greedy, benchmark_decode}`.
pub struct Lsi4ModelRunner {
    inner: RunnerInner,
}

impl Lsi4ModelRunner {
    /// Open a HuggingFace `.safetensors` directory (either unmodified native `.safetensors` or
    /// compressed BitLock `.safetensors` checkpoint) on `backend_pref` (`LSI4_BACKEND_VULKAN` or
    /// `LSI4_BACKEND_HIP`).
    pub fn open(
        model_dir: &Path,
        backend_pref: u32,
        max_seq_len: u32,
        vram_budget_bytes: u64,
    ) -> Result<Self, String> {
        if (backend_pref as u8 == LSI4_BACKEND_VULKAN || backend_pref == 0)
            && crate::next_gen_codec::safetensors_io::is_next_gen_quantized_checkpoint(model_dir)
        {
            let adapter = NextGenRunnerAdapter::open(model_dir, max_seq_len)?;
            return Ok(Self {
                inner: RunnerInner::NextGenVulkan(std::sync::Mutex::new(adapter)),
            });
        }
        let mut opts = Lsi4RuntimeOpts::default();
        opts.backend_pref = backend_pref as u8;
        opts.vram_max_bytes = vram_budget_bytes;
        let rt = Arc::new(Lsi4Runtime::new(Some(&opts))?);
        let active = rt.active_backend;
        if active == LSI4_BACKEND_VULKAN {
            let vk = rt
                .vulkan
                .as_ref()
                .ok_or_else(|| "VulkanBackend unavailable in Lsi4Runtime".to_string())?;
            let core = ModelRunnerCore::open(vk, Arc::clone(&rt), model_dir, max_seq_len)?;
            Ok(Self {
                inner: RunnerInner::Vulkan(core),
            })
        } else if active == LSI4_BACKEND_HIP {
            let hip = rt
                .hip
                .as_ref()
                .ok_or_else(|| "HipBackend unavailable in Lsi4Runtime".to_string())?;
            let core = ModelRunnerCore::open(hip, Arc::clone(&rt), model_dir, max_seq_len)?;
            Ok(Self {
                inner: RunnerInner::Hip(core),
            })
        } else {
            Err(format!(
                "Lsi4ModelRunner requires Vulkan ({}) or HIP ({}), got backend {}",
                LSI4_BACKEND_VULKAN, LSI4_BACKEND_HIP, active
            ))
        }
    }

    /// Return the fixed `64`-byte runner metadata record.
    pub fn info(&self) -> Lsi4ModelRunnerInfo {
        match &self.inner {
            RunnerInner::Vulkan(c) => c.info,
            RunnerInner::NextGenVulkan(a) => a.lock().unwrap().info,
            RunnerInner::Hip(c) => c.info,
        }
    }

    /// Reset all underlying runtime telemetry counters to zero.
    pub fn reset_telemetry(&self) {
        match &self.inner {
            RunnerInner::Vulkan(c) => c.rt.reset_telemetry(),
            RunnerInner::NextGenVulkan(a) => a.lock().unwrap().reset_telemetry(),
            RunnerInner::Hip(c) => c.rt.reset_telemetry(),
        }
    }

    /// Snapshot current runtime telemetry counters (`stream_sync_calls`, `scratch_unpack_launches`, etc.).
    pub fn get_telemetry(&self) -> Lsi4RuntimeTelemetry {
        match &self.inner {
            RunnerInner::Vulkan(c) => c.rt.get_telemetry(),
            RunnerInner::NextGenVulkan(a) => a.lock().unwrap().get_telemetry(),
            RunnerInner::Hip(c) => c.rt.get_telemetry(),
        }
    }

    /// Execute prompt prefill and autoregressive greedy decoding (`0` intra-layer host syncs).
    pub fn generate_greedy(
        &self,
        prompt_ids: &[u32],
        max_new_tokens: u32,
        use_graph: bool,
        return_first_logits: bool,
    ) -> Result<ModelGenerateResult, String> {
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.generate_greedy(vk, prompt_ids, max_new_tokens, use_graph, return_first_logits)
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .generate_greedy(prompt_ids, max_new_tokens, use_graph, return_first_logits),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.generate_greedy(hip, prompt_ids, max_new_tokens, use_graph, return_first_logits)
            }
        }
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
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.benchmark_decode(vk, prompt_ids, gen_tokens, warmup_ms, min_iters, use_graph)
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .benchmark_decode(prompt_ids, gen_tokens, warmup_ms, min_iters, use_graph),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.benchmark_decode(hip, prompt_ids, gen_tokens, warmup_ms, min_iters, use_graph)
            }
        }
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
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.generate_greedy_stream_with_prefix(
                    vk,
                    prompt_ids,
                    kv_prefix_len,
                    max_new_tokens,
                    eos_token_ids,
                    use_graph,
                    cancel_flag,
                    on_token,
                )
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .generate_greedy_stream_with_prefix(
                    prompt_ids,
                    kv_prefix_len,
                    max_new_tokens,
                    eos_token_ids,
                    use_graph,
                    cancel_flag,
                    on_token,
                ),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.generate_greedy_stream_with_prefix(
                    hip,
                    prompt_ids,
                    kv_prefix_len,
                    max_new_tokens,
                    eos_token_ids,
                    use_graph,
                    cancel_flag,
                    on_token,
                )
            }
        }
    }

    /// Prefill `tokens` starting at `start_kv_pos` without running decode steps, returning the
    /// greedy next token ID at the end of `tokens`.
    pub fn prefill_tokens_only(&self, tokens: &[u32], start_kv_pos: u32) -> Result<u32, String> {
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.prefill_tokens_only(vk, tokens, start_kv_pos)
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .runner
                .prefill_prompt_from_pos(tokens, start_kv_pos),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.prefill_tokens_only(hip, tokens, start_kv_pos)
            }
        }
    }

    /// Return the active KV-cache geometry and native dtype metadata.
    pub fn kv_cache_geometry(&self) -> KvCacheGeometry {
        match &self.inner {
            RunnerInner::Vulkan(c) => c.kv_cache_geometry(),
            RunnerInner::NextGenVulkan(a) => a.lock().unwrap().kv_cache_geometry(),
            RunnerInner::Hip(c) => c.kv_cache_geometry(),
        }
    }

    /// Bulk-gather KV cache range `[start_tok..end_tok)` into a canonical linear per-token buffer.
    pub fn gather_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.gather_kv_range(vk, start_tok, end_tok, dst)
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .runner
                .gather_kv_range(start_tok, end_tok, dst),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.gather_kv_range(hip, start_tok, end_tok, dst)
            }
        }
    }

    /// Bulk-scatter canonical linear per-token KV bytes back into `[start_tok..end_tok)`.
    pub fn scatter_kv_range(
        &self,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                let vk = c.rt.vulkan.as_ref().unwrap();
                c.scatter_kv_range(vk, start_tok, end_tok, src)
            }
            RunnerInner::NextGenVulkan(a) => a
                .lock()
                .unwrap()
                .runner
                .scatter_kv_range(start_tok, end_tok, src),
            RunnerInner::Hip(c) => {
                let hip = c.rt.hip.as_ref().unwrap();
                c.scatter_kv_range(hip, start_tok, end_tok, src)
            }
        }
    }

    /// Return whether self-speculative burst decode is currently enabled for this runner.
    pub fn use_self_spec(&self) -> bool {
        match &self.inner {
            RunnerInner::Vulkan(c) => {
                c.can_bf16_self_spec && c.spec_enabled.load(Ordering::Relaxed)
            }
            RunnerInner::NextGenVulkan(a) => a.lock().unwrap().use_self_spec,
            RunnerInner::Hip(c) => c.can_bf16_self_spec && c.spec_enabled.load(Ordering::Relaxed),
        }
    }

    /// Toggle self-speculative burst decode at runtime (only takes effect if the model supports it).
    pub fn set_use_self_spec(&self, enabled: bool) {
        match &self.inner {
            RunnerInner::Vulkan(c) => c.spec_enabled.store(enabled, Ordering::Relaxed),
            RunnerInner::NextGenVulkan(a) => {
                let mut guard = a.lock().unwrap();
                guard.use_self_spec = enabled && guard.runner.resolved.supports_mode_a_speculative;
            }
            RunnerInner::Hip(c) => c.spec_enabled.store(enabled, Ordering::Relaxed),
        }
    }

    /// Return the active native KV-cache dtype name (`"bf16"`, `"fp16"`, or `"fp32"`).
    pub fn active_kv_dtype_name(&self) -> &'static str {
        match self.kv_cache_geometry().kv_dtype {
            LSI4_DTYPE_BF16 => "bf16",
            LSI4_DTYPE_F16 => "fp16",
            _ => "fp32",
        }
    }
}

// ============================================================================
// 8. Unit Tests: RDNA 4 `GpuBackboneBackend` 10-Kernel Parity & Graph Replay
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn run_backbone_10kernel_parity_on<B: BackendRunnerOps>(b: &B, label: &str) {
        // 1. RMSNorm (`F32` exact check) + Fused `add2 + rmsnorm` (`BF16` 0-ULP check)
        let n_rows = 2u32;
        let d_cols = 64u32;
        let x: Vec<f32> = (0..(n_rows * d_cols))
            .map(|i| ((i as f32) * 0.13).sin() * 1.5)
            .collect();
        let w: Vec<f32> = (0..d_cols)
            .map(|i| 0.8 + ((i as f32) * 0.07).cos() * 0.25)
            .collect();
        let bx = b.upload_bytes_buf("t_rms_x", bytemuck::cast_slice(&x)).unwrap();
        let bw = b.upload_bytes_buf("t_rms_w", bytemuck::cast_slice(&w)).unwrap();
        let bo = b
            .alloc_zero_buf("t_rms_o", (n_rows * d_cols * 4) as usize)
            .unwrap();
        let mut rec = b.begin_eager().unwrap();
        b.record_rmsnorm(
            &mut rec,
            b.buf_slice(&bx),
            b.buf_slice(&bw),
            b.buf_slice(&bo),
            n_rows,
            d_cols,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            0,
            1e-5,
            d_cols,
        )
        .unwrap();
        b.submit_eager_and_wait(rec).unwrap();
        let got_bytes = read_buf_vec(b, &bo, 0, (n_rows * d_cols * 4) as usize).unwrap();
        let got = decode_host_f32_vec(&got_bytes, LSI4_DTYPE_F32, (n_rows * d_cols) as usize);
        let mut max_err = 0.0f32;
        for r in 0..n_rows as usize {
            let row = &x[r * d_cols as usize..(r + 1) * d_cols as usize];
            let mean_sq: f32 = row.iter().map(|v| v * v).sum::<f32>() / (d_cols as f32);
            let inv = 1.0f32 / (mean_sq + 1e-5f32).sqrt();
            for c in 0..d_cols as usize {
                let ref_v = row[c] * inv * w[c];
                max_err = max_err.max((got[r * d_cols as usize + c] - ref_v).abs());
            }
        }
        assert!(max_err < 1e-5, "{} rmsnorm max_err={}", label, max_err);

        // 1b. Fused `add2 + rmsnorm` (`BF16` 0-ULP bit-for-bit parity vs standalone `add2` + `rmsnorm`)
        {
            let res_bf16: Vec<u16> = x
                .iter()
                .map(|&v| f32_to_bf16_bits_rne_nan_safe(v))
                .collect();
            let del_bf16: Vec<u16> = (0..(n_rows * d_cols))
                .map(|i| f32_to_bf16_bits_rne_nan_safe(((i as f32) * 0.21 - 0.7) * 0.35))
                .collect();
            let w_bf16: Vec<u16> = w
                .iter()
                .map(|&v| f32_to_bf16_bits_rne_nan_safe(v))
                .collect();
            let b_res_ref = b
                .alloc_zero_buf("t_a2r_res_ref", res_bf16.len() * 2)
                .unwrap();
            let b_res_fus = b
                .alloc_zero_buf("t_a2r_res_fus", res_bf16.len() * 2)
                .unwrap();
            b.write_buf(&b_res_ref, 0, bytemuck::cast_slice(&res_bf16))
                .unwrap();
            b.write_buf(&b_res_fus, 0, bytemuck::cast_slice(&res_bf16))
                .unwrap();
            let b_del = b
                .upload_bytes_buf("t_a2r_del", bytemuck::cast_slice(&del_bf16))
                .unwrap();
            let b_wb = b
                .upload_bytes_buf("t_a2r_w", bytemuck::cast_slice(&w_bf16))
                .unwrap();
            let b_out_ref = b
                .alloc_zero_buf("t_a2r_out_ref", res_bf16.len() * 2)
                .unwrap();
            let b_out_fus = b
                .alloc_zero_buf("t_a2r_out_fus", res_bf16.len() * 2)
                .unwrap();
            let dt_bf16_pk4 = (LSI4_DTYPE_BF16 as u32)
                | ((LSI4_DTYPE_BF16 as u32) << 8)
                | ((LSI4_DTYPE_BF16 as u32) << 16)
                | ((LSI4_DTYPE_BF16 as u32) << 24);
            let mut rec = b.begin_eager().unwrap();
            b.record_elem_residual_and_fusion(
                &mut rec,
                b.buf_slice(&b_res_ref),
                Some(b.buf_slice(&b_del)),
                None,
                b.buf_slice(&b_res_ref),
                0,
                n_rows * d_cols,
                0,
                0,
                0,
                dt_bf16_pk4,
                0,
                0,
                0,
                1.0,
                1.0,
            )
            .unwrap();
            b.record_barrier(&mut rec);
            b.record_rmsnorm(
                &mut rec,
                b.buf_slice(&b_res_ref),
                b.buf_slice(&b_wb),
                b.buf_slice(&b_out_ref),
                n_rows,
                d_cols,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                0,
                1e-6,
                d_cols,
            )
            .unwrap();
            b.record_add2_rmsnorm(
                &mut rec,
                b.buf_slice(&b_res_fus),
                b.buf_slice(&b_del),
                b.buf_slice(&b_wb),
                b.buf_slice(&b_out_fus),
                n_rows,
                d_cols,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                LSI4_DTYPE_BF16,
                0,
                1e-6,
                d_cols,
            )
            .unwrap();
            b.submit_eager_and_wait(rec).unwrap();
            let ref_res_b = read_buf_vec(b, &b_res_ref, 0, res_bf16.len() * 2).unwrap();
            let fus_res_b = read_buf_vec(b, &b_res_fus, 0, res_bf16.len() * 2).unwrap();
            let ref_out_b = read_buf_vec(b, &b_out_ref, 0, res_bf16.len() * 2).unwrap();
            let fus_out_b = read_buf_vec(b, &b_out_fus, 0, res_bf16.len() * 2).unwrap();
            assert_eq!(fus_res_b, ref_res_b, "{} add2_rmsnorm residual 0-ULP mismatch", label);
            assert_eq!(fus_out_b, ref_out_b, "{} add2_rmsnorm output 0-ULP mismatch", label);
        }

        // 2. LayerNorm (`F32` with bias)
        let bias: Vec<f32> = (0..d_cols).map(|i| (i as f32) * 0.01 - 0.3).collect();
        let bb = b.upload_bytes_buf("t_ln_b", bytemuck::cast_slice(&bias)).unwrap();
        let mut rec = b.begin_eager().unwrap();
        b.record_layernorm(
            &mut rec,
            b.buf_slice(&bx),
            b.buf_slice(&bw),
            Some(b.buf_slice(&bb)),
            b.buf_slice(&bo),
            n_rows,
            d_cols,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            1e-5,
            d_cols,
        )
        .unwrap();
        b.submit_eager_and_wait(rec).unwrap();
        let got_ln = decode_host_f32_vec(
            &read_buf_vec(b, &bo, 0, (n_rows * d_cols * 4) as usize).unwrap(),
            LSI4_DTYPE_F32,
            (n_rows * d_cols) as usize,
        );
        let mut ln_err = 0.0f32;
        for r in 0..n_rows as usize {
            let row = &x[r * d_cols as usize..(r + 1) * d_cols as usize];
            let mean: f32 = row.iter().sum::<f32>() / (d_cols as f32);
            let var: f32 = row.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / (d_cols as f32);
            let inv = 1.0f32 / (var + 1e-5f32).sqrt();
            for c in 0..d_cols as usize {
                let ref_v = (row[c] - mean) * inv * w[c] + bias[c];
                ln_err = ln_err.max((got_ln[r * d_cols as usize + c] - ref_v).abs());
            }
        }
        assert!(ln_err < 1e-5, "{} layernorm max_err={}", label, ln_err);

        // 3. RoPE split QKV + StaticCache + Batched Causal & Decode N=1 Attention
        let n_qh = 4u32;
        let n_kvh = 2u32;
        let hd = 16u32;
        let max_seq = 16u32;
        let q_vec: Vec<f32> = (0..(2 * n_qh * hd))
            .map(|i| ((i as f32) * 0.21).sin() * 0.5)
            .collect();
        let k_vec: Vec<f32> = (0..(2 * n_kvh * hd))
            .map(|i| ((i as f32) * 0.17).cos() * 0.5)
            .collect();
        let v_vec: Vec<f32> = (0..(2 * n_kvh * hd))
            .map(|i| ((i as f32) * 0.11).sin() * 0.7)
            .collect();
        let bq = b.upload_bytes_buf("t_q", bytemuck::cast_slice(&q_vec)).unwrap();
        let bk = b.upload_bytes_buf("t_k", bytemuck::cast_slice(&k_vec)).unwrap();
        let bv = b.upload_bytes_buf("t_v", bytemuck::cast_slice(&v_vec)).unwrap();
        let bq_rot = b.alloc_zero_buf("t_qr", q_vec.len() * 4).unwrap();
        let bkc = b
            .alloc_zero_buf("t_kc", (n_kvh * max_seq * hd * 4) as usize)
            .unwrap();
        let bvc = b
            .alloc_zero_buf("t_vc", (n_kvh * max_seq * hd * 4) as usize)
            .unwrap();
        let bstate = b.alloc_zero_buf("t_st", 16).unwrap();
        let battn = b.alloc_zero_buf("t_attn", q_vec.len() * 4).unwrap();
        let mut rec = b.begin_eager().unwrap();
        b.record_rope_split_qkv_cache(
            &mut rec,
            b.buf_slice(&bq),
            b.buf_slice(&bk),
            b.buf_slice(&bv),
            b.buf_slice(&bstate),
            b.buf_slice(&bq_rot),
            b.buf_slice(&bkc),
            b.buf_slice(&bvc),
            2,
            n_qh,
            n_kvh,
            hd,
            hd,
            max_seq,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            0,
            10000.0,
            1.0,
            0,
        )
        .unwrap();
        b.record_barrier(&mut rec);
        b.record_attn_batched(
            &mut rec,
            b.buf_slice(&bq_rot),
            b.buf_slice(&bkc),
            b.buf_slice(&bvc),
            b.buf_slice(&bstate),
            b.buf_slice(&battn),
            2,
            2,
            n_qh,
            n_kvh,
            hd,
            max_seq,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            5,
            1.0 / (hd as f32).sqrt(),
            0,
        )
        .unwrap();
        b.submit_eager_and_wait(rec).unwrap();
        let attn_batched = decode_host_f32_vec(
            &read_buf_vec(b, &battn, 0, q_vec.len() * 4).unwrap(),
            LSI4_DTYPE_F32,
            q_vec.len(),
        );
        // Run decode_n1 at pos=1 on the second token's rotated Q and verify match with batched row 1!
        let q1_slice = b
            .buf_slice(&bq_rot)
            .subslice((n_qh * hd * 4) as u64, (n_qh * hd * 4) as u64);
        let bdec_out = b
            .alloc_zero_buf("t_dec_attn", (n_qh * hd * 4) as usize)
            .unwrap();
        b.write_buf(&bstate, 0, bytemuck::cast_slice(&[1u32, 0, 0, 0]))
            .unwrap();
        let mut rec = b.begin_eager().unwrap();
        b.record_attn_decode_n1_gqa(
            &mut rec,
            q1_slice,
            b.buf_slice(&bkc),
            b.buf_slice(&bvc),
            b.buf_slice(&bstate),
            b.buf_slice(&bdec_out),
            n_qh,
            n_kvh,
            hd,
            max_seq,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            0,
            1.0 / (hd as f32).sqrt(),
            0,
        )
        .unwrap();
        b.submit_eager_and_wait(rec).unwrap();
        let attn_dec = decode_host_f32_vec(
            &read_buf_vec(b, &bdec_out, 0, (n_qh * hd * 4) as usize).unwrap(),
            LSI4_DTYPE_F32,
            (n_qh * hd) as usize,
        );
        let row1 = &attn_batched[(n_qh * hd) as usize..];
        let attn_diff = attn_dec
            .iter()
            .zip(row1.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(attn_diff < 1e-5, "{} attn_dec vs batched diff={}", label, attn_diff);

        // 4. GPTNeoX interleaved RoPE + SwiGLU + GELU + Residual + MoE Top-K Router
        let qkv_neo: Vec<f32> = (0..(n_qh * 3 * hd))
            .map(|i| ((i as f32) * 0.19).sin() * 0.4)
            .collect();
        let bqkv_neo = b.upload_bytes_buf("t_qkv_neo", bytemuck::cast_slice(&qkv_neo)).unwrap();
        let bkc_neo = b.alloc_zero_buf("t_kc_neo", (n_qh * max_seq * hd * 4) as usize).unwrap();
        let bvc_neo = b.alloc_zero_buf("t_vc_neo", (n_qh * max_seq * hd * 4) as usize).unwrap();
        let bsw_out = b.alloc_zero_buf("t_sw", (d_cols * 4) as usize).unwrap();
        let bgelu_out = b.alloc_zero_buf("t_gelu", (d_cols * 4) as usize).unwrap();
        let bres_out = b.alloc_zero_buf("t_res", (d_cols * 4) as usize).unwrap();
        let r_logits: Vec<f32> = vec![0.1, 2.5, -0.3, 1.8, 0.2, 3.1, -1.0, 0.5];
        let brlog = b.upload_bytes_buf("t_rlog", bytemuck::cast_slice(&r_logits)).unwrap();
        let brids = b.alloc_zero_buf("t_rids", 16).unwrap();
        let brw = b.alloc_zero_buf("t_rw", 16).unwrap();
        let f32_pk4 = (LSI4_DTYPE_F32 as u32)
            | ((LSI4_DTYPE_F32 as u32) << 8)
            | ((LSI4_DTYPE_F32 as u32) << 16)
            | ((LSI4_DTYPE_F32 as u32) << 24);
        let mut rec = b.begin_eager().unwrap();
        b.record_rope_gptneox_qkv_cache(
            &mut rec,
            b.buf_slice(&bqkv_neo),
            b.buf_slice(&bstate),
            b.buf_slice(&bq_rot),
            b.buf_slice(&bkc_neo),
            b.buf_slice(&bvc_neo),
            1,
            n_qh,
            hd,
            hd / 4,
            max_seq,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            0,
            10000.0,
            1.0,
            0,
        )
        .unwrap();
        b.record_elem_swiglu_mul(
            &mut rec,
            b.buf_slice(&bx),
            b.buf_slice(&bw),
            None,
            b.buf_slice(&bsw_out),
            d_cols,
            d_cols,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            0,
            0,
        )
        .unwrap();
        b.record_elem_gelu(
            &mut rec,
            b.buf_slice(&bx),
            b.buf_slice(&bgelu_out),
            d_cols,
            LSI4_DTYPE_F32,
            LSI4_DTYPE_F32,
            false,
        )
        .unwrap();
        b.record_barrier(&mut rec);
        b.record_elem_residual_and_fusion(
            &mut rec,
            b.buf_slice(&bsw_out),
            Some(b.buf_slice(&bgelu_out)),
            None,
            b.buf_slice(&bres_out),
            0,
            d_cols,
            0,
            0,
            0,
            f32_pk4,
            0,
            0,
            0,
            1.0,
            1.0,
        )
        .unwrap();
        b.record_moe_router_or_argmax(
            &mut rec,
            b.buf_slice(&brlog),
            b.buf_slice(&brids),
            b.buf_slice(&brw),
            b.buf_slice(&bstate),
            0,
            1,
            8,
            2,
            LSI4_DTYPE_F32,
            1,
            0,
            0,
        )
        .unwrap();
        b.submit_eager_and_wait(rec).unwrap();
        let sw_got = decode_host_f32_vec(&read_buf_vec(b, &bsw_out, 0, (d_cols * 4) as usize).unwrap(), LSI4_DTYPE_F32, d_cols as usize);
        let gelu_got = decode_host_f32_vec(&read_buf_vec(b, &bgelu_out, 0, (d_cols * 4) as usize).unwrap(), LSI4_DTYPE_F32, d_cols as usize);
        let res_got = decode_host_f32_vec(&read_buf_vec(b, &bres_out, 0, (d_cols * 4) as usize).unwrap(), LSI4_DTYPE_F32, d_cols as usize);
        for c in 0..d_cols as usize {
            let sw_ref = (x[c] / (1.0 + (-x[c]).exp())) * w[c];
            assert!((sw_got[c] - sw_ref).abs() < 1e-5, "{} swiglu mismatch at {}", label, c);
            assert!((res_got[c] - (sw_got[c] + gelu_got[c])).abs() < 1e-5, "{} add2 mismatch at {}", label, c);
        }
        let rids_b = read_buf_vec(b, &brids, 0, 8).unwrap();
        assert_eq!(read_u32_le(&rids_b, 0), 5, "{} router top1", label);
        assert_eq!(read_u32_le(&rids_b, 1), 1, "{} router top2", label);

        // 5. Argmax Graph Capture & 4-Step Replay
        let logits: Vec<f32> = (0..128)
            .map(|i| if i == 47 { 9.5 } else { (i as f32) * 0.01 })
            .collect();
        let blog = b.upload_bytes_buf("t_log", bytemuck::cast_slice(&logits)).unwrap();
        let btok = b.alloc_zero_buf("t_tok", 16).unwrap();
        let bgen = b.alloc_zero_buf("t_gen", 64).unwrap();
        b.write_buf(&bstate, 0, bytemuck::cast_slice(&[5u32, 0, 0, 0]))
            .unwrap();
        let mut rec = b.begin_graph_capture().unwrap();
        b.record_moe_router_or_argmax(
            &mut rec,
            b.buf_slice(&blog),
            b.buf_slice(&btok),
            b.buf_slice(&bgen),
            b.buf_slice(&bstate),
            1,
            1,
            128,
            1,
            LSI4_DTYPE_F32,
            2,
            0,
            16,
        )
        .unwrap();
        let graph = b.end_graph_capture(rec).unwrap();
        b.replay_graph_steps(&graph, 4).unwrap();
        let gen_bytes = read_buf_vec(b, &bgen, 0, 16).unwrap();
        let st_bytes = read_buf_vec(b, &bstate, 0, 16).unwrap();
        for s in 0..4 {
            assert_eq!(read_u32_le(&gen_bytes, s), 47, "{} graph gen step {}", label, s);
        }
        assert_eq!(read_u32_le(&st_bytes, 0), 9, "{} graph pos advance", label);
        assert_eq!(read_u32_le(&st_bytes, 1), 4, "{} graph gen_count advance", label);
    }

    #[test]
    fn prefill_gemm_gate_and_moe_tdr_chunking_invariants() {
        // Self-speculative verify (`causal_from_state_pos == true`) must NEVER route to prefill GEMM.
        for n in [1u32, 2, 4, 5, 8, 16] {
            assert!(
                !should_use_prefill_linear_gemm(false, true, false, n),
                "speculative verify n={} must stay on StickyAccI64 int_peel",
                n
            );
            assert!(!should_use_prefill_linear_gemm(true, false, false, n));
            assert!(!should_use_prefill_linear_gemm(false, false, true, n));
        }
        // Short prompts (n <= 4) stay on GEMV; non-speculative prefill n > 4 uses [32x32] GEMM.
        for n in 1..=4 {
            assert!(!should_use_prefill_linear_gemm(false, false, false, n));
        }
        for n in [5u32, 14, 64, 128] {
            assert!(should_use_prefill_linear_gemm(false, false, false, n));
        }

        // OLMoE 16-layer MoE prefill chunks every 8 layers when 8 < p_len < 512 (< 0.1s << 2.0s TDR).
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 128, 16, true), 8);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 9, 16, true), 8);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 8, 16, true), 16);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 128, 36, false), 8);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 14, 22, false), 22);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_F32, 16, 12, false), 2);
        assert_eq!(compute_prefill_chunk_layers(LSI4_DTYPE_BF16, 512, 12, false), 2);
    }

    #[test]
    fn vulkan_runner_keeps_prefill_pre_csr_and_forces_n4_sticky_decode_while_preserving_hip() {
        use crate::runtime::plan_binder::VulkanLinearFamily;

        // `stage_rne_tag` keeps `LSI4_SIBLING_TAG_TORCH_STAGE_RNE` so `N > 4` prefill certifies
        // inline `BF16` sparse outlier patching (`pre_csr_active = true` in `gemm_bf16_fast_coop.comp`),
        // and preserves HIP `stage_rne_tag` unchanged.
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Olmoe, LSI4_DTYPE_BF16, 2048),
            LSI4_SIBLING_TAG_TORCH_STAGE_RNE
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Olmoe, LSI4_DTYPE_BF16, 1024),
            LSI4_SIBLING_TAG_TORCH_STAGE_RNE
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Llama, LSI4_DTYPE_BF16, 2048),
            LSI4_SIBLING_TAG_TORCH_STAGE_RNE | SIBLING_TAG_HIP_N1_FAST_K2048
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Llama, LSI4_DTYPE_BF16, 4096),
            LSI4_SIBLING_TAG_TORCH_STAGE_RNE | SIBLING_TAG_HIP_N1_FAST_K2048
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Llama, LSI4_DTYPE_BF16, 1024),
            0u32
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Llama, LSI4_DTYPE_F16, 4096),
            0u32
        );
        assert_eq!(
            compute_linear_stage_rne_tag(ModelArch::Llama, LSI4_DTYPE_F32, 4096),
            0u32
        );

        // Pure Vulkan forces `eff_is_strict = true` strictly on `Bf16Fast` so `plan_binder.rs:2441`
        // (`self.torch_stage_rne && !(self.eff_is_strict && n_tokens <= 4)`) emits `0` at `N <= 4`
        // decode (`StickyAccI64`) and `LSI4_MC_CALL_TORCH_STAGE_RNE` at `N > 4` prefill, while HIP
        // leaves plans untouched.
        assert!(should_force_vulkan_runner_bf16_decode_sticky(
            LSI4_BACKEND_VULKAN,
            VulkanLinearFamily::Bf16Fast
        ));
        for fam in [
            VulkanLinearFamily::Fp16Fast,
            VulkanLinearFamily::PrequantInt,
            VulkanLinearFamily::StrictBf16Fp16,
            VulkanLinearFamily::StrictFp32U128,
            VulkanLinearFamily::RawPassthrough,
        ] {
            assert!(!should_force_vulkan_runner_bf16_decode_sticky(
                LSI4_BACKEND_VULKAN,
                fam
            ));
        }
        assert!(!should_force_vulkan_runner_bf16_decode_sticky(
            LSI4_BACKEND_HIP,
            VulkanLinearFamily::Bf16Fast
        ));

        // Default self-speculative horizon selects `default_spec_k = 7` (`N_ver = 8` single
        // `N_TILE_COOP = 8` Verify tile; `LSI4_SELF_SPEC_K` `clamp(3, 15)` remains available).
        assert_eq!(select_default_bf16_self_spec_k(true), 7u32);
        assert_eq!(select_default_bf16_self_spec_k(false), 7u32);
    }

    #[test]
    fn gpu_backbone_10kernel_parity_and_graph_replay_hip_and_vulkan() {
        if let Ok(vk) = VulkanBackend::new() {
            run_backbone_10kernel_parity_on(&vk, "VulkanBackend");

            // Also verify live `apply_vulkan_runner_decode_sticky_parity` mutation on a `subfmt 21`
            // (`--disable-bf16 --accuracy-mode compact`) `Bf16Fast` `VulkanLinearPlan`.
            use crate::codec::{
                encode_bitlock_v3, AccuracyMode, DisabledDtypesMask, DtypeCode, BitLockV3EncodeSpec,
            };
            use crate::common::gpu_abi_layout::{TensorRole, DESC_FLAG_STRICT};
            let m = 64usize;
            let k = 256usize;
            let mut rng = 0x7001_u64;
            let mut w_bf16 = vec![0u16; m * k];
            for elem in &mut w_bf16 {
                rng = rng.wrapping_add(0x9E37_79B9_7F4A_7C15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                let v = z ^ (z >> 31);
                let s = ((v >> 2) & 1) as u16;
                let e = 118u16 + (((v >> 8) as u16) % 8);
                let man = ((v >> 16) as u16) & 0x7F;
                *elem = (s << 15) | (e << 7) | man;
            }
            let enc = encode_bitlock_v3(
                &BitLockV3EncodeSpec {
                    native_dtype: DtypeCode::BF16,
                    role: TensorRole::LinearWeight2D,
                    m_rows: m as u32,
                    k_cols: k as u32,
                    accuracy_mode: AccuracyMode::OutputReferred,
                    disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::BF16),
                    ..Default::default()
                },
                bytemuck::cast_slice(&w_bf16),
            )
            .unwrap();
            let mut opts = Lsi4RuntimeOpts::default();
            opts.backend_pref = LSI4_BACKEND_VULKAN;
            let rt = Lsi4Runtime::new(Some(&opts)).unwrap();
            let mut d = enc.desc;
            d.flags &= !DESC_FLAG_STRICT;
            let mut plan = rt
                .create_linear_plan(
                    &d,
                    enc.payload.as_ptr() as *const c_void,
                    enc.payload.len(),
                    None,
                    LSI4_MEM_ALL_HOST,
                    LSI4_SIBLING_TAG_TORCH_STAGE_RNE,
                )
                .unwrap();
            if let PrecompiledLinearFast::VulkanLinear(ref vkl) = plan.fast {
                assert_eq!(vkl.family, crate::runtime::plan_binder::VulkanLinearFamily::Bf16Fast);
                assert!(vkl.torch_stage_rne);
                assert!(!vkl.eff_is_strict);
            } else {
                panic!("expected VulkanLinear Bf16Fast plan");
            }
            // HIP backend code leaves `eff_is_strict == false` untouched.
            apply_vulkan_runner_decode_sticky_parity(LSI4_BACKEND_HIP, &mut plan);
            if let PrecompiledLinearFast::VulkanLinear(ref vkl) = plan.fast {
                assert!(!vkl.eff_is_strict);
                assert!(vkl.torch_stage_rne);
            }
            // Pure Vulkan flips `eff_is_strict = true` while preserving `torch_stage_rne == true`.
            apply_vulkan_runner_decode_sticky_parity(LSI4_BACKEND_VULKAN, &mut plan);
            if let PrecompiledLinearFast::VulkanLinear(ref vkl) = plan.fast {
                assert!(vkl.eff_is_strict);
                assert!(vkl.torch_stage_rne);
            }
        }
        if let Ok(hip) = HipBackend::new() {
            if hip.is_rdna4() {
                run_backbone_10kernel_parity_on(&hip, "HipBackend(RDNA4)");
            }
        }
    }

    #[test]
    fn p3_stream_finish_reason_openai_str() {
        assert_eq!(FinishReason::Stop.as_openai_str(), "stop");
        assert_eq!(FinishReason::Length.as_openai_str(), "length");
        assert_eq!(FinishReason::Abort.as_openai_str(), "abort");
    }

    fn verify_p3_stream_parity_on_dir(model_dir: &Path, label: &str, max_new: u32, check_eager: bool) {
        let prompt = vec![1u32, 15043, 29892, 920, 526, 366, 29973];
        let runner = Lsi4ModelRunner::open(model_dir, LSI4_BACKEND_VULKAN as u32, 512, 0)
            .unwrap_or_else(|e| panic!("{label} open failed: {e}"));
        let geo = runner.kv_cache_geometry();
        assert!(geo.tok_record_bytes > 0);
        assert_eq!(
            geo.tok_record_bytes,
            2u64 * geo.num_layers as u64
                * geo.num_kv_heads as u64
                * geo.head_dim as u64
                * geo.kv_dtype_bytes as u64
        );

        // 1. Exact 0/max_new flips: graphed non-streamed vs graphed streamed
        let baseline = runner
            .generate_greedy(&prompt, max_new, true, false)
            .unwrap_or_else(|e| panic!("{label} baseline generate_greedy failed: {e}"));
        let mut streamed_cb = Vec::new();
        let streamed = runner
            .generate_greedy_stream(&prompt, max_new, &[], true, None, |tok| {
                streamed_cb.push(tok);
                true
            })
            .unwrap_or_else(|e| panic!("{label} generate_greedy_stream failed: {e}"));
        assert_eq!(streamed.finish_reason, FinishReason::Length);
        let flips = baseline
            .generated_tokens
            .iter()
            .zip(streamed.generated_tokens.iter())
            .filter(|(a, b)| a != b)
            .count();
        assert_eq!(
            flips, 0,
            "{label} graphed streamed-vs-non-streamed had {flips}/{max_new} flips"
        );
        assert_eq!(streamed.generated_tokens, baseline.generated_tokens, "{label} graphed parity mismatch");
        assert_eq!(streamed_cb, baseline.generated_tokens, "{label} callback mismatch");
        assert_eq!(streamed.prompt_tokens, prompt.len() as u32);
        assert_eq!(streamed.completion_tokens, max_new);
        eprintln!(
            "[P3] {label} graphed streamed-vs-non-streamed: flips={flips}/{max_new} prefill_ms={:.2} decode_ms={:.2} tok_s={:.2}",
            streamed.prefill_ms, streamed.decode_ms, streamed.decode_tok_s
        );

        // 1b. Optional eager streamed parity
        if check_eager {
            let mut eager_cb = Vec::new();
            let eager_s = runner
                .generate_greedy_stream(&prompt, 24, &[], false, None, |tok| {
                    eager_cb.push(tok);
                    true
                })
                .unwrap_or_else(|e| panic!("{label} eager generate_greedy_stream failed: {e}"));
            assert_eq!(eager_s.finish_reason, FinishReason::Length);
            assert_eq!(eager_s.generated_tokens, &baseline.generated_tokens[..24]);
            assert_eq!(eager_cb, &baseline.generated_tokens[..24]);
            eprintln!("[P3] {label} eager streamed-vs-graphed (24 tok): flips=0/24 PASS");
        }

        // 2. Multi-EOS stop (use the 11th generated token + a sentinel ID)
        let stop_tok = baseline.generated_tokens[10];
        let mut eos_cb = Vec::new();
        let eos_res = runner
            .generate_greedy_stream(&prompt, max_new, &[u32::MAX - 7, stop_tok], true, None, |tok| {
                eos_cb.push(tok);
                true
            })
            .unwrap();
        assert_eq!(eos_res.finish_reason, FinishReason::Stop);
        assert_eq!(eos_res.generated_tokens.last().copied(), Some(stop_tok));
        assert_eq!(eos_res.generated_tokens, eos_cb);
        assert!(eos_res.completion_tokens <= 11);

        // 3. Callback abort (return false after 5 tokens)
        let mut abort_cb = Vec::new();
        let abort_res = runner
            .generate_greedy_stream(&prompt, max_new, &[], true, None, |tok| {
                abort_cb.push(tok);
                abort_cb.len() < 5
            })
            .unwrap();
        assert_eq!(abort_res.finish_reason, FinishReason::Abort);
        assert_eq!(abort_res.completion_tokens, 5);
        assert_eq!(abort_cb, &baseline.generated_tokens[..5]);

        // 4. Lock-free AtomicBool cancel flag (pre-set and mid-stream)
        let flag = AtomicBool::new(true);
        let pre_abort = runner
            .generate_greedy_stream(&prompt, max_new, &[], true, Some(&flag), |_| true)
            .unwrap();
        assert_eq!(pre_abort.finish_reason, FinishReason::Abort);
        assert_eq!(pre_abort.completion_tokens, 0);

        let mid_flag = AtomicBool::new(false);
        let mut mid_cb = Vec::new();
        let mid_abort = runner
            .generate_greedy_stream(&prompt, max_new, &[], true, Some(&mid_flag), |tok| {
                mid_cb.push(tok);
                if mid_cb.len() == 4 {
                    mid_flag.store(true, Ordering::Relaxed);
                }
                true
            })
            .unwrap();
        assert_eq!(mid_abort.finish_reason, FinishReason::Abort);
        assert_eq!(mid_abort.completion_tokens, 4);

        // 5. KV gather -> zero -> scatter -> prefix resume produces 0 flips vs fresh prefill
        let prefix_len = 4u32;
        let _ = runner.prefill_tokens_only(&prompt[..prefix_len as usize], 0).unwrap();
        let mut saved_kv = vec![0u8; (prefix_len as usize) * (geo.tok_record_bytes as usize)];
        runner.gather_kv_range(0, prefix_len, &mut saved_kv).unwrap();
        let zeros = vec![0u8; saved_kv.len()];
        runner.scatter_kv_range(0, prefix_len, &zeros).unwrap();
        runner.scatter_kv_range(0, prefix_len, &saved_kv).unwrap();
        let mut prefix_cb = Vec::new();
        let prefix_res = runner
            .generate_greedy_stream_with_prefix(
                &prompt,
                prefix_len,
                16,
                &[],
                true,
                None,
                |tok| {
                    prefix_cb.push(tok);
                    true
                },
            )
            .unwrap();
        assert_eq!(
            prefix_res.generated_tokens,
            &baseline.generated_tokens[..16],
            "{label} KV gather/scatter + prefix resume parity mismatch"
        );
        assert_eq!(prefix_cb, &baseline.generated_tokens[..16]);
        eprintln!("[P3] {label} multi-EOS + callback-abort + AtomicBool-cancel + KV prefix roundtrip PASS");
    }

    #[test]
    fn p3_stream_greedy_parity_tinyllama() {
        let tiny_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("test_models")
            .join("tinyllama_1_1b_bf16");
        assert!(tiny_dir.is_dir(), "missing {}", tiny_dir.display());
        verify_p3_stream_parity_on_dir(&tiny_dir, "tinyllama_1_1b_bf16", 192, true);
    }

    #[test]
    fn p3_stream_greedy_parity_qwen3_8b() {
        let qwen_dir = PathBuf::from("/mnt/models/Qwen--Qwen3-8B");
        assert!(qwen_dir.is_dir(), "missing {}", qwen_dir.display());
        verify_p3_stream_parity_on_dir(&qwen_dir, "qwen3_8b", 192, false);
    }
}
