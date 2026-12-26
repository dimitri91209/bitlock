// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! End-to-end synthetic `UniversalVlm` (`Conv2d`/`Conv3d` + `M-RoPE`) and `UniversalAudio`
//! (`Conv1d`, strided `conv2`, grouped `Conv1d`, depthwise `Conv1d`, `mean_pool_seq`) GPU parity
//! tests for `next_gen_runtime`.
//!
//! Compares quantized next-gen Vulkan execution against the legacy `model_runner.rs`
//! pure-integer (`0 OpTypeFloat`) unquantized Vulkan exactness reference across active dtypes
//! (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4`; `FP32` multimodal/MoE and raw 8-bit
//! `Passthrough` convs are explicitly skipped).
//!
//! All checks use exact raw-bit comparisons (`0` token flips, `0` first-logit raw-bit diff) with
//! zero floating-point sums or norms. Note: pure-integer unquantized Vulkan is used strictly for
//! exactness verification — never labeled bare `"native"` and never used for speedup ratios.

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use crate::common::gpu_abi_layout::BITLOCK_BACKEND_VULKAN;
use crate::next_gen_codec::binary_format::u16_slice_to_le_bytes;
use crate::next_gen_codec::fp8_seven_octave::quantize_fp8_safetensors_file;
use crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_safetensors_file;
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_safetensors_file;
use crate::next_gen_codec::quantize_model::{
    quantize_bf16_safetensors_file, quantize_fp16_safetensors_file, quantize_loaded_safetensors,
    QuantizeConfig,
};
use crate::next_gen_codec::safetensors_io::{
    write_aligned_safetensors, LoadedSafetensors, OutputTensor,
};
use crate::next_gen_codec::verify_lossless::verify_loaded_pair;
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::buffer_arena::NextGenModelArena;
use crate::next_gen_runtime::conv_dispatch::execute_multimodal_convs_all_dtypes;
use crate::next_gen_runtime::dispatch_matrix::MatrixDispatchScratch;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use crate::runtime::model_runner::BitLockModelRunner;
use std::sync::Arc;

const DEFAULT_PROMPT: &[u32] = &[1, 5, 9, 13];
const DEFAULT_MAX_NEW_TOKENS: u32 = 4;
const DEFAULT_MAX_SEQ_LEN: u32 = 64;

/// RAII temporary directory strictly under `/dev/shm/bitlock_ephemeral_wave5_mm3_*` so leftovers are
/// cleaned even if a test panics.
struct TempEphemeralDir(PathBuf);

impl TempEphemeralDir {
    fn create(tag: &str) -> Self {
        let path = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_wave5_mm3_{tag}_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&path);
        std::fs::create_dir_all(&path).expect("create ephemeral dir under /dev/shm");
        Self(path)
    }

    fn path(&self) -> &Path {
        &self.0
    }
}

impl Drop for TempEphemeralDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FixtureDtype {
    Bf16,
    Fp16,
    Fp8,
    Int8,
    GptqInt4,
    Nvfp4,
}

impl FixtureDtype {
    const fn tag(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp8 => "fp8",
            Self::Int8 => "int8",
            Self::GptqInt4 => "gptq_int4",
            Self::Nvfp4 => "nvfp4",
        }
    }

    const fn float_st_dtype(self) -> &'static str {
        match self {
            Self::Fp16 => "F16",
            Self::Bf16 | Self::Fp8 | Self::Int8 | Self::GptqInt4 | Self::Nvfp4 => "BF16",
        }
    }

    const fn torch_dtype_json(self) -> &'static str {
        match self {
            Self::Fp16 => "float16",
            Self::Bf16 | Self::Fp8 | Self::Int8 | Self::GptqInt4 | Self::Nvfp4 => "bfloat16",
        }
    }
}

/// Pure-integer xorshift64* PRNG (zero float arithmetic).
struct IntRng(u64);

impl IntRng {
    const fn new(seed: u64) -> Self {
        Self(0x9e37_79b9_7f4a_7c15u64 ^ seed.wrapping_mul(0xbf58_476d_1ce4_e5b9))
    }

    #[inline]
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_f491_4f6c_dd1d)
    }
}

fn u32_slice_to_le_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn gen_bf16_bits(count: usize, exp_base: u16, seed: u64) -> Vec<u16> {
    let mut rng = IntRng::new(seed);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v = rng.next_u64();
        if (v & 0xF) == 0 {
            out.push(0);
            continue;
        }
        let sign = ((v >> 63) & 1) as u16;
        let exp = exp_base.saturating_add(((v >> 8) % 4) as u16);
        let mant = ((v >> 16) & 0x7F) as u16;
        out.push((sign << 15) | (exp << 7) | mant);
    }
    out
}

fn gen_fp16_bits(count: usize, exp_base: u16, seed: u64) -> Vec<u16> {
    let mut rng = IntRng::new(seed);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v = rng.next_u64();
        if (v & 0xF) == 0 {
            out.push(0);
            continue;
        }
        let sign = ((v >> 63) & 1) as u16;
        let exp = exp_base.saturating_add(((v >> 8) % 4) as u16);
        let mant = (((v >> 16) & 0x7F) << 3) as u16;
        out.push((sign << 15) | (exp << 10) | mant);
    }
    out
}

fn make_float_tensor(
    name: &str,
    shape: Vec<usize>,
    dt: FixtureDtype,
    bf16_exp_base: u16,
    seed: u64,
) -> OutputTensor {
    let count: usize = shape.iter().product();
    let data = match dt.float_st_dtype() {
        "F16" => {
            // Shift BF16 bias (127) to FP16 bias (15): fp16_exp = bf16_exp - 112.
            let fp16_exp = bf16_exp_base.saturating_sub(112).max(1);
            u16_slice_to_le_bytes(&gen_fp16_bits(count, fp16_exp, seed))
        }
        _ => u16_slice_to_le_bytes(&gen_bf16_bits(count, bf16_exp_base, seed)),
    };
    OutputTensor {
        name: name.to_string(),
        dtype: dt.float_st_dtype().to_string(),
        shape,
        data,
    }
}

fn make_ones_norm_tensor(name: &str, len: usize, dt: FixtureDtype) -> OutputTensor {
    let data = match dt.float_st_dtype() {
        "F16" => u16_slice_to_le_bytes(&vec![0x3C00u16; len]),
        _ => u16_slice_to_le_bytes(&vec![0x3F80u16; len]),
    };
    OutputTensor {
        name: name.to_string(),
        dtype: dt.float_st_dtype().to_string(),
        shape: vec![len],
        data,
    }
}

fn make_f8_e4m3_bytes(count: usize, seed: u64) -> Vec<u8> {
    let mut rng = IntRng::new(seed);
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
        let v = rng.next_u64();
        let sign = ((v >> 63) & 1) as u8;
        // Normal E4M3 octave range 5..=8 (0% escapes -> compresses strictly < 8 bpw into Fp8E4M3SevenOctaveSplitDraft).
        let exp = (5 + ((v >> 8) % 4)) as u8;
        let mant = ((v >> 16) & 0x7) as u8;
        out.push((sign << 7) | (exp << 3) | mant);
    }
    out
}

fn make_i8_sparse_bytes(count: usize, seed: u64) -> Vec<u8> {
    const ZERO_PAIRS: [[i8; 4]; 6] = [
        [1, 1, 0, 0],
        [1, 0, 1, 0],
        [1, 0, 0, 1],
        [0, 1, 1, 0],
        [0, 1, 0, 1],
        [0, 0, 1, 1],
    ];
    let mut rng = IntRng::new(seed);
    let mut out = vec![0i8; count];
    let n_quads = count / 4;
    let sparse_cut = (n_quads * 65) / 100;
    for q in 0..n_quads {
        let mask = if q < sparse_cut {
            ZERO_PAIRS[(rng.next_u64() % 6) as usize]
        } else {
            [1, 1, 1, 1]
        };
        for lane in 0..4 {
            let v = rng.next_u64();
            let bound = if q < sparse_cut { 8 } else { 32 };
            let mag = (v % bound) as i8;
            let signed = if (v >> 63) != 0 { -mag } else { mag };
            out[q * 4 + lane] = signed * mask[lane];
        }
    }
    out.into_iter().map(|b| b as u8).collect()
}

fn push_linear_tensors(
    tensors: &mut Vec<OutputTensor>,
    prefix: &str,
    out_features: usize,
    in_features: usize,
    dt: FixtureDtype,
    bf16_exp_base: u16,
    seed: u64,
) {
    match dt {
        FixtureDtype::Bf16 | FixtureDtype::Fp16 => {
            tensors.push(make_float_tensor(
                &format!("{prefix}.weight"),
                vec![out_features, in_features],
                dt,
                bf16_exp_base,
                seed,
            ));
        }
        FixtureDtype::Fp8 => {
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight"),
                dtype: "F8_E4M3".to_string(),
                shape: vec![out_features, in_features],
                data: make_f8_e4m3_bytes(out_features * in_features, seed),
            });
            // Scalar BF16 weight_scale compatible with both fp8_seven_octave and model_runner.rs.
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight_scale"),
                dtype: "BF16".to_string(),
                shape: vec![1],
                data: (0x3D80u16).to_le_bytes().to_vec(), // 2^-4 = 0.0625
            });
        }
        FixtureDtype::Int8 => {
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight"),
                dtype: "I8".to_string(),
                shape: vec![out_features, in_features],
                data: make_i8_sparse_bytes(out_features * in_features, seed),
            });
            // Canonical INT8 per-row BF16 weight_scale (matches tinyllama_1_1b_w8a8_i8 & int8_split_draft_abi).
            const SCALE_BF16: [u16; 4] = [
                0x3B00, // 2^-9
                0x3B20, // 1.25 * 2^-9
                0x3B40, // 1.50 * 2^-9
                0x3B60, // 1.75 * 2^-9
            ];
            let mut rng = IntRng::new(seed ^ 0xA11CE);
            let scales: Vec<u16> = (0..out_features)
                .map(|_| SCALE_BF16[(rng.next_u64() & 3) as usize])
                .collect();
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight_scale"),
                dtype: "BF16".to_string(),
                shape: vec![out_features, 1],
                data: u16_slice_to_le_bytes(&scales),
            });
        }
        FixtureDtype::GptqInt4 => {
            assert_eq!(in_features % 128, 0, "GPTQ fixture requires K % 128 == 0");
            assert_eq!(out_features % 8, 0, "GPTQ fixture requires N % 8 == 0");
            let group_size = 128usize;
            let n_groups = in_features / group_size;
            let mut rng = IntRng::new(seed);
            let mut qweight = vec![0u32; (in_features / 8) * out_features];
            for k_blk in 0..(in_features / 8) {
                for n in 0..out_features {
                    let mut packed = 0u32;
                    for lane in 0..8 {
                        let v = rng.next_u64();
                        // Unsigned code in [2..=14] centered at 8 (qzeros nibble = 7).
                        let nibble = ((v % 13) + 2) as u32;
                        packed |= nibble << (lane * 4);
                    }
                    qweight[k_blk * out_features + n] = packed;
                }
            }
            let qzeros = vec![0x7777_7777u32; n_groups * (out_features / 8)];
            // Canonical GPTQ INT4 scales dtype is F16 (matches tinyllama_1_1b_gptq_int4 & gptq_int4_split_three_bit_core).
            const SCALE_FP16: [u16; 4] = [0x1C00, 0x1D00, 0x1E00, 0x1F00]; // {1,1.25,1.5,1.75} * 2^-8
            let scales: Vec<u16> = (0..(n_groups * out_features))
                .map(|_| SCALE_FP16[(rng.next_u64() & 3) as usize])
                .collect();
            let g_idx: Vec<u32> = (0..in_features).map(|k| (k / group_size) as u32).collect();
            tensors.push(OutputTensor {
                name: format!("{prefix}.qweight"),
                dtype: "I32".to_string(),
                shape: vec![in_features / 8, out_features],
                data: u32_slice_to_le_bytes(&qweight),
            });
            tensors.push(OutputTensor {
                name: format!("{prefix}.qzeros"),
                dtype: "I32".to_string(),
                shape: vec![n_groups, out_features / 8],
                data: u32_slice_to_le_bytes(&qzeros),
            });
            tensors.push(OutputTensor {
                name: format!("{prefix}.scales"),
                dtype: "F16".to_string(),
                shape: vec![n_groups, out_features],
                data: u16_slice_to_le_bytes(&scales),
            });
            tensors.push(OutputTensor {
                name: format!("{prefix}.g_idx"),
                dtype: "I32".to_string(),
                shape: vec![in_features],
                data: u32_slice_to_le_bytes(&g_idx),
            });
        }
        FixtureDtype::Nvfp4 => {
            assert_eq!(in_features % 16, 0, "NVFP4 fixture requires K % 16 == 0");
            const NZ_E2M1: [u8; 10] = [1, 2, 3, 4, 5, 9, 10, 11, 12, 13];
            const ZERO_PAIRS: [[u8; 4]; 6] = [
                [1, 1, 0, 0],
                [1, 0, 1, 0],
                [1, 0, 0, 1],
                [0, 1, 1, 0],
                [0, 1, 0, 1],
                [0, 0, 1, 1],
            ];
            let mut rng = IntRng::new(seed);
            let n_quads = (out_features * in_features) / 4;
            let sparse_cut = (n_quads * 70) / 100;
            let mut packed = Vec::with_capacity((out_features * in_features) / 2);
            let mut nibs = [0u8; 4];
            for q in 0..n_quads {
                let mask = if q < sparse_cut {
                    ZERO_PAIRS[(rng.next_u64() % 6) as usize]
                } else {
                    [1, 1, 1, 1]
                };
                for lane in 0..4 {
                    let code = NZ_E2M1[(rng.next_u64() % 10) as usize];
                    nibs[lane] = code * mask[lane];
                }
                packed.push(nibs[0] | (nibs[1] << 4));
                packed.push(nibs[2] | (nibs[3] << 4));
            }
            // Normal UE4M3 scale codes: {0.25, 0.375, 0.5, 0.75} -> {0x28, 0x2C, 0x30, 0x34}.
            const WS_CODES: [u8; 4] = [0x28, 0x2C, 0x30, 0x34];
            let weight_scale: Vec<u8> = (0..(out_features * (in_features / 16)))
                .map(|_| WS_CODES[(rng.next_u64() & 3) as usize])
                .collect();
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight"),
                dtype: "U8".to_string(),
                shape: vec![out_features, in_features / 2],
                data: packed,
            });
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight_scale"),
                dtype: "F8_E4M3".to_string(),
                shape: vec![out_features, in_features / 16],
                data: weight_scale,
            });
            tensors.push(OutputTensor {
                name: format!("{prefix}.weight_scale_2"),
                dtype: "F32".to_string(),
                shape: vec![1],
                data: (0x3D00_0000u32).to_le_bytes().to_vec(), // 2^-5 = 0.03125
            });
        }
    }
}

fn attach_quant_config_json(cfg: &mut serde_json::Value, dt: FixtureDtype) {
    let map = cfg.as_object_mut().expect("config JSON object");
    match dt {
        FixtureDtype::Fp8 => {
            map.insert(
                "compression_config".to_string(),
                serde_json::json!({
                    "quant_method": "fp8",
                    "fmt": "e4m3",
                    "activation_scheme": "dynamic",
                    "weight_block_size": [128, 128],
                }),
            );
        }
        FixtureDtype::Int8 => {
            map.insert(
                "quantization_config".to_string(),
                serde_json::json!({
                    "quant_method": "compressed-tensors",
                    "format": "int-quantized",
                    "quantization_status": "compressed",
                }),
            );
        }
        FixtureDtype::GptqInt4 => {
            map.insert(
                "quantization_config".to_string(),
                serde_json::json!({
                    "quant_method": "gptq",
                    "bits": 4,
                    "group_size": 128,
                    "desc_act": true,
                    "sym": true,
                }),
            );
        }
        FixtureDtype::Nvfp4 => {
            map.insert(
                "quantization_config".to_string(),
                serde_json::json!({
                    "quant_method": "compressed-tensors",
                    "format": "nvfp4-pack-quantized",
                    "quantization_status": "compressed",
                }),
            );
        }
        FixtureDtype::Bf16 | FixtureDtype::Fp16 => {}
    }
}

fn push_dense_decoder_tensors(
    tensors: &mut Vec<OutputTensor>,
    prefix: &str,
    vocab_size: usize,
    hidden_size: usize,
    intermediate_size: usize,
    num_heads: usize,
    num_kv_heads: usize,
    dt: FixtureDtype,
    seed_base: u64,
) {
    let head_dim = hidden_size / num_heads;
    let kv_dim = num_kv_heads * head_dim;
    tensors.push(make_float_tensor(
        &format!("{prefix}.embed_tokens.weight"),
        vec![vocab_size, hidden_size],
        dt,
        123, // ~2^-4
        seed_base + 1,
    ));
    let lp = format!("{prefix}.layers.0");
    tensors.push(make_ones_norm_tensor(
        &format!("{lp}.input_layernorm.weight"),
        hidden_size,
        dt,
    ));
    push_linear_tensors(tensors, &format!("{lp}.self_attn.q_proj"), hidden_size, hidden_size, dt, 122, seed_base + 2);
    push_linear_tensors(tensors, &format!("{lp}.self_attn.k_proj"), kv_dim, hidden_size, dt, 122, seed_base + 3);
    push_linear_tensors(tensors, &format!("{lp}.self_attn.v_proj"), kv_dim, hidden_size, dt, 120, seed_base + 4);
    push_linear_tensors(tensors, &format!("{lp}.self_attn.o_proj"), hidden_size, hidden_size, dt, 120, seed_base + 5);
    tensors.push(make_ones_norm_tensor(
        &format!("{lp}.post_attention_layernorm.weight"),
        hidden_size,
        dt,
    ));
    push_linear_tensors(tensors, &format!("{lp}.mlp.gate_proj"), intermediate_size, hidden_size, dt, 120, seed_base + 6);
    push_linear_tensors(tensors, &format!("{lp}.mlp.up_proj"), intermediate_size, hidden_size, dt, 120, seed_base + 7);
    push_linear_tensors(tensors, &format!("{lp}.mlp.down_proj"), hidden_size, intermediate_size, dt, 120, seed_base + 8);
    tensors.push(make_ones_norm_tensor(
        &format!("{prefix}.norm.weight"),
        hidden_size,
        dt,
    ));
}

fn build_synthetic_vlm_checkpoint(
    dir: &Path,
    dt: FixtureDtype,
    with_mrope: bool,
    with_conv_bias: bool,
) {
    let vocab_size = 64usize;
    let hidden_size = 128usize;
    let intermediate_size = 128usize;
    let num_heads = 4usize;
    let num_kv_heads = 4usize;
    let v_dim = 128usize;
    let v_inter = 128usize;
    let v_heads = 4usize;
    let image_size = 56usize;
    let patch_size = 14usize;
    let temporal_patch = 2usize;
    let n_patches = (image_size / patch_size) * (image_size / patch_size);

    let mut tensors = Vec::new();
    tensors.push(make_float_tensor(
        "vision_tower.embeddings.cls_token",
        vec![1, 1, v_dim],
        dt,
        123,
        1001,
    ));
    tensors.push(make_float_tensor(
        "vision_tower.embeddings.pos_embed",
        vec![1, n_patches + 1, v_dim],
        dt,
        123,
        1002,
    ));
    tensors.push(make_float_tensor(
        "vision_tower.embeddings.patch_embedding.weight",
        vec![v_dim, 3, patch_size, patch_size],
        dt,
        122,
        1003,
    ));
    if with_conv_bias {
        tensors.push(make_float_tensor(
            "vision_tower.embeddings.patch_embedding.bias",
            vec![v_dim],
            dt,
            122,
            1004,
        ));
    }
    let ve = "vision_tower.encoder.layers.0";
    tensors.push(make_ones_norm_tensor(&format!("{ve}.layernorm1.weight"), v_dim, dt));
    push_linear_tensors(&mut tensors, &format!("{ve}.self_attn.q_proj"), v_dim, v_dim, dt, 122, 1010);
    push_linear_tensors(&mut tensors, &format!("{ve}.self_attn.k_proj"), v_dim, v_dim, dt, 122, 1011);
    push_linear_tensors(&mut tensors, &format!("{ve}.self_attn.v_proj"), v_dim, v_dim, dt, 122, 1012);
    push_linear_tensors(&mut tensors, &format!("{ve}.self_attn.out_proj"), v_dim, v_dim, dt, 122, 1013);
    tensors.push(make_ones_norm_tensor(&format!("{ve}.layernorm2.weight"), v_dim, dt));
    push_linear_tensors(&mut tensors, &format!("{ve}.mlp.fc1"), v_inter, v_dim, dt, 122, 1014);
    push_linear_tensors(&mut tensors, &format!("{ve}.mlp.fc2"), v_dim, v_inter, dt, 121, 1015);
    tensors.push(make_ones_norm_tensor("vision_tower.post_layernorm.weight", v_dim, dt));
    tensors.push(make_float_tensor(
        "visual.patch_embed.proj.weight",
        vec![v_dim, 3, temporal_patch, patch_size, patch_size],
        dt,
        122,
        1016,
    ));
    push_linear_tensors(&mut tensors, "multi_modal_projector.linear_1", hidden_size, v_dim, dt, 121, 1017);
    push_linear_tensors(&mut tensors, "multi_modal_projector.linear_2", hidden_size, hidden_size, dt, 120, 1018);

    push_dense_decoder_tensors(
        &mut tensors,
        "language_model.model",
        vocab_size,
        hidden_size,
        intermediate_size,
        num_heads,
        num_kv_heads,
        dt,
        1100,
    );

    let mut text_cfg = serde_json::json!({
        "model_type": "llama",
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "max_position_embeddings": DEFAULT_MAX_SEQ_LEN,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
        "torch_dtype": dt.torch_dtype_json(),
    });
    if with_mrope {
        // head_dim = 32 -> half_dim = 16 -> 6 + 5 + 5 = 16.
        text_cfg.as_object_mut().unwrap().insert(
            "rope_parameters".to_string(),
            serde_json::json!({
                "mrope_section": [6, 5, 5],
                "mrope_interleaved": true,
            }),
        );
    }

    let mut cfg = serde_json::json!({
        "architectures": ["UniversalVlmForCausalLM"],
        "model_type": "universal_vlm",
        "vision_hidden_size": v_dim,
        "vision_intermediate_size": v_inter,
        "vision_num_heads": v_heads,
        "vision_image_size": image_size,
        "vision_patch_size": patch_size,
        "video_temporal_patch_size": temporal_patch,
        "tie_word_embeddings": false,
        "torch_dtype": dt.torch_dtype_json(),
        "text_config": text_cfg,
    });
    attach_quant_config_json(&mut cfg, dt);

    std::fs::create_dir_all(dir).expect("create vlm orig dir");
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    write_aligned_safetensors(&dir.join("model.safetensors"), &BTreeMap::new(), &tensors).unwrap();
}

fn build_synthetic_audio_checkpoint(dir: &Path, dt: FixtureDtype, with_conv_bias: bool) {
    let vocab_size = 64usize;
    let hidden_size = 128usize;
    let intermediate_size = 128usize;
    let num_heads = 4usize;
    let num_kv_heads = 4usize;
    let num_mel_bins = 80usize;
    let a_dim = 128usize;
    let a_inter = 128usize;
    let a_heads = 4usize;
    let a_groups = 2usize;

    let mut tensors = Vec::new();
    tensors.push(make_float_tensor(
        "audio_tower.conv1.weight",
        vec![a_dim, num_mel_bins, 3],
        dt,
        122,
        2001,
    ));
    if with_conv_bias {
        tensors.push(make_float_tensor("audio_tower.conv1.bias", vec![a_dim], dt, 122, 2002));
    }
    tensors.push(make_float_tensor(
        "audio_tower.conv2.weight",
        vec![a_dim, a_dim, 3],
        dt,
        122,
        2003,
    ));
    if with_conv_bias {
        tensors.push(make_float_tensor("audio_tower.conv2.bias", vec![a_dim], dt, 122, 2004));
    }
    tensors.push(make_float_tensor(
        "audio_tower.grouped_conv.weight",
        vec![a_dim, a_dim / a_groups, 3],
        dt,
        122,
        2005,
    ));
    if with_conv_bias {
        tensors.push(make_float_tensor("audio_tower.grouped_conv.bias", vec![a_dim], dt, 122, 2006));
    }
    tensors.push(make_float_tensor(
        "audio_tower.depthwise_conv.weight",
        vec![a_dim, 1, 4],
        dt,
        123,
        2007,
    ));
    tensors.push(make_float_tensor(
        "model.encoder.embed_positions.weight",
        vec![1, 32, a_dim],
        dt,
        123,
        2008,
    ));
    tensors.push(make_ones_norm_tensor("model.encoder.layernorm1.weight", a_dim, dt));
    push_linear_tensors(&mut tensors, "model.encoder.self_attn.q_proj", a_dim, a_dim, dt, 122, 2010);
    push_linear_tensors(&mut tensors, "model.encoder.self_attn.k_proj", a_dim, a_dim, dt, 122, 2011);
    push_linear_tensors(&mut tensors, "model.encoder.self_attn.v_proj", a_dim, a_dim, dt, 122, 2012);
    push_linear_tensors(&mut tensors, "model.encoder.self_attn.out_proj", a_dim, a_dim, dt, 122, 2013);
    tensors.push(make_ones_norm_tensor("model.encoder.layernorm2.weight", a_dim, dt));
    push_linear_tensors(&mut tensors, "model.encoder.fc1", a_inter, a_dim, dt, 122, 2014);
    push_linear_tensors(&mut tensors, "model.encoder.fc2", a_dim, a_inter, dt, 121, 2015);
    tensors.push(make_ones_norm_tensor("model.encoder.layer_norm.weight", a_dim, dt));
    push_linear_tensors(&mut tensors, "audio_projector", hidden_size, a_dim, dt, 120, 2016);

    push_dense_decoder_tensors(
        &mut tensors,
        "model.decoder",
        vocab_size,
        hidden_size,
        intermediate_size,
        num_heads,
        num_kv_heads,
        dt,
        2100,
    );

    let mut cfg = serde_json::json!({
        "architectures": ["UniversalAudioForCausalLM"],
        "model_type": "universal_audio",
        "num_mel_bins": num_mel_bins,
        "audio_hidden_size": a_dim,
        "audio_intermediate_size": a_inter,
        "audio_num_heads": a_heads,
        "audio_conv_groups": a_groups,
        "audio_max_positions": 32,
        "vocab_size": vocab_size,
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": 1,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "max_position_embeddings": DEFAULT_MAX_SEQ_LEN,
        "rms_norm_eps": 1e-5,
        "rope_theta": 10000.0,
        "tie_word_embeddings": true,
        "torch_dtype": dt.torch_dtype_json(),
    });
    attach_quant_config_json(&mut cfg, dt);

    std::fs::create_dir_all(dir).expect("create audio orig dir");
    std::fs::write(dir.join("config.json"), serde_json::to_string_pretty(&cfg).unwrap()).unwrap();
    write_aligned_safetensors(&dir.join("model.safetensors"), &BTreeMap::new(), &tensors).unwrap();
}

fn quantize_fixture_dir(orig_dir: &Path, quant_dir: &Path, dt: FixtureDtype) {
    std::fs::create_dir_all(quant_dir).expect("create quant dir");
    std::fs::copy(orig_dir.join("config.json"), quant_dir.join("config.json"))
        .expect("copy config.json");
    let src = orig_dir.join("model.safetensors");
    let dst = quant_dir.join("model.safetensors");
    match dt {
        FixtureDtype::Bf16 => {
            quantize_bf16_safetensors_file(&src, &dst, &QuantizeConfig::default())
                .expect("quantize bf16");
        }
        FixtureDtype::Fp16 => {
            quantize_fp16_safetensors_file(&src, &dst, &QuantizeConfig::default_fp16())
                .expect("quantize fp16");
        }
        FixtureDtype::Fp8 => {
            quantize_fp8_safetensors_file(&src, &dst, &QuantizeConfig::default())
                .expect("quantize fp8");
        }
        FixtureDtype::Int8 => {
            let loaded = LoadedSafetensors::open(&src).expect("open int8 orig");
            let (qb, _) =
                quantize_loaded_safetensors(&loaded, &QuantizeConfig::default()).expect("quant int8");
            std::fs::write(&dst, qb).expect("write int8 quant");
        }
        FixtureDtype::GptqInt4 => {
            quantize_gptq_int4_safetensors_file(&src, &dst).expect("quantize gptq int4");
        }
        FixtureDtype::Nvfp4 => {
            quantize_nvfp4_safetensors_file(&src, &dst).expect("quantize nvfp4");
        }
    }
    let orig_loaded = LoadedSafetensors::open(&src).expect("reopen orig");
    let quant_loaded = LoadedSafetensors::open(&dst).expect("reopen quant");
    let rep = verify_loaded_pair(&orig_loaded, &quant_loaded).expect("verify lossless");
    assert!(
        rep.outcome_lossless_match,
        "{}: bitlock verify failed: {:?}",
        dt.tag(),
        rep.mismatches
    );
}

fn assert_exact_parity_vs_nextgen_passthrough_single_rne(
    orig_dir: &Path,
    quant_dir: &Path,
    label: &str,
    use_graph: bool,
) {
    use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
    let ctx_ref = NextGenVulkanContext::new().expect("vk ref");
    let mut ref_runner = NextGenTransformerRunner::load_with_eos_override(
        ctx_ref,
        orig_dir,
        DEFAULT_MAX_SEQ_LEN,
        DEFAULT_MAX_SEQ_LEN.min(128),
        Some(u32::MAX),
    )
    .unwrap_or_else(|e| panic!("{label}: open next-gen pure-int Passthrough failed: {e}"));
    let (ref_toks, _, ref_logits_opt) = if use_graph {
        ref_runner.generate_greedy_graphed_with_logits(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, false, true)
    } else {
        ref_runner.generate_greedy_eager_with_logits(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, true)
    }
    .unwrap_or_else(|e| panic!("{label}: next-gen pure-int Passthrough run failed: {e}"));

    let ctx_q = NextGenVulkanContext::new().expect("vk quant");
    let mut quant_runner = NextGenTransformerRunner::load_with_eos_override(
        ctx_q,
        quant_dir,
        DEFAULT_MAX_SEQ_LEN,
        DEFAULT_MAX_SEQ_LEN.min(128),
        Some(u32::MAX),
    )
    .unwrap_or_else(|e| panic!("{label}: open next-gen quantized runner failed: {e}"));
    let (q_toks, _, q_logits_opt) = if use_graph {
        quant_runner.generate_greedy_graphed_with_logits(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, false, true)
    } else {
        quant_runner.generate_greedy_eager_with_logits(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, true)
    }
    .unwrap_or_else(|e| panic!("{label}: next-gen quantized run failed: {e}"));

    assert_eq!(q_toks, ref_toks, "{label}: token flips vs single-RNE pure-int Passthrough");
    let ref_logits = ref_logits_opt.expect("ref logits");
    let q_logits = q_logits_opt.expect("quant logits");
    assert_eq!(q_logits.len(), ref_logits.len(), "{label}: logits len mismatch");
    for (idx, (&q, &r)) in q_logits.iter().zip(ref_logits.iter()).enumerate() {
        assert_eq!(
            q.to_bits(),
            r.to_bits(),
            "{label}: first-logit raw-bit diff at vocab[{idx}]: quant=0x{:08x} ({q}) vs single_rne_pass=0x{:08x} ({r})",
            q.to_bits(),
            r.to_bits()
        );
    }
}

fn assert_exact_parity_vs_legacy_pure_int_vulkan(
    orig_dir: &Path,
    quant_dir: &Path,
    label: &str,
) {
    assert_exact_parity_vs_legacy_pure_int_vulkan_mode(orig_dir, quant_dir, label, false);
}

fn assert_exact_parity_vs_legacy_pure_int_vulkan_mode(
    orig_dir: &Path,
    quant_dir: &Path,
    label: &str,
    use_graph: bool,
) {
    let ref_runner = BitLockModelRunner::open(orig_dir, BITLOCK_BACKEND_VULKAN as u32, DEFAULT_MAX_SEQ_LEN, 0)
        .unwrap_or_else(|e| panic!("{label}: open pure-int unquantized Vulkan reference failed: {e}"));
    ref_runner.reset_telemetry();
    let ref_res = ref_runner
        .generate_greedy(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, use_graph, true)
        .unwrap_or_else(|e| panic!("{label}: pure-int unquantized Vulkan run failed: {e}"));

    let quant_runner = BitLockModelRunner::open(quant_dir, BITLOCK_BACKEND_VULKAN as u32, DEFAULT_MAX_SEQ_LEN, 0)
        .unwrap_or_else(|e| panic!("{label}: open next-gen quantized Vulkan runner failed: {e}"));
    quant_runner.reset_telemetry();
    let quant_res = quant_runner
        .generate_greedy(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, use_graph, true)
        .unwrap_or_else(|e| panic!("{label}: next-gen quantized Vulkan run failed: {e}"));
    let quant_tel = quant_runner.get_telemetry();

    assert_eq!(quant_tel.scratch_unpack_launches, 0, "{label}: scratch unpack launches != 0");
    assert_eq!(quant_tel.stream_sync_calls, 0, "{label}: stream sync calls != 0");
    let ref_logits = ref_res.first_step_logits.expect("ref first_step_logits");
    let quant_logits = quant_res.first_step_logits.expect("quant first_step_logits");
    assert_eq!(quant_logits.len(), ref_logits.len(), "{label}: logits length mismatch");
    if quant_res.generated_tokens != ref_res.generated_tokens {
        let q8: Vec<String> = quant_logits.iter().take(8).map(|v| format!("{v:.6}(0x{:08x})", v.to_bits())).collect();
        let r8: Vec<String> = ref_logits.iter().take(8).map(|v| format!("{v:.6}(0x{:08x})", v.to_bits())).collect();
        panic!(
            "{label}: token flips vs pure-int unquantized Vulkan: quant={:?} ref={:?}\n  quant_logits[..8]={q8:?}\n  ref_logits[..8]={r8:?}",
            quant_res.generated_tokens, ref_res.generated_tokens
        );
    }
    for (idx, (&q, &r)) in quant_logits.iter().zip(ref_logits.iter()).enumerate() {
        assert_eq!(
            q.to_bits(),
            r.to_bits(),
            "{label}: first-logit raw-bit diff at vocab[{idx}]: quant=0x{:08x} ({q}) vs ref=0x{:08x} ({r})",
            q.to_bits(),
            r.to_bits()
        );
    }
}

fn decode_e4m3fn_dyadic_i128(b: u8) -> (i128, i32) {
    let sign = if (b & 0x80) != 0 { -1i128 } else { 1i128 };
    let exp = (b >> 3) & 0x0F;
    let mant = b & 0x07;
    assert!(!(exp == 15 && mant == 7), "unexpected E4M3 NaN 0x{b:02X}");
    if exp == 0 {
        (sign * (mant as i128), -9)
    } else {
        (sign * ((8 | mant) as i128), (exp as i32) - 10)
    }
}

fn decode_bf16_dyadic_i128(h: u16) -> (i128, i32) {
    let sign = if (h & 0x8000) != 0 { -1i128 } else { 1i128 };
    let exp = ((h >> 7) & 0xFF) as i32;
    let mant = (h & 0x7F) as i128;
    assert!(exp != 0xFF, "unexpected BF16 non-finite 0x{h:04X}");
    if exp == 0 {
        (sign * mant, -133)
    } else {
        (sign * (0x80 | mant), exp - 134)
    }
}

fn decode_f16_dyadic_i128(h: u16) -> (i128, i32) {
    let sign = if (h & 0x8000) != 0 { -1i128 } else { 1i128 };
    let exp = ((h >> 10) & 0x1F) as i32;
    let mant = (h & 0x3FF) as i128;
    assert!(exp != 0x1F, "unexpected FP16 non-finite 0x{h:04X}");
    if exp == 0 {
        (sign * mant, -24)
    } else {
        (sign * (0x400 | mant), exp - 25)
    }
}

fn dyadic_i128_to_ieee_u16_rne(val: i128, exp2: i32, mant_bits: u32, exp_bias: i32, max_unbiased: i32) -> u16 {
    if val == 0 {
        return 0;
    }
    let sign_bit = if val < 0 { 0x8000u16 } else { 0u16 };
    let mag: u128 = val.unsigned_abs();
    let msb = 127 - mag.leading_zeros() as i32;
    let e_unbiased = msb + exp2;
    let min_sub_lsb = (1 - exp_bias) - (mant_bits as i32);
    let target_exp_lsb = (e_unbiased - (mant_bits as i32)).max(min_sub_lsb);
    let shift = target_exp_lsb - exp2;
    let mut rounded: u128 = if shift <= 0 {
        mag << ((-shift) as u32)
    } else if shift >= 128 {
        0
    } else {
        let s = shift as u32;
        let q = mag >> s;
        let rem = mag & ((1u128 << s) - 1);
        let half = 1u128 << (s - 1);
        if rem > half || (rem == half && (q & 1) == 1) { q + 1 } else { q }
    };
    if rounded == 0 {
        return sign_bit;
    }
    let r_msb = 127 - rounded.leading_zeros() as i32;
    let biased_exp = target_exp_lsb + r_msb + exp_bias;
    if r_msb < (mant_bits as i32) {
        return sign_bit | (rounded as u16);
    }
    if r_msb > (mant_bits as i32) {
        // `target_exp_lsb + r_msb + exp_bias` already includes the +1 carry-out exponent bump.
        rounded >>= 1;
    }
    if biased_exp > max_unbiased + exp_bias {
        let inf_bits = if mant_bits == 10 { 0x7C00u16 } else { 0x7F80u16 };
        return sign_bit | inf_bits;
    }
    let frac_mask = (1u128 << mant_bits) - 1;
    sign_bit | ((biased_exp as u16) << mant_bits) | ((rounded & frac_mask) as u16)
}

fn exact_row_dot_bf16_i128(
    is_fp8: bool,
    w_bytes: &[u8],
    x_bf16: &[u16],
    scale_bf16: u16,
    bias_bf16: Option<u16>,
) -> u16 {
    let base_exp: i32 = -48;
    let mut acc: i128 = 0;
    for (&wb, &xh) in w_bytes.iter().zip(x_bf16.iter()) {
        let (ws, we) = if is_fp8 {
            decode_e4m3fn_dyadic_i128(wb)
        } else {
            ((wb as i8) as i128, 0)
        };
        let (xs, xe) = decode_bf16_dyadic_i128(xh);
        if ws != 0 && xs != 0 {
            let sh = (we + xe) - base_exp;
            assert!(sh >= 0 && sh <= 80, "shift out of range: {sh}");
            acc += (ws * xs) << (sh as u32);
        }
    }
    let (sc_s, sc_e) = decode_bf16_dyadic_i128(scale_bf16);
    let mut scaled = acc * sc_s;
    let mut out_exp = base_exp + sc_e;
    if let Some(bh) = bias_bf16 {
        let (bs, be) = decode_bf16_dyadic_i128(bh);
        if bs != 0 {
            if be >= out_exp {
                scaled += bs << ((be - out_exp) as u32);
            } else {
                scaled = (scaled << ((out_exp - be) as u32)) + bs;
                out_exp = be;
            }
        }
    }
    dyadic_i128_to_ieee_u16_rne(scaled, out_exp, 7, 127, 127)
}

fn exact_row_dot_fp16_i128(w_f16: &[u16], x_f16: &[u16]) -> u16 {
    let base_exp: i32 = -50;
    let mut acc: i128 = 0;
    for (&wh, &xh) in w_f16.iter().zip(x_f16.iter()) {
        let (ws, we) = decode_f16_dyadic_i128(wh);
        let (xs, xe) = decode_f16_dyadic_i128(xh);
        if ws != 0 && xs != 0 {
            let sh = (we + xe) - base_exp;
            assert!(sh >= 0 && sh <= 80, "shift out of range: {sh}");
            acc += (ws * xs) << (sh as u32);
        }
    }
    dyadic_i128_to_ieee_u16_rne(acc, base_exp, 10, 15, 15)
}

#[test]
fn test_raw_8bit_passthrough_linear_exact() {
    let eph = TempEphemeralDir::create("raw8_linear_exact");
    let orig = eph.path().join("orig");
    std::fs::create_dir_all(&orig).unwrap();
    let (m, n, k) = (35usize, 3usize, 73usize); // odd unaligned M, N, K
    let fp8_w = make_f8_e4m3_bytes(m * k, 42);
    let fp8_scale_bf16: u16 = 0x3D80; // 2^-4
    let i8_w = make_i8_sparse_bytes(m * k, 77);
    let i8_scales: Vec<u16> = (0..m).map(|r| [0x3B00u16, 0x3B40, 0x3C00, 0x3D20][r & 3]).collect();
    let bias_bf16: Vec<u16> = (0..m).map(|r| [0x3E80u16, 0xBE00, 0x3F00, 0x0000][r & 3]).collect();
    let x_bf16: Vec<u16> = (0..n * k)
        .map(|i| [0x3F80u16, 0xBF00, 0x3E80, 0x4040, 0x3D00, 0x0000][i % 6])
        .collect();

    write_aligned_safetensors(
        &orig.join("model.safetensors"),
        &BTreeMap::new(),
        &[
            OutputTensor { name: "fp8.weight".into(), dtype: "F8_E4M3".into(), shape: vec![m, k], data: fp8_w.clone() },
            OutputTensor { name: "fp8.weight_scale".into(), dtype: "BF16".into(), shape: vec![1], data: fp8_scale_bf16.to_le_bytes().to_vec() },
            OutputTensor { name: "i8.weight".into(), dtype: "I8".into(), shape: vec![m, k], data: i8_w.clone() },
            OutputTensor { name: "i8.weight_scale".into(), dtype: "BF16".into(), shape: vec![m, 1], data: u16_slice_to_le_bytes(&i8_scales) },
        ],
    )
    .unwrap();

    let ctx = NextGenVulkanContext::new().expect("init vulkan");
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, 256, 256).expect("scratch");
    let arena = NextGenModelArena::load_checkpoint(&ctx, &orig).expect("load arena");
    let x_buf = ctx.alloc_and_upload_device(&u16_slice_to_le_bytes(&x_bf16)).expect("x");
    let bias_buf = ctx.alloc_and_upload_device(&u16_slice_to_le_bytes(&bias_bf16)).expect("bias");
    let row_stride_u32 = m.div_ceil(2);
    let y_bytes_len = n * row_stride_u32 * 4;

    for (name, is_fp8) in [("fp8.weight", true), ("i8.weight", false)] {
        let w = Arc::clone(arena.weights.get(name).expect(name));
        assert_eq!(w.format_id, FormatId::Passthrough);
        assert!(w.column_shift_buf.is_some(), "{name} missing attached weight_scale");
        let y_buf = ctx.allocator.alloc_device_buffer(y_bytes_len).expect("y");
        let mut rec = ctx.begin_recording(true).expect("rec");
        crate::next_gen_runtime::dispatch_matrix::record_linear_with_dtype(
            &ctx,
            &mut rec,
            &mut scratch,
            &w,
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&x_buf),
            Some(crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&bias_buf)),
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&y_buf),
            n as u32,
            false,
            NextGenDtype::Bf16,
            NextGenDtype::Bf16,
        )
        .expect("raw 8-bit Passthrough linear must succeed");
        let g = rec.finish().expect("finish");
        ctx.submit_and_wait(&g).expect("submit");
        let raw_out = ctx.download_from_device(&y_buf, 0, y_bytes_len).expect("download");
        for tok in 0..n {
            for r in 0..m {
                let off = (tok * row_stride_u32 * 4) + r * 2;
                let got = u16::from_le_bytes([raw_out[off], raw_out[off + 1]]);
                let sc = if is_fp8 { fp8_scale_bf16 } else { i8_scales[r] };
                let exp = exact_row_dot_bf16_i128(
                    is_fp8,
                    if is_fp8 { &fp8_w[r * k..(r + 1) * k] } else { &i8_w[r * k..(r + 1) * k] },
                    &x_bf16[tok * k..(tok + 1) * k],
                    sc,
                    Some(bias_bf16[r]),
                );
                assert_eq!(got, exp, "{name} tok={tok} row={r}: got=0x{got:04X} exp=0x{exp:04X}");
            }
        }
    }
}

#[test]
fn test_raw_8bit_passthrough_conv_succeeds() {
    let eph = TempEphemeralDir::create("raw8_conv_exact");
    let orig = eph.path().join("orig");
    std::fs::create_dir_all(&orig).unwrap();
    write_aligned_safetensors(
        &orig.join("model.safetensors"),
        &BTreeMap::new(),
        &[
            OutputTensor {
                name: "audio_tower.conv1.weight".to_string(),
                dtype: "I8".to_string(),
                shape: vec![32, 32, 4],
                data: make_i8_sparse_bytes(32 * 32 * 4, 42),
            },
            OutputTensor {
                name: "audio_tower.conv1.weight_scale".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![32, 1],
                data: u16_slice_to_le_bytes(&vec![0x3B80u16; 32]),
            },
            OutputTensor {
                name: "audio_tower.conv2.weight".to_string(),
                dtype: "F8_E4M3".to_string(),
                shape: vec![16, 16, 3],
                data: make_f8_e4m3_bytes(16 * 16 * 3, 99),
            },
            OutputTensor {
                name: "audio_tower.conv2.weight_scale".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![1],
                data: 0x3D80u16.to_le_bytes().to_vec(),
            },
        ],
    )
    .unwrap();
    let ctx = NextGenVulkanContext::new().expect("init vulkan");
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, 256, 256).expect("scratch");
    let arena = NextGenModelArena::load_checkpoint(&ctx, &orig).expect("load arena");
    let w_i8 = Arc::clone(arena.weights.get("audio_tower.conv1.weight").expect("i8 conv"));
    let w_fp8 = Arc::clone(arena.weights.get("audio_tower.conv2.weight").expect("fp8 conv"));
    assert_eq!(w_i8.format_id, FormatId::Passthrough);
    assert_eq!(w_fp8.format_id, FormatId::Passthrough);
    let (count, _elems, _hash) =
        execute_multimodal_convs_all_dtypes(&ctx, &mut scratch, &[w_i8, w_fp8], NextGenDtype::Bf16)
            .expect("raw 8-bit Passthrough conv must succeed");
    assert_eq!(count, 2);
}

#[test]
fn test_raw_passthrough_moe_3d_exact() {
    let eph = TempEphemeralDir::create("raw_moe3d_exact");
    let orig = eph.path().join("orig");
    std::fs::create_dir_all(&orig).unwrap();
    let (e_cnt, m, k, n_tok, n_assign) = (3usize, 19usize, 37usize, 2usize, 4usize);
    let fp8_w = make_f8_e4m3_bytes(e_cnt * m * k, 11);
    let fp8_scales: Vec<u16> = vec![0x3D80, 0x3E00, 0x3D00];
    let i8_w = make_i8_sparse_bytes(e_cnt * m * k, 22);
    let i8_scales: Vec<u16> = (0..e_cnt * m).map(|i| [0x3B00u16, 0x3B80, 0x3C00][i % 3]).collect();
    let f16_w: Vec<u16> = (0..e_cnt * m * k)
        .map(|i| [0x3C00u16, 0xB800, 0x3800, 0x3400, 0x0000][i % 5])
        .collect();
    let x_bf16: Vec<u16> = (0..n_tok * k)
        .map(|i| [0x3F80u16, 0xBF00, 0x3E80, 0x3D00, 0x0000][i % 5])
        .collect();
    let x_f16: Vec<u16> = (0..n_tok * k)
        .map(|i| [0x3C00u16, 0xB800, 0x3A00, 0x3400, 0x0000][i % 5])
        .collect();
    let aux_pairs: Vec<u32> = vec![0, 2, 1, 0, 0, 1, 1, 2]; // (act_tok, expert_id)

    write_aligned_safetensors(
        &orig.join("model.safetensors"),
        &BTreeMap::new(),
        &[
            OutputTensor { name: "moe_fp8.weight".into(), dtype: "F8_E4M3".into(), shape: vec![e_cnt, m, k], data: fp8_w.clone() },
            OutputTensor { name: "moe_fp8.weight_scale".into(), dtype: "BF16".into(), shape: vec![e_cnt], data: u16_slice_to_le_bytes(&fp8_scales) },
            OutputTensor { name: "moe_i8.weight".into(), dtype: "I8".into(), shape: vec![e_cnt, m, k], data: i8_w.clone() },
            OutputTensor { name: "moe_i8.weight_scale".into(), dtype: "BF16".into(), shape: vec![e_cnt, m, 1], data: u16_slice_to_le_bytes(&i8_scales) },
            OutputTensor { name: "moe_f16.weight".into(), dtype: "F16".into(), shape: vec![e_cnt, m, k], data: u16_slice_to_le_bytes(&f16_w) },
        ],
    )
    .unwrap();

    let ctx = NextGenVulkanContext::new().expect("init vulkan");
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, 256, 256).expect("scratch");
    let arena = NextGenModelArena::load_checkpoint(&ctx, &orig).expect("load arena");
    let x_bf16_buf = ctx.alloc_and_upload_device(&u16_slice_to_le_bytes(&x_bf16)).expect("x_bf16");
    let x_f16_buf = ctx.alloc_and_upload_device(&u16_slice_to_le_bytes(&x_f16)).expect("x_f16");
    let aux_bytes: Vec<u8> = aux_pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let aux_buf = ctx.alloc_and_upload_device(&aux_bytes).expect("aux");
    let row_stride_u32 = m.div_ceil(2);
    let y_bytes_len = n_assign * row_stride_u32 * 4;

    for (name, out_dt) in [
        ("moe_fp8.weight", NextGenDtype::Bf16),
        ("moe_i8.weight", NextGenDtype::Bf16),
        ("moe_f16.weight", NextGenDtype::Fp16),
    ] {
        let w = Arc::clone(arena.weights.get(name).expect(name));
        let in_buf = if name == "moe_f16.weight" { &x_f16_buf } else { &x_bf16_buf };
        let y_buf = ctx.allocator.alloc_device_buffer(y_bytes_len).expect("y");
        let mut rec = ctx.begin_recording(true).expect("rec");
        crate::next_gen_runtime::dispatch_matrix::record_moe_3d_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &w,
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(in_buf),
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&aux_buf),
            0,
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&y_buf),
            n_tok as u32,
            n_assign as u32,
            out_dt,
        )
        .expect("3D MoE Passthrough must succeed");
        let g = rec.finish().expect("finish");
        ctx.submit_and_wait(&g).expect("submit");
        let raw_out = ctx.download_from_device(&y_buf, 0, y_bytes_len).expect("download");
        for a in 0..n_assign {
            let tok = aux_pairs[a * 2] as usize;
            let ex = aux_pairs[a * 2 + 1] as usize;
            for r in 0..m {
                let off = (a * row_stride_u32 * 4) + r * 2;
                let got = u16::from_le_bytes([raw_out[off], raw_out[off + 1]]);
                let exp = match name {
                    "moe_fp8.weight" => exact_row_dot_bf16_i128(
                        true,
                        &fp8_w[(ex * m + r) * k..(ex * m + r + 1) * k],
                        &x_bf16[tok * k..(tok + 1) * k],
                        fp8_scales[ex],
                        None,
                    ),
                    "moe_i8.weight" => exact_row_dot_bf16_i128(
                        false,
                        &i8_w[(ex * m + r) * k..(ex * m + r + 1) * k],
                        &x_bf16[tok * k..(tok + 1) * k],
                        i8_scales[ex * m + r],
                        None,
                    ),
                    _ => exact_row_dot_fp16_i128(
                        &f16_w[(ex * m + r) * k..(ex * m + r + 1) * k],
                        &x_f16[tok * k..(tok + 1) * k],
                    ),
                };
                assert_eq!(got, exp, "{name} a={a} (tok={tok},ex={ex}) row={r}: got=0x{got:04X} exp=0x{exp:04X}");
            }
        }
    }
}

#[test]
fn test_vlm_e2e_parity_all_active_dtypes() {
    let dtypes = [
        FixtureDtype::Bf16,
        FixtureDtype::Fp16,
        FixtureDtype::Fp8,
        FixtureDtype::Int8,
        FixtureDtype::GptqInt4,
        FixtureDtype::Nvfp4,
    ];
    let mut failures = Vec::new();
    for dt in dtypes {
        let eph = TempEphemeralDir::create(&format!("vlm_{}", dt.tag()));
        let orig = eph.path().join("orig");
        let quant = eph.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig, dt, false, false);
        quantize_fixture_dir(&orig, &quant, dt);
        let res = std::panic::catch_unwind(|| {
            assert_exact_parity_vs_legacy_pure_int_vulkan(
                &orig,
                &quant,
                &format!("vlm_{}", dt.tag()),
            );
        });
        match res {
            Ok(()) => println!("PASS vlm_{}", dt.tag()),
            Err(e) => {
                let msg = e.downcast_ref::<String>().cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".to_string());
                println!("FAIL vlm_{}: {msg}", dt.tag());
                failures.push(format!("vlm_{}: {msg}", dt.tag()));
            }
        }
    }
    assert!(failures.is_empty(), "VLM failures:\n{}", failures.join("\n"));
}

#[test]
fn test_vlm_mrope_e2e_parity_bf16_and_fp16() {
    for dt in [FixtureDtype::Bf16, FixtureDtype::Fp16] {
        let eph = TempEphemeralDir::create(&format!("vlm_mrope_{}", dt.tag()));
        let orig = eph.path().join("orig");
        let quant = eph.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig, dt, true, false);
        quantize_fixture_dir(&orig, &quant, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan(
            &orig,
            &quant,
            &format!("vlm_mrope_{}", dt.tag()),
        );
    }
}

#[test]
fn test_vlm_and_audio_conv_bias_bf16_and_fp16() {
    // Legacy NativeRawVkConv (launchers.rs:3117-3143) double-rounds post-dot bias (`BF16(BF16(dot) + bias)`),
    // whereas next_gen_runtime fuses bias inside exact StickyAccI64 before a single final RNE cast (Core Rule 14).
    // Verify next_gen quantized conv+bias matches next_gen pure-integer Passthrough single-RNE bit-for-bit
    // across both eager and graphed decode.
    for dt in [FixtureDtype::Bf16, FixtureDtype::Fp16] {
        let eph_v = TempEphemeralDir::create(&format!("vlm_bias_{}", dt.tag()));
        let orig_v = eph_v.path().join("orig");
        let quant_v = eph_v.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig_v, dt, false, true);
        quantize_fixture_dir(&orig_v, &quant_v, dt);
        assert_exact_parity_vs_nextgen_passthrough_single_rne(
            &orig_v,
            &quant_v,
            &format!("vlm_bias_eager_{}", dt.tag()),
            false,
        );
        assert_exact_parity_vs_nextgen_passthrough_single_rne(
            &orig_v,
            &quant_v,
            &format!("vlm_bias_graph_{}", dt.tag()),
            true,
        );

        let eph_a = TempEphemeralDir::create(&format!("audio_bias_{}", dt.tag()));
        let orig_a = eph_a.path().join("orig");
        let quant_a = eph_a.path().join("quant");
        build_synthetic_audio_checkpoint(&orig_a, dt, true);
        quantize_fixture_dir(&orig_a, &quant_a, dt);
        assert_exact_parity_vs_nextgen_passthrough_single_rne(
            &orig_a,
            &quant_a,
            &format!("audio_bias_eager_{}", dt.tag()),
            false,
        );
        assert_exact_parity_vs_nextgen_passthrough_single_rne(
            &orig_a,
            &quant_a,
            &format!("audio_bias_graph_{}", dt.tag()),
            true,
        );
    }
}

#[test]
fn test_vlm_and_audio_graphed_decode_parity_bf16_and_fp16() {
    for dt in [FixtureDtype::Bf16, FixtureDtype::Fp16] {
        let eph_v = TempEphemeralDir::create(&format!("vlm_graph_{}", dt.tag()));
        let orig_v = eph_v.path().join("orig");
        let quant_v = eph_v.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig_v, dt, false, false);
        quantize_fixture_dir(&orig_v, &quant_v, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan_mode(
            &orig_v,
            &quant_v,
            &format!("vlm_graph_{}", dt.tag()),
            true,
        );

        let eph_a = TempEphemeralDir::create(&format!("audio_graph_{}", dt.tag()));
        let orig_a = eph_a.path().join("orig");
        let quant_a = eph_a.path().join("quant");
        build_synthetic_audio_checkpoint(&orig_a, dt, false);
        quantize_fixture_dir(&orig_a, &quant_a, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan_mode(
            &orig_a,
            &quant_a,
            &format!("audio_graph_{}", dt.tag()),
            true,
        );
    }
}

#[test]
fn test_vlm_mrope_e2e_parity_fp8_int8_gptq_nvfp4() {
    for dt in [
        FixtureDtype::Fp8,
        FixtureDtype::Int8,
        FixtureDtype::GptqInt4,
        FixtureDtype::Nvfp4,
    ] {
        let eph = TempEphemeralDir::create(&format!("vlm_mrope_{}", dt.tag()));
        let orig = eph.path().join("orig");
        let quant = eph.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig, dt, true, false);
        quantize_fixture_dir(&orig, &quant, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan(
            &orig,
            &quant,
            &format!("vlm_mrope_{}", dt.tag()),
        );
    }
}

#[test]
fn test_vlm_and_audio_conv_bias_fp8_int8_gptq_nvfp4() {
    for dt in [
        FixtureDtype::Fp8,
        FixtureDtype::Int8,
        FixtureDtype::GptqInt4,
        FixtureDtype::Nvfp4,
    ] {
        let eph_v = TempEphemeralDir::create(&format!("vlm_bias_{}", dt.tag()));
        let orig_v = eph_v.path().join("orig");
        let quant_v = eph_v.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig_v, dt, false, true);
        quantize_fixture_dir(&orig_v, &quant_v, dt);

        let eph_a = TempEphemeralDir::create(&format!("audio_bias_{}", dt.tag()));
        let orig_a = eph_a.path().join("orig");
        let quant_a = eph_a.path().join("quant");
        build_synthetic_audio_checkpoint(&orig_a, dt, true);
        quantize_fixture_dir(&orig_a, &quant_a, dt);

        if matches!(dt, FixtureDtype::Fp8 | FixtureDtype::Int8) {
            assert_exact_parity_vs_nextgen_passthrough_single_rne(
                &orig_v,
                &quant_v,
                &format!("vlm_bias_eager_{}", dt.tag()),
                false,
            );
            assert_exact_parity_vs_nextgen_passthrough_single_rne(
                &orig_v,
                &quant_v,
                &format!("vlm_bias_graph_{}", dt.tag()),
                true,
            );
            assert_exact_parity_vs_nextgen_passthrough_single_rne(
                &orig_a,
                &quant_a,
                &format!("audio_bias_eager_{}", dt.tag()),
                false,
            );
            assert_exact_parity_vs_nextgen_passthrough_single_rne(
                &orig_a,
                &quant_a,
                &format!("audio_bias_graph_{}", dt.tag()),
                true,
            );
        } else {
            // GPTQ INT4 / NVFP4 source checkpoints store packed `.qweight`/`.weight_packed`
            // (no raw `.weight` tensor for next_gen Passthrough), and legacy `NativeRawVkConv`
            // (`launchers.rs:3117-3143`) double-rounds post-dot conv bias (`BF16(BF16(dot) + bias)`).
            // Verify eager and graphed single-RNE quantized conv+bias runs are bit-identical
            // (bias=false parity against legacy pure-int Vulkan is covered by
            // `test_vlm_and_audio_graphed_decode_parity_fp8_int8_gptq_nvfp4`).
            use crate::next_gen_runtime::transformer_runner::NextGenTransformerRunner;
            for (tag, quant_dir) in [("vlm_bias", &quant_v), ("audio_bias", &quant_a)] {
                let ctx_e = NextGenVulkanContext::new().expect("vk eager");
                let mut eager = NextGenTransformerRunner::load_with_eos_override(
                    ctx_e,
                    quant_dir,
                    DEFAULT_MAX_SEQ_LEN,
                    DEFAULT_MAX_SEQ_LEN.min(128),
                    Some(u32::MAX),
                )
                .unwrap_or_else(|e| panic!("{tag}_{}: open eager runner failed: {e}", dt.tag()));
                let (e_toks, _, e_logits_opt) = eager
                    .generate_greedy_eager_with_logits(DEFAULT_PROMPT, DEFAULT_MAX_NEW_TOKENS, true)
                    .unwrap_or_else(|e| panic!("{tag}_{}: eager run failed: {e}", dt.tag()));

                let ctx_g = NextGenVulkanContext::new().expect("vk graph");
                let mut graphed = NextGenTransformerRunner::load_with_eos_override(
                    ctx_g,
                    quant_dir,
                    DEFAULT_MAX_SEQ_LEN,
                    DEFAULT_MAX_SEQ_LEN.min(128),
                    Some(u32::MAX),
                )
                .unwrap_or_else(|e| panic!("{tag}_{}: open graphed runner failed: {e}", dt.tag()));
                let (g_toks, _, g_logits_opt) = graphed
                    .generate_greedy_graphed_with_logits(
                        DEFAULT_PROMPT,
                        DEFAULT_MAX_NEW_TOKENS,
                        false,
                        true,
                    )
                    .unwrap_or_else(|e| panic!("{tag}_{}: graphed run failed: {e}", dt.tag()));

                assert_eq!(e_toks, g_toks, "{tag}_{}: eager vs graph token flip", dt.tag());
                let e_logits = e_logits_opt.expect("eager logits");
                let g_logits = g_logits_opt.expect("graphed logits");
                assert_eq!(e_logits.len(), g_logits.len(), "{tag}_{}: logit len mismatch", dt.tag());
                for (idx, (&el, &gl)) in e_logits.iter().zip(g_logits.iter()).enumerate() {
                    assert_eq!(
                        el.to_bits(),
                        gl.to_bits(),
                        "{tag}_{}: eager vs graph logit diff at vocab[{idx}]: 0x{:08x} vs 0x{:08x}",
                        dt.tag(),
                        el.to_bits(),
                        gl.to_bits()
                    );
                }
            }
        }
    }
}

#[test]
fn test_vlm_and_audio_graphed_decode_parity_fp8_int8_gptq_nvfp4() {
    for dt in [
        FixtureDtype::Fp8,
        FixtureDtype::Int8,
        FixtureDtype::GptqInt4,
        FixtureDtype::Nvfp4,
    ] {
        let eph_v = TempEphemeralDir::create(&format!("vlm_graph_{}", dt.tag()));
        let orig_v = eph_v.path().join("orig");
        let quant_v = eph_v.path().join("quant");
        build_synthetic_vlm_checkpoint(&orig_v, dt, false, false);
        quantize_fixture_dir(&orig_v, &quant_v, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan_mode(
            &orig_v,
            &quant_v,
            &format!("vlm_graph_{}", dt.tag()),
            true,
        );

        let eph_a = TempEphemeralDir::create(&format!("audio_graph_{}", dt.tag()));
        let orig_a = eph_a.path().join("orig");
        let quant_a = eph_a.path().join("quant");
        build_synthetic_audio_checkpoint(&orig_a, dt, false);
        quantize_fixture_dir(&orig_a, &quant_a, dt);
        assert_exact_parity_vs_legacy_pure_int_vulkan_mode(
            &orig_a,
            &quant_a,
            &format!("audio_graph_{}", dt.tag()),
            true,
        );
    }
}

#[test]
fn test_audio_e2e_parity_all_active_dtypes() {
    let dtypes = [
        FixtureDtype::Bf16,
        FixtureDtype::Fp16,
        FixtureDtype::Fp8,
        FixtureDtype::Int8,
        FixtureDtype::GptqInt4,
        FixtureDtype::Nvfp4,
    ];
    let mut failures = Vec::new();
    for dt in dtypes {
        let eph = TempEphemeralDir::create(&format!("audio_{}", dt.tag()));
        let orig = eph.path().join("orig");
        let quant = eph.path().join("quant");
        build_synthetic_audio_checkpoint(&orig, dt, false);
        quantize_fixture_dir(&orig, &quant, dt);
        let ctx_diag = NextGenVulkanContext::new().expect("diag vk");
        let arena_diag = NextGenModelArena::load_checkpoint(&ctx_diag, &quant).expect("diag arena");
        if let Some(dw) = arena_diag.weights.get("audio_tower.depthwise_conv.weight") {
            println!(
                "DIAG audio_{}: depthwise_conv fmt={:?} orig_dtype={} orig_shape={:?}",
                dt.tag(), dw.format_id, dw.orig_dtype, dw.orig_shape
            );
        }
        if let Some(ep) = arena_diag.weights.get("model.encoder.embed_positions.weight") {
            println!(
                "DIAG audio_{}: embed_positions fmt={:?} orig_dtype={} orig_shape={:?}",
                dt.tag(), ep.format_id, ep.orig_dtype, ep.orig_shape
            );
        }
        drop(arena_diag);
        drop(ctx_diag);
        let res = std::panic::catch_unwind(|| {
            assert_exact_parity_vs_legacy_pure_int_vulkan(
                &orig,
                &quant,
                &format!("audio_{}", dt.tag()),
            );
        });
        match res {
            Ok(()) => println!("PASS audio_{}", dt.tag()),
            Err(e) => {
                let msg = e.downcast_ref::<String>().cloned()
                    .or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_else(|| "panic".to_string());
                println!("FAIL audio_{}: {msg}", dt.tag());
                failures.push(format!("audio_{}: {msg}", dt.tag()));
            }
        }
    }
    assert!(failures.is_empty(), "Audio failures:\n{}", failures.join("\n"));
}

#[test]
fn test_native_3d_moe_int8_and_fp8_quantize_verify_and_gpu_exact() {
    let eph = TempEphemeralDir::create("native3d_moe_i8_fp8");
    let (e_cnt, m, k, n_tok, n_assign) = (2usize, 32usize, 128usize, 2usize, 4usize);
    let i8_w = make_i8_sparse_bytes(e_cnt * m * k, 313);
    let i8_scales: Vec<u16> = (0..e_cnt * m).map(|i| [0x3B00u16, 0x3B80, 0x3C00][i % 3]).collect();
    let fp8_w = make_f8_e4m3_bytes(e_cnt * m * k, 617);
    let fp8_scales: Vec<u16> = vec![0x3D80, 0x3E00];
    let x_bf16: Vec<u16> = (0..n_tok * k)
        .map(|i| [0x3F80u16, 0xBF00, 0x3E80, 0x3D00, 0x0000][i % 5])
        .collect();
    let aux_pairs: Vec<u32> = vec![0, 1, 1, 0, 0, 0, 1, 1];
    let aux_bytes: Vec<u8> = aux_pairs.iter().flat_map(|v| v.to_le_bytes()).collect();
    let row_stride_u32 = m.div_ceil(2);
    let y_bytes_len = n_assign * row_stride_u32 * 4;

    let ctx = NextGenVulkanContext::new().expect("init vulkan");
    let mut scratch = MatrixDispatchScratch::allocate(&ctx, 16, 256, 256).expect("scratch");
    let x_buf = ctx.alloc_and_upload_device(&u16_slice_to_le_bytes(&x_bf16)).expect("x");
    let aux_buf = ctx.alloc_and_upload_device(&aux_bytes).expect("aux");

    for is_fp8 in [false, true] {
        let tag = if is_fp8 { "fp8" } else { "int8" };
        let orig = eph.path().join(format!("{tag}_orig"));
        let quant = eph.path().join(format!("{tag}_quant"));
        std::fs::create_dir_all(&orig).unwrap();
        std::fs::create_dir_all(&quant).unwrap();
        let src = orig.join("model.safetensors");
        let dst = quant.join("model.safetensors");
        let tensor_name = "model.layers.0.mlp.experts.down_proj";
        if is_fp8 {
            write_aligned_safetensors(
                &src,
                &BTreeMap::new(),
                &[
                    OutputTensor {
                        name: tensor_name.to_string(),
                        dtype: "F8_E4M3".to_string(),
                        shape: vec![e_cnt, m, k],
                        data: fp8_w.clone(),
                    },
                    OutputTensor {
                        name: format!("{tensor_name}.weight_scale"),
                        dtype: "BF16".to_string(),
                        shape: vec![e_cnt],
                        data: u16_slice_to_le_bytes(&fp8_scales),
                    },
                ],
            )
            .unwrap();
            quantize_fp8_safetensors_file(&src, &dst, &QuantizeConfig::default())
                .expect("quantize native 3D fp8 moe");
        } else {
            write_aligned_safetensors(
                &src,
                &BTreeMap::new(),
                &[
                    OutputTensor {
                        name: tensor_name.to_string(),
                        dtype: "I8".to_string(),
                        shape: vec![e_cnt, m, k],
                        data: i8_w.clone(),
                    },
                    OutputTensor {
                        name: format!("{tensor_name}.weight_scale"),
                        dtype: "BF16".to_string(),
                        shape: vec![e_cnt, m, 1],
                        data: u16_slice_to_le_bytes(&i8_scales),
                    },
                ],
            )
            .unwrap();
            let loaded = LoadedSafetensors::open(&src).expect("open native 3D i8 orig");
            let (qb, _) = quantize_loaded_safetensors(&loaded, &QuantizeConfig::default())
                .expect("quantize native 3D i8 moe");
            std::fs::write(&dst, qb).expect("write native 3D i8 quant");
        }

        let report = crate::next_gen_codec::verify_lossless::verify_quantized_safetensors(&src, &dst)
            .expect("verify native 3D moe");
        assert!(
            report.outcome_lossless_match && report.mismatches.is_empty(),
            "{tag} native 3D MoE verify failed: {:?}",
            report.mismatches
        );

        let arena = NextGenModelArena::load_checkpoint(&ctx, &quant).expect("load arena");
        let w = Arc::clone(arena.weights.get(tensor_name).expect(tensor_name));
        let expected_fmt = if is_fp8 {
            FormatId::Fp8E4M3SevenOctaveSplitDraft
        } else {
            FormatId::Int8Centered7BitSwarTile
        };
        assert_eq!(w.format_id, expected_fmt, "{tag} native 3D MoE fell back to {:?}", w.format_id);

        let y_buf = ctx.allocator.alloc_device_buffer(y_bytes_len).expect("y");
        let mut rec = ctx.begin_recording(true).expect("rec");
        crate::next_gen_runtime::dispatch_matrix::record_moe_3d_bf16(
            &ctx,
            &mut rec,
            &mut scratch,
            &w,
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&x_buf),
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&aux_buf),
            0,
            crate::next_gen_runtime::vulkan_context::BufferBinding::whole(&y_buf),
            n_tok as u32,
            n_assign as u32,
            NextGenDtype::Bf16,
        )
        .expect("native 3D MoE dispatch");
        let g = rec.finish().expect("finish");
        ctx.submit_and_wait(&g).expect("submit");
        let raw_out = ctx.download_from_device(&y_buf, 0, y_bytes_len).expect("download");
        for a in 0..n_assign {
            let tok = aux_pairs[a * 2] as usize;
            let ex = aux_pairs[a * 2 + 1] as usize;
            for r in 0..m {
                let off = (a * row_stride_u32 * 4) + r * 2;
                let got = u16::from_le_bytes([raw_out[off], raw_out[off + 1]]);
                let exp = if is_fp8 {
                    exact_row_dot_bf16_i128(
                        true,
                        &fp8_w[(ex * m + r) * k..(ex * m + r + 1) * k],
                        &x_bf16[tok * k..(tok + 1) * k],
                        fp8_scales[ex],
                        None,
                    )
                } else {
                    exact_row_dot_bf16_i128(
                        false,
                        &i8_w[(ex * m + r) * k..(ex * m + r + 1) * k],
                        &x_bf16[tok * k..(tok + 1) * k],
                        i8_scales[ex * m + r],
                        None,
                    )
                };
                assert_eq!(
                    got, exp,
                    "{tag} native 3D MoE mismatch a={a} (tok={tok},ex={ex}) row={r}: got=0x{got:04X} exp=0x{exp:04X}"
                );
            }
        }
    }
}
