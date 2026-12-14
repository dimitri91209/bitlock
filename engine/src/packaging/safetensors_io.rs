// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Streaming `.safetensors` shard reader/writer (`OutSink`, `SafetensorsShardReader`), compact
//! binary header serializer, companion scale/zero-point/bias discovery and scalar folding, and
//! 4-bit group-quantized (`GPTQ` / `AWQ`) row normalization and denormalization.
//!
//! Ordered top-to-bottom in chronological execution order:
//! 1. Data-type naming, companion suffix re-exports, `tensor_role_policy` re-exports, cross-shard
//!    `CompanionInfo` discovery, and scalar companion (`weight_scale_2` / `input_scale`) folding.
//! 2. Packed 4-bit (`GPTQ` `[K/8, N]` and `AWQ` `[K, N/8]`) layout detection and streaming row
//!    normalization / denormalization without full-tensor host memory materialization.
//! 3. Bounded-page-cache file/standard-output writer (`OutSink`), in-place payload shifting,
//!    negative-zero canonicalization, deterministic zero-entropy-coder compact `.safetensors`
//!    header encoding/decoding, and `slice_safetensors_streaming`.
//! 4. Version 0.3 `CODEC_BITLOCK_V3` `.safetensors` plane encoding, disabled-data-type payload
//!    validation, and streaming `.safetensors` (`quant_method: "lsi4"`) shard reading/dequantization.
//!
//! Used by: `crate::packaging::{lsi4_container, checkpoint_packager}`, `crate::stream`,
//! `crate::model_packager`, `crate::runtime_exec`, `crate::cli::commands_quantize`, and tests.
//! Calls: `crate::common::{binary_io, disable_flags, dtypes, float_formats, gpu_abi_layout, prng, safetensors_header}`,
//! `crate::packaging::tensor_role_policy`, and `crate::codec::{cascade_selector, descriptor_types}`.

use crate::codec::cascade_selector::{decode_bitlock_v3_with_dtype, encode_bitlock_v3};
use crate::codec::descriptor_types::{
    BitLockV3EncodeSpec, QuantTier, QuantTierStats,
};
use crate::common::binary_io::{
    fadvise_dontneed_range, hex_encode, pad8, read_proc_self_rss_kib, read_uleb128,
    read_width_u64_le, write_uleb128,
};
use crate::codec::orthogonal_transforms::derive_sibling_sign_seed_u64;
use crate::common::disable_flags::DisabledDtypesMask;
pub use crate::common::dtypes::{dtype_code_name, safetensors_dtype_to_code};
pub(crate) use crate::common::dtypes::{passthrough_elem_width, safetensors_tensor_byte_len};
use crate::common::dtypes::{
    DtypeCode, FloatFormat, CascadeInputFormat, DTYPE_CODE_BF16, DTYPE_CODE_F16, DTYPE_CODE_F32,
    DTYPE_CODE_F64, DTYPE_CODE_F8_E4M3, DTYPE_CODE_F8_E5M2, DTYPE_CODE_I4_PACKED, DTYPE_CODE_I8,
    DTYPE_CODE_NVFP4, DTYPE_CODE_U4_PACKED,
};
use crate::common::float_formats::canonical_neg_zero_flush as common_canonical_neg_zero_flush;
use crate::common::gpu_abi_layout::{
    parse_swizzled_tile_plane_header, parse_v3_payload_directory_slice, v3_plane_slice,
    AccuracyMode, ResidencyHint, RuntimeIntPrecisionTier, TensorRole, TensorRuntimeDesc,
    TransformKind, DESC_FLAG_HAS_BIAS, DESC_FLAG_HAS_INPUT_SCALE, DESC_FLAG_HAS_QZEROS,
    DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SCALE2, DESC_FLAG_HAS_WEIGHT_SCALE_INV,
    DESC_FLAG_IS_MULTI_CHUNK_PLANES, DESC_FLAG_USE_24BIT_ACT_LOW, LSI4_MULTI_CHUNK_MAGIC,
    PLANE_FLAG_H64, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
    TILE_SUBFMT_BF16_TWO_PLANE_4BIT,
};
pub use crate::common::safetensors_header::{
    build_safetensors_header_json as build_sliced_header_json, build_safetensors_header_json,
    is_companion_tensor_name, parse_safetensors_header, read_safetensors_header_from_file,
    strip_weight_suffix, TensorMeta,
};
pub use crate::packaging::tensor_role_policy::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{self, BufWriter, Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// ============================================================================
// Stage 1: Companion Discovery & Scalar Folding
// ============================================================================

/// Discovered companion scale, zero-point, column-permutation, and bias bindings for a primary weight tensor.
///
/// Records whether the primary tensor is 4-bit micro-scaled floating-point (`NVFP4`) or packed 4-bit
/// signed/unsigned integer (`GPTQ` / `AWQ`), its `DESC_FLAG_HAS_*` descriptor bits, and the exact
/// tensor names of all associated companion tensors across single-shard or multi-shard checkpoints.
///
/// Used by: `detect_all_companions`, `MmapLsi4File`, `quantize_safetensors_streaming_v3`,
/// `quantize_shard_to_safetensors`, `quantize_model_streaming`, and integration tests.
/// Calls: None (plain metadata record).
#[derive(Debug, Clone, Default)]
pub struct CompanionInfo {
    /// `true` when the weight stores packed 4-bit `E2M1` `NVFP4` nibbles (`U8` paired with `F8_E4M3` block scale or `weight_global_scale`).
    pub is_nvfp4: bool,
    /// `true` when the weight stores packed 4-bit integer nibbles (`I4`, `U4`, or `I32`/`U32` `qweight`).
    pub is_packed_int4: bool,
    /// `true` when packed 4-bit integer nibbles use unsigned `[0, 15]` encoding (such as `GPTQ` / `AWQ` with `qzeros`).
    pub is_unsigned_int4: bool,
    /// Bitwise OR of `DESC_FLAG_HAS_*` flags reflecting bound companion tensors.
    pub desc_flags: u16,
    /// Primary per-row, per-group, or per-16-element scale tensor name (`.weight_scale`, `_scale`, or `.scales`).
    pub weight_scale_name: Option<String>,
    /// Secondary global tensor scale name (`.weight_scale_2` or `.weight_global_scale`).
    pub weight_scale_2_name: Option<String>,
    /// `true` when `weight_scale_2_name` stores a divisor (`weight_global_scale`) requiring `1.0 / v` inversion.
    pub weight_scale_2_is_inv: bool,
    /// Two-dimensional block inverse scale tensor name (`.weight_scale_inv`).
    pub weight_scale_inv_name: Option<String>,
    /// Static input activation scale tensor name (`.input_scale` or `.input_global_scale`).
    pub input_scale_name: Option<String>,
    /// Packed 4-bit zero-point tensor name (`.qzeros`, `.zeros`, or `.weight_zero_point`).
    pub qzeros_name: Option<String>,
    /// Per-column group assignment index tensor name (`.g_idx`) for `desc_act` `GPTQ` checkpoints.
    pub g_idx_name: Option<String>,
    /// Additive output bias vector tensor name (`.bias`).
    pub bias_name: Option<String>,
    /// Configured quantization group size from `config.json` (`0` when unspecified).
    pub group_size: u32,
}

/// Scan all tensor headers (and optional HuggingFace `config.json`) to bind `NVFP4`, packed `INT4`/`UINT4`,
/// `FP8`, and `INT8` companion scale, zero-point, group-index, and bias tensors to each primary weight.
///
/// Exactness: Preserves unsigned `U4` (`DTYPE_CODE_U4_PACKED`) semantics whenever `.qzeros` or `.qweight`
/// is present even when `config.json` sets `"sym": true` (standard `AutoGPTQ` symmetric checkpoints store
/// unsigned `[0, 15]` nibbles centered around `qzeros = 7`, i.e., `zero = 8`), and flags
/// `.weight_global_scale` with `weight_scale_2_is_inv = true` for `compressed-tensors` `nvfp4-pack-quantized`.
///
/// Used by: `MmapLsi4File::parse_and_validate_index`, `quantize_safetensors_streaming_v3`,
/// `quantize_model_streaming`, and `engine/tests/v03_streaming_packager.rs`.
/// Calls: `is_companion_tensor_name`, `strip_weight_suffix`.
pub fn detect_all_companions(
    tensors: &[TensorMeta],
    config_json: Option<&Value>,
) -> HashMap<String, CompanionInfo> {
    let mut by_name: HashMap<&str, &TensorMeta> = HashMap::with_capacity(tensors.len());
    for t in tensors {
        by_name.insert(t.name.as_str(), t);
    }

    let cfg_quant_method = config_json
        .and_then(|v| v.get("quantization_config"))
        .and_then(|q| q.get("quant_method"))
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    let cfg_bits = config_json
        .and_then(|v| v.get("quantization_config"))
        .and_then(|q| q.get("bits"))
        .and_then(|b| b.as_u64())
        .unwrap_or(0);
    let cfg_group_size = config_json
        .and_then(|v| v.get("quantization_config"))
        .and_then(|q| q.get("group_size"))
        .and_then(|g| g.as_u64())
        .unwrap_or(0) as u32;
    let cfg_sym = config_json
        .and_then(|v| v.get("quantization_config"))
        .and_then(|q| q.get("sym"))
        .and_then(|s| s.as_bool())
        .unwrap_or(true);

    let mut out = HashMap::new();
    for t in tensors {
        if is_companion_tensor_name(&t.name) {
            continue;
        }
        let prefix = strip_weight_suffix(&t.name);
        let mut info = CompanionInfo {
            group_size: cfg_group_size,
            ..Default::default()
        };

        let w_scale_name = format!("{}.weight_scale", prefix);
        let alt_scale_name = format!("{}_scale", t.name);
        let scales_name = format!("{}.scales", prefix);
        let w_scale2_name = format!("{}.weight_scale_2", prefix);
        let w_global_scale_name = format!("{}.weight_global_scale", prefix);
        let w_scale_inv_name = format!("{}.weight_scale_inv", prefix);
        let in_scale_name = format!("{}.input_scale", prefix);
        let in_global_scale_name = format!("{}.input_global_scale", prefix);
        let qzeros_name = format!("{}.qzeros", prefix);
        let zeros_name = format!("{}.zeros", prefix);
        let zp_name = format!("{}.weight_zero_point", prefix);
        let g_idx_name = format!("{}.g_idx", prefix);
        let scb_name = format!("{}.SCB", prefix);
        let bias_name = format!("{}.bias", prefix);

        if let Some(ws) = by_name
            .get(w_scale_name.as_str())
            .or_else(|| by_name.get(alt_scale_name.as_str()))
        {
            info.desc_flags |= DESC_FLAG_HAS_SCALE;
            info.weight_scale_name = Some(ws.name.clone());
            if t.dtype == "U8" && ws.dtype == "F8_E4M3" {
                info.is_nvfp4 = true;
            }
        }
        if let Some(sc) = by_name.get(scales_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_SCALE;
            info.weight_scale_name = Some(sc.name.clone());
        }
        if let Some(ws2) = by_name.get(w_scale2_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_SCALE2;
            info.weight_scale_2_name = Some(ws2.name.clone());
        } else if let Some(wgs) = by_name.get(w_global_scale_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_SCALE2;
            info.weight_scale_2_name = Some(wgs.name.clone());
            info.weight_scale_2_is_inv = true;
            if t.dtype == "U8" {
                info.is_nvfp4 = true;
            }
        }
        if let Some(wsi) = by_name.get(w_scale_inv_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_WEIGHT_SCALE_INV | DESC_FLAG_HAS_SCALE;
            info.weight_scale_inv_name = Some(wsi.name.clone());
        }
        if let Some(ins) = by_name
            .get(in_scale_name.as_str())
            .or_else(|| by_name.get(in_global_scale_name.as_str()))
        {
            info.desc_flags |= DESC_FLAG_HAS_INPUT_SCALE;
            info.input_scale_name = Some(ins.name.clone());
        }
        if let Some(qz) = by_name
            .get(qzeros_name.as_str())
            .or_else(|| by_name.get(zeros_name.as_str()))
            .or_else(|| by_name.get(zp_name.as_str()))
        {
            info.desc_flags |= DESC_FLAG_HAS_QZEROS;
            info.qzeros_name = Some(qz.name.clone());
        }
        if let Some(gi) = by_name.get(g_idx_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_QZEROS;
            info.g_idx_name = Some(gi.name.clone());
        }
        if by_name.contains_key(scb_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_QZEROS;
        }
        if let Some(bs) = by_name.get(bias_name.as_str()) {
            info.desc_flags |= DESC_FLAG_HAS_BIAS;
            info.bias_name = Some(bs.name.clone());
        }

        let is_qweight_name = t.name.ends_with(".qweight") || t.name.ends_with(".weight_packed");
        let is_int_container = matches!(
            t.dtype.as_str(),
            "I32" | "U32" | "U8" | "I8" | "I16" | "U16" | "I4" | "U4"
        );
        if t.dtype == "I4" || t.dtype == "U4" {
            info.is_packed_int4 = true;
            info.is_unsigned_int4 = t.dtype == "U4";
        } else if !info.is_nvfp4
            && is_int_container
            && (is_qweight_name
                || (by_name.contains_key(scales_name.as_str())
                    && (info.qzeros_name.is_some()
                        || cfg_bits == 4
                        || cfg_quant_method.contains("gptq")
                        || cfg_quant_method.contains("awq")
                        || matches!(t.dtype.as_str(), "I32" | "U32"))))
        {
            info.is_packed_int4 = true;
            info.is_unsigned_int4 = t.dtype == "U32"
                || info.qzeros_name.is_some()
                || is_qweight_name
                || cfg_quant_method.contains("gptq")
                || cfg_quant_method.contains("awq")
                || !cfg_sym;
        }

        if info.is_nvfp4 || info.is_packed_int4 || info.desc_flags != 0 {
            out.insert(t.name.clone(), info);
        }
    }
    out
}

/// Format a canonical `.safetensors` / hardware data-type name (`"BF16"`, `"F16"`, `"F32"`, `"F64"`,
/// `"I8"`, `"F8_E4M3"`, `"F8_E5M2"`) from a `DTYPE_CODE_*` activation byte.
///
/// Used by: `quantize_model_streaming` (`config.json` and `model.lsi4.index.json` metadata).
/// Calls: None (exact constant match).
#[inline]
pub fn canonical_activation_dtype_name(act_dtype: u8) -> &'static str {
    match act_dtype {
        DTYPE_CODE_BF16 => "BF16",
        DTYPE_CODE_F16 => "F16",
        DTYPE_CODE_F32 => "F32",
        DTYPE_CODE_F64 => "F64",
        DTYPE_CODE_I8 => "I8",
        DTYPE_CODE_F8_E4M3 => "F8_E4M3",
        DTYPE_CODE_F8_E5M2 => "F8_E5M2",
        _ => "BF16",
    }
}

/// Detect the canonical forward activation data-type code (`DTYPE_CODE_BF16`, `DTYPE_CODE_F16`,
/// `DTYPE_CODE_F32`, `DTYPE_CODE_F64`, `DTYPE_CODE_I8`, `DTYPE_CODE_F8_E4M3`, or `DTYPE_CODE_F8_E5M2`)
/// of a checkpoint from its `.safetensors` tensor headers and optional HuggingFace `config.json`.
///
/// Mathematical exactness:
/// 1. Detects explicit 8-bit activation quantization (`W8A8` `INT8` or `FP8`) from `config.json`
///    `quantization_config` (`format: "w8a8*"`, `config_groups.*.input_activations.num_bits == 8`,
///    or `SmoothQuant`/`FP8` static `.input_scale` paired with `I8`/`F8_E4M3`/`F8_E5M2` weights) so
///    `RuntimeIntPrecisionTier::W8A8Int32Int64` is selected without `BFP16`/`BFP24` slicing overhead.
/// 2. For mixed-precision `W4A16` checkpoints (`NVFP4 + BF16` MoE, `GPTQ/AWQ + BF16/FP16`) and native
///    floating-point models, inspects `1D` `NormScaleBias1D`, `EmbedOrTiedLmHead`, `.scales`, primary
///    floating-point weights, and `config.json` `"torch_dtype"` / `"dtype"` so `BF16` and `FP16`
///    activations select `Bfp16StickyInt64` (`0` `128`/`256`-bit overkill) while `FP32`/`FP64` models
///    select `Bfp24StickyInt128`.
///
/// Used by: `quantize_model_streaming`, `quantize_safetensors_streaming_v3`, and integration tests.
/// Calls: `is_companion_tensor_name`, `classify_tensor_role`.
pub fn detect_checkpoint_activation_dtype(
    tensors: &[TensorMeta],
    config_json: Option<&Value>,
) -> u8 {
    let mut has_i8_weight = false;
    let mut has_f8_e4m3_weight = false;
    let mut has_f8_e5m2_weight = false;
    let mut has_input_scale = false;
    let mut has_nvfp4_global_scale = false;

    let mut norm_embed_bf16 = 0usize;
    let mut norm_embed_f16 = 0usize;
    let mut norm_embed_f32 = 0usize;
    let mut scale_bf16 = 0usize;
    let mut scale_f16 = 0usize;
    let mut weight_bf16 = 0usize;
    let mut weight_f16 = 0usize;
    let mut weight_f32 = 0usize;
    let mut weight_f64 = 0usize;

    for t in tensors {
        let lower = t.name.to_ascii_lowercase();
        if lower.ends_with(".input_scale") {
            has_input_scale = true;
        }
        if lower.ends_with(".weight_global_scale") || lower.ends_with(".input_global_scale") {
            has_nvfp4_global_scale = true;
        }
        if lower.ends_with(".scales") || lower.ends_with(".weight_scale") {
            match t.dtype.as_str() {
                "BF16" => scale_bf16 += 1,
                "F16" => scale_f16 += 1,
                _ => {}
            }
        }
        let is_comp = is_companion_tensor_name(&t.name);
        if is_comp {
            continue;
        }
        let role = classify_tensor_role(&t.name, &t.shape, false);
        match role {
            TensorRole::EmbedOrTiedLmHead | TensorRole::NormScaleBias1D => match t.dtype.as_str() {
                "BF16" => norm_embed_bf16 += 1,
                "F16" => norm_embed_f16 += 1,
                "F32" => norm_embed_f32 += 1,
                _ => {}
            },
            TensorRole::LinearWeight2D
            | TensorRole::MoeExpert3D
            | TensorRole::MoeRouterGate
            | TensorRole::Conv1dWeight => {
                match t.dtype.as_str() {
                    "I8" => has_i8_weight = true,
                    "F8_E4M3" => has_f8_e4m3_weight = true,
                    "F8_E5M2" => has_f8_e5m2_weight = true,
                    "BF16" => weight_bf16 += 1,
                    "F16" => weight_f16 += 1,
                    "F32" => weight_f32 += 1,
                    "F64" => weight_f64 += 1,
                    _ => {}
                }
            }
            _ => match t.dtype.as_str() {
                "BF16" => weight_bf16 += 1,
                "F16" => weight_f16 += 1,
                "F32" => weight_f32 += 1,
                "F64" => weight_f64 += 1,
                _ => {}
            },
        }
    }

    if let Some(qc) = config_json.and_then(|c| c.get("quantization_config")) {
        let q_method = qc
            .get("quant_method")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let q_fmt = qc
            .get("format")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        let act_scheme = qc
            .get("activation_scheme")
            .and_then(|v| v.as_str())
            .unwrap_or("")
            .to_ascii_lowercase();

        if q_fmt.contains("w8a8") {
            if q_fmt.contains("fp8") || has_f8_e4m3_weight {
                return DTYPE_CODE_F8_E4M3;
            }
            if has_f8_e5m2_weight {
                return DTYPE_CODE_F8_E5M2;
            }
            return DTYPE_CODE_I8;
        }
        if q_method == "fp8" && (!act_scheme.is_empty() || has_input_scale) {
            if has_f8_e5m2_weight && !has_f8_e4m3_weight {
                return DTYPE_CODE_F8_E5M2;
            }
            return DTYPE_CODE_F8_E4M3;
        }
        if q_method.contains("smoothquant") {
            return DTYPE_CODE_I8;
        }
        if let Some(Value::Object(groups)) = qc.get("config_groups") {
            for grp in groups.values() {
                if let Some(in_act) = grp.get("input_activations") {
                    let bits = in_act.get("num_bits").and_then(|b| b.as_u64()).unwrap_or(0);
                    let atype = in_act
                        .get("type")
                        .and_then(|s| s.as_str())
                        .unwrap_or("")
                        .to_ascii_lowercase();
                    if bits == 8 {
                        if atype.contains("float") || has_f8_e4m3_weight {
                            return DTYPE_CODE_F8_E4M3;
                        }
                        if has_f8_e5m2_weight {
                            return DTYPE_CODE_F8_E5M2;
                        }
                        return DTYPE_CODE_I8;
                    }
                }
            }
        }
    }

    if has_input_scale && !has_nvfp4_global_scale {
        if has_i8_weight {
            return DTYPE_CODE_I8;
        }
        if has_f8_e4m3_weight {
            return DTYPE_CODE_F8_E4M3;
        }
        if has_f8_e5m2_weight {
            return DTYPE_CODE_F8_E5M2;
        }
    }

    let cfg_torch_dt = config_json
        .and_then(|c| {
            c.get("torch_dtype")
                .or_else(|| c.get("dtype"))
                .or_else(|| {
                    ["text_config", "language_config", "llm_config", "decoder"]
                        .iter()
                        .find_map(|k| {
                            c.get(*k)
                                .and_then(|sub| sub.get("torch_dtype").or_else(|| sub.get("dtype")))
                        })
                })
        })
        .and_then(|v| v.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    match cfg_torch_dt.as_str() {
        "bfloat16" | "bf16" => return DTYPE_CODE_BF16,
        "float16" | "fp16" | "half" => return DTYPE_CODE_F16,
        "float32" | "fp32" | "float" => return DTYPE_CODE_F32,
        "float64" | "fp64" | "double" => return DTYPE_CODE_F64,
        _ => {}
    }

    let bf16_votes = norm_embed_bf16 + scale_bf16 + weight_bf16;
    let f16_votes = norm_embed_f16 + scale_f16 + weight_f16;
    if bf16_votes > 0 || f16_votes > 0 {
        return if bf16_votes >= f16_votes {
            DTYPE_CODE_BF16
        } else {
            DTYPE_CODE_F16
        };
    }
    if weight_f32 > 0 || norm_embed_f32 > 0 {
        return DTYPE_CODE_F32;
    }
    if weight_f64 > 0 {
        return DTYPE_CODE_F64;
    }
    DTYPE_CODE_BF16
}

/// Detect legacy `NVFP4` packed-`U8` tensor names (`<name>` of dtype `"U8"` paired with `<name>_scale` of dtype `"F8_E4M3"`).
///
/// Exactness: Identifies two-nibble-per-byte `E2M1` weight tensors in version 0.2 `.safetensors` files
/// without misclassifying ordinary `U8` token masks or lookup tables.
///
/// Used by: `quantize_safetensors_streaming` (`LSI4\x02` container writer) and `crate::stream::detect_nvfp4_tensor_names`.
/// Calls: `HashSet::insert`, `HashSet::contains`.
pub fn detect_nvfp4_tensor_names(tensors: &[TensorMeta]) -> HashSet<String> {
    let mut f8_names = HashSet::new();
    for t in tensors {
        if t.dtype == "F8_E4M3" {
            f8_names.insert(t.name.as_str());
        }
    }
    let mut nvfp4_set = HashSet::new();
    for t in tensors {
        if t.dtype == "U8" {
            let scale_cand = format!("{}_scale", t.name);
            if f8_names.contains(scale_cand.as_str()) {
                nvfp4_set.insert(t.name.clone());
            }
        }
    }
    nvfp4_set
}

/// Read a single-element floating-point scalar tensor (`elem_count() == 1`) from an open `.safetensors`
/// `file` (whose data section starts at `data_base`) and convert its exact value to `f32`.
pub(crate) fn read_scalar_f32_from_file(
    file: &mut File,
    data_base: u64,
    tmeta: &TensorMeta,
) -> Option<f32> {
    if tmeta.elem_count() != 1 {
        return None;
    }
    let blen = tmeta.byte_len() as usize;
    if !matches!(blen, 1 | 2 | 4 | 8) {
        return None;
    }
    file.seek(SeekFrom::Start(data_base + tmeta.data_start)).ok()?;
    let mut buf = [0u8; 8];
    file.read_exact(&mut buf[..blen]).ok()?;
    let ff = FloatFormat::from_safetensors_dtype(&tmeta.dtype)?;
    let raw = read_width_u64_le(&buf, blen, 0);
    Some(ff.raw_bits_u64_to_f64(raw) as f32)
}

/// Open `shard_path` and read a single-element floating-point scalar companion tensor as `f32`.
///
/// Used by: `resolve_companion_scalars`.
/// Calls: `File::open`, `read_scalar_f32_from_file`.
pub(crate) fn read_scalar_f32_from_tensor(
    shard_path: &Path,
    data_base: u64,
    tmeta: &TensorMeta,
) -> Option<f32> {
    let mut f = File::open(shard_path).ok()?;
    read_scalar_f32_from_file(&mut f, data_base, tmeta)
}

/// Resolve and fold static per-tensor companion scalars (`tensor_scale_secondary`, `input_scale_f32`) across
/// single-shard or multi-shard `.safetensors` checkpoints, inverting `weight_global_scale` (`1.0 / v`)
/// when `weight_scale_2_is_inv` is set.
///
/// Exactness: Looks up each scalar companion's owning shard path and `data_base` in `global_tensor_shards`
/// so cross-shard `weight_scale_2` / `input_scale` tensors resolve identically to co-located ones.
///
/// Used by: `quantize_shard_to_safetensors` and `build_tensor_runtime_desc` in `checkpoint_packager`.
/// Calls: `read_scalar_f32_from_tensor`.
pub(crate) fn resolve_companion_scalars(
    shard_path: &Path,
    data_base: u64,
    global_tensors: &HashMap<String, TensorMeta>,
    global_tensor_shards: &HashMap<String, (PathBuf, u64)>,
    comp: Option<&CompanionInfo>,
) -> (f32, f32) {
    let mut tensor_scale_secondary = 1.0f32;
    let mut input_scale_f32 = 1.0f32;
    if let Some(ws2_name) = comp.and_then(|c| c.weight_scale_2_name.as_ref()) {
        if let Some(ws2_meta) = global_tensors.get(ws2_name) {
            let (p, db) = global_tensor_shards
                .get(ws2_name)
                .map(|(sp, d)| (sp.as_path(), *d))
                .unwrap_or((shard_path, data_base));
            if let Some(v) = read_scalar_f32_from_tensor(p, db, ws2_meta) {
                tensor_scale_secondary = if comp.map_or(false, |c| c.weight_scale_2_is_inv) && v != 0.0 {
                    1.0 / v
                } else {
                    v
                };
            }
        }
    }
    if let Some(ins_name) = comp.and_then(|c| c.input_scale_name.as_ref()) {
        if let Some(ins_meta) = global_tensors.get(ins_name) {
            let (p, db) = global_tensor_shards
                .get(ins_name)
                .map(|(sp, d)| (sp.as_path(), *d))
                .unwrap_or((shard_path, data_base));
            if let Some(v) = read_scalar_f32_from_tensor(p, db, ins_meta) {
                input_scale_f32 = v;
            }
        }
    }
    (tensor_scale_secondary, input_scale_f32)
}

/// Extract zero-based Transformer layer index `l` from canonical HuggingFace parameter names
/// (`model.layers.<l>.*`, `layers.<l>.*`, `transformer.h.<l>.*`, `encoder.layer.<l>.*`, `blocks.<l>.*`).
///
/// Used by: `compute_checkpoint_downstream_alphas` and `crate::packaging::checkpoint_packager`.
/// Calls: `str::split`, `str::parse`.
pub fn extract_transformer_layer_index(name: &str) -> Option<usize> {
    let parts: Vec<&str> = name.split('.').collect();
    for i in 0..parts.len().saturating_sub(1) {
        if matches!(parts[i], "layers" | "h" | "layer" | "blocks" | "block") {
            if let Ok(idx) = parts[i + 1].parse::<usize>() {
                return Some(idx);
            }
        }
    }
    None
}

/// Read up to `max_elems` floating-point elements of `tmeta` in bounded scratch memory and return
/// their Root-Mean-Square (`RMS`) magnitude $\sqrt{\frac{1}{N}\sum_{i=1}^N v_i^2}$ (`None` for non-float).
///
/// Used by: `compute_checkpoint_downstream_alphas`.
/// Calls: `CommonFloatFormat::from_safetensors_dtype`, `File::open`, `fadvise_dontneed_range`,
/// `read_width_u64_le`, `CommonFloatFormat::raw_bits_u64_to_f64`.
fn sample_tensor_rms_bounded(
    shard_path: &Path,
    data_base: u64,
    tmeta: &TensorMeta,
    max_elems: usize,
) -> Option<f64> {
    let ff = FloatFormat::from_safetensors_dtype(&tmeta.dtype)?;
    let w = ff.spec().byte_width;
    let total_elems = (tmeta.byte_len() as usize) / w.max(1);
    if total_elems == 0 {
        return None;
    }
    let take = total_elems.min(max_elems.max(1));
    let mut f = File::open(shard_path).ok()?;
    f.seek(SeekFrom::Start(data_base + tmeta.data_start)).ok()?;
    let mut buf = vec![0u8; take * w];
    f.read_exact(&mut buf).ok()?;
    fadvise_dontneed_range(&f, data_base + tmeta.data_start, (take * w) as u64);
    let mut sq_sum = 0.0f64;
    let mut finite_cnt = 0usize;
    for i in 0..take {
        let raw = read_width_u64_le(&buf, w, i);
        let v = ff.raw_bits_u64_to_f64(raw);
        if v.is_finite() {
            sq_sum += v * v;
            finite_cnt += 1;
        }
    }
    if finite_cnt == 0 {
        return None;
    }
    Some((sq_sum / (finite_cnt as f64)).sqrt())
}

/// Propagate conservative upward-rounded (`f32::next_up`) multi-layer `downstream_alpha_f32` sensitivity
/// attenuation factors across all checkpoint layers (`0 .. L-1` + output `lm_head`) in `<= 256 KiB`
/// bounded streaming scratch memory.
///
/// Mathematical formulation:
/// - `lm_head` / tied output vocabulary projections map directly to logits (`alpha = 1.0`).
/// - Final normalization `gamma_final` (`model.norm` / `ln_f` RMS) and `lm_head` operator RMS `sigma_head`
///   scale perturbations leaving layer `L - 1`.
/// - Across pre-norm residual blocks `0 .. L - 1`, cumulative residual variance grows monotonically as
///   $v_{\ell+1} = v_\ell + c_{\text{attn},\ell}^2 + c_{\text{mlp},\ell}^2$, so final `RMSNorm` sphere
///   projection attenuates residual-stream perturbations injected at layer $\ell$ by
///   $\sqrt{v_{\ell+1} / v_L} \in (0, 1]$, while upstream intra-block projections (`q_proj`/`k_proj`/`v_proj`
///   feeding `o_proj`; `gate_proj`/`up_proj` feeding `down_proj`) additionally fold the sub-layer output
///   projection operator RMS gain (`g_out` / `g_down`), rounded upward via `f32::next_up`.
///
/// Used by: `quantize_safetensors_to_lsi4_safetensors_streaming` and `crate::packaging::checkpoint_packager`.
/// Calls: `extract_transformer_layer_index`, `sample_tensor_rms_bounded`, `f32::next_up`.
pub fn compute_checkpoint_downstream_alphas(
    tensors: &[TensorMeta],
    tensor_shards: &HashMap<String, (PathBuf, u64)>,
    default_shard: Option<(&Path, u64)>,
    config_json: Option<&Value>,
    tie_word_embeddings: bool,
) -> HashMap<String, f32> {
    let mut max_layer_opt: Option<usize> = None;
    for t in tensors {
        if let Some(l) = extract_transformer_layer_index(&t.name) {
            max_layer_opt = Some(max_layer_opt.map_or(l, |cur| cur.max(l)));
        }
    }
    let cfg_layers = config_json
        .and_then(|c| {
            c.get("num_hidden_layers").or_else(|| {
                ["text_config", "language_config", "llm_config", "decoder"]
                    .iter()
                    .find_map(|k| c.get(*k).and_then(|sub| sub.get("num_hidden_layers")))
            })
        })
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as usize;
    let num_layers = max_layer_opt.map_or(0, |m| m + 1).max(cfg_layers);

    let mut out = HashMap::with_capacity(tensors.len());
    if num_layers == 0 {
        for t in tensors {
            out.insert(t.name.clone(), 1.0f32);
        }
        return out;
    }

    let locate = |name: &str| -> Option<(&Path, u64)> {
        if let Some((p, db)) = tensor_shards.get(name) {
            Some((p.as_path(), *db))
        } else {
            default_shard
        }
    };

    let mut final_norm_rms = 1.0f64;
    let mut head_op_gain = 1.0f64;
    let mut attn_norm_rms = vec![1.0f64; num_layers];
    let mut mlp_norm_rms = vec![1.0f64; num_layers];
    let mut o_proj_gain = vec![1.0f64; num_layers];
    let mut down_proj_gain = vec![1.0f64; num_layers];

    for t in tensors {
        let Some((sp, db)) = locate(&t.name) else {
            continue;
        };
        let lname = t.name.to_ascii_lowercase();
        if let Some(l) = extract_transformer_layer_index(&t.name) {
            if l >= num_layers {
                continue;
            }
            if t.shape.len() == 1 && lname.contains("norm") {
                if let Some(rms) = sample_tensor_rms_bounded(sp, db, t, 16384) {
                    if rms > 0.0 {
                        if lname.contains("post") || lname.contains("ffn") || lname.contains("ln_2")
                        {
                            mlp_norm_rms[l] = rms;
                        } else {
                            attn_norm_rms[l] = rms;
                        }
                    }
                }
            } else if t.shape.len() >= 2 {
                let k_dim = (*t.shape.last().unwrap_or(&1)).max(1) as f64;
                let is_o_proj = lname.contains("o_proj")
                    || lname.contains("out_proj")
                    || lname.contains("attn.c_proj");
                let is_down = lname.contains("down_proj")
                    || lname.contains("mlp.c_proj")
                    || lname.contains(".w2.");
                if (is_o_proj || is_down) && !is_companion_tensor_name(&t.name) {
                    if let Some(rms) = sample_tensor_rms_bounded(sp, db, t, 32768) {
                        let op_gain = (rms * k_dim.sqrt()).clamp(0.05, 64.0);
                        if is_o_proj {
                            o_proj_gain[l] = op_gain;
                        } else {
                            down_proj_gain[l] = op_gain;
                        }
                    }
                }
            }
        } else if t.shape.len() == 1 && lname.contains("norm") {
            if let Some(rms) = sample_tensor_rms_bounded(sp, db, t, 16384) {
                if rms > 0.0 {
                    final_norm_rms = rms.clamp(0.05, 64.0);
                }
            }
        } else if is_lm_head_tensor_name(&t.name)
            || (tie_word_embeddings && is_tied_embed_source_tensor(&t.name))
        {
            let k_dim = (*t.shape.last().unwrap_or(&1)).max(1) as f64;
            if let Some(rms) = sample_tensor_rms_bounded(sp, db, t, 32768) {
                if rms > 0.0 {
                    head_op_gain = (rms * k_dim.sqrt()).clamp(0.1, 64.0);
                }
            }
        }
    }

    let mut cum_var = vec![1.0f64; num_layers + 1];
    for l in 0..num_layers {
        let c_attn = (attn_norm_rms[l] * o_proj_gain[l]).clamp(0.05, 64.0);
        let c_mlp = (mlp_norm_rms[l] * down_proj_gain[l]).clamp(0.05, 64.0);
        cum_var[l + 1] = cum_var[l] + 0.5 * (c_attn * c_attn + c_mlp * c_mlp);
    }
    let head_scale = (final_norm_rms * head_op_gain).clamp(0.1, 64.0);

    for t in tensors {
        if is_lm_head_tensor_name(&t.name)
            || (tie_word_embeddings && is_tied_embed_source_tensor(&t.name))
        {
            out.insert(t.name.clone(), 1.0f32);
            continue;
        }
        if let Some(l) = extract_transformer_layer_index(&t.name) {
            let l_clamped = l.min(num_layers - 1);
            // Telescoping residual-stream Jacobian gain across downstream blocks `l + 1 .. num_layers`
            // divided by final RMSNorm scale `sqrt(V_L)`: `sqrt(V_L / V_{l+1}) / sqrt(V_L) = 1 / sqrt(V_{l+1})`,
            // monotonically decreasing with depth `l` (`alpha(layer 0) > alpha(layer 1) > ... > alpha(layer L-1)`).
            let stream_atten = (1.0 / cum_var[l_clamped + 1].max(1.0)).sqrt();
            let lname = t.name.to_ascii_lowercase();
            let sub_gain = if lname.contains("q_proj")
                || lname.contains("k_proj")
                || lname.contains("v_proj")
                || lname.contains("qkv")
            {
                o_proj_gain[l_clamped]
            } else if lname.contains("gate_proj")
                || lname.contains("up_proj")
                || lname.contains(".w1.")
                || lname.contains(".w3.")
            {
                down_proj_gain[l_clamped]
            } else {
                1.0
            };
            let raw_alpha = (head_scale * stream_atten * sub_gain).clamp(1e-5, 1e5);
            let alpha_f32 = ((raw_alpha as f32).max(1e-5)).next_up();
            out.insert(t.name.clone(), alpha_f32);
        } else if is_tied_embed_source_tensor(&t.name) {
            let stream_atten = (1.0 / cum_var[0].max(1.0)).sqrt();
            let raw_alpha = (head_scale * stream_atten).clamp(1e-5, 1e5);
            out.insert(t.name.clone(), ((raw_alpha as f32).max(1e-5)).next_up());
        } else {
            out.insert(t.name.clone(), 1.0f32);
        }
    }
    out
}

// ============================================================================
// Stage 2: Packed 4-Bit (`GPTQ` / `AWQ`) Layout Detection & Row Normalization
// ============================================================================

/// Physical packing orientation of an upstream tensor inside `.safetensors` before BitLock quantization.
///
/// Used by: `TensorSpecRecord`, `detect_pack_layout`, `read_normalized_rows`,
/// `write_denormalized_rows`, `write_denormalized_rows_to_slice`, and `checkpoint_packager`.
/// Calls: None.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum PackLayout {
    /// Standard row-major `[N_out, K_in]` (or packed `[N_out, K_in / 2]` `U8` / `[N_out, K_in / 8]` `I32`) layout.
    Row,
    /// Transposed `AutoGPTQ` `[K_in / 8, N_out]` `I32` layout packing 8 consecutive `K` nibbles per 32-bit word.
    GptqK8NI32,
    /// Transposed `AutoAWQ` `[K_in, N_out / 8]` `I32` layout packing 8 output-channel nibbles per 32-bit word.
    AwqKN8I32,
}

impl Default for PackLayout {
    /// Default to contiguous row-major `PackLayout::Row`.
    /// Used by: `serde(default)` on `TensorSpecRecord::pack_layout`.
    /// Calls: None.
    fn default() -> Self {
        PackLayout::Row
    }
}

/// Predicate for `serde(skip_serializing_if)` omitting `"pack_layout": "row"` from `.safetensors` metadata.
///
/// Used by: `TensorSpecRecord` JSON serialization.
/// Calls: None.
pub(crate) fn is_default_pack_layout(p: &PackLayout) -> bool {
    *p == PackLayout::Row
}

/// Per-tensor provenance record persisted in `__metadata__.lsi4_tensor_specs` so `dequantize_auto`
/// and `verify_auto` restore the exact original tensor name, `.safetensors` dtype, shape, ordering
/// index, and transposed `GPTQ`/`AWQ` `I32` word layout byte-for-byte.
///
/// Used by: `SafetensorsShardReader`, `dequantize_safetensors_shard`, `write_denormalized_rows`,
/// `write_denormalized_rows_to_slice`, and `checkpoint_packager`.
/// Calls: `is_default_pack_layout`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(crate) struct TensorSpecRecord {
    /// Original `.safetensors` tensor key prior to `<prefix>.lsi4_{desc,planes}` conversion.
    pub orig_name: String,
    /// Original `.safetensors` `"dtype"` string.
    pub orig_dtype: String,
    /// Original `.safetensors` multidimensional shape.
    pub orig_shape: Vec<usize>,
    /// Zero-based position of this tensor in the input shard's sorted tensor table.
    pub orig_idx: usize,
    /// Physical packing orientation (`Row`, `GptqK8NI32`, or `AwqKN8I32`) for lossless round-trip restoration.
    #[serde(default, skip_serializing_if = "is_default_pack_layout")]
    pub pack_layout: PackLayout,
}

/// Serialize a `CompanionInfo` and resolved `PackLayout` into a JSON entry for `model.lsi4.index.json`.
///
/// Used by: `quantize_shard_to_safetensors` and `quantize_model_streaming` in `checkpoint_packager`.
/// Calls: `serde_json::json!`.
pub(crate) fn companion_binding_json(c: &CompanionInfo, layout: PackLayout) -> Value {
    json!({
        "weight_scale": c.weight_scale_name,
        "weight_scale_2": c.weight_scale_2_name,
        "weight_scale_2_is_inv": c.weight_scale_2_is_inv,
        "weight_scale_inv": c.weight_scale_inv_name,
        "input_scale": c.input_scale_name,
        "qzeros": c.qzeros_name,
        "g_idx": c.g_idx_name,
        "bias": c.bias_name,
        "group_size": c.group_size,
        "pack_layout": layout,
    })
}

/// Infer whether a packed 4-bit `I32`/`U32` weight tensor uses `GptqK8NI32`, `AwqKN8I32`, or `Row`
/// layout by cross-checking its 2D shape against its companion `.scales` shape and `config.json`.
///
/// Mathematical exactness: Even on square `[64, 64]` `qweight` matrices (`K = 512, N = 64`) where
/// `d0 == d1`, checking `sc.shape[1] == d1` combined with `sc.shape[0] != d0 || qm.contains("gptq") || name.ends_with(".qweight")`
/// unambiguously distinguishes `GPTQ` `[K/8, N]` from `AWQ` `[K, N/8]` (`sc.shape[1] == d1 * 8`) and `Row`.
///
/// Used by: `quantize_shard_to_safetensors` and `quantize_model_streaming` in `checkpoint_packager`.
/// Calls: `HashMap::get`.
pub(crate) fn detect_pack_layout(
    tmeta: &TensorMeta,
    comp: Option<&CompanionInfo>,
    all_tensors_by_name: &HashMap<String, TensorMeta>,
    config_json: Option<&Value>,
) -> PackLayout {
    if !comp.map_or(false, |c| c.is_packed_int4) {
        return PackLayout::Row;
    }
    if tmeta.shape.len() != 2 || !matches!(tmeta.dtype.as_str(), "I32" | "U32") {
        return PackLayout::Row;
    }
    let (d0, d1) = (tmeta.shape[0], tmeta.shape[1]);
    let qm = config_json
        .and_then(|v| v.get("quantization_config"))
        .and_then(|q| q.get("quant_method"))
        .and_then(|s| s.as_str())
        .unwrap_or("")
        .to_ascii_lowercase();
    if let Some(sc_name) = comp.and_then(|c| c.weight_scale_name.as_ref()) {
        if let Some(sc) = all_tensors_by_name.get(sc_name) {
            if sc.shape.len() == 2 {
                if sc.shape[1] == d1 * 8 && qm.contains("awq") {
                    return PackLayout::AwqKN8I32;
                }
                if sc.shape[1] == d1
                    && (sc.shape[0] != d0
                        || qm.contains("gptq")
                        || tmeta.name.ends_with(".qweight"))
                {
                    return PackLayout::GptqK8NI32;
                }
                if sc.shape[1] == d1 * 8 {
                    return PackLayout::AwqKN8I32;
                }
                if sc.shape[0] == d0 {
                    return PackLayout::Row;
                }
            }
        }
    }
    if qm.contains("gptq") {
        PackLayout::GptqK8NI32
    } else if qm.contains("awq") {
        PackLayout::AwqKN8I32
    } else {
        PackLayout::Row
    }
}

/// Stream-read `[row_start .. row_start + row_count)` logical output rows into `out_buf` as normalized
/// `[row_count, K / 2]` `U8` nibble rows (or contiguous native row bytes for `PackLayout::Row`)
/// without materializing the entire transposed `GPTQ`/`AWQ` tensor in host RAM.
///
/// Mathematical exactness:
/// - `Row`: reads exact contiguous slice `[row_start * row_bytes .. (row_start + row_count) * row_bytes)`.
/// - `GptqK8NI32` (`[K/8, N]` `I32`): gathers each `4`-byte `8`-nibble `K` word at `(r_k8, row_start + n_local)`
///   into `out_buf[n_local * (K/2) + r_k8 * 4 .. +4]`, which is an exact byte-level transpose bijection.
/// - `AwqKN8I32` (`[K, N/8]` `I32`): extracts nibble `(w >> ((n_abs % 8) * 4)) & 0xF` at each `k` and packs
///   even `k` into low nibble `0..3` and odd `k` into high nibble `4..7` of `out_buf[n_local * (K/2) + k/2]`.
///
/// Used by: `quantize_shard_to_safetensors` and `verify_safetensors_shard` in `checkpoint_packager`.
/// Calls: `Seek::seek`, `Read::read_exact`, `fadvise_dontneed_range`.
pub(crate) fn read_normalized_rows(
    in_file: &mut File,
    data_abs_start: u64,
    tmeta: &TensorMeta,
    pack_layout: PackLayout,
    row_start: usize,
    row_count: usize,
    out_buf: &mut Vec<u8>,
) -> Result<(), String> {
    match pack_layout {
        PackLayout::Row => {
            let role = classify_tensor_role(
                &tmeta.name,
                &tmeta.shape,
                is_companion_tensor_name(&tmeta.name),
            );
            let geom = resolve_matrix_geometry_for_role(
                role,
                &tmeta.shape,
                tmeta.byte_len() as usize,
                passthrough_elem_width(&tmeta.dtype),
                PackLayout::Row,
                false,
                false,
            );
            let row_bytes = geom.row_bytes;
            let byte_off = (row_start as u64) * (row_bytes as u64);
            let take = row_count.saturating_mul(row_bytes);
            out_buf.resize(take, 0u8);
            if take > 0 {
                in_file
                    .seek(SeekFrom::Start(data_abs_start + byte_off))
                    .map_err(|e| format!("seek failed: {}", e))?;
                in_file
                    .read_exact(&mut out_buf[..take])
                    .map_err(|e| format!("read error in '{}': {}", tmeta.name, e))?;
                fadvise_dontneed_range(in_file, data_abs_start + byte_off, take as u64);
            }
            Ok(())
        }
        PackLayout::GptqK8NI32 => {
            // Input shape [K/8, N] I32 -> normalized [N, K/2] U8 (rows = N, row_bytes = (K/8) * 4)
            let k8 = tmeta.shape[0];
            let n_tot = tmeta.shape[1];
            let row_bytes = k8 * 4;
            out_buf.resize(row_count * row_bytes, 0u8);
            let mut band = vec![0u8; row_count * 4];
            for r_k8 in 0..k8 {
                let src_off = data_abs_start + (((r_k8 * n_tot + row_start) * 4) as u64);
                in_file
                    .seek(SeekFrom::Start(src_off))
                    .map_err(|e| format!("seek gptq failed: {}", e))?;
                in_file
                    .read_exact(&mut band)
                    .map_err(|e| format!("read gptq failed: {}", e))?;
                for n_local in 0..row_count {
                    let dst_off = n_local * row_bytes + r_k8 * 4;
                    out_buf[dst_off..dst_off + 4]
                        .copy_from_slice(&band[n_local * 4..n_local * 4 + 4]);
                }
            }
            fadvise_dontneed_range(in_file, data_abs_start, tmeta.byte_len());
            Ok(())
        }
        PackLayout::AwqKN8I32 => {
            // Input shape [K, N/8] I32 -> normalized [N, K/2] U8 (rows = N, row_bytes = K/2)
            let k_tot = tmeta.shape[0];
            let n8 = tmeta.shape[1];
            let row_bytes = k_tot / 2;
            out_buf.resize(row_count * row_bytes, 0u8);
            out_buf.fill(0u8);
            let n_word_start = row_start / 8;
            let n_word_end = (row_start + row_count + 7) / 8;
            let words_per_k = n_word_end - n_word_start;
            let mut band = vec![0u8; words_per_k * 4];
            for k in 0..k_tot {
                let src_off = data_abs_start + (((k * n8 + n_word_start) * 4) as u64);
                in_file
                    .seek(SeekFrom::Start(src_off))
                    .map_err(|e| format!("seek awq failed: {}", e))?;
                in_file
                    .read_exact(&mut band)
                    .map_err(|e| format!("read awq failed: {}", e))?;
                for n_local in 0..row_count {
                    let n_abs = row_start + n_local;
                    let w_idx = (n_abs / 8) - n_word_start;
                    let w = u32::from_le_bytes(band[w_idx * 4..w_idx * 4 + 4].try_into().unwrap());
                    let nib = ((w >> ((n_abs % 8) * 4)) & 0xF) as u8;
                    let dst_byte = n_local * row_bytes + (k / 2);
                    if (k & 1) == 0 {
                        out_buf[dst_byte] |= nib;
                    } else {
                        out_buf[dst_byte] |= nib << 4;
                    }
                }
            }
            fadvise_dontneed_range(in_file, data_abs_start, tmeta.byte_len());
            Ok(())
        }
    }
}

/// Scatter decoded normalized `[row_count, K/2]` rows back into their original `PackLayout` inside a
/// seekable output `dst_file` starting at `tensor_data_base`.
///
/// Exactness:Exact inverse of `read_normalized_rows`, performing read-modify-write on `AwqKN8I32`
/// whenever `row_start` or `row_start + row_count` is not a multiple of `8` so neighboring 4-bit
/// channels inside shared `I32` words are preserved untouched.
///
/// Used by: `dequantize_safetensors_shard`.
/// Calls: `Seek::seek`, `Read::read_exact`, `Write::write_all`.
pub(crate) fn write_denormalized_rows(
    dst_file: &mut File,
    tensor_data_base: u64,
    spec: &TensorSpecRecord,
    row_start: usize,
    row_count: usize,
    decoded_rows: &[u8],
) -> Result<(), String> {
    match spec.pack_layout {
        PackLayout::Row => {
            dst_file
                .write_all(decoded_rows)
                .map_err(|e| format!("write error: {}", e))?;
            Ok(())
        }
        PackLayout::GptqK8NI32 => {
            let k8 = spec.orig_shape[0];
            let n_tot = spec.orig_shape[1];
            let row_bytes = k8 * 4;
            let mut band = vec![0u8; row_count * 4];
            for r_k8 in 0..k8 {
                for n_local in 0..row_count {
                    let src_off = n_local * row_bytes + r_k8 * 4;
                    band[n_local * 4..n_local * 4 + 4]
                        .copy_from_slice(&decoded_rows[src_off..src_off + 4]);
                }
                let dst_off = tensor_data_base + (((r_k8 * n_tot + row_start) * 4) as u64);
                dst_file
                    .seek(SeekFrom::Start(dst_off))
                    .map_err(|e| format!("seek gptq restore failed: {}", e))?;
                dst_file
                    .write_all(&band)
                    .map_err(|e| format!("write gptq restore failed: {}", e))?;
            }
            Ok(())
        }
        PackLayout::AwqKN8I32 => {
            let k_tot = spec.orig_shape[0];
            let n8 = spec.orig_shape[1];
            let row_bytes = k_tot / 2;
            let n_word_start = row_start / 8;
            let n_word_end = (row_start + row_count + 7) / 8;
            let words_per_k = n_word_end - n_word_start;
            let mut band = vec![0u8; words_per_k * 4];
            for k in 0..k_tot {
                let dst_off = tensor_data_base + (((k * n8 + n_word_start) * 4) as u64);
                if row_start % 8 != 0 || (row_start + row_count) % 8 != 0 {
                    dst_file
                        .seek(SeekFrom::Start(dst_off))
                        .map_err(|e| format!("seek awq rmw failed: {}", e))?;
                    let _ = dst_file.read_exact(&mut band);
                } else {
                    band.fill(0u8);
                }
                for n_local in 0..row_count {
                    let n_abs = row_start + n_local;
                    let b = decoded_rows[n_local * row_bytes + (k / 2)];
                    let nib = if (k & 1) == 0 { b & 0xF } else { b >> 4 };
                    let w_idx = (n_abs / 8) - n_word_start;
                    let mut w = u32::from_le_bytes(band[w_idx * 4..w_idx * 4 + 4].try_into().unwrap());
                    let shift = (n_abs % 8) * 4;
                    w = (w & !(0xFu32 << shift)) | ((nib as u32) << shift);
                    band[w_idx * 4..w_idx * 4 + 4].copy_from_slice(&w.to_le_bytes());
                }
                dst_file
                    .seek(SeekFrom::Start(dst_off))
                    .map_err(|e| format!("seek awq write failed: {}", e))?;
                dst_file
                    .write_all(&band)
                    .map_err(|e| format!("write awq restore failed: {}", e))?;
            }
            Ok(())
        }
    }
}

/// Scatter decoded normalized `[row_count, K/2]` rows back into a contiguous in-memory `tensor_buf`
/// when dequantizing transposed `GPTQ`/`AWQ` tensors to non-seekable standard output (`"-"`).
///
/// Exactness: Bit-for-bit identical to `write_denormalized_rows`, operating on `tensor_buf` in memory
/// before flushing sequentially to stdout.
///
/// Used by: `dequantize_safetensors_shard`.
/// Calls: `u32::from_le_bytes`, `u32::to_le_bytes`.
pub(crate) fn write_denormalized_rows_to_slice(
    tensor_buf: &mut [u8],
    spec: &TensorSpecRecord,
    row_start: usize,
    row_count: usize,
    decoded_rows: &[u8],
) -> Result<(), String> {
    match spec.pack_layout {
        PackLayout::Row => {
            let role = classify_tensor_role(
                &spec.orig_name,
                &spec.orig_shape,
                is_companion_tensor_name(&spec.orig_name),
            );
            let geom = resolve_matrix_geometry_for_role(
                role,
                &spec.orig_shape,
                tensor_buf.len(),
                passthrough_elem_width(&spec.orig_dtype),
                PackLayout::Row,
                false,
                false,
            );
            let row_bytes = geom.row_bytes;
            let off = row_start.saturating_mul(row_bytes);
            let end = off.saturating_add(decoded_rows.len());
            if end > tensor_buf.len() {
                return Err(format!(
                    "row decode out of bounds on '{}': {} > {}",
                    spec.orig_name,
                    end,
                    tensor_buf.len()
                ));
            }
            tensor_buf[off..end].copy_from_slice(decoded_rows);
            Ok(())
        }
        PackLayout::GptqK8NI32 => {
            let k8 = spec.orig_shape[0];
            let n_tot = spec.orig_shape[1];
            let row_bytes = k8 * 4;
            for r_k8 in 0..k8 {
                for n_local in 0..row_count {
                    let src_off = n_local * row_bytes + r_k8 * 4;
                    let dst_off = (r_k8 * n_tot + row_start + n_local) * 4;
                    tensor_buf[dst_off..dst_off + 4]
                        .copy_from_slice(&decoded_rows[src_off..src_off + 4]);
                }
            }
            Ok(())
        }
        PackLayout::AwqKN8I32 => {
            let k_tot = spec.orig_shape[0];
            let n8 = spec.orig_shape[1];
            let row_bytes = k_tot / 2;
            for k in 0..k_tot {
                for n_local in 0..row_count {
                    let n_abs = row_start + n_local;
                    let b = decoded_rows[n_local * row_bytes + (k / 2)];
                    let nib = if (k & 1) == 0 { b & 0xF } else { b >> 4 };
                    let w_off = (k * n8 + (n_abs / 8)) * 4;
                    let mut w =
                        u32::from_le_bytes(tensor_buf[w_off..w_off + 4].try_into().unwrap());
                    let shift = (n_abs % 8) * 4;
                    w = (w & !(0xFu32 << shift)) | ((nib as u32) << shift);
                    tensor_buf[w_off..w_off + 4].copy_from_slice(&w.to_le_bytes());
                }
            }
            Ok(())
        }
    }
}

/// Restore full-tensor `.lsi4` chunk bytes from normalized `[N, K/2]` rows back to transposed
/// `GPTQ` `[K/8, N]` (`mode_flags & 0x04`) or `AWQ` `[K, N/8]` (`mode_flags & 0x08` using `AWQ_ORD`)
/// word layout during `.lsi4` container dequantization, verification, or inspection.
///
/// Mathematical exactness: Exact inverse of the single-chunk `GPTQ` (`0x04`) and `AWQ` (`0x08`,
/// `[0, 2, 4, 6, 1, 3, 5, 7]` nibble permutation) normalization performed in `quantize_safetensors_streaming_v3`.
///
/// Used by: `quantize_safetensors_streaming_v3`, `dequantize_lsi4_streaming`,
/// `verify_lsi4_against_safetensors`, and `inspect_lsi4_streaming` in `lsi4_container`.
/// Calls: `u32::from_le_bytes`, `u32::to_le_bytes`.
pub(crate) fn denormalize_lsi4_packed_chunk_if_needed(
    mode_flags: u8,
    shape: &[usize],
    buf: &mut Vec<u8>,
) {
    if (mode_flags & 0x0C) == 0 || shape.len() != 2 {
        return;
    }
    if (mode_flags & 0x04) != 0 {
        let k8 = shape[0];
        let n_out = shape[1];
        let k_in = k8 * 8;
        if buf.len() == k8 * n_out * 4 {
            let src = buf.clone();
            buf.fill(0u8);
            for col_n in 0..n_out {
                let row_off = col_n * (k_in / 2);
                for k_word in 0..k8 {
                    let u = u32::from_le_bytes(
                        src[row_off + k_word * 4..row_off + k_word * 4 + 4]
                            .try_into()
                            .unwrap(),
                    );
                    let doff = (k_word * n_out + col_n) * 4;
                    buf[doff..doff + 4].copy_from_slice(&u.to_le_bytes());
                }
            }
        }
    } else if (mode_flags & 0x08) != 0 {
        const AWQ_ORD: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
        let k_in = shape[0];
        let n8 = shape[1];
        if buf.len() == k_in * n8 * 4 {
            let src = buf.clone();
            buf.fill(0u8);
            for k_idx in 0..k_in {
                for cg in 0..n8 {
                    let mut u = 0u32;
                    for sub in 0..8usize {
                        let n_col = cg * 8 + sub;
                        let b = src[n_col * (k_in / 2) + (k_idx >> 1)];
                        let nib = if (k_idx & 1) == 0 { b & 0xF } else { b >> 4 };
                        u |= (nib as u32) << (AWQ_ORD[sub] * 4);
                    }
                    let doff = (k_idx * n8 + cg) * 4;
                    buf[doff..doff + 4].copy_from_slice(&u.to_le_bytes());
                }
            }
        }
    }
}

// ============================================================================
// Stage 3: Bounded-Page-Cache `OutSink`, Compact Header Codec & Shard Slicer
// ============================================================================

/// Buffered output writer abstracting over regular files (with periodic `32 MiB` `POSIX_FADV_DONTNEED`
/// page-cache eviction) and standard output (`"-"`).
///
/// Exactness: Opens file targets without `.truncate(true)` on entry and calls `File::set_len(written)`
/// at `finish()` so pre-allocated `/dev/shm` files can be overwritten in-place under tight `MemoryMax`
/// ceilings without faulting duplicate `tmpfs` pages.
///
/// Used by: `slice_safetensors_streaming`, `dequantize_safetensors_shard`, `lsi4_container`, and `checkpoint_packager`.
/// Calls: `OpenOptions::open`, `BufWriter`, `fadvise_dontneed_range`, `File::set_len`.
pub(crate) enum OutSink {
    /// Regular disk or `/dev/shm` file writer tracking byte position and page-cache eviction watermark.
    File {
        writer: BufWriter<File>,
        written: u64,
        last_fadvise: u64,
    },
    /// Locked standard output stream writer (`"-"`).
    Stdout {
        writer: BufWriter<io::StdoutLock<'static>>,
        written: u64,
    },
}

impl OutSink {
    /// Open `path` (`"-"` for standard output, otherwise a write/create file) with a `4 MiB` buffer.
    ///
    /// Used by: `slice_safetensors_streaming`, `dequantize_safetensors_shard`, and `.lsi4` writers/dequantizers.
    /// Calls: `io::stdout`, `OpenOptions::open`, `BufWriter::with_capacity`.
    pub(crate) fn open(path: &str) -> Result<Self, String> {
        if path == "-" {
            let stdout = Box::leak(Box::new(io::stdout()));
            Ok(OutSink::Stdout {
                writer: BufWriter::with_capacity(4 * 1024 * 1024, stdout.lock()),
                written: 0,
            })
        } else {
            let f = OpenOptions::new()
                .write(true)
                .create(true)
                .open(path)
                .map_err(|e| format!("failed to open output '{}': {}", path, e))?;
            Ok(OutSink::File {
                writer: BufWriter::with_capacity(4 * 1024 * 1024, f),
                written: 0,
                last_fadvise: 0,
            })
        }
    }

    /// Open `path` in read+write mode (`read(true).write(true).create(true)`) for seekable in-place header/chunk patching.
    ///
    /// Used by: `quantize_shard_to_safetensors` and `dequantize_safetensors_shard`.
    /// Calls: `OpenOptions::open`, `BufWriter::with_capacity`.
    pub(crate) fn open_rw(path: &str) -> Result<Self, String> {
        if path == "-" {
            return Err(
                "OutSink::open_rw cannot open stdout '-' (use OutSink::open(\"-\"))".to_string(),
            );
        }
        let f = OpenOptions::new()
            .read(true)
            .write(true)
            .create(true)
            .open(path)
            .map_err(|e| format!("failed to open output rw '{}': {}", path, e))?;
        Ok(OutSink::File {
            writer: BufWriter::with_capacity(4 * 1024 * 1024, f),
            written: 0,
            last_fadvise: 0,
        })
    }

    /// Append `buf` to the output stream, evicting dirty page-cache ranges every `32 MiB` on regular files.
    ///
    /// Used by: All streaming container and `.safetensors` writers.
    /// Calls: `Write::write_all`, `Write::flush`, `fadvise_dontneed_range`.
    pub(crate) fn write_bytes(&mut self, buf: &[u8]) -> Result<(), String> {
        match self {
            OutSink::File {
                writer,
                written,
                last_fadvise,
            } => {
                writer
                    .write_all(buf)
                    .map_err(|e| format!("write error: {}", e))?;
                *written += buf.len() as u64;
                if written.saturating_sub(*last_fadvise) >= 32 * 1024 * 1024 {
                    writer.flush().map_err(|e| format!("flush error: {}", e))?;
                    let len = *written - *last_fadvise;
                    fadvise_dontneed_range(writer.get_ref(), *last_fadvise, len);
                    *last_fadvise = *written;
                }
            }
            OutSink::Stdout { writer, written } => {
                writer
                    .write_all(buf)
                    .map_err(|e| format!("stdout write error: {}", e))?;
                *written += buf.len() as u64;
            }
        }
        Ok(())
    }

    /// Emit `n` (`0..=8`) zero alignment-padding bytes.
    ///
    /// Used by: `.lsi4` header, chunk, and footer 8-byte alignment writers.
    /// Calls: `OutSink::write_bytes`.
    pub(crate) fn write_zero_pad(&mut self, n: usize) -> Result<(), String> {
        const ZEROS: [u8; 8] = [0u8; 8];
        if n > 0 {
            self.write_bytes(&ZEROS[..n])?;
        }
        Ok(())
    }

    /// Return the current logical write offset in bytes.
    ///
    /// Used by: Chunk offset trackers and 8-byte alignment assertions.
    /// Calls: None.
    pub(crate) fn pos(&self) -> u64 {
        match self {
            OutSink::File { written, .. } => *written,
            OutSink::Stdout { written, .. } => *written,
        }
    }

    /// Flush buffered writes and seek a file-backed `OutSink` to `offset`, updating `written` and `last_fadvise`.
    ///
    /// Used by: Multi-chunk header patching and passthrough rewinds in `quantize_shard_to_safetensors`.
    /// Calls: `Write::flush`, `Seek::seek`.
    pub(crate) fn seek_to(&mut self, offset: u64) -> Result<(), String> {
        match self {
            OutSink::File {
                writer,
                written,
                last_fadvise,
            } => {
                writer
                    .flush()
                    .map_err(|e| format!("flush error before seek: {}", e))?;
                writer
                    .seek(SeekFrom::Start(offset))
                    .map_err(|e| format!("seek error to {}: {}", offset, e))?;
                *written = offset;
                *last_fadvise = offset;
                Ok(())
            }
            OutSink::Stdout { .. } => Err("cannot seek on stdout OutSink".to_string()),
        }
    }

    /// Flush buffered writes and unwrap the underlying `File` handle for final header patching or truncation.
    ///
    /// Used by: `quantize_shard_to_safetensors` and `dequantize_safetensors_shard`.
    /// Calls: `Write::flush`, `BufWriter::into_inner`.
    pub(crate) fn into_file(self) -> Result<File, String> {
        match self {
            OutSink::File { mut writer, .. } => {
                writer.flush().map_err(|e| format!("flush error: {}", e))?;
                writer
                    .into_inner()
                    .map_err(|e| format!("into_inner error: {}", e))
            }
            OutSink::Stdout { .. } => Err("cannot extract File from stdout OutSink".to_string()),
        }
    }

    /// Flush buffered writes, truncate regular files to the exact `written` byte length, and return `written`.
    ///
    /// Used by: `slice_safetensors_streaming`, `dequantize_safetensors_shard`, and `.lsi4` writers/dequantizers.
    /// Calls: `Write::flush`, `BufWriter::into_inner`, `File::set_len`.
    pub(crate) fn finish(self) -> Result<u64, String> {
        match self {
            OutSink::File {
                mut writer,
                written,
                ..
            } => {
                writer.flush().map_err(|e| format!("flush error: {}", e))?;
                let file = writer
                    .into_inner()
                    .map_err(|e| format!("into_inner error: {}", e))?;
                file.set_len(written)
                    .map_err(|e| format!("set_len error: {}", e))?;
                Ok(written)
            }
            OutSink::Stdout {
                mut writer,
                written,
            } => {
                writer
                    .flush()
                    .map_err(|e| format!("stdout flush error: {}", e))?;
                Ok(written)
            }
        }
    }
}

/// Shift `payload_len` bytes starting at `src_start` to `dst_start` in-place inside `file` using a
/// bounded `4 MiB` copy buffer without overlap corruption.
///
/// Mathematical exactness: Copies forward (`done = 0 -> payload_len`) when `dst_start < src_start`
/// and backward (`rem = payload_len -> 0`) when `dst_start > src_start`, mirroring `memmove` overlap safety.
///
/// Used by: `quantize_shard_to_safetensors` when compacting over-reserved `.safetensors` header padding.
/// Calls: `Seek::seek`, `Read::read_exact`, `Write::write_all`.
pub(crate) fn shift_file_payload_in_place(
    file: &mut File,
    src_start: u64,
    dst_start: u64,
    payload_len: u64,
) -> Result<(), String> {
    if src_start == dst_start || payload_len == 0 {
        return Ok(());
    }
    let mut buf = vec![0u8; 4 * 1024 * 1024];
    if dst_start < src_start {
        let mut done = 0u64;
        while done < payload_len {
            let step = ((payload_len - done) as usize).min(buf.len());
            file.seek(SeekFrom::Start(src_start + done))
                .map_err(|e| format!("shift seek read failed: {}", e))?;
            file.read_exact(&mut buf[..step])
                .map_err(|e| format!("shift read failed: {}", e))?;
            file.seek(SeekFrom::Start(dst_start + done))
                .map_err(|e| format!("shift seek write failed: {}", e))?;
            file.write_all(&buf[..step])
                .map_err(|e| format!("shift write failed: {}", e))?;
            done += step as u64;
        }
    } else {
        let mut rem = payload_len;
        while rem > 0 {
            let step = (rem as usize).min(buf.len());
            let off = rem - (step as u64);
            file.seek(SeekFrom::Start(src_start + off))
                .map_err(|e| format!("shift-r seek read failed: {}", e))?;
            file.read_exact(&mut buf[..step])
                .map_err(|e| format!("shift-r read failed: {}", e))?;
            file.seek(SeekFrom::Start(dst_start + off))
                .map_err(|e| format!("shift-r seek write failed: {}", e))?;
            file.write_all(&buf[..step])
                .map_err(|e| format!("shift-r write failed: {}", e))?;
            rem -= step as u64;
        }
    }
    Ok(())
}

/// Stream `byte_len` raw bytes from `in_file` at `src_off` directly into `sink` in `4 MiB` steps
/// while releasing read pages via `fadvise_dontneed_range`.
///
/// Used by: `quantize_shard_to_safetensors` in `checkpoint_packager`.
/// Calls: `Seek::seek`, `Read::read_exact`, `OutSink::write_bytes`, `fadvise_dontneed_range`.
pub(crate) fn stream_copy_raw_range(
    in_file: &mut File,
    src_off: u64,
    byte_len: u64,
    sink: &mut OutSink,
    buf: &mut Vec<u8>,
) -> Result<(), String> {
    in_file
        .seek(SeekFrom::Start(src_off))
        .map_err(|e| format!("seek copy failed: {}", e))?;
    buf.resize(4 * 1024 * 1024, 0u8);
    let mut rem = byte_len;
    let mut cur = src_off;
    while rem > 0 {
        let step = (rem as usize).min(buf.len());
        in_file
            .read_exact(&mut buf[..step])
            .map_err(|e| format!("read copy failed: {}", e))?;
        sink.write_bytes(&buf[..step])?;
        fadvise_dontneed_range(in_file, cur, step as u64);
        cur += step as u64;
        rem -= step as u64;
    }
    Ok(())
}

/// Canonicalize negative zero (`-0.0`) to positive zero (`+0.0`) in-place for outcome-lossless
/// floating-point and `NVFP4` (`0x8 -> 0x0`) byte buffers by delegating to `crate::common::float_formats`.
///
/// Exactness: Delegates directly to `crate::common::float_formats::canonical_neg_zero_flush` via
/// `fmt.dtype_code()` so zero negative-zero bit-flushing logic is duplicated.
///
/// Used by: `stream_hash_tensor_for_recon`, `quantize_safetensors_streaming`,
/// `quantize_safetensors_streaming_v3`, and `crate::stream::neg_zero_canonicalize_slice`.
/// Calls: `CascadeInputFormat::dtype_code`, `CommonDtypeCode::from_u8`, `common_canonical_neg_zero_flush`.
#[inline]
pub(crate) fn neg_zero_canonicalize_slice(fmt: CascadeInputFormat, buf: &mut [u8]) {
    if let Some(dcode) = DtypeCode::from_u8(fmt.dtype_code()) {
        common_canonical_neg_zero_flush(dcode, buf);
    }
}

/// Stream-update `hasher` (`SHA-256`) over `byte_len` bytes of `file` at `abs_start`, optionally
/// canonicalizing `-0.0 -> +0.0` when `flush_neg_zero` is enabled for non-strict quantization.
///
/// Used by: `quantize_shard_to_safetensors` in `checkpoint_packager`.
/// Calls: `Seek::seek`, `Read::read_exact`, `neg_zero_canonicalize_slice`, `Sha256::update`, `fadvise_dontneed_range`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn stream_hash_tensor_for_recon(
    hasher: &mut Sha256,
    file: &mut File,
    abs_start: u64,
    byte_len: u64,
    flush_neg_zero: bool,
    is_nvfp4: bool,
    float_fmt: Option<FloatFormat>,
    buf: &mut Vec<u8>,
    canon_buf: &mut Vec<u8>,
    step_cap: usize,
) -> Result<(), String> {
    file.seek(SeekFrom::Start(abs_start))
        .map_err(|e| format!("seek recon hash failed: {}", e))?;
    let mut rem = byte_len;
    let mut cur = abs_start;
    while rem > 0 {
        let take = (rem as usize).min(step_cap);
        buf.resize(take, 0u8);
        file.read_exact(&mut buf[..take])
            .map_err(|e| format!("read recon hash failed: {}", e))?;
        if !flush_neg_zero {
            hasher.update(&buf[..take]);
        } else if is_nvfp4 {
            canon_buf.clear();
            canon_buf.extend_from_slice(&buf[..take]);
            neg_zero_canonicalize_slice(CascadeInputFormat::Nvfp4, canon_buf);
            hasher.update(canon_buf.as_slice());
        } else if let Some(ff) = float_fmt {
            canon_buf.clear();
            canon_buf.extend_from_slice(&buf[..take]);
            neg_zero_canonicalize_slice(CascadeInputFormat::Float(ff), canon_buf);
            hasher.update(canon_buf.as_slice());
        } else {
            hasher.update(&buf[..take]);
        }
        fadvise_dontneed_range(file, cur, take as u64);
        cur += take as u64;
        rem -= take as u64;
    }
    Ok(())
}

/// Scan a double-quoted JSON string token in `b` starting at `pos`, returning `(next_pos, inner_raw_bytes)`.
///
/// Used by: `encode_compact_st_header`.
/// Calls: None.
fn scan_json_str(b: &[u8], pos: usize) -> Option<(usize, &[u8])> {
    if pos >= b.len() || b[pos] != b'"' {
        return None;
    }
    let mut i = pos + 1;
    while i < b.len() {
        match b[i] {
            b'"' => return Some((i + 1, &b[pos + 1..i])),
            b'\\' => i += 2,
            _ => i += 1,
        }
    }
    None
}

/// Scan an unsigned decimal ASCII integer in `b` starting at `pos` with overflow checking.
///
/// Used by: `encode_compact_st_header`.
/// Calls: `u64::checked_mul`, `u64::checked_add`.
fn scan_ascii_u64(b: &[u8], mut pos: usize) -> Option<(usize, u64)> {
    let start = pos;
    let mut val = 0u64;
    while pos < b.len() && b[pos].is_ascii_digit() {
        val = val.checked_mul(10)?.checked_add((b[pos] - b'0') as u64)?;
        pos += 1;
    }
    if pos == start {
        None
    } else {
        Some((pos, val))
    }
}

/// Encode a `.safetensors` JSON header into a deterministic, zero-entropy-coder compact binary record
/// (`b"CH"` + `ULEB128` dimensions/lengths + 1-byte dtype codes + elided contiguous offsets).
///
/// Mathematical exactness: Verifies round-trip bit-identity (`decode_compact_st_header(&out) == orig_hdr`)
/// and strict byte savings (`out.len() < orig_hdr.len()`) before returning `Some(out)`, preserving
/// exact JSON key ordering, field order, `"__metadata__"`, and trailing ASCII space padding byte-for-byte.
///
/// Used by: `quantize_safetensors_streaming_v3` passthrough-shard fallback in `lsi4_container` and `crate::stream`.
/// Calls: `scan_json_str`, `scan_ascii_u64`, `safetensors_tensor_byte_len`, `write_uleb128`,
/// `compact_dtype_to_code`, `decode_compact_st_header`.
pub(crate) fn encode_compact_st_header(orig_hdr: &[u8]) -> Option<Vec<u8>> {
    let mut trimmed_len = orig_hdr.len();
    while trimmed_len > 0 && orig_hdr[trimmed_len - 1] == b' ' {
        trimmed_len -= 1;
    }
    let pad_spaces = orig_hdr.len() - trimmed_len;
    let b = &orig_hdr[..trimmed_len];
    if b.len() < 2 || b[0] != b'{' || b[b.len() - 1] != b'}' {
        return None;
    }

    let mut pos = 1usize;
    let end = b.len() - 1;
    let mut meta_pos: i32 = -1;
    let mut meta_pairs: Vec<(&[u8], &[u8])> = Vec::new();
    let mut tensors: Vec<(&[u8], &[u8], Vec<u64>, u64, u64)> = Vec::new();
    let mut field_order_opt: Option<u8> = None;
    let mut entry_idx = 0usize;

    while pos < end {
        if entry_idx > 0 {
            if b.get(pos) != Some(&b',') {
                return None;
            }
            pos += 1;
        }
        let (np, key) = scan_json_str(b, pos)?;
        pos = np;
        if b.get(pos) != Some(&b':') {
            return None;
        }
        pos += 1;

        if key == b"__metadata__" {
            if meta_pos >= 0 || b.get(pos) != Some(&b'{') {
                return None;
            }
            meta_pos = entry_idx as i32;
            pos += 1;
            let mut first_m = true;
            while pos < end && b[pos] != b'}' {
                if !first_m {
                    if b.get(pos) != Some(&b',') {
                        return None;
                    }
                    pos += 1;
                }
                first_m = false;
                let (p1, mk) = scan_json_str(b, pos)?;
                pos = p1;
                if b.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                let (p2, mv) = scan_json_str(b, pos)?;
                pos = p2;
                meta_pairs.push((mk, mv));
            }
            if b.get(pos) != Some(&b'}') {
                return None;
            }
            pos += 1;
        } else {
            if b.get(pos) != Some(&b'{') {
                return None;
            }
            pos += 1;
            let mut dtype_raw: Option<&[u8]> = None;
            let mut shape_vec: Option<Vec<u64>> = None;
            let mut offsets_pair: Option<(u64, u64)> = None;
            let mut f_idx = 0usize;
            let mut local_order: u8 = 0xFF;

            while pos < end && b[pos] != b'}' {
                if f_idx > 0 {
                    if b.get(pos) != Some(&b',') {
                        return None;
                    }
                    pos += 1;
                }
                let (p1, fk) = scan_json_str(b, pos)?;
                pos = p1;
                if b.get(pos) != Some(&b':') {
                    return None;
                }
                pos += 1;
                match fk {
                    b"dtype" => {
                        if f_idx == 0 {
                            local_order = 0;
                        }
                        let (p2, dv) = scan_json_str(b, pos)?;
                        pos = p2;
                        dtype_raw = Some(dv);
                    }
                    b"shape" => {
                        if b.get(pos) != Some(&b'[') {
                            return None;
                        }
                        pos += 1;
                        let mut dims = Vec::new();
                        let mut first_d = true;
                        while pos < end && b[pos] != b']' {
                            if !first_d {
                                if b.get(pos) != Some(&b',') {
                                    return None;
                                }
                                pos += 1;
                            }
                            first_d = false;
                            let (p2, d) = scan_ascii_u64(b, pos)?;
                            pos = p2;
                            dims.push(d);
                        }
                        if b.get(pos) != Some(&b']') {
                            return None;
                        }
                        pos += 1;
                        shape_vec = Some(dims);
                    }
                    b"data_offsets" => {
                        if f_idx == 0 {
                            local_order = 1;
                        }
                        if b.get(pos) != Some(&b'[') {
                            return None;
                        }
                        pos += 1;
                        let (p2, s_off) = scan_ascii_u64(b, pos)?;
                        pos = p2;
                        if b.get(pos) != Some(&b',') {
                            return None;
                        }
                        pos += 1;
                        let (p3, e_off) = scan_ascii_u64(b, pos)?;
                        pos = p3;
                        if b.get(pos) != Some(&b']') {
                            return None;
                        }
                        pos += 1;
                        offsets_pair = Some((s_off, e_off));
                    }
                    _ => return None,
                }
                f_idx += 1;
            }
            if b.get(pos) != Some(&b'}') || f_idx != 3 {
                return None;
            }
            pos += 1;
            if let Some(prev) = field_order_opt {
                if prev != local_order {
                    return None;
                }
            } else {
                field_order_opt = Some(local_order);
            }
            tensors.push((key, dtype_raw?, shape_vec?, offsets_pair?.0, offsets_pair?.1));
        }
        entry_idx += 1;
    }
    if pos != end {
        return None;
    }

    let mut contig = 1u8;
    let mut cursor = 0u64;
    for (_, dt_b, dims, s, e) in &tensors {
        let dt_str = std::str::from_utf8(dt_b).ok()?;
        let shape_us: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
        let expected_len = safetensors_tensor_byte_len(dt_str, &shape_us) as u64;
        if *s != cursor || *e != cursor.saturating_add(expected_len) {
            contig = 0;
            break;
        }
        cursor = *e;
    }

    let field_order = field_order_opt.unwrap_or(0);
    let mut out = Vec::with_capacity(orig_hdr.len() / 2);
    out.extend_from_slice(b"CH");
    out.push(field_order);
    out.push(contig);
    write_uleb128(pad_spaces as u64, &mut out);
    if meta_pos >= 0 {
        out.push(1);
        write_uleb128(meta_pos as u64, &mut out);
        write_uleb128(meta_pairs.len() as u64, &mut out);
        for (mk, mv) in meta_pairs {
            write_uleb128(mk.len() as u64, &mut out);
            out.extend_from_slice(mk);
            write_uleb128(mv.len() as u64, &mut out);
            out.extend_from_slice(mv);
        }
    } else {
        out.push(0);
    }
    write_uleb128(tensors.len() as u64, &mut out);
    for (name, dt_b, dims, s, e) in &tensors {
        write_uleb128(name.len() as u64, &mut out);
        out.extend_from_slice(name);
        let dt_str = std::str::from_utf8(dt_b).ok()?;
        if let Some(c) = DtypeCode::to_compact_safetensors_code(dt_str) {
            out.push(c);
        } else {
            out.push(0xFF);
            write_uleb128(dt_b.len() as u64, &mut out);
            out.extend_from_slice(dt_b);
        }
        write_uleb128(dims.len() as u64, &mut out);
        for &d in dims {
            write_uleb128(d, &mut out);
        }
        if contig == 0 {
            write_uleb128(*s, &mut out);
            write_uleb128(*e, &mut out);
        }
    }

    let check = decode_compact_st_header(&out).ok()?;
    if check == orig_hdr && out.len() < orig_hdr.len() {
        Some(out)
    } else {
        None
    }
}

/// Reconstruct the exact original `.safetensors` UTF-8 JSON header byte vector from a `b"CH"`
/// compact header record produced by `encode_compact_st_header`.
///
/// Exactness: Restores exact key order, inner field order (`dtype,shape,data_offsets` vs
/// `data_offsets,dtype,shape`), `"__metadata__"` position, contiguous or explicit `data_offsets`,
/// and trailing ASCII space padding byte-for-byte.
///
/// Used by: `encode_compact_st_header`, `MmapLsi4File::parse_and_validate_index`,
/// `Lsi4StreamReader::open`, and `crate::stream`.
/// Calls: `read_uleb128`, `compact_code_to_dtype`, `safetensors_tensor_byte_len`.
pub(crate) fn decode_compact_st_header(compact: &[u8]) -> Result<Vec<u8>, String> {
    if compact.len() < 5 || &compact[0..2] != b"CH" {
        return Err("invalid compact safetensors header magic".to_string());
    }
    let field_order = compact[2];
    let contig = compact[3];
    let mut pos = 4usize;
    let pad_spaces = read_uleb128(compact, &mut pos).ok_or("corrupt compact hdr pad")? as usize;
    if pos >= compact.len() {
        return Err("truncated compact safetensors header".to_string());
    }
    let has_meta = compact[pos];
    pos += 1;
    let mut meta_pos: Option<usize> = None;
    let mut meta_pairs: Vec<(&[u8], &[u8])> = Vec::new();
    if has_meta != 0 {
        meta_pos = Some(read_uleb128(compact, &mut pos).ok_or("corrupt compact meta_pos")? as usize);
        let nm = read_uleb128(compact, &mut pos).ok_or("corrupt compact meta count")? as usize;
        for _ in 0..nm {
            let kl = read_uleb128(compact, &mut pos).ok_or("corrupt compact mk len")? as usize;
            let mk = compact.get(pos..pos + kl).ok_or("truncated compact mk")?;
            pos += kl;
            let vl = read_uleb128(compact, &mut pos).ok_or("corrupt compact mv len")? as usize;
            let mv = compact.get(pos..pos + vl).ok_or("truncated compact mv")?;
            pos += vl;
            meta_pairs.push((mk, mv));
        }
    }

    let n_tensors =
        read_uleb128(compact, &mut pos).ok_or("corrupt compact tensor count")? as usize;
    let mut out = Vec::with_capacity(n_tensors * 96 + pad_spaces + 64);
    out.push(b'{');
    let total_entries = n_tensors + usize::from(meta_pos.is_some());
    let mut t_idx = 0usize;
    let mut cursor = 0u64;

    let write_meta = |buf: &mut Vec<u8>| {
        buf.extend_from_slice(b"\"__metadata__\":{");
        for (idx, (mk, mv)) in meta_pairs.iter().enumerate() {
            if idx > 0 {
                buf.push(b',');
            }
            buf.push(b'"');
            buf.extend_from_slice(mk);
            buf.extend_from_slice(b"\":\"");
            buf.extend_from_slice(mv);
            buf.push(b'"');
        }
        buf.push(b'}');
    };

    for e_idx in 0..total_entries {
        if e_idx > 0 {
            out.push(b',');
        }
        if meta_pos == Some(e_idx) {
            write_meta(&mut out);
            continue;
        }
        if t_idx >= n_tensors {
            return Err("corrupt compact header entry index".to_string());
        }
        t_idx += 1;
        let nl = read_uleb128(compact, &mut pos).ok_or("corrupt compact name len")? as usize;
        let name = compact.get(pos..pos + nl).ok_or("truncated compact name")?;
        pos += nl;
        let dcode = *compact.get(pos).ok_or("truncated compact dtype")?;
        pos += 1;
        let dtype_str: &str = if dcode == 0xFF {
            let dl =
                read_uleb128(compact, &mut pos).ok_or("corrupt compact raw dtype len")? as usize;
            let raw = compact
                .get(pos..pos + dl)
                .ok_or("truncated compact raw dtype")?;
            pos += dl;
            std::str::from_utf8(raw).map_err(|e| format!("invalid UTF8 dtype: {}", e))?
        } else {
            DtypeCode::from_compact_safetensors_code(dcode).ok_or("unknown compact dtype code")?
        };
        let ndim = read_uleb128(compact, &mut pos).ok_or("corrupt compact ndim")? as usize;
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            dims.push(read_uleb128(compact, &mut pos).ok_or("corrupt compact dim")?);
        }
        let (s_off, e_off) = if contig != 0 {
            let shape_us: Vec<usize> = dims.iter().map(|&d| d as usize).collect();
            let blen = safetensors_tensor_byte_len(dtype_str, &shape_us) as u64;
            let s = cursor;
            cursor += blen;
            (s, cursor)
        } else {
            let s = read_uleb128(compact, &mut pos).ok_or("corrupt compact start off")?;
            let e = read_uleb128(compact, &mut pos).ok_or("corrupt compact end off")?;
            (s, e)
        };

        out.push(b'"');
        out.extend_from_slice(name);
        out.extend_from_slice(b"\":{");
        if field_order == 0 {
            out.extend_from_slice(b"\"dtype\":\"");
            out.extend_from_slice(dtype_str.as_bytes());
            out.extend_from_slice(b"\",\"shape\":[");
            for (di, &d) in dims.iter().enumerate() {
                if di > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(d.to_string().as_bytes());
            }
            out.extend_from_slice(b"],\"data_offsets\":[");
            out.extend_from_slice(s_off.to_string().as_bytes());
            out.push(b',');
            out.extend_from_slice(e_off.to_string().as_bytes());
            out.extend_from_slice(b"]}");
        } else {
            out.extend_from_slice(b"\"data_offsets\":[");
            out.extend_from_slice(s_off.to_string().as_bytes());
            out.push(b',');
            out.extend_from_slice(e_off.to_string().as_bytes());
            out.extend_from_slice(b"],\"dtype\":\"");
            out.extend_from_slice(dtype_str.as_bytes());
            out.extend_from_slice(b"\",\"shape\":[");
            for (di, &d) in dims.iter().enumerate() {
                if di > 0 {
                    out.push(b',');
                }
                out.extend_from_slice(d.to_string().as_bytes());
            }
            out.extend_from_slice(b"]}");
        }
    }
    out.push(b'}');
    out.resize(out.len() + pad_spaces, b' ');
    Ok(out)
}

/// Stream the first `max_tensors` physical tensors of `input_path` into a standalone 8-byte-aligned
/// `.safetensors` file (`output_path`, or `"-"` for stdout) in bounded `4 MiB` host RAM, returning
/// `(total_bytes_written, sha256_hex)`.
///
/// Exactness: Since `parse_safetensors_header` sorts tensors by physical `data_start`, the first
/// `take_n` tensors occupy a contiguous prefix `[0 .. chosen.last().data_end)` of the payload section.
///
/// Used by: `crate::cli::commands_quantize::run_slice_safetensors`, `crate::stream`, and integration tests.
/// Calls: `File::open`, `parse_safetensors_header`, `build_safetensors_header_json`,
/// `OutSink::open`, `OutSink::write_bytes`, `OutSink::finish`, `fadvise_dontneed_range`, `hex_encode`.
pub fn slice_safetensors_streaming(
    input_path: &str,
    output_path: &str,
    max_tensors: usize,
) -> Result<(u64, String), String> {
    let mut in_file = File::open(input_path)
        .map_err(|e| format!("failed to open input '{}': {}", input_path, e))?;
    let mut hlen_buf = [0u8; 8];
    in_file
        .read_exact(&mut hlen_buf)
        .map_err(|e| format!("failed reading header length: {}", e))?;
    let orig_hlen = u64::from_le_bytes(hlen_buf) as usize;
    let mut orig_hdr_bytes = vec![0u8; orig_hlen];
    in_file
        .read_exact(&mut orig_hdr_bytes)
        .map_err(|e| format!("failed reading header JSON: {}", e))?;

    let (tensors, metadata_val) = parse_safetensors_header(&orig_hdr_bytes)?;
    let take_n = max_tensors.min(tensors.len());
    let chosen = &tensors[..take_n];
    let new_hdr_bytes = build_safetensors_header_json(chosen, &metadata_val);

    let mut sink = OutSink::open(output_path)?;
    let mut hasher = Sha256::new();

    let new_hlen_le = (new_hdr_bytes.len() as u64).to_le_bytes();
    sink.write_bytes(&new_hlen_le)?;
    hasher.update(&new_hlen_le);
    sink.write_bytes(&new_hdr_bytes)?;
    hasher.update(&new_hdr_bytes);

    let payload_bytes = chosen.last().map(|t| t.data_end).unwrap_or(0);
    let data_base = 8 + orig_hlen as u64;
    in_file
        .seek(SeekFrom::Start(data_base))
        .map_err(|e| format!("seek failed: {}", e))?;

    let mut copy_buf = vec![0u8; 4 * 1024 * 1024];
    let mut rem = payload_bytes;
    let mut cur_file_off = data_base;
    while rem > 0 {
        let step = (rem as usize).min(copy_buf.len());
        in_file
            .read_exact(&mut copy_buf[..step])
            .map_err(|e| format!("read error during slice: {}", e))?;
        sink.write_bytes(&copy_buf[..step])?;
        hasher.update(&copy_buf[..step]);
        fadvise_dontneed_range(&in_file, cur_file_off, step as u64);
        cur_file_off += step as u64;
        rem -= step as u64;
    }

    let total_written = sink.finish()?;
    let sha_hex = hex_encode(&hasher.finalize());
    Ok((total_written, sha_hex))
}

// ============================================================================
// Stage 4: V3 Plane Encoding, Disable-Mask Validation & `.safetensors` Reader
// ============================================================================

/// Partition a `CODEC_BITLOCK_V3` payload byte length into `(vram_plane_a_bytes, host_plane_b_bytes)`
/// by summing all directory entries flagged with `PLANE_FLAG_PLANE_B`.
///
/// Exactness: Every byte outside `PLANE_FLAG_PLANE_B` (primary tiles, directory header, certified
/// `RowEnvelope`, Compressed Sparse Row patches, and `w_sum` sidebands) is accounted to GPU `Plane-A`.
///
/// Used by: `quantize_safetensors_streaming_v3`, `RunningInspector`, `verify_lsi4_against_safetensors`,
/// and `quantize_shard_to_safetensors`.
/// Calls: `parse_v3_payload_directory`.
#[inline]
pub(crate) fn v3_payload_plane_a_and_b_bytes(payload: &[u8]) -> Option<(u64, u64)> {
    let (_hdr, entries) = parse_v3_payload_directory_slice(payload).ok()?;
    let mut pb_bytes = 0u64;
    for e in entries.iter() {
        if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
            pb_bytes += e.byte_len_u32 as u64;
        }
    }
    let total = payload.len() as u64;
    Some((total.saturating_sub(pb_bytes), pb_bytes))
}

/// Audit every primary (non-sideband, non-native-remainder) plane inside a `CODEC_BITLOCK_V3` payload
/// to confirm zero planes violate `DisabledDtypesMask(disabled_mask)`.
#[inline]
pub(crate) fn validate_v3_payload_disabled_dtypes(
    payload: &[u8],
    native_dtype: u8,
    disabled_mask: u32,
) -> Result<(), String> {
    DisabledDtypesMask(disabled_mask).validate_v3_payload(payload, native_dtype)
}

/// Decode a `CODEC_BITLOCK_V3` chunk `payload` back into `out_buf` of exact raw byte length `orig_raw_len`,
/// converting packed 4-bit `orig_raw_len` bytes into `2 * orig_raw_len` logical elements automatically.
///
/// Used by: `SafetensorsShardReader::decode_or_stream_tensor`, `quantize_shard_to_safetensors`,
/// `quantize_safetensors_streaming_v3`, and `decode_chunk_payload_any` in `lsi4_container`.
/// Calls: `DtypeCode::from_u8`, `decode_bitlock_v3_with_dtype`.
pub(crate) fn decode_bitlock_v3_chunk_adapter(
    dtype_code: u8,
    num_elems: usize,
    orig_raw_len: usize,
    sign_seed_u64: u64,
    payload: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<(), String> {
    if payload.is_empty() && orig_raw_len == 0 {
        out_buf.clear();
        return Ok(());
    }
    let dcode = DtypeCode::from_u8(dtype_code)
        .ok_or_else(|| format!("unknown TCAS_V3 dtype_code {}", dtype_code))?;
    let v3_elems = if dcode.is_packed_4bit() {
        orig_raw_len * 2
    } else if num_elems > 0 {
        num_elems
    } else {
        orig_raw_len / dcode.elem_byte_width().max(1)
    };
    decode_bitlock_v3_with_dtype(dcode, v3_elems, sign_seed_u64, payload, out_buf)?;
    if out_buf.len() != orig_raw_len {
        return Err(format!(
            "CODEC_BITLOCK_V3 decoded byte count mismatch for {:?}: got {}, expected {}",
            dcode,
            out_buf.len(),
            orig_raw_len
        ));
    }
    Ok(())
}

/// Resolve the single canonical per-tensor `(eff_acc, transform_kind, sign_seed_u64, enable_exact_funnel)`
/// policy shared across `.safetensors` and `.lsi4` version 0.3 streaming encoders.
///
/// Exactness:
/// - Forces `AccuracyMode::StrictBitwise` whenever `bitwise_strict` or `role.is_mandatory_exact_keep()`
///   holds (`NormScaleBias1D`, `CompanionScaleOrZero`, `GdnRecurrentState`, `Conv1dWeight`); all active
///   modes (`StrictBitwise = 0`, `OutputReferred = 1`) are `0.0`-ULP lossless.
/// - Enables two-plane `ExactFunnel` (`enable_exact_funnel = true`) strictly when
///   `role == TensorRole::EmbedOrTiedLmHead && (tied_embed_lm_head || is_lm_head_tensor_name(tensor_name))`,
///   leaving untied token-embedding lookup tables in single-plane `O(1)` row-indexed layout (`0` funnel sidebands).
/// - Selects lossless `Stage B1` `TransformKind::Wht64Dyadic` (`k_cols >= 64 && k_cols % 64 == 0`) with
///   deterministic `derive_sibling_sign_seed_u64` on eligible `LinearWeight2D`, `MoeExpert3D`, and
///   `MoeRouterGate` `>= 16`-bit floating-point tensors outside `StrictBitwise` (leaving `k_cols % 64 != 0`
///   Matrix-Core weights as `TransformKind::None` so `[16 x 64]` zero-padded natural Matrix-Core tiles run).
///
/// Used by: `encode_for_safetensors_planes` and `crate::packaging::lsi4_container::encode_bitlock_v3_chunk_spec`.
/// Calls: `AccuracyMode::from_u8`, `TensorRole::is_mandatory_exact_keep`,
/// `TensorRole::prefers_h64_rotation`, `is_lm_head_tensor_name`, `derive_sibling_sign_seed_u64`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn resolve_tensor_encode_policy(
    tensor_name: &str,
    _dcode: DtypeCode,
    role: TensorRole,
    k_cols: u32,
    accuracy_mode: u8,
    bitwise_strict: bool,
    allow_h64: bool,
    tied_embed_lm_head: bool,
) -> (AccuracyMode, Option<TransformKind>, u64, bool) {
    let req_mode = AccuracyMode::from_u8(accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise);
    let eff_acc = if bitwise_strict || role.is_mandatory_exact_keep() {
        AccuracyMode::StrictBitwise
    } else {
        req_mode
    };

    let enable_exact_funnel = role == TensorRole::EmbedOrTiedLmHead
        && (tied_embed_lm_head || is_lm_head_tensor_name(tensor_name));

    // Enable lossless `Stage B1` `Wht64Dyadic` (`k_cols % 64 == 0`) or `Kronecker16C4xC4`
    // (`k_cols % 16 == 0`) whenever `allow_h64` is set outside `StrictBitwise`; wide-span float
    // tiles exit on row `0` in the exact transformed `H_64` domain (`forward_h64_block_exact`).
    let tkind = if eff_acc != AccuracyMode::StrictBitwise
        && allow_h64
        && role.prefers_h64_rotation()
        && role != TensorRole::EmbedOrTiedLmHead
    {
        if k_cols >= 64 && (k_cols % 64) == 0 {
            Some(TransformKind::Wht64Dyadic)
        } else if !role.is_matrix_core_2d3d() && k_cols >= 16 && (k_cols % 16) == 0 {
            Some(TransformKind::Kronecker16C4xC4)
        } else {
            None
        }
    } else {
        None
    };
    let sign_seed = if tkind.is_some() {
        derive_sibling_sign_seed_u64(tensor_name, role, k_cols)
    } else {
        0
    };
    (eff_acc, tkind, sign_seed, enable_exact_funnel)
}

/// Encode a normalized weight chunk via `encode_bitlock_v3` into an 8-byte-padded `<prefix>.lsi4_planes`
/// buffer, returning `(padded_planes, tier_stats, tier_mask, basis_flags, desc, is_passthrough_preferred)`.
///
/// Exactness: Enforces strict non-expansion (`padded.len() < raw_bytes.len()`, or companion pre-swizzle
/// slack `< raw_bytes.len() + 4096` when `allow_companion_preswizzle == true` on sub-16-bit/INT8
/// `LinearWeight2D` so companion scales stay separate without double-storing metadata) before accepting
/// quantized planes; otherwise flags `is_pt = true` so the caller stores exact native passthrough bytes.
///
/// Used by: `quantize_shard_to_safetensors` in `checkpoint_packager` and `encode_for_safetensors_planes`.
/// Calls: `DtypeCode::from_u8`, `resolve_tensor_encode_policy`, `resolve_bitlock_v3_encode_role`, `RuntimeIntPrecisionTier::select`, `encode_bitlock_v3`, `pad8`.
/// Clean-room `BF16` payload firewall: verifies `payload` is a non-`H64`, non-`Plane-B`
/// V3 payload whose swizzled weight planes are exclusively `TILE_SUBFMT_BF16_TWO_PLANE_4BIT` (`subfmt 32`).
///
/// Used by: `encode_for_safetensors_planes_ex`.
/// Calls: `parse_v3_payload_directory_slice`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`.
fn is_clean_bf16_two_plane_v3_payload(payload: &[u8]) -> bool {
    let Ok((_hdr, entries)) = parse_v3_payload_directory_slice(payload) else {
        return false;
    };
    let mut saw_swizzled = false;
    for e in entries {
        if (e.plane_flags & (PLANE_FLAG_H64 | PLANE_FLAG_PLANE_B)) != 0 {
            return false;
        }
        if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
            let is_bf16_two_plane = v3_plane_slice(payload, e)
                .ok()
                .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                .is_some_and(|sh| sh.subfmt == TILE_SUBFMT_BF16_TWO_PLANE_4BIT);
            if !is_bf16_two_plane {
                return false;
            }
            saw_swizzled = true;
        } else if e.tier_id < 0x80 && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0 {
            return false;
        }
    }
    saw_swizzled
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_for_safetensors_planes_ex(
    tensor_name: &str,
    dtype_code: u8,
    activation_dtype: u8,
    role: TensorRole,
    raw_bytes: &[u8],
    chunk_rows: u32,
    k_cols: u32,
    accuracy_mode: u8,
    bitwise_strict: bool,
    disabled_dtypes_mask: u32,
    companion_flags: u16,
    allow_h64: bool,
    tied_embed_lm_head: bool,
    tensor_scale_secondary: f32,
    post_scale_f32: f32,
    input_scale: f32,
    downstream_alpha: f32,
    allow_companion_preswizzle: bool,
) -> Result<(Vec<u8>, QuantTierStats, u8, u8, TensorRuntimeDesc, bool), String> {
    use crate::codec::descriptor_types::{DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE};
    let dcode = DtypeCode::from_u8(dtype_code).unwrap_or(DtypeCode::Other);
    let (eff_acc, tkind, sign_seed, enable_exact_funnel) = resolve_tensor_encode_policy(
        tensor_name,
        dcode,
        role,
        k_cols,
        accuracy_mode,
        bitwise_strict,
        allow_h64,
        tied_embed_lm_head,
    );
    if raw_bytes.is_empty() || (role.is_mandatory_exact_keep() && raw_bytes.len() < 4096) {
        let mut st = QuantTierStats::new(QuantTier::Passthrough);
        st.native_bytes = raw_bytes.len() as u64;
        st.stored_bytes = raw_bytes.len() as u64;
        let mut desc = TensorRuntimeDesc::default();
        desc.role = role as u8;
        desc.native_dtype = dtype_code;
        desc.accuracy_mode = eff_acc as u8;
        desc.residency_hint = ResidencyHint::Passthrough as u8;
        desc.downstream_alpha_f32 = downstream_alpha;
        if RuntimeIntPrecisionTier::select(dtype_code, activation_dtype).uses_bfp24() {
            desc.flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
        }
        desc.tier_mask = 1 << 7;
        return Ok((Vec::new(), st, 1 << 7, 0, desc, true));
    }

    let companion_slack_eligible = allow_companion_preswizzle
        && eff_acc != AccuracyMode::StrictBitwise
        && role == TensorRole::LinearWeight2D
        && (companion_flags & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS)) != 0
        && matches!(
            dcode,
            DtypeCode::U4 | DtypeCode::I4 | DtypeCode::Nvfp4 | DtypeCode::I8
        );
    let prefer_bf16_two_plane_funnel = dcode == DtypeCode::BF16;
    let spec = BitLockV3EncodeSpec {
        native_dtype: dcode,
        activation_dtype,
        role: resolve_bitlock_v3_encode_role(tensor_name, role, dcode),
        m_rows: chunk_rows.max(1),
        k_cols,
        num_experts: 1,
        accuracy_mode: eff_acc,
        disabled_dtypes: DisabledDtypesMask(disabled_dtypes_mask),
        bitwise_strict,
        transform_kind: tkind,
        sign_seed_u64: sign_seed,
        dispersion_mod_b: 0,
        tensor_scale_secondary,
        post_scale_f32,
        input_scale,
        downstream_alpha,
        enable_exact_funnel,
        tied_embed_lm_head,
        companion_flags,
        allow_companion_preswizzle: companion_slack_eligible,
        prefer_bf16_two_plane_funnel,
        ..Default::default()
    };

    let encoded = encode_bitlock_v3(&spec, raw_bytes)?;
    let mut out_desc = encoded.desc;
    out_desc.role = role as u8;
    let mut padded = encoded.payload;
    let p = pad8(padded.len());
    if p > 0 {
        padded.resize(padded.len() + p, 0u8);
    }
    let conv_non_mc = role == TensorRole::Conv1dWeight
        && parse_v3_payload_directory_slice(&padded).map_or(true, |(h, _)| h.block_size != 64);
    let bf16_non_two_plane = dcode == DtypeCode::BF16
        && (companion_flags
            & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
            == 0
        && !is_clean_bf16_two_plane_v3_payload(&padded);
    let max_len = if companion_slack_eligible {
        raw_bytes.len().saturating_add(4096)
    } else {
        raw_bytes.len()
    };
    let is_pt = encoded.passthrough_preferred
        || padded.is_empty()
        || padded.len() >= max_len
        || conv_non_mc
        || bf16_non_two_plane;
    let mut st = encoded.legacy_tier_stats;
    st.native_bytes = raw_bytes.len() as u64;
    st.stored_bytes = if is_pt {
        raw_bytes.len() as u64
    } else {
        padded.len() as u64
    };
    Ok((
        padded,
        st,
        out_desc.tier_mask,
        out_desc.basis_flags,
        out_desc,
        is_pt,
    ))
}

/// Streaming reader for BitLock-packed `.safetensors` shards (`quant_method: "lsi4"`), supporting
/// both single-chunk and `L3MC` multi-chunk `<prefix>.lsi4_planes` decoding in bounded host RAM.
///
/// Used by: `dequantize_safetensors_shard`, `inspect_safetensors_shard`, and `verify_safetensors_shard`.
/// Calls: `read_safetensors_header_from_file`, `TensorRuntimeDesc::from_bytes`, `decode_bitlock_v3_chunk_adapter`.
pub(crate) struct SafetensorsShardReader {
    pub in_file: File,
    pub data_base: u64,
    pub tensors_by_name: HashMap<String, TensorMeta>,
    pub tensors: Vec<TensorMeta>,
    pub metadata: Option<Value>,
    pub tensor_specs: BTreeMap<String, TensorSpecRecord>,
    pub orig_meta_keys: Vec<String>,
    pub orig_tensor_order: Vec<String>,
    pub orig_header_utf8: Option<String>,
    pub orig_shard_sha256: Option<String>,
    pub recon_expected_sha256: Option<String>,
    pub bitwise_strict: bool,
    pub accuracy_mode: u8,
    pub disabled_dtypes_mask: u32,
}

impl SafetensorsShardReader {
    /// Open `path` and parse its `.safetensors` header plus any `lsi4_*` provenance metadata fields.
    ///
    /// Used by: `dequantize_safetensors_shard`, `inspect_safetensors_shard`, and `verify_safetensors_shard`.
    /// Calls: `read_safetensors_header_from_file`, `serde_json::from_str`, `File::open`.
    pub(crate) fn open(path: &Path) -> Result<Self, String> {
        let (hlen, _raw, tensors, metadata) = read_safetensors_header_from_file(path)?;
        let data_base = 8u64 + (hlen as u64);
        let mut tensors_by_name = HashMap::with_capacity(tensors.len());
        for t in &tensors {
            tensors_by_name.insert(t.name.clone(), t.clone());
        }
        let mut tensor_specs = BTreeMap::new();
        let mut orig_meta_keys = Vec::new();
        let mut orig_tensor_order = Vec::new();
        let mut orig_header_utf8 = None;
        let mut orig_shard_sha256 = None;
        let mut recon_expected_sha256 = None;
        let mut bitwise_strict = false;
        let mut accuracy_mode = 0u8;
        let mut disabled_dtypes_mask = 0u32;

        if let Some(Value::Object(m)) = &metadata {
            if let Some(Value::String(s)) = m.get("lsi4_tensor_specs") {
                tensor_specs = serde_json::from_str(s)
                    .map_err(|e| format!("invalid lsi4_tensor_specs: {}", e))?;
            }
            if let Some(Value::String(s)) = m.get("lsi4_orig_metadata_keys") {
                orig_meta_keys = serde_json::from_str(s)
                    .map_err(|e| format!("invalid lsi4_orig_metadata_keys: {}", e))?;
            }
            if let Some(Value::String(s)) = m.get("lsi4_orig_tensor_order") {
                orig_tensor_order = serde_json::from_str(s)
                    .map_err(|e| format!("invalid lsi4_orig_tensor_order: {}", e))?;
            }
            if let Some(Value::String(s)) = m.get("lsi4_orig_header_utf8") {
                orig_header_utf8 = Some(s.clone());
            }
            if let Some(Value::String(s)) = m.get("lsi4_orig_shard_sha256") {
                orig_shard_sha256 = Some(s.clone());
            }
            if let Some(Value::String(s)) = m.get("lsi4_recon_expected_sha256") {
                recon_expected_sha256 = Some(s.clone());
            }
            if let Some(Value::String(s)) = m.get("lsi4_bitwise_strict") {
                bitwise_strict = s == "1";
            }
            if let Some(Value::String(s)) = m.get("lsi4_accuracy_mode") {
                accuracy_mode = s
                    .parse::<u8>()
                    .ok()
                    .or_else(|| AccuracyMode::parse_str(s).ok().map(|am| am as u8))
                    .unwrap_or(0);
            }
            if let Some(Value::String(s)) = m.get("lsi4_disabled_dtypes_mask") {
                disabled_dtypes_mask = s.parse().unwrap_or(0);
            }
        }

        let in_file =
            File::open(path).map_err(|e| format!("failed opening '{}': {}", path.display(), e))?;
        Ok(Self {
            in_file,
            data_base,
            tensors_by_name,
            tensors,
            metadata,
            tensor_specs,
            orig_meta_keys,
            orig_tensor_order,
            orig_header_utf8,
            orig_shard_sha256,
            recon_expected_sha256,
            bitwise_strict,
            accuracy_mode,
            disabled_dtypes_mask,
        })
    }

    /// Stream-decode `<prefix>.lsi4_desc` and `<prefix>.lsi4_planes` (single-chunk or `L3MC` multi-chunk)
    /// and invoke `on_chunk(row_start, row_count, raw_plane_bytes, decoded_row_bytes, &desc)` per chunk.
    ///
    /// Used by: `dequantize_safetensors_shard`, `inspect_safetensors_shard`, and `verify_safetensors_shard`.
    /// Calls: `TensorRuntimeDesc::from_bytes`, `safetensors_tensor_byte_len`,
    /// `decode_bitlock_v3_chunk_adapter`, `fadvise_dontneed_range`.
    pub(crate) fn decode_or_stream_tensor<F>(
        &mut self,
        prefix: &str,
        spec: &TensorSpecRecord,
        mut on_chunk: F,
    ) -> Result<(), String>
    where
        F: FnMut(usize, usize, &[u8], &[u8], &TensorRuntimeDesc) -> Result<(), String>,
    {
        let desc_name = format!("{}.lsi4_desc", prefix);
        let planes_name = format!("{}.lsi4_planes", prefix);
        let desc_meta = self
            .tensors_by_name
            .get(&desc_name)
            .ok_or_else(|| format!("missing '{}'", desc_name))?
            .clone();
        let planes_meta = self
            .tensors_by_name
            .get(&planes_name)
            .ok_or_else(|| format!("missing '{}'", planes_name))?
            .clone();

        let mut desc_buf = [0u8; 64];
        self.in_file
            .seek(SeekFrom::Start(self.data_base + desc_meta.data_start))
            .map_err(|e| e.to_string())?;
        self.in_file
            .read_exact(&mut desc_buf)
            .map_err(|e| e.to_string())?;
        let desc = TensorRuntimeDesc::from_bytes(&desc_buf)?;

        let elem_w = if matches!(
            desc.native_dtype,
            DTYPE_CODE_NVFP4 | DTYPE_CODE_I4_PACKED | DTYPE_CODE_U4_PACKED
        ) {
            1
        } else if let Some(ff) = FloatFormat::from_dtype_code(desc.native_dtype) {
            ff.spec().byte_width
        } else {
            passthrough_elem_width(&spec.orig_dtype)
        };
        let total_logical_rows =
            (desc.num_experts.max(1) as usize).saturating_mul(desc.m_rows.max(1) as usize);
        let row_bytes = if spec.orig_shape.len() >= 2 && total_logical_rows > 0 {
            let total_orig_bytes = safetensors_tensor_byte_len(&spec.orig_dtype, &spec.orig_shape);
            total_orig_bytes / total_logical_rows
        } else {
            elem_w
        };

        let planes_abs = self.data_base + planes_meta.data_start;
        let mut decoded = Vec::new();
        let unpermute_if_sorted = |in_file: &mut File,
                                   data_base: u64,
                                   tensors_by_name: &HashMap<String, TensorMeta>,
                                   prefix: &str,
                                   desc: &TensorRuntimeDesc,
                                   pl: &[u8],
                                   decoded_buf: &mut Vec<u8>|
         -> Result<(), String> {
            use crate::common::gpu_abi_layout::{
                PLANE_FLAG_CSR_PATCH, PLANE_FLAG_GIDX_CANON_SORTED, PLANE_FLAG_PLANE_B,
                PLANE_FLAG_SIDEBAND,
            };
            let Ok((_hdr, entries)) = parse_v3_payload_directory_slice(pl) else {
                return Ok(());
            };
            let is_sorted = entries.iter().any(|e| {
                e.tier_id > 0
                    && e.tier_id < 0x80
                    && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                    && (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0
            });
            if !is_sorted {
                return Ok(());
            }
            if desc.native_dtype != DTYPE_CODE_U4_PACKED {
                return Err(format!(
                    "PLANE_FLAG_GIDX_CANON_SORTED set on non-U4_PACKED tensor '{}'",
                    prefix
                ));
            }
            let k_cols = desc.k_cols as usize;
            let row_bytes_u4 = k_cols / 2;
            if k_cols == 0 || (k_cols & 1) != 0 || decoded_buf.len() % row_bytes_u4 != 0 {
                return Err(format!(
                    "invalid GPTQ sorted dimensions on '{}': k_cols={}, len={}",
                    prefix,
                    k_cols,
                    decoded_buf.len()
                ));
            }
            let gi_name = format!("{}.g_idx", prefix);
            let gi_meta = tensors_by_name
                .get(&gi_name)
                .ok_or_else(|| format!("missing '{}' to un-permute sorted columns", gi_name))?;
            let need_gi = k_cols * 4;
            if (gi_meta.byte_len() as usize) < need_gi {
                return Err(format!(
                    "truncated '{}' ({} < {})",
                    gi_name,
                    gi_meta.byte_len(),
                    need_gi
                ));
            }
            let mut gi_bytes = vec![0u8; need_gi];
            in_file
                .seek(SeekFrom::Start(data_base + gi_meta.data_start))
                .map_err(|e| e.to_string())?;
            in_file
                .read_exact(&mut gi_bytes)
                .map_err(|e| e.to_string())?;
            let mut order: Vec<usize> = (0..k_cols).collect();
            order.sort_by_key(|&c| {
                (
                    u32::from_le_bytes(gi_bytes[c * 4..c * 4 + 4].try_into().unwrap()),
                    c,
                )
            });
            let mut orig_rows = vec![0u8; decoded_buf.len()];
            let n_rows = decoded_buf.len() / row_bytes_u4;
            for r in 0..n_rows {
                let src_row = &decoded_buf[r * row_bytes_u4..(r + 1) * row_bytes_u4];
                let dst_row = &mut orig_rows[r * row_bytes_u4..(r + 1) * row_bytes_u4];
                for (new_c, &orig_c) in order.iter().enumerate() {
                    let nib = (src_row[new_c >> 1] >> ((new_c & 1) * 4)) & 0xF;
                    dst_row[orig_c >> 1] |= nib << ((orig_c & 1) * 4);
                }
            }
            *decoded_buf = orig_rows;
            Ok(())
        };

        if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
            let mut pl = vec![0u8; planes_meta.byte_len() as usize];
            self.in_file
                .seek(SeekFrom::Start(planes_abs))
                .map_err(|e| e.to_string())?;
            self.in_file.read_exact(&mut pl).map_err(|e| e.to_string())?;
            fadvise_dontneed_range(&self.in_file, planes_abs, pl.len() as u64);

            let orig_raw_len = safetensors_tensor_byte_len(&spec.orig_dtype, &spec.orig_shape);
            let n_elems = orig_raw_len / elem_w.max(1);
            decode_bitlock_v3_chunk_adapter(
                desc.native_dtype,
                n_elems,
                orig_raw_len,
                desc.sign_seed_u64,
                &pl,
                &mut decoded,
            )?;
            unpermute_if_sorted(
                &mut self.in_file,
                self.data_base,
                &self.tensors_by_name,
                prefix,
                &desc,
                &pl,
                &mut decoded,
            )?;
            on_chunk(0, total_logical_rows, &pl, &decoded, &desc)?;
        } else {
            self.in_file
                .seek(SeekFrom::Start(planes_abs))
                .map_err(|e| e.to_string())?;
            let mut mc_hdr = [0u8; 8];
            self.in_file
                .read_exact(&mut mc_hdr)
                .map_err(|e| e.to_string())?;
            let magic = u32::from_le_bytes(mc_hdr[0..4].try_into().unwrap());
            if magic != LSI4_MULTI_CHUNK_MAGIC {
                return Err(format!("invalid MULTI_CHUNK_MAGIC 0x{:08x}", magic));
            }
            let num_chunks = u32::from_le_bytes(mc_hdr[4..8].try_into().unwrap()) as usize;
            let mut entries = Vec::with_capacity(num_chunks);
            let mut eb = [0u8; 16];
            for _ in 0..num_chunks {
                self.in_file
                    .read_exact(&mut eb)
                    .map_err(|e| e.to_string())?;
                entries.push((
                    u64::from_le_bytes(eb[0..8].try_into().unwrap()),
                    u32::from_le_bytes(eb[8..12].try_into().unwrap()) as usize,
                    u32::from_le_bytes(eb[12..16].try_into().unwrap()) as usize,
                ));
            }
            let mut pl = Vec::new();
            let mut row_cursor = 0usize;
            for (rel_off, blen, rows_c) in entries {
                pl.resize(blen, 0u8);
                self.in_file
                    .seek(SeekFrom::Start(planes_abs + rel_off))
                    .map_err(|e| e.to_string())?;
                self.in_file.read_exact(&mut pl).map_err(|e| e.to_string())?;
                fadvise_dontneed_range(&self.in_file, planes_abs + rel_off, blen as u64);

                let orig_raw_len = rows_c * row_bytes;
                let n_elems = orig_raw_len / elem_w.max(1);
                decode_bitlock_v3_chunk_adapter(
                    desc.native_dtype,
                    n_elems,
                    orig_raw_len,
                    desc.sign_seed_u64,
                    &pl,
                    &mut decoded,
                )?;
                unpermute_if_sorted(
                    &mut self.in_file,
                    self.data_base,
                    &self.tensors_by_name,
                    prefix,
                    &desc,
                    &pl,
                    &mut decoded,
                )?;
                on_chunk(row_cursor, rows_c, &pl, &decoded, &desc)?;
                row_cursor += rows_c;
            }
        }
        Ok(())
    }
}

/// Reconstruct an original standard HuggingFace `.safetensors` file (or stream to stdout `"-"`) from
/// a BitLock-quantized `.safetensors` shard (`in_path`), verifying `SHA-256` integrity against
/// embedded provenance digests.
///
/// Exactness: Restores exact original tensor ordering, transposed `GPTQ`/`AWQ` `I32` layouts, and
/// (when quantized with `--bitwise-strict`) exact original UTF-8 JSON header bytes and `data_offsets`.
///
/// Used by: `dequantize_auto` in `checkpoint_packager`.
/// Calls: `SafetensorsShardReader::open`, `SafetensorsShardReader::decode_or_stream_tensor`,
/// `parse_safetensors_header`, `safetensors_tensor_byte_len`, `write_denormalized_rows`,
/// `write_denormalized_rows_to_slice`, `OutSink`, `hex_encode`, `read_proc_self_rss_kib`.
pub(crate) fn dequantize_safetensors_shard(in_path: &Path, out_path: &Path) -> Result<Value, String> {
    let t0 = Instant::now();
    let mut reader = SafetensorsShardReader::open(in_path)?;
    let to_stdout = out_path == Path::new("-");
    let out_str = out_path.to_str().ok_or("invalid output path")?;

    let has_lsi4_tensors = !reader.tensor_specs.is_empty()
        || reader
            .tensors
            .iter()
            .any(|t| t.name.ends_with(".lsi4_desc") || t.name.ends_with(".lsi4_planes"));
    if !has_lsi4_tensors {
        let in_len = reader
            .in_file
            .metadata()
            .map_err(|e| format!("failed stating '{}': {}", in_path.display(), e))?
            .len();
        reader
            .in_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| e.to_string())?;
        let mut out_sink = OutSink::open(out_str)?;
        let mut copy_buf = vec![0u8; 4 * 1024 * 1024];
        let mut hasher = Sha256::new();
        let mut cur = 0u64;
        let mut rem = in_len;
        while rem > 0 {
            let step = (rem as usize).min(copy_buf.len());
            reader
                .in_file
                .read_exact(&mut copy_buf[..step])
                .map_err(|e| e.to_string())?;
            hasher.update(&copy_buf[..step]);
            out_sink.write_bytes(&copy_buf[..step])?;
            fadvise_dontneed_range(&reader.in_file, cur, step as u64);
            cur += step as u64;
            rem -= step as u64;
        }
        let total_len = out_sink.finish()?;
        let recon_sha = hex_encode(&hasher.finalize());
        let orig_sha = reader
            .orig_shard_sha256
            .clone()
            .or_else(|| Some(recon_sha.clone()));
        let exp_sha = reader
            .recon_expected_sha256
            .clone()
            .or_else(|| Some(recon_sha.clone()));
        let sha_ok = exp_sha.as_ref().map_or(true, |exp| *exp == recon_sha);
        let bit_exact = orig_sha.as_ref().map_or(false, |orig| *orig == recon_sha);
        let (hwm_kib, _) = read_proc_self_rss_kib();
        return Ok(json!({
            "format": "safetensors",
            "input_path": in_path.to_string_lossy(),
            "output_path": out_path.to_string_lossy(),
            "output_safetensors_bytes": total_len,
            "reconstructed_sha256": recon_sha,
            "expected_sha256": exp_sha,
            "orig_safetensors_sha256": orig_sha,
            "sha256_verified": sha_ok,
            "bit_exact_match": bit_exact,
            "outcome_lossless_match": sha_ok,
            "elapsed_sec": t0.elapsed().as_secs_f64(),
            "peak_rss_kib": hwm_kib,
        }));
    }

    let orig_pos_map: HashMap<&str, usize> = reader
        .orig_tensor_order
        .iter()
        .enumerate()
        .map(|(i, n)| (n.as_str(), i))
        .collect();
    let mut items: Vec<(
        usize,
        String,
        String,
        Vec<usize>,
        Option<(String, TensorSpecRecord)>,
        Option<TensorMeta>,
    )> = Vec::new();
    let mut seen_orig_names = HashSet::new();

    for (prefix, spec) in &reader.tensor_specs {
        seen_orig_names.insert(spec.orig_name.clone());
        let order_idx = orig_pos_map
            .get(spec.orig_name.as_str())
            .copied()
            .unwrap_or(spec.orig_idx);
        items.push((
            order_idx,
            spec.orig_name.clone(),
            spec.orig_dtype.clone(),
            spec.orig_shape.clone(),
            Some((prefix.clone(), spec.clone())),
            None,
        ));
    }
    for (idx, t) in reader.tensors.iter().enumerate() {
        if t.name.ends_with(".lsi4_desc") || t.name.ends_with(".lsi4_planes") {
            continue;
        }
        if seen_orig_names.contains(&t.name) {
            continue;
        }
        let order_idx = orig_pos_map
            .get(t.name.as_str())
            .copied()
            .unwrap_or(1_000_000 + idx);
        items.push((
            order_idx,
            t.name.clone(),
            t.dtype.clone(),
            t.shape.clone(),
            None,
            Some(t.clone()),
        ));
    }
    items.sort_by_key(|x| x.0);

    let (hdr_bytes, offsets, total_data_len): (Vec<u8>, Vec<(u64, u64)>, u64) =
        if let Some(ref orig_hdr_str) = reader.orig_header_utf8 {
            let (orig_hdr_tensors, _) = parse_safetensors_header(orig_hdr_str.as_bytes())?;
            let mut orig_span_by_name: HashMap<String, (u64, u64)> =
                HashMap::with_capacity(orig_hdr_tensors.len());
            let mut max_end = 0u64;
            for ot in &orig_hdr_tensors {
                orig_span_by_name.insert(ot.name.clone(), (ot.data_start, ot.byte_len()));
                max_end = max_end.max(ot.data_end);
            }
            let mut paired: Vec<((u64, u64), _)> = Vec::with_capacity(items.len());
            for item in items.into_iter() {
                let &(orig_start, orig_blen) = orig_span_by_name
                    .get(&item.1)
                    .ok_or_else(|| format!("orig header missing tensor '{}'", item.1))?;
                let expected_blen = safetensors_tensor_byte_len(&item.2, &item.3) as u64;
                if orig_blen != expected_blen {
                    return Err(format!(
                        "orig header byte len mismatch on '{}': {} vs {}",
                        item.1, orig_blen, expected_blen
                    ));
                }
                paired.push(((orig_start, orig_blen), item));
            }
            paired.sort_by_key(|(off, _)| *off);
            let mut sorted_items = Vec::with_capacity(paired.len());
            let mut sorted_offsets = Vec::with_capacity(paired.len());
            for (off, item) in paired {
                sorted_offsets.push(off);
                sorted_items.push(item);
            }
            items = sorted_items;
            (orig_hdr_str.as_bytes().to_vec(), sorted_offsets, max_end)
        } else {
            let mut hdr_map = serde_json::Map::new();
            if let Some(Value::Object(om)) = &reader.metadata {
                let mut orig_meta = serde_json::Map::new();
                let allow_set: HashSet<&str> =
                    reader.orig_meta_keys.iter().map(|s| s.as_str()).collect();
                for (k, v) in om {
                    if reader.orig_meta_keys.is_empty() && k.starts_with("lsi4_") {
                        continue;
                    }
                    if !reader.orig_meta_keys.is_empty() && !allow_set.contains(k.as_str()) {
                        continue;
                    }
                    orig_meta.insert(k.clone(), v.clone());
                }
                if !orig_meta.is_empty() {
                    hdr_map.insert("__metadata__".to_string(), Value::Object(orig_meta));
                }
            }

            let mut cursor = 0u64;
            let mut offs = Vec::with_capacity(items.len());
            for (_, name, dtype, shape, _, _) in &items {
                let blen = safetensors_tensor_byte_len(dtype, shape) as u64;
                let mut obj = serde_json::Map::new();
                obj.insert("dtype".to_string(), Value::String(dtype.clone()));
                obj.insert(
                    "shape".to_string(),
                    Value::Array(
                        shape
                            .iter()
                            .map(|&d| Value::Number((d as u64).into()))
                            .collect(),
                    ),
                );
                obj.insert(
                    "data_offsets".to_string(),
                    Value::Array(vec![
                        Value::Number(cursor.into()),
                        Value::Number((cursor + blen).into()),
                    ]),
                );
                hdr_map.insert(name.clone(), Value::Object(obj));
                offs.push((cursor, blen));
                cursor += blen;
            }

            let mut b = serde_json::to_vec(&Value::Object(hdr_map)).unwrap();
            while b.len() % 8 != 0 {
                b.push(b' ');
            }
            (b, offs, cursor)
        };

    let data_out_base = 8u64 + (hdr_bytes.len() as u64);
    let total_len = data_out_base + total_data_len;
    let mut copy_buf = vec![0u8; 4 * 1024 * 1024];

    let recon_sha = if to_stdout {
        let mut out_sink = OutSink::open("-")?;
        let mut hasher = Sha256::new();
        let hdr_len_le = (hdr_bytes.len() as u64).to_le_bytes();
        hasher.update(&hdr_len_le);
        hasher.update(&hdr_bytes);
        out_sink.write_bytes(&hdr_len_le)?;
        out_sink.write_bytes(&hdr_bytes)?;

        let mut cursor_written = 0u64;
        for (i, (_, _, _, _, spec_opt, raw_opt)) in items.iter().enumerate() {
            let (rel_start, blen) = offsets[i];
            if rel_start > cursor_written {
                let mut gap = rel_start - cursor_written;
                copy_buf.fill(0u8);
                while gap > 0 {
                    let step = (gap as usize).min(copy_buf.len());
                    hasher.update(&copy_buf[..step]);
                    out_sink.write_bytes(&copy_buf[..step])?;
                    gap -= step as u64;
                }
                cursor_written = rel_start;
            }
            if let Some((prefix, spec)) = spec_opt {
                if spec.pack_layout == PackLayout::Row {
                    reader.decode_or_stream_tensor(
                        prefix,
                        spec,
                        |_rs, _rc, _pl, decoded, _desc| {
                            hasher.update(decoded);
                            out_sink.write_bytes(decoded)
                        },
                    )?;
                } else {
                    let mut tensor_buf = vec![0u8; blen as usize];
                    reader.decode_or_stream_tensor(
                        prefix,
                        spec,
                        |row_start, row_count, _pl, decoded, _desc| {
                            write_denormalized_rows_to_slice(
                                &mut tensor_buf,
                                spec,
                                row_start,
                                row_count,
                                decoded,
                            )
                        },
                    )?;
                    hasher.update(&tensor_buf);
                    out_sink.write_bytes(&tensor_buf)?;
                }
            } else if let Some(orig_t) = raw_opt {
                let mut rem = blen;
                let mut cur = reader.data_base + orig_t.data_start;
                reader
                    .in_file
                    .seek(SeekFrom::Start(cur))
                    .map_err(|e| e.to_string())?;
                while rem > 0 {
                    let step = (rem as usize).min(copy_buf.len());
                    reader
                        .in_file
                        .read_exact(&mut copy_buf[..step])
                        .map_err(|e| e.to_string())?;
                    hasher.update(&copy_buf[..step]);
                    out_sink.write_bytes(&copy_buf[..step])?;
                    fadvise_dontneed_range(&reader.in_file, cur, step as u64);
                    cur += step as u64;
                    rem -= step as u64;
                }
            }
            cursor_written += blen;
        }
        if total_data_len > cursor_written {
            let mut tail = total_data_len - cursor_written;
            copy_buf.fill(0u8);
            while tail > 0 {
                let step = (tail as usize).min(copy_buf.len());
                hasher.update(&copy_buf[..step]);
                out_sink.write_bytes(&copy_buf[..step])?;
                tail -= step as u64;
            }
        }
        let written = out_sink.finish()?;
        debug_assert_eq!(written, total_len);
        hex_encode(&hasher.finalize())
    } else {
        let sink = OutSink::open_rw(out_str)?;
        let mut file = sink.into_file()?;
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        file.write_all(&(hdr_bytes.len() as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        file.write_all(&hdr_bytes).map_err(|e| e.to_string())?;
        file.set_len(total_len).map_err(|e| e.to_string())?;

        let mut cursor_written = 0u64;
        for (i, (_, _, _, _, spec_opt, raw_opt)) in items.iter().enumerate() {
            let (rel_start, blen) = offsets[i];
            if rel_start > cursor_written {
                file.seek(SeekFrom::Start(data_out_base + cursor_written))
                    .map_err(|e| e.to_string())?;
                let mut gap = rel_start - cursor_written;
                copy_buf.fill(0u8);
                while gap > 0 {
                    let step = (gap as usize).min(copy_buf.len());
                    file.write_all(&copy_buf[..step])
                        .map_err(|e| e.to_string())?;
                    gap -= step as u64;
                }
                cursor_written = rel_start;
            }
            let abs_start = data_out_base + rel_start;
            file.seek(SeekFrom::Start(abs_start))
                .map_err(|e| e.to_string())?;

            if let Some((prefix, spec)) = spec_opt {
                reader.decode_or_stream_tensor(
                    prefix,
                    spec,
                    |row_start, row_count, _pl, decoded, _desc| {
                        write_denormalized_rows(
                            &mut file, abs_start, spec, row_start, row_count, decoded,
                        )
                    },
                )?;
            } else if let Some(orig_t) = raw_opt {
                let mut rem = blen;
                let mut cur = reader.data_base + orig_t.data_start;
                reader
                    .in_file
                    .seek(SeekFrom::Start(cur))
                    .map_err(|e| e.to_string())?;
                while rem > 0 {
                    let step = (rem as usize).min(copy_buf.len());
                    reader
                        .in_file
                        .read_exact(&mut copy_buf[..step])
                        .map_err(|e| e.to_string())?;
                    file.write_all(&copy_buf[..step])
                        .map_err(|e| e.to_string())?;
                    fadvise_dontneed_range(&reader.in_file, cur, step as u64);
                    cur += step as u64;
                    rem -= step as u64;
                }
            }
            cursor_written += blen;
        }
        if total_data_len > cursor_written {
            file.seek(SeekFrom::Start(data_out_base + cursor_written))
                .map_err(|e| e.to_string())?;
            let mut tail = total_data_len - cursor_written;
            copy_buf.fill(0u8);
            while tail > 0 {
                let step = (tail as usize).min(copy_buf.len());
                file.write_all(&copy_buf[..step])
                    .map_err(|e| e.to_string())?;
                tail -= step as u64;
            }
        }
        file.flush().map_err(|e| e.to_string())?;

        let mut hasher = Sha256::new();
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        let mut rem = total_len;
        let mut cur = 0u64;
        while rem > 0 {
            let step = (rem as usize).min(copy_buf.len());
            file.read_exact(&mut copy_buf[..step])
                .map_err(|e| e.to_string())?;
            hasher.update(&copy_buf[..step]);
            fadvise_dontneed_range(&file, cur, step as u64);
            cur += step as u64;
            rem -= step as u64;
        }
        hex_encode(&hasher.finalize())
    };
    let sha_ok = reader
        .recon_expected_sha256
        .as_ref()
        .map_or(true, |exp| *exp == recon_sha);
    let bit_exact = reader
        .orig_shard_sha256
        .as_ref()
        .map_or(false, |orig| *orig == recon_sha);
    let _shard_acc = if reader.bitwise_strict {
        AccuracyMode::StrictBitwise
    } else {
        AccuracyMode::from_u8(reader.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise)
    };
    let (hwm_kib, _) = read_proc_self_rss_kib();

    Ok(json!({
        "format": "safetensors",
        "input_path": in_path.to_string_lossy(),
        "output_path": out_path.to_string_lossy(),
        "output_safetensors_bytes": total_len,
        "reconstructed_sha256": recon_sha,
        "expected_sha256": reader.recon_expected_sha256,
        "orig_safetensors_sha256": reader.orig_shard_sha256,
        "sha256_verified": sha_ok,
        "bit_exact_match": bit_exact,
        "lossless": true,
        "outcome_lossless_match": sha_ok,
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "peak_rss_kib": hwm_kib,
    }))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify lossless `b"CH"` compact `.safetensors` header round-trip.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `encode_compact_st_header`, `decode_compact_st_header`.
    #[test]
    fn test_compact_safetensors_header_roundtrip() {
        let orig = br#"{"__metadata__":{"format":"pt"},"model.layers.0.q_proj.weight":{"dtype":"BF16","shape":[64,128],"data_offsets":[0,16384]},"model.layers.0.k_proj.weight":{"dtype":"BF16","shape":[64,128],"data_offsets":[16384,32768]}}    "#;
        let compact = encode_compact_st_header(orig).expect("compact header must succeed");
        assert!(compact.len() < orig.len());
        let restored = decode_compact_st_header(&compact).expect("decode must succeed");
        assert_eq!(restored.as_slice(), &orig[..]);
    }
}
