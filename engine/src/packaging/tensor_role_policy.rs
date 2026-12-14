// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical single-definition `.safetensors` tensor-role classification, multimodal language-model
//! head and tied-embedding discovery, standalone raw parameter filtering, quantization eligibility,
//! and Mixture-of-Experts multi-chunk row alignment.
//!
//! Ordered top-to-bottom in chronological execution order:
//! 1. Output language-model head (`is_lm_head_tensor_name`) and tied input token-embedding source
//!    (`is_tied_embed_source_tensor`) predicates across top-level and nested multimodal checkpoints.
//! 2. Standalone non-linear raw parameter predicate (`is_standalone_non_linear_param_name`) keeping
//!    learned positional/query tokens, class embeddings, logit scales, and unsplit `in_proj_weight`
//!    parameters in their native `.safetensors` dtype, plus `2D` per-expert Mixture-of-Experts
//!    projection detection (`is_2d_moe_expert_tensor_name`, `resolve_bitlock_v3_encode_role`).
//! 3. Tensor-role router (`classify_tensor_role`), `.safetensors` quantization eligibility gate
//!    (`can_quantize_safetensors_tensor`), nested HuggingFace `tie_word_embeddings` resolver
//!    (`detect_tie_word_embeddings`), and expert-aligned multi-chunk row rounder (`align_chunk_rows_for_role`).
//!
//! Used by: `crate::packaging::{safetensors_io, checkpoint_packager, lsi4_container}`, `crate::stream`,
//! `crate::model_packager`, and unit/integration tests.
//! Calls: `crate::common::dtypes::{DtypeCode, FloatFormat, safetensors_dtype_to_code, safetensors_tensor_byte_len}`,
//! `crate::common::gpu_abi_layout::TensorRole`, and
//! `crate::common::safetensors_header::{is_companion_tensor_name, strip_weight_suffix}`.

use crate::common::dtypes::{
    safetensors_dtype_to_code, safetensors_tensor_byte_len, DtypeCode, FloatFormat,
};
use crate::common::gpu_abi_layout::TensorRole;
use crate::common::safetensors_header::{is_companion_tensor_name, strip_weight_suffix};
use crate::packaging::safetensors_io::PackLayout;
use serde_json::Value;

/// Return `true` when `name` designates an output language-model vocabulary projection head
/// (`lm_head`, `embed_out`, or top-level / nested decoder `output.weight`) across dense,
/// Mixture-of-Experts, and multimodal (`language_model.*`, `text_model.*`, `decoder.*`) checkpoints.
///
/// Exactness: Strips `.weight`, `.qweight`, or `.weight_packed` suffixes via `strip_weight_suffix`
/// while rejecting companion scale/bias tensors and intra-layer attention or feed-forward
/// `.output.weight` projections.
///
/// Used by: `classify_tensor_role`, `detect_tie_word_embeddings`, and `safetensors_io`.
/// Calls: `is_companion_tensor_name`, `strip_weight_suffix`.
#[inline]
pub fn is_lm_head_tensor_name(name: &str) -> bool {
    if is_companion_tensor_name(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let base = strip_weight_suffix(&lower);
    if base == "lm_head"
        || base.ends_with(".lm_head")
        || base == "embed_out"
        || base.ends_with(".embed_out")
    {
        return true;
    }
    let had_weight_suffix = base.len() < lower.len();
    if had_weight_suffix && (base == "output" || base.ends_with(".output")) {
        return !base.contains("attn")
            && !base.contains("attention")
            && !base.contains("mlp")
            && !base.contains("ffn")
            && !base.contains("vision")
            && !base.contains("visual")
            && !base.contains("audio")
            && !base.contains(".layers.")
            && !base.contains(".layer.")
            && !base.contains(".blocks.")
            && !base.contains(".block.")
            && !base.contains(".h.");
    }
    false
}

/// Return `true` when `name` designates an input token-embedding lookup weight (`embed_tokens`,
/// `embed_in`, `wte`, or `word_embeddings`) eligible to serve as a tied language-model head.
///
/// Exactness: Excludes companion scale/bias tensors and positional/patch embeddings
/// (`position_embedding`, `embed_positions`, `patch_embed`) so only true token vocabulary tables
/// participate in `tie_word_embeddings` detection and `DESC_FLAG_TIED_EMBED_LM_HEAD` tagging.
///
/// Used by: `detect_tie_word_embeddings`, `safetensors_io`, `checkpoint_packager`, and `lsi4_container`.
/// Calls: `is_companion_tensor_name`, `strip_weight_suffix`.
#[inline]
pub fn is_tied_embed_source_tensor(name: &str) -> bool {
    if is_companion_tensor_name(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let base = strip_weight_suffix(&lower);
    base == "embed_tokens"
        || base.ends_with(".embed_tokens")
        || base == "embed_in"
        || base.ends_with(".embed_in")
        || base == "wte"
        || base.ends_with(".wte")
        || base == "word_embeddings"
        || base.ends_with(".word_embeddings")
}

/// Return `true` when a `2D` tensor name represents a standalone raw `nn.Parameter` rather than an
/// `nn.Linear` or `nn.Embedding` module weight (`*.weight`, `*.qweight`, `*.weight_packed`).
///
/// Exactness: Preserves bare `2D` parameters (`query_tokens`, `pos_embed`, `cls_token`,
/// `class_embedding`, `image_newline`, `logit_scale`, `logit_bias`, `latents`, `temporal_pos_embed`,
/// `rel_pos_h`, `rel_pos_w`, and `nn.MultiheadAttention` `in_proj_weight`) verbatim in native
/// `.safetensors` format while keeping `nn.Embedding` weights such as `position_embedding.weight` eligible.
///
/// Used by: `can_quantize_safetensors_tensor`, `checkpoint_packager`, and `lsi4_container`.
/// Calls: `strip_weight_suffix`.
#[inline]
pub fn is_standalone_non_linear_param_name(name: &str) -> bool {
    let lower = name.to_ascii_lowercase();
    let base = strip_weight_suffix(&lower);
    if base.len() == lower.len() {
        return true;
    }
    let leaf = base.rsplit('.').next().unwrap_or(base);
    matches!(
        leaf,
        "in_proj_weight"
            | "rel_pos_h"
            | "rel_pos_w"
            | "pos_embed"
            | "cls_token"
            | "class_embedding"
            | "query_tokens"
            | "image_newline"
            | "logit_scale"
            | "logit_bias"
            | "latents"
            | "temporal_pos_embed"
    )
}

/// Return `true` when `name` designates a `2D` per-expert Mixture-of-Experts projection weight
/// (`experts.*.{gate,up,down}_proj.weight`, `block_sparse_moe.experts.*.{w1,w2,w3}.weight`,
/// `.expert.*`, or `.moe.*`), excluding `1D` companion/normalization tensors, router gates, and
/// dense `shared_expert` `LinearOp` projections.
///
/// Exactness: Identifies routed per-expert `2D` tensors (`OLMoE`, `Mixtral`, `Qwen-MoE`) executed
/// by `moe_executor` while preserving router gates (`MoeRouterGate`), `1D` vectors, and dense
/// `shared_expert` linear projections.
///
/// Used by: `resolve_bitlock_v3_encode_role`, `safetensors_io`, `lsi4_container`, and unit tests.
/// Calls: `is_companion_tensor_name`, `is_standalone_non_linear_param_name`, `strip_weight_suffix`.
#[inline]
pub fn is_2d_moe_expert_tensor_name(name: &str) -> bool {
    if is_companion_tensor_name(name) || is_standalone_non_linear_param_name(name) {
        return false;
    }
    let lower = name.to_ascii_lowercase();
    let base = strip_weight_suffix(&lower);
    if lower.contains("layernorm")
        || lower.contains("rmsnorm")
        || lower.contains(".norm.")
        || lower.contains("q_norm")
        || lower.contains("k_norm")
        || lower.contains("inv_freq")
        || base.contains("shared_expert")
        || lower.contains(".mlp.gate.")
        || lower.contains(".router.")
        || lower.contains("block_sparse_moe.gate.")
        || base == "gate"
        || base.ends_with(".gate")
        || base.ends_with(".router")
    {
        return false;
    }
    base.starts_with("experts.")
        || base.contains(".experts.")
        || base.starts_with("expert.")
        || base.contains(".expert.")
        || base.starts_with("moe.")
        || base.contains(".moe.")
        || base.contains("block_sparse_moe")
}

/// Resolve the internal `BitLockV3EncodeSpec::role` passed to `encode_bitlock_v3`.
///
/// Exactness: Routes `2D` per-expert `BF16` Mixture-of-Experts weights (`LinearWeight2D` matching
/// `is_2d_moe_expert_tensor_name`) as `TensorRole::MoeExpert3D` (`num_experts = 1`) during tile
/// selection so `swizzled_matrix_tiles` selects clean-room two-plane 4-bit `BF16` (`subfmt 32`) on `BF16`
/// `2D`/`3D` experts while preserving `LinearWeight2D` `companion_preswizzle_cap` on quantized
/// `I8`/`NVFP4`/`U4`/`I4` `2D` experts.
///
/// Used by: `encode_for_safetensors_planes_ex` in `safetensors_io` and `encode_bitlock_v3_chunk_spec`
/// in `lsi4_container`.
/// Calls: `is_2d_moe_expert_tensor_name`.
#[inline]
pub fn resolve_bitlock_v3_encode_role(
    tensor_name: &str,
    role: TensorRole,
    dcode: DtypeCode,
) -> TensorRole {
    if role == TensorRole::LinearWeight2D
        && dcode == DtypeCode::BF16
        && is_2d_moe_expert_tensor_name(tensor_name)
    {
        TensorRole::MoeExpert3D
    } else {
        role
    }
}

/// Classify a checkpoint tensor's runtime `TensorRole` from its parameter name, shape, and companion status.
///
/// Exactness:
/// - Routes companion tensors, Gated Delta Network recurrent parameters (`GdnRecurrentState`), and
///   `<= 1D` / normalization vectors (`NormScaleBias1D`) to mandatory exact-keep roles.
/// - Routes `3D` audio/temporal convolutions (`conv*` excluding `expert`) and `4D`/`5D` spatial/video
///   convolutions (`patch_embed*`, `patch_embedding*`, `conv*`, `downsample*`, excluding standalone
///   raw parameters, `expert`, `pos_embed`, and `rel_pos`) to `TensorRole::Conv1dWeight`.
/// - Restricts `EmbedOrTiedLmHead` strictly to `2D` token embeddings and language-model heads so `3D`
///   positional buffers (`embed_positions` `[1, S, D]`) never misclassify as vocabulary heads.
/// - Restricts `MoeExpert3D` strictly to true `3D` expert stacks (`shape[0] >= 2`, `shape[1] >= 16`,
///   `shape[2] >= 16`, and an explicit expert / Mixture-of-Experts stem), routing remaining `>= 3D`
///   positional/token buffers (`pos_embed`, `cls_token`, `rel_pos*`) to `GenericNd`.
///
/// Used by: `MmapLsi4File::parse_and_validate_index`, `quantize_safetensors_streaming_v3`,
/// `quantize_shard_to_safetensors`, `safetensors_io`, and integration tests.
/// Calls: `is_companion_tensor_name`, `strip_weight_suffix`, `is_lm_head_tensor_name`,
/// `is_standalone_non_linear_param_name`.
pub fn classify_tensor_role(name: &str, shape: &[usize], is_companion: bool) -> TensorRole {
    if is_companion || is_companion_tensor_name(name) {
        return TensorRole::CompanionScaleOrZero;
    }
    let lower = name.to_ascii_lowercase();
    let base = strip_weight_suffix(&lower);
    if shape.len() == 2
        && (lower.contains("embed_tokens")
            || lower.contains("embed_in")
            || base == "wte"
            || base.ends_with(".wte")
            || lower.contains("word_embeddings")
            || is_lm_head_tensor_name(name))
    {
        return TensorRole::EmbedOrTiedLmHead;
    }
    if shape.len() == 2
        && (lower.contains(".mlp.gate.")
            || lower.contains(".shared_expert_gate.")
            || lower.contains(".router.")
            || lower.contains("block_sparse_moe.gate.")
            || (!lower.contains(".experts.")
                && (base.ends_with(".gate") || lower.ends_with(".gate.weight"))))
    {
        return TensorRole::MoeRouterGate;
    }
    if lower.contains("a_log")
        || lower.contains("dt_bias")
        || lower.contains("gdn")
        || lower.contains("recurrent")
    {
        return TensorRole::GdnRecurrentState;
    }
    if shape.len() == 3 && lower.contains("conv") && !lower.contains("expert") {
        return TensorRole::Conv1dWeight;
    }
    if (shape.len() == 4 || shape.len() == 5)
        && !is_standalone_non_linear_param_name(name)
        && !lower.contains("expert")
        && !lower.contains("pos_embed")
        && !lower.contains("rel_pos")
    {
        return TensorRole::Conv1dWeight;
    }
    if shape.len() <= 1
        || lower.contains("layernorm")
        || lower.contains("rmsnorm")
        || lower.contains(".norm.")
        || lower.contains("q_norm")
        || lower.contains("k_norm")
        || lower.contains("inv_freq")
    {
        return TensorRole::NormScaleBias1D;
    }
    if shape.len() == 3
        && shape[0] >= 2
        && shape[1] >= 16
        && shape[2] >= 16
        && (base.contains("expert")
            || base.contains(".moe.")
            || base.contains("block_sparse_moe")
            || base.ends_with("gate_up_proj")
            || base == "w1"
            || base.ends_with(".w1")
            || base == "w2"
            || base.ends_with(".w2")
            || base == "w3"
            || base.ends_with(".w3"))
    {
        return TensorRole::MoeExpert3D;
    }
    if shape.len() == 2 {
        return TensorRole::LinearWeight2D;
    }
    TensorRole::GenericNd
}

/// Return `true` when a `.safetensors` tensor is eligible for Matrix-Core / two-plane vocabulary
/// quantization rather than mandatory verbatim native `Passthrough`.
///
/// Exactness: Permits supported floating-point / integer / 4-bit weight dtypes of `>= 128` bytes
/// with role `LinearWeight2D`, `MoeExpert3D`, `MoeRouterGate`, `EmbedOrTiedLmHead`, or non-depthwise
/// `Conv1dWeight` (`shape.len() >= 3 && shape[0] >= 16 && shape[1] >= 2`), keeping depthwise
/// convolutions (`shape[1] == 1`), `GenericNd` positional/token buffers, `<= 1D` vectors, and
/// standalone `2D` raw `nn.Parameter`s in native `Passthrough`.
///
/// Used by: `quantize_shard_to_safetensors` in `checkpoint_packager` and
/// `quantize_safetensors_streaming_v3` in `lsi4_container`.
/// Calls: `safetensors_dtype_to_code`, `safetensors_tensor_byte_len`, `FloatFormat::from_dtype_code`,
/// `is_standalone_non_linear_param_name`.
#[inline]
pub fn can_quantize_safetensors_tensor(
    name: &str,
    shape: &[usize],
    dtype_str: &str,
    role: TensorRole,
    is_nvfp4: bool,
    is_packed_int4: bool,
) -> bool {
    if shape.len() < 2 || role.is_mandatory_exact_keep() {
        return false;
    }
    if !matches!(
        role,
        TensorRole::LinearWeight2D
            | TensorRole::MoeExpert3D
            | TensorRole::MoeRouterGate
            | TensorRole::EmbedOrTiedLmHead
            | TensorRole::Conv1dWeight
    ) {
        return false;
    }
    if role == TensorRole::Conv1dWeight
        && (shape.len() < 3 || shape[0] < 16 || shape[1] < 2)
    {
        return false;
    }
    if shape.len() == 2 && is_standalone_non_linear_param_name(name) {
        return false;
    }
    if safetensors_tensor_byte_len(dtype_str, shape) < 128 {
        return false;
    }
    let dtype_code = safetensors_dtype_to_code(dtype_str);
    is_nvfp4
        || is_packed_int4
        || FloatFormat::from_dtype_code(dtype_code).is_some()
        || matches!(dtype_str, "I8" | "U8")
}

/// Canonical resolved 2D / 3D / Convolution matrix geometry shared across `.safetensors` and `.lsi4`
/// packagers, streaming row readers/writers, and shard verifiers (`0` duplicated shape match arms).
///
/// Used by: `resolve_matrix_geometry_for_role`, `safetensors_io`, `checkpoint_packager`, and `lsi4_container`.
/// Calls: None.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResolvedMatrixGeometry {
    pub num_experts: u32,
    pub m_rows: u32,
    pub k_cols: u32,
    pub row_bytes: usize,
    pub total_rows: usize,
}

/// Resolve `(num_experts, m_rows, k_cols, row_bytes, total_rows)` once for any tensor `role`, `shape`,
/// physical `byte_len`, `elem_byte_width`, `pack_layout`, and packed-nibble flags (`is_nvfp4`, `is_packed_int4`).
///
/// Mathematical exactness:
/// - `PackLayout::GptqK8NI32` (`[K / 8, N]` `I32`): `num_experts = 1, m_rows = N, k_cols = K, row_bytes = K / 2, total_rows = N`.
/// - `PackLayout::AwqKN8I32` (`[K, N / 8]` `I32`): `num_experts = 1, m_rows = N, k_cols = K, row_bytes = K / 2, total_rows = N`.
/// - `TensorRole::Conv1dWeight` (`[C_out, C_in_g, K_spatial...]` with `shape.len() >= 3`): flattens per-filter
///   receptive field into `[C_out, C_in_g * prod(K_spatial) * elem_mul]` (`num_experts = 1, m_rows = C_out, total_rows = C_out`).
/// - `TensorRole::MoeExpert3D` (`[E, M, K]`): `num_experts = E, m_rows = M, k_cols = K * elem_mul, total_rows = E * M`.
/// - `2D` (`[M, K]`): `num_experts = 1, m_rows = M, k_cols = K * elem_mul, total_rows = M`.
/// - Scalar / `1D` / `GenericNd` fallback: `num_experts = 1, m_rows = elem_count, k_cols = 1, row_bytes = elem_byte_width, total_rows = elem_count`.
///
/// Used by: `safetensors_io`, `checkpoint_packager`, and `lsi4_container`.
/// Calls: None (pure integer arithmetic).
#[inline]
pub fn resolve_matrix_geometry_for_role(
    role: TensorRole,
    shape: &[usize],
    byte_len: usize,
    elem_byte_width: usize,
    pack_layout: PackLayout,
    is_nvfp4: bool,
    is_packed_int4: bool,
) -> ResolvedMatrixGeometry {
    let elem_mul = if is_nvfp4 {
        2usize
    } else if is_packed_int4 && elem_byte_width == 4 {
        8usize
    } else {
        1usize
    };
    match pack_layout {
        PackLayout::GptqK8NI32 if shape.len() >= 2 => {
            let k = shape[0].saturating_mul(8);
            let n = shape[1];
            ResolvedMatrixGeometry {
                num_experts: 1,
                m_rows: n as u32,
                k_cols: k as u32,
                row_bytes: k / 2,
                total_rows: n,
            }
        }
        PackLayout::AwqKN8I32 if shape.len() >= 2 => {
            let k = shape[0];
            let n = shape[1].saturating_mul(8);
            ResolvedMatrixGeometry {
                num_experts: 1,
                m_rows: n as u32,
                k_cols: k as u32,
                row_bytes: k / 2,
                total_rows: n,
            }
        }
        _ => {
            if role == TensorRole::Conv1dWeight && shape.len() >= 3 {
                let c_out = shape[0];
                let k_flat = shape[1..]
                    .iter()
                    .copied()
                    .fold(1usize, usize::saturating_mul)
                    .saturating_mul(elem_mul);
                let row_b = if c_out > 0 { byte_len / c_out } else { 0 };
                ResolvedMatrixGeometry {
                    num_experts: 1,
                    m_rows: c_out as u32,
                    k_cols: k_flat as u32,
                    row_bytes: row_b,
                    total_rows: c_out,
                }
            } else if role == TensorRole::MoeExpert3D && shape.len() == 3 {
                let (e, m, k) = (shape[0], shape[1], shape[2]);
                let tot_r = e.saturating_mul(m);
                let lk = k.saturating_mul(elem_mul);
                let row_b = if tot_r > 0 { byte_len / tot_r } else { 0 };
                ResolvedMatrixGeometry {
                    num_experts: e as u32,
                    m_rows: m as u32,
                    k_cols: lk as u32,
                    row_bytes: row_b,
                    total_rows: tot_r,
                }
            } else if shape.len() == 2 {
                let (m, k) = (shape[0], shape[1]);
                let lk = k.saturating_mul(elem_mul);
                let row_b = if m > 0 { byte_len / m } else { 0 };
                ResolvedMatrixGeometry {
                    num_experts: 1,
                    m_rows: m as u32,
                    k_cols: lk as u32,
                    row_bytes: row_b,
                    total_rows: m,
                }
            } else {
                let ew = elem_byte_width.max(1);
                let ne = shape.iter().copied().fold(1usize, usize::saturating_mul);
                ResolvedMatrixGeometry {
                    num_experts: 1,
                    m_rows: ne as u32,
                    k_cols: 1,
                    row_bytes: ew,
                    total_rows: ne,
                }
            }
        }
    }
}

/// Resolve whether a checkpoint ties its input token embedding table to its output language-model head.
///
/// Exactness: Checks nested multimodal language-model sub-configs (`text_config`, `language_config`,
/// `llm_config`, `decoder`) first when explicitly configured as a boolean, then top-level
/// `tie_word_embeddings`, and finally falls back to checking whether a token-embedding source tensor
/// exists without any standalone output head tensor.
///
/// Used by: `quantize_model_streaming` in `checkpoint_packager` and
/// `quantize_safetensors_streaming_v3` in `lsi4_container`.
/// Calls: `is_tied_embed_source_tensor`, `is_lm_head_tensor_name`.
pub fn detect_tie_word_embeddings<'a, I>(tensor_names: I, config_json: Option<&Value>) -> bool
where
    I: IntoIterator<Item = &'a str>,
{
    if let Some(cfg) = config_json {
        for sub_key in ["text_config", "language_config", "llm_config", "decoder"] {
            if let Some(b) = cfg
                .get(sub_key)
                .and_then(|sub| sub.get("tie_word_embeddings"))
                .and_then(|v| v.as_bool())
            {
                return b;
            }
        }
        if let Some(b) = cfg.get("tie_word_embeddings").and_then(|v| v.as_bool()) {
            return b;
        }
    }
    let mut has_embed_source = false;
    let mut has_lm_head = false;
    for name in tensor_names {
        if is_tied_embed_source_tensor(name) {
            has_embed_source = true;
        }
        if is_lm_head_tensor_name(name) {
            has_lm_head = true;
        }
    }
    has_embed_source && !has_lm_head
}

/// Round multi-chunk `chunk_rows` to whole-expert multiples (`k * m_rows`, `>= m_rows`, clamped to
/// `total_rows`) when `role == TensorRole::MoeExpert3D` so no expert ever straddles a chunk boundary.
///
/// Used by: `quantize_shard_to_safetensors` in `checkpoint_packager` and
/// `quantize_safetensors_streaming_v3` in `lsi4_container`.
/// Calls: None (pure integer arithmetic).
#[inline]
pub fn align_chunk_rows_for_role(
    role: TensorRole,
    m_rows: usize,
    total_rows: usize,
    chunk_rows: usize,
) -> usize {
    if total_rows == 0 {
        return chunk_rows.max(1);
    }
    if role == TensorRole::MoeExpert3D && m_rows > 0 {
        let experts_per_chunk = (chunk_rows / m_rows).max(1);
        return experts_per_chunk
            .saturating_mul(m_rows)
            .min(total_rows)
            .max(1);
    }
    chunk_rows.min(total_rows).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_lm_head_and_tied_embed_discovery_multimodal() {
        assert!(is_lm_head_tensor_name("lm_head.weight"));
        assert!(is_lm_head_tensor_name("lm_head.qweight"));
        assert!(is_lm_head_tensor_name("lm_head.weight_packed"));
        assert!(is_lm_head_tensor_name("language_model.lm_head.weight"));
        assert!(is_lm_head_tensor_name("decoder.lm_head.qweight"));
        assert!(is_lm_head_tensor_name("embed_out.weight"));
        assert!(is_lm_head_tensor_name("language_model.embed_out.weight"));
        assert!(is_lm_head_tensor_name("output.weight"));
        assert!(is_lm_head_tensor_name("language_model.output.weight"));

        assert!(!is_lm_head_tensor_name("lm_head.bias"));
        assert!(!is_lm_head_tensor_name("lm_head.weight_scale"));
        assert!(!is_lm_head_tensor_name("encoder.layer.0.attention.output.weight"));
        assert!(!is_lm_head_tensor_name("model.layers.0.mlp.output.weight"));

        assert!(is_tied_embed_source_tensor("model.embed_tokens.weight"));
        assert!(is_tied_embed_source_tensor("language_model.model.embed_tokens.weight"));
        assert!(is_tied_embed_source_tensor("gpt_neox.embed_in.weight"));
        assert!(!is_tied_embed_source_tensor("model.embed_tokens.weight_scale"));
        assert!(!is_tied_embed_source_tensor("vision_model.embeddings.position_embedding.weight"));

        let vlm_cfg = json!({
            "architectures": ["LlavaForConditionalGeneration"],
            "tie_word_embeddings": false,
            "text_config": { "tie_word_embeddings": true }
        });
        assert!(detect_tie_word_embeddings(
            ["language_model.model.embed_tokens.weight"],
            Some(&vlm_cfg),
        ));
        assert!(detect_tie_word_embeddings(
            ["language_model.model.embed_tokens.weight", "vision_tower.proj.weight"],
            None,
        ));
        assert!(!detect_tie_word_embeddings(
            ["language_model.model.embed_tokens.weight", "language_model.lm_head.weight"],
            None,
        ));
    }

    #[test]
    fn test_multimodal_audio_video_and_moe_tensor_roles_and_eligibility() {
        // Audio 1D convolutions and 3D positional embeddings
        assert_eq!(
            classify_tensor_role("audio_tower.conv1.weight", &[1280, 128, 3], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("audio_tower.conv2.weight", &[1280, 1280, 3], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("feature_extractor.conv_layers.0.conv.weight", &[512, 1, 10], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("encoder.pos_conv_embed.conv.weight", &[768, 48, 128], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("model.encoder.embed_positions.weight", &[1, 1500, 1280], false),
            TensorRole::GenericNd
        );

        // Vision / video 4D Conv2d, 5D Conv3d, and 3D/4D learned positional/token buffers
        assert_eq!(
            classify_tensor_role("vision_tower.patch_embed.proj.weight", &[1152, 3, 14, 14], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("visual.patch_embed.proj.weight", &[1280, 3, 2, 14, 14], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("vision_model.embeddings.patch_embedding.weight", &[1152, 3, 14, 14], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("backbone.stages.1.downsample.1.weight", &[256, 128, 2, 2], false),
            TensorRole::Conv1dWeight
        );
        assert_eq!(
            classify_tensor_role("vision_tower.attn.rel_pos_h.weight", &[16, 64, 3, 3], false),
            TensorRole::GenericNd
        );
        assert_eq!(
            classify_tensor_role("vision_tower.pos_embed", &[1, 729, 1152], false),
            TensorRole::GenericNd
        );
        assert_eq!(
            classify_tensor_role("vision_tower.cls_token", &[1, 1, 1152], false),
            TensorRole::GenericNd
        );

        // Standalone 2D raw Parameters vs eligible 2D Linear / Embedding / Conv weights (including unaligned SigLIP)
        assert!(is_standalone_non_linear_param_name("qformer.query_tokens"));
        assert!(is_standalone_non_linear_param_name("vision_tower.attn.in_proj_weight"));
        assert!(is_standalone_non_linear_param_name("model.image_newline"));
        assert!(is_standalone_non_linear_param_name("logit_scale"));
        assert!(!is_standalone_non_linear_param_name(
            "vision_model.embeddings.position_embedding.weight"
        ));
        assert!(!is_standalone_non_linear_param_name(
            "vision_model.encoder.layers.0.mlp.fc1.weight"
        ));

        assert!(can_quantize_safetensors_tensor(
            "audio_tower.conv1.weight",
            &[1280, 128, 3],
            "BF16",
            TensorRole::Conv1dWeight,
            false,
            false,
        ));
        assert!(can_quantize_safetensors_tensor(
            "vision_tower.patch_embed.proj.weight",
            &[1152, 3, 14, 14],
            "BF16",
            TensorRole::Conv1dWeight,
            false,
            false,
        ));
        assert!(can_quantize_safetensors_tensor(
            "visual.patch_embed.proj.weight",
            &[1280, 3, 2, 14, 14],
            "BF16",
            TensorRole::Conv1dWeight,
            false,
            false,
        ));
        // Depthwise (`shape[1] == 1`) and small-channel (`shape[0] < 16`) Conv stay Passthrough
        assert!(!can_quantize_safetensors_tensor(
            "feature_extractor.conv_layers.0.conv.weight",
            &[512, 1, 10],
            "BF16",
            TensorRole::Conv1dWeight,
            false,
            false,
        ));
        assert!(!can_quantize_safetensors_tensor(
            "tiny_conv.weight",
            &[8, 64, 3],
            "BF16",
            TensorRole::Conv1dWeight,
            false,
            false,
        ));

        // Canonical matrix geometry resolver across Conv1d/2d/3d, MoeExpert3D, GPTQ, AWQ, and 2D Linear
        assert_eq!(
            resolve_matrix_geometry_for_role(
                TensorRole::Conv1dWeight,
                &[1280, 3, 2, 14, 14],
                1280 * 1176 * 2,
                2,
                PackLayout::Row,
                false,
                false,
            ),
            ResolvedMatrixGeometry {
                num_experts: 1,
                m_rows: 1280,
                k_cols: 1176,
                row_bytes: 1176 * 2,
                total_rows: 1280,
            }
        );
        assert_eq!(
            resolve_matrix_geometry_for_role(
                TensorRole::MoeExpert3D,
                &[8, 1024, 2048],
                8 * 1024 * 2048 * 2,
                2,
                PackLayout::Row,
                false,
                false,
            ),
            ResolvedMatrixGeometry {
                num_experts: 8,
                m_rows: 1024,
                k_cols: 2048,
                row_bytes: 2048 * 2,
                total_rows: 8192,
            }
        );
        assert_eq!(
            resolve_matrix_geometry_for_role(
                TensorRole::LinearWeight2D,
                &[512, 4096],
                512 * 4096 * 4,
                4,
                PackLayout::GptqK8NI32,
                false,
                true,
            ),
            ResolvedMatrixGeometry {
                num_experts: 1,
                m_rows: 4096,
                k_cols: 4096,
                row_bytes: 2048,
                total_rows: 4096,
            }
        );
        assert!(!can_quantize_safetensors_tensor(
            "qformer.query_tokens",
            &[32, 768],
            "BF16",
            TensorRole::LinearWeight2D,
            false,
            false,
        ));
        assert!(!can_quantize_safetensors_tensor(
            "vision_tower.attn.in_proj_weight",
            &[3456, 1152],
            "BF16",
            TensorRole::LinearWeight2D,
            false,
            false,
        ));
        assert!(can_quantize_safetensors_tensor(
            "vision_model.embeddings.position_embedding.weight",
            &[729, 1152],
            "BF16",
            TensorRole::LinearWeight2D,
            false,
            false,
        ));
        assert!(can_quantize_safetensors_tensor(
            "vision_model.encoder.layers.0.mlp.fc1.weight",
            &[4304, 1152],
            "BF16",
            TensorRole::LinearWeight2D,
            false,
            false,
        ));

        // Nested 2D LM head and 2D/3D Mixture-of-Experts weights
        assert_eq!(
            classify_tensor_role("language_model.lm_head.weight", &[151936, 2048], false),
            TensorRole::EmbedOrTiedLmHead
        );
        assert_eq!(
            classify_tensor_role("model.layers.0.mlp.gate.weight", &[64, 2048], false),
            TensorRole::MoeRouterGate
        );
        assert_eq!(
            classify_tensor_role("model.layers.0.mlp.shared_expert_gate.weight", &[1, 2048], false),
            TensorRole::MoeRouterGate
        );
        assert_eq!(
            classify_tensor_role("model.layers.0.mlp.experts.gate_up_proj", &[8, 2048, 1024], false),
            TensorRole::MoeExpert3D
        );
        assert_eq!(
            classify_tensor_role("model.layers.0.mlp.experts.down_proj", &[8, 1024, 1024], false),
            TensorRole::MoeExpert3D
        );
        assert_eq!(
            classify_tensor_role("model.layers.0.block_sparse_moe.experts.w1", &[8, 1024, 1024], false),
            TensorRole::MoeExpert3D
        );
        assert!(can_quantize_safetensors_tensor(
            "model.layers.0.mlp.experts.gate_up_proj",
            &[8, 2048, 1024],
            "BF16",
            TensorRole::MoeExpert3D,
            false,
            false,
        ));

        // Expert-aligned multi-chunk row rounding
        assert_eq!(
            align_chunk_rows_for_role(TensorRole::MoeExpert3D, 48, 384, 112),
            96
        );
        assert_eq!(
            align_chunk_rows_for_role(TensorRole::MoeExpert3D, 128, 512, 64),
            128
        );
        assert_eq!(
            align_chunk_rows_for_role(TensorRole::LinearWeight2D, 256, 256, 64),
            64
        );
    }

    #[test]
    fn test_is_2d_moe_expert_tensor_name_and_encode_role() {
        for exp_w in [
            "model.layers.0.mlp.experts.0.gate_proj.weight",
            "model.layers.0.mlp.experts.0.up_proj.weight",
            "model.layers.0.mlp.experts.0.down_proj.weight",
            "language_model.model.layers.15.mlp.experts.63.down_proj.weight",
            "model.layers.0.block_sparse_moe.experts.7.w1.weight",
            "model.layers.0.block_sparse_moe.experts.7.w2.weight",
            "model.layers.0.block_sparse_moe.experts.7.w3.weight",
            "model.layers.0.ffn.expert.2.gate_proj.weight",
            "model.layers.0.moe.0.up_proj.weight",
            "experts.0.gate_proj.qweight",
        ] {
            assert!(
                is_2d_moe_expert_tensor_name(exp_w),
                "expected 2D MoE expert match for {exp_w}"
            );
            assert_eq!(
                resolve_bitlock_v3_encode_role(exp_w, TensorRole::LinearWeight2D, DtypeCode::BF16),
                TensorRole::MoeExpert3D
            );
            assert_eq!(
                resolve_bitlock_v3_encode_role(exp_w, TensorRole::LinearWeight2D, DtypeCode::I8),
                TensorRole::LinearWeight2D
            );
        }

        for non_exp in [
            "model.layers.0.mlp.gate.weight",
            "model.layers.0.block_sparse_moe.gate.weight",
            "model.layers.0.mlp.router.weight",
            "model.layers.0.mlp.shared_expert_gate.weight",
            "model.layers.0.mlp.shared_expert.gate_proj.weight",
            "model.layers.0.mlp.experts.0.gate_proj.bias",
            "model.layers.0.mlp.experts.0.gate_proj.weight_scale",
            "model.layers.0.mlp.experts.0.norm.weight",
            "model.layers.0.mlp.gate_proj.weight",
            "model.layers.0.self_attn.q_proj.weight",
            "lm_head.weight",
        ] {
            assert!(
                !is_2d_moe_expert_tensor_name(non_exp),
                "expected non-expert rejection for {non_exp}"
            );
            assert_eq!(
                resolve_bitlock_v3_encode_role(non_exp, TensorRole::LinearWeight2D, DtypeCode::BF16),
                TensorRole::LinearWeight2D
            );
        }
    }
}
