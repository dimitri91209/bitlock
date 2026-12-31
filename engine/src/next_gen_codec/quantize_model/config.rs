// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Configuration, architecture hints, and summary types for offline BF16/FP16/FP32 quantization.
//!
//! Parses lightweight `config.json` hints (`num_attention_heads`, `num_key_value_heads`,
//! `tie_word_embeddings`) and defines the `QuantizeConfig` / `QuantizeSummary` API structs.
//!
//! Used by: `crate::next_gen_codec::quantize_model`, `crate::cli::commands_quantize`.
//! Calls: `crate::next_gen_codec::roofline_gate::RooflineProfile`, `serde_json`.

use crate::next_gen_codec::roofline_gate::RooflineProfile;
use serde_json::Value;
use std::path::Path;

/// Quantization mode for dense BF16/FP16/FP32 linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeMode {
    /// Universal strict `3`-pass Same-Sign Subtractive Radix-`128` (`Format 10`):
    /// zero `Passthrough` on `2D`/`3D` `BF16` matrices, zero `Tail16`, zero finite scalar `Row-CSR`.
    SubtractiveSevenOctave,
    /// Universal strict `3`-pass Same-Sign Subtractive Radix-`128` (`Format 11`) for `FP16`:
    /// `4`-octave + full `ctz` (`DualDense` 8-octave default), zero `Tail16`, zero finite scalar `Row-CSR`.
    SubtractiveFourOctave,
    /// Lossless `8 + 19`-bit Seven-Octave / `DualDense` `14`-Octave Split-Draft (`Format 12`) for `FP32`.
    SevenOctaveSplitDraftFp32,
    /// Lossless centered `7`-bit SWAR `W8A8 INT8` Split-Draft (`Format 7`) with companion `BF16`
    /// `SubtractiveSevenOctave` (`Format 10`) tensors.
    Int8SplitDraft,
}

impl SpeculativeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::SubtractiveSevenOctave => "subtractive_seven_octave",
            Self::SubtractiveFourOctave => "subtractive_four_octave",
            Self::SevenOctaveSplitDraftFp32 => "seven_octave_split_draft_fp32",
            Self::Int8SplitDraft => "int8_split_draft",
        }
    }
}

/// Optional architecture hints parsed from `config.json` (used for tied heads & GQA co-perm).
#[derive(Debug, Clone, Default)]
pub struct ModelArchHints {
    pub tie_word_embeddings: bool,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
}

impl ModelArchHints {
    /// Parse `config.json` if present in a checkpoint directory.
    pub fn from_config_json(config_path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(config_path) else {
            return Self::default();
        };
        let Ok(root) = serde_json::from_str::<Value>(&text) else {
            return Self::default();
        };
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let tie = root
            .get("tie_word_embeddings")
            .or_else(|| text_cfg.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let num_q = text_cfg
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let num_kv = text_cfg
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .or(num_q);
        let hidden = text_cfg
            .get("hidden_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let head_dim = text_cfg
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .or_else(|| match (hidden, num_q) {
                (Some(h), Some(q)) if q > 0 && h % q == 0 => Some(h / q),
                _ => None,
            });
        Self {
            tie_word_embeddings: tie,
            num_attention_heads: num_q,
            num_key_value_heads: num_kv,
            head_dim,
        }
    }
}

/// Configuration for `quantize_bf16_safetensors`.
#[derive(Debug, Clone)]
pub struct QuantizeConfig {
    pub speculative_mode: SpeculativeMode,
    pub enable_paired_copermute: bool,
    pub enable_column_shift: bool,
    pub enable_moe_3d_fusion: bool,
    pub arch_hints: ModelArchHints,
    pub roofline: RooflineProfile,
}

impl Default for QuantizeConfig {
    fn default() -> Self {
        Self {
            speculative_mode: SpeculativeMode::SubtractiveSevenOctave,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints::default(),
            roofline: RooflineProfile::default(),
        }
    }
}

impl QuantizeConfig {
    /// Default configuration for `FP16` checkpoints (`FormatId::Fp16SubtractiveFourOctave = 11`).
    pub fn default_fp16() -> Self {
        Self {
            speculative_mode: SpeculativeMode::SubtractiveFourOctave,
            enable_paired_copermute: false,
            enable_column_shift: false,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints::default(),
            roofline: RooflineProfile::default(),
        }
    }

    /// Default configuration for `FP32` checkpoints (`FormatId::Fp32SevenOctaveSplitDraft = 12`).
    pub fn default_fp32() -> Self {
        Self {
            speculative_mode: SpeculativeMode::SevenOctaveSplitDraftFp32,
            enable_paired_copermute: false,
            enable_column_shift: false,
            enable_moe_3d_fusion: false,
            arch_hints: ModelArchHints::default(),
            roofline: RooflineProfile::default(),
        }
    }

    /// Default configuration for `W8A8 INT8` checkpoints (`FormatId::Int8Centered7BitSwarTile = 7`
    /// with companion `BF16` `FormatId::Bf16SubtractiveSevenOctave = 10`).
    pub fn default_int8() -> Self {
        Self {
            speculative_mode: SpeculativeMode::Int8SplitDraft,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints::default(),
            roofline: RooflineProfile::default(),
        }
    }
}

/// Summary metrics emitted after quantizing a `.safetensors` shard.
#[derive(Debug, Clone)]
pub struct QuantizeSummary {
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub encoded_count: usize,
    pub passthrough_count: usize,
    pub fused_moe_slabs: usize,
    pub conv_lowered_count: usize,
}
