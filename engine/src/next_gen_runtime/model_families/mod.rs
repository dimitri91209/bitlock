// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Model-Family registry, configuration/weight resolvers, per-family decoder stacks,
//! startup decode graph orchestration, and Qwen4 loader/MTP modules
//! (`engine/src/next_gen_runtime/model_families/`).
//!
//! Each supported architecture family lives in its own isolated file behind a shared
//! [`ModelFamilySpec`] descriptor and [`detect_model_family`] router so new model families
//! can be added or removed cleanly without growing `transformer_runner.rs` or
//! `qwen4_layer_dispatch.rs`.
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, qwen4_layer_dispatch, attention}`.
//! Calls: Re-exports `config_and_weights`, `decode_graphs`, `decode_profiler`, `gpt_neox`,
//!        `qwen4_loader`, `qwen4_mtp`, and `standard_decoder`.

pub mod config_and_weights;
pub mod decode_graphs;
pub mod decode_profiler;
pub mod gpt_neox;
pub mod qwen4_loader;
pub mod qwen4_mtp;
pub mod standard_decoder;

pub use config_and_weights::{
    LayerFfnWeights, LayerQkvWeights, NextGenModelConfig, ResolvedLayerWeights,
    ResolvedModelWeights, SharedExpertWeights,
};
pub use decode_graphs::CachedDecodeGraphs;
pub use gpt_neox::GptNeoXFamily;
pub use qwen4_loader::Qwen4HybridFamily;
pub use qwen4_mtp::Qwen4MtpState;
pub use standard_decoder::StandardDecoderFamily;

use crate::next_gen_runtime::attention::AttentionKind;
use crate::next_gen_runtime::kv_cache::KvCacheKind;
use crate::next_gen_runtime::qwen4_config::Qwen4ExpConfig;
use std::path::Path;

/// Canonical model architecture families supported by the modular BitLock runtime.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ModelFamilyKind {
    /// RMSNorm decoder stack (Llama, Qwen2, Qwen3, OLMoE, Mistral, DeepSeek, multimodal decoders).
    StandardDecoder,
    /// GPT-NeoX LayerNorm + interleaved QKV + partial RoPE + GELU MLP (Pythia).
    GptNeoX,
    /// Qwen4 Hybrid (Hyper-Connections + GDN linear attention + QSA sparse `NVFP4` KV + PLE + 512-expert MoE).
    Qwen4Hybrid,
}

/// Drop-in capability descriptor implemented by every model-family module.
pub trait ModelFamilySpec {
    fn kind(&self) -> ModelFamilyKind;
    fn name(&self) -> &'static str;
    fn uses_layernorm(&self) -> bool;
    fn default_attention_kind(&self) -> AttentionKind;
    fn default_kv_cache_kind(&self) -> KvCacheKind;
}

/// Resolve the [`ModelFamilyKind`] for a checkpoint directory and parsed `config.json` `model_type`.
#[inline]
pub fn detect_model_family(model_dir: Option<&Path>, model_type: &str) -> ModelFamilyKind {
    if let Some(dir) = model_dir {
        if Qwen4ExpConfig::is_qwen4_exp_dir(dir) {
            return ModelFamilyKind::Qwen4Hybrid;
        }
    }
    if model_type.eq_ignore_ascii_case("gpt_neox") {
        ModelFamilyKind::GptNeoX
    } else if model_type.eq_ignore_ascii_case("qwen4_exp") {
        ModelFamilyKind::Qwen4Hybrid
    } else {
        ModelFamilyKind::StandardDecoder
    }
}

/// Look up the static [`ModelFamilySpec`] descriptor for a [`ModelFamilyKind`].
#[inline]
pub fn family_spec(kind: ModelFamilyKind) -> &'static dyn ModelFamilySpec {
    static STANDARD: StandardDecoderFamily = StandardDecoderFamily;
    static GPT_NEOX: GptNeoXFamily = GptNeoXFamily;
    static QWEN4: Qwen4HybridFamily = Qwen4HybridFamily;
    match kind {
        ModelFamilyKind::StandardDecoder => &STANDARD,
        ModelFamilyKind::GptNeoX => &GPT_NEOX,
        ModelFamilyKind::Qwen4Hybrid => &QWEN4,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::attention::{
        AttentionDescriptor, GptNeoXAttention, Qwen4GdnAttention, Qwen4QsaAttention,
        StandardGqaAttention,
    };

    #[test]
    fn drop_in_model_family_and_attention_registry_maps_all_families() {
        assert_eq!(detect_model_family(None, "llama"), ModelFamilyKind::StandardDecoder);
        assert_eq!(detect_model_family(None, "qwen3"), ModelFamilyKind::StandardDecoder);
        assert_eq!(detect_model_family(None, "olmoe"), ModelFamilyKind::StandardDecoder);
        assert_eq!(detect_model_family(None, "gpt_neox"), ModelFamilyKind::GptNeoX);
        assert_eq!(detect_model_family(None, "qwen4_exp"), ModelFamilyKind::Qwen4Hybrid);

        let std_spec = family_spec(ModelFamilyKind::StandardDecoder);
        assert!(!std_spec.uses_layernorm());
        assert_eq!(std_spec.default_attention_kind(), AttentionKind::StandardGqa);
        assert_eq!(std_spec.default_kv_cache_kind(), KvCacheKind::DenseStatic);

        let neox_spec = family_spec(ModelFamilyKind::GptNeoX);
        assert!(neox_spec.uses_layernorm());
        assert_eq!(
            neox_spec.default_attention_kind(),
            AttentionKind::GptNeoXPartialRopeGqa
        );

        let q4_spec = family_spec(ModelFamilyKind::Qwen4Hybrid);
        assert_eq!(q4_spec.default_attention_kind(), AttentionKind::Qwen4QsaSparse);
        assert_eq!(q4_spec.default_kv_cache_kind(), KvCacheKind::PagedNvfp4Slab);

        assert_eq!(StandardGqaAttention.kind(), AttentionKind::StandardGqa);
        assert_eq!(GptNeoXAttention.kind(), AttentionKind::GptNeoXPartialRopeGqa);
        assert_eq!(Qwen4QsaAttention.kind(), AttentionKind::Qwen4QsaSparse);
        assert_eq!(Qwen4GdnAttention.kind(), AttentionKind::Qwen4GdnLinear);
        assert!(Qwen4QsaAttention.uses_sparse_blocks());
        assert!(!Qwen4GdnAttention.uses_sparse_blocks());
    }
}
