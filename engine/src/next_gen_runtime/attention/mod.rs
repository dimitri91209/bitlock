// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Attention mechanisms (`engine/src/next_gen_runtime/attention/`).
//!
//! Separates each attention mechanism into its own self-contained file behind a shared
//! [`AttentionDescriptor`] metadata interface so adding a new attention variant (e.g. MLA,
//! sliding-window, linear attention, or sparse block attention) requires only adding a new
//! submodule here instead of modifying the core transformer runner loop.
//!
//! Used by: `crate::next_gen_runtime::{model_families, transformer_runner, qwen4_layer_dispatch}`.
//! Calls: Re-exports `standard_gqa`, `gpt_neox_attention`, and `qwen4_qsa_gdn`.

pub mod gpt_neox_attention;
pub mod qwen4_qsa_gdn;
pub mod standard_gqa;

pub use gpt_neox_attention::{
    record_gpt_neox_attention_standard, GptNeoXAttention,
};
pub use qwen4_qsa_gdn::{
    record_qwen4_gdn_attention_block, record_qwen4_qsa_attention_block, Qwen4GdnAttention,
    Qwen4QsaAttention,
};
pub use standard_gqa::{record_standard_gqa_attention, StandardGqaAttention};

/// Canonical attention mechanism families supported by BitLock.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum AttentionKind {
    /// Grouped-Query Attention with full/partial RoPE, optional QK-Norm, and optional 3D M-RoPE.
    StandardGqa,
    /// GPT-NeoX interleaved QKV + partial rotary embedding + Causal GQA.
    GptNeoXPartialRopeGqa,
    /// Qwen4 Query-Sparse Attention (`NVFP4` KV cache + block-key top-K scoring + G12 decode).
    Qwen4QsaSparse,
    /// Qwen4 Gated DeltaNet recurrent linear attention (`conv1d` + fused recurrent state + gated RMSNorm).
    Qwen4GdnLinear,
}

/// Drop-in capability descriptor implemented by every attention module.
pub trait AttentionDescriptor {
    fn kind(&self) -> AttentionKind;
    fn name(&self) -> &'static str;
    fn supports_mrope(&self) -> bool;
    fn uses_sparse_blocks(&self) -> bool;
}
