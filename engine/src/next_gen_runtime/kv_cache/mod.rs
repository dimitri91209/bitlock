// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in KV-cache backends and recurrent state layouts (`engine/src/next_gen_runtime/kv_cache/`).
//!
//! Isolates KV-cache layout, byte-stride math, host checkpoint gather/scatter, and sparse/recurrent
//! state management behind a single modular directory so new KV-cache schemes (paged, quantized,
//! sliding-window, or recurrent) plug in without touching `transformer_runner.rs` or
//! `qwen4_layer_dispatch.rs`.
//!
//! Used by: `crate::next_gen_runtime::{attention, model_families, transformer_runner, qwen4_layer_dispatch}`.
//! Calls: Re-exports `dense_static` and `qwen4_qsa_kv`.

pub mod dense_static;
pub mod qwen4_qsa_kv;

pub use dense_static::{
    gather_dense_kv_range, layer_kv_bindings, layer_kv_byte_stride, scatter_dense_kv_range,
    DenseStaticKvCacheSpec,
};
pub use qwen4_qsa_kv::{
    build_static_yarn_cos_sin_table, pack_gdn_decay_params, Qwen4GdnLayerState, Qwen4QsaKvState,
};

use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

/// Supported drop-in KV-cache storage layouts.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum KvCacheKind {
    /// Dense `[layer, n_kv_heads, max_seq_len, head_dim]` static ring/linear cache (`BF16`/`FP16`/`FP32`).
    DenseStatic,
    /// Paged `NVFP4` Structure-of-Arrays slab + raw-K tail + block-key cache (`Qwen4` QSA).
    PagedNvfp4Slab,
}

/// Drop-in interface implemented by KV-cache backends that support per-layer Vulkan bindings
/// and canonical host-side checkpoint gather/scatter for prefix caching and KV restore.
pub trait KvCacheBackend {
    fn kind(&self) -> KvCacheKind;
    fn name(&self) -> &'static str;
    fn num_layers(&self) -> u32;
    fn max_seq_len(&self) -> u32;
    fn layer_bindings(&self, layer_idx: usize) -> Option<(BufferBinding, BufferBinding)>;
    fn gather_range(
        &self,
        ctx: &NextGenVulkanContext,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String>;
    fn scatter_range(
        &self,
        ctx: &NextGenVulkanContext,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String>;
}
