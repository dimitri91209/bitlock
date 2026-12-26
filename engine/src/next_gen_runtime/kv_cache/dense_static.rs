// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Dense static KV-cache layout (`[layer, n_kv_heads, max_seq_len, head_dim]`) and host
//! gather/scatter helpers (`engine/src/next_gen_runtime/kv_cache/dense_static.rs`).
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, model_families}`.
//! Calls: `crate::backends::vulkan::allocator::VulkanDeviceBuffer`,
//!        `crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::kv_cache::{KvCacheBackend, KvCacheKind};
use crate::next_gen_runtime::vulkan_context::{BufferBinding, NextGenVulkanContext};

/// Element width in bytes for dense KV cache entries (`4` for `FP32`, `2` for `BF16`/`FP16`).
#[inline]
pub const fn dense_kv_elem_bytes(act_dtype: NextGenDtype) -> u64 {
    match act_dtype {
        NextGenDtype::Fp32 => 4,
        _ => 2,
    }
}

/// Byte stride for one decoder layer inside dense `[layer, n_kv_heads, max_seq_len, head_dim]` KV cache.
#[inline]
pub const fn layer_kv_byte_stride(
    num_key_value_heads: u32,
    max_seq_len: u32,
    head_dim: u32,
    act_dtype: NextGenDtype,
) -> u64 {
    (num_key_value_heads as u64)
        * (max_seq_len as u64)
        * (head_dim as u64)
        * dense_kv_elem_bytes(act_dtype)
}

/// Return `(k_binding, v_binding)` sliced to `layer_idx` inside dense K/V cache device buffers.
#[inline]
pub fn layer_kv_bindings(
    kv_cache_k: &VulkanDeviceBuffer,
    kv_cache_v: &VulkanDeviceBuffer,
    layer_idx: usize,
    kv_layer_bytes: u64,
) -> (BufferBinding, BufferBinding) {
    let off = (layer_idx as u64) * kv_layer_bytes;
    (
        BufferBinding::slice(kv_cache_k, off, kv_layer_bytes),
        BufferBinding::slice(kv_cache_v, off, kv_layer_bytes),
    )
}

/// Borrowed descriptor implementing [`KvCacheBackend`] over dense static K/V device buffers.
pub struct DenseStaticKvCacheSpec<'a> {
    pub kv_cache_k: &'a VulkanDeviceBuffer,
    pub kv_cache_v: &'a VulkanDeviceBuffer,
    pub num_layers: u32,
    pub num_key_value_heads: u32,
    pub head_dim: u32,
    pub max_seq_len: u32,
    pub act_dtype: NextGenDtype,
}

impl<'a> KvCacheBackend for DenseStaticKvCacheSpec<'a> {
    #[inline]
    fn kind(&self) -> KvCacheKind {
        KvCacheKind::DenseStatic
    }

    #[inline]
    fn name(&self) -> &'static str {
        "dense_static_kv"
    }

    #[inline]
    fn num_layers(&self) -> u32 {
        self.num_layers
    }

    #[inline]
    fn max_seq_len(&self) -> u32 {
        self.max_seq_len
    }

    #[inline]
    fn layer_bindings(&self, layer_idx: usize) -> Option<(BufferBinding, BufferBinding)> {
        if layer_idx >= self.num_layers as usize {
            return None;
        }
        let stride = layer_kv_byte_stride(
            self.num_key_value_heads,
            self.max_seq_len,
            self.head_dim,
            self.act_dtype,
        );
        Some(layer_kv_bindings(self.kv_cache_k, self.kv_cache_v, layer_idx, stride))
    }

    fn gather_range(
        &self,
        ctx: &NextGenVulkanContext,
        start_tok: u32,
        end_tok: u32,
        dst: &mut [u8],
    ) -> Result<(), String> {
        gather_dense_kv_range(
            ctx,
            self.kv_cache_k,
            self.kv_cache_v,
            self.num_layers,
            self.num_key_value_heads,
            self.head_dim,
            self.max_seq_len,
            start_tok,
            end_tok,
            dst,
        )
    }

    fn scatter_range(
        &self,
        ctx: &NextGenVulkanContext,
        start_tok: u32,
        end_tok: u32,
        src: &[u8],
    ) -> Result<(), String> {
        scatter_dense_kv_range(
            ctx,
            self.kv_cache_k,
            self.kv_cache_v,
            self.num_layers,
            self.num_key_value_heads,
            self.head_dim,
            self.max_seq_len,
            start_tok,
            end_tok,
            src,
        )
    }
}

/// Gather `[start_tok..end_tok)` from VRAM StaticCache (`[layer, n_kv_heads, max_seq_len, head_dim]`)
/// into a canonical linear per-token buffer (`2 * num_layers * n_kv_heads * head_dim * 2` bytes/token).
#[allow(clippy::too_many_arguments)]
pub fn gather_dense_kv_range(
    ctx: &NextGenVulkanContext,
    kv_cache_k: &VulkanDeviceBuffer,
    kv_cache_v: &VulkanDeviceBuffer,
    num_hidden_layers: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    start_tok: u32,
    end_tok: u32,
    dst: &mut [u8],
) -> Result<(), String> {
    if start_tok > end_tok || end_tok > max_seq_len {
        return Err(format!(
            "invalid KV gather range [{}..{}) for max_seq_len {}",
            start_tok, end_tok, max_seq_len
        ));
    }
    let n_tok = (end_tok - start_tok) as usize;
    if n_tok == 0 {
        return Ok(());
    }
    let num_layers = num_hidden_layers as usize;
    let n_kv = num_key_value_heads as usize;
    let hd = head_dim as usize;
    let max_seq = max_seq_len as usize;
    let head_bytes = hd * 2;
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
            let src_off = (((layer * n_kv + head) * max_seq + start_tok as usize) * head_bytes) as u64;
            let k_raw = ctx.download_from_device(kv_cache_k, src_off, span_bytes)?;
            let v_raw = ctx.download_from_device(kv_cache_v, src_off, span_bytes)?;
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

/// Scatter `[start_tok..end_tok)` from a canonical linear per-token buffer back into VRAM
/// StaticCache (`[layer, n_kv_heads, max_seq_len, head_dim]`).
#[allow(clippy::too_many_arguments)]
pub fn scatter_dense_kv_range(
    ctx: &NextGenVulkanContext,
    kv_cache_k: &VulkanDeviceBuffer,
    kv_cache_v: &VulkanDeviceBuffer,
    num_hidden_layers: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    max_seq_len: u32,
    start_tok: u32,
    end_tok: u32,
    src: &[u8],
) -> Result<(), String> {
    if start_tok > end_tok || end_tok > max_seq_len {
        return Err(format!(
            "invalid KV scatter range [{}..{}) for max_seq_len {}",
            start_tok, end_tok, max_seq_len
        ));
    }
    let n_tok = (end_tok - start_tok) as usize;
    if n_tok == 0 {
        return Ok(());
    }
    let num_layers = num_hidden_layers as usize;
    let n_kv = num_key_value_heads as usize;
    let hd = head_dim as usize;
    let max_seq = max_seq_len as usize;
    let head_bytes = hd * 2;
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
            let dst_off = (((layer * n_kv + head) * max_seq + start_tok as usize) * head_bytes) as u64;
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
            ctx.upload_into_device(kv_cache_k, dst_off, &k_tmp)?;
            ctx.upload_into_device(kv_cache_v, dst_off, &v_tmp)?;
        }
    }
    Ok(())
}
