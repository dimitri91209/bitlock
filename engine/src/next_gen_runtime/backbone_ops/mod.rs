// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact `StickyAccI64` Transformer backbone dispatchers (`RMSNorm`, `LayerNorm`, fused
//! `Add2 + RMSNorm`, `RoPE + StaticCache KV`, `GQA` Causal & Bidirectional Attention,
//! `SwiGLU`, `GELU`, elementwise fusions, and `MoE` top-k routing)
//! (`engine/src/next_gen_runtime/backbone_ops/`).
//!
//! Dispatches the RADV-verified `gpu_vulkan/bin/{backbone_*,rope_*,attn_*,elem_*}.spv`
//! pipelines (`0` double-rounding, `0` `u128`, `0` token flips) directly from
//! `NextGenCommandRecorder`.
//!
//! Organized into single-purpose submodules (`Core Rules 2 & 4`):
//! - `normalization`: `RMSNorm`, fused `Add2 + RMSNorm`, and `LayerNorm` dispatchers.
//! - `rotary_and_attention`: `RoPE`, `MRoPE`, `GPTNeoX` RoPE, and `GQA`/bidirectional attention.
//! - `elementwise_and_router`: `SwiGLU`, `SiLU`, `GELU`, elementwise fusions, and `MoE` top-k router.
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, attention, model_families, qwen4_layer_dispatch, multimodal_vlm, multimodal_audio}`.
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`.

pub mod elementwise_and_router;
pub mod normalization;
pub mod rotary_and_attention;

#[cfg(test)]
mod fp16_backbone_tests;

pub use elementwise_and_router::*;
pub use normalization::*;
pub use rotary_and_attention::*;

use crate::next_gen_runtime::abi::NextGenDtype;

/// Canonical `BITLOCK_GPU_DTYPE_BF16 = 3u` from `gpu_vulkan/include/common_types.glsl`.
pub const BACKBONE_DTYPE_BF16: u32 = 3;

/// Canonical `BITLOCK_GPU_DTYPE_F16 = 4u` from `gpu_vulkan/include/common_types.glsl`.
pub const BACKBONE_DTYPE_F16: u32 = 4;

/// Canonical `BITLOCK_GPU_DTYPE_F32 = 5u` from `gpu_vulkan/include/common_types.glsl`.
pub const BACKBONE_DTYPE_F32: u32 = 5;

/// Map `NextGenDtype` to its canonical `gpu_vulkan/include/common_types.glsl` backbone dtype code.
#[inline]
pub const fn backbone_dtype_code(dtype: NextGenDtype) -> u32 {
    match dtype {
        NextGenDtype::Fp16 => BACKBONE_DTYPE_F16,
        NextGenDtype::Fp32 => BACKBONE_DTYPE_F32,
        _ => BACKBONE_DTYPE_BF16,
    }
}

/// Map a `.safetensors` `orig_dtype` string to its canonical backbone dtype code.
#[inline]
pub fn backbone_dtype_code_from_orig_str(orig_dtype: &str) -> u32 {
    match orig_dtype {
        "F16" | "FP16" | "float16" => BACKBONE_DTYPE_F16,
        "F32" | "FP32" | "float32" => BACKBONE_DTYPE_F32,
        _ => BACKBONE_DTYPE_BF16,
    }
}

/// Pack `(a_dt, b_dt, c_dt, out_dt)` into `ElemFusionPush.dtypes_packed`.
#[inline]
pub const fn elem_residual_and_fusion_dtypes_packed(
    a_dt: u32,
    b_dt: u32,
    c_dt: u32,
    out_dt: u32,
) -> u32 {
    (a_dt & 0xFF) | ((b_dt & 0xFF) << 8) | ((c_dt & 0xFF) << 16) | ((out_dt & 0xFF) << 24)
}
