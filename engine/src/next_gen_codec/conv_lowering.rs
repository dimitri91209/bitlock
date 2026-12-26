// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Exact lossless lowering of multimodal `Conv1d`, `Conv2d`, and `Conv3d` weights
//! into 2D `[M = C_out, K = C_in * prod(kernel_dims)]` matrices for standard
//! `next_gen_codec` tile encoding, with `100%` bit-exact shape restoration on verify.
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`.
//! Calls: `binary_format::SourceLayout`.

use crate::next_gen_codec::binary_format::SourceLayout;

/// Classify a tensor's shape into a lowered 2D `(m, k)` and `SourceLayout` if it is a
/// compressible `Conv1d` (`[C_out, C_in, K_t]`), `Conv2d` (`[C_out, C_in, K_h, K_w]`),
/// or `Conv3d` (`[C_out, C_in, K_t, K_h, K_w]`) weight tensor.
///
/// Note: 3D tensors belonging to MoE experts (`experts` in name) are handled by the
/// 3D MoE slab path, and depthwise 1D convolutions (`depthwise` in name, consumed
/// directly by `elem_residual_and_fusion` `op_kind = 5`) remain verbatim `Passthrough`.
pub fn classify_conv_lowering(name: &str, shape: &[usize]) -> Option<(usize, usize, SourceLayout)> {
    let lower = name.to_ascii_lowercase();
    if lower.contains("experts") || lower.contains("depthwise") {
        return None;
    }
    let is_conv_name = lower.contains("conv")
        || lower.contains("patch_embed")
        || lower.contains("patch_embedding")
        || lower.contains("patch_proj")
        || lower.contains("conv_proj")
        || lower.contains("proj_conv");
    if !is_conv_name {
        return None;
    }
    match shape.len() {
        3 => {
            // Depthwise Conv1d (`[C_out, 1, K_t]`, e.g., GDN/PLE `conv1d.weight [10240, 1, 4]`)
            // is consumed verbatim by `causal_conv1d`, not lowered into 2D GEMM tiles.
            if shape[1] == 1 {
                return None;
            }
            let m = shape[0];
            let k = shape[1].checked_mul(shape[2])?;
            if m > 0 && k > 0 {
                Some((m, k, SourceLayout::Conv1dLowered))
            } else {
                None
            }
        }
        4 => {
            let m = shape[0];
            let k = shape[1].checked_mul(shape[2])?.checked_mul(shape[3])?;
            if m > 0 && k > 0 {
                Some((m, k, SourceLayout::Conv2dLowered))
            } else {
                None
            }
        }
        5 => {
            let m = shape[0];
            let k = shape[1]
                .checked_mul(shape[2])?
                .checked_mul(shape[3])?
                .checked_mul(shape[4])?;
            if m > 0 && k > 0 {
                Some((m, k, SourceLayout::Conv3dLowered))
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Validate that a decoded `[m, k]` lowered convolution matrix matches the exact element
/// count of `orig_shape` (row-major memory layout is bit-for-bit identical between
/// `[C_out, C_in, K...]` and `[C_out, C_in * prod(K...)]`).
pub fn verify_conv_shape_product(orig_shape: &[usize], m: usize, k: usize) -> Result<(), String> {
    if orig_shape.len() < 3 || orig_shape.len() > 5 {
        return Err(format!("Invalid conv orig_shape rank: {:?}", orig_shape));
    }
    let expected_m = orig_shape[0];
    let expected_k: usize = orig_shape[1..].iter().product();
    if expected_m != m || expected_k != k {
        return Err(format!(
            "Conv shape mismatch: orig {:?} -> ({}, {}), got ({}, {})",
            orig_shape, expected_m, expected_k, m, k
        ));
    }
    Ok(())
}
