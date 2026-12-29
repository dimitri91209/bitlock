// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Standalone `Qwen4VisionFrontend` (`qwen4_exp_vision`, `27`-layer `Qwen3VL`-compatible ViT)
//! for `next_gen_runtime` (`S7`, `docs/QWEN4_EXP_NVFP4_IMPLEMENTATION_SPEC.md` §7).
//!
//! Kept strictly separate from `UniversalVlm` (`multimodal_vlm.rs`, `Core Rule 2` — zero
//! `if is_qwen4` branches inside `UniversalVlm`), reusing only its input/media value types
//! (`VlmImageInput`, `VlmVideoInput`, `encode_f32_to_dtype_bytes`) and `qwen4_config.rs`
//! (`Qwen4VisionConfig`, `Qwen4SpecialTokens`).
//!
//! Pure-integer math mandate (`Rule #1`, `Core Rule 14`):
//!   - Q30 bilinear `pos_embed` table mirrors `Qwen4VisionPosEmbedQ30.lean` bit-for-bit (`0` floats).
//!   - `scatter_map`, `M-RoPE` coordinates, and `rope_delta` are 100% integer arithmetic.
//!   - Hardware float is used strictly for `inv_freq` (`pow` -> `cos`/`sin` inside `backbone/`).
//!
//! Pipeline (single command buffer, `0` intermediate waits):
//!   host flatten `[n_patch, 1536]` (`stride == kernel == (2, 16, 16)`)
//!     -> `patch_embed` BF16 GEMM (`[1152, 1536] + bias`)
//!     -> `vision_bf16_pos_embed_bilinear_add_core13` (`0 OpTypeFloat`, Q30 dyadic, `StickyAccI64`)
//!     -> `27x` blocks: `layernorm(1e-6)` -> `qkv` GEMM -> `vision_rope_2d_split_qkv`
//!          -> `attn_batched_gqa_or_bi` (per segment, `flags=2` interleaved)
//!          -> `proj` GEMM -> `add2` -> `layernorm(1e-6)` -> `fc1` GEMM
//!          -> `elem_gelu(tanh=true)` -> `fc2` GEMM -> `add2`
//!     -> `merger.norm` (`layernorm(1e-6)`, pre-shuffle `[1152]`)
//!     -> `vision_bf16_spatial_merge_2x2_core13` (`0 OpTypeFloat`, pure copy -> `[n_merged, 4608]`)
//!     -> `merger.linear_fc1` GEMM -> `elem_gelu(tanh=merger_gelu_tanh)` -> `merger.linear_fc2` GEMM
//!     -> `visual_embeds_buf [n_merged, 2560]` (consumed by `embed_bf16_hyperconn_gather_core13` scatter hook).
//!
//! Used by: `crate::next_gen_runtime::transformer_runner` (S7/S8 wiring).
//! Calls: `crate::next_gen_runtime::{abi, backbone_ops, buffer_arena, dispatch_matrix,
//!        multimodal_vlm, qwen4_config, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    FormatId, MatrixPushConstants, NextGenDtype, NextGenLayoutKind,
};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, record_attn_bidirectional_typed, record_elem_gelu,
    record_elem_residual_add, record_layernorm,
};
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::dispatch_matrix::{record_linear_with_dtype, MatrixDispatchScratch};
use crate::next_gen_runtime::multimodal_vlm::{
    encode_f32_to_dtype_bytes, VlmImageInput, VlmVideoInput,
};
use crate::next_gen_runtime::qwen4_config::{Qwen4SpecialTokens, Qwen4VisionConfig};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use bytemuck::{Pod, Zeroable};
use std::sync::Arc;

/// `qwen4_exp_vision` LayerNorm epsilon (`config.json`, NOT `UniversalVlm`'s `1e-5`).
pub const QWEN4_VISION_LAYERNORM_EPS_BITS: u32 = 1e-6f32.to_bits();
/// Default `qwen4_exp_vision` 2D RoPE base frequency (`Qwen3VLVisionRotaryEmbedding`).
pub const QWEN4_VISION_ROPE_THETA: f32 = 10_000.0;
/// Sentinel indicating a text token (not replaced by a visual embedding) in `scatter_map`.
pub const SCATTER_MAP_TEXT_SENTINEL: u32 = 0xFFFF_FFFF;
/// Default static patch scratch capacity (`64x64` = `1024x1024` image or `8f@512x512` video).
pub const DEFAULT_MAX_STATIC_PATCHES: usize = 4_096;
/// Exact Q30 unity scale (`2^30`, matching `Qwen4VisionPosEmbedQ30.lean::q30Scale`).
pub const Q30_SCALE: u64 = 1u64 << 30;
/// Default shader workgroup size for the 3 tiny `S7` vision shaders (matches `NEXT_GEN_EXTRA_SHADERS.json`).
const VISION_SHADER_LOCAL_X: u32 = 128;

/// Push constants for `gpu_vulkan/backbone/vision_rope_2d_split_qkv.comp` (`24 B <= 128 B`).
#[repr(C)]
#[derive(Clone, Copy, Debug, Default, Pod, Zeroable)]
pub struct VisionRope2dSplitQkvPush {
    pub n_patch: u32,
    pub n_heads: u32,
    pub head_dim: u32,
    pub half_rot: u32,
    pub dtypes_packed: u32,
    pub flags: u32,
}

/// One media segment (image or video) in prompt order for multi-media batches.
#[derive(Clone, Debug, PartialEq)]
pub enum Qwen4MediaSegment {
    Image(VlmImageInput),
    Video(VlmVideoInput),
}

/// Output of [`build_scatter_map_and_rope_delta`], fixing both `transformer_runner.rs` bugs:
/// - BUG #1: `rope_delta` applied to subsequent text chunks, `N=1` decode, and spec verify.
/// - BUG #2: `scatter_map` sliced per prefill chunk (`offset >= 0`), never `offset == 0`-only.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Qwen4MultimodalPlan {
    pub scatter_map: Vec<u32>,
    pub mrope_positions: Vec<[u32; 3]>,
    pub rope_delta: i64,
    pub total_mm_tokens: usize,
}

/// Pure-integer 1D Q30 axis interpolation matching `Qwen4VisionPosEmbedQ30.lean::interpAxisQ30`.
/// Returns `(idx0, idx1, frac_q30)` where `0 <= frac_q30 <= 2^30`.
#[inline]
pub fn interp_axis_q30(src_len: u32, dst_len: u32, idx: u32) -> (u32, u32, u64) {
    if dst_len <= 1 || src_len <= 1 {
        return (0, 0, 0);
    }
    let pos_num = (idx as u64) * ((src_len - 1) as u64);
    let denom = (dst_len - 1) as u64;
    let i0 = pos_num / denom;
    let rem = pos_num % denom;
    let i1 = if rem == 0 {
        i0
    } else if i0 + 1 < src_len as u64 {
        i0 + 1
    } else {
        i0
    };
    let frac_q30 = (rem * Q30_SCALE) / denom;
    (i0 as u32, i1 as u32, frac_q30)
}

/// Pure-integer 2D Q30 bilinear weights matching `Qwen4VisionPosEmbedQ30.lean::bilinearWeightsQ30`.
/// Guarantees `q00 + q01 + q10 + q11 == 2^30` exactly (`0` floats).
#[inline]
pub fn bilinear_weights_q30(h_frac: u64, w_frac: u64) -> [u32; 4] {
    let h0 = Q30_SCALE - h_frac;
    let h1 = h_frac;
    let w0 = Q30_SCALE - w_frac;
    let w1 = w_frac;
    let q00 = (h0 * w0) / Q30_SCALE;
    let q01 = (h0 * w1) / Q30_SCALE;
    let q10 = (h1 * w0) / Q30_SCALE;
    let q11 = Q30_SCALE - (q00 + q01 + q10);
    [q00 as u32, q01 as u32, q10 as u32, q11 as u32]
}

/// Precompute the `[h_grid * w_grid * 8]` `u32` lookup table for
/// `vision_bf16_pos_embed_bilinear_add_core13.comp`: each spatial patch stores
/// `{idx00, idx01, idx10, idx11, q00, q01, q10, q11}` (`0` floats, `< 50 us`).
pub fn build_bilinear_q30_table(src_h: u32, src_w: u32, dst_h: u32, dst_w: u32) -> Vec<u32> {
    let mut table = Vec::with_capacity((dst_h as usize) * (dst_w as usize) * 8);
    for dh in 0..dst_h {
        let (h0, h1, h_frac) = interp_axis_q30(src_h, dst_h, dh);
        for dw in 0..dst_w {
            let (w0, w1, w_frac) = interp_axis_q30(src_w, dst_w, dw);
            let q = bilinear_weights_q30(h_frac, w_frac);
            table.extend_from_slice(&[
                h0 * src_w + w0,
                h0 * src_w + w1,
                h1 * src_w + w0,
                h1 * src_w + w1,
                q[0],
                q[1],
                q[2],
                q[3],
            ]);
        }
    }
    table
}

/// Precompute `inv_freq[k] = theta^(-2*k / half_rot)` for `k in 0..(half_rot / 2)`
/// (`Qwen3VLVisionRotaryEmbedding`, `half_rot = 36 -> 18` entries).
pub fn build_vision_rope_inv_freq(half_rot: u32, rope_theta: f32) -> Vec<f32> {
    let count = (half_rot / 2) as usize;
    let inv_dim = 1.0f32 / (half_rot as f32);
    (0..count)
        .map(|k| 1.0f32 / rope_theta.powf((2 * k) as f32 * inv_dim))
        .collect()
}

/// Flatten a CHW image (`[3, H, W]`) into non-overlapping row-major patches `[n_patch, 3*tp*ps*ps]`
/// encoded in `act_dtype` (`BF16`), repeating the single frame along `temporal_patch_size`.
pub fn flatten_image_patches(
    image: &VlmImageInput,
    temporal_patch_size: u32,
    patch_size: u32,
    act_dtype: NextGenDtype,
) -> Result<(Vec<u8>, u32, u32, u32), String> {
    image.validate(patch_size)?;
    let (h_grid, w_grid) = image.patch_grid(patch_size);
    let ps = patch_size as usize;
    let tp = temporal_patch_size as usize;
    let h = image.height as usize;
    let w = image.width as usize;
    let patch_dim = 3 * tp * ps * ps;
    let n_patch = (h_grid as usize) * (w_grid as usize);
    let mut flat = Vec::with_capacity(n_patch * patch_dim);
    for hp in 0..(h_grid as usize) {
        for wp in 0..(w_grid as usize) {
            for c in 0..3usize {
                let c_off = c * h * w;
                for _t in 0..tp {
                    for dy in 0..ps {
                        let row_off = c_off + (hp * ps + dy) * w + wp * ps;
                        flat.extend_from_slice(&image.chw_values[row_off..row_off + ps]);
                    }
                }
            }
        }
    }
    Ok((
        encode_f32_to_dtype_bytes(&flat, act_dtype),
        1,
        h_grid,
        w_grid,
    ))
}

/// Flatten a CTHW video (`[3, T, H, W]`) into non-overlapping row-major patches
/// `[t_g * h_g * w_g, 3*tp*ps*ps]` encoded in `act_dtype` (`BF16`).
pub fn flatten_video_patches(
    video: &VlmVideoInput,
    temporal_patch_size: u32,
    patch_size: u32,
    act_dtype: NextGenDtype,
) -> Result<(Vec<u8>, u32, u32, u32), String> {
    video.validate(temporal_patch_size, patch_size)?;
    let (t_grid, h_grid, w_grid) = video.patch_grid(temporal_patch_size, patch_size);
    let tp = temporal_patch_size as usize;
    let ps = patch_size as usize;
    let t_len = video.frames as usize;
    let h = video.height as usize;
    let w = video.width as usize;
    let patch_dim = 3 * tp * ps * ps;
    let n_patch = (t_grid as usize) * (h_grid as usize) * (w_grid as usize);
    let mut flat = Vec::with_capacity(n_patch * patch_dim);
    for tg in 0..(t_grid as usize) {
        for hp in 0..(h_grid as usize) {
            for wp in 0..(w_grid as usize) {
                for c in 0..3usize {
                    let c_off = c * t_len * h * w;
                    for dt in 0..tp {
                        let t_off = c_off + (tg * tp + dt) * h * w;
                        for dy in 0..ps {
                            let row_off = t_off + (hp * ps + dy) * w + wp * ps;
                            flat.extend_from_slice(&video.cthw_values[row_off..row_off + ps]);
                        }
                    }
                }
            }
        }
    }
    Ok((
        encode_f32_to_dtype_bytes(&flat, act_dtype),
        t_grid,
        h_grid,
        w_grid,
    ))
}

/// Build `(scatter_map, mrope_positions, rope_delta)` for a `qwen4_exp` prompt containing zero or
/// more image/video token runs (`special_tokens.image_token_id` / `video_token_id`).
///
/// `media_merged_grids` lists `(t_m, h_m, w_m)` for each contiguous media run in prompt order.
/// Guarantees exact `M-RoPE` coordinates and `rope_delta = next_mrope_pos - (start_kv_pos + prompt_len)`
/// so follow-up text chunks, `N=1` decode, and speculative burst verify stay aligned (`§7.4` BUG #1/#2).
pub fn build_scatter_map_and_rope_delta(
    prompt_ids: &[u32],
    special_tokens: &Qwen4SpecialTokens,
    media_merged_grids: &[(u32, u32, u32)],
    start_kv_pos: u32,
) -> Result<Qwen4MultimodalPlan, String> {
    let mut scatter_map = vec![SCATTER_MAP_TEXT_SENTINEL; prompt_ids.len()];
    let mut mrope_positions = Vec::with_capacity(prompt_ids.len());
    let mut cur_pos: u32 = start_kv_pos;
    let mut grid_idx: usize = 0;
    let mut next_mm_row: u32 = 0;
    let mut tok_idx: usize = 0;

    while tok_idx < prompt_ids.len() {
        let tok = prompt_ids[tok_idx];
        let is_mm = tok == special_tokens.image_token_id || tok == special_tokens.video_token_id;
        if !is_mm {
            mrope_positions.push([cur_pos, cur_pos, cur_pos]);
            cur_pos = cur_pos.saturating_add(1);
            tok_idx += 1;
            continue;
        }
        let mut run_end = tok_idx;
        while run_end < prompt_ids.len() && prompt_ids[run_end] == tok {
            run_end += 1;
        }
        let run_len = run_end - tok_idx;
        let &(t_m, h_m, w_m) = media_merged_grids.get(grid_idx).ok_or_else(|| {
            format!(
                "Qwen4VisionFrontend found media token run #{grid_idx} (len={run_len}) without matching grid"
            )
        })?;
        let expected = (t_m as usize)
            .checked_mul(h_m as usize)
            .and_then(|v| v.checked_mul(w_m as usize))
            .ok_or_else(|| "Qwen4VisionFrontend merged grid overflow".to_string())?;
        if run_len != expected {
            return Err(format!(
                "Qwen4VisionFrontend media run #{grid_idx} len={run_len} != merged grid {t_m}x{h_m}x{w_m}={expected}"
            ));
        }
        for t in 0..t_m {
            for h in 0..h_m {
                for w in 0..w_m {
                    scatter_map[tok_idx] = next_mm_row;
                    mrope_positions.push([cur_pos + t, cur_pos + h, cur_pos + w]);
                    next_mm_row += 1;
                    tok_idx += 1;
                }
            }
        }
        let advance = t_m.max(h_m).max(w_m);
        cur_pos = cur_pos.saturating_add(advance);
        grid_idx += 1;
    }

    if grid_idx != media_merged_grids.len() {
        return Err(format!(
            "Qwen4VisionFrontend unused media grids: consumed {grid_idx} of {}",
            media_merged_grids.len()
        ));
    }
    let rope_delta = (cur_pos as i64) - ((start_kv_pos as i64) + (prompt_ids.len() as i64));
    Ok(Qwen4MultimodalPlan {
        scatter_map,
        mrope_positions,
        rope_delta,
        total_mm_tokens: next_mm_row as usize,
    })
}

/// Apply `rope_delta` to a logical KV position (`rope_pos = kv_pos + rope_delta`, clamped >= 0).
#[inline]
pub fn apply_rope_delta(kv_pos: u32, rope_delta: i64) -> u32 {
    let adjusted = (kv_pos as i64).saturating_add(rope_delta);
    if adjusted <= 0 {
        0
    } else {
        adjusted.min(u32::MAX as i64) as u32
    }
}

/// Pack row-major `(h, w)` patch coordinates into `u32` words (`lo16 = h, hi16 = w`).
pub fn build_patch_hw_coords(t_grid: u32, h_grid: u32, w_grid: u32) -> Vec<u32> {
    let mut coords = Vec::with_capacity((t_grid as usize) * (h_grid as usize) * (w_grid as usize));
    for _t in 0..t_grid {
        for h in 0..h_grid {
            for w in 0..w_grid {
                coords.push((h & 0xFFFF) | ((w & 0xFFFF) << 16));
            }
        }
    }
    coords
}

struct Qwen4VisionBlock {
    norm1_w: Arc<LoadedNextGenWeight>,
    norm1_b: Arc<LoadedNextGenWeight>,
    qkv_w: Arc<LoadedNextGenWeight>,
    qkv_b: Arc<LoadedNextGenWeight>,
    proj_w: Arc<LoadedNextGenWeight>,
    proj_b: Arc<LoadedNextGenWeight>,
    norm2_w: Arc<LoadedNextGenWeight>,
    norm2_b: Arc<LoadedNextGenWeight>,
    fc1_w: Arc<LoadedNextGenWeight>,
    fc1_b: Arc<LoadedNextGenWeight>,
    fc2_w: Arc<LoadedNextGenWeight>,
    fc2_b: Arc<LoadedNextGenWeight>,
}

fn req_w(arena: &NextGenModelArena, name: &str) -> Result<Arc<LoadedNextGenWeight>, String> {
    arena
        .weights
        .get(name)
        .cloned()
        .ok_or_else(|| format!("Qwen4VisionFrontend missing required tensor '{name}'"))
}

/// Pre-loaded `qwen4_exp_vision` (`27L` ViT) weights and bounded reusable scratch buffers.
pub struct Qwen4VisionFrontend {
    pub config: Qwen4VisionConfig,
    pub special_tokens: Qwen4SpecialTokens,
    pub merger_gelu_tanh: bool,
    act_dtype: NextGenDtype,
    native_grid_side: u32,
    max_static_patches: usize,
    patch_embed_w: Arc<LoadedNextGenWeight>,
    patch_embed_b: Arc<LoadedNextGenWeight>,
    pos_embed_w: Arc<LoadedNextGenWeight>,
    blocks: Vec<Qwen4VisionBlock>,
    merger_norm_w: Arc<LoadedNextGenWeight>,
    merger_norm_b: Arc<LoadedNextGenWeight>,
    merger_fc1_w: Arc<LoadedNextGenWeight>,
    merger_fc1_b: Arc<LoadedNextGenWeight>,
    merger_fc2_w: Arc<LoadedNextGenWeight>,
    merger_fc2_b: Arc<LoadedNextGenWeight>,
    inv_freq_buf: VulkanDeviceBuffer,
    zero_seq_pos_buf: VulkanDeviceBuffer,
    patch_in_buf: VulkanDeviceBuffer,
    hidden_buf: VulkanDeviceBuffer,
    norm_buf: VulkanDeviceBuffer,
    qkv_buf: VulkanDeviceBuffer,
    q_buf: VulkanDeviceBuffer,
    k_buf: VulkanDeviceBuffer,
    v_buf: VulkanDeviceBuffer,
    attn_buf: VulkanDeviceBuffer,
    proj_buf: VulkanDeviceBuffer,
    fc1_buf: VulkanDeviceBuffer,
    merged_buf: VulkanDeviceBuffer,
    merger_l1_buf: VulkanDeviceBuffer,
}

impl Qwen4VisionFrontend {
    /// Load `model.visual.*` weights (`333` `BF16` tensors) from `arena` for `qwen4_exp_vision`.
    /// Rejects non-square `num_position_embeddings` or unsupported `FP32` activation mode.
    pub fn load(
        ctx: &NextGenVulkanContext,
        arena: &NextGenModelArena,
        vision_cfg: Qwen4VisionConfig,
        special_tokens: Qwen4SpecialTokens,
        act_dtype: NextGenDtype,
        max_static_patches: usize,
    ) -> Result<Self, String> {
        if act_dtype == NextGenDtype::Fp32 {
            return Err("Qwen4VisionFrontend expects BF16/FP16 activations, not FP32".to_string());
        }
        let n_pos = vision_cfg.num_position_embeddings;
        let mut native_side: u32 = 0;
        while (native_side + 1)
            .checked_mul(native_side + 1)
            .is_some_and(|sq| sq <= n_pos)
        {
            native_side += 1;
        }
        if native_side == 0 || native_side * native_side != n_pos {
            return Err(format!(
                "Qwen4VisionFrontend non-square num_position_embeddings={n_pos}"
            ));
        }
        let hd = vision_cfg.head_dim;
        if hd == 0 || hd % 4 != 0 || vision_cfg.num_heads * hd != vision_cfg.hidden_size {
            return Err(format!(
                "Qwen4VisionFrontend invalid heads={} head_dim={hd} hidden={}",
                vision_cfg.num_heads, vision_cfg.hidden_size
            ));
        }

        let pos_embed_w = req_w(arena, "model.visual.pos_embed.weight")?;
        if pos_embed_w.format_id != FormatId::Passthrough {
            return Err(format!(
                "Qwen4VisionFrontend requires Passthrough pos_embed, got {:?}",
                pos_embed_w.format_id
            ));
        }
        let patch_embed_w = req_w(arena, "model.visual.patch_embed.proj.weight")?;
        let patch_embed_b = req_w(arena, "model.visual.patch_embed.proj.bias")?;
        let mut blocks = Vec::with_capacity(vision_cfg.depth as usize);
        for blk in 0..vision_cfg.depth {
            let p = format!("model.visual.blocks.{blk}");
            blocks.push(Qwen4VisionBlock {
                norm1_w: req_w(arena, &format!("{p}.norm1.weight"))?,
                norm1_b: req_w(arena, &format!("{p}.norm1.bias"))?,
                qkv_w: req_w(arena, &format!("{p}.attn.qkv.weight"))?,
                qkv_b: req_w(arena, &format!("{p}.attn.qkv.bias"))?,
                proj_w: req_w(arena, &format!("{p}.attn.proj.weight"))?,
                proj_b: req_w(arena, &format!("{p}.attn.proj.bias"))?,
                norm2_w: req_w(arena, &format!("{p}.norm2.weight"))?,
                norm2_b: req_w(arena, &format!("{p}.norm2.bias"))?,
                fc1_w: req_w(arena, &format!("{p}.mlp.linear_fc1.weight"))?,
                fc1_b: req_w(arena, &format!("{p}.mlp.linear_fc1.bias"))?,
                fc2_w: req_w(arena, &format!("{p}.mlp.linear_fc2.weight"))?,
                fc2_b: req_w(arena, &format!("{p}.mlp.linear_fc2.bias"))?,
            });
        }
        let merger_norm_w = req_w(arena, "model.visual.merger.norm.weight")?;
        let merger_norm_b = req_w(arena, "model.visual.merger.norm.bias")?;
        let merger_fc1_w = req_w(arena, "model.visual.merger.linear_fc1.weight")?;
        let merger_fc1_b = req_w(arena, "model.visual.merger.linear_fc1.bias")?;
        let merger_fc2_w = req_w(arena, "model.visual.merger.linear_fc2.weight")?;
        let merger_fc2_b = req_w(arena, "model.visual.merger.linear_fc2.bias")?;

        let half_rot = hd / 2;
        let inv_freq = build_vision_rope_inv_freq(half_rot, QWEN4_VISION_ROPE_THETA);
        let inv_freq_buf = ctx.alloc_and_upload_device(bytemuck::cast_slice(&inv_freq))?;
        let zero_seq_pos_buf = ctx.alloc_and_upload_device(&[0u8; 256])?;

        let cap = max_static_patches.max(256);
        let merge_sq = (vision_cfg.spatial_merge_size as usize)
            .saturating_mul(vision_cfg.spatial_merge_size as usize)
            .max(1);
        let max_merged = cap.div_ceil(merge_sq);
        let d = vision_cfg.hidden_size as usize;
        let inter = vision_cfg.intermediate_size as usize;
        let patch_dim = (vision_cfg.in_channels as usize)
            * (vision_cfg.temporal_patch_size as usize)
            * (vision_cfg.patch_size as usize)
            * (vision_cfg.patch_size as usize);
        let merge_dim = d * merge_sq;
        let eb = 2usize; // BF16 / FP16

        let alloc = |elems: usize| -> Result<VulkanDeviceBuffer, String> {
            ctx.allocator
                .alloc_device_buffer(elems.saturating_mul(eb).max(256))
        };

        Ok(Self {
            config: vision_cfg,
            special_tokens,
            merger_gelu_tanh: false,
            act_dtype,
            native_grid_side: native_side,
            max_static_patches: cap,
            patch_embed_w,
            patch_embed_b,
            pos_embed_w,
            blocks,
            merger_norm_w,
            merger_norm_b,
            merger_fc1_w,
            merger_fc1_b,
            merger_fc2_w,
            merger_fc2_b,
            inv_freq_buf,
            zero_seq_pos_buf,
            patch_in_buf: alloc(cap * patch_dim)?,
            hidden_buf: alloc(cap * d)?,
            norm_buf: alloc(cap * d)?,
            qkv_buf: alloc(cap * 3 * d)?,
            q_buf: alloc(cap * d)?,
            k_buf: alloc(cap * d)?,
            v_buf: alloc(cap * d)?,
            attn_buf: alloc(cap * d)?,
            proj_buf: alloc(cap * d)?,
            fc1_buf: alloc(cap * inter)?,
            merged_buf: alloc(max_merged * merge_dim)?,
            merger_l1_buf: alloc(max_merged * merge_dim)?,
        })
    }

    /// Upload one image or video segment's flattened patches, Q30 bilinear table, and `(h, w)`
    /// coords, then record the complete 27-layer ViT forward into `rec` (`0` intermediate waits),
    /// writing `[n_merged, out_hidden_size]` to `visual_out_buf` at `visual_out_byte_off`.
    #[allow(clippy::too_many_arguments)]
    pub fn record_segment_into_embeds(
        &self,
        ctx: &NextGenVulkanContext,
        rec: &mut NextGenCommandRecorder<'_>,
        scratch: &mut MatrixDispatchScratch,
        segment: &Qwen4MediaSegment,
        visual_out_buf: BufferBinding,
    ) -> Result<(u32, u32, u32), String> {
        let dt = self.act_dtype;
        let bb_dt = backbone_dtype_code(dt);
        let (patch_bytes, t_grid, h_grid, w_grid) = match segment {
            Qwen4MediaSegment::Image(img) => {
                flatten_image_patches(img, self.config.temporal_patch_size, self.config.patch_size, dt)?
            }
            Qwen4MediaSegment::Video(vid) => {
                flatten_video_patches(vid, self.config.temporal_patch_size, self.config.patch_size, dt)?
            }
        };
        let merge = self.config.spatial_merge_size;
        if h_grid % merge != 0 || w_grid % merge != 0 {
            return Err(format!(
                "Qwen4VisionFrontend grid ({t_grid},{h_grid},{w_grid}) not divisible by spatial_merge_size={merge}"
            ));
        }
        let n_patch = t_grid * h_grid * w_grid;
        if n_patch as usize > self.max_static_patches {
            return Err(format!(
                "Qwen4VisionFrontend n_patch={n_patch} exceeds static scratch cap={}",
                self.max_static_patches
            ));
        }
        let h_merge = h_grid / merge;
        let w_merge = w_grid / merge;
        let n_merged = t_grid * h_merge * w_merge;
        let d = self.config.hidden_size;
        let n_heads = self.config.num_heads;
        let hd = self.config.head_dim;

        let interp_table =
            build_bilinear_q30_table(self.native_grid_side, self.native_grid_side, h_grid, w_grid);
        let interp_buf = ctx.alloc_and_upload_device(bytemuck::cast_slice(&interp_table))?;
        let coords_hw = build_patch_hw_coords(t_grid, h_grid, w_grid);
        let coords_buf = ctx.alloc_and_upload_device(bytemuck::cast_slice(&coords_hw))?;
        ctx.upload_into_device(&self.patch_in_buf, 0, &patch_bytes)?;

        scratch.clear_stage_a_cache();

        // 1. Non-overlapping patch embed GEMM -> [n_patch, D]
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.patch_embed_w,
            BufferBinding::whole(&self.patch_in_buf),
            Some(BufferBinding::whole(&self.patch_embed_b.weight_buf1)),
            BufferBinding::whole(&self.hidden_buf),
            n_patch,
            false,
            dt,
            dt,
        )?;

        // 2. Pure-integer Q30 bilinear pos_embed add (`0 OpTypeFloat`, StickyAccI64)
        let pos_pipe = ctx.load_pipeline(
            "vision_bf16_pos_embed_bilinear_add_core13",
            NextGenLayoutKind::LayoutC,
            Some(VISION_SHADER_LOCAL_X),
        )?;
        let row_pairs = d / 2;
        let mut pos_pc = MatrixPushConstants::default();
        pos_pc.m = h_grid * w_grid;
        pos_pc.n = t_grid;
        pos_pc.k = d;
        pos_pc.out_row_stride_u32 = row_pairs;
        pos_pc.buf1_tiles_data_u32 = 0;
        pos_pc.aux_word_offset = 0;
        pos_pc.token_offset = 0;
        rec.dispatch_raw_pc(
            &pos_pipe,
            &[
                BufferBinding::whole(&self.hidden_buf),
                BufferBinding::whole(&self.pos_embed_w.weight_buf1),
                BufferBinding::whole(&interp_buf),
            ],
            bytemuck::bytes_of(&pos_pc),
            row_pairs.div_ceil(VISION_SHADER_LOCAL_X),
            h_grid * w_grid,
            t_grid,
        )?;
        rec.compute_barrier();

        // 3. 27 transformer blocks
        let rope_pipe = ctx.load_backbone_pipeline_wg(
            "vision_rope_2d_split_qkv",
            6,
            core::mem::size_of::<VisionRope2dSplitQkvPush>() as u32,
            Some(VISION_SHADER_LOCAL_X),
        )?;
        let rope_pc = VisionRope2dSplitQkvPush {
            n_patch,
            n_heads,
            head_dim: hd,
            half_rot: hd / 2,
            dtypes_packed: bb_dt | (bb_dt << 8),
            flags: 0,
        };
        let inter = self.config.intermediate_size;
        for blk in &self.blocks {
            scratch.clear_stage_a_cache();
            record_layernorm(
                ctx,
                rec,
                BufferBinding::whole(&self.hidden_buf),
                BufferBinding::whole(&blk.norm1_w.weight_buf1),
                Some(BufferBinding::whole(&blk.norm1_b.weight_buf1)),
                BufferBinding::whole(&self.norm_buf),
                n_patch,
                d,
                QWEN4_VISION_LAYERNORM_EPS_BITS,
                bb_dt,
            )?;
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &blk.qkv_w,
                BufferBinding::whole(&self.norm_buf),
                Some(BufferBinding::whole(&blk.qkv_b.weight_buf1)),
                BufferBinding::whole(&self.qkv_buf),
                n_patch,
                false,
                dt,
                dt,
            )?;
            rec.dispatch_raw_pc(
                &rope_pipe,
                &[
                    BufferBinding::whole(&self.qkv_buf),
                    BufferBinding::whole(&coords_buf),
                    BufferBinding::whole(&self.inv_freq_buf),
                    BufferBinding::whole(&self.q_buf),
                    BufferBinding::whole(&self.k_buf),
                    BufferBinding::whole(&self.v_buf),
                ],
                bytemuck::bytes_of(&rope_pc),
                n_heads,
                n_patch,
                1,
            )?;
            rec.compute_barrier();
            record_attn_bidirectional_typed(
                ctx,
                rec,
                BufferBinding::whole(&self.q_buf),
                BufferBinding::whole(&self.k_buf),
                BufferBinding::whole(&self.v_buf),
                BufferBinding::whole(&self.zero_seq_pos_buf),
                BufferBinding::whole(&self.attn_buf),
                n_patch,
                n_heads,
                hd,
                bb_dt,
            )?;
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &blk.proj_w,
                BufferBinding::whole(&self.attn_buf),
                Some(BufferBinding::whole(&blk.proj_b.weight_buf1)),
                BufferBinding::whole(&self.proj_buf),
                n_patch,
                false,
                dt,
                dt,
            )?;
            record_elem_residual_add(
                ctx,
                rec,
                BufferBinding::whole(&self.hidden_buf),
                BufferBinding::whole(&self.proj_buf),
                None,
                BufferBinding::whole(&self.hidden_buf),
                n_patch * d,
                bb_dt,
            )?;
            record_layernorm(
                ctx,
                rec,
                BufferBinding::whole(&self.hidden_buf),
                BufferBinding::whole(&blk.norm2_w.weight_buf1),
                Some(BufferBinding::whole(&blk.norm2_b.weight_buf1)),
                BufferBinding::whole(&self.norm_buf),
                n_patch,
                d,
                QWEN4_VISION_LAYERNORM_EPS_BITS,
                bb_dt,
            )?;
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &blk.fc1_w,
                BufferBinding::whole(&self.norm_buf),
                Some(BufferBinding::whole(&blk.fc1_b.weight_buf1)),
                BufferBinding::whole(&self.fc1_buf),
                n_patch,
                false,
                dt,
                dt,
            )?;
            record_elem_gelu(
                ctx,
                rec,
                BufferBinding::whole(&self.fc1_buf),
                BufferBinding::whole(&self.fc1_buf),
                n_patch * inter,
                true,
                bb_dt,
            )?;
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &blk.fc2_w,
                BufferBinding::whole(&self.fc1_buf),
                Some(BufferBinding::whole(&blk.fc2_b.weight_buf1)),
                BufferBinding::whole(&self.proj_buf),
                n_patch,
                false,
                dt,
                dt,
            )?;
            record_elem_residual_add(
                ctx,
                rec,
                BufferBinding::whole(&self.hidden_buf),
                BufferBinding::whole(&self.proj_buf),
                None,
                BufferBinding::whole(&self.hidden_buf),
                n_patch * d,
                bb_dt,
            )?;
        }

        // 4. Pre-shuffle merger.norm -> 2x2 spatial merge -> merger MLP
        record_layernorm(
            ctx,
            rec,
            BufferBinding::whole(&self.hidden_buf),
            BufferBinding::whole(&self.merger_norm_w.weight_buf1),
            Some(BufferBinding::whole(&self.merger_norm_b.weight_buf1)),
            BufferBinding::whole(&self.norm_buf),
            n_patch,
            d,
            QWEN4_VISION_LAYERNORM_EPS_BITS,
            bb_dt,
        )?;
        let merge_pipe = ctx.load_pipeline(
            "vision_bf16_spatial_merge_2x2_core13",
            NextGenLayoutKind::LayoutC,
            Some(VISION_SHADER_LOCAL_X),
        )?;
        let mut merge_pc = MatrixPushConstants::default();
        merge_pc.m = h_merge;
        merge_pc.n = w_merge;
        merge_pc.k = t_grid;
        merge_pc.out_row_stride_u32 = row_pairs;
        merge_pc.buf1_tiles_data_u32 = 0;
        merge_pc.token_offset = 0;
        rec.dispatch_raw_pc(
            &merge_pipe,
            &[
                BufferBinding::whole(&self.norm_buf),
                ctx.dummy_binding(),
                BufferBinding::whole(&self.merged_buf),
            ],
            bytemuck::bytes_of(&merge_pc),
            row_pairs.div_ceil(VISION_SHADER_LOCAL_X),
            h_merge,
            w_merge,
        )?;
        rec.compute_barrier();

        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.merger_fc1_w,
            BufferBinding::whole(&self.merged_buf),
            Some(BufferBinding::whole(&self.merger_fc1_b.weight_buf1)),
            BufferBinding::whole(&self.merger_l1_buf),
            n_merged,
            false,
            dt,
            dt,
        )?;
        record_elem_gelu(
            ctx,
            rec,
            BufferBinding::whole(&self.merger_l1_buf),
            BufferBinding::whole(&self.merger_l1_buf),
            n_merged * (d * 4),
            self.merger_gelu_tanh,
            bb_dt,
        )?;
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.merger_fc2_w,
            BufferBinding::whole(&self.merger_l1_buf),
            Some(BufferBinding::whole(&self.merger_fc2_b.weight_buf1)),
            visual_out_buf,
            n_merged,
            false,
            dt,
            dt,
        )?;
        Ok((t_grid, h_merge, w_merge))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_bilinear_q30_table_identity_and_partition() {
        // Native 48x48 must be exact identity (q00 = 2^30, all others = 0, idx00 = sp).
        let id = build_bilinear_q30_table(48, 48, 48, 48);
        assert_eq!(id.len(), 48 * 48 * 8);
        for sp in 0..(48 * 48) {
            let e = &id[sp * 8..(sp + 1) * 8];
            assert_eq!(e[0], sp as u32);
            assert_eq!(e[4], Q30_SCALE as u32);
            assert_eq!(e[5] + e[6] + e[7], 0);
        }
        // Arbitrary resize grids must partition exactly 2^30 with 0 overflow.
        for &(dh, dw) in &[(16u32, 16u32), (24, 32), (32, 32), (64, 64)] {
            let tbl = build_bilinear_q30_table(48, 48, dh, dw);
            assert_eq!(tbl.len(), (dh * dw * 8) as usize);
            for sp in 0..((dh * dw) as usize) {
                let e = &tbl[sp * 8..(sp + 1) * 8];
                for &idx in &e[0..4] {
                    assert!(idx < 48 * 48);
                }
                let sum: u64 = e[4..8].iter().map(|&v| v as u64).sum();
                assert_eq!(sum, Q30_SCALE);
            }
        }
    }

    #[test]
    fn test_spatial_merge_2x2_bijection_host() {
        let (t_g, h_g, w_g) = (2usize, 4usize, 6usize);
        let (h_m, w_m) = (h_g / 2, w_g / 2);
        let mut seen = vec![false; t_g * h_g * w_g];
        for t in 0..t_g {
            for hm in 0..h_m {
                for wm in 0..w_m {
                    let dst_merged = (t * h_m + hm) * w_m + wm;
                    assert!(dst_merged < t_g * h_m * w_m);
                    for dh in 0..2 {
                        for dw in 0..2 {
                            let src = (t * h_g + hm * 2 + dh) * w_g + (wm * 2 + dw);
                            assert!(!seen[src]);
                            seen[src] = true;
                        }
                    }
                }
            }
        }
        assert!(seen.into_iter().all(|v| v));
    }

    #[test]
    fn test_flatten_image_and_video_patches_non_overlapping() {
        let img = VlmImageInput {
            height: 32,
            width: 32,
            chw_values: (0..(3 * 32 * 32)).map(|i| (i % 97) as f32 * 0.01).collect(),
        };
        let (bytes, tg, hg, wg) =
            flatten_image_patches(&img, 2, 16, NextGenDtype::Bf16).unwrap();
        assert_eq!((tg, hg, wg), (1, 2, 2));
        assert_eq!(bytes.len(), 4 * 3 * 2 * 16 * 16 * 2);

        let vid = VlmVideoInput {
            frames: 4,
            height: 32,
            width: 16,
            cthw_values: (0..(3 * 4 * 32 * 16))
                .map(|i| (i % 61) as f32 * 0.01)
                .collect(),
        };
        let (vbytes, vtg, vhg, vwg) =
            flatten_video_patches(&vid, 2, 16, NextGenDtype::Bf16).unwrap();
        assert_eq!((vtg, vhg, vwg), (2, 2, 1));
        assert_eq!(vbytes.len(), 4 * 3 * 2 * 16 * 16 * 2);
    }

    #[test]
    fn test_scatter_map_and_rope_delta_spec_example() {
        let sp = Qwen4SpecialTokens {
            bos_token_id: 248044,
            eos_token_id: 248044,
            vision_start_token_id: 248053,
            vision_end_token_id: 248054,
            image_token_id: 248056,
            video_token_id: 248057,
        };
        // Spec §7.4 exact example: 5 text + <vs> + 8x8 image + <ve> + 3 text = 74 tokens.
        let mut ids = vec![10, 11, 12, 13, 14, sp.vision_start_token_id];
        ids.extend(std::iter::repeat_n(sp.image_token_id, 64));
        ids.extend_from_slice(&[sp.vision_end_token_id, 20, 21, 22]);
        assert_eq!(ids.len(), 74);

        let plan = build_scatter_map_and_rope_delta(&ids, &sp, &[(1, 8, 8)], 0).unwrap();
        assert_eq!(plan.total_mm_tokens, 64);
        assert_eq!(plan.rope_delta, -56);
        assert_eq!(apply_rope_delta(74, plan.rope_delta), 18);
        // Chunked prefill boundary check (offset > 0 still carries scatter_map hits).
        let second_chunk = &plan.scatter_map[32..];
        assert!(second_chunk.iter().any(|&v| v != SCATTER_MAP_TEXT_SENTINEL));
        assert_eq!(plan.scatter_map[6], 0);
        assert_eq!(plan.scatter_map[69], 63);
        assert_eq!(plan.scatter_map[70], SCATTER_MAP_TEXT_SENTINEL);
        assert_eq!(plan.mrope_positions[6], [6, 6, 6]);
        assert_eq!(plan.mrope_positions[69], [6, 13, 13]);
        assert_eq!(plan.mrope_positions[70], [14, 14, 14]);

        // Text-only prompt has rope_delta == 0.
        let text_plan = build_scatter_map_and_rope_delta(&[1, 2, 3, 4], &sp, &[], 5).unwrap();
        assert_eq!(text_plan.rope_delta, 0);
        assert_eq!(text_plan.total_mm_tokens, 0);
        assert_eq!(apply_rope_delta(9, text_plan.rope_delta), 9);
    }
}
