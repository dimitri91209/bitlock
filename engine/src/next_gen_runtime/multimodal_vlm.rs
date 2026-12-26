// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `VlmFrontend` / `UniversalVlm` multimodal encoder tower for `next_gen_runtime`
//! across all active non-`FP32` dtypes (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4`).
//!
//! Mirrors legacy `engine/src/runtime/model_runner.rs` (`VisionEncoderLayer`, `VlmFrontend`,
//! lines `5001-5045`, `5611-5783`, `6767-7060`) op-for-op with `0` runtime allocations
//! (`Core Rule 1`), reusing existing pure-integer Vulkan shaders (`conv3d_im2col_b16`,
//! `conv_nhwc_to_nchw_b16`, `elem_residual_and_fusion`, `attn_batched_gqa_or_bi`,
//! `backbone_rmsnorm`, `elem_gelu`, `elem_swiglu_mul`).
//!
//! Pipeline:
//!   `pv_buf [3, H_img, W_img]` -> `patch_embed` (`Conv2d`) -> `transpose [vd, n_patches] -> [n_patches, vd]`
//!     -> `cls_pos_embed` (`op_kind = 4`, prepend `cls_token` + add `pos_embed`)
//!     -> `encoder_layers` (`RMSNorm` -> `Q/K/V` -> bidirectional attn -> `out_proj` -> residual `add2`
//!        -> `RMSNorm` -> `fc1` -> `GELU(tanh)` -> `fc2` -> residual `add2`)
//!     -> `post_norm` -> `mean_pool_seq` (`b_vis_mean`)
//!   `pvv_buf [3, 4, 28, 28]` -> `video_proj` (`Conv3d`) -> `transpose [vd, n_vid] -> [n_vid, vd]`
//!     -> `mean_pool_seq` (`b_vid_mean`)
//!   `0.5 * (b_vis_mean + b_vid_mean)` -> `proj_linear_1` -> `SiLU` -> `proj_linear_2`
//!     -> broadcast `scale_add` (`hidden_buf += 0.125 * mm_proj`)
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::common::float_formats`, `crate::next_gen_runtime::{backbone_ops, buffer_arena,
//!        conv_dispatch, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::float_formats::{f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe};
use crate::next_gen_runtime::abi::NextGenDtype;
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, backbone_dtype_code_from_orig_str, record_attn_bidirectional_typed,
    record_elem_cls_pos_embed_typed, record_elem_gelu, record_elem_mean_pool_seq_typed,
    record_elem_residual_add, record_elem_scale_add_typed, record_elem_silu_typed,
    record_rmsnorm_typed,
};
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::conv_dispatch::{
    dtype_elem_bytes, record_matrix_transpose, record_nextgen_conv_forward, ConvScratchBuffers,
    NextGenConvGeometry,
};
use crate::next_gen_runtime::dispatch_matrix::{
    record_linear_with_dtype, record_linear_with_dtype_siblings, MatrixDispatchScratch,
};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::sync::Arc;

const VISION_EPS_BITS: u32 = 1e-5f32.to_bits();
const DEFAULT_VIDEO_FRAMES: u32 = 4;
const DEFAULT_VIDEO_HEIGHT: u32 = 28;
const DEFAULT_VIDEO_WIDTH: u32 = 28;
const DEFAULT_IMAGE_SIZE: u32 = 56;

/// Real image pixel buffer in CHW planar layout (`[3, height, width]`) encoded as `f32` samples.
#[derive(Clone, Debug, PartialEq)]
pub struct VlmImageInput {
    pub height: u32,
    pub width: u32,
    pub chw_values: Vec<f32>,
}

impl VlmImageInput {
    /// Validate non-empty CHW layout (`3 * height * width`) and divisibility by `patch_size`.
    pub fn validate(&self, patch_size: u32) -> Result<(), String> {
        let ps = patch_size.max(1);
        if self.height == 0 || self.width == 0 {
            return Err(format!(
                "VlmImageInput dimensions must be > 0 (got {}x{})",
                self.height, self.width
            ));
        }
        if self.height % ps != 0 || self.width % ps != 0 {
            return Err(format!(
                "VlmImageInput dimensions {}x{} must be divisible by patch_size={ps}",
                self.height, self.width
            ));
        }
        let expected = 3usize
            .checked_mul(self.height as usize)
            .and_then(|v| v.checked_mul(self.width as usize))
            .ok_or_else(|| "VlmImageInput element count overflow".to_string())?;
        if self.chw_values.len() != expected {
            return Err(format!(
                "VlmImageInput expected {expected} CHW elements for [3, {}, {}], got {}",
                self.height,
                self.width,
                self.chw_values.len()
            ));
        }
        Ok(())
    }

    /// Return `(h_grid, w_grid)` patch counts for `patch_size`.
    #[inline]
    pub fn patch_grid(&self, patch_size: u32) -> (u32, u32) {
        let ps = patch_size.max(1);
        (self.height / ps, self.width / ps)
    }
}

/// Real video pixel buffer in CTHW planar layout (`[3, frames, height, width]`) encoded as `f32` samples.
#[derive(Clone, Debug, PartialEq)]
pub struct VlmVideoInput {
    pub frames: u32,
    pub height: u32,
    pub width: u32,
    pub cthw_values: Vec<f32>,
}

impl VlmVideoInput {
    /// Validate non-empty CTHW layout (`3 * frames * height * width`) and patch divisibility.
    pub fn validate(&self, temporal_patch_size: u32, patch_size: u32) -> Result<(), String> {
        let tp = temporal_patch_size.max(1);
        let ps = patch_size.max(1);
        if self.frames == 0 || self.height == 0 || self.width == 0 {
            return Err(format!(
                "VlmVideoInput dimensions must be > 0 (got {}x{}x{})",
                self.frames, self.height, self.width
            ));
        }
        if self.frames % tp != 0 || self.height % ps != 0 || self.width % ps != 0 {
            return Err(format!(
                "VlmVideoInput dimensions {}x{}x{} must be divisible by (temporal={tp}, spatial={ps})",
                self.frames, self.height, self.width
            ));
        }
        let expected = 3usize
            .checked_mul(self.frames as usize)
            .and_then(|v| v.checked_mul(self.height as usize))
            .and_then(|v| v.checked_mul(self.width as usize))
            .ok_or_else(|| "VlmVideoInput element count overflow".to_string())?;
        if self.cthw_values.len() != expected {
            return Err(format!(
                "VlmVideoInput expected {expected} CTHW elements for [3, {}, {}, {}], got {}",
                self.frames,
                self.height,
                self.width,
                self.cthw_values.len()
            ));
        }
        Ok(())
    }

    /// Return `(t_grid, h_grid, w_grid)` patch counts for `(temporal_patch_size, patch_size)`.
    #[inline]
    pub fn patch_grid(&self, temporal_patch_size: u32, patch_size: u32) -> (u32, u32, u32) {
        let tp = temporal_patch_size.max(1);
        let ps = patch_size.max(1);
        (self.frames / tp, self.height / ps, self.width / ps)
    }
}

/// Optional real user-supplied vision inputs passed to [`VlmFrontend::run_prefill_frontend_with_media`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct VlmMediaInput {
    pub image: Option<VlmImageInput>,
    pub video: Option<VlmVideoInput>,
}

/// Build row-major 3D `M-RoPE` `(t, h, w)` coordinates for a `(t_grid, h_grid, w_grid)` grid
/// starting at `start_pos` (pure integer index arithmetic, `0` floats).
pub fn build_mrope_positions_for_grid(
    t_grid: u32,
    h_grid: u32,
    w_grid: u32,
    start_pos: u32,
) -> Vec<[u32; 3]> {
    let total = (t_grid as usize)
        .saturating_mul(h_grid as usize)
        .saturating_mul(w_grid as usize);
    let mut positions = Vec::with_capacity(total);
    for t in 0..t_grid {
        for h in 0..h_grid {
            for w in 0..w_grid {
                positions.push([start_pos + t, start_pos + h, start_pos + w]);
            }
        }
    }
    positions
}

/// Fit CHW image `[3, src_h, src_w]` to `[3, dst_h, dst_w]` using exact passthrough when matching
/// or pure-integer nearest-neighbor coordinate mapping `(dst * src) / target` (`0` float math).
fn fit_image_chw_to_target(
    src: &VlmImageInput,
    dst_h: u32,
    dst_w: u32,
) -> Vec<f32> {
    if src.height == dst_h && src.width == dst_w {
        return src.chw_values.clone();
    }
    let sh = src.height as usize;
    let sw = src.width as usize;
    let dh = dst_h as usize;
    let dw = dst_w as usize;
    let mut out = vec![0.0f32; 3 * dh * dw];
    for c in 0..3usize {
        let src_c_off = c * sh * sw;
        let dst_c_off = c * dh * dw;
        for dy in 0..dh {
            let sy = (((dy as u64) * (sh as u64)) / (dh as u64)) as usize;
            let src_row_off = src_c_off + sy * sw;
            let dst_row_off = dst_c_off + dy * dw;
            for dx in 0..dw {
                let sx = (((dx as u64) * (sw as u64)) / (dw as u64)) as usize;
                out[dst_row_off + dx] = src.chw_values[src_row_off + sx];
            }
        }
    }
    out
}

/// Fit CTHW video `[3, src_t, src_h, src_w]` to `[3, dst_t, dst_h, dst_w]` using exact passthrough
/// when matching or pure-integer nearest-neighbor coordinate mapping (`0` float math).
fn fit_video_cthw_to_target(
    src: &VlmVideoInput,
    dst_t: u32,
    dst_h: u32,
    dst_w: u32,
) -> Vec<f32> {
    if src.frames == dst_t && src.height == dst_h && src.width == dst_w {
        return src.cthw_values.clone();
    }
    let st = src.frames as usize;
    let sh = src.height as usize;
    let sw = src.width as usize;
    let dt = dst_t as usize;
    let dh = dst_h as usize;
    let dw = dst_w as usize;
    let mut out = vec![0.0f32; 3 * dt * dh * dw];
    for c in 0..3usize {
        let src_c_off = c * st * sh * sw;
        let dst_c_off = c * dt * dh * dw;
        for dt_i in 0..dt {
            let st_i = (((dt_i as u64) * (st as u64)) / (dt as u64)) as usize;
            let src_t_off = src_c_off + st_i * sh * sw;
            let dst_t_off = dst_c_off + dt_i * dh * dw;
            for dy in 0..dh {
                let sy = (((dy as u64) * (sh as u64)) / (dh as u64)) as usize;
                let src_row_off = src_t_off + sy * sw;
                let dst_row_off = dst_t_off + dy * dw;
                for dx in 0..dw {
                    let sx = (((dx as u64) * (sw as u64)) / (dw as u64)) as usize;
                    out[dst_row_off + dx] = src.cthw_values[src_row_off + sx];
                }
            }
        }
    }
    out
}

/// Parsed `UniversalVlm` tower dimensions from `config.json`.
#[derive(Clone, Copy, Debug)]
pub struct VlmFrontendConfig {
    pub vision_hidden_size: u32,
    pub vision_intermediate_size: u32,
    pub vision_num_heads: u32,
    pub vision_image_size: u32,
    pub vision_image_height: u32,
    pub vision_image_width: u32,
    pub vision_patch_size: u32,
    pub video_temporal_patch_size: u32,
    pub video_num_frames: u32,
    pub video_height: u32,
    pub video_width: u32,
}

impl VlmFrontendConfig {
    /// Parse `UniversalVlm` config fields with defaults matching `model_runner.rs:660-665`.
    pub fn from_json(root: &serde_json::Value) -> Self {
        let get_u32 = |key: &str, default: u32| -> u32 {
            root.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(default)
        };
        let vision_image_size = get_u32("vision_image_size", DEFAULT_IMAGE_SIZE);
        Self {
            vision_hidden_size: get_u32("vision_hidden_size", 1152),
            vision_intermediate_size: get_u32("vision_intermediate_size", 4304),
            vision_num_heads: get_u32("vision_num_heads", 16),
            vision_image_size,
            vision_image_height: get_u32("vision_image_height", vision_image_size),
            vision_image_width: get_u32("vision_image_width", vision_image_size),
            vision_patch_size: get_u32("vision_patch_size", 14),
            video_temporal_patch_size: get_u32("video_temporal_patch_size", 2),
            video_num_frames: get_u32("video_num_frames", DEFAULT_VIDEO_FRAMES),
            video_height: get_u32("video_height", DEFAULT_VIDEO_HEIGHT),
            video_width: get_u32("video_width", DEFAULT_VIDEO_WIDTH),
        }
    }

    /// Configured `(image_height, image_width)`.
    #[inline]
    pub fn image_dims(&self) -> (u32, u32) {
        (self.vision_image_height, self.vision_image_width)
    }

    /// Configured `(video_frames, video_height, video_width)`.
    #[inline]
    pub fn video_dims(&self) -> (u32, u32, u32) {
        (self.video_num_frames, self.video_height, self.video_width)
    }

    /// Returns `true` when `config.json` declares a `UniversalVlm` checkpoint.
    pub fn is_vlm_config(root: &serde_json::Value) -> bool {
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if model_type.eq_ignore_ascii_case("universal_vlm") {
            return true;
        }
        root.get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter()
                    .any(|a| a.as_str().is_some_and(|s| s.contains("UniversalVlm")))
            })
    }

    /// Derived `(n_patches, n_vis, n_vid)`.
    #[inline]
    pub fn derived_seq_lens(&self) -> (u32, u32, u32) {
        let ps = self.vision_patch_size.max(1);
        let tp = self.video_temporal_patch_size.max(1);
        let (img_h, img_w) = self.image_dims();
        let (vid_t, vid_h, vid_w) = self.video_dims();
        let n_patches = (img_h / ps).saturating_mul(img_w / ps);
        let n_vis = n_patches.saturating_add(1);
        let n_vid = (vid_t / tp)
            .saturating_mul(vid_h / ps)
            .saturating_mul(vid_w / ps);
        (n_patches, n_vis, n_vid)
    }
}

struct VisionEncoderLayer {
    norm1: Arc<LoadedNextGenWeight>,
    q_proj: Arc<LoadedNextGenWeight>,
    q_bias: Option<Arc<LoadedNextGenWeight>>,
    k_proj: Arc<LoadedNextGenWeight>,
    k_bias: Option<Arc<LoadedNextGenWeight>>,
    v_proj: Arc<LoadedNextGenWeight>,
    v_bias: Option<Arc<LoadedNextGenWeight>>,
    out_proj: Arc<LoadedNextGenWeight>,
    out_bias: Option<Arc<LoadedNextGenWeight>>,
    norm2: Arc<LoadedNextGenWeight>,
    fc1: Arc<LoadedNextGenWeight>,
    fc1_bias: Option<Arc<LoadedNextGenWeight>>,
    fc2: Arc<LoadedNextGenWeight>,
    fc2_bias: Option<Arc<LoadedNextGenWeight>>,
}

/// Pre-loaded `UniversalVlm` frontend weights and static scratch buffers.
pub struct VlmFrontend {
    pub config: VlmFrontendConfig,
    act_dtype: NextGenDtype,
    text_hidden_size: u32,
    n_patches: u32,
    n_vis: u32,
    n_vid: u32,
    patch_embed: Arc<LoadedNextGenWeight>,
    patch_bias: Option<Arc<LoadedNextGenWeight>>,
    patch_shape: NextGenConvGeometry,
    cls_token: Arc<LoadedNextGenWeight>,
    pos_embed: Arc<LoadedNextGenWeight>,
    encoder_layers: Vec<VisionEncoderLayer>,
    post_norm: Arc<LoadedNextGenWeight>,
    video_proj: Arc<LoadedNextGenWeight>,
    video_bias: Option<Arc<LoadedNextGenWeight>>,
    video_shape: NextGenConvGeometry,
    proj_linear_1: Arc<LoadedNextGenWeight>,
    proj_linear_1_bias: Option<Arc<LoadedNextGenWeight>>,
    proj_linear_2: Arc<LoadedNextGenWeight>,
    proj_linear_2_bias: Option<Arc<LoadedNextGenWeight>>,
    conv_scratch: ConvScratchBuffers,
    zero_seq_pos_buf: VulkanDeviceBuffer,
    pv_buf: VulkanDeviceBuffer,
    pvv_buf: VulkanDeviceBuffer,
    b_patch_nchw: VulkanDeviceBuffer,
    b_patch_seq: VulkanDeviceBuffer,
    b_vis: VulkanDeviceBuffer,
    b_vnorm: VulkanDeviceBuffer,
    b_vq: VulkanDeviceBuffer,
    b_vk: VulkanDeviceBuffer,
    b_vv: VulkanDeviceBuffer,
    b_vattn: VulkanDeviceBuffer,
    b_vproj: VulkanDeviceBuffer,
    b_vfc1: VulkanDeviceBuffer,
    b_vid_nchw: VulkanDeviceBuffer,
    b_vid_seq: VulkanDeviceBuffer,
    b_vis_mean: VulkanDeviceBuffer,
    b_vid_mean: VulkanDeviceBuffer,
    b_mm_pool: VulkanDeviceBuffer,
    b_mm_l1: VulkanDeviceBuffer,
    b_mm_proj: VulkanDeviceBuffer,
}

fn req_weight(arena: &NextGenModelArena, name: &str) -> Result<Arc<LoadedNextGenWeight>, String> {
    arena
        .weights
        .get(name)
        .cloned()
        .ok_or_else(|| format!("VlmFrontend missing required tensor '{name}'"))
}

fn opt_bias(arena: &NextGenModelArena, prefix: &str) -> Option<Arc<LoadedNextGenWeight>> {
    arena.weights.get(&format!("{prefix}.bias")).cloned()
}

pub(crate) fn encode_f32_to_dtype_bytes(vals: &[f32], dtype: NextGenDtype) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    match dtype {
        NextGenDtype::Fp16 => {
            for &v in vals {
                out.extend_from_slice(&f32_to_f16_bits_rne_safe(v).to_le_bytes());
            }
        }
        _ => {
            for &v in vals {
                out.extend_from_slice(&f32_to_bf16_bits_rne_nan_safe(v).to_le_bytes());
            }
        }
    }
    out
}

impl VlmFrontend {
    /// Load a `UniversalVlm` frontend when `config.json` declares one; rejects `FP32`
    /// multimodal execution (skip `FP32` multimodal per Wave 5 scope).
    pub fn try_load(
        ctx: &NextGenVulkanContext,
        arena: &NextGenModelArena,
        root_cfg: &serde_json::Value,
        text_hidden_size: u32,
        act_dtype: NextGenDtype,
    ) -> Result<Option<Self>, String> {
        if !VlmFrontendConfig::is_vlm_config(root_cfg) {
            return Ok(None);
        }
        if act_dtype == NextGenDtype::Fp32 {
            return Err("FP32 multimodal VLM frontend is intentionally skipped in next_gen_runtime".to_string());
        }
        let config = VlmFrontendConfig::from_json(root_cfg);
        let vd = config.vision_hidden_size;
        let vi = config.vision_intermediate_size;
        let ps = config.vision_patch_size;
        let tp = config.video_temporal_patch_size;
        let (n_patches, n_vis, n_vid) = config.derived_seq_lens();
        if config.vision_num_heads == 0 || vd % config.vision_num_heads != 0 {
            return Err(format!(
                "VlmFrontend invalid vision_hidden_size={vd}, vision_num_heads={}",
                config.vision_num_heads
            ));
        }

        let (img_h, img_w) = config.image_dims();
        let (vid_t, vid_h, vid_w) = config.video_dims();
        if ps == 0 || tp == 0 || img_h == 0 || img_w == 0 || img_h % ps != 0 || img_w % ps != 0 {
            return Err(format!(
                "VlmFrontend invalid image config: {img_h}x{img_w} with patch_size={ps}"
            ));
        }
        if vid_t == 0 || vid_h == 0 || vid_w == 0 || vid_t % tp != 0 || vid_h % ps != 0 || vid_w % ps != 0 {
            return Err(format!(
                "VlmFrontend invalid video config: {vid_t}x{vid_h}x{vid_w} with temporal={tp}, patch={ps}"
            ));
        }
        let patch_shape = NextGenConvGeometry {
            batch_size: 1,
            groups: 1,
            in_channels_per_group: 3,
            out_channels_per_group: vd,
            d_in: 1,
            h_in: img_h,
            w_in: img_w,
            k_d: 1,
            k_h: ps,
            k_w: ps,
            stride_d: 1,
            stride_h: ps,
            stride_w: ps,
            pad_d: 0,
            pad_h: 0,
            pad_w: 0,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
        };
        let video_shape = NextGenConvGeometry {
            batch_size: 1,
            groups: 1,
            in_channels_per_group: 3,
            out_channels_per_group: vd,
            d_in: vid_t,
            h_in: vid_h,
            w_in: vid_w,
            k_d: tp,
            k_h: ps,
            k_w: ps,
            stride_d: tp,
            stride_h: ps,
            stride_w: ps,
            pad_d: 0,
            pad_h: 0,
            pad_w: 0,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
        };

        let patch_prefix = "vision_tower.embeddings.patch_embedding";
        let patch_embed = req_weight(arena, &format!("{patch_prefix}.weight"))?;
        let patch_bias = opt_bias(arena, patch_prefix);
        let cls_token = req_weight(arena, "vision_tower.embeddings.cls_token")?;
        let pos_embed = req_weight(arena, "vision_tower.embeddings.pos_embed")?;
        if cls_token.format_id != crate::next_gen_runtime::abi::FormatId::Passthrough {
            return Err(format!(
                "VlmFrontend expected Passthrough cls_token, got {:?}",
                cls_token.format_id
            ));
        }
        if pos_embed.format_id != crate::next_gen_runtime::abi::FormatId::Passthrough {
            return Err(format!(
                "VlmFrontend expected Passthrough pos_embed, got {:?}",
                pos_embed.format_id
            ));
        }

        let mut encoder_layers = Vec::new();
        let mut eli = 0usize;
        while arena
            .weights
            .contains_key(&format!("vision_tower.encoder.layers.{eli}.layernorm1.weight"))
        {
            let ep = format!("vision_tower.encoder.layers.{eli}");
            let qp = format!("{ep}.self_attn.q_proj");
            let kp = format!("{ep}.self_attn.k_proj");
            let vp = format!("{ep}.self_attn.v_proj");
            let op = format!("{ep}.self_attn.out_proj");
            let f1p = format!("{ep}.mlp.fc1");
            let f2p = format!("{ep}.mlp.fc2");
            encoder_layers.push(VisionEncoderLayer {
                norm1: req_weight(arena, &format!("{ep}.layernorm1.weight"))?,
                q_proj: req_weight(arena, &format!("{qp}.weight"))?,
                q_bias: opt_bias(arena, &qp),
                k_proj: req_weight(arena, &format!("{kp}.weight"))?,
                k_bias: opt_bias(arena, &kp),
                v_proj: req_weight(arena, &format!("{vp}.weight"))?,
                v_bias: opt_bias(arena, &vp),
                out_proj: req_weight(arena, &format!("{op}.weight"))?,
                out_bias: opt_bias(arena, &op),
                norm2: req_weight(arena, &format!("{ep}.layernorm2.weight"))?,
                fc1: req_weight(arena, &format!("{f1p}.weight"))?,
                fc1_bias: opt_bias(arena, &f1p),
                fc2: req_weight(arena, &format!("{f2p}.weight"))?,
                fc2_bias: opt_bias(arena, &f2p),
            });
            eli += 1;
        }

        let post_norm = req_weight(arena, "vision_tower.post_layernorm.weight")?;
        let vid_prefix = "visual.patch_embed.proj";
        let video_proj = req_weight(arena, &format!("{vid_prefix}.weight"))?;
        let video_bias = opt_bias(arena, vid_prefix);
        let p1_prefix = "multi_modal_projector.linear_1";
        let p2_prefix = "multi_modal_projector.linear_2";
        let proj_linear_1 = req_weight(arena, &format!("{p1_prefix}.weight"))?;
        let proj_linear_1_bias = opt_bias(arena, p1_prefix);
        let proj_linear_2 = req_weight(arena, &format!("{p2_prefix}.weight"))?;
        let proj_linear_2_bias = opt_bias(arena, p2_prefix);

        let eb = dtype_elem_bytes(act_dtype);
        let (max_col, max_nhwc, max_col_g, max_grp) =
            ConvScratchBuffers::required_bytes(&[patch_shape, video_shape], eb)?;
        let conv_scratch = ConvScratchBuffers::allocate(ctx, max_col, max_nhwc, max_col_g, max_grp)?;
        let zero_seq_pos_buf = ctx.alloc_and_upload_device(&[0u8; 256])?;

        let alloc = |elems: usize| -> Result<VulkanDeviceBuffer, String> {
            ctx.allocator
                .alloc_device_buffer(elems.saturating_mul(eb).max(256))
        };
        let vd_sz = vd as usize;
        let vi_sz = vi as usize;
        let np_sz = n_patches as usize;
        let nv_sz = n_vis as usize;
        let nvid_sz = n_vid as usize;
        let n_pv = 3usize
            .saturating_mul(img_h as usize)
            .saturating_mul(img_w as usize);
        let n_pvv = 3usize
            .saturating_mul(vid_t as usize)
            .saturating_mul(vid_h as usize)
            .saturating_mul(vid_w as usize);

        Ok(Some(Self {
            config,
            act_dtype,
            text_hidden_size,
            n_patches,
            n_vis,
            n_vid,
            patch_embed,
            patch_bias,
            patch_shape,
            cls_token,
            pos_embed,
            encoder_layers,
            post_norm,
            video_proj,
            video_bias,
            video_shape,
            proj_linear_1,
            proj_linear_1_bias,
            proj_linear_2,
            proj_linear_2_bias,
            conv_scratch,
            zero_seq_pos_buf,
            pv_buf: alloc(n_pv)?,
            pvv_buf: alloc(n_pvv)?,
            b_patch_nchw: alloc(np_sz * vd_sz)?,
            b_patch_seq: alloc(np_sz * vd_sz)?,
            b_vis: alloc(nv_sz * vd_sz)?,
            b_vnorm: alloc(nv_sz * vd_sz)?,
            b_vq: alloc(nv_sz * vd_sz)?,
            b_vk: alloc(nv_sz * vd_sz)?,
            b_vv: alloc(nv_sz * vd_sz)?,
            b_vattn: alloc(nv_sz * vd_sz)?,
            b_vproj: alloc(nv_sz * vd_sz)?,
            b_vfc1: alloc(nv_sz * vi_sz)?,
            b_vid_nchw: alloc(nvid_sz * vd_sz)?,
            b_vid_seq: alloc(nvid_sz * vd_sz)?,
            b_vis_mean: alloc(vd_sz)?,
            b_vid_mean: alloc(vd_sz)?,
            b_mm_pool: alloc(vd_sz)?,
            b_mm_l1: alloc(text_hidden_size as usize)?,
            b_mm_proj: alloc(text_hidden_size as usize)?,
        }))
    }

    /// Encode real user-supplied image/video payloads into device-ready `BF16`/`FP16` bytes.
    ///
    /// When only one modality is supplied, the omitted modality is zero-filled so synthetic
    /// pixels never pollute real user inputs.
    pub fn encode_image_and_video_inputs(
        config: &VlmFrontendConfig,
        dtype: NextGenDtype,
        media: &VlmMediaInput,
    ) -> Result<(Vec<u8>, Vec<u8>), String> {
        let (img_h, img_w) = config.image_dims();
        let (vid_t, vid_h, vid_w) = config.video_dims();
        let n_pv = 3usize * (img_h as usize) * (img_w as usize);
        let n_pvv = 3usize * (vid_t as usize) * (vid_h as usize) * (vid_w as usize);

        let pv_f32 = match &media.image {
            Some(img) => {
                img.validate(config.vision_patch_size)?;
                fit_image_chw_to_target(img, img_h, img_w)
            }
            None => vec![0.0f32; n_pv],
        };
        let pvv_f32 = match &media.video {
            Some(vid) => {
                vid.validate(config.video_temporal_patch_size, config.vision_patch_size)?;
                fit_video_cthw_to_target(vid, vid_t, vid_h, vid_w)
            }
            None => vec![0.0f32; n_pvv],
        };
        Ok((
            encode_f32_to_dtype_bytes(&pv_f32, dtype),
            encode_f32_to_dtype_bytes(&pvv_f32, dtype),
        ))
    }

    /// Execute the `UniversalVlm` prefill frontend on GPU using the legacy deterministic
    /// synthetic input pattern (`media = None`).
    pub fn run_prefill_frontend(
        &self,
        ctx: &NextGenVulkanContext,
        scratch: &mut MatrixDispatchScratch,
        hidden_buf: BufferBinding,
        first_prompt_tok: u32,
        prompt_len: u32,
    ) -> Result<(), String> {
        self.run_prefill_frontend_with_media(ctx, scratch, hidden_buf, first_prompt_tok, prompt_len, None)
    }

    /// Encode and upload `UniversalVlm` image/video inputs into `self.pv_buf` / `self.pvv_buf`
    /// prior to command recording so the frontend and decoder share one command buffer.
    pub fn upload_prefill_inputs(
        &self,
        ctx: &NextGenVulkanContext,
        first_prompt_tok: u32,
        media: Option<&VlmMediaInput>,
    ) -> Result<(), String> {
        let dt = self.act_dtype;
        let (pv_bytes, pvv_bytes) = if let Some(real_media) =
            media.filter(|m| m.image.is_some() || m.video.is_some())
        {
            Self::encode_image_and_video_inputs(&self.config, dt, real_media)?
        } else {
            // Deterministic synthesis matching `model_runner.rs:6779-6790`.
            let (img_h, img_w) = self.config.image_dims();
            let (vid_t, vid_h, vid_w) = self.config.video_dims();
            let seed_f = (((first_prompt_tok as f32) % 17.0) - 8.0) * 0.0625;
            let n_pv = 3usize * (img_h as usize) * (img_w as usize);
            let pv_denom = n_pv.saturating_sub(1).max(1) as f32;
            let pv_f32: Vec<f32> = (0..n_pv)
                .map(|i| -0.5 + (i as f32) / pv_denom + seed_f)
                .collect();
            let n_pvv = 3usize * (vid_t as usize) * (vid_h as usize) * (vid_w as usize);
            let pvv_denom = n_pvv.saturating_sub(1).max(1) as f32;
            let pvv_f32: Vec<f32> = (0..n_pvv)
                .map(|i| -0.5 + (i as f32) / pvv_denom - seed_f)
                .collect();
            (
                encode_f32_to_dtype_bytes(&pv_f32, dt),
                encode_f32_to_dtype_bytes(&pvv_f32, dt),
            )
        };
        ctx.upload_into_device(&self.pv_buf, 0, &pv_bytes)?;
        ctx.upload_into_device(&self.pvv_buf, 0, &pvv_bytes)
    }

    /// Execute the `UniversalVlm` prefill frontend on GPU with optional real user-supplied
    /// image/video pixel inputs (`VlmMediaInput`) and add the projected multimodal summary
    /// (`0.125 * proj(0.5 * (vis_mean + vid_mean))`) into `hidden_buf`.
    pub fn run_prefill_frontend_with_media(
        &self,
        ctx: &NextGenVulkanContext,
        scratch: &mut MatrixDispatchScratch,
        hidden_buf: BufferBinding,
        first_prompt_tok: u32,
        prompt_len: u32,
        media: Option<&VlmMediaInput>,
    ) -> Result<(), String> {
        self.upload_prefill_inputs(ctx, first_prompt_tok, media)?;
        let mut rec = ctx.begin_recording(true)?;
        self.record_prefill_frontend(ctx, &mut rec, scratch, hidden_buf, prompt_len)?;
        let graph = rec.finish()?;
        ctx.submit_and_wait(&graph)
    }

    /// Record the `UniversalVlm` prefill frontend dispatches into `rec` after
    /// [`Self::upload_prefill_inputs`] has populated `self.pv_buf` and `self.pvv_buf`.
    /// Ends with a compute barrier (`record_elem_scale_add_typed`) so downstream decoder layers
    /// can be recorded directly into the same command buffer with `0` intermediate waits.
    pub fn record_prefill_frontend(
        &self,
        ctx: &NextGenVulkanContext,
        rec: &mut NextGenCommandRecorder<'_>,
        scratch: &mut MatrixDispatchScratch,
        hidden_buf: BufferBinding,
        prompt_len: u32,
    ) -> Result<(), String> {
        let dt = self.act_dtype;
        let bb_dt = backbone_dtype_code(dt);
        let is_b32 = dtype_elem_bytes(dt) == 4;
        let vd = self.config.vision_hidden_size;
        let vi = self.config.vision_intermediate_size;
        let vh = self.config.vision_num_heads;
        let vhd = vd / vh;
        let h = self.text_hidden_size;

        let pos_dt = backbone_dtype_code_from_orig_str(&self.pos_embed.orig_dtype);
        let cls_dt = backbone_dtype_code_from_orig_str(&self.cls_token.orig_dtype);

        scratch.clear_stage_a_cache();

        // Image Conv2d -> transpose [vd, n_patches] -> [n_patches, vd] -> cls + pos embed
        record_nextgen_conv_forward(
            ctx,
            rec,
            scratch,
            &self.conv_scratch,
            &self.patch_embed,
            self.patch_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.pv_buf),
            BufferBinding::whole(&self.b_patch_nchw),
            &self.patch_shape,
            dt,
            dt,
        )?;
        record_matrix_transpose(
            ctx,
            rec,
            is_b32,
            BufferBinding::whole(&self.b_patch_nchw),
            BufferBinding::whole(&self.b_patch_seq),
            vd,
            self.n_patches,
        )?;
        record_elem_cls_pos_embed_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_patch_seq),
            BufferBinding::whole(&self.pos_embed.weight_buf1),
            BufferBinding::whole(&self.cls_token.weight_buf1),
            BufferBinding::whole(&self.b_vis),
            self.n_vis * vd,
            self.n_patches,
            vd,
            bb_dt,
            pos_dt,
            cls_dt,
            bb_dt,
            false,
        )?;

        // Bidirectional vision encoder layers
        for el in &self.encoder_layers {
            record_rmsnorm_typed(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vis),
                BufferBinding::whole(&el.norm1.weight_buf1),
                BufferBinding::whole(&self.b_vnorm),
                self.n_vis,
                vd,
                VISION_EPS_BITS,
                0,
                bb_dt,
            )?;
            scratch.clear_stage_a_cache();
            record_linear_with_dtype_siblings(
                ctx,
                rec,
                scratch,
                &[
                    (
                        el.q_proj.as_ref(),
                        el.q_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.b_vq),
                    ),
                    (
                        el.k_proj.as_ref(),
                        el.k_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.b_vk),
                    ),
                    (
                        el.v_proj.as_ref(),
                        el.v_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                        BufferBinding::whole(&self.b_vv),
                    ),
                ],
                BufferBinding::whole(&self.b_vnorm),
                self.n_vis,
                false,
                dt,
                dt,
            )?;
            record_attn_bidirectional_typed(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vq),
                BufferBinding::whole(&self.b_vk),
                BufferBinding::whole(&self.b_vv),
                BufferBinding::whole(&self.zero_seq_pos_buf),
                BufferBinding::whole(&self.b_vattn),
                self.n_vis,
                vh,
                vhd,
                bb_dt,
            )?;
            scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &el.out_proj,
                BufferBinding::whole(&self.b_vattn),
                el.out_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                BufferBinding::whole(&self.b_vproj),
                self.n_vis,
                false,
                dt,
                dt,
            )?;
            record_elem_residual_add(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vis),
                BufferBinding::whole(&self.b_vproj),
                None,
                BufferBinding::whole(&self.b_vis),
                self.n_vis * vd,
                bb_dt,
            )?;
            record_rmsnorm_typed(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vis),
                BufferBinding::whole(&el.norm2.weight_buf1),
                BufferBinding::whole(&self.b_vnorm),
                self.n_vis,
                vd,
                VISION_EPS_BITS,
                0,
                bb_dt,
            )?;
            scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &el.fc1,
                BufferBinding::whole(&self.b_vnorm),
                el.fc1_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                BufferBinding::whole(&self.b_vfc1),
                self.n_vis,
                false,
                dt,
                dt,
            )?;
            record_elem_gelu(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vfc1),
                BufferBinding::whole(&self.b_vfc1),
                self.n_vis * vi,
                true,
                bb_dt,
            )?;
            scratch.clear_stage_a_cache();
            record_linear_with_dtype(
                ctx,
                rec,
                scratch,
                &el.fc2,
                BufferBinding::whole(&self.b_vfc1),
                el.fc2_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
                BufferBinding::whole(&self.b_vproj),
                self.n_vis,
                false,
                dt,
                dt,
            )?;
            record_elem_residual_add(
                ctx,
                rec,
                BufferBinding::whole(&self.b_vis),
                BufferBinding::whole(&self.b_vproj),
                None,
                BufferBinding::whole(&self.b_vis),
                self.n_vis * vd,
                bb_dt,
            )?;
        }

        // Post norm + video Conv3d + transpose
        record_rmsnorm_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_vis),
            BufferBinding::whole(&self.post_norm.weight_buf1),
            BufferBinding::whole(&self.b_vis),
            self.n_vis,
            vd,
            VISION_EPS_BITS,
            0,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_nextgen_conv_forward(
            ctx,
            rec,
            scratch,
            &self.conv_scratch,
            &self.video_proj,
            self.video_bias.as_deref().map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.pvv_buf),
            BufferBinding::whole(&self.b_vid_nchw),
            &self.video_shape,
            dt,
            dt,
        )?;
        record_matrix_transpose(
            ctx,
            rec,
            is_b32,
            BufferBinding::whole(&self.b_vid_nchw),
            BufferBinding::whole(&self.b_vid_seq),
            vd,
            self.n_vid,
        )?;

        // Mean pool both streams -> 0.5*(vis_mean + vid_mean) -> proj_linear_1 -> SiLU -> proj_linear_2
        record_elem_mean_pool_seq_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_vis),
            BufferBinding::whole(&self.b_vis_mean),
            vd,
            self.n_vis,
            vd,
            bb_dt,
            bb_dt,
        )?;
        record_elem_mean_pool_seq_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_vid_seq),
            BufferBinding::whole(&self.b_vid_mean),
            vd,
            self.n_vid,
            vd,
            bb_dt,
            bb_dt,
        )?;
        record_elem_scale_add_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_vis_mean),
            BufferBinding::whole(&self.b_vid_mean),
            BufferBinding::whole(&self.b_mm_pool),
            vd,
            1,
            vd,
            bb_dt,
            bb_dt,
            bb_dt,
            false,
            0.5f32.to_bits(),
            0.5f32.to_bits(),
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.proj_linear_1,
            BufferBinding::whole(&self.b_mm_pool),
            self.proj_linear_1_bias
                .as_deref()
                .map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.b_mm_l1),
            1,
            false,
            dt,
            dt,
        )?;
        record_elem_silu_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_mm_l1),
            BufferBinding::whole(&self.b_mm_l1),
            1,
            h,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.proj_linear_2,
            BufferBinding::whole(&self.b_mm_l1),
            self.proj_linear_2_bias
                .as_deref()
                .map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.b_mm_proj),
            1,
            false,
            dt,
            dt,
        )?;
        record_elem_scale_add_typed(
            ctx,
            rec,
            hidden_buf,
            BufferBinding::whole(&self.b_mm_proj),
            hidden_buf,
            prompt_len * h,
            prompt_len,
            h,
            bb_dt,
            bb_dt,
            bb_dt,
            true,
            1.0f32.to_bits(),
            0.125f32.to_bits(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_vlm_variable_resolution_config_and_mrope_grid() {
        let cfg_json = serde_json::json!({
            "model_type": "universal_vlm",
            "vision_image_size": 56,
            "vision_image_height": 28,
            "vision_image_width": 56,
            "vision_patch_size": 14,
            "video_temporal_patch_size": 2,
            "video_num_frames": 6,
            "video_height": 28,
            "video_width": 42,
        });
        let cfg = VlmFrontendConfig::from_json(&cfg_json);
        assert_eq!(cfg.image_dims(), (28, 56));
        assert_eq!(cfg.video_dims(), (6, 28, 42));
        // image: (28/14)*(56/14)=8 patches -> n_vis=9; video: (6/2)*(28/14)*(42/14)=18.
        assert_eq!(cfg.derived_seq_lens(), (8, 9, 18));

        let mrope = build_mrope_positions_for_grid(2, 2, 3, 10);
        assert_eq!(mrope.len(), 12);
        assert_eq!(mrope[0], [10, 10, 10]);
        assert_eq!(mrope[5], [10, 11, 12]);
        assert_eq!(mrope[11], [11, 11, 12]);
    }

    #[test]
    fn test_vlm_media_validation_fit_and_encode() {
        let cfg = VlmFrontendConfig::from_json(&serde_json::json!({
            "model_type": "universal_vlm",
            "vision_image_size": 28,
            "vision_patch_size": 14,
            "video_temporal_patch_size": 2,
            "video_num_frames": 2,
            "video_height": 14,
            "video_width": 14,
        }));
        let bad_img = VlmImageInput {
            height: 15,
            width: 14,
            chw_values: vec![0.0; 3 * 15 * 14],
        };
        assert!(bad_img.validate(14).is_err());

        // Exact-size image passes through without modification; omitted video is zero-filled.
        let exact_img = VlmImageInput {
            height: 28,
            width: 28,
            chw_values: (0..3 * 28 * 28).map(|i| (i % 7) as f32 * 0.25).collect(),
        };
        let (pv, pvv) = VlmFrontend::encode_image_and_video_inputs(
            &cfg,
            NextGenDtype::Bf16,
            &VlmMediaInput {
                image: Some(exact_img.clone()),
                video: None,
            },
        )
        .unwrap();
        assert_eq!(pv.len(), 3 * 28 * 28 * 2);
        assert_eq!(pvv.len(), 3 * 2 * 14 * 14 * 2);
        assert!(pvv.iter().all(|&b| b == 0));

        // Variable-resolution image (14x28 -> 28x28) uses exact integer nearest-neighbor mapping.
        let var_img = VlmImageInput {
            height: 14,
            width: 28,
            chw_values: (0..3 * 14 * 28).map(|i| i as f32 * 0.001).collect(),
        };
        let (pv_var, _) = VlmFrontend::encode_image_and_video_inputs(
            &cfg,
            NextGenDtype::Fp16,
            &VlmMediaInput {
                image: Some(var_img.clone()),
                video: None,
            },
        )
        .unwrap();
        assert_eq!(pv_var.len(), 3 * 28 * 28 * 2);
        let fitted = fit_image_chw_to_target(&var_img, 28, 28);
        assert_eq!(fitted[0], var_img.chw_values[0]);
        assert_eq!(fitted[28], var_img.chw_values[0]);
        assert_eq!(fitted[2 * 28], var_img.chw_values[28]);
    }
}
