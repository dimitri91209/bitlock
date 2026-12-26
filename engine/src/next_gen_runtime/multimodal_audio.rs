// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Universal `AudioFrontend` / `UniversalAudio` multimodal encoder tower for `next_gen_runtime`
//! across all active non-`FP32` dtypes (`BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4`).
//!
//! Mirrors legacy `engine/src/runtime/model_runner.rs` (`AudioFrontend`, lines `5047-5084`,
//! `5786-5875`, `7062-7186`) op-for-op with `0` runtime allocations (`Core Rule 1`), reusing
//! existing pure-integer Vulkan shaders (`conv3d_im2col_b16`, `conv_nhwc_to_nchw_b16`,
//! `elem_residual_and_fusion`, `attn_batched_gqa_or_bi`, `backbone_rmsnorm`, `elem_gelu`).
//!
//! Pipeline:
//!   `mel_buf [num_mel_bins, 70]`
//!     -> `conv1` (stride=1, pad=1) -> `gelu(tanh)`
//!     -> `conv2` (stride=2, pad=1) -> `gelu(tanh)`
//!     -> `grouped_conv` (groups=audio_conv_groups, stride=1, pad=1) -> `gelu(tanh)`
//!     -> `depthwise_conv1d` (`[ad, 35] * [ad, k_dw] -> [ad, seq_len]`)
//!     -> `matrix_transpose` (`[ad, seq_len] -> [seq_len, ad]`)
//!     -> `add2` (`embed_positions`)
//!     -> `rmsnorm` (`enc_norm1`) -> `q/k/v` -> bidirectional attn -> `out` -> residual `add2`
//!     -> `rmsnorm` (`enc_norm2`) -> `fc1` -> `gelu(tanh)` -> `fc2` -> residual `add2`
//!     -> `rmsnorm` (`enc_final_norm`) -> `mean_pool_seq` -> `audio_projector`
//!     -> broadcast `scale_add` (`hidden_buf += 0.125 * proj_out`)
//!
//! Used by: `crate::next_gen_runtime::transformer_runner`.
//! Calls: `crate::common::float_formats`, `crate::next_gen_runtime::{backbone_ops, buffer_arena,
//!        conv_dispatch, dispatch_matrix, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::float_formats::{f32_to_bf16_bits_rne_nan_safe, f32_to_f16_bits_rne_safe};
use crate::next_gen_runtime::abi::{FormatId, NextGenDtype};
use crate::next_gen_runtime::backbone_ops::{
    backbone_dtype_code, backbone_dtype_code_from_orig_str, record_attn_bidirectional_typed,
    record_elem_add2_typed, record_elem_depthwise_conv1d_typed, record_elem_gelu,
    record_elem_mean_pool_seq_typed, record_elem_residual_add, record_elem_scale_add_typed,
    record_rmsnorm_typed,
};
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, NextGenModelArena};
use crate::next_gen_runtime::conv_dispatch::{
    dtype_elem_bytes, record_matrix_transpose, record_nextgen_conv_forward, ConvScratchBuffers,
    NextGenConvGeometry,
};
use crate::next_gen_runtime::dispatch_matrix::{record_linear_with_dtype, MatrixDispatchScratch};
use crate::next_gen_runtime::vulkan_context::{
    BufferBinding, NextGenCommandRecorder, NextGenVulkanContext,
};
use std::sync::Arc;

const AUDIO_EPS_BITS: u32 = 1e-5f32.to_bits();
const DEFAULT_AUDIO_IN_FRAMES: u32 = 70;

/// Exact output time length of `Conv1d(k=3, stride=2, pad=1)` over `in_frames` input frames.
#[inline]
pub fn conv2_out_frames(in_frames: u32) -> u32 {
    if in_frames < 1 {
        0
    } else {
        (in_frames - 1) / 2 + 1
    }
}

/// Real log-mel spectrogram input in `[num_mel_bins, num_frames]` row-major layout (`f32` samples).
#[derive(Clone, Debug, PartialEq)]
pub struct AudioMelInput {
    pub num_mel_bins: u32,
    pub num_frames: u32,
    pub mel_values: Vec<f32>,
}

impl AudioMelInput {
    /// Validate non-empty `[expected_mel_bins, num_frames]` row-major mel payload.
    pub fn validate(&self, expected_mel_bins: u32) -> Result<(), String> {
        if self.num_mel_bins == 0 || self.num_frames == 0 {
            return Err(format!(
                "AudioMelInput dimensions must be > 0 (got {}x{})",
                self.num_mel_bins, self.num_frames
            ));
        }
        if self.num_mel_bins != expected_mel_bins {
            return Err(format!(
                "AudioMelInput expected num_mel_bins={expected_mel_bins}, got {}",
                self.num_mel_bins
            ));
        }
        let expected = (self.num_mel_bins as usize)
            .checked_mul(self.num_frames as usize)
            .ok_or_else(|| "AudioMelInput element count overflow".to_string())?;
        if self.mel_values.len() != expected {
            return Err(format!(
                "AudioMelInput expected {expected} elements for [{}, {}], got {}",
                self.num_mel_bins,
                self.num_frames,
                self.mel_values.len()
            ));
        }
        Ok(())
    }
}

/// Fit mel spectrogram `[bins, src_frames]` to `[bins, dst_frames]` using exact passthrough when
/// matching or pure-integer nearest-neighbor time mapping `(dst_t * src_frames) / dst_frames`
/// (`0` float math or accumulators).
fn fit_mel_to_frames(src: &AudioMelInput, dst_frames: u32) -> Vec<f32> {
    if src.num_frames == dst_frames {
        return src.mel_values.clone();
    }
    let bins = src.num_mel_bins as usize;
    let st = src.num_frames as usize;
    let dt = dst_frames as usize;
    let mut out = vec![0.0f32; bins * dt];
    for b in 0..bins {
        let src_off = b * st;
        let dst_off = b * dt;
        for t in 0..dt {
            let src_t = (((t as u64) * (st as u64)) / (dt as u64)) as usize;
            out[dst_off + t] = src.mel_values[src_off + src_t];
        }
    }
    out
}

/// Parsed `UniversalAudio` tower dimensions from `config.json`.
#[derive(Clone, Copy, Debug)]
pub struct AudioFrontendConfig {
    pub num_mel_bins: u32,
    pub audio_hidden_size: u32,
    pub audio_intermediate_size: u32,
    pub audio_num_heads: u32,
    pub audio_conv_groups: u32,
    pub audio_max_positions: u32,
    pub audio_input_frames: u32,
}

impl AudioFrontendConfig {
    /// Parse `UniversalAudio` config fields with defaults matching `UniversalAudioConfig`.
    pub fn from_json(root: &serde_json::Value) -> Self {
        let get_u32 = |key: &str, default: u32| -> u32 {
            root.get(key)
                .and_then(|v| v.as_u64())
                .map(|v| v as u32)
                .unwrap_or(default)
        };
        let audio_hidden_size = get_u32("audio_hidden_size", 512);
        let audio_intermediate_size = get_u32("audio_intermediate_size", 1024);
        Self {
            num_mel_bins: get_u32("num_mel_bins", 80),
            audio_hidden_size,
            audio_intermediate_size,
            audio_num_heads: get_u32("audio_num_heads", 8),
            audio_conv_groups: get_u32("audio_conv_groups", 16),
            audio_max_positions: get_u32("audio_max_positions", 32),
            audio_input_frames: get_u32("audio_input_frames", DEFAULT_AUDIO_IN_FRAMES),
        }
    }

    /// Configured `(input_frames, mid_frames)` after `conv2` stride-2 downsampling.
    #[inline]
    pub fn frame_dims(&self) -> (u32, u32) {
        let in_f = self.audio_input_frames;
        (in_f, conv2_out_frames(in_f))
    }

    /// Returns `true` when `config.json` declares a `UniversalAudio` checkpoint.
    pub fn is_audio_config(root: &serde_json::Value) -> bool {
        let model_type = root
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        if model_type == "universal_audio" {
            return true;
        }
        root.get("architectures")
            .and_then(|v| v.as_array())
            .is_some_and(|arr| {
                arr.iter()
                    .any(|a| a.as_str().is_some_and(|s| s.contains("UniversalAudio")))
            })
    }
}

/// Pre-loaded `UniversalAudio` frontend weights and static scratch buffers.
pub struct AudioFrontend {
    pub config: AudioFrontendConfig,
    pub text_hidden_size: u32,
    pub act_dtype: NextGenDtype,
    conv1: Arc<LoadedNextGenWeight>,
    conv1_bias: Option<Arc<LoadedNextGenWeight>>,
    conv1_geom: NextGenConvGeometry,
    conv2: Arc<LoadedNextGenWeight>,
    conv2_bias: Option<Arc<LoadedNextGenWeight>>,
    conv2_geom: NextGenConvGeometry,
    grouped_conv: Arc<LoadedNextGenWeight>,
    grouped_conv_bias: Option<Arc<LoadedNextGenWeight>>,
    grouped_geom: NextGenConvGeometry,
    depthwise_w: Arc<LoadedNextGenWeight>,
    depthwise_k: u32,
    depthwise_dt: u32,
    embed_positions: Arc<LoadedNextGenWeight>,
    embed_pos_dt: u32,
    enc_seq_len: u32,
    enc_norm1: Arc<LoadedNextGenWeight>,
    enc_q: Arc<LoadedNextGenWeight>,
    enc_k: Arc<LoadedNextGenWeight>,
    enc_v: Arc<LoadedNextGenWeight>,
    enc_out: Arc<LoadedNextGenWeight>,
    enc_norm2: Arc<LoadedNextGenWeight>,
    enc_fc1: Arc<LoadedNextGenWeight>,
    enc_fc2: Arc<LoadedNextGenWeight>,
    enc_final_norm: Arc<LoadedNextGenWeight>,
    audio_projector: Arc<LoadedNextGenWeight>,
    conv_scratch: ConvScratchBuffers,
    zero_seq_pos_buf: VulkanDeviceBuffer,
    mel_buf: VulkanDeviceBuffer,
    b_c1: VulkanDeviceBuffer,
    b_c2: VulkanDeviceBuffer,
    b_cg: VulkanDeviceBuffer,
    b_dw: VulkanDeviceBuffer,
    b_seq: VulkanDeviceBuffer,
    b_anorm: VulkanDeviceBuffer,
    b_aq: VulkanDeviceBuffer,
    b_ak: VulkanDeviceBuffer,
    b_av: VulkanDeviceBuffer,
    b_aattn: VulkanDeviceBuffer,
    b_aproj: VulkanDeviceBuffer,
    b_afc1: VulkanDeviceBuffer,
    b_amean: VulkanDeviceBuffer,
    b_asum: VulkanDeviceBuffer,
}

fn require_weight(
    arena: &NextGenModelArena,
    key: &str,
) -> Result<Arc<LoadedNextGenWeight>, String> {
    arena
        .weights
        .get(key)
        .cloned()
        .ok_or_else(|| format!("missing UniversalAudio weight '{key}'"))
}

fn optional_weight(
    arena: &NextGenModelArena,
    key: &str,
) -> Option<Arc<LoadedNextGenWeight>> {
    arena.weights.get(key).cloned()
}

/// Synthesize deterministic mel-spectrogram bytes matching legacy `model_runner.rs:7067-7072`
/// bit-for-bit (supports `BF16` and `FP16`).
fn synthesize_mel_bytes(first_prompt_tok: u32, n_mel: usize, dtype: NextGenDtype) -> Vec<u8> {
    let seed_f = (((first_prompt_tok as f32) % 19.0) - 9.0) * 0.0625;
    let denom = n_mel.saturating_sub(1).max(1) as f32;
    let mut out = Vec::with_capacity(n_mel * dtype_elem_bytes(dtype));
    for i in 0..n_mel {
        let v = -0.5 + (i as f32) / denom + seed_f;
        let bits = match dtype {
            NextGenDtype::Fp16 => f32_to_f16_bits_rne_safe(v),
            _ => f32_to_bf16_bits_rne_nan_safe(v),
        };
        out.extend_from_slice(&bits.to_le_bytes());
    }
    out
}

impl AudioFrontend {
    /// Load and pre-allocate `AudioFrontend` if the checkpoint is a `UniversalAudio` model.
    ///
    /// Supports `BF16`, `FP16`, `FP8`, `INT8`, `GPTQ INT4`, and `NVFP4` weights with `BF16`/`FP16`
    /// activations (`FP32` multimodal is explicitly skipped per Wave 5 scope).
    pub fn try_load(
        ctx: &NextGenVulkanContext,
        arena: &NextGenModelArena,
        root_cfg: &serde_json::Value,
        text_hidden_size: u32,
        act_dtype: NextGenDtype,
    ) -> Result<Option<Self>, String> {
        let has_audio_weights = arena.weights.contains_key("audio_tower.conv1.weight")
            && arena.weights.contains_key("audio_projector.weight");
        if !AudioFrontendConfig::is_audio_config(root_cfg) && !has_audio_weights {
            return Ok(None);
        }
        if act_dtype == NextGenDtype::Fp32 {
            return Err(
                "FP32 multimodal audio tower is out of scope (supported: BF16/FP16 activations across BF16/FP16/FP8/INT8/GPTQ INT4/NVFP4 weights)"
                    .to_string(),
            );
        }
        let config = AudioFrontendConfig::from_json(root_cfg);
        let ad = config.audio_hidden_size;
        let ai = config.audio_intermediate_size;
        let mb = config.num_mel_bins;
        let ag = config.audio_conv_groups;
        let ah = config.audio_num_heads;
        if ad == 0 || ag == 0 || ah == 0 || ad % ag != 0 || ad % ah != 0 {
            return Err(format!(
                "invalid UniversalAudio config: audio_hidden_size={ad}, audio_conv_groups={ag}, audio_num_heads={ah}"
            ));
        }

        let (in_frames, mid_frames) = config.frame_dims();
        if in_frames < 3 || mid_frames == 0 {
            return Err(format!(
                "invalid UniversalAudio audio_input_frames={in_frames} (mid_frames={mid_frames})"
            ));
        }

        let conv1_geom = NextGenConvGeometry {
            batch_size: 1,
            groups: 1,
            in_channels_per_group: mb,
            out_channels_per_group: ad,
            d_in: 1,
            h_in: 1,
            w_in: in_frames,
            k_d: 1,
            k_h: 1,
            k_w: 3,
            stride_d: 1,
            stride_h: 1,
            stride_w: 1,
            pad_d: 0,
            pad_h: 0,
            pad_w: 1,
            dil_d: 1,
            dil_h: 1,
            dil_w: 1,
        };
        let conv2_geom = NextGenConvGeometry {
            in_channels_per_group: ad,
            stride_w: 2,
            ..conv1_geom
        };
        let grouped_geom = NextGenConvGeometry {
            groups: ag,
            in_channels_per_group: ad / ag,
            out_channels_per_group: ad / ag,
            w_in: mid_frames,
            stride_w: 1,
            ..conv1_geom
        };

        let conv1 = require_weight(arena, "audio_tower.conv1.weight")?;
        let conv1_bias = optional_weight(arena, "audio_tower.conv1.bias");
        let conv2 = require_weight(arena, "audio_tower.conv2.weight")?;
        let conv2_bias = optional_weight(arena, "audio_tower.conv2.bias");
        let grouped_conv = require_weight(arena, "audio_tower.grouped_conv.weight")?;
        let grouped_conv_bias = optional_weight(arena, "audio_tower.grouped_conv.bias");
        let depthwise_w = require_weight(arena, "audio_tower.depthwise_conv.weight")?;
        if depthwise_w.format_id != FormatId::Passthrough {
            return Err(format!(
                "audio_tower.depthwise_conv.weight must remain verbatim Passthrough (got {:?})",
                depthwise_w.format_id
            ));
        }
        let depthwise_k = depthwise_w.orig_shape.last().copied().unwrap_or(4) as u32;
        if depthwise_k == 0 || mid_frames + 1 < depthwise_k {
            return Err(format!("invalid audio depthwise_conv kernel size: {depthwise_k}"));
        }
        let enc_seq_len = mid_frames - depthwise_k + 1;
        let depthwise_dt = backbone_dtype_code_from_orig_str(&depthwise_w.orig_dtype);
        let embed_positions = require_weight(arena, "model.encoder.embed_positions.weight")?;
        if embed_positions.format_id != FormatId::Passthrough {
            return Err(format!(
                "model.encoder.embed_positions.weight must remain verbatim Passthrough (got {:?})",
                embed_positions.format_id
            ));
        }
        let embed_pos_dt = backbone_dtype_code_from_orig_str(&embed_positions.orig_dtype);

        let enc_norm1 = require_weight(arena, "model.encoder.layernorm1.weight")?;
        let enc_q = require_weight(arena, "model.encoder.self_attn.q_proj.weight")?;
        let enc_k = require_weight(arena, "model.encoder.self_attn.k_proj.weight")?;
        let enc_v = require_weight(arena, "model.encoder.self_attn.v_proj.weight")?;
        let enc_out = require_weight(arena, "model.encoder.self_attn.out_proj.weight")?;
        let enc_norm2 = require_weight(arena, "model.encoder.layernorm2.weight")?;
        let enc_fc1 = require_weight(arena, "model.encoder.fc1.weight")?;
        let enc_fc2 = require_weight(arena, "model.encoder.fc2.weight")?;
        let enc_final_norm = require_weight(arena, "model.encoder.layer_norm.weight")?;
        let audio_projector = require_weight(arena, "audio_projector.weight")?;

        let eb = dtype_elem_bytes(act_dtype);
        let (max_col, max_nhwc, max_col_g, max_grp) =
            ConvScratchBuffers::required_bytes(&[conv1_geom, conv2_geom, grouped_geom], eb)?;
        let conv_scratch =
            ConvScratchBuffers::allocate(ctx, max_col, max_nhwc, max_col_g, max_grp)?;
        let zero_seq_pos_buf = ctx.alloc_and_upload_device(&[0u8; 4])?;

        let ad_sz = ad as usize;
        let ai_sz = ai as usize;
        let seq_sz = enc_seq_len as usize;
        let n_mel = (mb as usize) * (in_frames as usize);
        let alloc = |elems: usize| -> Result<VulkanDeviceBuffer, String> {
            ctx.allocator.alloc_device_buffer((elems * eb).max(256))
        };

        Ok(Some(Self {
            config,
            text_hidden_size,
            act_dtype,
            conv1,
            conv1_bias,
            conv1_geom,
            conv2,
            conv2_bias,
            conv2_geom,
            grouped_conv,
            grouped_conv_bias,
            grouped_geom,
            depthwise_w,
            depthwise_k,
            depthwise_dt,
            embed_positions,
            embed_pos_dt,
            enc_seq_len,
            enc_norm1,
            enc_q,
            enc_k,
            enc_v,
            enc_out,
            enc_norm2,
            enc_fc1,
            enc_fc2,
            enc_final_norm,
            audio_projector,
            conv_scratch,
            zero_seq_pos_buf,
            mel_buf: alloc(n_mel)?,
            b_c1: alloc(ad_sz * (in_frames as usize))?,
            b_c2: alloc(ad_sz * (mid_frames as usize))?,
            b_cg: alloc(ad_sz * (mid_frames as usize))?,
            b_dw: alloc(ad_sz * seq_sz)?,
            b_seq: alloc(seq_sz * ad_sz)?,
            b_anorm: alloc(seq_sz * ad_sz)?,
            b_aq: alloc(seq_sz * ad_sz)?,
            b_ak: alloc(seq_sz * ad_sz)?,
            b_av: alloc(seq_sz * ad_sz)?,
            b_aattn: alloc(seq_sz * ad_sz)?,
            b_aproj: alloc(seq_sz * ad_sz)?,
            b_afc1: alloc(seq_sz * ai_sz)?,
            b_amean: alloc(ad_sz)?,
            b_asum: alloc(text_hidden_size as usize)?,
        }))
    }

    /// Validate and encode a real user-supplied mel spectrogram into device-ready `BF16`/`FP16`
    /// bytes, fitting variable frame counts with pure-integer nearest-neighbor resampling.
    pub fn encode_mel_input(
        config: &AudioFrontendConfig,
        dtype: NextGenDtype,
        mel: &AudioMelInput,
    ) -> Result<Vec<u8>, String> {
        mel.validate(config.num_mel_bins)?;
        let (in_frames, _) = config.frame_dims();
        let fitted = fit_mel_to_frames(mel, in_frames);
        let mut out = Vec::with_capacity(fitted.len() * dtype_elem_bytes(dtype));
        for &v in &fitted {
            let bits = match dtype {
                NextGenDtype::Fp16 => f32_to_f16_bits_rne_safe(v),
                _ => f32_to_bf16_bits_rne_nan_safe(v),
            };
            out.extend_from_slice(&bits.to_le_bytes());
        }
        Ok(out)
    }

    /// Execute the `UniversalAudio` prefill frontend on GPU using the legacy deterministic
    /// synthetic mel spectrogram (`mel_input = None`).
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

    /// Execute the `UniversalAudio` prefill frontend on GPU with optional real user-supplied
    /// log-mel spectrogram input (`AudioMelInput`) and add the projected summary
    /// (`0.125 * audio_projector(mean_pool(enc_out))`) into `hidden_buf`.
    /// Encode and upload the `UniversalAudio` log-mel input into `self.mel_buf` prior to command
    /// recording so the frontend and decoder share one command buffer.
    pub fn upload_prefill_inputs(
        &self,
        ctx: &NextGenVulkanContext,
        first_prompt_tok: u32,
        mel_input: Option<&AudioMelInput>,
    ) -> Result<(), String> {
        let dt = self.act_dtype;
        let (in_frames, _) = self.config.frame_dims();
        let mel_bytes = if let Some(real_mel) = mel_input {
            Self::encode_mel_input(&self.config, dt, real_mel)?
        } else {
            let n_mel = (self.config.num_mel_bins as usize) * (in_frames as usize);
            synthesize_mel_bytes(first_prompt_tok, n_mel, dt)
        };
        ctx.upload_into_device(&self.mel_buf, 0, &mel_bytes)
    }

    /// Execute the `UniversalAudio` prefill frontend on GPU with optional real user-supplied
    /// log-mel spectrogram input (`AudioMelInput`) and add the projected summary into `hidden_buf`.
    pub fn run_prefill_frontend_with_media(
        &self,
        ctx: &NextGenVulkanContext,
        scratch: &mut MatrixDispatchScratch,
        hidden_buf: BufferBinding,
        first_prompt_tok: u32,
        prompt_len: u32,
        mel_input: Option<&AudioMelInput>,
    ) -> Result<(), String> {
        self.upload_prefill_inputs(ctx, first_prompt_tok, mel_input)?;
        let mut rec = ctx.begin_recording(true)?;
        self.record_prefill_frontend(ctx, &mut rec, scratch, hidden_buf, prompt_len)?;
        let graph = rec.finish()?;
        ctx.submit_and_wait(&graph)
    }

    /// Record the `UniversalAudio` prefill frontend dispatches into `rec` after
    /// [`Self::upload_prefill_inputs`] has populated `self.mel_buf`.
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
        let ad = self.config.audio_hidden_size;
        let ai = self.config.audio_intermediate_size;
        let ah = self.config.audio_num_heads;
        let ahd = ad / ah;
        let seq_len = self.enc_seq_len;
        let h = self.text_hidden_size;
        let (in_frames, mid_frames) = self.config.frame_dims();

        // Stage 1: conv1 -> gelu -> conv2 -> gelu -> grouped_conv -> gelu
        scratch.clear_stage_a_cache();
        record_nextgen_conv_forward(
            ctx,
            rec,
            scratch,
            &self.conv_scratch,
            &self.conv1,
            self.conv1_bias.as_ref().map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.mel_buf),
            BufferBinding::whole(&self.b_c1),
            &self.conv1_geom,
            dt,
            dt,
        )?;
        record_elem_gelu(
            ctx,
            rec,
            BufferBinding::whole(&self.b_c1),
            BufferBinding::whole(&self.b_c1),
            ad * in_frames,
            true,
            bb_dt,
        )?;

        scratch.clear_stage_a_cache();
        record_nextgen_conv_forward(
            ctx,
            rec,
            scratch,
            &self.conv_scratch,
            &self.conv2,
            self.conv2_bias.as_ref().map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.b_c1),
            BufferBinding::whole(&self.b_c2),
            &self.conv2_geom,
            dt,
            dt,
        )?;
        record_elem_gelu(
            ctx,
            rec,
            BufferBinding::whole(&self.b_c2),
            BufferBinding::whole(&self.b_c2),
            ad * mid_frames,
            true,
            bb_dt,
        )?;

        scratch.clear_stage_a_cache();
        record_nextgen_conv_forward(
            ctx,
            rec,
            scratch,
            &self.conv_scratch,
            &self.grouped_conv,
            self.grouped_conv_bias
                .as_ref()
                .map(|b| BufferBinding::whole(&b.weight_buf1)),
            BufferBinding::whole(&self.b_c2),
            BufferBinding::whole(&self.b_cg),
            &self.grouped_geom,
            dt,
            dt,
        )?;
        record_elem_gelu(
            ctx,
            rec,
            BufferBinding::whole(&self.b_cg),
            BufferBinding::whole(&self.b_cg),
            ad * mid_frames,
            true,
            bb_dt,
        )?;

        // Stage 2: depthwise_conv1d -> transpose [ad, seq_len] -> [seq_len, ad] -> + embed_positions
        record_elem_depthwise_conv1d_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_cg),
            BufferBinding::whole(&self.depthwise_w.weight_buf1),
            None,
            BufferBinding::whole(&self.b_dw),
            ad,
            mid_frames,
            self.depthwise_k,
            seq_len,
            1,
            0,
            bb_dt,
            self.depthwise_dt,
            bb_dt,
            bb_dt,
        )?;
        record_matrix_transpose(
            ctx,
            rec,
            is_b32,
            BufferBinding::whole(&self.b_dw),
            BufferBinding::whole(&self.b_seq),
            ad,
            seq_len,
        )?;
        record_elem_add2_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.embed_positions.weight_buf1),
            BufferBinding::whole(&self.b_seq),
            seq_len * ad,
            bb_dt,
            self.embed_pos_dt,
            bb_dt,
        )?;

        // Stage 3: Audio encoder self-attention + MLP + final norm
        record_rmsnorm_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.enc_norm1.weight_buf1),
            BufferBinding::whole(&self.b_anorm),
            seq_len,
            ad,
            AUDIO_EPS_BITS,
            0,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_q,
            BufferBinding::whole(&self.b_anorm),
            None,
            BufferBinding::whole(&self.b_aq),
            seq_len,
            false,
            dt,
            dt,
        )?;
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_k,
            BufferBinding::whole(&self.b_anorm),
            None,
            BufferBinding::whole(&self.b_ak),
            seq_len,
            false,
            dt,
            dt,
        )?;
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_v,
            BufferBinding::whole(&self.b_anorm),
            None,
            BufferBinding::whole(&self.b_av),
            seq_len,
            false,
            dt,
            dt,
        )?;
        rec.compute_barrier();

        record_attn_bidirectional_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_aq),
            BufferBinding::whole(&self.b_ak),
            BufferBinding::whole(&self.b_av),
            BufferBinding::whole(&self.zero_seq_pos_buf),
            BufferBinding::whole(&self.b_aattn),
            seq_len,
            ah,
            ahd,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_out,
            BufferBinding::whole(&self.b_aattn),
            None,
            BufferBinding::whole(&self.b_aproj),
            seq_len,
            false,
            dt,
            dt,
        )?;
        rec.compute_barrier();
        record_elem_residual_add(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.b_aproj),
            None,
            BufferBinding::whole(&self.b_seq),
            seq_len * ad,
            bb_dt,
        )?;

        record_rmsnorm_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.enc_norm2.weight_buf1),
            BufferBinding::whole(&self.b_anorm),
            seq_len,
            ad,
            AUDIO_EPS_BITS,
            0,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_fc1,
            BufferBinding::whole(&self.b_anorm),
            None,
            BufferBinding::whole(&self.b_afc1),
            seq_len,
            false,
            dt,
            dt,
        )?;
        rec.compute_barrier();
        record_elem_gelu(
            ctx,
            rec,
            BufferBinding::whole(&self.b_afc1),
            BufferBinding::whole(&self.b_afc1),
            seq_len * ai,
            true,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.enc_fc2,
            BufferBinding::whole(&self.b_afc1),
            None,
            BufferBinding::whole(&self.b_aproj),
            seq_len,
            false,
            dt,
            dt,
        )?;
        rec.compute_barrier();
        record_elem_residual_add(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.b_aproj),
            None,
            BufferBinding::whole(&self.b_seq),
            seq_len * ad,
            bb_dt,
        )?;

        record_rmsnorm_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.enc_final_norm.weight_buf1),
            BufferBinding::whole(&self.b_seq),
            seq_len,
            ad,
            AUDIO_EPS_BITS,
            0,
            bb_dt,
        )?;

        // Stage 4: mean_pool_seq -> audio_projector -> broadcast scale_add (* 0.125) into hidden_buf
        record_elem_mean_pool_seq_typed(
            ctx,
            rec,
            BufferBinding::whole(&self.b_seq),
            BufferBinding::whole(&self.b_amean),
            ad,
            seq_len,
            ad,
            bb_dt,
            bb_dt,
        )?;
        scratch.clear_stage_a_cache();
        record_linear_with_dtype(
            ctx,
            rec,
            scratch,
            &self.audio_projector,
            BufferBinding::whole(&self.b_amean),
            None,
            BufferBinding::whole(&self.b_asum),
            1,
            false,
            dt,
            dt,
        )?;
        rec.compute_barrier();
        record_elem_scale_add_typed(
            ctx,
            rec,
            hidden_buf,
            BufferBinding::whole(&self.b_asum),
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
    fn test_audio_variable_frames_and_conv2_formula() {
        assert_eq!(conv2_out_frames(70), 35);
        assert_eq!(conv2_out_frames(71), 36);
        assert_eq!(conv2_out_frames(1), 1);
        assert_eq!(conv2_out_frames(0), 0);

        let cfg = AudioFrontendConfig::from_json(&serde_json::json!({
            "model_type": "universal_audio",
            "num_mel_bins": 40,
            "audio_input_frames": 96,
        }));
        assert_eq!(cfg.frame_dims(), (96, 48));
    }

    #[test]
    fn test_audio_mel_validation_fit_and_encode() {
        let cfg = AudioFrontendConfig::from_json(&serde_json::json!({
            "model_type": "universal_audio",
            "num_mel_bins": 4,
            "audio_input_frames": 6,
        }));
        let wrong_bins = AudioMelInput {
            num_mel_bins: 5,
            num_frames: 6,
            mel_values: vec![0.0; 30],
        };
        assert!(AudioFrontend::encode_mel_input(&cfg, NextGenDtype::Bf16, &wrong_bins).is_err());

        // Variable frame count (3 -> 6) uses exact integer nearest-neighbor time mapping.
        let short_mel = AudioMelInput {
            num_mel_bins: 4,
            num_frames: 3,
            mel_values: (0..12).map(|i| i as f32 * 0.25).collect(),
        };
        let encoded = AudioFrontend::encode_mel_input(&cfg, NextGenDtype::Bf16, &short_mel).unwrap();
        assert_eq!(encoded.len(), 4 * 6 * 2);
        let fitted = fit_mel_to_frames(&short_mel, 6);
        assert_eq!(&fitted[0..6], &[0.0, 0.0, 0.25, 0.25, 0.5, 0.5]);

        // Exact frame count passes through unchanged.
        let exact_mel = AudioMelInput {
            num_mel_bins: 4,
            num_frames: 6,
            mel_values: (0..24).map(|i| i as f32 * 0.125).collect(),
        };
        assert_eq!(fit_mel_to_frames(&exact_mel, 6), exact_mel.mel_values);
        let encoded_f16 = AudioFrontend::encode_mel_input(&cfg, NextGenDtype::Fp16, &exact_mel).unwrap();
        assert_eq!(encoded_f16.len(), 4 * 6 * 2);
    }
}
