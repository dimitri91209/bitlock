// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Qwen4 paged `NVFP4` QSA KV-cache + Gated DeltaNet recurrent state layouts and load-time
//! YaRN/decay packing (`engine/src/next_gen_runtime/kv_cache/qwen4_qsa_kv.rs`).
//!
//! Used by: `crate::next_gen_runtime::{kv_cache, attention::qwen4_qsa_gdn, qwen4_layer_dispatch}`.
//! Calls: `crate::backends::vulkan::allocator::VulkanDeviceBuffer`,
//!        `crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_kv_cache::{
    DynamicKvSlabTable, StaticRopeScalingMode, StaticYarnRopeConfig,
};

/// Persistent GPU recurrent + double-buffered conv state for one GDN layer (`3.12 MiB`/layer).
pub struct Qwen4GdnLayerState {
    pub state_s: VulkanDeviceBuffer,
    pub conv_buf: [VulkanDeviceBuffer; 2],
    pub conv_parity: usize,
}

/// Per-QSA-layer `NVFP4` SoA KV cache (`148 B/head`) + `RAW_K` tail + `BK_BF16` block keys.
pub struct Qwen4QsaKvState {
    pub slab_table: DynamicKvSlabTable,
    pub k_codes: VulkanDeviceBuffer,
    pub k_sb: VulkanDeviceBuffer,
    pub k_s2: VulkanDeviceBuffer,
    pub v_codes: VulkanDeviceBuffer,
    pub v_sb: VulkanDeviceBuffer,
    pub v_s2: VulkanDeviceBuffer,
    pub raw_k_cache: VulkanDeviceBuffer,
    pub bk_vram: VulkanDeviceBuffer,
    pub vram_slots: u32,
    pub vram_blocks: u32,
}

/// Static startup YaRN / standard RoPE `(cos, sin)` table (`[max_seq_len, 32]` pairs).
/// Hardware float transcendentals (`powf`, `cos`, `sin`, `ln`) run strictly once at session load
/// time (never per token; matches `StaticYarnRopeConfig` and `qsa_prep_and_kv_write_nvfp4.comp`).
pub fn build_static_yarn_cos_sin_table(
    cfg: &StaticYarnRopeConfig,
    max_seq_len: u32,
) -> Vec<(f32, f32)> {
    let half = (cfg.rotary_dim / 2) as usize;
    let theta = f32::from_bits(cfg.theta_bits);
    let factor = f32::from_bits(cfg.factor_bits);
    let mscale = f32::from_bits(cfg.mscale_bits);
    let is_yarn = cfg.mode == StaticRopeScalingMode::Yarn;
    let low = cfg.corr_low as f32;
    let high = cfg.corr_high as f32;

    let mut inv_freq = Vec::with_capacity(half);
    for pair in 0..half {
        let base_inv = theta.powf(-((pair * 2) as f32) / (cfg.rotary_dim as f32));
        let eff_inv = if is_yarn {
            let p = pair as f32;
            let ramp = if high > low {
                ((p - low) / (high - low)).clamp(0.0, 1.0)
            } else {
                1.0
            };
            let inv_extrap = base_inv;
            let inv_interp = base_inv / factor;
            inv_interp * (1.0 - ramp) + inv_extrap * ramp
        } else {
            base_inv
        };
        inv_freq.push(eff_inv);
    }

    let mut table = Vec::with_capacity(max_seq_len as usize * half);
    for pos in 0..max_seq_len {
        let pos_f = pos as f32;
        for &freq in &inv_freq {
            let angle = pos_f * freq;
            table.push((angle.cos() * mscale, angle.sin() * mscale));
        }
    }
    table
}

/// Pack `[A_log(48) | dt_bias(48) | norm_w(128)]` `BF16` bytes (`448 B`) once at load time.
pub fn pack_gdn_decay_params(
    a_log_bytes: &[u8],
    dt_bias_bytes: &[u8],
    norm_w_bytes: &[u8],
) -> Result<Vec<u8>, String> {
    if a_log_bytes.len() != 96 || dt_bias_bytes.len() != 96 || norm_w_bytes.len() != 256 {
        return Err(format!(
            "unexpected GDN decay sizes: A_log={} dt_bias={} norm_w={}",
            a_log_bytes.len(),
            dt_bias_bytes.len(),
            norm_w_bytes.len()
        ));
    }
    let mut out = Vec::with_capacity(448);
    out.extend_from_slice(a_log_bytes);
    out.extend_from_slice(dt_bias_bytes);
    out.extend_from_slice(norm_w_bytes);
    Ok(out)
}
