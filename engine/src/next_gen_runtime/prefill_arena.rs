// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Lazily-allocated `--max-memory`-bounded parity-pooled scratch arena for `N_prompt >= 16`
//! chunked prefill (`engine/src/next_gen_runtime/prefill_arena.rs`).
//!
//! Decouples chunked prefill (`T_chunk in {64, 128, 256, 512, 1024, 2048}`) from
//! `decode_max_batch_n <= 32` and `ExactFunnelScratch`, using strictly `2` parity-pooled
//! activation slabs (`slab_a`, `slab_b`), `1` residual stream (`hidden_buf`), `1` shared
//! collapsed Stage-A buffer + metadata buffer (`PF_XDEEP_STRIDE_U32 = 64u`), `1` unified
//! `partials_or_moe_slab` (`16 B/elem` for `BF16`/`FP16`/`FP8`/`INT8` or `32 B/elem` `2 x uvec4`
//! `StickySuperAccI128` for `FP32`, aliased with `moe_align_tiles`), `1` indirect dispatch buffer
//! (`moe_indirect_cmd_buf`), and `1` pre-allocated token ID upload buffer (`prefill_tok_dev`,
//! `0` per-call allocations).
//!
//! All VRAM budget calculations use exact integer arithmetic (`0` floats, `Core Rule 14`).
//!
//! Used by: `crate::next_gen_runtime::{transformer_runner, dispatch_matrix, model_families}` and
//!          Wave 2 dtype prefill dispatchers (`Appendix B.3` / `Appendix B.4`).
//! Calls: `crate::backends::vulkan::{allocator, loader}`,
//!        `crate::next_gen_runtime::{abi, model_families::config_and_weights, vulkan_context}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::backends::vulkan::loader::VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT;
use crate::next_gen_runtime::abi::{NextGenDtype, NEXTGEN_TENSOR_ALIGN_BYTES};
use crate::next_gen_runtime::model_families::config_and_weights::NextGenModelConfig;
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;

/// Compact `x_deep` sparse-entry stride (`64 u32` = `1` count + `63` entries per `(superblock, tok)`).
pub const PREFILL_XDEEP_STRIDE_U32: u64 = 64;

/// Candidate chunk sizes in descending preference order (`T_chunk in {64..2048}`).
const PREFILL_CHUNK_CANDIDATES: [u32; 6] = [2048, 1024, 512, 256, 128, 64];

/// Lazily-allocated `--max-memory`-bounded parity-pooled scratch arena for `N_prompt >= 16` chunked
/// prefill (`T_chunk in {64, 128, 256, 512, 1024, 2048}`). Never alters `decode_max_batch_n <= 32`
/// or `ExactFunnelScratch` (`Appendix B.3`).
pub struct PrefillScratchArena {
    pub chunk_tokens: u32,
    pub hidden_buf: VulkanDeviceBuffer,
    pub slab_a: VulkanDeviceBuffer,
    pub slab_b: VulkanDeviceBuffer,
    pub stage_a_prefill_buf: VulkanDeviceBuffer,
    pub stage_a_meta_buf: VulkanDeviceBuffer,
    pub partials_or_moe_slab: VulkanDeviceBuffer,
    pub moe_indirect_cmd_buf: VulkanDeviceBuffer,
    pub prefill_tok_dev: VulkanDeviceBuffer,
}

/// Exact-integer per-token layout geometry for [`PrefillScratchArena`].
struct PrefillBufferBytes {
    hidden_bytes: usize,
    slab_bytes: usize,
    stage_a_prefill_bytes: usize,
    stage_a_meta_bytes: usize,
    partials_or_moe_bytes: usize,
    tok_bytes: usize,
}

fn compute_prefill_buffer_bytes(cfg: &NextGenModelConfig, chunk_tokens: u32) -> PrefillBufferBytes {
    let t = (chunk_tokens.max(1)) as u64;
    let act_elem_bytes: u64 = if cfg.act_dtype == NextGenDtype::Fp32 {
        4
    } else {
        2
    };
    let hidden = cfg.hidden_size.max(1) as u64;
    let q_dim = (cfg.num_attention_heads as u64).saturating_mul(cfg.head_dim as u64);
    let kv_dim = (cfg.num_key_value_heads as u64).saturating_mul(cfg.head_dim as u64);
    let qkv_dim = q_dim.saturating_add(kv_dim.saturating_mul(2));
    let eff_inter = (cfg.intermediate_size as u64).max(cfg.shared_expert_intermediate_size as u64);
    let moe_inter_wide = if cfg.num_experts > 1 {
        (cfg.num_experts_per_tok.max(1) as u64).saturating_mul(cfg.intermediate_size as u64)
    } else {
        0
    };
    let max_w = hidden.max(qkv_dim).max(eff_inter).max(moe_inter_wide);
    let max_k = hidden.max(eff_inter).max(q_dim);
    let max_m = hidden.max(qkv_dim).max(eff_inter);

    let hidden_bytes = t
        .saturating_mul(hidden)
        .saturating_mul(act_elem_bytes)
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);
    let slab_bytes = t
        .saturating_mul(max_w)
        .saturating_mul(act_elem_bytes)
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);

    // 1x shared collapsed Stage-A buffer:
    // - Up to 4 `int8` planes (`[A2, A1, A0, A_m]` = 64 B/blk64/plane -> 256 B/blk64) for BF16/FP16/INT8/FP8/GPTQ/NVFP4,
    //   or 5 balanced base-128 planes (320 B/blk64) for FP32 L=5 Karatsuba.
    // - Compact `x_deep` sparse list at `PREFILL_XDEEP_STRIDE_U32 = 64 u32` (256 B) per `(superblock, tok)`
    //   with worst-case `G = 2` (`num_blk64.div_ceil(2)` superblocks).
    let num_blk64 = max_k.div_ceil(64).max(1);
    let plane_bytes_per_blk64: u64 = if cfg.act_dtype == NextGenDtype::Fp32 {
        5 * 64
    } else {
        4 * 64
    };
    let num_sbs_g2 = num_blk64.div_ceil(2).max(1);
    let xdeep_bytes_per_tok = num_sbs_g2.saturating_mul(PREFILL_XDEEP_STRIDE_U32 * 4);
    let stage_a_prefill_bytes = t
        .saturating_mul(
            num_blk64
                .saturating_mul(plane_bytes_per_blk64)
                .saturating_add(xdeep_bytes_per_tok),
        )
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);

    // Metadata per `(blk64, tok)`: 8 u32 (32 B) covers superblock anchor_exp, flags, and x_deep counts
    // across `G in {1, 2, 8, 16}` and `FP32` Karatsuba.
    let stage_a_meta_bytes = t
        .saturating_mul(num_blk64)
        .saturating_mul(32)
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);

    // Unified `partials_or_moe_slab`:
    // - `32 B/elem` (`2 x uvec4` `StickySuperAccI128`) for `FP32`, `16 B/elem` (`StickyAccI64`/`Fixed128`) otherwise.
    // - Aliased with `moe_align_tiles` tables (`padded_slots <= T*top_k + E*(B-1)` for `B <= 128`).
    let part_elem_bytes: u64 = if cfg.act_dtype == NextGenDtype::Fp32 {
        32
    } else {
        16
    };
    let partials_bytes = t
        .saturating_mul(max_m)
        .saturating_mul(part_elem_bytes);
    let moe_align_bytes = if cfg.num_experts > 1 {
        let top_k = cfg.num_experts_per_tok.max(1) as u64;
        let experts = cfg.num_experts as u64;
        let max_padded_slots = t
            .saturating_mul(top_k)
            .saturating_add(experts.saturating_mul(127));
        let max_tiles = max_padded_slots.div_ceil(16);
        max_padded_slots
            .saturating_add(max_tiles.saturating_mul(2))
            .saturating_add(experts)
            .saturating_add(64)
            .saturating_mul(4)
    } else {
        0
    };
    let partials_or_moe_bytes = partials_bytes
        .max(moe_align_bytes)
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);

    let tok_bytes = t
        .saturating_mul(4)
        .max(NEXTGEN_TENSOR_ALIGN_BYTES as u64);

    PrefillBufferBytes {
        hidden_bytes: hidden_bytes as usize,
        slab_bytes: slab_bytes as usize,
        stage_a_prefill_bytes: stage_a_prefill_bytes as usize,
        stage_a_meta_bytes: stage_a_meta_bytes as usize,
        partials_or_moe_bytes: partials_or_moe_bytes as usize,
        tok_bytes: tok_bytes as usize,
    }
}

impl PrefillScratchArena {
    /// Exact-integer estimate of total arena bytes required per prompt token for `cfg`.
    ///
    /// Used by: `NextGenTransformerRunner::ensure_prefill_arena` before calling [`Self::choose_chunk_tokens`].
    /// Calls: `compute_prefill_buffer_bytes`.
    pub fn estimate_bytes_per_token(cfg: &NextGenModelConfig) -> u64 {
        let sample = compute_prefill_buffer_bytes(cfg, 64);
        let total = (sample.hidden_bytes as u64)
            .saturating_add((sample.slab_bytes as u64).saturating_mul(2))
            .saturating_add(sample.stage_a_prefill_bytes as u64)
            .saturating_add(sample.stage_a_meta_bytes as u64)
            .saturating_add(sample.partials_or_moe_bytes as u64)
            .saturating_add(sample.tok_bytes as u64);
        total.div_ceil(64).max(1)
    }

    /// Exact-integer VRAM-bounded chunk sizing (`<= avail_vram / 2`, `< 400 ms` TDR cap, `Appendix B.3`).
    ///
    /// Picks the largest candidate `T_chunk in [2048, 1024, 512, 256, 128, 64]` not exceeding
    /// `max_window` whose total footprint `T_chunk * bytes_per_token` fits within
    /// `avail_vram_bytes / 2`. Never uses floating-point arithmetic (`Core Rule 14`).
    pub fn choose_chunk_tokens(avail_vram_bytes: u64, bytes_per_token: u64, max_window: u32) -> u32 {
        let window_cap = max_window.max(1);
        let half_vram = avail_vram_bytes / 2;
        let per_tok = bytes_per_token.max(1);
        for &cand in &PREFILL_CHUNK_CANDIDATES {
            if cand > window_cap {
                continue;
            }
            if (cand as u64).saturating_mul(per_tok) <= half_vram {
                return cand;
            }
        }
        window_cap.min(64)
    }

    /// Allocate all parity-pooled prefill scratch slabs for `chunk_tokens` (`Appendix B.3`).
    pub fn allocate(
        ctx: &NextGenVulkanContext,
        cfg: &NextGenModelConfig,
        chunk_tokens: u32,
    ) -> Result<Self, String> {
        let eff_chunk = chunk_tokens.max(1);
        let sizes = compute_prefill_buffer_bytes(cfg, eff_chunk);
        let hidden_buf = ctx.allocator.alloc_device_buffer(sizes.hidden_bytes)?;
        let slab_a = ctx.allocator.alloc_device_buffer(sizes.slab_bytes)?;
        let slab_b = ctx.allocator.alloc_device_buffer(sizes.slab_bytes)?;
        let stage_a_prefill_buf = ctx
            .allocator
            .alloc_device_buffer(sizes.stage_a_prefill_bytes)?;
        let stage_a_meta_buf = ctx.allocator.alloc_device_buffer(sizes.stage_a_meta_bytes)?;
        let partials_or_moe_slab = ctx
            .allocator
            .alloc_device_buffer(sizes.partials_or_moe_bytes)?;
        let moe_indirect_cmd_buf = ctx.allocator.alloc_device_buffer_with_usage(
            NEXTGEN_TENSOR_ALIGN_BYTES,
            VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT,
        )?;
        let prefill_tok_dev = ctx.alloc_device_or_uma_buffer(sizes.tok_bytes)?;

        Ok(Self {
            chunk_tokens: eff_chunk,
            hidden_buf,
            slab_a,
            slab_b,
            stage_a_prefill_buf,
            stage_a_meta_buf,
            partials_or_moe_slab,
            moe_indirect_cmd_buf,
            prefill_tok_dev,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_choose_chunk_tokens_exact_integer_bounds() {
        // 16 GiB free -> half = 8 GiB, 300 KiB/tok -> 2048 * 300 KiB = 600 MiB <= 8 GiB.
        let bpt = 300 * 1024;
        assert_eq!(
            PrefillScratchArena::choose_chunk_tokens(16 * 1024 * 1024 * 1024, bpt, 2048),
            2048
        );
        // Window cap 1024 limits selection even when VRAM is plentiful.
        assert_eq!(
            PrefillScratchArena::choose_chunk_tokens(16 * 1024 * 1024 * 1024, bpt, 1024),
            1024
        );
        // Tight VRAM: 400 MiB free -> half = 200 MiB -> 512 * 300 KiB = 150 MiB fits, 1024 does not.
        assert_eq!(
            PrefillScratchArena::choose_chunk_tokens(400 * 1024 * 1024, bpt, 2048),
            512
        );
        // Very tight VRAM falls back to 64 (or max_window if < 64).
        assert_eq!(
            PrefillScratchArena::choose_chunk_tokens(16 * 1024 * 1024, bpt, 2048),
            64
        );
        assert_eq!(
            PrefillScratchArena::choose_chunk_tokens(16 * 1024 * 1024, bpt, 32),
            32
        );
    }
}
