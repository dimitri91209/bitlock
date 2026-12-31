// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Per-layer VRAM hot-slot pool allocation, host-RAM cold complement decoding, and
//! `Qwen4HybridMoeState::load`
//! (`engine/src/next_gen_runtime/qwen4_hybrid_moe/vram_and_ram_loader.rs`).
//!
//! Used by: `crate::next_gen_runtime::qwen4_hybrid_moe` (`Qwen4HybridMoeState` impl) and sibling modules.
//! Calls: `crate::common::{host_resources, positioned_io}`, `crate::next_gen_codec::nvfp4_e2m1_delta4_scales`,
//! `crate::next_gen_runtime::{abi, nvfp4_e2m1_delta4_scales, nvfp4_hybrid_cpu_gpu, vulkan_context}`.

use super::staging_and_swap_worker::{
    run_swap_io_worker, LockFreeJobScratch, SwapWorkerJob, SwapWorkerResult, MAX_QUEUED_SWAP_JOBS,
};
use super::{
    Qwen4HybridMoeState, Qwen4HybridMoeSummary, Qwen4LayerRamBacking, Qwen4LayerVramPool,
    Qwen4MoeStepStats, CPU_DOWN_TILE_COUNT, CPU_GU_TILE_COUNT,
    DEFAULT_MAX_SWAPS_PER_LAYER_PER_STEP, DEFAULT_VRAM_RESERVE_BYTES, EXPERT_SCALES_TAIL_BYTES,
    MAX_HOST_RAM_COMPLEMENT_BYTES, QWEN4_SPEC_MAX_N, SWAP_STAGING_MAX_PER_LAYER,
};
use crate::common::host_resources::{
    detect_available_ram_bytes, detect_target_cpu_threads, detect_target_ram_budget_bytes,
};
use crate::common::positioned_io::read_exact_at;
use crate::next_gen_codec::binary_format::{ceil_div, TILE_COLS, TILE_ROWS};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    unpack_delta4_scales_24, unpack_three_u32_to_four_rows24, Nvfp4Moe3dSubheader,
    NVFP4_BUF1_HEADER_WORDS, NVFP4_BUF2_HEADER_WORDS, NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE,
    NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS, NVFP4_MOE_SUBHEADER_WORDS,
};
use crate::next_gen_runtime::abi::{
    Buffer1Header, Buffer2Header, FormatId, NEXTGEN_TENSOR_ALIGN_BYTES,
};
use crate::next_gen_runtime::buffer_arena::LoadedNextGenWeight;
use crate::next_gen_runtime::nvfp4_e2m1_delta4_scales::register_nvfp4_moe_subheader;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::bounce_ring::{BounceRing, BOUNCE_RING_SLOTS};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::cache_complement::CacheComplementPlan;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::cpu_thread_pool::Nvfp4CpuThreadPool;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::disk_expert_source::HostComplementArena;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_batch::DmaBatchStats;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::dma_regime_planner::HybridMoeCostParams;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::doorbell::LayerDoorbell;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::exchange_rotation::ExchangeRotationPool;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_cache::{
    EvictionPolicy, ExpertCache, ExpertSlotLayout, NoPeerOwnership,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_layout::Nvfp4ExpertArenaLayout;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::expert_profile::{
    read_expert_profile, update_integer_heat,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::foresight_swap::{
    ForesightConfig, ForesightSwapState,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::host_memory_guard::{
    clamp_resident_budget, parse_meminfo_bytes, pin_depends_on_reclaim, pin_step_fits,
    HostMemoryProbe, HostMemorySnapshot, StaticHostMemoryProbe, RESIDENT_CLAMP_MARGIN_BYTES,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::memory_planner::{
    format_bytes_decimal_mb, kv_bytes_per_token_nvfp4_soa, make_memory_plan,
    nvfp4_soa_total_kv_and_indexer_bytes, ModelMemoryCosts, ModelMemoryGeometry,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_kernels::{
    ExpertGlobalScales, Nvfp4ExpertSlices,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::runner_integration::ExpertWarmthTracker;
use crate::next_gen_runtime::qwen4_layer_dispatch::{
    Qwen4ExpertSlabFileLoc, Qwen4LayerExpertLocs,
};
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use bytemuck::{cast_slice, pod_read_unaligned};
use rayon::prelude::*;
use std::fs::File;
use std::path::PathBuf;
use std::sync::{mpsc, Arc};
use std::thread;
use std::time::Instant;

/// Read live `(total_bytes, used_bytes)` VRAM via Linux sysfs (`0` fallback on other OSes).
fn detect_vram_total_and_used_bytes() -> (u64, u64) {
    #[cfg(target_os = "linux")]
    {
        if let Ok(entries) = std::fs::read_dir("/sys/class/drm") {
            for entry in entries.flatten() {
                let dev = entry.path().join("device");
                let total_p = dev.join("mem_info_vram_total");
                let used_p = dev.join("mem_info_vram_used");
                if let (Ok(t_str), Ok(u_str)) = (
                    std::fs::read_to_string(&total_p),
                    std::fs::read_to_string(&used_p),
                ) {
                    if let (Ok(t), Ok(u)) =
                        (t_str.trim().parse::<u64>(), u_str.trim().parse::<u64>())
                    {
                        if t > 0 {
                            return (t, u);
                        }
                    }
                }
            }
        }
    }
    (0, 0)
}

/// Read exact `u32` words from `file` at `byte_offset` via OS-agnostic `positioned_io`.
pub(super) fn read_u32_vec_at(file: &File, byte_offset: u64, byte_len: u64) -> Result<Vec<u32>, String> {
    if !byte_len.is_multiple_of(4) {
        return Err(format!("slab byte_len {byte_len} is not 4-byte aligned"));
    }
    let word_count = (byte_len / 4) as usize;
    let mut raw = vec![0u8; byte_len as usize];
    read_exact_at(file, byte_offset, &mut raw)
        .map_err(|e| format!("read_exact_at(off={byte_offset}, len={byte_len}) failed: {e}"))?;
    let mut words = Vec::with_capacity(word_count);
    for chunk in raw.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

/// Returns `true` if any tile of `expert_idx` has a wide-scale exception in `loc.wide_bmp`.
pub(super) fn expert_has_wide_exception(loc: &Qwen4ExpertSlabFileLoc, expert_idx: usize) -> bool {
    if loc.wide_bmp.is_empty() {
        return false;
    }
    let tiles_per_expert = loc.subhdr.tiles_per_expert as usize;
    let start = expert_idx * tiles_per_expert;
    for t in start..start + tiles_per_expert {
        if ((loc.wide_bmp[t >> 5] >> (t & 31)) & 1) != 0 {
            return true;
        }
    }
    false
}

/// Build a `[num_slots, M, K]` wide-scale-free `FormatId 9` VRAM slot pool header + buffers.
fn build_projection_vram_pool(
    ctx: &NextGenVulkanContext,
    loc: &Qwen4ExpertSlabFileLoc,
    b1_src_words: &[u32],
    b2_src_words: &[u32],
    seed_experts: &[usize],
    num_slots: usize,
    logical_name: String,
) -> Result<(LoadedNextGenWeight, u64, usize, usize, u64), String> {
    let tiles_per_exp = loc.subhdr.tiles_per_expert as usize;
    let b1_stride = loc.h1.tile_stride_u32 as usize;
    let b2_stride = loc.h2.tile_stride_u32 as usize;
    let b1_exp_words = tiles_per_exp * b1_stride;
    let b2_exp_words = tiles_per_exp * b2_stride;
    let b1_data_off = NVFP4_BUF1_HEADER_WORDS + NVFP4_MOE_SUBHEADER_WORDS; // 20
    let eff_word_off = b1_data_off + num_slots * b1_exp_words;
    let raw_word_off = eff_word_off + num_slots;
    let total_b1_words = raw_word_off + num_slots;
    let b2_data_off = NVFP4_BUF2_HEADER_WORDS; // 6
    let total_b2_words = b2_data_off + num_slots * b2_exp_words;

    let mut pool_h1 = loc.h1;
    pool_h1.flags &= !NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS;
    pool_h1.tiles_data_word_off = b1_data_off as u32;
    pool_h1.wide_scale_bitmap_word_off = 0;
    pool_h1.wide_scale_table_word_off = 0;
    pool_h1.wide_scale_exception_count = 0;
    pool_h1.total_buf1_words = total_b1_words as u32;

    let pool_subhdr = Nvfp4Moe3dSubheader {
        num_experts: num_slots as u32,
        tiles_per_expert: tiles_per_exp as u32,
        expert_effective_global_scale_word_off: eff_word_off as u32,
        expert_raw_global_scale_word_off: raw_word_off as u32,
    };
    let mut pool_h2 = loc.h2;
    pool_h2.tiles_data_word_off = b2_data_off as u32;

    let mut b1_pool = vec![0u32; total_b1_words];
    let mut b2_pool = vec![0u32; total_b2_words];
    b1_pool[..NVFP4_BUF1_HEADER_WORDS].copy_from_slice(&pool_h1.to_words());
    b1_pool[NVFP4_BUF1_HEADER_WORDS..b1_data_off].copy_from_slice(&pool_subhdr.to_words());
    b2_pool[..NVFP4_BUF2_HEADER_WORDS].copy_from_slice(&pool_h2.to_words());

    let src_b1_base = loc.h1.tiles_data_word_off as usize;
    let src_b2_base = loc.h2.tiles_data_word_off as usize;
    let src_eff_base = loc.subhdr.expert_effective_global_scale_word_off as usize;
    let src_raw_base = loc.subhdr.expert_raw_global_scale_word_off as usize;

    for (slot_idx, &eid) in seed_experts.iter().enumerate() {
        let sb1 = src_b1_base + eid * b1_exp_words;
        let db1 = b1_data_off + slot_idx * b1_exp_words;
        b1_pool[db1..db1 + b1_exp_words].copy_from_slice(&b1_src_words[sb1..sb1 + b1_exp_words]);
        if (loc.h1.flags & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE) != 0 {
            b1_pool[eff_word_off + slot_idx] = b1_src_words[src_eff_base + eid];
            b1_pool[raw_word_off + slot_idx] = b1_src_words[src_raw_base + eid];
        } else {
            b1_pool[eff_word_off + slot_idx] = 1.0f32.to_bits();
            b1_pool[raw_word_off + slot_idx] = 1.0f32.to_bits();
        }
        let sb2 = src_b2_base + eid * b2_exp_words;
        let db2 = b2_data_off + slot_idx * b2_exp_words;
        b2_pool[db2..db2 + b2_exp_words].copy_from_slice(&b2_src_words[sb2..sb2 + b2_exp_words]);
    }

    let b1_bytes: &[u8] = cast_slice(&b1_pool);
    let b2_bytes: &[u8] = cast_slice(&b2_pool);
    let h1_abi: Buffer1Header = pod_read_unaligned(&b1_bytes[..64]);
    let h2_abi: Buffer2Header = pod_read_unaligned(&b2_bytes[..24]);
    let vram_bytes = (b1_bytes.len() as u64).saturating_add(b2_bytes.len() as u64);

    let buf1 = Arc::new(ctx.alloc_and_upload_device(b1_bytes)?);
    let buf2 = Arc::new(ctx.alloc_and_upload_device(b2_bytes)?);
    register_nvfp4_moe_subheader(buf1.raw_buffer(), pool_subhdr);

    let weight = LoadedNextGenWeight {
        logical_name,
        format_id: FormatId::Nvfp4E2M1Delta4Scales,
        orig_dtype: "F8_E4M3".to_string(),
        orig_shape: vec![num_slots, loc.h1.m_rows as usize, loc.h1.k_cols as usize],
        buf1_header: Some(h1_abi),
        buf2_header: Some(h2_abi),
        weight_buf1: buf1,
        weight_buf2: Some(buf2),
        column_shift_buf: None,
        paired_perm_group: None,
    };
    Ok((
        weight,
        (eff_word_off * 4) as u64,
        b1_exp_words * 4,
        b2_exp_words * 4,
        vram_bytes,
    ))
}

/// Decode one expert `[M, K]` from full in-memory `FormatId 9` slab `u32` slices.
fn decode_expert_from_full_slab_words(
    loc: &Qwen4ExpertSlabFileLoc,
    b1_words: &[u32],
    b2_words: &[u32],
    expert_idx: usize,
    packed_out: &mut [u8],
    scale_out: &mut [u8],
) -> u32 {
    let h1 = &loc.h1;
    let h2 = &loc.h2;
    let subhdr = &loc.subhdr;
    let m_rows = h1.m_rows as usize;
    let k_cols = h1.k_cols as usize;
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let tiles_per_expert = subhdr.tiles_per_expert as usize;
    let b1_stride = h1.tile_stride_u32 as usize;
    let b2_stride = h2.tile_stride_u32 as usize;
    let global_tile_base = expert_idx * tiles_per_expert;
    let b1_data_base = h1.tiles_data_word_off as usize + global_tile_base * b1_stride;
    let b2_data_base = h2.tiles_data_word_off as usize + global_tile_base * b2_stride;

    let eff_scale_bits = if (h1.flags & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE) != 0 {
        b1_words[subhdr.expert_effective_global_scale_word_off as usize + expert_idx]
    } else {
        1.0f32.to_bits()
    };

    let has_wide = !loc.wide_bmp.is_empty();
    let packed_row_stride = k_cols / 2;
    let scale_row_stride = k_cols / 16;
    packed_out.fill(0);
    scale_out.fill(0);

    for row_tile in 0..num_m_tiles {
        let row_start = row_tile * TILE_ROWS;
        let rows_in_tile = (m_rows - row_start).min(TILE_ROWS);
        for blk64 in 0..num_blk64 {
            let local_tile_idx = row_tile * num_blk64 + blk64;
            let global_tile_idx = global_tile_base + local_tile_idx;
            let b1_base = b1_data_base + local_tile_idx * b1_stride;
            let b2_base = b2_data_base + local_tile_idx * b2_stride;

            let tile_has_wide =
                has_wide && ((loc.wide_bmp[global_tile_idx >> 5] >> (global_tile_idx & 31)) & 1) != 0;

            let mut row_scale24 = [0u32; TILE_ROWS];
            for quad in 0..4usize {
                let src = b1_base + 96 + quad * 3;
                let unpacked = unpack_three_u32_to_four_rows24([
                    b1_words[src],
                    b1_words[src + 1],
                    b1_words[src + 2],
                ]);
                row_scale24[quad * 4] = unpacked[0];
                row_scale24[quad * 4 + 1] = unpacked[1];
                row_scale24[quad * 4 + 2] = unpacked[2];
                row_scale24[quad * 4 + 3] = unpacked[3];
            }

            for row_local in 0..rows_in_tile {
                let row = row_start + row_local;
                let packed_row = &mut packed_out[row * packed_row_stride..];
                let scale_row = &mut scale_out[row * scale_row_stride..];

                for k_half in 0..2usize {
                    let half_row_off = k_half * TILE_ROWS + row_local;
                    let p1b_e0_word = b1_words[b1_base + 64 + half_row_off];
                    let p2_m0_word = b2_words[b2_base + half_row_off];

                    for grp_in_half in 0..2usize {
                        let p1a_off = half_row_off * 2 + grp_in_half;
                        let p1a_word = b1_words[b1_base + p1a_off];
                        let col_grp_base = blk64 * 64 + k_half * 32 + grp_in_half * 16;
                        for elem in 0..16usize {
                            let col = col_grp_base + elem;
                            if col >= k_cols {
                                break;
                            }
                            let bit_in_half = grp_in_half * 16 + elem;
                            let p1a = (p1a_word >> (elem * 2)) & 3;
                            let p1b = (p1b_e0_word >> bit_in_half) & 1;
                            let p2 = (p2_m0_word >> bit_in_half) & 1;
                            let nib = ((p1a << 2) | (p1b << 1) | p2) as u8;
                            packed_row[col >> 1] |= nib << ((col & 1) * 4);
                        }
                    }
                }

                let raw4 = if tile_has_wide {
                    let key = ((global_tile_idx as u32) << 4) | (row_local as u32);
                    loc.wide_tbl
                        .binary_search_by_key(&key, |&(k, _)| k)
                        .ok()
                        .map(|idx| loc.wide_tbl[idx].1)
                        .unwrap_or_else(|| unpack_delta4_scales_24(row_scale24[row_local]))
                } else {
                    unpack_delta4_scales_24(row_scale24[row_local])
                };
                for grp in 0..4usize {
                    let scale_col = blk64 * 4 + grp;
                    if scale_col < scale_row_stride {
                        scale_row[scale_col] = raw4[grp];
                    }
                }
            }
        }
    }
    eff_scale_bits
}

/// Parallel-decode all `512` experts of one layer from already-read slab words into RAM.
#[allow(clippy::too_many_arguments)]
fn decode_layer_into_ram_complement(
    gate_loc: &Qwen4ExpertSlabFileLoc,
    g_b1: &[u32],
    g_b2: &[u32],
    up_loc: &Qwen4ExpertSlabFileLoc,
    u_b1: &[u32],
    u_b2: &[u32],
    down_loc: &Qwen4ExpertSlabFileLoc,
    d_b1: &[u32],
    d_b2: &[u32],
    layout: &Nvfp4ExpertArenaLayout,
    stride_bytes: usize,
) -> Result<HostComplementArena, String> {
    let num_experts = layout.num_experts;
    let total_bytes = num_experts
        .checked_mul(stride_bytes)
        .ok_or_else(|| "RAM complement layer byte size overflow".to_string())?;
    let mut flat = vec![0u8; total_bytes];

    flat.par_chunks_exact_mut(stride_bytes)
        .enumerate()
        .for_each(|(eid, slot)| {
            let (g_part, rest1) = slot.split_at_mut(layout.off_up_weight);
            let (gw_buf, gs_buf) = g_part.split_at_mut(layout.off_gate_scale);
            let (u_part, rest2) = rest1.split_at_mut(layout.off_down_weight - layout.off_up_weight);
            let (uw_buf, us_buf) = u_part.split_at_mut(layout.off_up_scale - layout.off_up_weight);
            let (d_part, tail) = rest2.split_at_mut(layout.expert_stride_bytes - layout.off_down_weight);
            let (dw_buf, ds_buf) = d_part.split_at_mut(layout.off_down_scale - layout.off_down_weight);
            let g_s2 = decode_expert_from_full_slab_words(
                gate_loc,
                g_b1,
                g_b2,
                eid,
                &mut gw_buf[..layout.gate_up_weight_bytes],
                &mut gs_buf[..layout.gate_up_scale_bytes],
            );
            let u_s2 = decode_expert_from_full_slab_words(
                up_loc,
                u_b1,
                u_b2,
                eid,
                &mut uw_buf[..layout.gate_up_weight_bytes],
                &mut us_buf[..layout.gate_up_scale_bytes],
            );
            let d_s2 = decode_expert_from_full_slab_words(
                down_loc,
                d_b1,
                d_b2,
                eid,
                &mut dw_buf[..layout.down_weight_bytes],
                &mut ds_buf[..layout.down_scale_bytes],
            );
            let tail = &mut tail[..EXPERT_SCALES_TAIL_BYTES];
            tail[0..4].copy_from_slice(&g_s2.to_le_bytes());
            tail[4..8].copy_from_slice(&u_s2.to_le_bytes());
            tail[8..12].copy_from_slice(&d_s2.to_le_bytes());
            tail[12..16].copy_from_slice(&0u32.to_le_bytes());
        });

    let plan = CacheComplementPlan::build(1, num_experts, &[stride_bytes as u64], &[], &[])?;
    HostComplementArena::new(plan, Arc::from(flat))
}

/// Borrow an [`Nvfp4ExpertSlices`] view directly out of a pre-decoded [`HostComplementArena`] slot.
#[inline]
pub(super) fn borrow_expert_slices<'a>(
    slot: &'a [u8],
    layout: &Nvfp4ExpertArenaLayout,
) -> Nvfp4ExpertSlices<'a> {
    let tail = &slot[layout.expert_stride_bytes..layout.expert_stride_bytes + EXPERT_SCALES_TAIL_BYTES];
    let gate_s2 = u32::from_le_bytes([tail[0], tail[1], tail[2], tail[3]]);
    let up_s2 = u32::from_le_bytes([tail[4], tail[5], tail[6], tail[7]]);
    let down_s2 = u32::from_le_bytes([tail[8], tail[9], tail[10], tail[11]]);
    Nvfp4ExpertSlices {
        hidden_dim: layout.hidden_dim,
        inter_dim: layout.inter_dim,
        gate_packed_w: &slot[layout.off_gate_weight..layout.off_gate_weight + layout.gate_up_weight_bytes],
        gate_scales_e4m3: &slot[layout.off_gate_scale..layout.off_gate_scale + layout.gate_up_scale_bytes],
        up_packed_w: &slot[layout.off_up_weight..layout.off_up_weight + layout.gate_up_weight_bytes],
        up_scales_e4m3: &slot[layout.off_up_scale..layout.off_up_scale + layout.gate_up_scale_bytes],
        down_packed_w: &slot[layout.off_down_weight..layout.off_down_weight + layout.down_weight_bytes],
        down_scales_e4m3: &slot[layout.off_down_scale..layout.off_down_scale + layout.down_scale_bytes],
        scales: ExpertGlobalScales {
            gate_s2_f32_bits: gate_s2,
            up_s2_f32_bits: up_s2,
            down_s2_f32_bits: down_s2,
        },
    }
}


impl Qwen4HybridMoeState {
    /// Allocate per-layer dynamic VRAM hot-slot pools across **all** layers (`0..47`),
    /// load `HostComplementArena` cold experts into host RAM (bounded by
    /// `detect_target_ram_budget_bytes()`), and start the lock-free `Nvfp4CpuThreadPool`.
    pub fn load(
        ctx: &Arc<NextGenVulkanContext>,
        expert_locs: &[Qwen4LayerExpertLocs],
        hidden_dim: usize,
        inter_dim: usize,
        num_experts: usize,
        top_k: usize,
    ) -> Result<Self, String> {
        let t_load = Instant::now();
        let num_layers = expert_locs.len();
        let layout = Nvfp4ExpertArenaLayout::new(hidden_dim, inter_dim, num_experts, 16, 1)
            .map_err(|e| format!("Nvfp4ExpertArenaLayout: {e}"))?;
        let stride_bytes = layout.expert_stride_bytes + EXPERT_SCALES_TAIL_BYTES;
        let ram_layer_bytes = (num_experts as u64).saturating_mul(stride_bytes as u64);

        // Compute dynamic uniform `slots_per_layer` across ALL layers from free VRAM,
        // validated against `memory_planner` pure-integer residency budgets.
        let est_expert_vram_bytes: u64 = 2_688_012; // ~2.56 MiB/expert (gate+up+down FormatId 9)
        let (vram_total, vram_used) = detect_vram_total_and_used_bytes();
        let avail_vram = vram_total
            .saturating_sub(vram_used)
            .saturating_sub(DEFAULT_VRAM_RESERVE_BYTES);
        let mem_geom = ModelMemoryGeometry::reference_qwen38_flash_next();
        let _kv_bpt_nvfp4 = kv_bytes_per_token_nvfp4_soa(&mem_geom).unwrap_or(0);
        let _kv_4k_bytes = nvfp4_soa_total_kv_and_indexer_bytes(&mem_geom, 4096, true).unwrap_or(0);
        let mem_costs = ModelMemoryCosts {
            expert_blob_bytes: est_expert_vram_bytes,
            dense_bytes: 0,
            embed_bytes: 0,
            mtp_bytes: 0,
            workspace_bytes: 0,
            state_bytes_override: Some(0),
        };
        let memory_plan = if num_layers == mem_geom.num_layers as usize {
            make_memory_plan(4096, &mem_geom, &mem_costs, avail_vram).ok()
        } else {
            None
        };
        let raw_auto_slots = if num_layers > 0 {
            ((avail_vram / (num_layers as u64)) / est_expert_vram_bytes)
                .min(num_experts as u64) as usize
        } else {
            0
        };
        let auto_slots = memory_plan
            .as_ref()
            .filter(|_| num_layers > 0)
            .map(|p| raw_auto_slots.min((p.cache_slots / num_layers as u64) as usize))
            .unwrap_or(raw_auto_slots);
        let slots_per_layer: usize = std::env::var("BITLOCK_QWEN4_HOT_SLOTS_PER_LAYER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.min(num_experts))
            .unwrap_or(auto_slots);

        // Host RAM budget guarded by `host_memory_guard` + `common::host_resources`.
        let avail_ram = detect_available_ram_bytes();
        let target_ram = detect_target_ram_budget_bytes();
        let host_memory_snapshot = {
            #[cfg(target_os = "linux")]
            let text = std::fs::read_to_string("/proc/meminfo").unwrap_or_default();
            #[cfg(not(target_os = "linux"))]
            let text = String::new();
            let commit_limit = parse_meminfo_bytes(&text, "CommitLimit");
            let committed_as = parse_meminfo_bytes(&text, "Committed_AS");
            let cached = parse_meminfo_bytes(&text, "Cached");
            let commit_avail = if commit_limit > 0 {
                commit_limit.saturating_sub(committed_as)
            } else {
                avail_ram
            };
            let probe = StaticHostMemoryProbe::fixed(HostMemorySnapshot {
                physical_available_bytes: avail_ram,
                commit_available_bytes: commit_avail,
                reclaimable_cache_bytes: cached,
            });
            probe.sample().unwrap_or(HostMemorySnapshot {
                physical_available_bytes: avail_ram,
                commit_available_bytes: avail_ram,
                reclaimable_cache_bytes: 0,
            })
        };
        let raw_ram_budget = avail_ram
            .saturating_sub(6u64 * 1024 * 1024 * 1024)
            .min(MAX_HOST_RAM_COMPLEMENT_BYTES)
            .max(target_ram);
        let raw_ram_budget =
            match crate::common::memory_budget::resolve_explicit_ram_limit_bytes() {
                Some(explicit_ram_limit_bytes) => raw_ram_budget.min(explicit_ram_limit_bytes),
                None => raw_ram_budget,
            };
        let mut remaining_ram = clamp_resident_budget(
            raw_ram_budget,
            host_memory_snapshot.physical_available_bytes,
            host_memory_snapshot.commit_available_bytes,
            RESIDENT_CLAMP_MARGIN_BYTES,
        );
        if std::env::var_os("BITLOCK_QWEN4_DISABLE_RAM_COMPLEMENT").is_some_and(|v| v == "1") {
            remaining_ram = 0;
        }

        // Optional `STRP` warm-start expert profile (`BITLOCK_QWEN4_PROFILE_PATH`).
        let profile_path = std::env::var_os("BITLOCK_QWEN4_PROFILE_PATH").map(PathBuf::from);
        let profile_prior: Vec<(u32, u32)> = profile_path
            .as_ref()
            .and_then(|p| {
                read_expert_profile(p, num_layers as u32, num_experts as u32)
                    .ok()
                    .map(|prof| prof.ranked)
            })
            .unwrap_or_default();
        let mut expert_heat = vec![0u64; num_layers.saturating_mul(num_experts)];
        let mut expert_resident_mask = vec![0u8; num_layers.saturating_mul(num_experts)];

        let total_vram_slots = (num_layers * slots_per_layer).max(1);
        let slot_layout = ExpertSlotLayout::uniform(total_vram_slots as u32, 256)?;
        let mut expert_cache = ExpertCache::new(
            num_layers as u32,
            num_experts as u32,
            slot_layout,
            true,
            EvictionPolicy::Clock,
        )?;
        let warmth = ExpertWarmthTracker::new(num_layers, num_experts)?;

        let mut vram_pools = Vec::with_capacity(num_layers);
        let mut ram_backings = Vec::with_capacity(num_layers);
        let mut has_wide_exception = Vec::with_capacity(num_layers);
        let mut exchange_pools = Vec::with_capacity(num_layers);
        let mut summary = Qwen4HybridMoeSummary {
            num_layers,
            slots_per_layer,
            total_vram_slots: num_layers * slots_per_layer,
            ..Qwen4HybridMoeSummary::default()
        };
        let mut max_b1_exp_bytes = 0usize;
        let mut max_b2_exp_bytes = 0usize;

        for (layer_idx, locs) in expert_locs.iter().enumerate() {
            let (Some(ref gate_loc), Some(ref up_loc), Some(ref down_loc)) =
                (&locs.gate, &locs.up, &locs.down)
            else {
                vram_pools.push(None);
                exchange_pools.push(None);
                ram_backings.push(Qwen4LayerRamBacking::DiskFallback);
                has_wide_exception.push(vec![true; num_experts]);
                summary.disk_fallback_layers += 1;
                continue;
            };

            let mut wide_flags = vec![false; num_experts];
            let mut seed_experts = Vec::with_capacity(slots_per_layer);
            for eid in 0..num_experts {
                let is_wide = expert_has_wide_exception(gate_loc, eid)
                    || expert_has_wide_exception(up_loc, eid)
                    || expert_has_wide_exception(down_loc, eid);
                wide_flags[eid] = is_wide;
                if is_wide {
                    summary.wide_scale_pinned_cpu_experts += 1;
                }
            }
            // Warm-start from `STRP` learned profile first, skipping wide-scale experts.
            for &(pl, pe) in &profile_prior {
                if seed_experts.len() >= slots_per_layer {
                    break;
                }
                if pl as usize == layer_idx {
                    let eid = pe as usize;
                    if eid < num_experts && !wide_flags[eid] && !seed_experts.contains(&eid) {
                        seed_experts.push(eid);
                    }
                }
            }
            for (eid, &is_wide) in wide_flags.iter().enumerate() {
                if seed_experts.len() >= slots_per_layer {
                    break;
                }
                if !is_wide && !seed_experts.contains(&eid) {
                    seed_experts.push(eid);
                }
            }
            has_wide_exception.push(wide_flags);

            // ONE sequential bulk read per layer feeds BOTH initial VRAM slot seeding AND RAM decode!
            let _reclaim_risk = pin_depends_on_reclaim(
                remaining_ram,
                ram_layer_bytes,
                RESIDENT_CLAMP_MARGIN_BYTES,
            );
            let need_ram = pin_step_fits(
                remaining_ram,
                ram_layer_bytes,
                RESIDENT_CLAMP_MARGIN_BYTES,
            ) || ram_layer_bytes <= remaining_ram;
            let need_vram = slots_per_layer > 0;
            if need_vram || need_ram {
                let g_b1 = read_u32_vec_at(&gate_loc.file, gate_loc.buf1_offset, gate_loc.buf1_len)?;
                let g_b2 = read_u32_vec_at(&gate_loc.file, gate_loc.buf2_offset, gate_loc.buf2_len)?;
                let u_b1 = read_u32_vec_at(&up_loc.file, up_loc.buf1_offset, up_loc.buf1_len)?;
                let u_b2 = read_u32_vec_at(&up_loc.file, up_loc.buf2_offset, up_loc.buf2_len)?;
                let d_b1 = read_u32_vec_at(&down_loc.file, down_loc.buf1_offset, down_loc.buf1_len)?;
                let d_b2 = read_u32_vec_at(&down_loc.file, down_loc.buf2_offset, down_loc.buf2_len)?;

                if need_vram {
                    let pfx = format!("model.language_model.layers.{layer_idx}.mlp");
                    let (gate, g_eff, g_b1b, g_b2b, gb) = build_projection_vram_pool(
                        ctx,
                        gate_loc,
                        &g_b1,
                        &g_b2,
                        &seed_experts,
                        slots_per_layer,
                        format!("{pfx}.gate_proj.hot_pool"),
                    )?;
                    let (up, u_eff, u_b1b, u_b2b, ub) = build_projection_vram_pool(
                        ctx,
                        up_loc,
                        &u_b1,
                        &u_b2,
                        &seed_experts,
                        slots_per_layer,
                        format!("{pfx}.up_proj.hot_pool"),
                    )?;
                    let (down, d_eff, d_b1b, d_b2b, db) = build_projection_vram_pool(
                        ctx,
                        down_loc,
                        &d_b1,
                        &d_b2,
                        &seed_experts,
                        slots_per_layer,
                        format!("{pfx}.down_proj.hot_pool"),
                    )?;
                    let mut slot_to_expert = vec![-1i32; slots_per_layer];
                    let mut exchange_offsets = vec![u64::MAX; num_experts];
                    let (layer_lo, _layer_hi) = expert_cache.layer_slot_range(layer_idx as u32);
                    let seed_pairs: Vec<(u32, u32)> = seed_experts
                        .iter()
                        .map(|&eid| (layer_idx as u32, eid as u32))
                        .collect();
                    let _ = expert_cache.seed_from_profile(&seed_pairs, &NoPeerOwnership);
                    for &eid in &seed_experts {
                        if let Some(global_slot) = expert_cache.slot_of(layer_idx as u32, eid as u32)
                        {
                            let local_s = (global_slot - layer_lo) as usize;
                            if local_s < slots_per_layer {
                                slot_to_expert[local_s] = eid as i32;
                                exchange_offsets[eid] =
                                    (local_s as u64).saturating_mul(est_expert_vram_bytes);
                                expert_resident_mask[layer_idx * num_experts + eid] = 1;
                                expert_heat[layer_idx * num_experts + eid] =
                                    update_integer_heat(0, 0, 1);
                            }
                        }
                    }
                    let resident_bytes = (slots_per_layer as u64).saturating_mul(est_expert_vram_bytes);
                    exchange_pools.push(
                        ExchangeRotationPool::initialize(
                            &exchange_offsets,
                            resident_bytes,
                            BOUNCE_RING_SLOTS,
                            est_expert_vram_bytes,
                            0,
                            0,
                            1,
                            0,
                        )
                        .ok(),
                    );
                    max_b1_exp_bytes = max_b1_exp_bytes.max(g_b1b).max(u_b1b).max(d_b1b);
                    max_b2_exp_bytes = max_b2_exp_bytes.max(g_b2b).max(u_b2b).max(d_b2b);
                    summary.vram_bytes =
                        summary.vram_bytes.saturating_add(gb + ub + db);
                    vram_pools.push(Some(Qwen4LayerVramPool {
                        gate,
                        up,
                        down,
                        gate_eff_off_bytes: g_eff,
                        up_eff_off_bytes: u_eff,
                        down_eff_off_bytes: d_eff,
                        gate_b1_expert_bytes: g_b1b,
                        gate_b2_expert_bytes: g_b2b,
                        up_b1_expert_bytes: u_b1b,
                        up_b2_expert_bytes: u_b2b,
                        down_b1_expert_bytes: d_b1b,
                        down_b2_expert_bytes: d_b2b,
                        slots_per_layer,
                        slot_to_expert,
                    }));
                } else {
                    vram_pools.push(None);
                    exchange_pools.push(None);
                }

                if need_ram {
                    let arena = decode_layer_into_ram_complement(
                        gate_loc, &g_b1, &g_b2, up_loc, &u_b1, &u_b2, down_loc, &d_b1, &d_b2,
                        &layout, stride_bytes,
                    )?;
                    remaining_ram = remaining_ram.saturating_sub(ram_layer_bytes);
                    summary.ram_bytes = summary.ram_bytes.saturating_add(ram_layer_bytes);
                    summary.ram_complement_layers += 1;
                    ram_backings.push(Qwen4LayerRamBacking::RamComplement {
                        arena,
                        layout,
                        stride_bytes,
                    });
                } else {
                    summary.disk_fallback_layers += 1;
                    ram_backings.push(Qwen4LayerRamBacking::DiskFallback);
                }
            } else {
                vram_pools.push(None);
                exchange_pools.push(None);
                summary.disk_fallback_layers += 1;
                ram_backings.push(Qwen4LayerRamBacking::DiskFallback);
            }
        }

        let cpu_threads = std::env::var("BITLOCK_QWEN4_CPU_THREADS")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .filter(|&n| n >= 1)
            .unwrap_or_else(detect_target_cpu_threads);
        let cpu_pool = Nvfp4CpuThreadPool::new(cpu_threads);
        summary.cpu_threads = cpu_pool.num_threads();

        let align_sz = |n: usize| n.max(NEXTGEN_TENSOR_ALIGN_BYTES);
        let max_pairs = top_k.saturating_mul(QWEN4_SPEC_MAX_N);
        let hot_aux_gu_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * 8))?;
        let hot_aux_down_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * 8))?;
        let hot_gate_out_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * inter_dim * 2))?;
        let hot_up_out_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * inter_dim * 2))?;
        let hot_act_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * inter_dim * 2))?;
        let hot_down_out_buf = ctx.allocator.alloc_device_buffer(align_sz(max_pairs * hidden_dim * 2))?;
        let hot_aux_gu_stage = ctx.allocator.alloc_host_visible_buffer(align_sz(max_pairs * 8))?;
        let hot_aux_down_stage = ctx.allocator.alloc_host_visible_buffer(align_sz(max_pairs * 8))?;
        let hot_down_out_stage = ctx
            .allocator
            .alloc_host_visible_buffer(align_sz(max_pairs * hidden_dim * 2))?;

        let gu_rows_per_tile = (inter_dim / CPU_GU_TILE_COUNT + 15) & !15;
        let down_rows_per_tile = hidden_dim.div_ceil(CPU_DOWN_TILE_COUNT);
        let job_scratch = Arc::new(LockFreeJobScratch::new(max_pairs, inter_dim, hidden_dim));
        let max_swaps_per_layer = std::env::var("BITLOCK_QWEN4_MAX_SWAPS_PER_LAYER")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .map(|n| n.min(SWAP_STAGING_MAX_PER_LAYER))
            .unwrap_or(DEFAULT_MAX_SWAPS_PER_LAYER_PER_STEP);
        let swap_staging_cap = (SWAP_STAGING_MAX_PER_LAYER
            * 3
            * (max_b1_exp_bytes + max_b2_exp_bytes + 4))
            .max(NEXTGEN_TENSOR_ALIGN_BYTES);
        let swap_staging_bufs = [
            ctx.allocator.alloc_host_visible_buffer(swap_staging_cap)?,
            ctx.allocator.alloc_host_visible_buffer(swap_staging_cap)?,
            ctx.allocator.alloc_host_visible_buffer(swap_staging_cap)?,
            ctx.allocator.alloc_host_visible_buffer(swap_staging_cap)?,
        ];
        let doorbells: Vec<LayerDoorbell> = (0..num_layers)
            .map(|_| LayerDoorbell::new(QWEN4_SPEC_MAX_N, top_k, hidden_dim))
            .collect();
        let layer_card = vec![0usize; num_layers];
        let layer_blob_bytes = vec![est_expert_vram_bytes; num_layers];
        let device_base_addrs = vec![0u64; 1];
        let foresight = ForesightSwapState::new(
            ForesightConfig {
                slots_per_layer: max_swaps_per_layer.max(1),
                max_copies_per_card_per_window: (max_swaps_per_layer.max(1) as u64) * 4,
                admit_miss_threshold: 2,
                reuse_window_depth: 4,
                verify_readback: false,
            },
            num_layers,
            num_experts,
            layer_card,
            1,
            &layer_blob_bytes,
            &device_base_addrs,
        )?;
        let cost_params = HybridMoeCostParams {
            num_layers: num_layers as u64,
            num_routed_experts: num_experts as u32,
            top_k: top_k as u32,
            expert_bytes: est_expert_vram_bytes,
            vram_total_bytes: vram_total,
            vram_reserve_bytes: DEFAULT_VRAM_RESERVE_BYTES,
            hot_experts_total: summary.total_vram_slots as u32,
            hot_hit_rate_bps: 7_500,
            vram_bw_bytes_per_sec: 576_000_000_000,
            pcie_bw_bytes_per_sec: 28_000_000_000,
            cpu_aggregate_bw_bytes_per_sec: 90_000_000_000,
            cpu_per_core_bw_bytes_per_sec: 6_000_000_000,
            cpu_cores: summary.cpu_threads as u32,
            cpu_batch_tokens_per_pass: QWEN4_SPEC_MAX_N as u32,
            gpu_launch_ns: 25_000,
            doorbell_ns: 2_000,
            combine_ns: 8_000,
            peak_matrix_core_flops_per_ns: 200_000,
            flops_per_row_expert: (2 * hidden_dim * inter_dim * 3) as u64,
            row_compute_ns: 20_000,
            task_setup_ns: 5_000,
        };

        eprintln!(
            "[qwen4_hybrid_moe] loaded in {:.2}s: slots_per_layer={} x {}L = {} VRAM slots ({}), ram_complement={}L ({}), disk_fallback={}L, wide_cpu_only={}, cpu_threads={}, profile_seed_pairs={}",
            t_load.elapsed().as_secs_f64(),
            summary.slots_per_layer,
            summary.num_layers,
            summary.total_vram_slots,
            format_bytes_decimal_mb(summary.vram_bytes),
            summary.ram_complement_layers,
            format_bytes_decimal_mb(summary.ram_bytes),
            summary.disk_fallback_layers,
            summary.wide_scale_pinned_cpu_experts,
            summary.cpu_threads,
            profile_prior.len(),
        );

        let in_flight_slots: Vec<Vec<bool>> = vram_pools
            .iter()
            .map(|p| vec![false; p.as_ref().map_or(0, |v| v.slots_per_layer)])
            .collect();
        let pending_expert_mask = vec![0u8; num_layers.saturating_mul(num_experts)];
        let (swap_tx, worker_rx) = mpsc::sync_channel::<SwapWorkerJob>(MAX_QUEUED_SWAP_JOBS);
        let (worker_tx, swap_rx) = mpsc::channel::<SwapWorkerResult>();
        let swap_thread = thread::Builder::new()
            .name("qwen4-swap-io".to_string())
            .spawn(move || run_swap_io_worker(worker_rx, worker_tx))
            .map_err(|e| format!("spawn qwen4-swap-io worker failed: {e}"))?;

        Ok(Self {
            vram_pools,
            ram_backings,
            expert_locs: expert_locs.to_vec(),
            has_wide_exception,
            expert_cache,
            warmth,
            cpu_pool,
            hidden_dim,
            inter_dim,
            num_experts,
            top_k,
            summary,
            step_stats: Qwen4MoeStepStats::default(),
            doorbells,
            doorbell_seq: 0,
            dma_batch_stats: DmaBatchStats::default(),
            swap_bounce_ring: BounceRing::new(false),
            foresight,
            exchange_pools,
            cost_params,
            last_step_plan: None,
            memory_plan,
            host_memory_snapshot,
            swaps_skipped_busy: 0,
            profile_path,
            profile_prior,
            expert_heat,
            expert_resident_mask,
            hot_aux_gu_buf,
            hot_aux_down_buf,
            hot_gate_out_buf,
            hot_up_out_buf,
            hot_act_buf,
            hot_down_out_buf,
            hot_aux_gu_stage,
            hot_aux_down_stage,
            hot_down_out_stage,
            job_scratch,
            gu_rows_per_tile,
            down_rows_per_tile,
            max_swaps_per_layer,
            hot_pair_outputs_bf16: (0..max_pairs).map(|_| vec![0u16; hidden_dim]).collect(),
            cold_pair_outputs_bf16: (0..max_pairs).map(|_| vec![0u16; hidden_dim]).collect(),
            swap_staging_bufs,
            swap_staging_cap,
            pending_swaps: [None, None, None, None],
            in_flight_slots,
            pending_expert_mask,
            swap_tx: Some(swap_tx),
            swap_rx,
            swap_thread: Some(swap_thread),
            next_swap_buf_idx: 0,
            ctx_ref: Arc::clone(ctx),
        })
    }

}
