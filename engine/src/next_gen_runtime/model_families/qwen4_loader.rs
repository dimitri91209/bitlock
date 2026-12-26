// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Drop-in Qwen4 Hybrid model-family weight descriptors, on-disk `NVFP4` MoE slab indexer,
//! `PLE` manifest loader, and exact pure-integer CPU expert fallback
//! (`engine/src/next_gen_runtime/model_families/qwen4_loader.rs`).
//!
//! Used by: `crate::next_gen_runtime::{qwen4_layer_dispatch, qwen4_hybrid_moe, attention::qwen4_qsa_gdn, model_families::qwen4_mtp}`.
//! Calls: `crate::common::positioned_io::read_exact_at`, `crate::next_gen_codec::nvfp4_e2m1_delta4_scales`,
//!        `crate::next_gen_runtime::{buffer_arena, nvfp4_hybrid_cpu_gpu, ple_reader, qwen4_config}`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::common::positioned_io::read_exact_at;
use crate::next_gen_codec::binary_format::{ceil_div, TILE_COLS, TILE_ROWS};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    unpack_delta4_scales_24, unpack_three_u32_to_four_rows24, Nvfp4Delta4Buffer1Header,
    Nvfp4Delta4Buffer2Header, Nvfp4Moe3dSubheader, NVFP4_BUF1_HEADER_WORDS,
    NVFP4_BUF2_HEADER_WORDS, NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE,
    NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS, NVFP4_FLAG_IS_MOE_3D, NVFP4_MOE_SUBHEADER_WORDS,
};
use crate::next_gen_runtime::attention::AttentionKind;
use crate::next_gen_runtime::buffer_arena::{LoadedNextGenWeight, ParsedSafetensorsCheckpoint};
use crate::next_gen_runtime::kv_cache::KvCacheKind;
use crate::next_gen_runtime::model_families::{ModelFamilyKind, ModelFamilySpec};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_kernels::{
    down_tile_decode_sticky_i64, gu_tile_bf16, ExpertGlobalScales, Nvfp4ExpertSlices,
};
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_math::StickyAccI64;
use crate::next_gen_runtime::nvfp4_hybrid_cpu_gpu::nvfp4_cpu_quant::{
    quantize_act_bf16_row, QuantizedActivation,
};
use crate::next_gen_runtime::ple_reader::{
    PleManifest, PleShardLoc, PLE_ROW_BYTES, QWEN4_PLE_LAYER_INDEX,
};
use crate::next_gen_runtime::qwen4_config::Qwen4ExpConfig;
use bytemuck::cast_slice;
use rayon::prelude::*;
use serde_json::Value;
use std::collections::BTreeMap;
use std::fs::File;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Drop-in descriptor for Qwen4 Hybrid (HC + GDN + QSA + PLE + 512-expert NVFP4 MoE).
pub struct Qwen4HybridFamily;

impl ModelFamilySpec for Qwen4HybridFamily {
    fn kind(&self) -> ModelFamilyKind {
        ModelFamilyKind::Qwen4Hybrid
    }

    fn name(&self) -> &'static str {
        "qwen4_hybrid"
    }

    fn uses_layernorm(&self) -> bool {
        false
    }

    fn default_attention_kind(&self) -> AttentionKind {
        AttentionKind::Qwen4QsaSparse
    }

    fn default_kv_cache_kind(&self) -> KvCacheKind {
        KvCacheKind::PagedNvfp4Slab
    }
}

/// Filter deciding which checkpoint keys load eagerly into `DEVICE_LOCAL` VRAM.
/// Skips `47.7 GiB` `PLE` n-gram table shards (served on demand by `PleDiskReader`) and
/// `61.5 GiB` routed `512`-expert MoE slabs (served on demand from disk / hybrid cache).
#[inline]
pub fn should_load_qwen4_key_to_vram(key: &str) -> bool {
    if key.contains(".ple_embedding.ngram_embedding.shard_") {
        return false;
    }
    if key.contains(".mlp.experts.") && !key.starts_with("mtp.") {
        return false;
    }
    if key.contains(".moe_3d_slab") && !key.starts_with("mtp.") {
        return false;
    }
    true
}

/// Pre-opened, header-parsed metadata for one on-disk `FormatId 9` `3D [512, M, K]` MoE slab.
/// Avoids repeated `File::open`, header parsing, and disk binary-search syscalls per token (`Core Rule 1`).
#[derive(Clone, Debug)]
pub struct Qwen4ExpertSlabFileLoc {
    pub shard_path: PathBuf,
    pub file: Arc<File>,
    pub buf1_offset: u64,
    pub buf1_len: u64,
    pub buf2_offset: u64,
    pub buf2_len: u64,
    pub input_scale_offset: u64,
    pub input_scale_len: u64,
    pub h1: Nvfp4Delta4Buffer1Header,
    pub h2: Nvfp4Delta4Buffer2Header,
    pub subhdr: Nvfp4Moe3dSubheader,
    pub wide_bmp: Vec<u32>,
    pub wide_tbl: Vec<(u32, [u8; 4])>,
}

/// Per-layer routed-expert file locations (`gate`, `up`, `down`) for streaming `NVFP4` MoE.
#[derive(Clone, Debug)]
pub struct Qwen4LayerExpertLocs {
    pub gate: Option<Qwen4ExpertSlabFileLoc>,
    pub up: Option<Qwen4ExpertSlabFileLoc>,
    pub down: Option<Qwen4ExpertSlabFileLoc>,
}

/// Hyper-Connection weights (`attn_hyper_connection` / `mlp_hyper_connection`).
pub struct Qwen4HcWeights {
    pub hc_norm: Arc<VulkanDeviceBuffer>,
    pub down: Arc<LoadedNextGenWeight>,
    pub up: Arc<LoadedNextGenWeight>,
    pub inject: Option<Arc<LoadedNextGenWeight>>,
}

/// Dense weights for one GDN (`linear_attention`) layer.
pub struct Qwen4GdnWeights {
    pub in_proj_qkv: Arc<LoadedNextGenWeight>,
    pub in_proj_z: Arc<LoadedNextGenWeight>,
    pub in_proj_a: Arc<LoadedNextGenWeight>,
    pub in_proj_b: Arc<LoadedNextGenWeight>,
    pub out_proj: Arc<LoadedNextGenWeight>,
    pub conv1d_w: Arc<VulkanDeviceBuffer>,
    /// Packed `BF16` `[A_log(48) | dt_bias(48) | norm_w(128)]` (`448 B`) built once at load time.
    pub decay_params_packed: Arc<VulkanDeviceBuffer>,
    /// Direct `norm.weight` (`[128]` `BF16`, NOT `1 + w`) for `qwen4_gdn_gated_rmsnorm`.
    pub norm_w: Arc<VulkanDeviceBuffer>,
}


/// Dense weights for one QSA (`full_attention`) layer.
pub struct Qwen4QsaWeights {
    pub q_proj: Arc<LoadedNextGenWeight>,
    pub k_proj: Arc<LoadedNextGenWeight>,
    pub v_proj: Arc<LoadedNextGenWeight>,
    pub o_proj: Arc<LoadedNextGenWeight>,
    pub index_qk_proj: Arc<LoadedNextGenWeight>,
    pub q_norm: Arc<VulkanDeviceBuffer>,
    pub k_norm: Arc<VulkanDeviceBuffer>,
    pub idx_q_norm: Arc<VulkanDeviceBuffer>,
    pub idx_k_norm: Arc<VulkanDeviceBuffer>,
}


/// Dense weights for the single PLE layer (0-indexed `layers.1.ple.*`).
pub struct Qwen4PleWeights {
    pub key_proj: Arc<LoadedNextGenWeight>,
    pub value_proj: Arc<LoadedNextGenWeight>,
    pub conv1d_w: Arc<VulkanDeviceBuffer>,
    /// Packed `BF16` `[norm_key(10240) | norm_query(10240) | norm_conv(10240)]` (`60 KiB`).
    pub norms_packed: Arc<VulkanDeviceBuffer>,
    pub weight_scale_buf: Arc<VulkanDeviceBuffer>,
}

/// Per-layer weights for one `qwen4_exp` decoder layer.
pub enum Qwen4LayerAttnWeights {
    Gdn(Qwen4GdnWeights),
    Qsa(Qwen4QsaWeights),
}

/// Shared + router weights for one decoder layer.
/// Supports both `buffer_arena.rs` load-time row-stacked `gate_up_stacked.weight` (`1` launch)
/// and unstacked separate `gate_proj.weight` + `up_proj.weight`.
pub struct Qwen4LayerMlpWeights {
    pub gate: Arc<LoadedNextGenWeight>,
    pub shared_gate_up_stacked: Option<Arc<LoadedNextGenWeight>>,
    pub shared_gate_proj: Option<Arc<LoadedNextGenWeight>>,
    pub shared_up_proj: Option<Arc<LoadedNextGenWeight>>,
    pub shared_down_proj: Arc<LoadedNextGenWeight>,
    pub shared_expert_gate_w: Arc<LoadedNextGenWeight>,
}

/// All resident weights for one `qwen4_exp` decoder layer.
pub struct Qwen4DecoderLayerWeights {
    pub attn_hc: Qwen4HcWeights,
    pub attn: Qwen4LayerAttnWeights,
    pub mlp_hc: Qwen4HcWeights,
    pub mlp: Qwen4LayerMlpWeights,
}

    /// Exact pure-integer CPU fallback reading and evaluating active `top_k` routed `NVFP4`
    /// experts directly from per-layer `experts_layer_{LL}.safetensors` slabs (`std` positioned
    /// IO, zero `mmap`, zero intermediate float rounding; `Core Rule 14`).
pub(crate) fn eval_routed_nvfp4_experts_cpu_fallback_impl(
    expert_locs: &[Qwen4LayerExpertLocs],
    config: &Qwen4ExpConfig,
    layer_idx: usize,
        ids: &[i32],
        vals: &[f32],
        act_bf16: &[u16],
    ) -> Result<Vec<u16>, String> {
        let locs = expert_locs
            .get(layer_idx)
            .ok_or_else(|| format!("missing expert_locs entry for layer {layer_idx}"))?;
        let gate_loc = locs
            .gate
            .as_ref()
            .ok_or_else(|| format!("layer {layer_idx} missing gate slab"))?;
        let up_loc = locs
            .up
            .as_ref()
            .ok_or_else(|| format!("layer {layer_idx} missing up slab"))?;
        let down_loc = locs
            .down
            .as_ref()
            .ok_or_else(|| format!("layer {layer_idx} missing down slab"))?;

        let hidden_dim = config.hidden_size as usize;
        let inter_dim = config.moe_intermediate_size as usize;
        if act_bf16.len() != hidden_dim {
            return Err(format!(
                "layer {layer_idx} activation len {} != hidden_dim {hidden_dim}",
                act_bf16.len()
            ));
        }

        let act_q = quantize_act_bf16_row(act_bf16)?;
        let active_routes: Vec<(usize, u32)> = ids
            .iter()
            .zip(vals.iter())
            .filter_map(|(&raw_eid, &route_w)| {
                if raw_eid >= 0 {
                    Some((raw_eid as usize, route_w.to_bits()))
                } else {
                    None
                }
            })
            .collect();

        // Evaluate all active `top_k` experts in parallel via `rayon` (using global `80%` CPU
        // pool from `common::host_resources`), then merge in deterministic `0..top_k` order.
        let per_expert_acc: Vec<Result<Vec<StickyAccI64>, String>> = active_routes
            .par_iter()
            .map(|&(eid, route_w_bits)| {
                let gate_e = read_single_nvfp4_expert_from_slab(gate_loc, eid)?;
                let up_e = read_single_nvfp4_expert_from_slab(up_loc, eid)?;
                let down_e = read_single_nvfp4_expert_from_slab(down_loc, eid)?;

                let slices = Nvfp4ExpertSlices {
                    hidden_dim,
                    inter_dim,
                    gate_packed_w: &gate_e.weight_packed_u8,
                    gate_scales_e4m3: &gate_e.weight_scale_u8,
                    up_packed_w: &up_e.weight_packed_u8,
                    up_scales_e4m3: &up_e.weight_scale_u8,
                    down_packed_w: &down_e.weight_packed_u8,
                    down_scales_e4m3: &down_e.weight_scale_u8,
                    scales: ExpertGlobalScales {
                        gate_s2_f32_bits: gate_e.effective_global_scale_f32_bits,
                        up_s2_f32_bits: up_e.effective_global_scale_f32_bits,
                        down_s2_f32_bits: down_e.effective_global_scale_f32_bits,
                    },
                };

                let mut hidden_q = QuantizedActivation {
                    q_i8: vec![0i8; inter_dim],
                    exp2_scale: vec![0i32; inter_dim / 16],
                    neg_bias: vec![0i32; inter_dim / 4],
                };
                let mut expert_acc = vec![StickyAccI64::ZERO; hidden_dim];
                gu_tile_bf16(&slices, &act_q, 0, inter_dim, &mut hidden_q)?;
                down_tile_decode_sticky_i64(
                    &slices,
                    &hidden_q,
                    route_w_bits,
                    0,
                    hidden_dim,
                    &mut expert_acc,
                )?;
                Ok(expert_acc)
            })
            .collect();

        let mut combined_acc = vec![StickyAccI64::ZERO; hidden_dim];
        for res in per_expert_acc {
            let expert_acc = res?;
            for row in 0..hidden_dim {
                combined_acc[row] = combined_acc[row].merge(expert_acc[row]);
            }
        }

        let mut out_bf16 = vec![0u16; hidden_dim];
        for row in 0..hidden_dim {
            out_bf16[row] = combined_acc[row].to_bf16_rne();
        }
        Ok(out_bf16)
    }

/// Decoded single-expert `NVFP4` weights + effective direct `s2` global scale (`f32` bits).
pub(crate) struct SingleDecodedNvfp4Expert {
    pub(crate) weight_packed_u8: Vec<u8>,
    pub(crate) weight_scale_u8: Vec<u8>,
    pub(crate) effective_global_scale_f32_bits: u32,
}

/// Read exact `u32` words from a file at `byte_offset` via OS-agnostic `positioned_io`.
fn read_u32_words_at(file: &File, byte_offset: u64, word_count: usize) -> Result<Vec<u32>, String> {
    let mut raw = vec![0u8; word_count * 4];
    read_exact_at(file, byte_offset, &mut raw)
        .map_err(|e| format!("read_exact_at(off={byte_offset}, len={}) failed: {e}", raw.len()))?;
    let mut words = Vec::with_capacity(word_count);
    for chunk in raw.chunks_exact(4) {
        words.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    Ok(words)
}

/// Lookup `(tile_idx << 4) | row_local` in the pre-loaded sorted `wide_scale_table`.
#[inline]
fn lookup_wide_scale_row_cached(tbl: &[(u32, [u8; 4])], target_key: u32) -> Option<[u8; 4]> {
    tbl.binary_search_by_key(&target_key, |&(k, _)| k)
        .ok()
        .map(|idx| tbl[idx].1)
}

/// Read and bit-exact-decode a single expert `[M, K]` from an already-opened `FormatId 9` 3D MoE
/// slab without reading the other `511` experts (`std` positioned IO, zero `mmap`, zero repeated
/// `File::open` or header reads).
pub(crate) fn read_single_nvfp4_expert_from_slab(
    loc: &Qwen4ExpertSlabFileLoc,
    expert_idx: usize,
) -> Result<SingleDecodedNvfp4Expert, String> {
    let h1 = &loc.h1;
    let h2 = &loc.h2;
    let subhdr = &loc.subhdr;
    if expert_idx >= subhdr.num_experts as usize {
        return Err(format!(
            "expert_idx {expert_idx} out of range (num_experts={})",
            subhdr.num_experts
        ));
    }

    let m_rows = h1.m_rows as usize;
    let k_cols = h1.k_cols as usize;
    let num_m_tiles = ceil_div(m_rows, TILE_ROWS);
    let num_blk64 = ceil_div(k_cols, TILE_COLS);
    let tiles_per_expert = subhdr.tiles_per_expert as usize;
    let b1_stride = h1.tile_stride_u32 as usize;
    let b2_stride = h2.tile_stride_u32 as usize;
    let global_tile_base = expert_idx * tiles_per_expert;

    let b1_exp_byte_off =
        loc.buf1_offset + ((h1.tiles_data_word_off as usize + global_tile_base * b1_stride) * 4) as u64;
    let b2_exp_byte_off =
        loc.buf2_offset + ((h2.tiles_data_word_off as usize + global_tile_base * b2_stride) * 4) as u64;
    let b1_tiles = read_u32_words_at(&loc.file, b1_exp_byte_off, tiles_per_expert * b1_stride)?;
    let b2_tiles = read_u32_words_at(&loc.file, b2_exp_byte_off, tiles_per_expert * b2_stride)?;

    let effective_global_scale_f32_bits = if (h1.flags & NVFP4_FLAG_HAS_WEIGHT_GLOBAL_SCALE) != 0 {
        let eff_off =
            loc.buf1_offset + ((subhdr.expert_effective_global_scale_word_off as usize + expert_idx) * 4) as u64;
        read_u32_words_at(&loc.file, eff_off, 1)?[0]
    } else {
        1.0f32.to_bits()
    };

    let has_wide = !loc.wide_bmp.is_empty();
    let packed_row_stride = k_cols / 2;
    let scale_row_stride = k_cols / 16;
    let mut weight_packed_u8 = vec![0u8; m_rows * packed_row_stride];
    let mut weight_scale_u8 = vec![0u8; m_rows * scale_row_stride];

    for row_tile in 0..num_m_tiles {
        let row_start = row_tile * TILE_ROWS;
        let rows_in_tile = (m_rows - row_start).min(TILE_ROWS);
        for blk64 in 0..num_blk64 {
            let local_tile_idx = row_tile * num_blk64 + blk64;
            let global_tile_idx = global_tile_base + local_tile_idx;
            let b1_base = local_tile_idx * b1_stride;
            let b2_base = local_tile_idx * b2_stride;

            let tile_has_wide =
                has_wide && ((loc.wide_bmp[global_tile_idx >> 5] >> (global_tile_idx & 31)) & 1) != 0;

            let mut row_scale24 = [0u32; TILE_ROWS];
            for quad in 0..4usize {
                let src = b1_base + 96 + quad * 3;
                let unpacked = unpack_three_u32_to_four_rows24([
                    b1_tiles[src],
                    b1_tiles[src + 1],
                    b1_tiles[src + 2],
                ]);
                row_scale24[quad * 4] = unpacked[0];
                row_scale24[quad * 4 + 1] = unpacked[1];
                row_scale24[quad * 4 + 2] = unpacked[2];
                row_scale24[quad * 4 + 3] = unpacked[3];
            }

            for row_local in 0..rows_in_tile {
                let row = row_start + row_local;
                let packed_row = &mut weight_packed_u8[row * packed_row_stride..];
                let scale_row = &mut weight_scale_u8[row * scale_row_stride..];

                for k_half in 0..2usize {
                    let half_row_off = k_half * TILE_ROWS + row_local;
                    let p1b_e0_word = b1_tiles[b1_base + 64 + half_row_off];
                    let p2_m0_word = b2_tiles[b2_base + half_row_off];

                    for grp_in_half in 0..2usize {
                        let p1a_off = half_row_off * 2 + grp_in_half;
                        let p1a_word = b1_tiles[b1_base + p1a_off];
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
                    lookup_wide_scale_row_cached(&loc.wide_tbl, key)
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

    Ok(SingleDecodedNvfp4Expert {
        weight_packed_u8,
        weight_scale_u8,
        effective_global_scale_f32_bits,
    })
}

/// Load [`PleManifest`] from `ple_manifest.json` (emitted by `S1` standalone) plus `I64` tables.
pub fn load_ple_manifest_from_dir(
    model_dir: &Path,
    parsed: &ParsedSafetensorsCheckpoint,
    eos_token_id: u32,
) -> Result<PleManifest, String> {
    let manifest_path = model_dir.join("ple_manifest.json");
    let text = std::fs::read_to_string(&manifest_path)
        .map_err(|err| format!("failed to read {}: {err}", manifest_path.display()))?;
    let json: Value = serde_json::from_str(&text)
        .map_err(|err| format!("invalid {}: {err}", manifest_path.display()))?;
    let row_bytes = json
        .get("row_bytes")
        .and_then(|v| v.as_u64())
        .unwrap_or(PLE_ROW_BYTES as u64) as usize;
    let rows_per_shard = json
        .get("rows_per_part")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "ple_manifest.json missing rows_per_part".to_string())?;
    let weight_scale_bf16_bits = json
        .get("weight_scale_bf16_u16")
        .and_then(|v| v.as_u64())
        .ok_or_else(|| "ple_manifest.json missing weight_scale_bf16_u16".to_string())?
        as u16;
    let parts = json
        .get("parts")
        .and_then(|v| v.as_array())
        .ok_or_else(|| "ple_manifest.json missing parts array".to_string())?;

    let mut shard_file_map: BTreeMap<String, usize> = BTreeMap::new();
    let mut shard_files: Vec<PathBuf> = Vec::new();
    let mut shards: Vec<PleShardLoc> = vec![
        PleShardLoc {
            file_idx: 0,
            byte_offset: 0,
            rows: 0,
        };
        parts.len()
    ];
    for entry in parts {
        let part_idx = entry
            .get("part_idx")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "ple_manifest part missing part_idx".to_string())?
            as usize;
        let shard_file = entry
            .get("shard_file")
            .and_then(|v| v.as_str())
            .ok_or_else(|| "ple_manifest part missing shard_file".to_string())?;
        let data_file_offset = entry
            .get("data_file_offset")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "ple_manifest part missing data_file_offset".to_string())?;
        let rows = entry
            .get("shape")
            .and_then(|v| v.as_array())
            .and_then(|a| a.first())
            .and_then(|v| v.as_u64())
            .unwrap_or(rows_per_shard);
        let file_idx = match shard_file_map.get(shard_file) {
            Some(&idx) => idx,
            None => {
                let idx = shard_files.len();
                shard_file_map.insert(shard_file.to_string(), idx);
                shard_files.push(model_dir.join(shard_file));
                idx
            }
        };
        shards[part_idx] = PleShardLoc {
            file_idx,
            byte_offset: data_file_offset,
            rows,
        };
    }

    let ple_emb = format!("model.language_model.layers.{QWEN4_PLE_LAYER_INDEX}.ple.ple_embedding");
    let mult_bytes = parsed.read_raw_bytes(&format!("{ple_emb}.layer_multipliers"))?;
    let off_bytes = parsed.read_raw_bytes(&format!("{ple_emb}.ngram_heads_offsets"))?;
    let voc_bytes = parsed.read_raw_bytes(&format!("{ple_emb}.ngram_heads_vocab_sizes"))?;
    let mult_i64: &[i64] = cast_slice(&mult_bytes);
    let off_i64: &[i64] = cast_slice(&off_bytes);
    let voc_i64: &[i64] = cast_slice(&voc_bytes);
    let manifest = PleManifest {
        layer_multipliers: [mult_i64[0] as u64, mult_i64[1] as u64, mult_i64[2] as u64],
        ngram_heads_offsets: off_i64.iter().map(|&x| x as u64).collect(),
        ngram_heads_vocab_sizes: voc_i64.iter().map(|&x| x as u64).collect(),
        weight_scale_bf16_bits,
        eos_token_id: eos_token_id as i64,
        row_bytes,
        rows_per_shard,
        shard_files,
        shards,
    };
    manifest.validate()?;
    Ok(manifest)
}

/// Index per-layer `experts_layer_{LL}.safetensors` `FormatId 9` slab byte ranges (0 payload read).
pub(crate) fn index_qwen4_expert_slabs(
    model_dir: &Path,
    num_layers: usize,
) -> Result<Vec<Qwen4LayerExpertLocs>, String> {
    let mut out = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let shard_path = model_dir.join(format!("experts_layer_{layer_idx:02}.safetensors"));
        if !shard_path.exists() {
            out.push(Qwen4LayerExpertLocs {
                gate: None,
                up: None,
                down: None,
            });
            continue;
        }
        let file = Arc::new(
            File::open(&shard_path)
                .map_err(|e| format!("failed to open {}: {e}", shard_path.display()))?,
        );
        let mut len_buf = [0u8; 8];
        read_exact_at(&file, 0, &mut len_buf)
            .map_err(|e| format!("failed to read header length of {}: {e}", shard_path.display()))?;
        let header_len = u64::from_le_bytes(len_buf);
        let mut hdr_bytes = vec![0u8; header_len as usize];
        read_exact_at(&file, 8, &mut hdr_bytes)
            .map_err(|e| format!("failed to read header of {}: {e}", shard_path.display()))?;
        let base = 8 + header_len;
        let hdr: Value = serde_json::from_slice(&hdr_bytes)
            .map_err(|e| format!("invalid header in {}: {e}", shard_path.display()))?;
        let parse_role = |role: &str| -> Option<Qwen4ExpertSlabFileLoc> {
            let pfx = format!("model.language_model.layers.{layer_idx}.mlp.{role}.moe_3d_slab");
            let b1 = hdr.get(format!("{pfx}.weight_buf1_u32"))?.get("data_offsets")?.as_array()?;
            let b2 = hdr.get(format!("{pfx}.weight_buf2_u32"))?.get("data_offsets")?.as_array()?;
            let sc = hdr.get(format!("{pfx}.input_scale"))?.get("data_offsets")?.as_array()?;
            let (b1s, b1e) = (b1[0].as_u64()?, b1[1].as_u64()?);
            let (b2s, b2e) = (b2[0].as_u64()?, b2[1].as_u64()?);
            let (scs, sce) = (sc[0].as_u64()?, sc[1].as_u64()?);
            let buf1_offset = base + b1s;
            let buf2_offset = base + b2s;
            let h1_words = read_u32_words_at(
                &file,
                buf1_offset,
                NVFP4_BUF1_HEADER_WORDS + NVFP4_MOE_SUBHEADER_WORDS,
            )
            .ok()?;
            let h1 = Nvfp4Delta4Buffer1Header::from_words(&h1_words).ok()?;
            if (h1.flags & NVFP4_FLAG_IS_MOE_3D) == 0 {
                return None;
            }
            let subhdr = Nvfp4Moe3dSubheader::from_buf1_words(&h1_words).ok()?;
            let h2_words =
                read_u32_words_at(&file, buf2_offset, NVFP4_BUF2_HEADER_WORDS).ok()?;
            let h2 = Nvfp4Delta4Buffer2Header::from_words(&h2_words).ok()?;
            if h1.m_rows != h2.m_rows || h1.k_cols != h2.k_cols {
                return None;
            }
            let (wide_bmp, wide_tbl) = if (h1.flags & NVFP4_FLAG_HAS_WIDE_SCALE_EXCEPTIONS) != 0 {
                let total_tiles = (subhdr.num_experts as usize) * (subhdr.tiles_per_expert as usize);
                let bmp_words = total_tiles.div_ceil(32);
                let bmp = read_u32_words_at(
                    &file,
                    buf1_offset + (h1.wide_scale_bitmap_word_off as u64) * 4,
                    bmp_words,
                )
                .ok()?;
                let wc = h1.wide_scale_exception_count as usize;
                let raw_tbl = read_u32_words_at(
                    &file,
                    buf1_offset + (h1.wide_scale_table_word_off as u64) * 4,
                    wc * 2,
                )
                .ok()?;
                let mut tbl = Vec::with_capacity(wc);
                for pair in raw_tbl.chunks_exact(2) {
                    tbl.push((pair[0], pair[1].to_le_bytes()));
                }
                (bmp, tbl)
            } else {
                (Vec::new(), Vec::new())
            };
            Some(Qwen4ExpertSlabFileLoc {
                shard_path: shard_path.clone(),
                file: Arc::clone(&file),
                buf1_offset,
                buf1_len: b1e.saturating_sub(b1s),
                buf2_offset,
                buf2_len: b2e.saturating_sub(b2s),
                input_scale_offset: base + scs,
                input_scale_len: sce.saturating_sub(scs),
                h1,
                h2,
                subhdr,
                wide_bmp,
                wide_tbl,
            })
        };
        out.push(Qwen4LayerExpertLocs {
            gate: parse_role("gate_proj"),
            up: parse_role("up_proj"),
            down: parse_role("down_proj"),
        });
    }
    Ok(out)
}
