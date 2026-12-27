// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-shard streaming offline quantizer for `NVFP4` / `MIXED_PRECISION` checkpoints
//! (handles both `dealignai--` 206-shard `NVFP4` with native 3D `BF16` MTP experts + 10-shard
//! `PLE`, and `nvidia--` 11-shard `MIXED_PRECISION` with 7 cross-shard split experts + Split-2D
//! `F8_E4M3` MTP experts + `BF16` `weight_scale_inv` + 1-shard `PLE`).
//!
//! Guarantees:
//! - Pure Rust `std` + `crate::common::positioned_io` (`0` `libc::mmap`, `0` Unix-only imports).
//! - **100% standalone output directory:** raw `160 B/row` `F8_E4M3` `PLE` bytes are streamed
//!   verbatim into `ple_ngram_XX.safetensors` (`0` symlinks, `0` references to original dirs).
//! - Every emitted shard satisfies `(8 + header_len) % 256 == 0` and `data_offsets[0] % 256 == 0`.
//! - Exact integer arithmetic only (`0` hardware float math).
//!
//! Used by: `nvfp4_e2m1_delta4_scales/checkpoint.rs`.
//! Calls: `safetensors_io::{SafetensorsHeaderIndex, StreamingSafetensorsWriter}`,
//!        `nvfp4_e2m1_delta4_scales::encoder`, `fp8_seven_octave`, `anchor_and_pack`, `conv_lowering`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    align_up_256, le_bytes_to_u16_vec, u32_slice_to_le_bytes, FormatId, SourceLayout,
    TensorDescriptor, TensorDescriptorMap,
};
use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
use crate::next_gen_codec::fp8_seven_octave::encode_fp8_seven_octave_3d_tensor;
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::encoder::{
    encode_nvfp4_e2m1_delta4_moe_3d_slab, encode_nvfp4_e2m1_delta4_tensor_with_scale_mode,
    Nvfp4ExpertRawInput,
};
use crate::next_gen_codec::quantize_model::{is_native_3d_moe_tensor, QuantizeSummary};
use crate::next_gen_codec::safetensors_io::{
    copy_checkpoint_sidecar_files, maybe_stamp_sampling_defaults_for_streaming, SafetensorMeta,
    SafetensorsHeaderIndex, StreamingSafetensorsWriter,
};
use rayon::prelude::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;
use std::path::Path;

const CODEC_SCHEMA_VERSION: &str = "1.0.0";
const CODEC_FAMILY: &str = "lossless_dyadic_integer_v1";
const SPEC_MODE_NVFP4: &str = "nvfp4_e2m1_delta4_scales";
const PLE_PARTS_PER_OUTPUT_SHARD: usize = 13;

/// Read a tensor's raw bytes from a pre-opened read-only shard handle map (`&File` is safe for
/// concurrent lock-free positioned reads via `crate::common::positioned_io::read_exact_at`).
fn read_bytes_from_shared_files(
    shards: &[SafetensorsHeaderIndex],
    shared_files: &BTreeMap<usize, File>,
    owner: &BTreeMap<String, usize>,
    key: &str,
) -> Result<Vec<u8>, String> {
    let &shard_idx = owner
        .get(key)
        .ok_or_else(|| format!("Original tensor '{key}' not found"))?;
    let file = shared_files
        .get(&shard_idx)
        .ok_or_else(|| format!("Missing open shard handle for index {shard_idx}"))?;
    shards[shard_idx].read_tensor_bytes_with_file(file, key)
}

/// Open exactly the distinct shard indices referenced by `keys` for lock-free parallel reads.
fn open_distinct_shard_files(
    shards: &[SafetensorsHeaderIndex],
    shard_indices: BTreeSet<usize>,
) -> Result<BTreeMap<usize, File>, String> {
    let mut map = BTreeMap::new();
    for idx in shard_indices {
        let f = File::open(&shards[idx].path)
            .map_err(|e| format!("Failed to open {}: {}", shards[idx].path.display(), e))?;
        map.insert(idx, f);
    }
    Ok(map)
}

/// Parse Split-2D MoE prefix into `(layer_mlp_prefix, expert_idx, role)`.
fn parse_split_2d_expert_prefix(prefix: &str) -> Option<(String, usize, String)> {
    let marker = ".experts.";
    let pos = prefix.find(marker)?;
    let layer_mlp = &prefix[..pos];
    let rest = &prefix[pos + marker.len()..];
    let dot = rest.find('.')?;
    let expert_idx = rest[..dot].parse::<usize>().ok()?;
    let role = &rest[dot + 1..];
    if matches!(role, "gate_proj" | "up_proj" | "down_proj" | "w1" | "w2" | "w3") {
        Some((layer_mlp.to_string(), expert_idx, role.to_string()))
    } else {
        None
    }
}

/// Parse `<prefix>.ple.ple_embedding.ngram_embedding.shard_<idx>.weight` -> `idx`.
fn parse_ple_shard_index(name: &str) -> Option<usize> {
    let marker = ".ple.ple_embedding.ngram_embedding.shard_";
    let pos = name.find(marker)?;
    let rest = &name[pos + marker.len()..];
    let idx_str = rest.strip_suffix(".weight")?;
    idx_str.parse::<usize>().ok()
}

/// Extract numeric layer index from `<...>.layers.<idx>.mlp` for output shard naming.
fn parse_layer_number(layer_mlp: &str) -> Option<usize> {
    let marker = ".layers.";
    let pos = layer_mlp.find(marker)?;
    let rest = &layer_mlp[pos + marker.len()..];
    let dot = rest.find('.')?;
    rest[..dot].parse::<usize>().ok()
}

/// Read an `F32` scalar or vector scale as exact raw IEEE-754 bits.
fn read_optional_f32_scale_bits(
    shards: &[SafetensorsHeaderIndex],
    file_cache: &mut BTreeMap<usize, File>,
    owner: &BTreeMap<String, usize>,
    key: &str,
    expected_len: usize,
) -> Result<Vec<Option<u32>>, String> {
    let Some(&shard_idx) = owner.get(key) else {
        return Ok(vec![None; expected_len]);
    };
    let file = open_cached_file(file_cache, shard_idx, &shards[shard_idx].path)?;
    let bytes = shards[shard_idx].read_tensor_bytes_with_file(file, key)?;
    if bytes.len() == 4 {
        let bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        return Ok(vec![Some(bits); expected_len]);
    }
    if bytes.len() == 4 * expected_len {
        let out = bytes
            .chunks_exact(4)
            .map(|c| Some(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect();
        return Ok(out);
    }
    Err(format!(
        "{key}: expected 4 or {} bytes for F32 global scale, got {}",
        4 * expected_len,
        bytes.len()
    ))
}

fn open_cached_file<'a>(
    cache: &'a mut BTreeMap<usize, File>,
    shard_idx: usize,
    path: &Path,
) -> Result<&'a File, String> {
    use std::collections::btree_map::Entry;
    match cache.entry(shard_idx) {
        Entry::Occupied(e) => Ok(e.into_mut()),
        Entry::Vacant(v) => {
            let f = File::open(path)
                .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
            Ok(v.insert(f))
        }
    }
}

fn make_shard_metadata(
    orig_meta: &BTreeMap<String, String>,
    descriptors: &TensorDescriptorMap,
) -> Result<BTreeMap<String, String>, String> {
    let mut meta = orig_meta.clone();
    meta.insert("codec_schema_version".to_string(), CODEC_SCHEMA_VERSION.to_string());
    meta.insert("codec_family".to_string(), CODEC_FAMILY.to_string());
    meta.insert("speculative_mode".to_string(), SPEC_MODE_NVFP4.to_string());
    let desc_json = serde_json::to_string(descriptors)
        .map_err(|e| format!("Failed to serialize tensor_descriptors_json: {e}"))?;
    meta.insert("tensor_descriptors_json".to_string(), desc_json);
    Ok(meta)
}

fn passthrough_descriptor(meta: &SafetensorMeta) -> TensorDescriptor {
    TensorDescriptor {
        format_id: FormatId::Passthrough.as_u32(),
        orig_dtype: meta.dtype.clone(),
        orig_shape: meta.shape.clone(),
        flags: 0,
        source_layout: SourceLayout::Dense2d,
        source_name_template: None,
        shared_column_shift_ref: None,
        paired_perm_group: None,
        tied_target_ref: None,
    }
}

struct DiscoveredNvfp4Key {
    prefix: String,
    weight_key: String,
    scale_key: String,
    global_scale_key: Option<String>,
    is_direct_global_scale: bool,
    is_native_3d: bool,
}

/// Multi-shard streaming quantizer for `NVFP4` and `MIXED_PRECISION` checkpoints.
///
/// Copies all non-`.safetensors` config/tokenizer sidecars (excluding the old
/// `model.safetensors.index.json`), emits a fresh `model.safetensors.index.json`, and streams
/// standalone `PLE` `Passthrough` shards + `ple_manifest.json` (`0` symlinks).
pub fn quantize_nvfp4_checkpoint_streaming(
    in_dir: &Path,
    out_dir: &Path,
) -> Result<QuantizeSummary, String> {
    // Collect shard list & copy non-safetensors config/tokenizer sidecars.
    let shard_names = copy_checkpoint_sidecar_files(in_dir, out_dir)?;
    if shard_names.is_empty() {
        return Err(format!("No .safetensors shards in {}", in_dir.display()));
    }

    // Phase 0: Header-only global index across all input shards in parallel (0 payload bytes read).
    let shards: Vec<SafetensorsHeaderIndex> = shard_names
        .par_iter()
        .map(|fname| SafetensorsHeaderIndex::open_header_only(&in_dir.join(fname)))
        .collect::<Result<Vec<_>, String>>()?;
    let mut orig_shared_meta: BTreeMap<String, String> = BTreeMap::new();
    let mut orig_owner: BTreeMap<String, usize> = BTreeMap::new();
    let mut original_bytes = 0usize;
    let mut stamped_first_shard = false;
    for (idx, hi) in shards.iter().enumerate() {
        original_bytes += hi.file_len;
        for (mk, mv) in &hi.metadata {
            if !matches!(
                mk.as_str(),
                "codec_schema_version"
                    | "codec_family"
                    | "speculative_mode"
                    | "tensor_descriptors_json"
            ) {
                orig_shared_meta.entry(mk.clone()).or_insert_with(|| mv.clone());
            }
        }
        for name in hi.tensors.keys() {
            orig_owner.insert(name.clone(), idx);
        }
    }

    // Validate against `model.safetensors.index.json` when present.
    let orig_index_path = in_dir.join("model.safetensors.index.json");
    if orig_index_path.is_file() {
        let text = std::fs::read_to_string(&orig_index_path)
            .map_err(|e| format!("Failed reading {}: {e}", orig_index_path.display()))?;
        let root: Value = serde_json::from_str(&text)
            .map_err(|e| format!("Invalid JSON in {}: {e}", orig_index_path.display()))?;
        if let Some(wm) = root.get("weight_map").and_then(Value::as_object) {
            for key in wm.keys() {
                if !orig_owner.contains_key(key) {
                    return Err(format!(
                        "Checkpoint index lists tensor '{key}' missing from shards"
                    ));
                }
            }
        }
    }

    let get_meta = |key: &str| -> Result<&SafetensorMeta, String> {
        let &idx = orig_owner
            .get(key)
            .ok_or_else(|| format!("Original tensor '{key}' not found"))?;
        Ok(&shards[idx].tensors[key])
    };

    let mut out_weight_map: BTreeMap<String, String> = BTreeMap::new();
    let mut consumed_keys: BTreeSet<String> = BTreeSet::new();
    let mut file_cache: BTreeMap<usize, File> = BTreeMap::new();
    let mut quantized_bytes = 0usize;
    let mut encoded_count = 0usize;
    let mut passthrough_count = 0usize;
    let mut fused_moe_slabs = 0usize;
    let mut conv_lowered_count = 0usize;

    // Discover all NVFP4 linears across ALL shards (seamlessly catches cross-shard split experts).
    let mut discovered_nvfp4: BTreeMap<String, DiscoveredNvfp4Key> = BTreeMap::new();
    for (key, &shard_idx) in &orig_owner {
        let meta = &shards[shard_idx].tensors[key];
        if let Some(prefix) = key.strip_suffix(".weight_packed") {
            let scale_key = format!("{prefix}.weight_scale");
            if let Ok(scale_meta) = get_meta(&scale_key) {
                let is_native_3d = meta.shape.len() == 3
                    && meta.shape[0] >= 2
                    && scale_meta.shape.len() == 3
                    && scale_meta.shape[0] == meta.shape[0];
                let is_2d = meta.shape.len() == 2 && scale_meta.shape.len() == 2;
                if is_2d || is_native_3d {
                    let wgs_key = format!("{prefix}.weight_global_scale");
                    let has_wgs = orig_owner.contains_key(&wgs_key);
                    consumed_keys.insert(key.clone());
                    consumed_keys.insert(scale_key.clone());
                    if has_wgs {
                        consumed_keys.insert(wgs_key.clone());
                    }
                    discovered_nvfp4.insert(
                        prefix.to_string(),
                        DiscoveredNvfp4Key {
                            prefix: prefix.to_string(),
                            weight_key: key.clone(),
                            scale_key,
                            global_scale_key: has_wgs.then_some(wgs_key),
                            is_direct_global_scale: false,
                            is_native_3d,
                        },
                    );
                }
            }
        } else if meta.dtype == "U8"
            && (meta.shape.len() == 2 || (meta.shape.len() == 3 && meta.shape[0] >= 2))
        {
            if let Some(prefix) = key.strip_suffix(".weight") {
                let scale_key = format!("{prefix}.weight_scale");
                let ws2_key = format!("{prefix}.weight_scale_2");
                if let Ok(scale_meta) = get_meta(&scale_key) {
                    let is_native_3d = meta.shape.len() == 3
                        && scale_meta.shape.len() == 3
                        && scale_meta.shape[0] == meta.shape[0];
                    let is_2d = meta.shape.len() == 2 && scale_meta.shape.len() == 2;
                    if (is_2d || is_native_3d) && orig_owner.contains_key(&ws2_key) {
                        consumed_keys.insert(key.clone());
                        consumed_keys.insert(scale_key.clone());
                        consumed_keys.insert(ws2_key.clone());
                        discovered_nvfp4.insert(
                            prefix.to_string(),
                            DiscoveredNvfp4Key {
                                prefix: prefix.to_string(),
                                weight_key: key.clone(),
                                scale_key,
                                global_scale_key: Some(ws2_key),
                                is_direct_global_scale: true,
                                is_native_3d,
                            },
                        );
                    }
                }
            }
        }
    }

    // Group Split-2D NVFP4 experts by `(layer_mlp, role) -> BTreeMap<expert_idx, prefix>`.
    let mut nvfp4_by_layer: BTreeMap<String, BTreeMap<String, BTreeMap<usize, String>>> =
        BTreeMap::new();
    let mut dense_nvfp4_prefixes: Vec<String> = Vec::new();
    for (prefix, entry) in &discovered_nvfp4 {
        if entry.is_native_3d {
            dense_nvfp4_prefixes.push(prefix.clone());
        } else if let Some((layer_mlp, exp_idx, role)) = parse_split_2d_expert_prefix(prefix) {
            nvfp4_by_layer
                .entry(layer_mlp)
                .or_default()
                .entry(role)
                .or_default()
                .insert(exp_idx, prefix.clone());
        } else {
            dense_nvfp4_prefixes.push(prefix.clone());
        }
    }

    // Phase 1: Stream each NVFP4 MoE layer into its own `experts_layer_{LL}.safetensors`.
    for (layer_idx_fallback, (layer_mlp, roles)) in nvfp4_by_layer.into_iter().enumerate() {
        let mut all_roles_contiguous = true;
        for expert_map in roles.values() {
            if expert_map.is_empty()
                || !expert_map.keys().enumerate().all(|(i, &k)| i == k)
            {
                all_roles_contiguous = false;
                break;
            }
        }
        if !all_roles_contiguous {
            for expert_map in roles.values() {
                for pfx in expert_map.values() {
                    dense_nvfp4_prefixes.push(pfx.clone());
                }
            }
            continue;
        }
        let layer_num = parse_layer_number(&layer_mlp).unwrap_or(layer_idx_fallback);
        let out_shard_name = format!("experts_layer_{layer_num:02}.safetensors");
        let out_shard_path = out_dir.join(&out_shard_name);
        let mut writer = StreamingSafetensorsWriter::create(&out_shard_path)?;
        let mut descriptors: TensorDescriptorMap = BTreeMap::new();

        for (role, expert_map) in roles {
            let num_experts = expert_map.len();
            let first = &discovered_nvfp4[&expert_map[&0]];
            let wp_meta = get_meta(&first.weight_key)?;
            let m_rows = wp_meta.shape[0];
            let k_cols = wp_meta.shape[1] * 2;
            let is_direct = first.is_direct_global_scale;

            // Pre-open distinct shard handles once so all workers issue lock-free parallel reads.
            let has_all_input_scales = (0..num_experts).all(|exp_idx| {
                let is_key = format!("{}.input_scale", expert_map[&exp_idx]);
                orig_owner.get(&is_key).is_some_and(|&is_s| {
                    let meta = &shards[is_s].tensors[&is_key];
                    meta.dtype == "F32" && (meta.data_offsets[1] - meta.data_offsets[0]) == 4
                })
            });
            let mut needed_shards: BTreeSet<usize> = BTreeSet::new();
            for exp_idx in 0..num_experts {
                let entry = &discovered_nvfp4[&expert_map[&exp_idx]];
                needed_shards.insert(orig_owner[&entry.weight_key]);
                needed_shards.insert(orig_owner[&entry.scale_key]);
                if let Some(ref gk) = entry.global_scale_key {
                    needed_shards.insert(orig_owner[gk]);
                }
                if has_all_input_scales {
                    let is_key = format!("{}.input_scale", entry.prefix);
                    needed_shards.insert(orig_owner[&is_key]);
                }
            }
            let shared_files = open_distinct_shard_files(&shards, needed_shards)?;

            // Read all `num_experts` for this single `(layer, role)` slab in parallel (deterministic order).
            let expert_reads: Vec<(Vec<u8>, Vec<u8>, Option<u32>, Option<[u8; 4]>)> = (0..num_experts)
                .into_par_iter()
                .map(|exp_idx| {
                    let entry = &discovered_nvfp4[&expert_map[&exp_idx]];
                    let wp = read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, &entry.weight_key)?;
                    let ws = read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, &entry.scale_key)?;
                    let gs = match &entry.global_scale_key {
                        Some(gk) => {
                            let bytes = read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, gk)?;
                            if bytes.len() == 4 {
                                Some(u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]))
                            } else {
                                return Err(format!("{gk}: expected 4 bytes for F32 global scale, got {}", bytes.len()));
                            }
                        }
                        None => None,
                    };
                    let is_bytes = if has_all_input_scales {
                        let is_key = format!("{}.input_scale", entry.prefix);
                        let bytes = read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, &is_key)?;
                        Some([bytes[0], bytes[1], bytes[2], bytes[3]])
                    } else {
                        None
                    };
                    Ok((wp, ws, gs, is_bytes))
                })
                .collect::<Result<Vec<_>, String>>()?;
            drop(shared_files);

            let mut raw_wp: Vec<Vec<u8>> = Vec::with_capacity(num_experts);
            let mut raw_ws: Vec<Vec<u8>> = Vec::with_capacity(num_experts);
            let mut raw_gs: Vec<Option<u32>> = Vec::with_capacity(num_experts);
            let mut input_scale_bytes: Vec<u8> = Vec::with_capacity(num_experts * 4);
            for (wp, ws, gs, is_opt) in expert_reads {
                raw_wp.push(wp);
                raw_ws.push(ws);
                raw_gs.push(gs);
                if let Some(b) = is_opt {
                    input_scale_bytes.extend_from_slice(&b);
                }
            }

            let inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
                .map(|e| Nvfp4ExpertRawInput {
                    weight_packed_u8: &raw_wp[e],
                    weight_scale_u8: &raw_ws[e],
                    global_scale_raw_f32_bits: raw_gs[e],
                })
                .collect();
            let enc = encode_nvfp4_e2m1_delta4_moe_3d_slab(&inputs, m_rows, k_cols, is_direct)?;
            drop(raw_wp);
            drop(raw_ws);

            let logical_name = format!("{layer_mlp}.{role}.moe_3d_slab");
            let b1_bytes = u32_slice_to_le_bytes(&enc.weight_buf1_u32);
            writer.push_tensor(
                format!("{logical_name}.weight_buf1_u32"),
                "U32".to_string(),
                vec![enc.weight_buf1_u32.len()],
                &b1_bytes,
            )?;
            drop(b1_bytes);
            let b2_bytes = u32_slice_to_le_bytes(&enc.weight_buf2_u32);
            writer.push_tensor(
                format!("{logical_name}.weight_buf2_u32"),
                "U32".to_string(),
                vec![enc.weight_buf2_u32.len()],
                &b2_bytes,
            )?;
            drop(b2_bytes);

            // Coalesce per-expert `F32` scalar `input_scale` keys into one `[num_experts]` tensor.
            if has_all_input_scales && input_scale_bytes.len() == num_experts * 4 {
                writer.push_tensor(
                    format!("{logical_name}.input_scale"),
                    "F32".to_string(),
                    vec![num_experts],
                    &input_scale_bytes,
                )?;
                for exp_idx in 0..num_experts {
                    let is_key = format!("{}.input_scale", expert_map[&exp_idx]);
                    consumed_keys.insert(is_key);
                }
            }

            let template = if is_direct {
                format!("{layer_mlp}.experts.{{e}}.{role}.weight|{layer_mlp}.experts.{{e}}.{role}.weight_scale|{layer_mlp}.experts.{{e}}.{role}.weight_scale_2")
            } else if first.global_scale_key.is_some() {
                format!("{layer_mlp}.experts.{{e}}.{role}.weight_packed|{layer_mlp}.experts.{{e}}.{role}.weight_scale|{layer_mlp}.experts.{{e}}.{role}.weight_global_scale")
            } else {
                format!("{layer_mlp}.experts.{{e}}.{role}.weight_packed|{layer_mlp}.experts.{{e}}.{role}.weight_scale|")
            };
            descriptors.insert(
                logical_name,
                TensorDescriptor {
                    format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
                    orig_dtype: "NVFP4".to_string(),
                    orig_shape: vec![num_experts, m_rows, k_cols],
                    flags: enc.header1.flags,
                    source_layout: SourceLayout::Split2dExperts,
                    source_name_template: Some(template),
                    shared_column_shift_ref: None,
                    paired_perm_group: None,
                    tied_target_ref: None,
                },
            );
            encoded_count += 1;
            fused_moe_slabs += 1;
        }

        for name in writer.recorded_names() {
            out_weight_map.insert(name, out_shard_name.clone());
        }
        let mut meta = make_shard_metadata(&orig_shared_meta, &descriptors)?;
        if !stamped_first_shard {
            maybe_stamp_sampling_defaults_for_streaming(in_dir, &mut meta, &writer, original_bytes)?;
            stamped_first_shard = true;
        }
        let (written, _) = writer.finish(&meta)?;
        quantized_bytes += written;
        // Bound open file handles per layer (OS-agnostic: avoids macOS/Windows fd limits).
        file_cache.clear();
    }

    // Keep open file cache bounded before Phase 2.
    file_cache.clear();

    // Phase 2: MTP MoE experts (both `nvidia--` Split-2D `F8_E4M3` + `BF16` `weight_scale_inv`
    // and `dealignai--` native 3D `BF16` `mtp.layers.0.mlp.experts.{gate_up_proj,down_proj}`).
    let mut fp8_mtp_groups: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    let mut native_3d_bf16_mtp_keys: Vec<String> = Vec::new();
    for (key, &shard_idx) in &orig_owner {
        if consumed_keys.contains(key) {
            continue;
        }
        let meta = &shards[shard_idx].tensors[key];
        if meta.dtype == "F8_E4M3" && meta.shape.len() == 2 {
            if let Some(prefix) = key.strip_suffix(".weight") {
                if let Some((layer_mlp, exp_idx, role)) = parse_split_2d_expert_prefix(prefix) {
                    fp8_mtp_groups
                        .entry((layer_mlp, role))
                        .or_default()
                        .insert(exp_idx, key.clone());
                }
            }
        } else if meta.dtype == "BF16"
            && meta.shape.len() == 3
            && meta.shape[0] >= 2
            && key.starts_with("mtp.")
            && is_native_3d_moe_tensor(key)
        {
            native_3d_bf16_mtp_keys.push(key.clone());
        }
    }

    if !fp8_mtp_groups.is_empty() || !native_3d_bf16_mtp_keys.is_empty() {
        let out_shard_name = "mtp_experts.safetensors".to_string();
        let out_shard_path = out_dir.join(&out_shard_name);
        let mut writer = StreamingSafetensorsWriter::create(&out_shard_path)?;
        let mut descriptors: TensorDescriptorMap = BTreeMap::new();

        // 2a. Split-2D `F8_E4M3` MTP experts (`nvidia--`) with `BF16` `128x128` `weight_scale_inv`.
        for ((layer_mlp, role), expert_map) in fp8_mtp_groups {
            let num_experts = expert_map.len();
            if num_experts == 0 || !expert_map.keys().enumerate().all(|(i, &k)| i == k) {
                continue;
            }
            let first_key = &expert_map[&0];
            let first_meta = get_meta(first_key)?;
            let (m_rows, k_cols) = (first_meta.shape[0], first_meta.shape[1]);
            let exp_bytes = m_rows * k_cols;

            let first_inv_key = format!(
                "{}.weight_scale_inv",
                first_key.strip_suffix(".weight").unwrap_or(first_key)
            );
            let inv_meta_opt = get_meta(&first_inv_key).ok().cloned();
            let has_all_inv = inv_meta_opt.as_ref().is_some_and(|m| m.dtype == "BF16")
                && (0..num_experts).all(|e| {
                    let k = format!(
                        "{}.weight_scale_inv",
                        expert_map[&e].strip_suffix(".weight").unwrap_or(&expert_map[&e])
                    );
                    orig_owner.contains_key(&k)
                });

            let mut needed_shards: BTreeSet<usize> = BTreeSet::new();
            for e in 0..num_experts {
                let wk = &expert_map[&e];
                needed_shards.insert(orig_owner[wk]);
                if has_all_inv {
                    let ik = format!("{}.weight_scale_inv", wk.strip_suffix(".weight").unwrap_or(wk));
                    needed_shards.insert(orig_owner[&ik]);
                }
            }
            let shared_files = open_distinct_shard_files(&shards, needed_shards)?;
            let expert_reads: Vec<(Vec<u8>, Option<Vec<u8>>)> = (0..num_experts)
                .into_par_iter()
                .map(|e| {
                    let wk = &expert_map[&e];
                    let w_bytes = read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, wk)?;
                    let inv_bytes = if has_all_inv {
                        let ik = format!("{}.weight_scale_inv", wk.strip_suffix(".weight").unwrap_or(wk));
                        Some(read_bytes_from_shared_files(&shards, &shared_files, &orig_owner, &ik)?)
                    } else {
                        None
                    };
                    Ok((w_bytes, inv_bytes))
                })
                .collect::<Result<Vec<_>, String>>()?;
            drop(shared_files);

            let mut concat_fp8 = Vec::with_capacity(num_experts * exp_bytes);
            let mut concat_inv = Vec::new();
            for (w_bytes, inv_opt) in expert_reads {
                concat_fp8.extend_from_slice(&w_bytes);
                if let Some(ib) = inv_opt {
                    concat_inv.extend_from_slice(&ib);
                }
            }

            let dummy_scales = vec![0x3F80u16; num_experts];
            let enc = encode_fp8_seven_octave_3d_tensor(
                &concat_fp8,
                num_experts,
                m_rows,
                k_cols,
                &dummy_scales,
            )?;
            let b1_len = enc.buf1_words.len() * 4;
            let b2_len = enc.buf2_words.len() * 4;
            let raw_len = concat_fp8.len();
            drop(concat_fp8);

            if align_up_256(b1_len) + align_up_256(b2_len) < raw_len {
                let logical_name = format!("{layer_mlp}.{role}.moe_3d_slab");
                let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_words);
                let b2_bytes = u32_slice_to_le_bytes(&enc.buf2_words);
                writer.push_tensor(
                    format!("{logical_name}.weight_buf1_u32"),
                    "U32".to_string(),
                    vec![enc.buf1_words.len()],
                    &b1_bytes,
                )?;
                writer.push_tensor(
                    format!("{logical_name}.weight_buf2_u32"),
                    "U32".to_string(),
                    vec![enc.buf2_words.len()],
                    &b2_bytes,
                )?;
                if has_all_inv {
                    let inv_meta = inv_meta_opt.unwrap();
                    let mut shape3 = Vec::with_capacity(inv_meta.shape.len() + 1);
                    shape3.push(num_experts);
                    shape3.extend_from_slice(&inv_meta.shape);
                    writer.push_tensor(
                        format!("{logical_name}.weight_scale_inv"),
                        "BF16".to_string(),
                        shape3,
                        &concat_inv,
                    )?;
                }
                for e in 0..num_experts {
                    let wk = &expert_map[&e];
                    consumed_keys.insert(wk.clone());
                    if has_all_inv {
                        consumed_keys.insert(format!(
                            "{}.weight_scale_inv",
                            wk.strip_suffix(".weight").unwrap_or(wk)
                        ));
                    }
                }
                descriptors.insert(
                    logical_name,
                    TensorDescriptor {
                        format_id: FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32(),
                        orig_dtype: "F8_E4M3".to_string(),
                        orig_shape: vec![num_experts, m_rows, k_cols],
                        flags: enc.flags,
                        source_layout: SourceLayout::Split2dExperts,
                        source_name_template: Some(format!("{layer_mlp}.experts.{{e}}.{role}.weight")),
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                encoded_count += 1;
                fused_moe_slabs += 1;
            }
            // If not strictly smaller, leave unconsumed so Phase 3 copies verbatim `Passthrough`.
        }

        // 2b. Native 3D `BF16` MTP experts (`dealignai--`).
        native_3d_bf16_mtp_keys.sort();
        for key in native_3d_bf16_mtp_keys {
            let s_idx = orig_owner[&key];
            let meta = shards[s_idx].tensors[&key].clone();
            let (e_cnt, m_rows, k_cols) = (meta.shape[0], meta.shape[1], meta.shape[2]);
            let f = open_cached_file(&mut file_cache, s_idx, &shards[s_idx].path)?;
            let raw_bytes = shards[s_idx].read_tensor_bytes_with_file(f, &key)?;
            let weights_u16 = le_bytes_to_u16_vec(&raw_bytes)?;
            let opts = Bf16EncodeOptions {
                format_id: FormatId::Bf16SubtractiveSevenOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            };
            let enc = encode_bf16_tensor(&weights_u16, e_cnt, m_rows, k_cols, &[], opts)?;
            drop(weights_u16);
            let b1_len = enc.buf1_u32.len() * 4;
            let b2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
            let b2_len = b2_words.len() * 4;
            if align_up_256(b1_len) + align_up_256(b2_len) < raw_bytes.len() {
                drop(raw_bytes);
                let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_u32);
                writer.push_tensor(
                    format!("{key}.weight_buf1_u32"),
                    "U32".to_string(),
                    vec![enc.buf1_u32.len()],
                    &b1_bytes,
                )?;
                drop(b1_bytes);
                if !b2_words.is_empty() {
                    let b2_bytes = u32_slice_to_le_bytes(b2_words);
                    writer.push_tensor(
                        format!("{key}.weight_buf2_u32"),
                        "U32".to_string(),
                        vec![b2_words.len()],
                        &b2_bytes,
                    )?;
                }
                descriptors.insert(
                    key.clone(),
                    TensorDescriptor {
                        format_id: FormatId::Bf16SubtractiveSevenOctave.as_u32(),
                        orig_dtype: "BF16".to_string(),
                        orig_shape: meta.shape,
                        flags: enc.header1.flags,
                        source_layout: SourceLayout::Native3dExperts,
                        source_name_template: None,
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                encoded_count += 1;
                fused_moe_slabs += 1;
            } else {
                writer.push_tensor(key.clone(), meta.dtype.clone(), meta.shape.clone(), &raw_bytes)?;
                descriptors.insert(key.clone(), passthrough_descriptor(&meta));
                passthrough_count += 1;
            }
            consumed_keys.insert(key);
        }

        if !writer.recorded_names().is_empty() {
            for name in writer.recorded_names() {
                out_weight_map.insert(name, out_shard_name.clone());
            }
            let mut meta = make_shard_metadata(&orig_shared_meta, &descriptors)?;
            if !stamped_first_shard {
                maybe_stamp_sampling_defaults_for_streaming(
                    in_dir,
                    &mut meta,
                    &writer,
                    original_bytes,
                )?;
                stamped_first_shard = true;
            }
            let (written, _) = writer.finish(&meta)?;
            quantized_bytes += written;
        }
    }

    file_cache.clear();

    // Collect PLE `ngram_embedding.shard_*.weight` parts + `weight_scale` for Phase 4 standalone copy.
    let mut ple_parts: BTreeMap<usize, String> = BTreeMap::new();
    let mut ple_weight_scale_key: Option<String> = None;
    for key in orig_owner.keys() {
        if let Some(pidx) = parse_ple_shard_index(key) {
            ple_parts.insert(pidx, key.clone());
            consumed_keys.insert(key.clone());
        } else if key.ends_with(".ple.ple_embedding.ngram_embedding.weight_scale") {
            ple_weight_scale_key = Some(key.clone());
            consumed_keys.insert(key.clone());
        }
    }

    // Phase 3: Dense / GDN / QSA / HC / Shared / Embed / lm_head / Vision / MTP-dense + any
    // fallback NVFP4 tensors -> `text_dense_and_vision.safetensors`.
    {
        let out_shard_name = "text_dense_and_vision.safetensors".to_string();
        let out_shard_path = out_dir.join(&out_shard_name);
        let mut writer = StreamingSafetensorsWriter::create(&out_shard_path)?;
        let mut descriptors: TensorDescriptorMap = BTreeMap::new();

        // 3a. Any ungrouped dense / non-contiguous NVFP4 projections.
        dense_nvfp4_prefixes.sort();
        for prefix in &dense_nvfp4_prefixes {
            let entry = &discovered_nvfp4[prefix];
            let wp_meta = get_meta(&entry.weight_key)?.clone();
            let ws_meta = get_meta(&entry.scale_key)?.clone();
            let wp_s = orig_owner[&entry.weight_key];
            let wp_f = open_cached_file(&mut file_cache, wp_s, &shards[wp_s].path)?;
            let wp_bytes = shards[wp_s].read_tensor_bytes_with_file(wp_f, &entry.weight_key)?;
            let ws_s = orig_owner[&entry.scale_key];
            let ws_f = open_cached_file(&mut file_cache, ws_s, &shards[ws_s].path)?;
            let ws_bytes = shards[ws_s].read_tensor_bytes_with_file(ws_f, &entry.scale_key)?;
            let gs_part = entry.global_scale_key.as_deref().unwrap_or("");
            let template = format!("{}|{}|{}", entry.weight_key, entry.scale_key, gs_part);
            let logical_name = format!("{}.weight", entry.prefix);

            if entry.is_native_3d {
                let num_experts = wp_meta.shape[0];
                let m_rows = wp_meta.shape[1];
                let k_cols = wp_meta.shape[2] * 2;
                if ws_meta.shape.len() != 3 || ws_meta.shape[0] != num_experts {
                    return Err(format!("NVFP4 native 3D scale shape mismatch at {prefix}"));
                }
                let wp_stride = m_rows * (k_cols / 2);
                let ws_stride = m_rows * (k_cols / 16);
                let gs_vec = match &entry.global_scale_key {
                    Some(gk) => read_optional_f32_scale_bits(
                        &shards,
                        &mut file_cache,
                        &orig_owner,
                        gk,
                        num_experts,
                    )?,
                    None => vec![None; num_experts],
                };
                let inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
                    .map(|e| Nvfp4ExpertRawInput {
                        weight_packed_u8: &wp_bytes[e * wp_stride..(e + 1) * wp_stride],
                        weight_scale_u8: &ws_bytes[e * ws_stride..(e + 1) * ws_stride],
                        global_scale_raw_f32_bits: gs_vec[e],
                    })
                    .collect();
                let enc = encode_nvfp4_e2m1_delta4_moe_3d_slab(
                    &inputs,
                    m_rows,
                    k_cols,
                    entry.is_direct_global_scale,
                )?;
                let b1_bytes = u32_slice_to_le_bytes(&enc.weight_buf1_u32);
                let b2_bytes = u32_slice_to_le_bytes(&enc.weight_buf2_u32);
                writer.push_tensor(
                    format!("{logical_name}.weight_buf1_u32"),
                    "U32".to_string(),
                    vec![enc.weight_buf1_u32.len()],
                    &b1_bytes,
                )?;
                writer.push_tensor(
                    format!("{logical_name}.weight_buf2_u32"),
                    "U32".to_string(),
                    vec![enc.weight_buf2_u32.len()],
                    &b2_bytes,
                )?;
                descriptors.insert(
                    logical_name,
                    TensorDescriptor {
                        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
                        orig_dtype: "NVFP4".to_string(),
                        orig_shape: vec![num_experts, m_rows, k_cols],
                        flags: enc.header1.flags,
                        source_layout: SourceLayout::Native3dExperts,
                        source_name_template: Some(template),
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                fused_moe_slabs += 1;
            } else {
                let m_rows = wp_meta.shape[0];
                let k_cols = wp_meta.shape[1] * 2;
                let gs_bits = match &entry.global_scale_key {
                    Some(gk) => read_optional_f32_scale_bits(
                        &shards,
                        &mut file_cache,
                        &orig_owner,
                        gk,
                        1,
                    )?[0],
                    None => None,
                };
                let enc = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
                    &wp_bytes,
                    &ws_bytes,
                    m_rows,
                    k_cols,
                    gs_bits,
                    entry.is_direct_global_scale,
                )?;
                let b1_bytes = u32_slice_to_le_bytes(&enc.weight_buf1_u32);
                let b2_bytes = u32_slice_to_le_bytes(&enc.weight_buf2_u32);
                writer.push_tensor(
                    format!("{logical_name}.weight_buf1_u32"),
                    "U32".to_string(),
                    vec![enc.weight_buf1_u32.len()],
                    &b1_bytes,
                )?;
                writer.push_tensor(
                    format!("{logical_name}.weight_buf2_u32"),
                    "U32".to_string(),
                    vec![enc.weight_buf2_u32.len()],
                    &b2_bytes,
                )?;
                descriptors.insert(
                    logical_name,
                    TensorDescriptor {
                        format_id: FormatId::Nvfp4E2M1Delta4Scales.as_u32(),
                        orig_dtype: "NVFP4".to_string(),
                        orig_shape: vec![m_rows, k_cols],
                        flags: enc.header1.flags,
                        source_layout: SourceLayout::Dense2d,
                        source_name_template: Some(template),
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
            }
            encoded_count += 1;
        }

        // 3b. All remaining tensors (dense BF16/F16, vision Conv3d, depthwise Conv1d Passthrough, 1D, I64).
        let remaining_keys: Vec<String> = orig_owner
            .keys()
            .filter(|k| !consumed_keys.contains(*k))
            .cloned()
            .collect();
        for name in remaining_keys {
            let s_idx = orig_owner[&name];
            let meta = shards[s_idx].tensors[&name].clone();
            let conv_info = if matches!(meta.dtype.as_str(), "BF16" | "F16") {
                classify_conv_lowering(&name, &meta.shape)
            } else {
                None
            };
            let is_conv = conv_info.is_some();
            let target_layout = conv_info
                .map(|(m, k, layout)| (1usize, m, k, layout))
                .or_else(|| {
                    if matches!(meta.dtype.as_str(), "BF16" | "F16") {
                        match meta.shape.as_slice() {
                            &[m, k] if m > 0 && k > 0 => Some((1usize, m, k, SourceLayout::Dense2d)),
                            &[e, m, k]
                                if e >= 2
                                    && m > 0
                                    && k > 0
                                    && is_native_3d_moe_tensor(&name) =>
                            {
                                Some((e, m, k, SourceLayout::Native3dExperts))
                            }
                            _ => None,
                        }
                    } else {
                        None
                    }
                });

            let f = open_cached_file(&mut file_cache, s_idx, &shards[s_idx].path)?;
            if let Some((num_experts, m_rows, k_cols, source_layout)) = target_layout {
                let raw_bytes = shards[s_idx].read_tensor_bytes_with_file(f, &name)?;
                if raw_bytes.len() >= 4096 {
                    let is_head = name == "lm_head.weight" || name.ends_with(".lm_head.weight");
                    let weights_u16 = le_bytes_to_u16_vec(&raw_bytes)?;
                    let (bf16_opts, enc) = if meta.dtype == "F16" {
                        let opts = Bf16EncodeOptions {
                            format_id: FormatId::Fp16SubtractiveFourOctave,
                            has_o1_row_offsets: false,
                            plane_a_is_8bit: false,
                            emit_funnel_norms: false,
                            has_column_shift: false,
                        };
                        let enc =
                            encode_bf16_tensor(&weights_u16, num_experts, m_rows, k_cols, &[], opts)?;
                        (opts, enc)
                    } else if num_experts > 1 {
                        let opts = Bf16EncodeOptions {
                            format_id: FormatId::Bf16SubtractiveSevenOctave,
                            has_o1_row_offsets: false,
                            plane_a_is_8bit: false,
                            emit_funnel_norms: false,
                            has_column_shift: false,
                        };
                        let enc =
                            encode_bf16_tensor(&weights_u16, num_experts, m_rows, k_cols, &[], opts)?;
                        (opts, enc)
                    } else if is_head && m_rows >= 8192 {
                        let opts = Bf16EncodeOptions {
                            format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                            has_o1_row_offsets: true,
                            plane_a_is_8bit: true,
                            emit_funnel_norms: true,
                            has_column_shift: false,
                        };
                        let enc = encode_bf16_tensor(&weights_u16, 1, m_rows, k_cols, &[], opts)?;
                        (opts, enc)
                    } else {
                        // All non-head 2D/lowered-conv BF16 tensors use Format 10
                        // (`Bf16SubtractiveSevenOctave`) directly (matching `fp8_seven_octave` and
                        // `quantize_model.rs:1965`), avoiding slow Format 2 `flags=0x5` Karatsuba
                        // fallback and enabling Mode-A Draft + `dual_window_coop` Verify.
                        let opts_fmt10 = Bf16EncodeOptions {
                            format_id: FormatId::Bf16SubtractiveSevenOctave,
                            has_o1_row_offsets: false,
                            plane_a_is_8bit: false,
                            emit_funnel_norms: false,
                            has_column_shift: false,
                        };
                        let enc_fmt10 =
                            encode_bf16_tensor(&weights_u16, 1, m_rows, k_cols, &[], opts_fmt10)?;
                        (opts_fmt10, enc_fmt10)
                    };
                    drop(weights_u16);
                    let b1_len = enc.buf1_u32.len() * 4;
                    let b2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
                    let b2_len = b2_words.len() * 4;
                    if align_up_256(b1_len) + align_up_256(b2_len) < raw_bytes.len() {
                        drop(raw_bytes);
                        let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_u32);
                        writer.push_tensor(
                            format!("{name}.weight_buf1_u32"),
                            "U32".to_string(),
                            vec![enc.buf1_u32.len()],
                            &b1_bytes,
                        )?;
                        if !b2_words.is_empty() {
                            let b2_bytes = u32_slice_to_le_bytes(b2_words);
                            writer.push_tensor(
                                format!("{name}.weight_buf2_u32"),
                                "U32".to_string(),
                                vec![b2_words.len()],
                                &b2_bytes,
                            )?;
                        }
                        descriptors.insert(
                            name.clone(),
                            TensorDescriptor {
                                format_id: bf16_opts.format_id.as_u32(),
                                orig_dtype: meta.dtype.clone(),
                                orig_shape: meta.shape.clone(),
                                flags: enc.header1.flags,
                                source_layout,
                                source_name_template: None,
                                shared_column_shift_ref: None,
                                paired_perm_group: None,
                                tied_target_ref: None,
                            },
                        );
                        encoded_count += 1;
                        if is_conv {
                            conv_lowered_count += 1;
                        }
                        continue;
                    }
                }
                writer.push_tensor(name.clone(), meta.dtype.clone(), meta.shape.clone(), &raw_bytes)?;
                descriptors.insert(name.clone(), passthrough_descriptor(&meta));
                passthrough_count += 1;
                continue;
            }

            // Pure streaming copy for verbatim `Passthrough` tensors (`0` full-tensor allocation).
            writer.push_tensor_from_index(&shards[s_idx], f, &name, name.clone())?;
            descriptors.insert(name.clone(), passthrough_descriptor(&meta));
            passthrough_count += 1;
        }

        if !writer.recorded_names().is_empty() {
            for name in writer.recorded_names() {
                out_weight_map.insert(name, out_shard_name.clone());
            }
            let mut meta = make_shard_metadata(&orig_shared_meta, &descriptors)?;
            if !stamped_first_shard {
                maybe_stamp_sampling_defaults_for_streaming(
                    in_dir,
                    &mut meta,
                    &writer,
                    original_bytes,
                )?;
            }
            let (written, _) = writer.finish(&meta)?;
            quantized_bytes += written;
        }
    }

    file_cache.clear();

    // Phase 4: Standalone raw `PLE` `Passthrough` shards (`0` symlinks, `16 MiB` streaming chunks)
    // + self-contained `ple_manifest.json` referencing ONLY relative files inside `out_dir`.
    if !ple_parts.is_empty() {
        let ordered_parts: Vec<(usize, String)> = ple_parts.into_iter().collect();
        let mut manifest_parts: Vec<Value> = Vec::with_capacity(ordered_parts.len());
        let mut total_ple_bytes = 0u64;
        let mut rows_per_part = 0usize;
        let mut row_bytes = 0usize;
        let mut weight_scale_shard = String::new();
        let mut weight_scale_bf16_u16 = 0u16;

        let num_groups = (ordered_parts.len() + PLE_PARTS_PER_OUTPUT_SHARD - 1)
            / PLE_PARTS_PER_OUTPUT_SHARD;
        // Write independent `ple_ngram_XX.safetensors` shards in parallel (bounded 16 MiB chunk/group,
        // 100% standalone zero-symlink output, deterministic merge order by `group_idx`).
        let group_results: Vec<(
            String,
            Vec<String>,
            usize,
            u64,
            usize,
            usize,
            usize,
            String,
            u16,
            Vec<Value>,
        )> = (0..num_groups)
            .into_par_iter()
            .map(|group_idx| {
                let start = group_idx * PLE_PARTS_PER_OUTPUT_SHARD;
                let end = (start + PLE_PARTS_PER_OUTPUT_SHARD).min(ordered_parts.len());
                let shard_name = format!("ple_ngram_{group_idx:02}.safetensors");
                let shard_path = out_dir.join(&shard_name);
                let mut writer = StreamingSafetensorsWriter::create(&shard_path)?;
                let mut descriptors: TensorDescriptorMap = BTreeMap::new();
                let mut part_records: Vec<(usize, String, Vec<usize>, usize)> = Vec::new();
                let mut local_files: BTreeMap<usize, File> = BTreeMap::new();
                let mut grp_ple_bytes = 0u64;
                let mut grp_passthrough = 0usize;
                let mut grp_rows_per_part = 0usize;
                let mut grp_row_bytes = 0usize;
                let mut grp_scale_shard = String::new();
                let mut grp_scale_u16 = 0u16;

                for &(pidx, ref key) in &ordered_parts[start..end] {
                    let s_idx = orig_owner[key];
                    let meta = shards[s_idx].tensors[key].clone();
                    if grp_rows_per_part == 0 && meta.shape.len() == 2 {
                        grp_rows_per_part = meta.shape[0];
                        grp_row_bytes = meta.shape[1];
                    }
                    let f = open_cached_file(&mut local_files, s_idx, &shards[s_idx].path)?;
                    let len = writer.push_tensor_from_index(&shards[s_idx], f, key, key.clone())?;
                    descriptors.insert(key.clone(), passthrough_descriptor(&meta));
                    part_records.push((pidx, key.clone(), meta.shape, len));
                    grp_ple_bytes += len as u64;
                    grp_passthrough += 1;
                }

                // Place `weight_scale` BF16 scalar in the final PLE shard.
                if group_idx + 1 == num_groups {
                    if let Some(ref ws_key) = ple_weight_scale_key {
                        let s_idx = orig_owner[ws_key];
                        let meta = shards[s_idx].tensors[ws_key].clone();
                        let f = open_cached_file(&mut local_files, s_idx, &shards[s_idx].path)?;
                        let bytes = shards[s_idx].read_tensor_bytes_with_file(f, ws_key)?;
                        if bytes.len() == 2 {
                            grp_scale_u16 = u16::from_le_bytes([bytes[0], bytes[1]]);
                        }
                        writer.push_tensor(ws_key.clone(), meta.dtype.clone(), meta.shape.clone(), &bytes)?;
                        descriptors.insert(ws_key.clone(), passthrough_descriptor(&meta));
                        grp_scale_shard = shard_name.clone();
                        grp_passthrough += 1;
                    }
                }

                let names = writer.recorded_names();
                let empty_meta = BTreeMap::new();
                let meta = make_shard_metadata(&empty_meta, &descriptors)?;
                let (written, _) = writer.finish(&meta)?;
                let finalized = SafetensorsHeaderIndex::open_header_only(&shard_path)?;
                let mut grp_manifest_parts = Vec::with_capacity(part_records.len());
                for (pidx, key, shape, len) in part_records {
                    let entry = &finalized.tensors[&key];
                    let abs_off = (finalized.payload_offset as u64) + (entry.data_offsets[0] as u64);
                    grp_manifest_parts.push(json!({
                        "part_idx": pidx,
                        "tensor_name": key,
                        "shard_file": shard_name,
                        "data_file_offset": abs_off,
                        "byte_len": len,
                        "shape": shape,
                    }));
                }

                Ok((
                    shard_name,
                    names,
                    written,
                    grp_ple_bytes,
                    grp_passthrough,
                    grp_rows_per_part,
                    grp_row_bytes,
                    grp_scale_shard,
                    grp_scale_u16,
                    grp_manifest_parts,
                ))
            })
            .collect::<Result<Vec<_>, String>>()?;

        for (
            shard_name,
            names,
            written,
            grp_ple_bytes,
            grp_passthrough,
            grp_rows_per_part,
            grp_row_bytes,
            grp_scale_shard,
            grp_scale_u16,
            grp_manifest_parts,
        ) in group_results
        {
            for name in names {
                out_weight_map.insert(name, shard_name.clone());
            }
            quantized_bytes += written;
            total_ple_bytes += grp_ple_bytes;
            passthrough_count += grp_passthrough;
            if rows_per_part == 0 && grp_rows_per_part != 0 {
                rows_per_part = grp_rows_per_part;
                row_bytes = grp_row_bytes;
            }
            if !grp_scale_shard.is_empty() {
                weight_scale_shard = grp_scale_shard;
                weight_scale_bf16_u16 = grp_scale_u16;
            }
            manifest_parts.extend(grp_manifest_parts);
        }

        let ple_manifest = json!({
            "schema_version": 1,
            "standalone": true,
            "layer_idx": 1,
            "dtype": "F8_E4M3",
            "row_bytes": row_bytes,
            "rows_per_part": rows_per_part,
            "num_parts": manifest_parts.len(),
            "total_raw_bytes": total_ple_bytes,
            "weight_scale_key": ple_weight_scale_key,
            "weight_scale_shard": weight_scale_shard,
            "weight_scale_bf16_u16": weight_scale_bf16_u16,
            "weight_scale_bf16_hex": format!("0x{weight_scale_bf16_u16:04X}"),
            "parts": manifest_parts,
        });
        let manifest_path = out_dir.join("ple_manifest.json");
        std::fs::write(
            &manifest_path,
            serde_json::to_vec_pretty(&ple_manifest)
                .map_err(|e| format!("Failed serializing ple_manifest.json: {e}"))?,
        )
        .map_err(|e| format!("Failed writing {}: {e}", manifest_path.display()))?;
    }

    // Write fresh `model.safetensors.index.json` matching the emitted standalone output shards.
    let new_index = json!({
        "metadata": {
            "total_size": quantized_bytes,
            "codec_family": CODEC_FAMILY,
            "codec_schema_version": CODEC_SCHEMA_VERSION,
        },
        "weight_map": out_weight_map,
    });
    let new_index_path = out_dir.join("model.safetensors.index.json");
    std::fs::write(
        &new_index_path,
        serde_json::to_vec_pretty(&new_index)
            .map_err(|e| format!("Failed serializing model.safetensors.index.json: {e}"))?,
    )
    .map_err(|e| format!("Failed writing {}: {e}", new_index_path.display()))?;

    Ok(QuantizeSummary {
        original_bytes,
        quantized_bytes,
        encoded_count,
        passthrough_count,
        fused_moe_slabs,
        conv_lowered_count,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::safetensors_io::{encode_aligned_safetensors_bytes, OutputTensor};
    use crate::next_gen_codec::verify_lossless::verify_quantized_dir;

    #[test]
    fn streaming_multishard_split_expert_conv1d_mtp_and_standalone_ple_roundtrip() {
        let base = std::path::PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_qwen4impl_s1_{}",
            std::process::id()
        ));
        let in_dir = base.join("orig");
        let out_dir = base.join("quant");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&in_dir).expect("create orig dir");

        let (m, k) = (16usize, 64usize);
        let wp_len = m * (k / 2);
        let ws_len = m * (k / 16);
        let wp0: Vec<u8> = (0..wp_len).map(|i| ((i * 37 + 11) & 0xFF) as u8).collect();
        let ws0: Vec<u8> = (0..ws_len).map(|i| 0x38u8 + ((i % 3) as u8)).collect();
        let wp1: Vec<u8> = (0..wp_len).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let ws1: Vec<u8> = (0..ws_len).map(|i| 0x34u8 + ((i % 2) as u8)).collect();
        let s2_0 = 0x3D80_0000u32.to_le_bytes().to_vec();
        let s2_1 = 0x3DC0_0000u32.to_le_bytes().to_vec();
        let is_0 = 0x3C00_0000u32.to_le_bytes().to_vec();
        let is_1 = 0x3C40_0000u32.to_le_bytes().to_vec();

        // Depthwise Conv1d [32, 1, 4] must remain verbatim Passthrough.
        let conv_bytes: Vec<u8> = (0..(32 * 4 * 2)).map(|i| (i & 0xFF) as u8).collect();
        // Low-entropy compressible BF16 dense matrix.
        let mut dense_bytes = Vec::with_capacity(64 * 128 * 2);
        for i in 0..(64 * 128) {
            let bits: u16 = (((i * 3) & 1) as u16) << 15
                | ((124u16 + ((i % 3) as u16)) << 7)
                | ((i * 7) & 0x7F) as u16;
            dense_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        // Native 3D BF16 MTP experts (dealignai-- style).
        let mut mtp_3d_bytes = Vec::with_capacity(2 * 32 * 128 * 2);
        for i in 0..(2 * 32 * 128) {
            let bits: u16 = (((i * 5) & 1) as u16) << 15
                | ((123u16 + ((i % 4) as u16)) << 7)
                | ((i * 11) & 0x7F) as u16;
            mtp_3d_bytes.extend_from_slice(&bits.to_le_bytes());
        }
        // Raw PLE shard_0 + BF16 weight_scale 0x3951.
        let ple_bytes: Vec<u8> = (0..(16 * 160)).map(|i| ((i * 29 + 3) & 0x7E) as u8).collect();
        let ple_scale = 0x3951u16.to_le_bytes().to_vec();

        // Split expert 1 across shard 0 (weight) and shard 1 (weight_scale, weight_scale_2, input_scale)!
        let shard0 = vec![
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.weight".into(),
                dtype: "U8".into(),
                shape: vec![m, k / 2],
                data: wp0,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale".into(),
                dtype: "F8_E4M3".into(),
                shape: vec![m, k / 16],
                data: ws0,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_2".into(),
                dtype: "F32".into(),
                shape: vec![],
                data: s2_0,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.0.gate_proj.input_scale".into(),
                dtype: "F32".into(),
                shape: vec![],
                data: is_0,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.1.gate_proj.weight".into(),
                dtype: "U8".into(),
                shape: vec![m, k / 2],
                data: wp1,
            },
            OutputTensor {
                name: "model.language_model.layers.0.linear_attn.conv1d.weight".into(),
                dtype: "BF16".into(),
                shape: vec![32, 1, 4],
                data: conv_bytes,
            },
        ];
        let shard1 = vec![
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale".into(),
                dtype: "F8_E4M3".into(),
                shape: vec![m, k / 16],
                data: ws1,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.1.gate_proj.weight_scale_2".into(),
                dtype: "F32".into(),
                shape: vec![],
                data: s2_1,
            },
            OutputTensor {
                name: "model.language_model.layers.0.mlp.experts.1.gate_proj.input_scale".into(),
                dtype: "F32".into(),
                shape: vec![],
                data: is_1,
            },
            OutputTensor {
                name: "model.language_model.layers.0.self_attn.k_proj.weight".into(),
                dtype: "BF16".into(),
                shape: vec![64, 128],
                data: dense_bytes,
            },
            OutputTensor {
                name: "mtp.layers.0.mlp.experts.down_proj".into(),
                dtype: "BF16".into(),
                shape: vec![2, 32, 128],
                data: mtp_3d_bytes,
            },
            OutputTensor {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight".into(),
                dtype: "F8_E4M3".into(),
                shape: vec![16, 160],
                data: ple_bytes.clone(),
            },
            OutputTensor {
                name: "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight_scale".into(),
                dtype: "BF16".into(),
                shape: vec![1],
                data: ple_scale,
            },
        ];

        std::fs::write(
            in_dir.join("model-00001-of-00002.safetensors"),
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &shard0).unwrap(),
        )
        .unwrap();
        std::fs::write(
            in_dir.join("model-00002-of-00002.safetensors"),
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &shard1).unwrap(),
        )
        .unwrap();

        let summary = quantize_nvfp4_checkpoint_streaming(&in_dir, &out_dir).expect("streaming quant");
        assert!(summary.fused_moe_slabs >= 2, "expected fused NVFP4 + native 3D MTP slabs");
        assert_eq!(summary.conv_lowered_count, 0, "depthwise conv1d must NOT be lowered");

        // Verify standalone PLE manifest points to a local shard file inside `out_dir` (no symlinks).
        let ple_manifest_text =
            std::fs::read_to_string(out_dir.join("ple_manifest.json")).expect("read ple_manifest");
        let ple_manifest: Value = serde_json::from_str(&ple_manifest_text).unwrap();
        assert_eq!(ple_manifest["standalone"], true);
        let shard_file = ple_manifest["parts"][0]["shard_file"].as_str().unwrap();
        let data_off = ple_manifest["parts"][0]["data_file_offset"].as_u64().unwrap();
        let ple_shard_path = out_dir.join(shard_file);
        assert!(ple_shard_path.is_file());
        assert!(!std::fs::symlink_metadata(&ple_shard_path).unwrap().file_type().is_symlink());
        let mut read_back = vec![0u8; ple_bytes.len()];
        let f = File::open(&ple_shard_path).unwrap();
        crate::common::positioned_io::read_exact_at(&f, data_off, &mut read_back).unwrap();
        assert_eq!(read_back, ple_bytes);

        // Full bit-exact directory verification via header-only streaming verifier.
        let report = verify_quantized_dir(&in_dir, &out_dir).expect("verify quantized dir");
        assert!(
            report.outcome_lossless_match,
            "verify mismatches: {:?}",
            report.mismatches
        );
        assert!(report.aligned_256_ok);
        assert_eq!(report.total_original_tensors, 13);

        // Confirm `experts_layer_00.safetensors` coalesced `.input_scale` [2] tensor.
        let l0 = SafetensorsHeaderIndex::open_header_only(&out_dir.join("experts_layer_00.safetensors"))
            .expect("open experts_layer_00");
        assert!(l0
            .tensors
            .contains_key("model.language_model.layers.0.mlp.gate_proj.moe_3d_slab.input_scale"));

        // Confirm `conv1d.weight` stayed Passthrough in `text_dense_and_vision.safetensors`.
        let dense = SafetensorsHeaderIndex::open_header_only(
            &out_dir.join("text_dense_and_vision.safetensors"),
        )
        .expect("open text_dense_and_vision");
        assert!(dense
            .tensors
            .contains_key("model.language_model.layers.0.linear_attn.conv1d.weight"));

        let _ = std::fs::remove_dir_all(&base);
    }

    #[test]
    fn streaming_nvidia_style_fp8_mtp_weight_scale_inv_sidecar_roundtrip() {
        let base = std::path::PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_qwen4impl_s1_fp8_{}",
            std::process::id()
        ));
        let in_dir = base.join("orig");
        let out_dir = base.join("quant");
        let _ = std::fs::remove_dir_all(&base);
        std::fs::create_dir_all(&in_dir).expect("create orig dir");

        // Compressible F8_E4M3 [128, 256] (so FormatId 14 strictly shrinks) + BF16 weight_scale_inv [1, 2].
        let (m, k) = (128usize, 256usize);
        let mut tensors = Vec::new();
        for e in 0..2usize {
            let fp8: Vec<u8> = (0..(m * k))
                .map(|i| {
                    let sign = ((i + e) & 1) as u8;
                    let exp = 7u8 + (((i * 3 + e) % 4) as u8);
                    let mant = ((i * 5 + e) & 7) as u8;
                    (sign << 7) | (exp << 3) | mant
                })
                .collect();
            let mut inv = Vec::with_capacity(4);
            inv.extend_from_slice(&(0x3A00u16 + e as u16).to_le_bytes());
            inv.extend_from_slice(&(0x3B00u16 + e as u16).to_le_bytes());
            tensors.push(OutputTensor {
                name: format!("mtp.layers.0.mlp.experts.{e}.gate_proj.weight"),
                dtype: "F8_E4M3".into(),
                shape: vec![m, k],
                data: fp8,
            });
            tensors.push(OutputTensor {
                name: format!("mtp.layers.0.mlp.experts.{e}.gate_proj.weight_scale_inv"),
                dtype: "BF16".into(),
                shape: vec![1, 2],
                data: inv,
            });
        }
        std::fs::write(
            in_dir.join("model-fp8-mtp-ple.safetensors"),
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
        )
        .unwrap();

        let summary = quantize_nvfp4_checkpoint_streaming(&in_dir, &out_dir).expect("quantize fp8 mtp");
        assert_eq!(summary.fused_moe_slabs, 1);
        let mtp = SafetensorsHeaderIndex::open_header_only(&out_dir.join("mtp_experts.safetensors"))
            .expect("open mtp_experts");
        assert!(mtp
            .tensors
            .contains_key("mtp.layers.0.mlp.gate_proj.moe_3d_slab.weight_scale_inv"));
        assert_eq!(
            mtp.tensors["mtp.layers.0.mlp.gate_proj.moe_3d_slab.weight_scale_inv"].shape,
            vec![2, 1, 2]
        );
        let report = verify_quantized_dir(&in_dir, &out_dir).expect("verify fp8 mtp");
        assert!(
            report.outcome_lossless_match,
            "fp8 mtp mismatches: {:?}",
            report.mismatches
        );
        assert!(report.quantized_bytes < report.original_bytes);
        assert_eq!(report.total_original_tensors, 4);

        let _ = std::fs::remove_dir_all(&base);
    }
}
