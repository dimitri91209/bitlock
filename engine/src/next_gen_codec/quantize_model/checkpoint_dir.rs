// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single-file and multi-shard checkpoint directory quantizers (BF16, FP16, FP32).
//!
//! Handles streaming multi-shard `.safetensors` directory orchestration, cross-shard
//! split-2D MoE expert colocation, `model.safetensors.index.json` weight-map rewrites,
//! and passthrough copying of non-weight checkpoint metadata files.
//!
//! Used by: `crate::next_gen_codec::quantize_model`, `crate::cli::commands_quantize`.
//! Calls: `super::{quantize_loaded_safetensors_to_parts, QuantizeConfig, QuantizeSummary}`,
//!        `crate::next_gen_codec::safetensors_io`.

use super::tensor_groups::CANONICAL_TIED_PAIRS;
use super::{
    quantize_loaded_safetensors_to_parts, ModelArchHints, QuantizeConfig, QuantizeSummary,
    SpeculativeMode,
};
use crate::next_gen_codec::safetensors_io::{
    write_aligned_safetensors, LoadedSafetensors, SafetensorsHeaderIndex,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Quantize a single `.safetensors` file on disk to a `256 B`-aligned `lossless_dyadic_integer_v1` file
/// using zero-copy `mmap` reading and streaming `BufWriter` output (`D-14`).
pub fn quantize_bf16_safetensors_file(
    input_path: &Path,
    output_path: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    let loaded = LoadedSafetensors::open(input_path)?;
    let (out_meta, output_tensors, mut summary) = quantize_loaded_safetensors_to_parts(&loaded, cfg)?;
    let written = write_aligned_safetensors(output_path, &out_meta, &output_tensors)?;
    summary.quantized_bytes = written;
    Ok(summary)
}

/// Quantize a single `FP16` `.safetensors` file on disk to a `256 B`-aligned
/// `lossless_dyadic_integer_v1` file (`FormatId::Fp16SubtractiveFourOctave = 11`).
pub fn quantize_fp16_safetensors_file(
    input_path: &Path,
    output_path: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    let mut fp16_cfg = cfg.clone();
    fp16_cfg.speculative_mode = SpeculativeMode::SubtractiveFourOctave;
    quantize_bf16_safetensors_file(input_path, output_path, &fp16_cfg)
}

/// Quantize a full `FP16` checkpoint directory (`FormatId::Fp16SubtractiveFourOctave = 11`),
/// copying non-weight config/tokenizer files and preserving `U8`/1D tensors verbatim.
pub fn quantize_fp16_checkpoint_dir(
    input_dir: &Path,
    output_dir: &Path,
    mut cfg: QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    cfg.speculative_mode = SpeculativeMode::SubtractiveFourOctave;
    quantize_bf16_checkpoint_dir(input_dir, output_dir, cfg)
}

/// Quantize a single `FP32` `.safetensors` file on disk to a `256 B`-aligned
/// `lossless_dyadic_integer_v1` file (`FormatId::Fp32SevenOctaveSplitDraft = 12`).
pub fn quantize_fp32_safetensors_file(
    input_path: &Path,
    output_path: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    let mut fp32_cfg = cfg.clone();
    fp32_cfg.speculative_mode = SpeculativeMode::SevenOctaveSplitDraftFp32;
    quantize_bf16_safetensors_file(input_path, output_path, &fp32_cfg)
}

/// Quantize a full `FP32` checkpoint directory (`FormatId::Fp32SevenOctaveSplitDraft = 12`),
/// copying non-weight config/tokenizer files and preserving `U8`/1D tensors verbatim.
pub fn quantize_fp32_checkpoint_dir(
    input_dir: &Path,
    output_dir: &Path,
    mut cfg: QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    cfg.speculative_mode = SpeculativeMode::SevenOctaveSplitDraftFp32;
    quantize_bf16_checkpoint_dir(input_dir, output_dir, cfg)
}

/// Quantize a full checkpoint directory (single-shard or multi-shard `model.safetensors.index.json`),
/// copying non-weight config/tokenizer files and updating `model.safetensors.index.json` if sharded.
pub fn quantize_bf16_checkpoint_dir(
    input_dir: &Path,
    output_dir: &Path,
    mut cfg: QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create {}: {}", output_dir.display(), e))?;
    let config_json = input_dir.join("config.json");
    if config_json.exists() {
        cfg.arch_hints = ModelArchHints::from_config_json(&config_json);
    }

    // Copy small metadata/config/tokenizer files verbatim.
    let entries = std::fs::read_dir(input_dir)
        .map_err(|e| format!("Failed to read dir {}: {}", input_dir.display(), e))?;
    let mut shard_files = Vec::new();
    for entry in entries {
        let entry = entry.map_err(|e| format!("Dir entry error: {}", e))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".safetensors") {
            shard_files.push(fname);
        } else if fname != "model.safetensors.index.json" {
            let _ = std::fs::copy(&path, output_dir.join(&fname));
        }
    }
    shard_files.sort();
    if shard_files.is_empty() {
        return Err(format!("No .safetensors files found in {}", input_dir.display()));
    }

    // Phase 1: Build lightweight header-only cross-shard index (`0` full-shard RAM load)
    // to resolve tied heads and colocate cross-shard paired/MoE families globally (`D-08`).
    let mut indices: Vec<SafetensorsHeaderIndex> = Vec::with_capacity(shard_files.len());
    let mut tensor_owner: BTreeMap<String, usize> = BTreeMap::new();
    for (s_idx, shard) in shard_files.iter().enumerate() {
        let idx = SafetensorsHeaderIndex::open_header_only(&input_dir.join(shard))?;
        for tname in idx.tensors.keys() {
            tensor_owner.insert(tname.clone(), s_idx);
        }
        indices.push(idx);
    }

    let mut shard_imports: Vec<Vec<(String, usize)>> = vec![Vec::new(); shard_files.len()];
    let mut shard_exports: Vec<BTreeSet<String>> = vec![BTreeSet::new(); shard_files.len()];
    let mut relocated: BTreeSet<String> = BTreeSet::new();

    if shard_files.len() > 1 {
        let mut schedule_colocate = |keys: &[String], anchor_shard: usize| {
            for k in keys {
                if let Some(&src) = tensor_owner.get(k) {
                    if src != anchor_shard && relocated.insert(k.clone()) {
                        shard_exports[src].insert(k.clone());
                        shard_imports[anchor_shard].push((k.clone(), src));
                    }
                }
            }
        };

        // 1a. Global tied (embed_tokens <-> lm_head) resolution across shards.
        for &(ek, hk) in CANONICAL_TIED_PAIRS {
            if let (Some(&se), Some(&sh)) = (tensor_owner.get(ek), tensor_owner.get(hk)) {
                if se != sh {
                    let e_bytes = indices[se].read_tensor_bytes(ek)?;
                    let h_bytes = indices[sh].read_tensor_bytes(hk)?;
                    if e_bytes == h_bytes {
                        schedule_colocate(&[hk.to_string()], se);
                    }
                }
            }
        }

        // 1b. Cross-shard split-2D MoE families (colocate all experts & roles of a prefix).
        let mut moe_by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, &s_idx) in &tensor_owner {
            let meta = &indices[s_idx].tensors[name];
            if !matches!(meta.dtype.as_str(), "BF16" | "F16" | "I8")
                && !name.ends_with(".weight_scale")
            {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3
                    && parts[0].parse::<usize>().is_ok()
                    && matches!(parts[2], "weight" | "bias" | "weight_scale")
                {
                    moe_by_prefix
                        .entry(prefix.to_string())
                        .or_default()
                        .push(name.clone());
                }
            }
        }
        for (_prefix, keys) in moe_by_prefix {
            let mut shards_used = BTreeSet::new();
            for k in &keys {
                if let Some(&s) = tensor_owner.get(k) {
                    shards_used.insert(s);
                }
            }
            if shards_used.len() > 1 {
                let anchor = *shards_used.iter().next().unwrap();
                schedule_colocate(&keys, anchor);
            }
        }

        // 1c. Cross-shard dense MLP & GQA Attention groups.
        let all_global_names: Vec<String> = tensor_owner.keys().cloned().collect();
        for name in &all_global_names {
            if let Some(prefix) = name.strip_suffix(".gate_proj.weight") {
                let group = [
                    format!("{prefix}.gate_proj.weight"),
                    format!("{prefix}.up_proj.weight"),
                    format!("{prefix}.down_proj.weight"),
                    format!("{prefix}.gate_proj.bias"),
                    format!("{prefix}.up_proj.bias"),
                ];
                let present: Vec<String> = group
                    .into_iter()
                    .filter(|k| tensor_owner.contains_key(k))
                    .collect();
                let shards_used: BTreeSet<usize> =
                    present.iter().filter_map(|k| tensor_owner.get(k).copied()).collect();
                if shards_used.len() > 1 {
                    let anchor = *shards_used.iter().next().unwrap();
                    schedule_colocate(&present, anchor);
                }
            } else if let Some(prefix) = name.strip_suffix(".q_proj.weight") {
                let group = [
                    format!("{prefix}.q_proj.weight"),
                    format!("{prefix}.k_proj.weight"),
                    format!("{prefix}.v_proj.weight"),
                    format!("{prefix}.o_proj.weight"),
                    format!("{prefix}.v_proj.bias"),
                ];
                let present: Vec<String> = group
                    .into_iter()
                    .filter(|k| tensor_owner.contains_key(k))
                    .collect();
                let shards_used: BTreeSet<usize> =
                    present.iter().filter_map(|k| tensor_owner.get(k).copied()).collect();
                if shards_used.len() > 1 {
                    let anchor = *shards_used.iter().next().unwrap();
                    schedule_colocate(&present, anchor);
                }
            }
        }
    }

    let mut total_summary = QuantizeSummary {
        original_bytes: 0,
        quantized_bytes: 0,
        encoded_count: 0,
        passthrough_count: 0,
        fused_moe_slabs: 0,
        conv_lowered_count: 0,
    };

    let mut new_weight_map: BTreeMap<String, String> = BTreeMap::new();
    for (s_idx, shard) in shard_files.iter().enumerate() {
        let in_p = input_dir.join(shard);
        let out_p = output_dir.join(shard);
        let mut loaded = LoadedSafetensors::open(&in_p)?;
        let true_orig_shard_bytes = indices[s_idx].file_len;

        for exp_k in &shard_exports[s_idx] {
            loaded.remove_tensor(exp_k);
        }
        for (imp_k, from_s) in &shard_imports[s_idx] {
            let meta = indices[*from_s].tensors[imp_k].clone();
            let bytes = indices[*from_s].read_tensor_bytes(imp_k)?;
            loaded.import_tensor(imp_k.clone(), meta.dtype, meta.shape, &bytes);
        }

        // Only allow TiedEmbedOnly if the corresponding head key does NOT exist globally in any shard.
        let mut shard_cfg = cfg.clone();
        if shard_cfg.arch_hints.tie_word_embeddings {
            for &(ek, hk) in CANONICAL_TIED_PAIRS {
                if loaded.tensors.contains_key(ek)
                    && !loaded.tensors.contains_key(hk)
                    && tensor_owner.contains_key(hk)
                {
                    // Head existed globally in another shard with different bytes (untied).
                    shard_cfg.arch_hints.tie_word_embeddings = false;
                }
            }
        }

        let (out_meta, output_tensors, mut summary) =
            quantize_loaded_safetensors_to_parts(&loaded, &shard_cfg)?;
        let written = write_aligned_safetensors(&out_p, &out_meta, &output_tensors)?;
        summary.quantized_bytes = written;

        for t in &output_tensors {
            new_weight_map.insert(t.name.clone(), shard.clone());
        }
        total_summary.original_bytes += true_orig_shard_bytes;
        total_summary.quantized_bytes += summary.quantized_bytes;
        total_summary.encoded_count += summary.encoded_count;
        total_summary.passthrough_count += summary.passthrough_count;
        total_summary.fused_moe_slabs += summary.fused_moe_slabs;
        total_summary.conv_lowered_count += summary.conv_lowered_count;
    }

    if shard_files.len() > 1 || input_dir.join("model.safetensors.index.json").exists() {
        let index_obj = serde_json::json!({
            "metadata": {
                "total_size": total_summary.quantized_bytes,
                "codec_family": "lossless_dyadic_integer_v1"
            },
            "weight_map": new_weight_map
        });
        let index_bytes = serde_json::to_vec_pretty(&index_obj)
            .map_err(|e| format!("Failed to serialize index.json: {}", e))?;
        std::fs::write(output_dir.join("model.safetensors.index.json"), index_bytes)
            .map_err(|e| format!("Failed to write index.json: {}", e))?;
    }

    Ok(total_summary)
}
