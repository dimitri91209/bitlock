// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Full offline BF16 `.safetensors` quantizer (`lossless_dyadic_integer_v1`) supporting:
//! - Mode A (`Format 1`: Split-Draft for dense hidden layers) & Mode B (`Format 2`: Direct)
//! - `3D [E, M, K]` MoE slab fusion (split-2D experts, native-3D fused `gate_up_proj` /
//!   separate `gate_proj`/`up_proj`/`down_proj`, and `shared_expert`)
//! - Multimodal `Conv1d` / `Conv2d` / `Conv3d` lossless lowering
//! - Architecture-safe paired channel sorting (`MLP`, per-expert `MoE`, `GQA`-joint `v_proj`/`o_proj`)
//!   with verify-only `verify_inv_perm_u16`
//! - Sibling-group `column_shift_u32` (`{Gate, Up}` 2-way, `{Q, K, V}` 3-way, standalone A/B)
//! - Canonical tied-embedding deduplication (`embed_tokens`, `language_model.lm_head`, `proj_out`)
//! - `16`-sub-block `lm_head` `funnel_norms_u32` (`20 B/row`) & `8+2` `PLANE_A_IS_8BIT`
//! - Mandatory `PosRat10fs` + `256 B`-aligned byte-shrink Passthrough gate (`Rule #1`)
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `bitlock` CLI `quantize`, L1/L3 tests.
//! Calls: `anchor_and_pack`, `binary_format`, `channel_copermute`, `column_shift`,
//!        `conv_lowering`, `roofline_gate`, `safetensors_io`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    align_up_256, bitnest_1r_env_enabled, ceil_div, le_bytes_to_u16_vec, pack_column_shifts_i8,
    subtractive_seven_octave_env_enabled, u16_slice_to_le_bytes, u32_slice_to_le_bytes, FormatId,
    SourceLayout, TensorDescriptor, TensorDescriptorMap, TILE_COLS,
};
use crate::next_gen_codec::channel_copermute::{
    compute_column_exponent_permutation_bf16_with_mode, compute_gqa_joint_permutations_bf16_with_mode,
    expand_gqa_head_perms, invert_permutation_u16, permute_cols_bf16, permute_rows_bf16,
    permute_vec_bf16,
};
use crate::next_gen_codec::column_shift::{
    select_qkv_three_way_shift_bf16, select_two_way_shared_shift_bf16,
    select_two_way_shared_shift_bf16_3d, QkvShiftSelection,
};
use crate::next_gen_codec::conv_lowering::classify_conv_lowering;
use crate::next_gen_codec::roofline_gate::RooflineProfile;
use crate::next_gen_codec::safetensors_io::{
    encode_aligned_safetensors_bytes, write_aligned_safetensors, LoadedSafetensors, OutputTensor,
    SafetensorsHeaderIndex,
};
use serde_json::Value;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Quantization mode for dense BF16 linear projections.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpeculativeMode {
    /// Mode A (`Format 1`): two-buffer Split-Draft on dense hidden layers (`6.51-6.60 bpw` Draft).
    ModeASplitDraft,
    /// Mode B (`Format 2`): single-buffer Direct on all layers.
    ModeBDirect,
    /// Universal strict `3`-pass Same-Sign Subtractive Radix-`128` (`Format 10`):
    /// zero `Passthrough` on `2D`/`3D` `BF16` matrices, zero `Tail16`, zero finite scalar `Row-CSR`.
    SubtractiveSevenOctave,
}

impl SpeculativeMode {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::ModeASplitDraft => "mode_a_split_draft",
            Self::ModeBDirect => "mode_b_direct",
            Self::SubtractiveSevenOctave => "subtractive_seven_octave",
        }
    }
}

/// Optional architecture hints parsed from `config.json` (used for tied heads & GQA co-perm).
#[derive(Debug, Clone, Default)]
pub struct ModelArchHints {
    pub tie_word_embeddings: bool,
    pub num_attention_heads: Option<usize>,
    pub num_key_value_heads: Option<usize>,
    pub head_dim: Option<usize>,
}

impl ModelArchHints {
    /// Parse `config.json` if present in a checkpoint directory.
    pub fn from_config_json(config_path: &Path) -> Self {
        let Ok(text) = std::fs::read_to_string(config_path) else {
            return Self::default();
        };
        let Ok(root) = serde_json::from_str::<Value>(&text) else {
            return Self::default();
        };
        let text_cfg = root.get("text_config").unwrap_or(&root);
        let tie = root
            .get("tie_word_embeddings")
            .or_else(|| text_cfg.get("tie_word_embeddings"))
            .and_then(Value::as_bool)
            .unwrap_or(false);
        let num_q = text_cfg
            .get("num_attention_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let num_kv = text_cfg
            .get("num_key_value_heads")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .or(num_q);
        let hidden = text_cfg
            .get("hidden_size")
            .and_then(Value::as_u64)
            .map(|v| v as usize);
        let head_dim = text_cfg
            .get("head_dim")
            .and_then(Value::as_u64)
            .map(|v| v as usize)
            .or_else(|| match (hidden, num_q) {
                (Some(h), Some(q)) if q > 0 && h % q == 0 => Some(h / q),
                _ => None,
            });
        Self {
            tie_word_embeddings: tie,
            num_attention_heads: num_q,
            num_key_value_heads: num_kv,
            head_dim,
        }
    }
}

/// Configuration for `quantize_bf16_safetensors`.
#[derive(Debug, Clone)]
pub struct QuantizeConfig {
    pub speculative_mode: SpeculativeMode,
    pub enable_paired_copermute: bool,
    pub enable_column_shift: bool,
    pub enable_moe_3d_fusion: bool,
    pub arch_hints: ModelArchHints,
    pub roofline: RooflineProfile,
}

impl Default for QuantizeConfig {
    fn default() -> Self {
        Self {
            speculative_mode: SpeculativeMode::SubtractiveSevenOctave,
            enable_paired_copermute: true,
            enable_column_shift: true,
            enable_moe_3d_fusion: true,
            arch_hints: ModelArchHints::default(),
            roofline: RooflineProfile::default(),
        }
    }
}

/// Summary metrics emitted after quantizing a `.safetensors` shard.
#[derive(Debug, Clone)]
pub struct QuantizeSummary {
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub encoded_count: usize,
    pub passthrough_count: usize,
    pub fused_moe_slabs: usize,
    pub conv_lowered_count: usize,
}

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
            if meta.dtype != "BF16" {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3
                    && parts[0].parse::<usize>().is_ok()
                    && (parts[2] == "weight" || parts[2] == "bias")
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

/// Core in-memory BF16 `.safetensors` quantizer (also used directly by L1 tests).
pub fn quantize_loaded_safetensors(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
) -> Result<(Vec<u8>, QuantizeSummary), String> {
    let (out_meta, output_tensors, mut summary) = quantize_loaded_safetensors_to_parts(loaded, cfg)?;
    let out_bytes = encode_aligned_safetensors_bytes(&out_meta, &output_tensors)?;
    summary.quantized_bytes = out_bytes.len();
    Ok((out_bytes, summary))
}

/// Core BF16 `.safetensors` quantizer returning metadata + `OutputTensor` parts for streaming I/O (`D-14`).
pub fn quantize_loaded_safetensors_to_parts(
    loaded: &LoadedSafetensors,
    cfg: &QuantizeConfig,
) -> Result<(BTreeMap<String, String>, Vec<OutputTensor>, QuantizeSummary), String> {
    let mut descriptors: TensorDescriptorMap = BTreeMap::new();
    let mut output_tensors: Vec<OutputTensor> = Vec::new();
    let mut consumed: BTreeSet<String> = BTreeSet::new();

    let mut encoded_count = 0usize;
    let mut passthrough_count = 0usize;
    let mut fused_moe_slabs = 0usize;
    let mut conv_lowered_count = 0usize;

    let use_subtractive_seven_octave =
        cfg.speculative_mode == SpeculativeMode::SubtractiveSevenOctave
            || subtractive_seven_octave_env_enabled();
    let use_p50_p92_copermute = use_subtractive_seven_octave || bitnest_1r_env_enabled();

    // -----------------------------------------------------------------------
    // 1. Identify canonical tied-head pairs (embed_tokens <-> lm_head / proj_out).
    // -----------------------------------------------------------------------
    let tied_pairs = detect_tied_embed_pairs(loaded, cfg.arch_hints.tie_word_embeddings);
    let mut tied_embed_keys: BTreeSet<String> = BTreeSet::new();
    for (embed_key, head_key, head_present) in &tied_pairs {
        tied_embed_keys.insert(embed_key.clone());
        if *head_present {
            consumed.insert(head_key.clone());
        }
        // Encode canonical embed_tokens ONCE with HAS_O1_ROW_OFFSETS=1, PLANE_A_IS_8BIT=1 (8+2),
        // and embedded 20 B/row funnel_norms_u32 (or SubtractiveSevenOctave when enabled)!
        let meta = &loaded.tensors[embed_key];
        if meta.dtype == "BF16" && meta.shape.len() == 2 {
            let (m, k) = (meta.shape[0], meta.shape[1]);
            let w_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(embed_key)?)?;
            let use_funnel = m >= 8192 && !use_subtractive_seven_octave;
            let tied_format = if use_subtractive_seven_octave {
                FormatId::Bf16SubtractiveSevenOctave
            } else {
                FormatId::Bf16ChainedPopcount12OctDirect
            };
            let mut opts = Bf16EncodeOptions {
                format_id: tied_format,
                has_o1_row_offsets: !use_subtractive_seven_octave,
                plane_a_is_8bit: use_funnel,
                emit_funnel_norms: use_funnel,
                has_column_shift: false,
            };
            let shift = if cfg.enable_column_shift {
                select_two_way_shared_shift_bf16(&[(&w_u16, m)], k, opts, &cfg.roofline)?
            } else {
                None
            };
            opts.has_column_shift = shift.is_some();
            let emitted = try_emit_encoded_bf16(
                embed_key,
                &w_u16,
                1,
                m,
                k,
                shift.as_deref(),
                None,
                None,
                None,
                SourceLayout::Dense2d,
                None,
                meta.shape.clone(),
                opts,
                &cfg.roofline,
                cfg.roofline.stage_a_launch_10fs,
                &mut output_tensors,
                &mut descriptors,
            )?;
            if emitted {
                consumed.insert(embed_key.clone());
                encoded_count += 1;
                descriptors.insert(
                    head_key.clone(),
                    TensorDescriptor {
                        format_id: tied_format.as_u32(),
                        orig_dtype: "BF16".to_string(),
                        orig_shape: meta.shape.clone(),
                        flags: descriptors[embed_key].flags,
                        source_layout: if *head_present {
                            SourceLayout::TiedBothPresent
                        } else {
                            SourceLayout::TiedEmbedOnly
                        },
                        source_name_template: None,
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: Some(embed_key.clone()),
                    },
                );
                if *head_present {
                    encoded_count += 1;
                }
            } else {
                // Passthrough fallback for tiny tied embed_tokens.
                if *head_present {
                    consumed.remove(head_key);
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2. Offline 3D [E, M, K] MoE slab fusion (split-2D experts + per-expert co-perm).
    // -----------------------------------------------------------------------
    if cfg.enable_moe_3d_fusion {
        let moe_groups = detect_split_2d_moe_groups(loaded, &consumed);
        // Group by layer prefix so we can apply per-expert paired channel sorting across
        // (gate_proj/w1, up_proj/w3) -> down_proj/w2!
        let mut by_prefix: BTreeMap<String, BTreeMap<String, (String, Vec<String>)>> =
            BTreeMap::new();
        for (prefix, role, template, keys) in moe_groups {
            by_prefix
                .entry(prefix)
                .or_default()
                .insert(role, (template, keys));
        }

        for (prefix, roles) in by_prefix {
            // Check if we have paired (gate/w1, up/w3, down/w2) for per-expert sorting.
            let down_role = if roles.contains_key("down_proj") {
                Some("down_proj")
            } else if roles.contains_key("w2") {
                Some("w2")
            } else {
                None
            };
            let gate_role = if roles.contains_key("gate_proj") {
                Some("gate_proj")
            } else if roles.contains_key("w1") {
                Some("w1")
            } else {
                None
            };
            let up_role = if roles.contains_key("up_proj") {
                Some("up_proj")
            } else if roles.contains_key("w3") {
                Some("w3")
            } else {
                None
            };

            let mut per_expert_perms: Option<Vec<Vec<u16>>> = None;
            if cfg.enable_paired_copermute {
                if let (Some(dr), Some(gr), Some(ur)) = (down_role, gate_role, up_role) {
                    let down_keys = &roles[dr].1;
                    let gate_keys = &roles[gr].1;
                    let up_keys = &roles[ur].1;
                    if down_keys.len() == gate_keys.len() && down_keys.len() == up_keys.len() {
                        let d_shape = &loaded.tensors[&down_keys[0]].shape;
                        let g_shape = &loaded.tensors[&gate_keys[0]].shape;
                        let u_shape = &loaded.tensors[&up_keys[0]].shape;
                        if d_shape.len() == 2
                            && g_shape.len() == 2
                            && u_shape.len() == 2
                            && g_shape[0] == d_shape[1]
                            && u_shape[0] == d_shape[1]
                        {
                            let mut perms = Vec::with_capacity(down_keys.len());
                            for dk in down_keys {
                                let w = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                                perms.push(compute_column_exponent_permutation_bf16_with_mode(
                                    &w,
                                    d_shape[0],
                                    d_shape[1],
                                    use_p50_p92_copermute,
                                ));
                            }
                            per_expert_perms = Some(perms);
                        }
                    }
                }
            }

            let try_emit_moe_roles = |perms_opt: Option<&[Vec<u16>]>,
                                      out_t: &mut Vec<OutputTensor>,
                                      out_d: &mut TensorDescriptorMap|
             -> Result<(BTreeSet<String>, Vec<String>, usize), String> {
                let mut emitted_roles: BTreeSet<String> = BTreeSet::new();
                let mut emitted_keys: Vec<String> = Vec::new();
                let mut slabs = 0usize;

                // Build per-role slabs first so MoE `{gate, up}` can run the strict 2-candidate
                // shared column shift selector (`D-12`, `§1.2`: 1 Stage-A launch per MoE layer).
                let mut role_slabs: BTreeMap<
                    String,
                    (String, Vec<String>, usize, usize, usize, Vec<u16>, Vec<u16>, Option<String>),
                > = BTreeMap::new();
                for (role, (template, keys)) in &roles {
                    let e_cnt = keys.len();
                    let first_meta = &loaded.tensors[&keys[0]];
                    let (m, k) = (first_meta.shape[0], first_meta.shape[1]);
                    let mut slab_w = Vec::with_capacity(e_cnt * m * k);
                    let mut inv_perms_flat: Vec<u16> = Vec::new();
                    let mut perm_group: Option<String> = None;

                    let is_down = Some(role.as_str()) == down_role;
                    let is_gate_or_up =
                        Some(role.as_str()) == gate_role || Some(role.as_str()) == up_role;

                    for (e, key) in keys.iter().enumerate() {
                        let w = le_bytes_to_u16_vec(loaded.tensor_bytes(key)?)?;
                        if let Some(perms) = perms_opt {
                            if is_down {
                                slab_w.extend_from_slice(&permute_cols_bf16(&w, m, k, &perms[e]));
                                inv_perms_flat.extend_from_slice(&invert_permutation_u16(&perms[e]));
                                perm_group = Some(format!("col:{prefix}.moe_intermediate"));
                            } else if is_gate_or_up {
                                slab_w.extend_from_slice(&permute_rows_bf16(&w, m, k, &perms[e]));
                                inv_perms_flat.extend_from_slice(&invert_permutation_u16(&perms[e]));
                                perm_group = Some(format!("row:{prefix}.moe_intermediate"));
                            } else {
                                slab_w.extend_from_slice(&w);
                            }
                        } else {
                            slab_w.extend_from_slice(&w);
                        }
                    }
                    role_slabs.insert(
                        role.clone(),
                        (
                            template.clone(),
                            keys.clone(),
                            e_cnt,
                            m,
                            k,
                            slab_w,
                            inv_perms_flat,
                            perm_group,
                        ),
                    );
                }

                let moe_opts = Bf16EncodeOptions {
                    format_id: if use_subtractive_seven_octave {
                        FormatId::Bf16SubtractiveSevenOctave
                    } else {
                        FormatId::Bf16Swar4Lane12OctDirect
                    },
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                let gate_up_shared_shift: Option<Vec<i8>> = if cfg.enable_column_shift {
                    if let (Some(gr), Some(ur)) = (gate_role, up_role) {
                        if let (Some(gs), Some(us)) = (role_slabs.get(gr), role_slabs.get(ur)) {
                            if gs.2 == us.2 && gs.4 == us.4 {
                                select_two_way_shared_shift_bf16_3d(
                                    &[(&gs.5, gs.2, gs.3), (&us.5, us.2, us.3)],
                                    gs.4,
                                    moe_opts,
                                    &cfg.roofline,
                                )?
                            } else {
                                None
                            }
                        } else {
                            None
                        }
                    } else {
                        None
                    }
                } else {
                    None
                };
                let gate_slab_base = gate_role.map(|gr| format!("{prefix}.{gr}.moe_3d_slab"));
                let mut gate_emitted_ok = false;

                // Emit gate_role first if present so up_role can safely reference `shared_column_shift_ref`.
                let mut ordered_roles: Vec<String> = Vec::with_capacity(role_slabs.len());
                if let Some(gr) = gate_role {
                    if role_slabs.contains_key(gr) {
                        ordered_roles.push(gr.to_string());
                    }
                }
                for r in role_slabs.keys() {
                    if Some(r.as_str()) != gate_role {
                        ordered_roles.push(r.clone());
                    }
                }

                for role in ordered_roles {
                    let (template, keys, e_cnt, m, k, slab_w, inv_perms_flat, perm_group) =
                        &role_slabs[&role];
                    let is_gate = Some(role.as_str()) == gate_role;
                    let is_up = Some(role.as_str()) == up_role;
                    let is_gate_or_up = is_gate || is_up;

                    let slab_base = format!("{prefix}.{role}.moe_3d_slab");
                    let inv_opt = if inv_perms_flat.is_empty() {
                        None
                    } else {
                        Some(inv_perms_flat.as_slice())
                    };
                    let (sh_opt, sh_ref): (Option<&[i8]>, Option<&str>) = if is_gate {
                        (gate_up_shared_shift.as_deref(), None)
                    } else if is_up {
                        (
                            gate_up_shared_shift.as_deref(),
                            if gate_emitted_ok && gate_up_shared_shift.is_some() {
                                gate_slab_base.as_deref()
                            } else {
                                None
                            },
                        )
                    } else {
                        (None, None)
                    };
                    let overhead = if is_gate_or_up {
                        cfg.roofline.stage_a_launch_10fs / 2
                    } else {
                        cfg.roofline.stage_a_launch_10fs
                    };
                    let emitted = try_emit_encoded_bf16(
                        &slab_base,
                        slab_w,
                        *e_cnt,
                        *m,
                        *k,
                        sh_opt,
                        sh_ref,
                        inv_opt,
                        perm_group.clone(),
                        SourceLayout::Split2dExperts,
                        Some(template.clone()),
                        vec![*e_cnt, *m, *k],
                        moe_opts,
                        &cfg.roofline,
                        overhead,
                        out_t,
                        out_d,
                    )?;
                    if emitted {
                        if is_gate {
                            gate_emitted_ok = true;
                        }
                        emitted_roles.insert(role.clone());
                        emitted_keys.extend(keys.iter().cloned());
                        slabs += 1;
                    }
                }
                Ok((emitted_roles, emitted_keys, slabs))
            };

            // Atomic co-permutation staging (`D-05`): commit permuted MoE slabs iff ALL
            // paired roles (gate/up/down) pass roofline; otherwise discard & retry unpermuted.
            let mut committed = false;
            if let Some(ref perms) = per_expert_perms {
                let mut staged_t = Vec::new();
                let mut staged_d = BTreeMap::new();
                let (emitted_roles, emitted_keys, slabs) =
                    try_emit_moe_roles(Some(perms.as_slice()), &mut staged_t, &mut staged_d)?;
                let all_paired_ok = down_role.map_or(true, |r| emitted_roles.contains(r))
                    && gate_role.map_or(true, |r| emitted_roles.contains(r))
                    && up_role.map_or(true, |r| emitted_roles.contains(r));
                if all_paired_ok {
                    output_tensors.extend(staged_t);
                    descriptors.extend(staged_d);
                    for key in emitted_keys {
                        consumed.insert(key);
                        encoded_count += 1;
                    }
                    // Also permute matching Split-2D MoE expert biases (`D-13`).
                    for role_opt in [gate_role, up_role] {
                        if let Some(r_name) = role_opt {
                            if let Some((_, keys)) = roles.get(r_name) {
                                for (e, w_key) in keys.iter().enumerate() {
                                    if let Some(stem) = w_key.strip_suffix(".weight") {
                                        let b_key = format!("{stem}.bias");
                                        if let Some(bm) = loaded.tensors.get(&b_key) {
                                            if bm.dtype == "BF16" && bm.shape == vec![perms[e].len()]
                                            {
                                                let b_u16 = le_bytes_to_u16_vec(
                                                    loaded.tensor_bytes(&b_key)?,
                                                )?;
                                                let pb = permute_vec_bf16(&b_u16, &perms[e]);
                                                let inv = invert_permutation_u16(&perms[e]);
                                                output_tensors.push(OutputTensor {
                                                    name: b_key.clone(),
                                                    dtype: "BF16".to_string(),
                                                    shape: bm.shape.clone(),
                                                    data: u16_slice_to_le_bytes(&pb),
                                                });
                                                output_tensors.push(OutputTensor {
                                                    name: format!("{b_key}.verify_inv_perm_u16"),
                                                    dtype: "U16".to_string(),
                                                    shape: vec![inv.len()],
                                                    data: u16_slice_to_le_bytes(&inv),
                                                });
                                                consumed.insert(b_key);
                                                passthrough_count += 1;
                                            }
                                        }
                                    }
                                }
                            }
                        }
                    }
                    fused_moe_slabs += slabs;
                    committed = true;
                }
            }
            if !committed {
                let (_emitted_roles, emitted_keys, slabs) =
                    try_emit_moe_roles(None, &mut output_tensors, &mut descriptors)?;
                for key in emitted_keys {
                    consumed.insert(key);
                    encoded_count += 1;
                }
                fused_moe_slabs += slabs;
            }
        }
    }

    // -----------------------------------------------------------------------
    // 2b. Native 3D [E, M, K] MoE slab co-permutation + sibling column shift (`D-13`, `D-12`).
    // -----------------------------------------------------------------------
    {
        let mut native_3d_by_prefix: BTreeMap<String, BTreeMap<String, String>> = BTreeMap::new();
        for (name, meta) in &loaded.tensors {
            if consumed.contains(name) || meta.dtype != "BF16" || meta.shape.len() != 3 {
                continue;
            }
            if !is_native_3d_moe_tensor(name) {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let role = rest.strip_suffix(".weight").unwrap_or(rest);
                native_3d_by_prefix
                    .entry(prefix.to_string())
                    .or_default()
                    .insert(role.to_string(), name.clone());
            }
        }
        let moe3d_opts = Bf16EncodeOptions {
            format_id: if use_subtractive_seven_octave {
                FormatId::Bf16SubtractiveSevenOctave
            } else {
                FormatId::Bf16Swar4Lane12OctDirect
            },
            has_o1_row_offsets: false,
            plane_a_is_8bit: false,
            emit_funnel_norms: false,
            has_column_shift: false,
        };
        for (prefix, roles) in native_3d_by_prefix {
            let down_k = roles.get("down_proj").or_else(|| roles.get("w2")).cloned();
            let gate_up_k = roles.get("gate_up_proj").cloned();
            let gate_k = roles.get("gate_proj").or_else(|| roles.get("w1")).cloned();
            let up_k = roles.get("up_proj").or_else(|| roles.get("w3")).cloned();

            if let (Some(dk), Some(guk)) = (down_k.as_ref(), gate_up_k.as_ref()) {
                let dm = &loaded.tensors[dk];
                let gum = &loaded.tensors[guk];
                let (e_cnt, h, inter) = (dm.shape[0], dm.shape[1], dm.shape[2]);
                if gum.shape[0] == e_cnt && gum.shape[1] == 2 * inter && gum.shape[2] == h {
                    let d_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                    let gu_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(guk)?)?;
                    let (d_w, gu_w, d_inv, gu_inv) = if cfg.enable_paired_copermute
                        && 2 * inter <= u16::MAX as usize
                    {
                        let mut d_perm = Vec::with_capacity(d_raw.len());
                        let mut gu_perm = Vec::with_capacity(gu_raw.len());
                        let mut d_inv_flat = Vec::with_capacity(e_cnt * inter);
                        let mut gu_inv_flat = Vec::with_capacity(e_cnt * 2 * inter);
                        for e in 0..e_cnt {
                            let d_e = &d_raw[e * h * inter..(e + 1) * h * inter];
                            let p = compute_column_exponent_permutation_bf16_with_mode(
                                d_e,
                                h,
                                inter,
                                use_p50_p92_copermute,
                            );
                            let inv_p = invert_permutation_u16(&p);
                            d_perm.extend_from_slice(&permute_cols_bf16(d_e, h, inter, &p));
                            d_inv_flat.extend_from_slice(&inv_p);

                            let mut p2 = Vec::with_capacity(2 * inter);
                            p2.extend_from_slice(&p);
                            for &idx in &p {
                                p2.push(idx + inter as u16);
                            }
                            let gu_e = &gu_raw[e * (2 * inter) * h..(e + 1) * (2 * inter) * h];
                            gu_perm.extend_from_slice(&permute_rows_bf16(gu_e, 2 * inter, h, &p2));
                            gu_inv_flat.extend_from_slice(&invert_permutation_u16(&p2));
                        }
                        (d_perm, gu_perm, Some(d_inv_flat), Some(gu_inv_flat))
                    } else {
                        (d_raw, gu_raw, None, None)
                    };
                    let gu_sh = if cfg.enable_column_shift {
                        select_two_way_shared_shift_bf16_3d(
                            &[(&gu_w, e_cnt, 2 * inter)],
                            h,
                            moe3d_opts,
                            &cfg.roofline,
                        )?
                    } else {
                        None
                    };
                    let mut staged_t = Vec::new();
                    let mut staged_d = BTreeMap::new();
                    let gu_ok = try_emit_encoded_bf16(
                        guk,
                        &gu_w,
                        e_cnt,
                        2 * inter,
                        h,
                        gu_sh.as_deref(),
                        None,
                        gu_inv.as_deref(),
                        gu_inv.as_ref().map(|_| format!("row:{prefix}.moe3d_fused")),
                        SourceLayout::Native3dExperts,
                        None,
                        gum.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let d_ok = try_emit_encoded_bf16(
                        dk,
                        &d_w,
                        e_cnt,
                        h,
                        inter,
                        None,
                        None,
                        d_inv.as_deref(),
                        d_inv.as_ref().map(|_| format!("col:{prefix}.moe3d_fused")),
                        SourceLayout::Native3dExperts,
                        None,
                        dm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    if gu_ok && d_ok {
                        output_tensors.extend(staged_t);
                        descriptors.extend(staged_d);
                        consumed.insert(guk.clone());
                        consumed.insert(dk.clone());
                        encoded_count += 2;
                        fused_moe_slabs += 2;
                    }
                }
            } else if let (Some(dk), Some(gk), Some(uk)) =
                (down_k.as_ref(), gate_k.as_ref(), up_k.as_ref())
            {
                let dm = &loaded.tensors[dk];
                let gm = &loaded.tensors[gk];
                let um = &loaded.tensors[uk];
                let (e_cnt, h, inter) = (dm.shape[0], dm.shape[1], dm.shape[2]);
                if gm.shape == vec![e_cnt, inter, h] && um.shape == vec![e_cnt, inter, h] {
                    let d_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(dk)?)?;
                    let g_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(gk)?)?;
                    let u_raw = le_bytes_to_u16_vec(loaded.tensor_bytes(uk)?)?;
                    let (d_w, g_w, u_w, inv_opt) = if cfg.enable_paired_copermute
                        && inter <= u16::MAX as usize
                    {
                        let mut d_perm = Vec::with_capacity(d_raw.len());
                        let mut g_perm = Vec::with_capacity(g_raw.len());
                        let mut u_perm = Vec::with_capacity(u_raw.len());
                        let mut inv_flat = Vec::with_capacity(e_cnt * inter);
                        for e in 0..e_cnt {
                            let d_e = &d_raw[e * h * inter..(e + 1) * h * inter];
                            let p = compute_column_exponent_permutation_bf16_with_mode(
                                d_e,
                                h,
                                inter,
                                use_p50_p92_copermute,
                            );
                            let inv_p = invert_permutation_u16(&p);
                            d_perm.extend_from_slice(&permute_cols_bf16(d_e, h, inter, &p));
                            g_perm.extend_from_slice(&permute_rows_bf16(
                                &g_raw[e * inter * h..(e + 1) * inter * h],
                                inter,
                                h,
                                &p,
                            ));
                            u_perm.extend_from_slice(&permute_rows_bf16(
                                &u_raw[e * inter * h..(e + 1) * inter * h],
                                inter,
                                h,
                                &p,
                            ));
                            inv_flat.extend_from_slice(&inv_p);
                        }
                        (d_perm, g_perm, u_perm, Some(inv_flat))
                    } else {
                        (d_raw, g_raw, u_raw, None)
                    };
                    let gu_sh = if cfg.enable_column_shift {
                        select_two_way_shared_shift_bf16_3d(
                            &[(&g_w, e_cnt, inter), (&u_w, e_cnt, inter)],
                            h,
                            moe3d_opts,
                            &cfg.roofline,
                        )?
                    } else {
                        None
                    };
                    let mut staged_t = Vec::new();
                    let mut staged_d = BTreeMap::new();
                    let g_ok = try_emit_encoded_bf16(
                        gk,
                        &g_w,
                        e_cnt,
                        inter,
                        h,
                        gu_sh.as_deref(),
                        None,
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("row:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        gm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs / 2,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let u_ok = try_emit_encoded_bf16(
                        uk,
                        &u_w,
                        e_cnt,
                        inter,
                        h,
                        gu_sh.as_deref(),
                        if g_ok && gu_sh.is_some() {
                            Some(gk.as_str())
                        } else {
                            None
                        },
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("row:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        um.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs / 2,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    let d_ok = try_emit_encoded_bf16(
                        dk,
                        &d_w,
                        e_cnt,
                        h,
                        inter,
                        None,
                        None,
                        inv_opt.as_deref(),
                        inv_opt.as_ref().map(|_| format!("col:{prefix}.moe3d_sep")),
                        SourceLayout::Native3dExperts,
                        None,
                        dm.shape.clone(),
                        moe3d_opts,
                        &cfg.roofline,
                        cfg.roofline.stage_a_launch_10fs,
                        &mut staged_t,
                        &mut staged_d,
                    )?;
                    if g_ok && u_ok && d_ok {
                        output_tensors.extend(staged_t);
                        descriptors.extend(staged_d);
                        consumed.insert(gk.clone());
                        consumed.insert(uk.clone());
                        consumed.insert(dk.clone());
                        encoded_count += 3;
                        fused_moe_slabs += 3;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 3. Dense MLP paired channel sorting + sibling {Gate, Up} 2-way column shift,
    //    and GQA attention paired sorting + sibling {Q, K, V} 3-way column shift.
    // -----------------------------------------------------------------------
    let dense_format = if use_subtractive_seven_octave {
        FormatId::Bf16SubtractiveSevenOctave
    } else {
        match cfg.speculative_mode {
            SpeculativeMode::ModeASplitDraft => FormatId::Bf16ChainedPopcount12OctSplitDraft,
            SpeculativeMode::ModeBDirect => FormatId::Bf16Swar4Lane12OctDirect,
            SpeculativeMode::SubtractiveSevenOctave => FormatId::Bf16SubtractiveSevenOctave,
        }
    };
    let dense_opts = Bf16EncodeOptions {
        format_id: dense_format,
        has_o1_row_offsets: false,
        plane_a_is_8bit: false,
        emit_funnel_norms: false,
        has_column_shift: false,
    };

    // 3a. Dense MLP groups: `<prefix>.{gate_proj,up_proj,down_proj}.weight`
    let mlp_prefixes = detect_dense_mlp_prefixes(loaded, &consumed);
    for prefix in mlp_prefixes {
        let gate_k = format!("{prefix}.gate_proj.weight");
        let up_k = format!("{prefix}.up_proj.weight");
        let down_k = format!("{prefix}.down_proj.weight");
        let gate_bias_k = format!("{prefix}.gate_proj.bias");
        let up_bias_k = format!("{prefix}.up_proj.bias");

        let g_meta = &loaded.tensors[&gate_k];
        let u_meta = &loaded.tensors[&up_k];
        let d_meta = &loaded.tensors[&down_k];
        if g_meta.shape.len() != 2
            || u_meta.shape.len() != 2
            || d_meta.shape.len() != 2
            || g_meta.shape[0] != d_meta.shape[1]
            || u_meta.shape[0] != d_meta.shape[1]
            || g_meta.shape[1] != u_meta.shape[1]
        {
            continue;
        }
        let (inter, hidden) = (g_meta.shape[0], g_meta.shape[1]);
        let mut g_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&gate_k)?)?;
        let mut u_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&up_k)?)?;
        let mut d_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&down_k)?)?;

        let perm_opt = if cfg.enable_paired_copermute && inter <= u16::MAX as usize {
            let p = compute_column_exponent_permutation_bf16_with_mode(
                &d_w,
                d_meta.shape[0],
                inter,
                use_p50_p92_copermute,
            );
            g_w = permute_rows_bf16(&g_w, inter, hidden, &p);
            u_w = permute_rows_bf16(&u_w, inter, hidden, &p);
            d_w = permute_cols_bf16(&d_w, d_meta.shape[0], inter, &p);
            Some(p)
        } else {
            None
        };
        let inv_perm = perm_opt.as_deref().map(invert_permutation_u16);

        // Strict 2-candidate sibling shift for {Gate, Up}.
        let gu_shift = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&g_w, inter), (&u_w, inter)],
                hidden,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };
        let down_shift = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&d_w, d_meta.shape[0])],
                inter,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };

        // Atomic co-permutation staging (`D-05`): stage into local buffers so partial
        // roofline failure discards all 3 cleanly (`0` half-permuted weights, `0` duplicate keys).
        let mut staged_mlp_tensors = Vec::new();
        let mut staged_mlp_descs = BTreeMap::new();
        let g_ok = try_emit_encoded_bf16(
            &gate_k,
            &g_w,
            1,
            inter,
            hidden,
            gu_shift.as_deref(),
            None,
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("row:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            g_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs / 2,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;
        let u_ok = try_emit_encoded_bf16(
            &up_k,
            &u_w,
            1,
            inter,
            hidden,
            gu_shift.as_deref(),
            if g_ok && gu_shift.is_some() {
                Some(gate_k.as_str())
            } else {
                None
            },
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("row:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            u_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs / 2,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;
        let d_ok = try_emit_encoded_bf16(
            &down_k,
            &d_w,
            1,
            d_meta.shape[0],
            inter,
            down_shift.as_deref(),
            None,
            inv_perm.as_deref(),
            inv_perm
                .as_ref()
                .map(|_| format!("col:{prefix}.mlp.intermediate")),
            SourceLayout::Dense2d,
            None,
            d_meta.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs,
            &mut staged_mlp_tensors,
            &mut staged_mlp_descs,
        )?;

        if g_ok && u_ok && d_ok {
            output_tensors.extend(staged_mlp_tensors);
            descriptors.extend(staged_mlp_descs);
            consumed.insert(gate_k.clone());
            consumed.insert(up_k.clone());
            consumed.insert(down_k.clone());
            encoded_count += 3;

            // If gate_proj.bias or up_proj.bias exist and we permuted, emit permuted bias + inv_perm.
            if let (Some(ref p), Some(ref inv)) = (&perm_opt, &inv_perm) {
                for bias_k in [&gate_bias_k, &up_bias_k] {
                    if let Some(bm) = loaded.tensors.get(bias_k) {
                        if bm.dtype == "BF16" && bm.shape == vec![inter] {
                            let b_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(bias_k)?)?;
                            let pb = permute_vec_bf16(&b_u16, p);
                            output_tensors.push(OutputTensor {
                                name: bias_k.clone(),
                                dtype: "BF16".to_string(),
                                shape: bm.shape.clone(),
                                data: u16_slice_to_le_bytes(&pb),
                            });
                            output_tensors.push(OutputTensor {
                                name: format!("{bias_k}.verify_inv_perm_u16"),
                                dtype: "U16".to_string(),
                                shape: vec![inv.len()],
                                data: u16_slice_to_le_bytes(inv),
                            });
                            consumed.insert(bias_k.clone());
                            passthrough_count += 1;
                        }
                    }
                }
            }
        }
    }

    // 3b. Attention groups: `<prefix>.{q_proj,k_proj,v_proj,o_proj}.weight`
    let attn_prefixes = detect_attn_prefixes(loaded, &consumed);
    for prefix in attn_prefixes {
        let q_k = format!("{prefix}.q_proj.weight");
        let k_k = format!("{prefix}.k_proj.weight");
        let v_k = format!("{prefix}.v_proj.weight");
        let o_k = format!("{prefix}.o_proj.weight");
        let v_bias_k = format!("{prefix}.v_proj.bias");

        let qm = &loaded.tensors[&q_k];
        let km = &loaded.tensors[&k_k];
        let vm = &loaded.tensors[&v_k];
        let om = &loaded.tensors[&o_k];
        if qm.shape.len() != 2
            || km.shape.len() != 2
            || vm.shape.len() != 2
            || om.shape.len() != 2
            || qm.shape[1] != km.shape[1]
            || qm.shape[1] != vm.shape[1]
        {
            continue;
        }
        let hidden = qm.shape[1];
        let q_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&q_k)?)?;
        let k_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&k_k)?)?;
        let mut v_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&v_k)?)?;
        let mut o_w = le_bytes_to_u16_vec(loaded.tensor_bytes(&o_k)?)?;

        // GQA-joint co-permutation for (v_proj rows, o_proj cols) when head geometry is known.
        let mut v_perm_opt: Option<(Vec<u16>, Vec<u16>)> = None; // (v_inv, o_inv)
        let mut v_fwd_perm: Option<Vec<u16>> = None;
        if cfg.enable_paired_copermute {
            if let (Some(nq), Some(nkv), Some(hd)) = (
                cfg.arch_hints.num_attention_heads,
                cfg.arch_hints.num_key_value_heads,
                cfg.arch_hints.head_dim,
            ) {
                if nkv > 0
                    && nq % nkv == 0
                    && vm.shape[0] == nkv * hd
                    && om.shape[1] == nq * hd
                    && om.shape[1] <= u16::MAX as usize
                {
                    if let Ok(head_perms) = compute_gqa_joint_permutations_bf16_with_mode(
                        &o_w,
                        om.shape[0],
                        nq,
                        nkv,
                        hd,
                        use_subtractive_seven_octave
                            || crate::next_gen_codec::binary_format::bitnest_1r_env_enabled(),
                    ) {
                        let (vp, op) = expand_gqa_head_perms(&head_perms, nq, hd);
                        let v_cand = permute_rows_bf16(&v_w, vm.shape[0], hidden, &vp);
                        let o_cand = permute_cols_bf16(&o_w, om.shape[0], om.shape[1], &op);
                        let accept_head_perm =
                            if crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
                                || use_subtractive_seven_octave
                            {
                                let encoded_bytes = |weights: &[u16]| -> usize {
                                    crate::next_gen_codec::anchor_and_pack::encode_bf16_tensor(
                                        weights, 1, om.shape[0], om.shape[1], &[], dense_opts,
                                    )
                                    .map(|encoded| {
                                        align_up_256(encoded.buf1_u32.len() * 4)
                                            + encoded
                                                .buf2_u32
                                                .as_ref()
                                                .map_or(0, |buf2| align_up_256(buf2.len() * 4))
                                    })
                                    .unwrap_or(usize::MAX)
                                };
                                encoded_bytes(&o_cand) < encoded_bytes(&o_w)
                            } else {
                                true
                            };
                        if accept_head_perm {
                            v_w = v_cand;
                            o_w = o_cand;
                            v_perm_opt = Some((invert_permutation_u16(&vp), invert_permutation_u16(&op)));
                            v_fwd_perm = Some(vp);
                        }
                    }
                }
            }
        }

        // Data-driven 3-way sibling shift for {Q, K, V}.
        let qkv_sel = if cfg.enable_column_shift {
            select_qkv_three_way_shift_bf16(
                (&q_w, qm.shape[0]),
                (&k_w, km.shape[0]),
                (&v_w, vm.shape[0]),
                hidden,
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            QkvShiftSelection::ZeroShift
        };

        let (q_sh, k_sh, v_sh, k_ref, v_ref): (
            Option<&[i8]>,
            Option<&[i8]>,
            Option<&[i8]>,
            Option<&str>,
            Option<&str>,
        ) = match &qkv_sel {
            QkvShiftSelection::ZeroShift => (None, None, None, None, None),
            QkvShiftSelection::JointQkv(sh) => (
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                Some(q_k.as_str()),
                Some(q_k.as_str()),
            ),
            QkvShiftSelection::SplitQkOnly(sh) => (
                Some(sh.as_slice()),
                Some(sh.as_slice()),
                None,
                Some(q_k.as_str()),
                None,
            ),
        };
        let o_sh = if cfg.enable_column_shift {
            select_two_way_shared_shift_bf16(
                &[(&o_w, om.shape[0])],
                om.shape[1],
                dense_opts,
                &cfg.roofline,
            )?
        } else {
            None
        };

        let (qk_overhead, v_overhead) = match &qkv_sel {
            QkvShiftSelection::SplitQkOnly(_) => (
                cfg.roofline.stage_a_launch_10fs / 2,
                cfg.roofline.stage_a_launch_10fs,
            ),
            _ => (
                cfg.roofline.stage_a_launch_10fs / 3,
                cfg.roofline.stage_a_launch_10fs / 3,
            ),
        };
        let q_ok = try_emit_encoded_bf16(
            &q_k,
            &q_w,
            1,
            qm.shape[0],
            hidden,
            q_sh,
            None,
            None,
            None,
            SourceLayout::Dense2d,
            None,
            qm.shape.clone(),
            dense_opts,
            &cfg.roofline,
            qk_overhead,
            &mut output_tensors,
            &mut descriptors,
        )?;
        let k_ok = try_emit_encoded_bf16(
            &k_k,
            &k_w,
            1,
            km.shape[0],
            hidden,
            k_sh,
            if q_ok { k_ref } else { None },
            None,
            None,
            SourceLayout::Dense2d,
            None,
            km.shape.clone(),
            dense_opts,
            &cfg.roofline,
            qk_overhead,
            &mut output_tensors,
            &mut descriptors,
        )?;
        let v_inv = v_perm_opt.as_ref().map(|(vi, _)| vi.as_slice());
        let o_inv = v_perm_opt.as_ref().map(|(_, oi)| oi.as_slice());
        // Atomic co-permutation staging for paired (v_proj, o_proj) (`D-05`).
        let mut staged_vo_tensors = Vec::new();
        let mut staged_vo_descs = BTreeMap::new();
        let v_ok = try_emit_encoded_bf16(
            &v_k,
            &v_w,
            1,
            vm.shape[0],
            hidden,
            v_sh,
            if q_ok { v_ref } else { None },
            v_inv,
            v_inv.map(|_| format!("row:{prefix}.gqa_v_o")),
            SourceLayout::Dense2d,
            None,
            vm.shape.clone(),
            dense_opts,
            &cfg.roofline,
            v_overhead,
            &mut staged_vo_tensors,
            &mut staged_vo_descs,
        )?;
        let o_ok = try_emit_encoded_bf16(
            &o_k,
            &o_w,
            1,
            om.shape[0],
            om.shape[1],
            o_sh.as_deref(),
            None,
            o_inv,
            o_inv.map(|_| format!("col:{prefix}.gqa_v_o")),
            SourceLayout::Dense2d,
            None,
            om.shape.clone(),
            dense_opts,
            &cfg.roofline,
            cfg.roofline.stage_a_launch_10fs,
            &mut staged_vo_tensors,
            &mut staged_vo_descs,
        )?;

        if q_ok {
            consumed.insert(q_k);
            encoded_count += 1;
        }
        if k_ok {
            consumed.insert(k_k);
            encoded_count += 1;
        }
        if v_ok && o_ok {
            output_tensors.extend(staged_vo_tensors);
            descriptors.extend(staged_vo_descs);
            consumed.insert(v_k);
            consumed.insert(o_k);
            encoded_count += 2;
            if let (Some(ref vp), Some((ref vi, _))) = (&v_fwd_perm, &v_perm_opt) {
                if let Some(bm) = loaded.tensors.get(&v_bias_k) {
                    if bm.dtype == "BF16" && bm.shape == vec![vm.shape[0]] {
                        let b_u16 = le_bytes_to_u16_vec(loaded.tensor_bytes(&v_bias_k)?)?;
                        let pb = permute_vec_bf16(&b_u16, vp);
                        output_tensors.push(OutputTensor {
                            name: v_bias_k.clone(),
                            dtype: "BF16".to_string(),
                            shape: bm.shape.clone(),
                            data: u16_slice_to_le_bytes(&pb),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{v_bias_k}.verify_inv_perm_u16"),
                            dtype: "U16".to_string(),
                            shape: vec![vi.len()],
                            data: u16_slice_to_le_bytes(vi),
                        });
                        consumed.insert(v_bias_k);
                        passthrough_count += 1;
                    }
                }
            }
        }
    }

    // -----------------------------------------------------------------------
    // 4. All remaining tensors: untied embed_tokens, untied lm_head / proj_out,
    //    native 3D MoE experts, Conv1d/2d/3d lowered weights, remaining 2D BF16,
    //    and verbatim Format 0 Passthrough.
    // -----------------------------------------------------------------------
    let all_names: Vec<String> = loaded.tensors.keys().cloned().collect();
    for name in all_names {
        if consumed.contains(&name) {
            continue;
        }
        let meta = &loaded.tensors[&name];
        let raw_bytes = loaded.tensor_bytes(&name)?;

        if meta.dtype == "BF16" {
            // 4a. Multimodal Conv1d / Conv2d / Conv3d lossless lowering (strictly before 3D MoE
            //     so 3D `Conv1d` tensors `[C_out, C_in, K_t]` are never hijacked as 3D MoE slabs).
            if let Some((m, k, conv_layout)) = classify_conv_lowering(&name, &meta.shape) {
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let opts = Bf16EncodeOptions {
                    format_id: if use_subtractive_seven_octave {
                        FormatId::Bf16SubtractiveSevenOctave
                    } else {
                        FormatId::Bf16Swar4Lane12OctDirect
                    },
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    1,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    conv_layout,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    conv_lowered_count += 1;
                    continue;
                }
            }

            // 4b. Native 3D MoE slab (e.g. `experts.gate_up_proj`, `experts.down_proj`).
            if meta.shape.len() == 3 && is_native_3d_moe_tensor(&name) {
                let (e_cnt, m, k) = (meta.shape[0], meta.shape[1], meta.shape[2]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let opts = Bf16EncodeOptions {
                    format_id: if use_subtractive_seven_octave {
                        FormatId::Bf16SubtractiveSevenOctave
                    } else {
                        FormatId::Bf16Swar4Lane12OctDirect
                    },
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                if try_emit_encoded_bf16(
                    &name,
                    &w_u16,
                    e_cnt,
                    m,
                    k,
                    None,
                    None,
                    None,
                    None,
                    SourceLayout::Native3dExperts,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    encoded_count += 1;
                    fused_moe_slabs += 1;
                    continue;
                }
            }

            // 4c. Remaining 2D BF16 tensors (untied embed_tokens, untied lm_head/proj_out,
            //     shared_expert, vision/audio linear projections, etc.).
            if meta.shape.len() == 2 {
                let (m, k) = (meta.shape[0], meta.shape[1]);
                let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
                let is_embed = is_embed_tokens_key(&name);
                let is_head = is_lm_head_key(&name);

                // Default untied lm_head to fast 8p2 ExactFunnel (1.7-5.7 ms at N=1..16)
                // even when trunk layers use BitNest-1R. Opt back into Spec 04 FlashProve
                // lm_head with LSI4_NEXT_GEN_BITNEST_1R_LM_HEAD=1.
                let use_bitnest_1r_head = is_head
                    && m >= 8192
                    && crate::next_gen_codec::binary_format::bitnest_1r_env_enabled()
                    && std::env::var_os("LSI4_NEXT_GEN_BITNEST_1R_LM_HEAD")
                        .is_some_and(|env_value| env_value == "1");
                let mut opts = if use_bitnest_1r_head {
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else if is_head && m >= 8192 {
                    // Untied lm_head remains on fast 8p2 ExactFunnel even under SubtractiveSevenOctave.
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: true,
                        emit_funnel_norms: true,
                        has_column_shift: false,
                    }
                } else if use_subtractive_seven_octave {
                    dense_opts
                } else if is_head {
                    // Tiny L3-resident vocabularies (m < 8192): Format 2 6+4 with HAS_O1_ROW_OFFSETS=1
                    // (§1.4 L39) runs in 1 fast direct pass on `moe_gemm_3d_bf16` / `gemm_bf16_bfp16_coop`.
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else if is_embed {
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    }
                } else {
                    dense_opts
                };

                let shift = if cfg.enable_column_shift && !use_bitnest_1r_head {
                    select_two_way_shared_shift_bf16(&[(&w_u16, m)], k, opts, &cfg.roofline)?
                } else {
                    None
                };
                opts.has_column_shift = shift.is_some();

                let (lm_head_fiber_perm_opt, encode_weights_bf16): (Option<Vec<u32>>, Vec<u16>) =
                    if use_bitnest_1r_head {
                        let (fiber_perm_u32, sorted_weights_bf16) =
                            crate::next_gen_codec::bitnest_1r::compute_lm_head_fiber_permutation(
                                &w_u16,
                                m,
                                k,
                                shift.as_deref().unwrap_or(&[]),
                            )?;
                        (Some(fiber_perm_u32), sorted_weights_bf16)
                    } else {
                        (None, w_u16)
                    };

                if try_emit_encoded_bf16(
                    &name,
                    &encode_weights_bf16,
                    1,
                    m,
                    k,
                    shift.as_deref(),
                    None,
                    None,
                    None,
                    SourceLayout::Dense2d,
                    None,
                    meta.shape.clone(),
                    opts,
                    &cfg.roofline,
                    cfg.roofline.stage_a_launch_10fs,
                    &mut output_tensors,
                    &mut descriptors,
                )? {
                    if let Some(fiber_perm_u32) = lm_head_fiber_perm_opt {
                        let (norm_ceil_u16, max_anchor_u8) =
                            crate::next_gen_codec::bitnest_1r::compute_bitnest1r_flashprove_row_norms(
                                &encode_weights_bf16,
                                m,
                                k,
                                shift.as_deref().unwrap_or(&[]),
                            )?;
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.lm_head_fiber_perm_u32"),
                            dtype: "U32".to_string(),
                            shape: vec![m],
                            data: u32_slice_to_le_bytes(&fiber_perm_u32),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.row_residual_norm_ceil_u16"),
                            dtype: "U16".to_string(),
                            shape: vec![m],
                            data: u16_slice_to_le_bytes(&norm_ceil_u16),
                        });
                        output_tensors.push(OutputTensor {
                            name: format!("{name}.row_max_anchor_exp_u8"),
                            dtype: "U8".to_string(),
                            shape: vec![m],
                            data: max_anchor_u8,
                        });
                    }
                    encoded_count += 1;
                    continue;
                }
            }
        }

        // Format 0: Verbatim Passthrough (1D norms/biases, tiny matrices, non-BF16).
        output_tensors.push(OutputTensor {
            name: name.clone(),
            dtype: meta.dtype.clone(),
            shape: meta.shape.clone(),
            data: raw_bytes.to_vec(),
        });
        passthrough_count += 1;
    }

    // -----------------------------------------------------------------------
    // 5. Build __metadata__ and serialize 256 B-aligned .safetensors bytes.
    // -----------------------------------------------------------------------
    let mut out_meta = loaded.metadata.clone();
    out_meta.insert("codec_schema_version".to_string(), "1.0.0".to_string());
    out_meta.insert(
        "codec_family".to_string(),
        "lossless_dyadic_integer_v1".to_string(),
    );
    out_meta.insert(
        "speculative_mode".to_string(),
        cfg.speculative_mode.as_str().to_string(),
    );
    let desc_json = serde_json::to_string(&descriptors)
        .map_err(|e| format!("Failed to serialize tensor_descriptors_json: {}", e))?;
    out_meta.insert("tensor_descriptors_json".to_string(), desc_json);

    let summary = QuantizeSummary {
        original_bytes: loaded.file_len(),
        quantized_bytes: 0,
        encoded_count,
        passthrough_count,
        fused_moe_slabs,
        conv_lowered_count,
    };
    Ok((out_meta, output_tensors, summary))
}

#[allow(clippy::too_many_arguments)]
fn try_emit_encoded_bf16(
    base_name: &str,
    weights_u16: &[u16],
    num_experts: usize,
    m: usize,
    k: usize,
    col_shift: Option<&[i8]>,
    shared_shift_ref: Option<&str>,
    verify_inv_perm: Option<&[u16]>,
    paired_perm_group: Option<String>,
    source_layout: SourceLayout,
    source_name_template: Option<String>,
    orig_shape: Vec<usize>,
    mut opts: Bf16EncodeOptions,
    roofline: &RooflineProfile,
    extra_overhead_10fs: u128,
    output_tensors: &mut Vec<OutputTensor>,
    descriptors: &mut TensorDescriptorMap,
) -> Result<bool, String> {
    let shift_slice = col_shift.unwrap_or(&[]);
    opts.has_column_shift = !shift_slice.is_empty();

    let mut encoded = encode_bf16_tensor(weights_u16, num_experts, m, k, shift_slice, opts)?;
    // `D-17`: On wide-exponent-span Mode-B tensors (> 1% CSR escapes under 12-oct Format 2/4),
    // automatically A/B-test 20-octave Format 3 (`Bf16ChainedPopcount20OctDirect`) and select
    // Format 3 iff it strictly shrinks aligned payload bytes.
    if !opts.emit_funnel_norms
        && (opts.format_id == FormatId::Bf16ChainedPopcount12OctDirect
            || opts.format_id == FormatId::Bf16Swar4Lane12OctDirect)
        && encoded.n_csr_entries.saturating_mul(100) > num_experts * m * k
    {
        let mut opts_20 = opts;
        opts_20.format_id = FormatId::Bf16ChainedPopcount20OctDirect;
        if let Ok(enc_20) = encode_bf16_tensor(weights_u16, num_experts, m, k, shift_slice, opts_20)
        {
            if align_up_256(enc_20.buf1_u32.len() * 4) < align_up_256(encoded.buf1_u32.len() * 4) {
                encoded = enc_20;
                opts.format_id = FormatId::Bf16ChainedPopcount20OctDirect;
            }
        }
    }
    let native_bytes = num_experts * m * k * 2;
    let mut cand_bytes = align_up_256(encoded.buf1_u32.len() * 4);
    if let Some(ref b2) = encoded.buf2_u32 {
        cand_bytes += align_up_256(b2.len() * 4);
    }
    let emit_own_shift = opts.has_column_shift && shared_shift_ref.is_none();
    let k_pad = ceil_div(k, TILE_COLS) * TILE_COLS;
    let shared_1d_shift = num_experts > 1 && shift_slice.len() == k;
    if emit_own_shift {
        let shift_experts = if shared_1d_shift { 1 } else { num_experts };
        cand_bytes += align_up_256(shift_experts * ceil_div(k_pad, 4) * 4);
    }
    if let Some(inv) = verify_inv_perm {
        cand_bytes += align_up_256(inv.len() * 2);
    }

    if opts.format_id != FormatId::Bf16SubtractiveSevenOctave
        && !roofline.accept_compressed(native_bytes, cand_bytes, extra_overhead_10fs)
    {
        return Ok(false);
    }

    output_tensors.push(OutputTensor {
        name: format!("{base_name}.weight_buf1_u32"),
        dtype: "U32".to_string(),
        shape: vec![encoded.buf1_u32.len()],
        data: u32_slice_to_le_bytes(&encoded.buf1_u32),
    });

    if let Some(ref b2) = encoded.buf2_u32 {
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.weight_buf2_u32"),
            dtype: "U32".to_string(),
            shape: vec![b2.len()],
            data: u32_slice_to_le_bytes(b2),
        });
    }

    if emit_own_shift {
        let mut packed_sh = Vec::new();
        if shared_1d_shift {
            packed_sh.extend_from_slice(&pack_column_shifts_i8(shift_slice, k_pad));
        } else {
            for e in 0..num_experts {
                packed_sh.extend_from_slice(&pack_column_shifts_i8(
                    &shift_slice[e * k..(e + 1) * k],
                    k_pad,
                ));
            }
        }
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.column_shift_u32"),
            dtype: "U32".to_string(),
            shape: vec![packed_sh.len()],
            data: u32_slice_to_le_bytes(&packed_sh),
        });
    }

    if let Some(inv) = verify_inv_perm {
        let inv_shape = if num_experts > 1 && inv.len() % num_experts == 0 {
            vec![num_experts, inv.len() / num_experts]
        } else {
            vec![inv.len()]
        };
        output_tensors.push(OutputTensor {
            name: format!("{base_name}.verify_inv_perm_u16"),
            dtype: "U16".to_string(),
            shape: inv_shape,
            data: u16_slice_to_le_bytes(inv),
        });
    }

    descriptors.insert(
        base_name.to_string(),
        TensorDescriptor {
            format_id: opts.format_id.as_u32(),
            orig_dtype: "BF16".to_string(),
            orig_shape,
            flags: encoded.header1.flags,
            source_layout,
            source_name_template,
            shared_column_shift_ref: shared_shift_ref.map(str::to_string),
            paired_perm_group,
            tied_target_ref: None,
        },
    );
    Ok(true)
}

fn is_embed_tokens_key(name: &str) -> bool {
    name.ends_with("embed_tokens.weight")
        || name.ends_with("embed_in.weight")
        || name.ends_with("wte.weight")
}

fn is_lm_head_key(name: &str) -> bool {
    name == "lm_head.weight"
        || name.ends_with(".lm_head.weight")
        || name == "proj_out.weight"
        || name.ends_with(".proj_out.weight")
        || name.ends_with("embed_out.weight")
}

fn is_native_3d_moe_tensor(name: &str) -> bool {
    name.contains("experts.") && (name.ends_with("_proj") || name.ends_with(".weight"))
}

const CANONICAL_TIED_PAIRS: &[(&str, &str)] = &[
    ("model.embed_tokens.weight", "lm_head.weight"),
    (
        "language_model.model.embed_tokens.weight",
        "language_model.lm_head.weight",
    ),
    ("model.decoder.embed_tokens.weight", "proj_out.weight"),
    ("gpt_neox.embed_in.weight", "embed_out.weight"),
    ("transformer.wte.weight", "lm_head.weight"),
];

/// Detect canonical tied `(embed_key, head_key, head_present_in_shard)` pairs.
fn detect_tied_embed_pairs(
    loaded: &LoadedSafetensors,
    config_tied: bool,
) -> Vec<(String, String, bool)> {
    let mut pairs = Vec::new();
    for &(ek, hk) in CANONICAL_TIED_PAIRS {
        if !loaded.tensors.contains_key(ek) {
            continue;
        }
        let head_present = loaded.tensors.contains_key(hk);
        let identical = if head_present {
            loaded
                .tensor_bytes(ek)
                .ok()
                .zip(loaded.tensor_bytes(hk).ok())
                .map(|(a, b)| a == b)
                .unwrap_or(false)
        } else {
            config_tied
        };
        if identical {
            pairs.push((ek.to_string(), hk.to_string(), head_present));
        }
    }
    pairs
}

/// Detect split-2D MoE expert families (`<prefix>.experts.<e>.<role>.weight`) in BF16.
fn detect_split_2d_moe_groups(
    loaded: &LoadedSafetensors,
    consumed: &BTreeSet<String>,
) -> Vec<(String, String, String, Vec<String>)> {
    let mut grouped: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name) || meta.dtype != "BF16" || meta.shape.len() != 2 {
            continue;
        }
        if let Some(pos) = name.find(".experts.") {
            let prefix = &name[..pos];
            let rest = &name[pos + ".experts.".len()..];
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() == 3 && parts[2] == "weight" {
                if let Ok(e_idx) = parts[0].parse::<usize>() {
                    let role = parts[1].to_string();
                    grouped
                        .entry((prefix.to_string(), role))
                        .or_default()
                        .insert(e_idx, name.clone());
                }
            }
        }
    }

    let mut out = Vec::new();
    for ((prefix, role), exp_map) in grouped {
        let e_cnt = exp_map.len();
        if e_cnt < 2 {
            continue;
        }
        // Require contiguous 0..e_cnt and identical shapes.
        let mut keys = Vec::with_capacity(e_cnt);
        let mut expected_shape: Option<&[usize]> = None;
        let mut valid = true;
        for e in 0..e_cnt {
            let Some(k) = exp_map.get(&e) else {
                valid = false;
                break;
            };
            let sh = loaded.tensors[k].shape.as_slice();
            match expected_shape {
                None => expected_shape = Some(sh),
                Some(exp) if exp != sh => {
                    valid = false;
                    break;
                }
                _ => {}
            }
            keys.push(k.clone());
        }
        if valid {
            let template = format!("{prefix}.experts.{{e}}.{role}.weight");
            out.push((prefix, role, template, keys));
        }
    }
    out
}

fn detect_dense_mlp_prefixes(
    loaded: &LoadedSafetensors,
    consumed: &BTreeSet<String>,
) -> Vec<String> {
    let mut prefixes = Vec::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name) || meta.dtype != "BF16" {
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".gate_proj.weight") {
            let up_k = format!("{prefix}.up_proj.weight");
            let down_k = format!("{prefix}.down_proj.weight");
            if !consumed.contains(&up_k)
                && !consumed.contains(&down_k)
                && loaded.tensors.get(&up_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&down_k).map(|m| m.dtype.as_str()) == Some("BF16")
            {
                prefixes.push(prefix.to_string());
            }
        }
    }
    prefixes
}

fn detect_attn_prefixes(loaded: &LoadedSafetensors, consumed: &BTreeSet<String>) -> Vec<String> {
    let mut prefixes = Vec::new();
    for (name, meta) in &loaded.tensors {
        if consumed.contains(name) || meta.dtype != "BF16" {
            continue;
        }
        if let Some(prefix) = name.strip_suffix(".q_proj.weight") {
            let k_k = format!("{prefix}.k_proj.weight");
            let v_k = format!("{prefix}.v_proj.weight");
            let o_k = format!("{prefix}.o_proj.weight");
            if !consumed.contains(&k_k)
                && !consumed.contains(&v_k)
                && !consumed.contains(&o_k)
                && loaded.tensors.get(&k_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&v_k).map(|m| m.dtype.as_str()) == Some("BF16")
                && loaded.tensors.get(&o_k).map(|m| m.dtype.as_str()) == Some("BF16")
            {
                prefixes.push(prefix.to_string());
            }
        }
    }
    prefixes
}

