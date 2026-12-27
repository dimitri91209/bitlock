// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Full checkpoint quantizer, detector, and lossless verifier for GPTQ INT4 `.safetensors`
//! models (`FormatId::GptqInt4SplitThreeBitCore = 13`).
//!
//! 100% pure integer (`0` hardware float math).
//!
//! Used by: `crate::next_gen_codec::{quantize_model, verify_lossless}`, `bitlock` CLI.
//! Calls: `super::{encode_gptq_int4_split_core, decode_gptq_int4_split_core}`,
//!        `crate::next_gen_codec::{anchor_and_pack, binary_format, safetensors_io}`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    le_bytes_to_u16_vec, le_bytes_to_u32_vec, u16_slice_to_le_bytes, u32_slice_to_le_bytes,
    FormatId, SourceLayout, TensorDescriptor, TensorDescriptorMap,
};
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    compute_gidx_column_permutation, decode_gptq_int4_moe_3d_slab, decode_gptq_int4_split_core,
    encode_gptq_int4_moe_3d_slab, encode_gptq_int4_split_core, GptqInt4RawInput,
    GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
};
use crate::next_gen_codec::quantize_model::QuantizeSummary;
use crate::next_gen_codec::safetensors_io::{
    copy_checkpoint_sidecar_files, maybe_stamp_sampling_defaults_for_output, parent_dir_or_dot,
    shard_order_zero_last, write_aligned_safetensors, write_checkpoint_index_json_if_needed,
    LoadedSafetensors, OutputTensor, SafetensorsHeaderIndex,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

fn collect_safetensors_files(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return vec![path.to_path_buf()];
    }
    let mut out = Vec::new();
    if let Ok(rd) = std::fs::read_dir(path) {
        for entry in rd.flatten() {
            let p = entry.path();
            if p.extension().and_then(|e| e.to_str()) == Some("safetensors") {
                out.push(p);
            }
        }
    }
    out.sort();
    out
}

/// Header-only check (`0` weight bytes read): returns `true` when `path` is an unmodified
/// GPTQ INT4 checkpoint (contains `*.qweight` + `*.scales` + `*.qzeros` + `*.g_idx` and is
/// not already quantized with `lossless_dyadic_integer_v1` or legacy `.bitlock_desc`).
pub fn is_gptq_int4_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_files(path);
    if shards.is_empty() {
        return false;
    }
    let mut has_qweight = false;
    let mut has_scales = false;
    let mut has_qzeros = false;
    let mut has_gidx = false;
    for shard in &shards {
        let Ok(idx) = SafetensorsHeaderIndex::open_header_only(shard) else {
            return false;
        };
        if idx
            .metadata
            .get("codec_family")
            .map(String::as_str)
            == Some("lossless_dyadic_integer_v1")
            || idx.metadata.contains_key("tensor_descriptors_json")
        {
            return false;
        }
        for (name, _) in &idx.tensors {
            if name.ends_with(".bitlock_desc") || name.ends_with(".bitlock_plane") {
                return false;
            }
            if name.ends_with(".qweight") {
                has_qweight = true;
            } else if name.ends_with(".scales") {
                has_scales = true;
            } else if name.ends_with(".qzeros") {
                has_qzeros = true;
            } else if name.ends_with(".g_idx") {
                has_gidx = true;
            }
        }
    }
    has_qweight && has_scales && has_qzeros && has_gidx
}

fn le_bytes_to_i32_vec(bytes: &[u8]) -> Result<Vec<i32>, String> {
    if bytes.len() % 4 != 0 {
        return Err(format!("i32 byte slice len {} not multiple of 4", bytes.len()));
    }
    Ok(bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect())
}

fn i32_slice_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Parse Split-2D MoE GPTQ prefix into `(layer_mlp_prefix, expert_idx, role)`.
fn parse_split_2d_gptq_prefix(prefix: &str) -> Option<(String, usize, String)> {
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

/// Group sibling GPTQ projections that share identical `g_idx` (e.g., `{q_proj, k_proj, v_proj}`
/// and `{gate_proj, up_proj}`) so `col_perm_u16` is stored once per sibling group.
fn sibling_group_key(prefix: &str) -> Option<String> {
    for suf in [".q_proj", ".k_proj", ".v_proj"] {
        if let Some(stem) = prefix.strip_suffix(suf) {
            return Some(format!("{stem}.qkv_shared"));
        }
    }
    for suf in [".gate_proj", ".up_proj"] {
        if let Some(stem) = prefix.strip_suffix(suf) {
            return Some(format!("{stem}.gate_up_shared"));
        }
    }
    None
}

/// Detect whether a GPTQ checkpoint uses v1 `qzeros + 1` encoding from parsed
/// `config.json` and optional `quantize_config.json` JSON objects.
/// Preserves the GPTQ v1 default (`true`) when fields are absent; returns `false`
/// when `checkpoint_format` is `"gptq_v2"` (case-insensitive) or `qzeros_plus_one`
/// is explicitly `false`.
pub fn detect_qzeros_plus_one_from_config_values(
    config_json: Option<&serde_json::Value>,
    quantize_config_json: Option<&serde_json::Value>,
) -> bool {
    let check_obj = |obj: &serde_json::Value| -> Option<bool> {
        if let Some(flag) = obj.get("qzeros_plus_one").and_then(|v| v.as_bool()) {
            return Some(flag);
        }
        if let Some(fmt) = obj.get("checkpoint_format").and_then(|v| v.as_str()) {
            if fmt.eq_ignore_ascii_case("gptq_v2") {
                return Some(false);
            }
            if fmt.eq_ignore_ascii_case("gptq") || fmt.eq_ignore_ascii_case("gptq_v1") {
                return Some(true);
            }
        }
        None
    };

    if let Some(cfg) = config_json {
        if let Some(qc) = cfg.get("quantization_config") {
            if let Some(ans) = check_obj(qc) {
                return ans;
            }
        }
        if let Some(ans) = check_obj(cfg) {
            return ans;
        }
    }
    if let Some(qc) = quantize_config_json {
        if let Some(inner) = qc.get("quantization_config") {
            if let Some(ans) = check_obj(inner) {
                return ans;
            }
        }
        if let Some(ans) = check_obj(qc) {
            return ans;
        }
    }
    true
}

/// Detect `qzeros_plus_one` from `config.json` (and optional `quantize_config.json`)
/// inside `checkpoint_dir`, preserving the GPTQ v1 default (`true`) when absent.
pub fn detect_qzeros_plus_one_from_dir(checkpoint_dir: &Path) -> bool {
    let read_json = |fname: &str| -> Option<serde_json::Value> {
        let p = checkpoint_dir.join(fname);
        let text = std::fs::read_to_string(p).ok()?;
        serde_json::from_str(&text).ok()
    };
    let cfg = read_json("config.json");
    let qcfg = read_json("quantize_config.json");
    detect_qzeros_plus_one_from_config_values(cfg.as_ref(), qcfg.as_ref())
}

/// Quantize a single GPTQ INT4 `.safetensors` shard into `FormatId::GptqInt4SplitThreeBitCore = 13`
/// (with `BF16` `embed_tokens` / `lm_head` encoded via `Bf16ChainedPopcount12OctDirect` + `ExactFunnel`).
pub fn quantize_gptq_int4_safetensors_file(
    input_path: &Path,
    output_path: &Path,
) -> Result<QuantizeSummary, String> {
    quantize_gptq_int4_safetensors_file_with_stamp(
        input_path,
        output_path,
        Some(parent_dir_or_dot(input_path)),
        None,
    )
}

fn quantize_gptq_int4_safetensors_file_with_stamp(
    input_path: &Path,
    output_path: &Path,
    stamp_from_dir: Option<&Path>,
    stamp_byte_budget: Option<usize>,
) -> Result<QuantizeSummary, String> {
    let loaded = LoadedSafetensors::open(input_path)?;
    let original_bytes = loaded.file_len();
    let qzeros_plus_one = detect_qzeros_plus_one_from_dir(parent_dir_or_dot(input_path));

    // Discover all GPTQ linear prefixes (`<prefix>.qweight` with companion scales/qzeros/g_idx)
    let mut gptq_prefixes: Vec<String> = Vec::new();
    let mut consumed_tensors: BTreeSet<String> = BTreeSet::new();
    for name in loaded.tensors.keys() {
        if let Some(prefix) = name.strip_suffix(".qweight") {
            let sc_k = format!("{prefix}.scales");
            let qz_k = format!("{prefix}.qzeros");
            let gi_k = format!("{prefix}.g_idx");
            if loaded.tensors.contains_key(&sc_k)
                && loaded.tensors.contains_key(&qz_k)
                && loaded.tensors.contains_key(&gi_k)
            {
                gptq_prefixes.push(prefix.to_string());
                consumed_tensors.insert(name.clone());
                consumed_tensors.insert(sc_k);
                consumed_tensors.insert(qz_k);
                consumed_tensors.insert(gi_k);
                let bias_k = format!("{prefix}.bias");
                if loaded.tensors.contains_key(&bias_k) {
                    consumed_tensors.insert(bias_k);
                }
            }
        }
    }
    gptq_prefixes.sort();

    // Detect shared g_idx within sibling 2D groups (`{q,k,v}`, `{gate,up}`)
    let mut sibling_members: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for prefix in &gptq_prefixes {
        if loaded.tensors[&format!("{prefix}.qweight")].shape.len() != 2 {
            continue;
        }
        if let Some(gk) = sibling_group_key(prefix) {
            sibling_members.entry(gk).or_default().push(prefix.clone());
        }
    }
    let mut shared_perm_ref_by_prefix: BTreeMap<String, String> = BTreeMap::new();
    let mut shared_perm_tensors: BTreeMap<String, Vec<u16>> = BTreeMap::new();
    for (gk, members) in &sibling_members {
        if members.len() < 2 {
            continue;
        }
        let first_gi = loaded.tensor_bytes(&format!("{}.g_idx", members[0]))?;
        let all_same = members.iter().skip(1).all(|m| {
            loaded
                .tensor_bytes(&format!("{m}.g_idx"))
                .map(|b| b == first_gi)
                .unwrap_or(false)
        });
        if all_same {
            let g_idx_i32 = le_bytes_to_i32_vec(first_gi)?;
            let sc_meta = &loaded.tensors[&format!("{}.scales", members[0])];
            let num_groups = sc_meta.shape[0];
            let group_size = g_idx_i32.len() / num_groups.max(1);
            if let Ok((col_perm_u16, is_ident)) =
                compute_gidx_column_permutation(&g_idx_i32, group_size)
            {
                if !is_ident {
                    let tensor_name = format!("{gk}.col_perm_u16");
                    for m in members {
                        shared_perm_ref_by_prefix.insert(m.clone(), tensor_name.clone());
                    }
                    shared_perm_tensors.insert(tensor_name, col_perm_u16);
                }
            }
        }
    }

    let mut output_tensors: Vec<OutputTensor> = Vec::new();
    let mut descriptors: TensorDescriptorMap = BTreeMap::new();
    let mut encoded_count = 0usize;
    let mut passthrough_count = 0usize;
    let mut fused_moe_slabs = 0usize;

    // Emit shared col_perm_u16 tensors first
    for (perm_name, perm_u16) in &shared_perm_tensors {
        output_tensors.push(OutputTensor {
            name: perm_name.clone(),
            dtype: "U16".to_string(),
            shape: vec![perm_u16.len()],
            data: u16_slice_to_le_bytes(perm_u16),
        });
    }

    // Separate native 3D `[E, ...]` slabs, Split-2D MoE expert groups, and dense 2D GPTQ projections.
    let mut native_3d_prefixes: Vec<String> = Vec::new();
    let mut moe_groups: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    let mut dense_prefixes: Vec<String> = Vec::new();
    for prefix in &gptq_prefixes {
        let qw_shape = &loaded.tensors[&format!("{prefix}.qweight")].shape;
        if qw_shape.len() == 3 && qw_shape[0] >= 2 {
            native_3d_prefixes.push(prefix.clone());
        } else if let Some((layer_mlp, exp_idx, role)) = parse_split_2d_gptq_prefix(prefix) {
            moe_groups
                .entry((layer_mlp, role))
                .or_default()
                .insert(exp_idx, prefix.clone());
        } else {
            dense_prefixes.push(prefix.clone());
        }
    }

    // Encode native 3D `[E, ...]` GPTQ `.qweight` slabs into contiguous 3D slabs.
    native_3d_prefixes.sort();
    for prefix in &native_3d_prefixes {
        let qw_name = format!("{prefix}.qweight");
        let sc_name = format!("{prefix}.scales");
        let qz_name = format!("{prefix}.qzeros");
        let gi_name = format!("{prefix}.g_idx");
        let bias_name = format!("{prefix}.bias");
        let qw_meta = &loaded.tensors[&qw_name];
        let sc_meta = &loaded.tensors[&sc_name];
        let qz_meta = &loaded.tensors[&qz_name];
        let gi_meta = &loaded.tensors[&gi_name];

        let num_experts = qw_meta.shape[0];
        let num_cols = qw_meta.shape[1] * 8;
        let num_rows = qw_meta.shape[2];
        let valid_shapes = sc_meta.shape.len() == 3
            && sc_meta.shape[0] == num_experts
            && sc_meta.shape[2] == num_rows
            && qz_meta.shape.len() == 3
            && qz_meta.shape[0] == num_experts
            && sc_meta.shape[1] > 0
            && (num_cols % sc_meta.shape[1]) == 0;
        let mut encoded_ok = false;
        if valid_shapes {
            let num_groups = sc_meta.shape[1];
            let group_size = num_cols / num_groups;
            let qweight_all = le_bytes_to_u32_vec(loaded.tensor_bytes(&qw_name)?)?;
            let scales_all = le_bytes_to_u16_vec(loaded.tensor_bytes(&sc_name)?)?;
            let qzeros_all = le_bytes_to_u32_vec(loaded.tensor_bytes(&qz_name)?)?;
            let g_idx_all = le_bytes_to_i32_vec(loaded.tensor_bytes(&gi_name)?)?;
            let bias_all: Option<Vec<u16>> = if loaded.tensors.contains_key(&bias_name) {
                Some(le_bytes_to_u16_vec(loaded.tensor_bytes(&bias_name)?)?)
            } else {
                None
            };
            let qw_stride = (num_cols / 8) * num_rows;
            let sc_stride = num_groups * num_rows;
            let qz_stride = num_groups * (num_rows / 8);
            let shared_gidx = gi_meta.shape == [num_cols] && g_idx_all.len() == num_cols;
            let per_exp_gidx =
                gi_meta.shape == [num_experts, num_cols] && g_idx_all.len() == num_experts * num_cols;
            if qweight_all.len() == num_experts * qw_stride
                && scales_all.len() == num_experts * sc_stride
                && qzeros_all.len() == num_experts * qz_stride
                && (shared_gidx || per_exp_gidx)
            {
                let raw_inputs: Vec<GptqInt4RawInput<'_>> = (0..num_experts)
                    .map(|e| GptqInt4RawInput {
                        num_rows,
                        num_cols,
                        group_size,
                        qweight_u32: &qweight_all[e * qw_stride..(e + 1) * qw_stride],
                        scales_fp16: &scales_all[e * sc_stride..(e + 1) * sc_stride],
                        qzeros_u32: &qzeros_all[e * qz_stride..(e + 1) * qz_stride],
                        g_idx_i32: if shared_gidx {
                            &g_idx_all
                        } else {
                            &g_idx_all[e * num_cols..(e + 1) * num_cols]
                        },
                        bias_fp16: bias_all.as_ref().and_then(|b| {
                            if b.len() == num_experts * num_rows {
                                Some(&b[e * num_rows..(e + 1) * num_rows])
                            } else {
                                None
                            }
                        }),
                        qzeros_plus_one,
                        omit_inline_col_perm: false,
                    })
                    .collect();
                if let Ok(encoded) = encode_gptq_int4_moe_3d_slab(&raw_inputs) {
                    let logical_name = format!("{prefix}.weight");
                    output_tensors.push(OutputTensor {
                        name: format!("{logical_name}.weight_buf1_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf1_u32.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf1_u32),
                    });
                    output_tensors.push(OutputTensor {
                        name: format!("{logical_name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![encoded.buf2_u32.len()],
                        data: u32_slice_to_le_bytes(&encoded.buf2_u32),
                    });
                    descriptors.insert(
                        logical_name,
                        TensorDescriptor {
                            format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
                            orig_dtype: "GPTQ_I4".to_string(),
                            orig_shape: vec![num_experts, num_rows, num_cols],
                            flags: encoded.buf1_header.flags,
                            source_layout: SourceLayout::Native3dExperts,
                            source_name_template: Some(prefix.clone()),
                            shared_column_shift_ref: None,
                            paired_perm_group: None,
                            tied_target_ref: None,
                        },
                    );
                    encoded_count += 1;
                    fused_moe_slabs += 1;
                    encoded_ok = true;
                }
            }
        }
        if !encoded_ok {
            // Unencodable native 3D GPTQ slab (e.g. non-identity g_idx or non-zero bias):
            // pass raw component tensors through verbatim so zero bytes are lost.
            for key in [qw_name, sc_name, qz_name, gi_name, bias_name] {
                if let Some(meta) = loaded.tensors.get(&key) {
                    let raw = loaded.tensor_bytes(&key)?;
                    output_tensors.push(OutputTensor {
                        name: key.clone(),
                        dtype: meta.dtype.clone(),
                        shape: meta.shape.clone(),
                        data: raw.to_vec(),
                    });
                    descriptors.insert(
                        key,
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
                        },
                    );
                    passthrough_count += 1;
                }
            }
        }
    }

    // Encode Split-2D MoE expert groups into contiguous `3D [E, M, K]` slabs.
    for ((layer_mlp, role), expert_map) in moe_groups {
        let num_experts = expert_map.len();
        let is_contiguous = expert_map.keys().enumerate().all(|(i, &k)| i == k);
        if num_experts == 0 || !is_contiguous {
            for pfx in expert_map.values() {
                dense_prefixes.push(pfx.clone());
            }
            continue;
        }
        struct OwnedExpert {
            num_rows: usize,
            num_cols: usize,
            group_size: usize,
            qweight_u32: Vec<u32>,
            scales_fp16: Vec<u16>,
            qzeros_u32: Vec<u32>,
            g_idx_i32: Vec<i32>,
            bias_fp16: Option<Vec<u16>>,
        }
        let mut owned: Vec<OwnedExpert> = Vec::with_capacity(num_experts);
        for exp_idx in 0..num_experts {
            let pfx = &expert_map[&exp_idx];
            let qw_name = format!("{pfx}.qweight");
            let sc_name = format!("{pfx}.scales");
            let qz_name = format!("{pfx}.qzeros");
            let gi_name = format!("{pfx}.g_idx");
            let bias_name = format!("{pfx}.bias");
            let qw_meta = &loaded.tensors[&qw_name];
            let sc_meta = &loaded.tensors[&sc_name];
            let num_cols = qw_meta.shape[0] * 8;
            let num_rows = qw_meta.shape[1];
            let num_groups = sc_meta.shape[0];
            let group_size = num_cols / num_groups;
            owned.push(OwnedExpert {
                num_rows,
                num_cols,
                group_size,
                qweight_u32: le_bytes_to_u32_vec(loaded.tensor_bytes(&qw_name)?)?,
                scales_fp16: le_bytes_to_u16_vec(loaded.tensor_bytes(&sc_name)?)?,
                qzeros_u32: le_bytes_to_u32_vec(loaded.tensor_bytes(&qz_name)?)?,
                g_idx_i32: le_bytes_to_i32_vec(loaded.tensor_bytes(&gi_name)?)?,
                bias_fp16: if loaded.tensors.contains_key(&bias_name) {
                    Some(le_bytes_to_u16_vec(loaded.tensor_bytes(&bias_name)?)?)
                } else {
                    None
                },
            });
        }
        let raw_inputs: Vec<GptqInt4RawInput<'_>> = owned
            .iter()
            .map(|e| GptqInt4RawInput {
                num_rows: e.num_rows,
                num_cols: e.num_cols,
                group_size: e.group_size,
                qweight_u32: &e.qweight_u32,
                scales_fp16: &e.scales_fp16,
                qzeros_u32: &e.qzeros_u32,
                g_idx_i32: &e.g_idx_i32,
                bias_fp16: e.bias_fp16.as_deref(),
                qzeros_plus_one,
                omit_inline_col_perm: false,
            })
            .collect();
        match encode_gptq_int4_moe_3d_slab(&raw_inputs) {
            Ok(encoded) => {
                let logical_name = format!("{layer_mlp}.{role}.moe_3d_slab");
                let num_rows = owned[0].num_rows;
                let num_cols = owned[0].num_cols;
                output_tensors.push(OutputTensor {
                    name: format!("{logical_name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![encoded.buf1_u32.len()],
                    data: u32_slice_to_le_bytes(&encoded.buf1_u32),
                });
                output_tensors.push(OutputTensor {
                    name: format!("{logical_name}.weight_buf2_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![encoded.buf2_u32.len()],
                    data: u32_slice_to_le_bytes(&encoded.buf2_u32),
                });
                descriptors.insert(
                    logical_name,
                    TensorDescriptor {
                        format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
                        orig_dtype: "GPTQ_I4".to_string(),
                        orig_shape: vec![num_experts, num_rows, num_cols],
                        flags: encoded.buf1_header.flags,
                        source_layout: SourceLayout::Split2dExperts,
                        source_name_template: Some(format!("{layer_mlp}.experts.{{e}}.{role}")),
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                encoded_count += 1;
                fused_moe_slabs += 1;
            }
            Err(_) => {
                for pfx in expert_map.values() {
                    dense_prefixes.push(pfx.clone());
                }
            }
        }
    }

    // Encode all dense 2D GPTQ INT4 projections
    dense_prefixes.sort();
    for prefix in &dense_prefixes {
        let qw_name = format!("{prefix}.qweight");
        let sc_name = format!("{prefix}.scales");
        let qz_name = format!("{prefix}.qzeros");
        let gi_name = format!("{prefix}.g_idx");
        let bias_name = format!("{prefix}.bias");

        let qw_meta = &loaded.tensors[&qw_name];
        let sc_meta = &loaded.tensors[&sc_name];
        let num_cols = qw_meta.shape[0] * 8;
        let num_rows = qw_meta.shape[1];
        let num_groups = sc_meta.shape[0];
        let group_size = num_cols / num_groups;

        let qweight_u32 = le_bytes_to_u32_vec(loaded.tensor_bytes(&qw_name)?)?;
        let scales_fp16 = le_bytes_to_u16_vec(loaded.tensor_bytes(&sc_name)?)?;
        let qzeros_u32 = le_bytes_to_u32_vec(loaded.tensor_bytes(&qz_name)?)?;
        let g_idx_i32 = le_bytes_to_i32_vec(loaded.tensor_bytes(&gi_name)?)?;
        let bias_vec: Option<Vec<u16>> = if loaded.tensors.contains_key(&bias_name) {
            Some(le_bytes_to_u16_vec(loaded.tensor_bytes(&bias_name)?)?)
        } else {
            None
        };

        let shared_perm_ref = shared_perm_ref_by_prefix.get(prefix).cloned();
        let raw_in = GptqInt4RawInput {
            num_rows,
            num_cols,
            group_size,
            qweight_u32: &qweight_u32,
            scales_fp16: &scales_fp16,
            qzeros_u32: &qzeros_u32,
            g_idx_i32: &g_idx_i32,
            bias_fp16: bias_vec.as_deref(),
            qzeros_plus_one,
            omit_inline_col_perm: shared_perm_ref.is_some(),
        };
        let encoded = encode_gptq_int4_split_core(&raw_in)?;

        // Logical weight name uses `<prefix>.weight` so `NextGenTransformerRunner` resolves it identically!
        let logical_name = format!("{prefix}.weight");
        output_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf1_u32"),
            dtype: "U32".to_string(),
            shape: vec![encoded.buf1_u32.len()],
            data: u32_slice_to_le_bytes(&encoded.buf1_u32),
        });
        output_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf2_u32"),
            dtype: "U32".to_string(),
            shape: vec![encoded.buf2_u32.len()],
            data: u32_slice_to_le_bytes(&encoded.buf2_u32),
        });
        descriptors.insert(
            logical_name,
            TensorDescriptor {
                format_id: GPTQ_INT4_SPLIT_CORE_FORMAT_ID,
                orig_dtype: "GPTQ_I4".to_string(),
                orig_shape: vec![num_rows, num_cols],
                flags: encoded.buf1_header.flags,
                source_layout: SourceLayout::Dense2d,
                source_name_template: Some(prefix.clone()),
                shared_column_shift_ref: shared_perm_ref,
                paired_perm_group: None,
                tied_target_ref: None,
            },
        );
        encoded_count += 1;
    }

    // Encode remaining BF16/FP16 tensors (`embed_tokens.weight`, `lm_head.weight`, lowered convs, 3D slabs, 1D layernorms)
    let mut conv_lowered_count = 0usize;
    for (name, meta) in &loaded.tensors {
        if consumed_tensors.contains(name) {
            continue;
        }
        let raw_bytes = loaded.tensor_bytes(name)?;
        let conv_info = if matches!(meta.dtype.as_str(), "BF16" | "F16") {
            crate::next_gen_codec::conv_lowering::classify_conv_lowering(name, &meta.shape)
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
                        // Only encode native 3D MoE expert slabs (matching `quantize_model.rs`);
                        // keep `[1, N, D]` multimodal `cls_token` / `pos_embed` / `embed_positions` verbatim.
                        &[e, m, k]
                            if e >= 2
                                && m > 0
                                && k > 0
                                && name.contains("experts.")
                                && (name.ends_with("_proj") || name.ends_with(".weight")) =>
                        {
                            Some((e, m, k, SourceLayout::Native3dExperts))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            });
        if let Some((num_experts, m, k, source_layout)) = target_layout {
            let is_head = name == "lm_head.weight" || name.ends_with(".lm_head.weight");
            let w_u16 = le_bytes_to_u16_vec(raw_bytes)?;
            let candidate_opts: Vec<Bf16EncodeOptions> = if meta.dtype == "F16" {
                vec![Bf16EncodeOptions {
                    format_id: FormatId::Fp16SubtractiveFourOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                }]
            } else if is_head && num_experts == 1 && m >= 8192 {
                // Keep ExactFunnel on large BF16 lm_head when it strictly shrinks; fall back to
                // FormatId::Bf16SubtractiveSevenOctave (Mode 0..3 + deep_bands + inline -0.0) otherwise.
                vec![
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: true,
                        emit_funnel_norms: true,
                        has_column_shift: false,
                    },
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16SubtractiveSevenOctave,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    },
                ]
            } else if num_experts == 1 {
                // Try Format 2 first (smaller on TinyLlama embed_tokens: 91.97 MB vs 94.13 MB Format 10),
                // falling back to Format 10 (Mode 0..3 + deep_bands + inline -0.0) so 0 2D BF16 stay Passthrough.
                vec![
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                        has_o1_row_offsets: true,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    },
                    Bf16EncodeOptions {
                        format_id: FormatId::Bf16SubtractiveSevenOctave,
                        has_o1_row_offsets: false,
                        plane_a_is_8bit: false,
                        emit_funnel_norms: false,
                        has_column_shift: false,
                    },
                ]
            } else {
                // 3D BF16 slabs use SubtractiveSevenOctave (Format 10) directly (0 Row-CSR/Tail-CSR).
                vec![Bf16EncodeOptions {
                    format_id: FormatId::Bf16SubtractiveSevenOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                }]
            };
            let align_up_256 = |n: usize| (n + 255) & !255;
            let mut chosen = None;
            for opts in candidate_opts {
                let enc = encode_bf16_tensor(&w_u16, num_experts, m, k, &[], opts)?;
                let buf2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
                let enc_bytes_aligned =
                    align_up_256(enc.buf1_u32.len() * 4) + align_up_256(buf2_words.len() * 4);
                if enc_bytes_aligned < raw_bytes.len() {
                    chosen = Some((opts, enc));
                    break;
                }
            }
            if let Some((opts, enc)) = chosen {
                let buf2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_u32.len()],
                    data: u32_slice_to_le_bytes(&enc.buf1_u32),
                });
                if !buf2_words.is_empty() {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![buf2_words.len()],
                        data: u32_slice_to_le_bytes(buf2_words),
                    });
                }
                descriptors.insert(
                    name.clone(),
                    TensorDescriptor {
                        format_id: opts.format_id.as_u32(),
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

        // 1D norms or non-shrinking tensors stay verbatim Passthrough
        output_tensors.push(OutputTensor {
            name: name.clone(),
            dtype: meta.dtype.clone(),
            shape: meta.shape.clone(),
            data: raw_bytes.to_vec(),
        });
        descriptors.insert(
            name.clone(),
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
            },
        );
        passthrough_count += 1;
    }

    let mut metadata = loaded.metadata.clone();
    metadata.insert("codec_schema_version".to_string(), "1.0.0".to_string());
    metadata.insert(
        "codec_family".to_string(),
        "lossless_dyadic_integer_v1".to_string(),
    );
    metadata.insert(
        "speculative_mode".to_string(),
        "gptq_int4_split_three_bit_core".to_string(),
    );
    let desc_json = serde_json::to_string(&descriptors)
        .map_err(|e| format!("Failed to serialize tensor_descriptors_json: {e}"))?;
    metadata.insert("tensor_descriptors_json".to_string(), desc_json);
    if let Some(src_dir) = stamp_from_dir {
        maybe_stamp_sampling_defaults_for_output(
            src_dir,
            &mut metadata,
            &output_tensors,
            stamp_byte_budget.unwrap_or(original_bytes),
        )?;
    }

    let quantized_bytes = write_aligned_safetensors(output_path, &metadata, &output_tensors)?;
    Ok(QuantizeSummary {
        original_bytes,
        quantized_bytes,
        encoded_count,
        passthrough_count,
        fused_moe_slabs,
        conv_lowered_count,
    })
}

/// Quantize a GPTQ INT4 checkpoint directory (copying `config.json`, `tokenizer.json`, etc.).
pub fn quantize_gptq_int4_checkpoint_dir(
    input_dir: &Path,
    output_dir: &Path,
) -> Result<QuantizeSummary, String> {
    let mut total = QuantizeSummary {
        original_bytes: 0,
        quantized_bytes: 0,
        encoded_count: 0,
        passthrough_count: 0,
        fused_moe_slabs: 0,
        conv_lowered_count: 0,
    };
    let shard_names = copy_checkpoint_sidecar_files(input_dir, output_dir)?;
    let mut total_orig_file_bytes = 0usize;
    for fname in &shard_names {
        let src = input_dir.join(fname);
        total_orig_file_bytes += std::fs::metadata(&src)
            .map_err(|e| format!("Failed to stat {}: {e}", src.display()))?
            .len() as usize;
    }
    let mut new_weight_map: BTreeMap<String, String> = BTreeMap::new();
    for s_idx in shard_order_zero_last(shard_names.len()) {
        let fname = &shard_names[s_idx];
        let src = input_dir.join(fname);
        let dst = output_dir.join(fname);
        let stamp_budget =
            (s_idx == 0).then(|| total_orig_file_bytes.saturating_sub(total.quantized_bytes));
        let s = quantize_gptq_int4_safetensors_file_with_stamp(
            &src,
            &dst,
            (s_idx == 0).then_some(input_dir),
            stamp_budget,
        )?;
        if shard_names.len() > 1 || input_dir.join("model.safetensors.index.json").exists() {
            let out_idx = SafetensorsHeaderIndex::open_header_only(&dst)?;
            for tname in out_idx.tensors.keys() {
                new_weight_map.insert(tname.clone(), fname.clone());
            }
        }
        total.original_bytes += s.original_bytes;
        total.quantized_bytes += s.quantized_bytes;
        total.encoded_count += s.encoded_count;
        total.passthrough_count += s.passthrough_count;
        total.fused_moe_slabs += s.fused_moe_slabs;
        total.conv_lowered_count += s.conv_lowered_count;
    }
    write_checkpoint_index_json_if_needed(
        input_dir,
        output_dir,
        shard_names.len(),
        total.quantized_bytes,
        &new_weight_map,
    )?;
    Ok(total)
}

/// Bit-exact verification helper for one `FormatId::GptqInt4SplitThreeBitCore` descriptor.
pub fn verify_gptq_int4_descriptor_lossless<FHas, FBytes>(
    has_orig_key: &FHas,
    get_orig_bytes: &FBytes,
    quant: &LoadedSafetensors,
    logical_name: &str,
    desc: &TensorDescriptor,
    covered_orig: &mut BTreeSet<String>,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FHas: Fn(&str) -> bool,
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    let prefix = desc
        .source_name_template
        .as_deref()
        .or_else(|| logical_name.strip_suffix(".weight"))
        .ok_or_else(|| format!("GPTQ descriptor '{}' missing source prefix", logical_name))?;
    let buf1_name = format!("{logical_name}.weight_buf1_u32");
    let buf2_name = format!("{logical_name}.weight_buf2_u32");
    let buf1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&buf1_name)?)?;
    let buf2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&buf2_name)?)?;

    if desc.source_layout == SourceLayout::Native3dExperts {
        let decoded_experts = decode_gptq_int4_moe_3d_slab(&buf1_u32, &buf2_u32)?;
        let mut concat_qw = Vec::new();
        let mut concat_sc = Vec::new();
        let mut concat_qz = Vec::new();
        let mut concat_gi = Vec::new();
        let mut concat_bias = Vec::new();
        for decoded in &decoded_experts {
            concat_qw.extend_from_slice(&decoded.qweight_u32);
            concat_sc.extend_from_slice(&decoded.scales_fp16);
            concat_qz.extend_from_slice(&decoded.qzeros_u32);
            concat_gi.extend_from_slice(&decoded.g_idx_i32);
            concat_bias.extend_from_slice(&decoded.bias_fp16);
        }
        let qw_k = format!("{prefix}.qweight");
        let sc_k = format!("{prefix}.scales");
        let qz_k = format!("{prefix}.qzeros");
        let gi_k = format!("{prefix}.g_idx");
        let bias_k = format!("{prefix}.bias");
        if get_orig_bytes(&qw_k)? != u32_slice_to_le_bytes(&concat_qw) {
            mismatches.push(format!("{qw_k}: GPTQ native 3D MoE qweight bit mismatch"));
        }
        if get_orig_bytes(&sc_k)? != u16_slice_to_le_bytes(&concat_sc) {
            mismatches.push(format!("{sc_k}: GPTQ native 3D MoE scales bit mismatch"));
        }
        if get_orig_bytes(&qz_k)? != u32_slice_to_le_bytes(&concat_qz) {
            mismatches.push(format!("{qz_k}: GPTQ native 3D MoE qzeros bit mismatch"));
        }
        let orig_gi = get_orig_bytes(&gi_k)?;
        let gi_concat_bytes = i32_slice_to_le_bytes(&concat_gi);
        let first_gi_bytes = i32_slice_to_le_bytes(&decoded_experts[0].g_idx_i32);
        let gi_matches_shared = orig_gi == first_gi_bytes
            && decoded_experts
                .iter()
                .all(|d| d.g_idx_i32 == decoded_experts[0].g_idx_i32);
        if orig_gi != gi_concat_bytes && !gi_matches_shared {
            mismatches.push(format!("{gi_k}: GPTQ native 3D MoE g_idx bit mismatch"));
        }
        covered_orig.insert(qw_k);
        covered_orig.insert(sc_k);
        covered_orig.insert(qz_k);
        covered_orig.insert(gi_k);
        if has_orig_key(&bias_k) {
            if get_orig_bytes(&bias_k)? != u16_slice_to_le_bytes(&concat_bias) {
                mismatches.push(format!("{bias_k}: GPTQ native 3D MoE bias bit mismatch"));
            }
            covered_orig.insert(bias_k);
        }
        return Ok(());
    }

    if desc.source_layout == SourceLayout::Split2dExperts {
        let decoded_experts = decode_gptq_int4_moe_3d_slab(&buf1_u32, &buf2_u32)?;
        for (exp_idx, decoded) in decoded_experts.iter().enumerate() {
            let exp_pfx = prefix.replace("{e}", &exp_idx.to_string());
            let qw_k = format!("{exp_pfx}.qweight");
            let sc_k = format!("{exp_pfx}.scales");
            let qz_k = format!("{exp_pfx}.qzeros");
            let gi_k = format!("{exp_pfx}.g_idx");
            let bias_k = format!("{exp_pfx}.bias");
            if get_orig_bytes(&qw_k)? != u32_slice_to_le_bytes(&decoded.qweight_u32) {
                mismatches.push(format!("{qw_k}: GPTQ 3D MoE qweight bit mismatch"));
            }
            if get_orig_bytes(&sc_k)? != u16_slice_to_le_bytes(&decoded.scales_fp16) {
                mismatches.push(format!("{sc_k}: GPTQ 3D MoE scales bit mismatch"));
            }
            if get_orig_bytes(&qz_k)? != u32_slice_to_le_bytes(&decoded.qzeros_u32) {
                mismatches.push(format!("{qz_k}: GPTQ 3D MoE qzeros bit mismatch"));
            }
            if get_orig_bytes(&gi_k)? != i32_slice_to_le_bytes(&decoded.g_idx_i32) {
                mismatches.push(format!("{gi_k}: GPTQ 3D MoE g_idx bit mismatch"));
            }
            covered_orig.insert(qw_k);
            covered_orig.insert(sc_k);
            covered_orig.insert(qz_k);
            covered_orig.insert(gi_k);
            if has_orig_key(&bias_k) {
                if get_orig_bytes(&bias_k)? != u16_slice_to_le_bytes(&decoded.bias_fp16) {
                    mismatches.push(format!("{bias_k}: GPTQ 3D MoE bias bit mismatch"));
                }
                covered_orig.insert(bias_k);
            }
        }
        return Ok(());
    }

    let ext_perm: Option<Vec<u16>> = if let Some(ref perm_ref) = desc.shared_column_shift_ref {
        Some(le_bytes_to_u16_vec(quant.tensor_bytes(perm_ref)?)?)
    } else {
        None
    };

    let decoded = decode_gptq_int4_split_core(&buf1_u32, &buf2_u32, ext_perm.as_deref())?;

    let qw_k = format!("{prefix}.qweight");
    let sc_k = format!("{prefix}.scales");
    let qz_k = format!("{prefix}.qzeros");
    let gi_k = format!("{prefix}.g_idx");
    let bias_k = format!("{prefix}.bias");

    if get_orig_bytes(&qw_k)? != u32_slice_to_le_bytes(&decoded.qweight_u32) {
        mismatches.push(format!("{qw_k}: bit mismatch"));
    }
    if get_orig_bytes(&sc_k)? != u16_slice_to_le_bytes(&decoded.scales_fp16) {
        mismatches.push(format!("{sc_k}: bit mismatch"));
    }
    if get_orig_bytes(&qz_k)? != u32_slice_to_le_bytes(&decoded.qzeros_u32) {
        mismatches.push(format!("{qz_k}: bit mismatch"));
    }
    if get_orig_bytes(&gi_k)? != i32_slice_to_le_bytes(&decoded.g_idx_i32) {
        mismatches.push(format!("{gi_k}: bit mismatch"));
    }
    covered_orig.insert(qw_k);
    covered_orig.insert(sc_k);
    covered_orig.insert(qz_k);
    covered_orig.insert(gi_k);
    if has_orig_key(&bias_k) {
        if get_orig_bytes(&bias_k)? != u16_slice_to_le_bytes(&decoded.bias_fp16) {
            mismatches.push(format!("{bias_k}: bit mismatch"));
        }
        covered_orig.insert(bias_k);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn detect_qzeros_plus_one_respects_config_and_v1_default() {
        // Absent configs preserve GPTQ v1 default (`true`)
        assert!(detect_qzeros_plus_one_from_config_values(None, None));
        let empty = json!({});
        assert!(detect_qzeros_plus_one_from_config_values(Some(&empty), None));

        // Standard AutoGPTQ v1 config without `checkpoint_format` defaults to `true`
        let v1_implicit = json!({
            "quantization_config": {
                "bits": 4,
                "group_size": 128,
                "quant_method": "gptq",
                "sym": true
            }
        });
        assert!(detect_qzeros_plus_one_from_config_values(Some(&v1_implicit), None));

        // Explicit `gptq` / `gptq_v1` returns `true`
        let v1_explicit = json!({
            "quantization_config": { "checkpoint_format": "gptq" }
        });
        assert!(detect_qzeros_plus_one_from_config_values(Some(&v1_explicit), None));

        // `gptq_v2` (case-insensitive) in `config.json` returns `false`
        let v2_cfg = json!({
            "quantization_config": { "checkpoint_format": "GPTQ_V2" }
        });
        assert!(!detect_qzeros_plus_one_from_config_values(Some(&v2_cfg), None));

        // `gptq_v2` in sibling `quantize_config.json` returns `false` when `config.json` omits it
        let v2_qcfg = json!({ "checkpoint_format": "gptq_v2" });
        assert!(!detect_qzeros_plus_one_from_config_values(
            Some(&v1_implicit),
            Some(&v2_qcfg)
        ));

        // Explicit boolean `qzeros_plus_one` overrides
        let explicit_false = json!({
            "quantization_config": { "qzeros_plus_one": false, "checkpoint_format": "gptq" }
        });
        assert!(!detect_qzeros_plus_one_from_config_values(
            Some(&explicit_false),
            None
        ));
    }

    #[test]
    fn detect_qzeros_plus_one_from_dir_reads_disk_configs() {
        let dir = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_gptq_qzp1_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create ephemeral dir");

        // Missing config files -> v1 default `true`
        assert!(detect_qzeros_plus_one_from_dir(&dir));

        // `config.json` with `gptq_v2` -> `false`
        std::fs::write(
            dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"gptq","checkpoint_format":"gptq_v2"}}"#,
        )
        .expect("write config.json");
        assert!(!detect_qzeros_plus_one_from_dir(&dir));

        // Standard v1 `config.json` + v2 `quantize_config.json` -> `false`
        std::fs::write(
            dir.join("config.json"),
            r#"{"quantization_config":{"quant_method":"gptq"}}"#,
        )
        .expect("write v1 config.json");
        std::fs::write(
            dir.join("quantize_config.json"),
            r#"{"checkpoint_format":"gptq_v2"}"#,
        )
        .expect("write quantize_config.json");
        assert!(!detect_qzeros_plus_one_from_dir(&dir));

        std::fs::remove_dir_all(&dir).expect("cleanup ephemeral dir");
    }

    #[test]
    fn mixed_gptq_f16_bf16_2d_3d_zero_passthrough_lossless() {
        use crate::next_gen_codec::safetensors_io::encode_aligned_safetensors_bytes;
        use crate::next_gen_codec::verify_lossless::verify_loaded_pair;

        let dir = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_offquant_gptq_mixed_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create ephemeral dir");

        let make_fp16 = |count: usize| -> Vec<u16> {
            (0..count)
                .map(|i| {
                    let sign = ((i * 7) & 1) as u16;
                    let exp = 11u16 + ((i * 3) % 4) as u16;
                    let mant = ((i * 13) & 0x3FF) as u16;
                    (sign << 15) | (exp << 10) | mant
                })
                .collect()
        };
        let make_bf16 = |count: usize| -> Vec<u16> {
            (0..count)
                .map(|i| {
                    if i == 0 {
                        0x8000 // -0.0
                    } else if i == 1 {
                        0x0001 // min subnormal
                    } else {
                        let sign = ((i * 5) & 1) as u16;
                        let exp = 123u16 + ((i * 3) % 4) as u16;
                        let mant = ((i * 11) & 0x7F) as u16;
                        (sign << 15) | (exp << 7) | mant
                    }
                })
                .collect()
        };

        // Synthetic dense GPTQ layer [M=32, K=128, group_size=64] centered near nibble 8
        let (m, k, gs) = (32usize, 128usize, 64usize);
        let ng = k / gs;
        let mut qw = vec![0u32; (k / 8) * m];
        for kw in 0..(k / 8) {
            for r in 0..m {
                let mut packed = 0u32;
                for s in 0..8 {
                    let nib = 6u32 + (((kw * 3 + r + s) % 5) as u32);
                    packed |= nib << (s * 4);
                }
                qw[kw * m + r] = packed;
            }
        }
        let sc: Vec<u16> = vec![0x3C00u16; ng * m];
        let qz: Vec<u32> = vec![0x7777_7777u32; ng * (m / 8)];
        let gi: Vec<i32> = (0..k).map(|c| (c / gs) as i32).collect();

        let tensors = vec![
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.qweight".to_string(),
                dtype: "I32".to_string(),
                shape: vec![k / 8, m],
                data: u32_slice_to_le_bytes(&qw),
            },
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.scales".to_string(),
                dtype: "F16".to_string(),
                shape: vec![ng, m],
                data: u16_slice_to_le_bytes(&sc),
            },
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.qzeros".to_string(),
                dtype: "I32".to_string(),
                shape: vec![ng, m / 8],
                data: u32_slice_to_le_bytes(&qz),
            },
            OutputTensor {
                name: "model.layers.0.mlp.down_proj.g_idx".to_string(),
                dtype: "I32".to_string(),
                shape: vec![k],
                data: i32_slice_to_le_bytes(&gi),
            },
            OutputTensor {
                name: "model.embed_tokens.weight".to_string(),
                dtype: "F16".to_string(),
                shape: vec![64, 128],
                data: u16_slice_to_le_bytes(&make_fp16(64 * 128)),
            },
            OutputTensor {
                name: "lm_head.weight".to_string(),
                dtype: "F16".to_string(),
                shape: vec![64, 128],
                data: u16_slice_to_le_bytes(&make_fp16(64 * 128)),
            },
            OutputTensor {
                name: "model.layers.0.experts.f16_gate_up_proj".to_string(),
                dtype: "F16".to_string(),
                shape: vec![2, 32, 128],
                data: u16_slice_to_le_bytes(&make_fp16(2 * 32 * 128)),
            },
            OutputTensor {
                name: "model.aux_bf16_2d.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![64, 128],
                data: u16_slice_to_le_bytes(&make_bf16(64 * 128)),
            },
            OutputTensor {
                name: "model.aux_bf16_2d_bimodal.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![64, 128],
                data: u16_slice_to_le_bytes(
                    &(0..(64 * 128))
                        .map(|i| {
                            if i == 0 {
                                0x8000 // -0.0
                            } else if i % 2 == 0 {
                                (132u16 << 7) | ((i * 11) & 0x7F) as u16
                            } else {
                                (110u16 << 7) | ((i * 7) & 0x7F) as u16
                            }
                        })
                        .collect::<Vec<u16>>(),
                ),
            },
            OutputTensor {
                name: "model.layers.0.experts.bf16_down_proj".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![2, 32, 128],
                data: u16_slice_to_le_bytes(&make_bf16(2 * 32 * 128)),
            },
            OutputTensor {
                name: "vision_tower.embeddings.pos_embed".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![1, 32, 128],
                data: u16_slice_to_le_bytes(&make_bf16(32 * 128)),
            },
            OutputTensor {
                name: "model.norm.weight".to_string(),
                dtype: "F16".to_string(),
                shape: vec![128],
                data: u16_slice_to_le_bytes(&make_fp16(128)),
            },
        ];

        let orig_path = dir.join("orig.safetensors");
        let quant_path = dir.join("quant.safetensors");
        let orig_bytes = encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap();
        std::fs::write(&orig_path, &orig_bytes).unwrap();

        let summary = quantize_gptq_int4_safetensors_file(&orig_path, &quant_path).unwrap();
        let orig = LoadedSafetensors::open(&orig_path).unwrap();
        let quant = LoadedSafetensors::open(&quant_path).unwrap();
        let report = verify_loaded_pair(&orig, &quant).unwrap();

        let desc_json = quant
            .metadata
            .get("tensor_descriptors_json")
            .expect("descriptors json");
        let descs: TensorDescriptorMap = serde_json::from_str(desc_json).unwrap();

        assert!(
            report.outcome_lossless_match,
            "verify mismatches: {:?}",
            report.mismatches
        );
        assert!(report.quantized_bytes < report.original_bytes);
        // Only the 1D norm and `[1, 32, 128]` multimodal pos_embed stay Passthrough; 0 matrix/expert Passthrough!
        assert_eq!(summary.passthrough_count, 2);
        assert_eq!(summary.encoded_count, 7);
        assert_eq!(
            descs["vision_tower.embeddings.pos_embed"].format_id,
            FormatId::Passthrough.as_u32()
        );
        assert_eq!(
            descs["model.embed_tokens.weight"].format_id,
            FormatId::Fp16SubtractiveFourOctave.as_u32()
        );
        assert_eq!(
            descs["lm_head.weight"].format_id,
            FormatId::Fp16SubtractiveFourOctave.as_u32()
        );
        assert_eq!(
            descs["model.layers.0.experts.f16_gate_up_proj"].format_id,
            FormatId::Fp16SubtractiveFourOctave.as_u32()
        );
        assert_ne!(
            descs["model.aux_bf16_2d.weight"].format_id,
            FormatId::Passthrough.as_u32()
        );
        assert_eq!(
            descs["model.aux_bf16_2d_bimodal.weight"].format_id,
            FormatId::Bf16SubtractiveSevenOctave.as_u32()
        );
        assert_eq!(
            descs["model.layers.0.experts.bf16_down_proj"].format_id,
            FormatId::Bf16SubtractiveSevenOctave.as_u32()
        );

        std::fs::remove_dir_all(&dir).expect("cleanup ephemeral dir");
    }

    #[test]
    fn native_3d_gptq_moe_lossless_roundtrip() {
        use crate::next_gen_codec::safetensors_io::encode_aligned_safetensors_bytes;
        use crate::next_gen_codec::verify_lossless::verify_loaded_pair;

        let dir = PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_fixer7_gptq_3d_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create ephemeral dir");

        let (e_cnt, m, k, gs) = (2usize, 32usize, 128usize, 64usize);
        let ng = k / gs;
        let mut qw = vec![0u32; e_cnt * (k / 8) * m];
        for e in 0..e_cnt {
            for kw in 0..(k / 8) {
                for r in 0..m {
                    let mut packed = 0u32;
                    for s in 0..8 {
                        let nib = 6u32 + (((e * 2 + kw * 3 + r + s) % 5) as u32);
                        packed |= nib << (s * 4);
                    }
                    qw[e * (k / 8) * m + kw * m + r] = packed;
                }
            }
        }
        let sc: Vec<u16> = vec![0x3C00u16; e_cnt * ng * m];
        let qz: Vec<u32> = vec![0x7777_7777u32; e_cnt * ng * (m / 8)];
        let gi_shared: Vec<i32> = (0..k).map(|c| (c / gs) as i32).collect();
        let mut gi_per_exp = Vec::with_capacity(e_cnt * k);
        for _ in 0..e_cnt {
            gi_per_exp.extend_from_slice(&gi_shared);
        }
        let zero_bias: Vec<u16> = vec![0u16; e_cnt * m];

        let tensors = vec![
            // Expert slab 0: shared 1D g_idx [K], no bias
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.qweight".to_string(),
                dtype: "I32".to_string(),
                shape: vec![e_cnt, k / 8, m],
                data: u32_slice_to_le_bytes(&qw),
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.scales".to_string(),
                dtype: "F16".to_string(),
                shape: vec![e_cnt, ng, m],
                data: u16_slice_to_le_bytes(&sc),
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.qzeros".to_string(),
                dtype: "I32".to_string(),
                shape: vec![e_cnt, ng, m / 8],
                data: u32_slice_to_le_bytes(&qz),
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.g_idx".to_string(),
                dtype: "I32".to_string(),
                shape: vec![k],
                data: i32_slice_to_le_bytes(&gi_shared),
            },
            // Expert slab 1: per-expert 2D g_idx [E, K] + zero bias [E, M]
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.qweight".to_string(),
                dtype: "I32".to_string(),
                shape: vec![e_cnt, k / 8, m],
                data: u32_slice_to_le_bytes(&qw),
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.scales".to_string(),
                dtype: "F16".to_string(),
                shape: vec![e_cnt, ng, m],
                data: u16_slice_to_le_bytes(&sc),
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.qzeros".to_string(),
                dtype: "I32".to_string(),
                shape: vec![e_cnt, ng, m / 8],
                data: u32_slice_to_le_bytes(&qz),
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.g_idx".to_string(),
                dtype: "I32".to_string(),
                shape: vec![e_cnt, k],
                data: i32_slice_to_le_bytes(&gi_per_exp),
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.bias".to_string(),
                dtype: "F16".to_string(),
                shape: vec![e_cnt, m],
                data: u16_slice_to_le_bytes(&zero_bias),
            },
        ];

        let orig_path = dir.join("orig.safetensors");
        let quant_path = dir.join("quant.safetensors");
        std::fs::write(
            &orig_path,
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
        )
        .unwrap();

        let summary = quantize_gptq_int4_safetensors_file(&orig_path, &quant_path).unwrap();
        let orig = LoadedSafetensors::open(&orig_path).unwrap();
        let quant = LoadedSafetensors::open(&quant_path).unwrap();
        let report = verify_loaded_pair(&orig, &quant).unwrap();
        assert!(
            report.outcome_lossless_match,
            "verify mismatches: {:?}",
            report.mismatches
        );
        assert_eq!(summary.fused_moe_slabs, 2);
        assert_eq!(summary.encoded_count, 2);
        assert_eq!(summary.passthrough_count, 0);

        let desc_json = quant.metadata.get("tensor_descriptors_json").unwrap();
        let descs: TensorDescriptorMap = serde_json::from_str(desc_json).unwrap();
        assert_eq!(
            descs["model.layers.0.mlp.experts.gate_up_proj.weight"].source_layout,
            SourceLayout::Native3dExperts
        );
        assert_eq!(
            descs["model.layers.1.mlp.experts.down_proj.weight"].source_layout,
            SourceLayout::Native3dExperts
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
