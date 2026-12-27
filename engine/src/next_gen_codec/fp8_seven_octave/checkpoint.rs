// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `FP8 E4M3` checkpoint detection, companion weight-scale extraction, cross-shard
//! split-2D MoE fusion, and multi-shard safetensors quantization pipeline.
//!
//! Used by: `fp8_seven_octave/mod.rs`, `quantize_model.rs`.
//! Calls: `fp8_seven_octave/encoder`, `anchor_and_pack`, `subtractive_seven_octave`, `safetensors_io`, `binary_format`.

use super::encoder::{encode_fp8_seven_octave_3d_tensor, encode_fp8_seven_octave_tensor};
use crate::next_gen_codec::anchor_and_pack::Bf16EncodeOptions;
use crate::next_gen_codec::binary_format::{
    align_up_256, le_bytes_to_u16_vec, u32_slice_to_le_bytes, FormatId, SourceLayout,
    TensorDescriptor, TensorDescriptorMap,
};
use crate::next_gen_codec::quantize_model::{QuantizeConfig, QuantizeSummary};
use crate::next_gen_codec::safetensors_io::{
    copy_checkpoint_sidecar_files, maybe_stamp_sampling_defaults_for_output, parent_dir_or_dot,
    shard_order_zero_last, write_aligned_safetensors, write_checkpoint_index_json_if_needed,
    LoadedSafetensors, OutputTensor, SafetensorsHeaderIndex,
};
use crate::next_gen_codec::subtractive_seven_octave::encode_bf16_subtractive_seven_octave_tensor;
use std::collections::BTreeMap;
use std::path::Path;

/// Return `true` when `path` is an unmodified `.safetensors` file or checkpoint directory
/// containing at least one 2D `F8_E4M3` linear weight matrix.
pub fn is_fp8_e4m3_checkpoint(path: &Path) -> bool {
    let shards: Vec<std::path::PathBuf> = if path.is_file() {
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") {
            vec![path.to_path_buf()]
        } else {
            Vec::new()
        }
    } else if path.is_dir() {
        let mut v: Vec<std::path::PathBuf> = std::fs::read_dir(path)
            .ok()
            .into_iter()
            .flatten()
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
            .collect();
        v.sort();
        v
    } else {
        Vec::new()
    };
    if shards.is_empty() {
        return false;
    }
    let mut saw_fp8_2d = false;
    for shard in &shards {
        let Ok(hdr) = SafetensorsHeaderIndex::open_header_only(shard) else {
            return false;
        };
        if hdr
            .metadata
            .get("codec_family")
            .map(|v| v == "lossless_dyadic_integer_v1")
            .unwrap_or(false)
        {
            return false;
        }
        for (_, meta) in &hdr.tensors {
            if meta.dtype == "F8_E4M3"
                && (meta.shape.len() == 2 || (meta.shape.len() == 3 && meta.shape[0] >= 2))
            {
                saw_fp8_2d = true;
            }
        }
    }
    saw_fp8_2d
}

/// Read scalar `.weight_scale` BF16 bits for a tensor named `<prefix>.weight`, defaulting to `0x3F80` (`1.0`).
fn read_companion_weight_scales_bf16_vec(
    loaded: &LoadedSafetensors,
    tensor_name: &str,
    num_experts: usize,
) -> Vec<u16> {
    let prefix = tensor_name.strip_suffix(".weight").unwrap_or(tensor_name);
    let scale_key = format!("{prefix}.weight_scale");
    let Some(meta) = loaded.tensors.get(&scale_key) else {
        return vec![0x3F80; num_experts];
    };
    let Ok(bytes) = loaded.tensor_bytes(&scale_key) else {
        return vec![0x3F80; num_experts];
    };
    let read_one = |idx: usize| -> u16 {
        if meta.dtype == "BF16" && (idx + 1) * 2 <= bytes.len() {
            u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])
        } else if meta.dtype == "F32" && (idx + 1) * 4 <= bytes.len() {
            let f32_bits = u32::from_le_bytes([
                bytes[idx * 4],
                bytes[idx * 4 + 1],
                bytes[idx * 4 + 2],
                bytes[idx * 4 + 3],
            ]);
            let lsb = (f32_bits >> 16) & 1;
            ((f32_bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
        } else {
            0x3F80
        }
    };
    let elem_count = meta.shape.iter().product::<usize>();
    if elem_count >= num_experts {
        (0..num_experts).map(read_one).collect()
    } else if elem_count >= 1 {
        vec![read_one(0); num_experts]
    } else {
        vec![0x3F80; num_experts]
    }
}

fn read_companion_weight_scale_bf16_u16(loaded: &LoadedSafetensors, tensor_name: &str) -> u16 {
    let Some(prefix) = tensor_name.strip_suffix(".weight") else {
        return 0x3F80;
    };
    let scale_key = format!("{prefix}.weight_scale");
    let Some(meta) = loaded.tensors.get(&scale_key) else {
        return 0x3F80;
    };
    let Ok(bytes) = loaded.tensor_bytes(&scale_key) else {
        return 0x3F80;
    };
    if meta.dtype == "BF16" && bytes.len() >= 2 {
        u16::from_le_bytes([bytes[0], bytes[1]])
    } else if meta.dtype == "F32" && bytes.len() >= 4 {
        let f32_bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        // Exact integer RNE F32 -> BF16
        let lsb = (f32_bits >> 16) & 1;
        ((f32_bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
    } else {
        0x3F80
    }
}

/// Detect contiguous split-2D `F8_E4M3` MoE expert families (`<prefix>.experts.<e>.<role>.weight`)
/// across all tensors available inside a shard (+ any cross-shard imports).
fn detect_split_2d_fp8_moe_groups(
    loaded: &LoadedSafetensors,
    imported_bytes: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
) -> Vec<(String, String, String, Vec<String>)> {
    let mut grouped: BTreeMap<(String, String), BTreeMap<usize, (String, Vec<usize>)>> =
        BTreeMap::new();
    let mut consider = |name: &str, dtype: &str, shape: &[usize]| {
        if dtype != "F8_E4M3" || shape.len() != 2 {
            return;
        }
        if let Some(pos) = name.find(".experts.") {
            let prefix = &name[..pos];
            let rest = &name[pos + ".experts.".len()..];
            let parts: Vec<&str> = rest.split('.').collect();
            if parts.len() == 3 && parts[2] == "weight" {
                if let Ok(e_idx) = parts[0].parse::<usize>() {
                    grouped
                        .entry((prefix.to_string(), parts[1].to_string()))
                        .or_default()
                        .insert(e_idx, (name.to_string(), shape.to_vec()));
                }
            }
        }
    };
    for (name, meta) in &loaded.tensors {
        consider(name, &meta.dtype, &meta.shape);
    }
    for (name, (dtype, shape, _)) in imported_bytes {
        consider(name, dtype, shape);
    }

    let mut out = Vec::new();
    for ((prefix, role), exp_map) in grouped {
        let e_cnt = exp_map.len();
        if e_cnt < 2 {
            continue;
        }
        let mut keys = Vec::with_capacity(e_cnt);
        let mut expected_shape: Option<Vec<usize>> = None;
        let mut valid = true;
        for e in 0..e_cnt {
            let Some((k, sh)) = exp_map.get(&e) else {
                valid = false;
                break;
            };
            match &expected_shape {
                None => expected_shape = Some(sh.clone()),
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

/// Read scalar `.weight_scale` BF16 bits from local shard or cross-shard imported tensors.
fn read_fp8_weight_scale_any(
    loaded: &LoadedSafetensors,
    imported: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    tensor_name: &str,
) -> u16 {
    let Some(prefix) = tensor_name.strip_suffix(".weight") else {
        return 0x3F80;
    };
    let scale_key = format!("{prefix}.weight_scale");
    if let Some((dtype, _shape, bytes)) = imported.get(&scale_key) {
        if dtype == "BF16" && bytes.len() >= 2 {
            return u16::from_le_bytes([bytes[0], bytes[1]]);
        } else if dtype == "F32" && bytes.len() >= 4 {
            let f32_bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
            let lsb = (f32_bits >> 16) & 1;
            return ((f32_bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16;
        }
    }
    read_companion_weight_scale_bf16_u16(loaded, tensor_name)
}

/// Read per-expert (or broadcast scalar) `.weight_scale` BF16 bits from local shard or
/// cross-shard imported tensors for a native 3D `[E, M, K]` `F8_E4M3` tensor.
fn read_fp8_weight_scales_bf16_vec_any(
    loaded: &LoadedSafetensors,
    imported: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    tensor_name: &str,
    num_experts: usize,
) -> Vec<u16> {
    let prefix = tensor_name.strip_suffix(".weight").unwrap_or(tensor_name);
    let scale_key = format!("{prefix}.weight_scale");
    if let Some((dtype, shape, bytes)) = imported.get(&scale_key) {
        let read_one = |idx: usize| -> u16 {
            if dtype == "BF16" && (idx + 1) * 2 <= bytes.len() {
                u16::from_le_bytes([bytes[idx * 2], bytes[idx * 2 + 1]])
            } else if dtype == "F32" && (idx + 1) * 4 <= bytes.len() {
                let f32_bits = u32::from_le_bytes([
                    bytes[idx * 4],
                    bytes[idx * 4 + 1],
                    bytes[idx * 4 + 2],
                    bytes[idx * 4 + 3],
                ]);
                let lsb = (f32_bits >> 16) & 1;
                ((f32_bits.wrapping_add(0x7FFF + lsb)) >> 16) as u16
            } else {
                0x3F80
            }
        };
        let elem_count = shape.iter().product::<usize>();
        if elem_count >= num_experts {
            return (0..num_experts).map(read_one).collect();
        } else if elem_count >= 1 {
            return vec![read_one(0); num_experts];
        }
        return vec![0x3F80; num_experts];
    }
    read_companion_weight_scales_bf16_vec(loaded, tensor_name, num_experts)
}

/// Quantize a single `F8_E4M3` (+ `BF16` `lm_head`/`embed_tokens`) `.safetensors` file on disk.
pub fn quantize_fp8_safetensors_file(
    input_path: &Path,
    output_path: &Path,
    cfg: &QuantizeConfig,
) -> Result<QuantizeSummary, String> {
    let (summary, _names) = quantize_fp8_safetensors_with_colocation(
        input_path,
        output_path,
        cfg,
        &BTreeMap::new(),
        &std::collections::BTreeSet::new(),
        Some(parent_dir_or_dot(input_path)),
        None,
    )?;
    Ok(summary)
}

/// Quantize one `F8_E4M3` shard with optional cross-shard relocated split-2D MoE expert tensors.
fn quantize_fp8_safetensors_with_colocation(
    input_path: &Path,
    output_path: &Path,
    _cfg: &QuantizeConfig,
    imported_tensors: &BTreeMap<String, (String, Vec<usize>, Vec<u8>)>,
    exported_names: &std::collections::BTreeSet<String>,
    stamp_from_dir: Option<&Path>,
    stamp_byte_budget: Option<usize>,
) -> Result<(QuantizeSummary, Vec<String>), String> {
    let loaded = LoadedSafetensors::open(input_path)?;
    let mut output_tensors: Vec<OutputTensor> = Vec::new();
    let mut descriptors: TensorDescriptorMap = BTreeMap::new();
    let mut consumed: std::collections::BTreeSet<String> = exported_names.clone();
    let mut encoded_count = 0usize;
    let mut passthrough_count = 0usize;
    let mut fused_moe_slabs = 0usize;
    let mut conv_lowered_count = 0usize;
    let mut orig_total_bytes = 0usize;

    // 1. Fuse split-2D `F8_E4M3` MoE expert families into contiguous `[E, M, K]` 3D slabs.
    let moe_groups = detect_split_2d_fp8_moe_groups(&loaded, imported_tensors);
    for (prefix, role, template, expert_keys) in moe_groups {
        let e_cnt = expert_keys.len();
        let (m_rows, k_cols) = if let Some(meta) = loaded.tensors.get(&expert_keys[0]) {
            (meta.shape[0], meta.shape[1])
        } else {
            let (_, sh, _) = &imported_tensors[&expert_keys[0]];
            (sh[0], sh[1])
        };
        let mut raw_slab: Vec<u8> = Vec::with_capacity(e_cnt * m_rows * k_cols);
        let mut scales_bf16: Vec<u16> = Vec::with_capacity(e_cnt);
        let mut raw_slab_bytes = 0usize;
        for ek in &expert_keys {
            let bytes = if let Some((_, _, b)) = imported_tensors.get(ek) {
                b.as_slice()
            } else {
                loaded.tensor_bytes(ek)?
            };
            raw_slab_bytes += bytes.len();
            raw_slab.extend_from_slice(bytes);
            scales_bf16.push(read_fp8_weight_scale_any(&loaded, imported_tensors, ek));
        }
        let enc =
            encode_fp8_seven_octave_3d_tensor(&raw_slab, e_cnt, m_rows, k_cols, &scales_bf16)?;
        let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_words);
        let b2_bytes = u32_slice_to_le_bytes(&enc.buf2_words);
        let compressed_aligned = align_up_256(b1_bytes.len()) + align_up_256(b2_bytes.len());
        if compressed_aligned < align_up_256(raw_slab_bytes) {
            let slab_name = format!("{prefix}.{role}.moe_3d_slab");
            output_tensors.push(OutputTensor {
                name: format!("{slab_name}.weight_buf1_u32"),
                dtype: "U32".to_string(),
                shape: vec![enc.buf1_words.len()],
                data: b1_bytes,
            });
            output_tensors.push(OutputTensor {
                name: format!("{slab_name}.weight_buf2_u32"),
                dtype: "U32".to_string(),
                shape: vec![enc.buf2_words.len()],
                data: b2_bytes,
            });
            descriptors.insert(
                slab_name,
                TensorDescriptor {
                    format_id: FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32(),
                    orig_dtype: "F8_E4M3".to_string(),
                    orig_shape: vec![e_cnt, m_rows, k_cols],
                    flags: enc.flags,
                    source_layout: SourceLayout::Split2dExperts,
                    source_name_template: Some(template),
                    shared_column_shift_ref: None,
                    paired_perm_group: None,
                    tied_target_ref: None,
                },
            );
            for ek in &expert_keys {
                consumed.insert(ek.clone());
            }
            orig_total_bytes += raw_slab_bytes;
            encoded_count += 1;
            fused_moe_slabs += 1;
        }
    }

    // Also emit any imported non-fused tensors (e.g. companion weight_scale / input_scale) verbatim.
    for (imp_name, (imp_dtype, imp_shape, imp_bytes)) in imported_tensors {
        if consumed.contains(imp_name) {
            continue;
        }
        orig_total_bytes += imp_bytes.len();
        output_tensors.push(OutputTensor {
            name: imp_name.clone(),
            dtype: imp_dtype.clone(),
            shape: imp_shape.clone(),
            data: imp_bytes.clone(),
        });
        descriptors.insert(
            imp_name.clone(),
            TensorDescriptor {
                format_id: FormatId::Passthrough.as_u32(),
                orig_dtype: imp_dtype.clone(),
                orig_shape: imp_shape.clone(),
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

    let mut names: Vec<String> = loaded.tensors.keys().cloned().collect();
    names.sort();

    for name in &names {
        if consumed.contains(name) {
            continue;
        }
        let meta = loaded
            .tensors
            .get(name)
            .ok_or_else(|| format!("missing tensor '{}'", name))?;
        let raw_bytes = loaded.tensor_bytes(name)?;
        orig_total_bytes += raw_bytes.len();

        let conv_info = if matches!(meta.dtype.as_str(), "F8_E4M3" | "BF16" | "F16") {
            crate::next_gen_codec::conv_lowering::classify_conv_lowering(name, &meta.shape)
        } else {
            None
        };
        let is_conv = conv_info.is_some();
        if meta.dtype == "F8_E4M3"
            && !is_conv
            && !name.ends_with(".weight_scale")
            && meta.shape.len() == 3
            && meta.shape[0] >= 2
            && meta.shape[1] > 0
            && meta.shape[2] > 0
            && crate::next_gen_codec::quantize_model::is_native_3d_moe_tensor(name)
        {
            let (e_cnt, m_rows, k_cols) = (meta.shape[0], meta.shape[1], meta.shape[2]);
            let scales_bf16 =
                read_fp8_weight_scales_bf16_vec_any(&loaded, imported_tensors, name, e_cnt);
            let enc =
                encode_fp8_seven_octave_3d_tensor(raw_bytes, e_cnt, m_rows, k_cols, &scales_bf16)?;
            let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_words);
            let b2_bytes = u32_slice_to_le_bytes(&enc.buf2_words);
            let compressed_aligned = align_up_256(b1_bytes.len()) + align_up_256(b2_bytes.len());
            if compressed_aligned < align_up_256(raw_bytes.len()) {
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_words.len()],
                    data: b1_bytes,
                });
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf2_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf2_words.len()],
                    data: b2_bytes,
                });
                descriptors.insert(
                    name.clone(),
                    TensorDescriptor {
                        format_id: FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32(),
                        orig_dtype: meta.dtype.clone(),
                        orig_shape: meta.shape.clone(),
                        flags: enc.flags,
                        source_layout: SourceLayout::Native3dExperts,
                        source_name_template: None,
                        shared_column_shift_ref: None,
                        paired_perm_group: None,
                        tied_target_ref: None,
                    },
                );
                encoded_count += 1;
                fused_moe_slabs += 1;
                continue;
            }
        }
        if meta.dtype == "F8_E4M3" && (is_conv || meta.shape.len() == 2) {
            let (m_rows, k_cols, source_layout) = conv_info
                .unwrap_or((meta.shape[0], meta.shape[1], SourceLayout::Dense2d));
            let scale_bf16 = read_fp8_weight_scale_any(&loaded, imported_tensors, name);
            let enc = encode_fp8_seven_octave_tensor(raw_bytes, m_rows, k_cols, scale_bf16)?;
            let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_words);
            let b2_bytes = u32_slice_to_le_bytes(&enc.buf2_words);
            let compressed_aligned = align_up_256(b1_bytes.len()) + align_up_256(b2_bytes.len());
            if compressed_aligned < align_up_256(raw_bytes.len()) {
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_words.len()],
                    data: b1_bytes,
                });
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf2_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf2_words.len()],
                    data: b2_bytes,
                });
                descriptors.insert(
                    name.clone(),
                    TensorDescriptor {
                        format_id: FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32(),
                        orig_dtype: meta.dtype.clone(),
                        orig_shape: meta.shape.clone(),
                        flags: enc.flags,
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
        } else if meta.dtype == "F16" && is_conv {
            let (m_rows, k_cols, source_layout) = conv_info.unwrap();
            let f16_vals = le_bytes_to_u16_vec(raw_bytes)?;
            let opts = Bf16EncodeOptions {
                format_id: FormatId::Fp16SubtractiveFourOctave,
                has_o1_row_offsets: false,
                plane_a_is_8bit: false,
                emit_funnel_norms: false,
                has_column_shift: false,
            };
            let enc = crate::next_gen_codec::anchor_and_pack::encode_bf16_tensor(
                &f16_vals,
                1,
                m_rows,
                k_cols,
                &[],
                opts,
            )?;
            let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_u32);
            let b2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
            let b2_bytes = u32_slice_to_le_bytes(b2_words);
            let compressed_aligned = align_up_256(b1_bytes.len())
                + if b2_words.is_empty() { 0 } else { align_up_256(b2_bytes.len()) };
            if compressed_aligned < align_up_256(raw_bytes.len()) {
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_u32.len()],
                    data: b1_bytes,
                });
                if !b2_words.is_empty() {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![b2_words.len()],
                        data: b2_bytes,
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
                conv_lowered_count += 1;
                continue;
            }
        } else if meta.dtype == "BF16"
            && (is_conv
                || (meta.shape.len() == 2 && meta.shape[0] >= 16 && meta.shape[1] >= 64))
        {
            // Encode BF16 lm_head (with ExactFunnel norms for GPU argmax), embed_tokens, & lowered convs.
            let (m_rows, k_cols, source_layout) = conv_info
                .unwrap_or((meta.shape[0], meta.shape[1], SourceLayout::Dense2d));
            let is_head = name == "lm_head.weight" || name.ends_with(".lm_head.weight");
            let bf16_vals = le_bytes_to_u16_vec(raw_bytes)?;
            let opts = if is_head && !is_conv && m_rows >= 8192 {
                Bf16EncodeOptions {
                    format_id: FormatId::Bf16ChainedPopcount12OctDirect,
                    has_o1_row_offsets: true,
                    plane_a_is_8bit: true,
                    emit_funnel_norms: true,
                    has_column_shift: false,
                }
            } else {
                Bf16EncodeOptions {
                    format_id: FormatId::Bf16SubtractiveSevenOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                }
            };
            let enc = if is_head && !is_conv && m_rows >= 8192 {
                crate::next_gen_codec::anchor_and_pack::encode_bf16_tensor(
                    &bf16_vals,
                    1,
                    m_rows,
                    k_cols,
                    &[],
                    opts,
                )?
            } else {
                encode_bf16_subtractive_seven_octave_tensor(
                    &bf16_vals,
                    1,
                    m_rows,
                    k_cols,
                    &[],
                    opts,
                )?
            };
            let b1_bytes = u32_slice_to_le_bytes(&enc.buf1_u32);
            let b2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
            let b2_bytes = u32_slice_to_le_bytes(b2_words);
            let compressed_aligned = align_up_256(b1_bytes.len())
                + if b2_words.is_empty() { 0 } else { align_up_256(b2_bytes.len()) };
            if compressed_aligned < align_up_256(raw_bytes.len()) {
                output_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_u32.len()],
                    data: b1_bytes,
                });
                if !b2_words.is_empty() {
                    output_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![b2_words.len()],
                        data: b2_bytes,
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

        // Verbatim Passthrough (1D layernorms, weight_scale, input_scale, or non-shrinking tensors).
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

    let mut out_meta = loaded.metadata.clone();
    out_meta
        .entry("format".to_string())
        .or_insert_with(|| "pt".to_string());
    out_meta.insert("codec_schema_version".to_string(), "1.0.0".to_string());
    out_meta.insert("codec_family".to_string(), "lossless_dyadic_integer_v1".to_string());
    out_meta.insert("speculative_mode".to_string(), "fp8_seven_octave".to_string());
    let desc_json = serde_json::to_string(&descriptors)
        .map_err(|e| format!("failed to serialize tensor_descriptors_json: {e}"))?;
    out_meta.insert("tensor_descriptors_json".to_string(), desc_json);
    if let Some(src_dir) = stamp_from_dir {
        let byte_budget = stamp_byte_budget.unwrap_or_else(|| loaded.file_len());
        maybe_stamp_sampling_defaults_for_output(
            src_dir,
            &mut out_meta,
            &output_tensors,
            byte_budget,
        )?;
    }

    let out_names: Vec<String> = output_tensors.iter().map(|t| t.name.clone()).collect();
    let written = write_aligned_safetensors(output_path, &out_meta, &output_tensors)?;
    Ok((
        QuantizeSummary {
            original_bytes: orig_total_bytes,
            quantized_bytes: written,
            encoded_count,
            passthrough_count,
            fused_moe_slabs,
            conv_lowered_count,
        },
        out_names,
    ))
}

/// Quantize a full `F8_E4M3` checkpoint directory with cross-shard split-2D MoE colocation
/// and fusion into `3D [E, M, K]` slabs, copying non-safetensors metadata/tokenizer files.
pub fn quantize_fp8_checkpoint_dir(
    input_dir: &Path,
    output_dir: &Path,
    cfg: &QuantizeConfig,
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
    let shard_paths: Vec<std::path::PathBuf> =
        shard_names.iter().map(|fname| input_dir.join(fname)).collect();

    // Build lightweight header-only cross-shard index to colocate split MoE expert layers.
    let mut indices: Vec<SafetensorsHeaderIndex> = Vec::with_capacity(shard_paths.len());
    let mut tensor_owner: BTreeMap<String, usize> = BTreeMap::new();
    for (s_idx, sp) in shard_paths.iter().enumerate() {
        let idx = SafetensorsHeaderIndex::open_header_only(sp)?;
        for name in idx.tensors.keys() {
            tensor_owner.insert(name.clone(), s_idx);
        }
        indices.push(idx);
    }

    let mut shard_imports: Vec<Vec<(String, usize)>> = vec![Vec::new(); shard_paths.len()];
    let mut shard_exports: Vec<std::collections::BTreeSet<String>> =
        vec![std::collections::BTreeSet::new(); shard_paths.len()];
    if shard_paths.len() > 1 {
        let mut moe_by_prefix: BTreeMap<String, Vec<String>> = BTreeMap::new();
        for (name, &s_idx) in &tensor_owner {
            let meta = &indices[s_idx].tensors[name];
            if meta.dtype != "F8_E4M3" && !name.ends_with(".weight_scale") && !name.ends_with(".input_scale") {
                continue;
            }
            if let Some(pos) = name.find(".experts.") {
                let prefix = &name[..pos];
                let rest = &name[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3
                    && parts[0].parse::<usize>().is_ok()
                    && matches!(parts[2], "weight" | "weight_scale" | "input_scale")
                {
                    moe_by_prefix
                        .entry(prefix.to_string())
                        .or_default()
                        .push(name.clone());
                }
            }
        }
        for (_prefix, keys) in moe_by_prefix {
            let mut shards_used = std::collections::BTreeSet::new();
            for k in &keys {
                if let Some(&s) = tensor_owner.get(k) {
                    shards_used.insert(s);
                }
            }
            if shards_used.len() > 1 {
                let anchor = *shards_used.iter().next().unwrap();
                for k in keys {
                    if let Some(&src) = tensor_owner.get(&k) {
                        if src != anchor && shard_exports[src].insert(k.clone()) {
                            shard_imports[anchor].push((k, src));
                        }
                    }
                }
            }
        }
        // Also colocate companion `.weight_scale` tensors for dense 2D or native 3D MoE
        // `F8_E4M3` `.weight` tensors whose scale lives on a different shard.
        for (name, &src_weight_shard) in &tensor_owner {
            if shard_exports[src_weight_shard].contains(name) {
                continue;
            }
            let meta = &indices[src_weight_shard].tensors[name];
            if meta.dtype != "F8_E4M3" {
                continue;
            }
            let is_native_3d = meta.shape.len() == 3
                && meta.shape[0] >= 2
                && crate::next_gen_codec::quantize_model::is_native_3d_moe_tensor(name);
            let is_split_2d_expert = name
                .find(".experts.")
                .map(|pos| {
                    let rest = &name[pos + ".experts.".len()..];
                    let parts: Vec<&str> = rest.split('.').collect();
                    parts.len() == 3 && parts[0].parse::<usize>().is_ok() && parts[2] == "weight"
                })
                .unwrap_or(false);
            if !(is_native_3d || (meta.shape.len() == 2 && !is_split_2d_expert)) {
                continue;
            }
            let Some(prefix) = name.strip_suffix(".weight") else {
                continue;
            };
            let scale_key = format!("{prefix}.weight_scale");
            if let Some(&src_scale_shard) = tensor_owner.get(&scale_key) {
                if src_scale_shard != src_weight_shard
                    && !shard_exports[src_scale_shard].contains(&scale_key)
                    && shard_exports[src_scale_shard].insert(scale_key.clone())
                {
                    shard_imports[src_weight_shard].push((scale_key, src_scale_shard));
                }
            }
        }
    }

    let total_orig_file_bytes: usize = indices.iter().map(|idx| idx.file_len).sum();
    let mut new_weight_map: BTreeMap<String, String> = BTreeMap::new();
    for s_idx in shard_order_zero_last(shard_paths.len()) {
        let sp = &shard_paths[s_idx];
        let fname = sp.file_name().ok_or_else(|| "invalid shard filename".to_string())?;
        let fname_str = fname.to_string_lossy().to_string();
        let dst = output_dir.join(fname);
        let mut imported_tensors: BTreeMap<String, (String, Vec<usize>, Vec<u8>)> =
            BTreeMap::new();
        for (k, src) in &shard_imports[s_idx] {
            let meta = &indices[*src].tensors[k];
            let bytes = indices[*src].read_tensor_bytes(k)?;
            imported_tensors.insert(k.clone(), (meta.dtype.clone(), meta.shape.clone(), bytes));
        }
        let stamp_budget =
            (s_idx == 0).then(|| total_orig_file_bytes.saturating_sub(total.quantized_bytes));
        let (s, out_names) = quantize_fp8_safetensors_with_colocation(
            sp,
            &dst,
            cfg,
            &imported_tensors,
            &shard_exports[s_idx],
            (s_idx == 0).then_some(input_dir),
            stamp_budget,
        )?;
        for name in out_names {
            new_weight_map.insert(name, fname_str.clone());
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
        shard_paths.len(),
        total.quantized_bytes,
        &new_weight_map,
    )?;
    Ok(total)
}
