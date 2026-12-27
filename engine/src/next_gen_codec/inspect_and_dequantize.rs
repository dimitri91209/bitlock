// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Native `u32` BitLock `.safetensors` inspection, bit-exact lossless dequantization back to
//! standard `.safetensors`, and streaming `.safetensors` shard slicing.
//!
//! 100% pure integer / bit-exact arithmetic (`0` hardware float math).
//!
//! Used by: `crate::cli::{commands_verify_inspect, commands_quantize}`.
//! Calls: `crate::next_gen_codec::{safetensors_io, verify_lossless, binary_format, fp8_seven_octave,
//!        int8_split_draft, gptq_int4_split_three_bit_core, nvfp4_e2m1_delta4_scales}`.

use crate::common::binary_io::hex_encode;
use crate::next_gen_codec::binary_format::{
    ceil_div, le_bytes_to_u16_vec, le_bytes_to_u32_vec, u16_slice_to_le_bytes,
    u32_slice_to_le_bytes, FormatId, SourceLayout, TensorDescriptorMap, SAFETENSORS_ALIGN_BYTES,
};
use crate::next_gen_codec::gptq_int4_split_three_bit_core::{
    decode_gptq_int4_moe_3d_slab, decode_gptq_int4_split_core, GptqInt4SplitCoreBuffer1Header,
    GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS,
};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    decode_nvfp4_e2m1_delta4_moe_3d_slab, decode_nvfp4_e2m1_delta4_tensor,
};
use crate::next_gen_codec::safetensors_io::{
    collect_safetensors_paths, LoadedSafetensors, SafetensorsHeaderIndex,
    StreamingSafetensorsWriter,
};
use crate::next_gen_codec::verify_lossless::{decode_described_bf16, is_companion_tensor_key};
use serde_json::{json, Map, Value};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::Read;
use std::path::Path;

fn i32_slice_to_le_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn format_id_label(format_id: u32) -> String {
    FormatId::from_u32(format_id)
        .map(|f| format!("{f:?}"))
        .unwrap_or_else(|| format!("Unknown({format_id})"))
}

fn inspect_single_safetensors_shard(path: &Path) -> Result<Value, String> {
    let idx = SafetensorsHeaderIndex::open_header_only(path)?;
    let aligned_256_ok = idx.payload_offset % SAFETENSORS_ALIGN_BYTES == 0
        && idx
            .tensors
            .values()
            .all(|m| m.data_offsets[0] % SAFETENSORS_ALIGN_BYTES == 0);
    let codec_family = idx.metadata.get("codec_family").cloned();
    let speculative_mode = idx.metadata.get("speculative_mode").cloned();

    if let Some(desc_json) = idx.metadata.get("tensor_descriptors_json") {
        let desc_map: TensorDescriptorMap = serde_json::from_str(desc_json)
            .map_err(|e| format!("Failed parsing tensor_descriptors_json in {}: {e}", path.display()))?;
        let mut format_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut layout_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut dtype_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut encoded_tensors = 0usize;
        let mut passthrough_tensors = 0usize;
        let mut tensor_entries: Vec<Value> = Vec::new();

        for (base_name, desc) in &desc_map {
            let fmt_name = format_id_label(desc.format_id);
            *format_hist.entry(fmt_name.clone()).or_insert(0) += 1;
            let layout_name = format!("{:?}", desc.source_layout);
            *layout_hist.entry(layout_name.clone()).or_insert(0) += 1;
            *dtype_hist.entry(desc.orig_dtype.clone()).or_insert(0) += 1;
            if desc.format_id == FormatId::Passthrough.as_u32() {
                passthrough_tensors += 1;
            } else {
                encoded_tensors += 1;
            }
            let prefix_dot = format!("{base_name}.");
            let stored_bytes: usize = idx
                .tensors
                .iter()
                .filter(|(k, _)| k.as_str() == base_name || k.starts_with(&prefix_dot))
                .map(|(_, m)| m.data_offsets[1] - m.data_offsets[0])
                .sum();
            tensor_entries.push(json!({
                "name": base_name,
                "orig_dtype": desc.orig_dtype,
                "orig_shape": desc.orig_shape,
                "format_id": desc.format_id,
                "format": fmt_name,
                "source_layout": layout_name,
                "stored_bytes": stored_bytes,
            }));
        }

        // Also count unwrapped passthrough tensors not listed in desc_map.
        for (k, meta) in &idx.tensors {
            if desc_map.contains_key(k) || is_companion_tensor_key(k, Some(&desc_map)) {
                continue;
            }
            passthrough_tensors += 1;
            *format_hist.entry("Passthrough".to_string()).or_insert(0) += 1;
            *dtype_hist.entry(meta.dtype.clone()).or_insert(0) += 1;
            tensor_entries.push(json!({
                "name": k,
                "orig_dtype": meta.dtype,
                "orig_shape": meta.shape,
                "format_id": FormatId::Passthrough.as_u32(),
                "format": "Passthrough",
                "source_layout": "Passthrough",
                "stored_bytes": meta.data_offsets[1] - meta.data_offsets[0],
            }));
        }

        Ok(json!({
            "format": "bitlock_u32_safetensors",
            "path": path.display().to_string(),
            "codec_family": codec_family.unwrap_or_else(|| "lossless_dyadic_integer_v1".to_string()),
            "speculative_mode": speculative_mode,
            "file_bytes": idx.file_len,
            "aligned_256_ok": aligned_256_ok,
            "num_physical_tensors": idx.tensors.len(),
            "num_described_tensors": desc_map.len(),
            "encoded_tensors": encoded_tensors,
            "passthrough_tensors": passthrough_tensors,
            "format_histogram": format_hist,
            "source_layout_histogram": layout_hist,
            "dtype_histogram": dtype_hist,
            "tensors": tensor_entries,
        }))
    } else {
        let mut dtype_hist: BTreeMap<String, usize> = BTreeMap::new();
        let mut tensor_entries: Vec<Value> = Vec::with_capacity(idx.tensors.len());
        for (name, meta) in &idx.tensors {
            *dtype_hist.entry(meta.dtype.clone()).or_insert(0) += 1;
            tensor_entries.push(json!({
                "name": name,
                "dtype": meta.dtype,
                "shape": meta.shape,
                "bytes": meta.data_offsets[1] - meta.data_offsets[0],
            }));
        }
        Ok(json!({
            "format": "safetensors",
            "path": path.display().to_string(),
            "file_bytes": idx.file_len,
            "aligned_256_ok": aligned_256_ok,
            "num_tensors": idx.tensors.len(),
            "dtype_histogram": dtype_hist,
            "tensors": tensor_entries,
        }))
    }
}

/// Inspect a single `.safetensors` file (BitLock `u32` quantized or standard unquantized)
/// or a multi-shard checkpoint directory using header-only reads (`0` weight payload bytes loaded).
pub fn inspect_safetensors_path(input_path: &Path) -> Result<Value, String> {
    if input_path.is_dir() {
        let shards = collect_safetensors_paths(input_path);
        if shards.is_empty() {
            return Err(format!(
                "No .safetensors shards found in {}",
                input_path.display()
            ));
        }
        let mut shard_reports = Vec::with_capacity(shards.len());
        let mut total_file_bytes = 0u64;
        for shard in &shards {
            let rep = inspect_single_safetensors_shard(shard)?;
            total_file_bytes += rep
                .get("file_bytes")
                .and_then(Value::as_u64)
                .unwrap_or(0);
            shard_reports.push(rep);
        }
        return Ok(json!({
            "format": "directory",
            "path": input_path.display().to_string(),
            "num_shards": shard_reports.len(),
            "total_file_bytes": total_file_bytes,
            "shards": shard_reports,
        }));
    }
    inspect_single_safetensors_shard(input_path)
}

fn dequantize_single_shard(
    in_shard: &Path,
    out_shard: &Path,
) -> Result<(usize, usize, Vec<String>), String> {
    let quant = LoadedSafetensors::open(in_shard)?;
    let desc_json = quant.metadata.get("tensor_descriptors_json").ok_or_else(|| {
        format!(
            "{} is not a BitLock u32 safetensors shard (missing tensor_descriptors_json)",
            in_shard.display()
        )
    })?;
    let desc_map: TensorDescriptorMap = serde_json::from_str(desc_json)
        .map_err(|e| format!("Failed to parse tensor_descriptors_json: {e}"))?;

    let mut clean_meta = BTreeMap::new();
    for (k, v) in &quant.metadata {
        if matches!(
            k.as_str(),
            "codec_schema_version"
                | "codec_family"
                | "speculative_mode"
                | "tensor_descriptors_json"
        ) || k.starts_with("bitlock.sampling.")
        {
            continue;
        }
        clean_meta.insert(k.clone(), v.clone());
    }

    let mut writer = StreamingSafetensorsWriter::create(out_shard)?;
    let mut emitted_keys = std::collections::BTreeSet::<String>::new();
    let mut mismatches = Vec::<String>::new();
    let mut decoded_count = 0usize;

    for (base_name, desc) in &desc_map {
        if desc.format_id == FormatId::Passthrough.as_u32() {
            continue;
        }

        // 1. NVFP4 E2M1 + Delta4 Scales
        if desc.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32() {
            let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf1_u32"))?)?;
            let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf2_u32"))?)?;
            let template = desc
                .source_name_template
                .as_deref()
                .ok_or_else(|| format!("{base_name}: missing NVFP4 source_name_template"))?;
            let parts: Vec<&str> = template.split('|').collect();
            if parts.len() < 2 {
                return Err(format!("{base_name}: invalid NVFP4 source_name_template '{template}'"));
            }
            let (wp_tpl, ws_tpl) = (parts[0], parts[1]);
            let wgs_tpl = parts.get(2).copied().unwrap_or("");
            if desc.source_layout == SourceLayout::Split2dExperts {
                let experts = decode_nvfp4_e2m1_delta4_moe_3d_slab(&b1_u32, &b2_u32)?;
                for (e, dec) in experts.iter().enumerate() {
                    let es = e.to_string();
                    let wp_k = wp_tpl.replace("{e}", &es);
                    let ws_k = ws_tpl.replace("{e}", &es);
                    writer.push_tensor(wp_k.clone(), "U8".to_string(), vec![dec.m_rows, dec.k_cols / 2], &dec.weight_packed_u8)?;
                    emitted_keys.insert(wp_k);
                    writer.push_tensor(ws_k.clone(), "F8_E4M3".to_string(), vec![dec.m_rows, dec.k_cols / 16], &dec.weight_scale_u8)?;
                    emitted_keys.insert(ws_k);
                    if !wgs_tpl.is_empty() {
                        if let Some(bits) = dec.weight_global_scale_raw_f32_bits {
                            let wgs_k = wgs_tpl.replace("{e}", &es);
                            writer.push_tensor(wgs_k.clone(), "F32".to_string(), vec![1], &bits.to_le_bytes())?;
                            emitted_keys.insert(wgs_k);
                        }
                    }
                }
            } else if desc.source_layout == SourceLayout::Native3dExperts {
                let experts = decode_nvfp4_e2m1_delta4_moe_3d_slab(&b1_u32, &b2_u32)?;
                let e_cnt = experts.len();
                let (m_rows, k_cols) = (experts[0].m_rows, experts[0].k_cols);
                let mut wp = Vec::new();
                let mut ws = Vec::new();
                let mut wgs = Vec::new();
                for dec in &experts {
                    wp.extend_from_slice(&dec.weight_packed_u8);
                    ws.extend_from_slice(&dec.weight_scale_u8);
                    if let Some(bits) = dec.weight_global_scale_raw_f32_bits {
                        wgs.extend_from_slice(&bits.to_le_bytes());
                    }
                }
                writer.push_tensor(wp_tpl.to_string(), "U8".to_string(), vec![e_cnt, m_rows, k_cols / 2], &wp)?;
                emitted_keys.insert(wp_tpl.to_string());
                writer.push_tensor(ws_tpl.to_string(), "F8_E4M3".to_string(), vec![e_cnt, m_rows, k_cols / 16], &ws)?;
                emitted_keys.insert(ws_tpl.to_string());
                if !wgs_tpl.is_empty() && !wgs.is_empty() {
                    writer.push_tensor(wgs_tpl.to_string(), "F32".to_string(), vec![e_cnt], &wgs)?;
                    emitted_keys.insert(wgs_tpl.to_string());
                }
            } else {
                let dec = decode_nvfp4_e2m1_delta4_tensor(&b1_u32, &b2_u32)?;
                writer.push_tensor(wp_tpl.to_string(), "U8".to_string(), vec![dec.m_rows, dec.k_cols / 2], &dec.weight_packed_u8)?;
                emitted_keys.insert(wp_tpl.to_string());
                writer.push_tensor(ws_tpl.to_string(), "F8_E4M3".to_string(), vec![dec.m_rows, dec.k_cols / 16], &dec.weight_scale_u8)?;
                emitted_keys.insert(ws_tpl.to_string());
                if !wgs_tpl.is_empty() {
                    if let Some(bits) = dec.weight_global_scale_raw_f32_bits {
                        writer.push_tensor(wgs_tpl.to_string(), "F32".to_string(), vec![1], &bits.to_le_bytes())?;
                        emitted_keys.insert(wgs_tpl.to_string());
                    }
                }
            }
            decoded_count += 1;
            continue;
        }

        // 2. GPTQ INT4 Split 3-Bit Core
        if desc.format_id == FormatId::GptqInt4SplitThreeBitCore.as_u32() {
            let prefix = desc
                .source_name_template
                .as_deref()
                .or_else(|| base_name.strip_suffix(".weight"))
                .ok_or_else(|| format!("GPTQ descriptor '{base_name}' missing source prefix"))?;
            let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf1_u32"))?)?;
            let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf2_u32"))?)?;
            let h1 = GptqInt4SplitCoreBuffer1Header::from_words(&b1_u32)?;
            let has_bias = (h1.flags & GPTQ_BUF1_FLAG_HAS_NONZERO_BIAS) != 0;
            let (m, k, ng) = (h1.num_rows as usize, h1.num_cols as usize, h1.num_groups as usize);
            let k8 = ceil_div(k, 8);
            let m8 = ceil_div(m, 8);
            if desc.source_layout == SourceLayout::Split2dExperts {
                let experts = decode_gptq_int4_moe_3d_slab(&b1_u32, &b2_u32)?;
                for (e, dec) in experts.iter().enumerate() {
                    let pfx = prefix.replace("{e}", &e.to_string());
                    for (suffix, dtype, shape, bytes) in [
                        ("qweight", "I32", vec![k8, m], u32_slice_to_le_bytes(&dec.qweight_u32)),
                        ("scales", "F16", vec![ng, m], u16_slice_to_le_bytes(&dec.scales_fp16)),
                        ("qzeros", "I32", vec![ng, m8], u32_slice_to_le_bytes(&dec.qzeros_u32)),
                        ("g_idx", "I32", vec![k], i32_slice_to_le_bytes(&dec.g_idx_i32)),
                    ] {
                        let key = format!("{pfx}.{suffix}");
                        writer.push_tensor(key.clone(), dtype.to_string(), shape, &bytes)?;
                        emitted_keys.insert(key);
                    }
                    if has_bias {
                        let key = format!("{pfx}.bias");
                        writer.push_tensor(key.clone(), "F16".to_string(), vec![m], &u16_slice_to_le_bytes(&dec.bias_fp16))?;
                        emitted_keys.insert(key);
                    }
                }
            } else if desc.source_layout == SourceLayout::Native3dExperts {
                let experts = decode_gptq_int4_moe_3d_slab(&b1_u32, &b2_u32)?;
                let e_cnt = experts.len();
                let (mut qw, mut sc, mut qz, mut gi, mut bi) =
                    (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new());
                for dec in &experts {
                    qw.extend_from_slice(&dec.qweight_u32);
                    sc.extend_from_slice(&dec.scales_fp16);
                    qz.extend_from_slice(&dec.qzeros_u32);
                    gi.extend_from_slice(&dec.g_idx_i32);
                    bi.extend_from_slice(&dec.bias_fp16);
                }
                for (suffix, dtype, shape, bytes) in [
                    ("qweight", "I32", vec![e_cnt, k8, m], u32_slice_to_le_bytes(&qw)),
                    ("scales", "F16", vec![e_cnt, ng, m], u16_slice_to_le_bytes(&sc)),
                    ("qzeros", "I32", vec![e_cnt, ng, m8], u32_slice_to_le_bytes(&qz)),
                    ("g_idx", "I32", vec![e_cnt, k], i32_slice_to_le_bytes(&gi)),
                ] {
                    let key = format!("{prefix}.{suffix}");
                    writer.push_tensor(key.clone(), dtype.to_string(), shape, &bytes)?;
                    emitted_keys.insert(key);
                }
                if has_bias {
                    let key = format!("{prefix}.bias");
                    writer.push_tensor(key.clone(), "F16".to_string(), vec![e_cnt, m], &u16_slice_to_le_bytes(&bi))?;
                    emitted_keys.insert(key);
                }
            } else {
                let ext_perm = if let Some(ref perm_ref) = desc.shared_column_shift_ref {
                    Some(le_bytes_to_u16_vec(quant.tensor_bytes(perm_ref)?)?)
                } else {
                    None
                };
                let dec = decode_gptq_int4_split_core(&b1_u32, &b2_u32, ext_perm.as_deref())?;
                for (suffix, dtype, shape, bytes) in [
                    ("qweight", "I32", vec![k8, m], u32_slice_to_le_bytes(&dec.qweight_u32)),
                    ("scales", "F16", vec![ng, m], u16_slice_to_le_bytes(&dec.scales_fp16)),
                    ("qzeros", "I32", vec![ng, m8], u32_slice_to_le_bytes(&dec.qzeros_u32)),
                    ("g_idx", "I32", vec![k], i32_slice_to_le_bytes(&dec.g_idx_i32)),
                ] {
                    let key = format!("{prefix}.{suffix}");
                    writer.push_tensor(key.clone(), dtype.to_string(), shape, &bytes)?;
                    emitted_keys.insert(key);
                }
                if has_bias {
                    let key = format!("{prefix}.bias");
                    writer.push_tensor(key.clone(), "F16".to_string(), vec![m], &u16_slice_to_le_bytes(&dec.bias_fp16))?;
                    emitted_keys.insert(key);
                }
            }
            decoded_count += 1;
            continue;
        }

        // 3. Tied embeddings / lm_head
        if let Some(ref tied_target) = desc.tied_target_ref {
            if desc.source_layout == SourceLayout::TiedBothPresent {
                let target_desc = desc_map.get(tied_target).ok_or_else(|| {
                    format!("Tied tensor '{base_name}' references missing descriptor '{tied_target}'")
                })?;
                let decoded_u16 = decode_described_bf16(&quant, tied_target, target_desc, &mut mismatches)?;
                writer.push_tensor(
                    base_name.clone(),
                    desc.orig_dtype.clone(),
                    desc.orig_shape.clone(),
                    &u16_slice_to_le_bytes(&decoded_u16),
                )?;
                emitted_keys.insert(base_name.clone());
                decoded_count += 1;
            }
            continue;
        }

        // 4. FP8 E4M3 Seven-Octave Split Draft
        if desc.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32() {
            let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf1_u32"))?)?;
            let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf2_u32"))?)?;
            let (rec_bytes, _m_rows, _k_cols, _scale) =
                crate::next_gen_codec::fp8_seven_octave::decode_fp8_seven_octave_tensor(&b1_u32, &b2_u32)?;
            if desc.source_layout == SourceLayout::Split2dExperts {
                let template = desc.source_name_template.as_deref().ok_or_else(|| {
                    format!("Fp8SevenOctave Split2dExperts '{base_name}' missing source_name_template")
                })?;
                let (e_cnt, m_exp, k_exp) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
                let inv_key = format!("{base_name}.weight_scale_inv");
                let inv_meta_and_bytes = quant
                    .tensors
                    .get(&inv_key)
                    .and_then(|m| quant.tensor_bytes(&inv_key).ok().map(|b| (m.clone(), b.to_vec())));
                let dec_scales = if inv_meta_and_bytes.is_none() {
                    crate::next_gen_codec::fp8_seven_octave::decode_fp8_expert_scales_bf16(&b1_u32)?
                } else {
                    Vec::new()
                };
                let elems = m_exp * k_exp;
                for e in 0..e_cnt {
                    let orig_key = template.replace("{e}", &e.to_string());
                    writer.push_tensor(
                        orig_key.clone(),
                        desc.orig_dtype.clone(),
                        vec![m_exp, k_exp],
                        &rec_bytes[e * elems..(e + 1) * elems],
                    )?;
                    emitted_keys.insert(orig_key.clone());
                    if let Some((ref inv_meta, ref inv_bytes)) = inv_meta_and_bytes {
                        let inv_stride = inv_bytes.len() / e_cnt.max(1);
                        let sub_shape = if inv_meta.shape.len() > 1 {
                            inv_meta.shape[1..].to_vec()
                        } else {
                            vec![inv_stride / 2]
                        };
                        if let Some(pfx) = orig_key.strip_suffix(".weight") {
                            let ik = format!("{pfx}.weight_scale_inv");
                            writer.push_tensor(
                                ik.clone(),
                                inv_meta.dtype.clone(),
                                sub_shape,
                                &inv_bytes[e * inv_stride..(e + 1) * inv_stride],
                            )?;
                            emitted_keys.insert(ik);
                        }
                    } else if let Some(sc) = dec_scales.get(e).copied() {
                        if let Some(pfx) = orig_key.strip_suffix(".weight") {
                            let sk = format!("{pfx}.weight_scale");
                            writer.push_tensor(sk.clone(), "BF16".to_string(), vec![1], &sc.to_le_bytes())?;
                            emitted_keys.insert(sk);
                        }
                    }
                }
            } else {
                writer.push_tensor(
                    base_name.clone(),
                    desc.orig_dtype.clone(),
                    desc.orig_shape.clone(),
                    &rec_bytes,
                )?;
                emitted_keys.insert(base_name.clone());
            }
            decoded_count += 1;
            continue;
        }

        // 5. INT8 Centered 7-Bit SWAR Tile
        if desc.format_id == FormatId::Int8Centered7BitSwarTile.as_u32() {
            let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf1_u32"))?)?;
            let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&format!("{base_name}.weight_buf2_u32"))?)?;
            let decoded_i8 =
                crate::next_gen_codec::int8_split_draft::decode_int8_split_draft_tensor(&b1_u32, &b2_u32)?;
            let rec_bytes: Vec<u8> = decoded_i8.iter().map(|&v| v as u8).collect();
            if desc.source_layout == SourceLayout::Split2dExperts {
                let template = desc.source_name_template.as_deref().ok_or_else(|| {
                    format!("Int8SplitDraft Split2dExperts '{base_name}' missing source_name_template")
                })?;
                let (e_cnt, m_exp, k_exp) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
                let elems = m_exp * k_exp;
                let fused_scale_key = format!("{base_name}.weight_scale");
                let fused_scale = quant.tensor_bytes(&fused_scale_key).ok();
                for e in 0..e_cnt {
                    let orig_key = template.replace("{e}", &e.to_string());
                    writer.push_tensor(
                        orig_key.clone(),
                        desc.orig_dtype.clone(),
                        vec![m_exp, k_exp],
                        &rec_bytes[e * elems..(e + 1) * elems],
                    )?;
                    emitted_keys.insert(orig_key.clone());
                    if let (Some(fused), Some(pfx)) = (fused_scale, orig_key.strip_suffix(".weight")) {
                        let row_bytes = m_exp * 2;
                        let start = e * row_bytes;
                        if start + row_bytes <= fused.len() {
                            let sk = format!("{pfx}.weight_scale");
                            writer.push_tensor(
                                sk.clone(),
                                "BF16".to_string(),
                                vec![m_exp, 1],
                                &fused[start..start + row_bytes],
                            )?;
                            emitted_keys.insert(sk);
                        }
                    }
                }
            } else {
                writer.push_tensor(
                    base_name.clone(),
                    desc.orig_dtype.clone(),
                    desc.orig_shape.clone(),
                    &rec_bytes,
                )?;
                emitted_keys.insert(base_name.clone());
            }
            decoded_count += 1;
            continue;
        }

        // 6. BF16 / FP16 / FP32 encoded tensors (2D, 3D MoE, Conv1d/2d/3d lowered)
        let decoded_u16 = decode_described_bf16(&quant, base_name, desc, &mut mismatches)?;
        if desc.source_layout == SourceLayout::Split2dExperts {
            let template = desc.source_name_template.as_deref().ok_or_else(|| {
                format!("Split2dExperts '{base_name}' missing source_name_template")
            })?;
            let (e_cnt, m, k) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
            let u16_per_elem = if desc.orig_dtype == "F32" { 2usize } else { 1usize };
            let stride = m * k * u16_per_elem;
            for e in 0..e_cnt {
                let orig_key = template.replace("{e}", &e.to_string());
                let slice = &decoded_u16[e * stride..(e + 1) * stride];
                writer.push_tensor(
                    orig_key.clone(),
                    desc.orig_dtype.clone(),
                    vec![m, k],
                    &u16_slice_to_le_bytes(slice),
                )?;
                emitted_keys.insert(orig_key);
            }
        } else {
            writer.push_tensor(
                base_name.clone(),
                desc.orig_dtype.clone(),
                desc.orig_shape.clone(),
                &u16_slice_to_le_bytes(&decoded_u16),
            )?;
            emitted_keys.insert(base_name.clone());
        }
        decoded_count += 1;
    }

    if !mismatches.is_empty() {
        return Err(format!(
            "Dequantization validation errors in {}: {}",
            in_shard.display(),
            mismatches.join("; ")
        ));
    }

    // 7. Copy non-companion Passthrough tensors (un-permuting biases if verify_inv_perm_u16 exists).
    for (q_name, q_meta) in &quant.tensors {
        if is_companion_tensor_key(q_name, Some(&desc_map)) || emitted_keys.contains(q_name) {
            continue;
        }
        let inv_perm_key = format!("{q_name}.verify_inv_perm_u16");
        if let Ok(inv_bytes) = quant.tensor_bytes(&inv_perm_key) {
            let inv_perm = le_bytes_to_u16_vec(inv_bytes)?;
            let q_u16 = le_bytes_to_u16_vec(quant.tensor_bytes(q_name)?)?;
            let restored: Vec<u16> = inv_perm.iter().map(|&idx| q_u16[idx as usize]).collect();
            writer.push_tensor(
                q_name.clone(),
                q_meta.dtype.clone(),
                q_meta.shape.clone(),
                &u16_slice_to_le_bytes(&restored),
            )?;
        } else {
            writer.push_tensor(
                q_name.clone(),
                q_meta.dtype.clone(),
                q_meta.shape.clone(),
                quant.tensor_bytes(q_name)?,
            )?;
        }
        emitted_keys.insert(q_name.clone());
    }

    let names = writer.recorded_names();
    let (out_bytes, _) = writer.finish(&clean_meta)?;
    Ok((out_bytes, decoded_count, names))
}

fn restore_config_json(src_cfg: &Path, dst_cfg: &Path) -> Result<(), String> {
    let raw = fs::read_to_string(src_cfg)
        .map_err(|e| format!("Failed reading {}: {e}", src_cfg.display()))?;
    if let Ok(mut val) = serde_json::from_str::<Value>(&raw) {
        if let Some(obj) = val.as_object_mut() {
            let is_bitlock = obj
                .get("quantization_config")
                .and_then(Value::as_object)
                .and_then(|qc| qc.get("quant_method"))
                .and_then(Value::as_str)
                == Some("bitlock");
            if is_bitlock {
                if let Some(Value::Object(mut qc)) = obj.remove("quantization_config") {
                    if let Some(up_qc) = qc.remove("upstream_quantization_config") {
                        obj.insert("quantization_config".to_string(), up_qc);
                    }
                    if let Some(up_cc) = qc.remove("upstream_compression_config") {
                        obj.insert("compression_config".to_string(), up_cc);
                    }
                }
            }
            let pretty = serde_json::to_string_pretty(&val)
                .map_err(|e| format!("Failed serializing config.json: {e}"))?;
            fs::write(dst_cfg, pretty)
                .map_err(|e| format!("Failed writing {}: {e}", dst_cfg.display()))?;
            return Ok(());
        }
    }
    fs::copy(src_cfg, dst_cfg)
        .map_err(|e| format!("Failed copying {}: {e}", src_cfg.display()))?;
    Ok(())
}

/// Bit-exact lossless dequantization of a BitLock `u32` `.safetensors` file or multi-shard
/// checkpoint directory back to standard unquantized `.safetensors`.
///
/// Supports streaming a single `.safetensors` file to standard output when `output_path` is `"-"`,
/// without creating a literal `"-"` file on disk (rejecting directories cleanly).
pub fn dequantize_safetensors_path(input_path: &Path, output_path: &Path) -> Result<Value, String> {
    let to_stdout = output_path == Path::new("-");
    if input_path.is_dir() {
        if to_stdout {
            return Err(
                "dequantize --output - (stdout) is only supported for single .safetensors files, not directories"
                    .to_string(),
            );
        }
        fs::create_dir_all(output_path)
            .map_err(|e| format!("Failed creating {}: {e}", output_path.display()))?;
        let shards = collect_safetensors_paths(input_path);
        if shards.is_empty() {
            return Err(format!(
                "No .safetensors shards found in {}",
                input_path.display()
            ));
        }

        // Copy sidecar files (tokenizer, generation_config, etc.) and restore config.json.
        for entry in fs::read_dir(input_path)
            .map_err(|e| format!("Failed reading {}: {e}", input_path.display()))?
        {
            let entry = entry.map_err(|e| format!("Dir entry error: {e}"))?;
            let path = entry.path();
            if !path.is_file() {
                continue;
            }
            let fname = entry.file_name().to_string_lossy().to_string();
            if fname.ends_with(".safetensors") || fname == "model.safetensors.index.json" {
                continue;
            }
            let dst = output_path.join(&fname);
            if fname == "config.json" {
                restore_config_json(&path, &dst)?;
            } else {
                fs::copy(&path, &dst)
                    .map_err(|e| format!("Failed copying sidecar {}: {e}", path.display()))?;
            }
        }

        let mut total_out_bytes = 0usize;
        let mut total_decoded = 0usize;
        let mut weight_map = Map::new();
        for shard in &shards {
            let fname = shard
                .file_name()
                .and_then(|s| s.to_str())
                .ok_or_else(|| format!("Invalid shard filename: {}", shard.display()))?;
            let out_shard = output_path.join(fname);
            let (out_bytes, decoded_cnt, names) = dequantize_single_shard(shard, &out_shard)?;
            total_out_bytes += out_bytes;
            total_decoded += decoded_cnt;
            for name in names {
                weight_map.insert(name, Value::String(fname.to_string()));
            }
        }

        if shards.len() > 1 {
            let index_val = json!({
                "metadata": { "total_size": total_out_bytes },
                "weight_map": Value::Object(weight_map),
            });
            let pretty = serde_json::to_string_pretty(&index_val)
                .map_err(|e| format!("Failed serializing model.safetensors.index.json: {e}"))?;
            fs::write(output_path.join("model.safetensors.index.json"), pretty)
                .map_err(|e| format!("Failed writing model.safetensors.index.json: {e}"))?;
        }

        return Ok(json!({
            "command": "dequantize",
            "codec_family": "lossless_dyadic_integer_v1",
            "input_path": input_path.display().to_string(),
            "output_path": output_path.display().to_string(),
            "num_shards": shards.len(),
            "decoded_tensors": total_decoded,
            "output_bytes": total_out_bytes,
        }));
    }

    if to_stdout {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos())
            .unwrap_or(0);
        let tmp_path = std::env::temp_dir().join(format!(
            "bitlock_dequant_stdout_{}_{}.safetensors",
            std::process::id(),
            nanos
        ));
        let res = dequantize_single_shard(input_path, &tmp_path).and_then(|(out_bytes, decoded_cnt, names)| {
            let mut src = File::open(&tmp_path)
                .map_err(|e| format!("Failed opening temp stdout shard {}: {e}", tmp_path.display()))?;
            let stdout = std::io::stdout();
            let mut handle = stdout.lock();
            std::io::copy(&mut src, &mut handle)
                .map_err(|e| format!("Failed streaming dequantized bytes to stdout: {e}"))?;
            use std::io::Write;
            handle
                .flush()
                .map_err(|e| format!("Failed flushing stdout: {e}"))?;
            Ok((out_bytes, decoded_cnt, names))
        });
        let _ = fs::remove_file(&tmp_path);
        let (out_bytes, decoded_cnt, names) = res?;
        return Ok(json!({
            "command": "dequantize",
            "codec_family": "lossless_dyadic_integer_v1",
            "input_path": input_path.display().to_string(),
            "output_path": "-",
            "decoded_tensors": decoded_cnt,
            "output_tensors": names.len(),
            "output_bytes": out_bytes,
        }));
    }

    let (out_bytes, decoded_cnt, names) = dequantize_single_shard(input_path, output_path)?;
    Ok(json!({
        "command": "dequantize",
        "codec_family": "lossless_dyadic_integer_v1",
        "input_path": input_path.display().to_string(),
        "output_path": output_path.display().to_string(),
        "decoded_tensors": decoded_cnt,
        "output_tensors": names.len(),
        "output_bytes": out_bytes,
    }))
}

/// Stream the first `max_tensors` tensors from `input_path` into `output_path` in `16 MiB` chunks
/// (`0` full-shard RAM load) and return `(written_bytes, sha256_hex)`.
pub fn slice_safetensors_file(
    input_path: &Path,
    output_path: &Path,
    max_tensors: usize,
) -> Result<(usize, String), String> {
    let idx = SafetensorsHeaderIndex::open_header_only(input_path)?;
    let src_file = File::open(input_path)
        .map_err(|e| format!("Failed to open {}: {e}", input_path.display()))?;
    let mut writer = StreamingSafetensorsWriter::create(output_path)?;
    for (name, _) in idx.tensors.iter().take(max_tensors) {
        writer.push_tensor_from_index(&idx, &src_file, name, name.clone())?;
    }
    let (written_bytes, _) = writer.finish(&idx.metadata)?;

    let mut out_file = File::open(output_path)
        .map_err(|e| format!("Failed to reopen {} for SHA-256: {e}", output_path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = out_file
            .read(&mut buf)
            .map_err(|e| format!("Failed reading {} for SHA-256: {e}", output_path.display()))?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok((written_bytes, hex_encode(&hasher.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::quantize_model::{quantize_bf16_safetensors_file, QuantizeConfig};
    use crate::next_gen_codec::safetensors_io::{write_aligned_safetensors, OutputTensor};

    #[test]
    fn test_next_gen_inspect_dequantize_and_slice_roundtrip() {
        let dir = Path::new("/dev/shm/bitlock_ephemeral_inspect_deq_test");
        let _ = fs::remove_dir_all(dir);
        fs::create_dir_all(dir).expect("create eph dir");

        let (m, k) = (256usize, 256usize);
        let mut w_u16 = Vec::with_capacity(m * k);
        for r in 0..m {
            for c in 0..k {
                let q = (((r * 131 + c * 17) % 31) as i32) - 15;
                let bits: u16 = if q == 0 {
                    0
                } else {
                    let sign = if q < 0 { 0x8000u16 } else { 0u16 };
                    let mag = q.unsigned_abs();
                    let msb = 31 - mag.leading_zeros();
                    let exp = (127u32 - 5 + msb) as u16;
                    let mant = ((mag << (7 - msb)) & 0x7F) as u16;
                    sign | (exp << 7) | mant
                };
                w_u16.push(bits);
            }
        }
        let bias_u16: Vec<u16> = (0..m).map(|i| 0x3F80u16.wrapping_add((i & 7) as u16)).collect();

        let orig_path = dir.join("orig.safetensors");
        let quant_path = dir.join("quant.safetensors");
        let deq_path = dir.join("deq.safetensors");
        let slice_path = dir.join("slice.safetensors");

        let mut meta = BTreeMap::new();
        meta.insert("format".to_string(), "pt".to_string());
        write_aligned_safetensors(
            &orig_path,
            &meta,
            &[
                OutputTensor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![m, k],
                    data: u16_slice_to_le_bytes(&w_u16),
                },
                OutputTensor {
                    name: "model.layers.0.input_layernorm.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![m],
                    data: u16_slice_to_le_bytes(&bias_u16),
                },
            ],
        )
        .expect("write orig");

        let mut cfg = QuantizeConfig::default();
        cfg.roofline.stage_a_launch_10fs = 0;
        cfg.roofline.min_compressible_bytes = 0;
        quantize_bf16_safetensors_file(&orig_path, &quant_path, &cfg).expect("quantize");

        let insp_q = inspect_safetensors_path(&quant_path).expect("inspect quant");
        assert_eq!(insp_q["format"], json!("bitlock_u32_safetensors"));
        assert_eq!(insp_q["aligned_256_ok"], json!(true));
        assert!(insp_q["encoded_tensors"].as_u64().unwrap() >= 1);

        let insp_orig = inspect_safetensors_path(&orig_path).expect("inspect orig");
        assert_eq!(insp_orig["format"], json!("safetensors"));
        assert_eq!(insp_orig["num_tensors"], json!(2));

        let deq_rep = dequantize_safetensors_path(&quant_path, &deq_path).expect("dequantize");
        assert!(deq_rep["decoded_tensors"].as_u64().unwrap() >= 1);

        let orig_loaded = LoadedSafetensors::open(&orig_path).expect("open orig");
        let deq_loaded = LoadedSafetensors::open(&deq_path).expect("open deq");
        assert_eq!(orig_loaded.tensors.len(), deq_loaded.tensors.len());
        for (name, orig_meta) in &orig_loaded.tensors {
            let deq_meta = deq_loaded.tensors.get(name).expect("deq tensor present");
            assert_eq!(orig_meta.dtype, deq_meta.dtype);
            assert_eq!(orig_meta.shape, deq_meta.shape);
            assert_eq!(
                orig_loaded.tensor_bytes(name).unwrap(),
                deq_loaded.tensor_bytes(name).unwrap(),
                "bit-exact dequantize mismatch on {name}"
            );
        }

        let (slice_bytes, sha) = slice_safetensors_file(&orig_path, &slice_path, 1).expect("slice");
        assert!(slice_bytes > 0 && sha.len() == 64);
        let sliced = LoadedSafetensors::open(&slice_path).expect("open slice");
        assert_eq!(sliced.tensors.len(), 1);

        let _ = fs::remove_dir_all(dir);
    }
}
