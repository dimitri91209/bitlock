// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Full-checkpoint NVFP4 quantizer (`FormatId::Nvfp4E2M1Delta4Scales = 9` for linear layers +
//! strictly smaller of `FormatId::Bf16SubtractiveSevenOctave = 10` vs
//! `FormatId::Bf16ChainedPopcount12OctDirect = 2` for non-head 2D/lowered-conv `BF16` tensors +
//! `FormatId::Bf16ChainedPopcount12OctDirect = 2` `8p2` `ExactFunnel` for `>= 8192`-row `BF16`
//! `lm_head` + `FormatId::Fp16SubtractiveFourOctave = 11` for 2D/lowered-conv `F16` tensors +
//! `FormatId::Passthrough = 0` for 1D norms & metadata scalars).
//!
//! Used by: `cli/commands_quantize.rs`, `verify_lossless.rs`.
//! Calls: `nvfp4_e2m1_delta4_scales/{encoder,decoder}`, `subtractive_seven_octave`, `safetensors_io`.

use crate::next_gen_codec::anchor_and_pack::{encode_bf16_tensor, Bf16EncodeOptions};
use crate::next_gen_codec::binary_format::{
    align_up_256, le_bytes_to_u16_vec, u32_slice_to_le_bytes, FormatId, SourceLayout,
    TensorDescriptor, TensorDescriptorMap,
};
use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::{
    decode_nvfp4_e2m1_delta4_moe_3d_slab, decode_nvfp4_e2m1_delta4_tensor,
    encode_nvfp4_e2m1_delta4_moe_3d_slab, encode_nvfp4_e2m1_delta4_tensor_with_scale_mode,
    Nvfp4ExpertRawInput,
};
use crate::next_gen_codec::quantize_model::QuantizeSummary;
use crate::next_gen_codec::safetensors_io::{
    maybe_stamp_sampling_defaults_for_output, parent_dir_or_dot, write_aligned_safetensors,
    LoadedSafetensors, OutputTensor, SafetensorsHeaderIndex,
};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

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

/// Read optional scalar (`1` element) or per-expert (`num_experts` elements) `F32` global scale
/// tensor as exact raw IEEE-754 bits.
fn read_optional_f32_scale_vec_bits(
    loaded: &LoadedSafetensors,
    key: &str,
    num_experts: usize,
) -> Result<Vec<Option<u32>>, String> {
    if !loaded.tensors.contains_key(key) {
        return Ok(vec![None; num_experts]);
    }
    let bytes = loaded.tensor_bytes(key)?;
    if bytes.len() == 4 {
        let bits = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]);
        return Ok(vec![Some(bits); num_experts]);
    }
    if bytes.len() == 4 * num_experts {
        let mut out = Vec::with_capacity(num_experts);
        for chunk in bytes.chunks_exact(4) {
            out.push(Some(u32::from_le_bytes([
                chunk[0], chunk[1], chunk[2], chunk[3],
            ])));
        }
        return Ok(out);
    }
    Err(format!(
        "{key}: expected 4 or {} bytes for F32 global scale, got {}",
        4 * num_experts,
        bytes.len()
    ))
}

/// Return `true` when `path` (directory or single `.safetensors` file) is an unmodified
/// `compressed-tensors` (`*.weight_packed` + `*.weight_scale`) or `modelopt`
/// (`*.weight` + `*.weight_scale` + `*.weight_scale_2`) `NVFP4` checkpoint.
pub fn is_nvfp4_checkpoint(path: &Path) -> bool {
    let check_shard = |shard_path: &Path| -> bool {
        let Ok(idx) = SafetensorsHeaderIndex::open_header_only(shard_path) else {
            return false;
        };
        if idx.metadata.contains_key("codec_schema_version") {
            return false;
        }
        let has_wp = idx.tensors.keys().any(|k| k.ends_with(".weight_packed"));
        let has_ws = idx.tensors.keys().any(|k| k.ends_with(".weight_scale"));
        let has_ws2 = idx.tensors.keys().any(|k| k.ends_with(".weight_scale_2"));
        let has_w_u8 = idx
            .tensors
            .iter()
            .any(|(k, m)| k.ends_with(".weight") && m.dtype == "U8");
        (has_wp && has_ws) || (has_w_u8 && has_ws && has_ws2)
    };
    if path.is_file() {
        return check_shard(path);
    }
    let Ok(entries) = std::fs::read_dir(path) else {
        return false;
    };
    for entry in entries.flatten() {
        let p = entry.path();
        if p.extension().and_then(|e| e.to_str()) == Some("safetensors") && check_shard(&p) {
            return true;
        }
    }
    false
}

/// Descriptor record for one discovered NVFP4 linear projection (either `compressed-tensors` or `modelopt`).
struct DiscoveredNvfp4Linear {
    prefix: String,
    weight_key: String,
    scale_key: String,
    global_scale_key: Option<String>,
    is_direct_global_scale: bool,
    is_native_3d: bool,
}

/// Quantize a single `NVFP4` `.safetensors` shard (`compressed-tensors` or `modelopt`, including
/// Split-2D `3D [E, M, K]` MoE slab fusion) into `lossless_dyadic_integer_v1`.
pub fn quantize_nvfp4_safetensors_file(
    in_path: &Path,
    out_path: &Path,
) -> Result<QuantizeSummary, String> {
    let loaded = LoadedSafetensors::open(in_path)?;
    let original_bytes = loaded.file_len();

    let mut discovered: BTreeMap<String, DiscoveredNvfp4Linear> = BTreeMap::new();
    let mut consumed_keys: BTreeSet<String> = BTreeSet::new();
    for (key, meta) in &loaded.tensors {
        if let Some(prefix) = key.strip_suffix(".weight_packed") {
            let scale_key = format!("{prefix}.weight_scale");
            if let Some(scale_meta) = loaded.tensors.get(&scale_key) {
                let is_native_3d = meta.shape.len() == 3
                    && meta.shape[0] >= 2
                    && scale_meta.shape.len() == 3
                    && scale_meta.shape[0] == meta.shape[0];
                let is_2d = meta.shape.len() == 2 && scale_meta.shape.len() == 2;
                if is_2d || is_native_3d {
                    let wgs_key = format!("{prefix}.weight_global_scale");
                    let has_wgs = loaded.tensors.contains_key(&wgs_key);
                    consumed_keys.insert(key.clone());
                    consumed_keys.insert(scale_key.clone());
                    if has_wgs {
                        consumed_keys.insert(wgs_key.clone());
                    }
                    discovered.insert(
                        prefix.to_string(),
                        DiscoveredNvfp4Linear {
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
        } else if meta.dtype == "U8" && (meta.shape.len() == 2 || (meta.shape.len() == 3 && meta.shape[0] >= 2)) {
            if let Some(prefix) = key.strip_suffix(".weight") {
                let scale_key = format!("{prefix}.weight_scale");
                let ws2_key = format!("{prefix}.weight_scale_2");
                if let Some(scale_meta) = loaded.tensors.get(&scale_key) {
                    let is_native_3d = meta.shape.len() == 3
                        && scale_meta.shape.len() == 3
                        && scale_meta.shape[0] == meta.shape[0];
                    let is_2d = meta.shape.len() == 2 && scale_meta.shape.len() == 2;
                    if (is_2d || is_native_3d) && loaded.tensors.contains_key(&ws2_key) {
                        consumed_keys.insert(key.clone());
                        consumed_keys.insert(scale_key.clone());
                        consumed_keys.insert(ws2_key.clone());
                        discovered.insert(
                            prefix.to_string(),
                            DiscoveredNvfp4Linear {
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

    // Group Split-2D MoE experts into `(layer_mlp, role) -> BTreeMap<expert_idx, DiscoveredNvfp4Linear>`.
    let mut moe_groups: BTreeMap<(String, String), BTreeMap<usize, String>> = BTreeMap::new();
    let mut dense_prefixes: Vec<String> = Vec::new();
    for (prefix, entry) in &discovered {
        if entry.is_native_3d {
            dense_prefixes.push(prefix.clone());
        } else if let Some((layer_mlp, exp_idx, role)) = parse_split_2d_expert_prefix(prefix) {
            moe_groups
                .entry((layer_mlp, role))
                .or_default()
                .insert(exp_idx, prefix.clone());
        } else {
            dense_prefixes.push(prefix.clone());
        }
    }

    let mut out_tensors: Vec<OutputTensor> = Vec::new();
    let mut descriptors: TensorDescriptorMap = BTreeMap::new();
    let mut encoded_tensors = 0usize;
    let mut passthrough_tensors = 0usize;
    let mut fused_moe_slabs = 0usize;

    // 1a. Encode Split-2D MoE groups into contiguous `3D [E, M, K]` slabs.
    for ((layer_mlp, role), expert_map) in moe_groups {
        let num_experts = expert_map.len();
        let is_contiguous = expert_map.keys().enumerate().all(|(i, &k)| i == k);
        if num_experts == 0 || !is_contiguous {
            for pfx in expert_map.values() {
                dense_prefixes.push(pfx.clone());
            }
            continue;
        }
        let first = &discovered[&expert_map[&0]];
        let wp_meta = &loaded.tensors[&first.weight_key];
        let m_rows = wp_meta.shape[0];
        let k_cols = wp_meta.shape[1] * 2;
        let is_direct = first.is_direct_global_scale;

        let mut exp_raw_storage: Vec<(&[u8], &[u8], Option<u32>)> = Vec::with_capacity(num_experts);
        for exp_idx in 0..num_experts {
            let entry = &discovered[&expert_map[&exp_idx]];
            let wp_bytes = loaded.tensor_bytes(&entry.weight_key)?;
            let ws_bytes = loaded.tensor_bytes(&entry.scale_key)?;
            let gs_bits = match entry.global_scale_key {
                Some(ref gk) => read_optional_f32_scale_vec_bits(&loaded, gk, 1)?[0],
                None => None,
            };
            exp_raw_storage.push((wp_bytes, ws_bytes, gs_bits));
        }
        let exp_inputs: Vec<Nvfp4ExpertRawInput<'_>> = exp_raw_storage
            .iter()
            .map(|&(wp, ws, gs)| Nvfp4ExpertRawInput {
                weight_packed_u8: wp,
                weight_scale_u8: ws,
                global_scale_raw_f32_bits: gs,
            })
            .collect();

        let enc = encode_nvfp4_e2m1_delta4_moe_3d_slab(&exp_inputs, m_rows, k_cols, is_direct)?;
        let logical_name = format!("{layer_mlp}.{role}.moe_3d_slab");
        out_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf1_u32"),
            dtype: "U32".to_string(),
            shape: vec![enc.weight_buf1_u32.len()],
            data: u32_slice_to_le_bytes(&enc.weight_buf1_u32),
        });
        out_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf2_u32"),
            dtype: "U32".to_string(),
            shape: vec![enc.weight_buf2_u32.len()],
            data: u32_slice_to_le_bytes(&enc.weight_buf2_u32),
        });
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
        encoded_tensors += 1;
        fused_moe_slabs += 1;
    }

    // 1b. Encode dense 2D and native 3D `[E, M, K]` NVFP4 linear layers.
    dense_prefixes.sort();
    for prefix in &dense_prefixes {
        let entry = &discovered[prefix];
        let wp_meta = loaded
            .tensors
            .get(&entry.weight_key)
            .ok_or_else(|| format!("Missing {}", entry.weight_key))?;
        let ws_meta = loaded
            .tensors
            .get(&entry.scale_key)
            .ok_or_else(|| format!("Missing {}", entry.scale_key))?;
        let wp_bytes = loaded.tensor_bytes(&entry.weight_key)?;
        let ws_bytes = loaded.tensor_bytes(&entry.scale_key)?;
        let gs_part = entry.global_scale_key.as_deref().unwrap_or("");
        let template = format!("{}|{}|{}", entry.weight_key, entry.scale_key, gs_part);
        let logical_name = format!("{}.weight", entry.prefix);

        if entry.is_native_3d {
            let num_experts = wp_meta.shape[0];
            let m_rows = wp_meta.shape[1];
            let k_cols = wp_meta.shape[2] * 2;
            if ws_meta.shape.len() != 3 || ws_meta.shape[0] != num_experts {
                return Err(format!(
                    "NVFP4 native 3D scale shape mismatch at {prefix}: {:?}",
                    ws_meta.shape
                ));
            }
            let wp_exp_stride = m_rows * (k_cols / 2);
            let ws_exp_stride = m_rows * (k_cols / 16);
            if wp_bytes.len() != num_experts * wp_exp_stride
                || ws_bytes.len() != num_experts * ws_exp_stride
            {
                return Err(format!(
                    "NVFP4 native 3D byte length mismatch at {prefix}: wp={} ws={}",
                    wp_bytes.len(),
                    ws_bytes.len()
                ));
            }
            let gs_vec = match entry.global_scale_key {
                Some(ref gk) => read_optional_f32_scale_vec_bits(&loaded, gk, num_experts)?,
                None => vec![None; num_experts],
            };
            let exp_inputs: Vec<Nvfp4ExpertRawInput<'_>> = (0..num_experts)
                .map(|e| Nvfp4ExpertRawInput {
                    weight_packed_u8: &wp_bytes[e * wp_exp_stride..(e + 1) * wp_exp_stride],
                    weight_scale_u8: &ws_bytes[e * ws_exp_stride..(e + 1) * ws_exp_stride],
                    global_scale_raw_f32_bits: gs_vec[e],
                })
                .collect();
            let enc = encode_nvfp4_e2m1_delta4_moe_3d_slab(
                &exp_inputs,
                m_rows,
                k_cols,
                entry.is_direct_global_scale,
            )?;
            out_tensors.push(OutputTensor {
                name: format!("{logical_name}.weight_buf1_u32"),
                dtype: "U32".to_string(),
                shape: vec![enc.weight_buf1_u32.len()],
                data: u32_slice_to_le_bytes(&enc.weight_buf1_u32),
            });
            out_tensors.push(OutputTensor {
                name: format!("{logical_name}.weight_buf2_u32"),
                dtype: "U32".to_string(),
                shape: vec![enc.weight_buf2_u32.len()],
                data: u32_slice_to_le_bytes(&enc.weight_buf2_u32),
            });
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
            encoded_tensors += 1;
            fused_moe_slabs += 1;
            continue;
        }

        if wp_meta.shape.len() != 2 || ws_meta.shape.len() != 2 {
            return Err(format!("Expected 2D NVFP4 tensors at {prefix}"));
        }
        let m_rows = wp_meta.shape[0];
        let k_cols = wp_meta.shape[1] * 2;
        let raw_s2_bits = match entry.global_scale_key {
            Some(ref gk) => read_optional_f32_scale_vec_bits(&loaded, gk, 1)?[0],
            None => None,
        };

        let enc = encode_nvfp4_e2m1_delta4_tensor_with_scale_mode(
            wp_bytes,
            ws_bytes,
            m_rows,
            k_cols,
            raw_s2_bits,
            entry.is_direct_global_scale,
        )?;
        out_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf1_u32"),
            dtype: "U32".to_string(),
            shape: vec![enc.weight_buf1_u32.len()],
            data: u32_slice_to_le_bytes(&enc.weight_buf1_u32),
        });
        out_tensors.push(OutputTensor {
            name: format!("{logical_name}.weight_buf2_u32"),
            dtype: "U32".to_string(),
            shape: vec![enc.weight_buf2_u32.len()],
            data: u32_slice_to_le_bytes(&enc.weight_buf2_u32),
        });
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
        encoded_tensors += 1;
    }

    // 2. Encode 2D BF16/FP16 tensors (`embed_tokens.weight`, `lm_head.weight`) and lowered
    //    multimodal Conv1d/2d/3d tensors, and pass through 1D norms & metadata scalars verbatim.
    let mut conv_lowered_count = 0usize;
    for (name, meta) in &loaded.tensors {
        if consumed_keys.contains(name) {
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
                                && crate::next_gen_codec::quantize_model::is_native_3d_moe_tensor(name) =>
                        {
                            Some((e, m, k, SourceLayout::Native3dExperts))
                        }
                        _ => None,
                    }
                } else {
                    None
                }
            });
        if let Some((num_experts, m_rows, k_cols, source_layout)) = target_layout {
            let is_head = name == "lm_head.weight" || name.ends_with(".lm_head.weight");
            let weights_u16 = le_bytes_to_u16_vec(raw_bytes)?;
            let (bf16_opts, enc) = if meta.dtype == "F16" {
                let opts = Bf16EncodeOptions {
                    format_id: FormatId::Fp16SubtractiveFourOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                let enc = encode_bf16_tensor(&weights_u16, num_experts, m_rows, k_cols, &[], opts)?;
                (opts, enc)
            } else if num_experts > 1 {
                // Native 3D BF16 MoE expert slabs use Format 10 directly (0 Row-CSR/Tail-CSR).
                let opts = Bf16EncodeOptions {
                    format_id: FormatId::Bf16SubtractiveSevenOctave,
                    has_o1_row_offsets: false,
                    plane_a_is_8bit: false,
                    emit_funnel_norms: false,
                    has_column_shift: false,
                };
                let enc = encode_bf16_tensor(&weights_u16, num_experts, m_rows, k_cols, &[], opts)?;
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
            let buf1_bytes = u32_slice_to_le_bytes(&enc.buf1_u32);
            let buf2_words = enc.buf2_u32.as_deref().unwrap_or(&[]);
            let buf2_bytes_len = buf2_words.len() * 4;
            if align_up_256(buf1_bytes.len()) + align_up_256(buf2_bytes_len) < raw_bytes.len() {
                out_tensors.push(OutputTensor {
                    name: format!("{name}.weight_buf1_u32"),
                    dtype: "U32".to_string(),
                    shape: vec![enc.buf1_u32.len()],
                    data: buf1_bytes,
                });
                if !buf2_words.is_empty() {
                    out_tensors.push(OutputTensor {
                        name: format!("{name}.weight_buf2_u32"),
                        dtype: "U32".to_string(),
                        shape: vec![buf2_words.len()],
                        data: u32_slice_to_le_bytes(buf2_words),
                    });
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
                encoded_tensors += 1;
                if is_conv {
                    conv_lowered_count += 1;
                }
                continue;
            }
        }
        out_tensors.push(OutputTensor {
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
        passthrough_tensors += 1;
    }

    let mut out_meta = loaded.metadata.clone();
    out_meta.insert("codec_schema_version".to_string(), "1.0.0".to_string());
    out_meta.insert(
        "codec_family".to_string(),
        "lossless_dyadic_integer_v1".to_string(),
    );
    out_meta.insert(
        "speculative_mode".to_string(),
        "nvfp4_e2m1_delta4_scales".to_string(),
    );
    let desc_json = serde_json::to_string(&descriptors)
        .map_err(|e| format!("Failed to serialize tensor_descriptors_json: {e}"))?;
    out_meta.insert("tensor_descriptors_json".to_string(), desc_json);
    maybe_stamp_sampling_defaults_for_output(
        parent_dir_or_dot(in_path),
        &mut out_meta,
        &out_tensors,
        original_bytes,
    )?;

    write_aligned_safetensors(out_path, &out_meta, &out_tensors)?;
    let quantized_bytes = std::fs::metadata(out_path)
        .map_err(|e| format!("Failed to stat {}: {e}", out_path.display()))?
        .len() as usize;

    Ok(QuantizeSummary {
        original_bytes,
        quantized_bytes,
        encoded_count: encoded_tensors,
        passthrough_count: passthrough_tensors,
        fused_moe_slabs,
        conv_lowered_count,
    })
}

/// Quantize a full `NVFP4` / `MIXED_PRECISION` checkpoint directory using pure-`std`
/// multi-shard streaming ingest (handles cross-shard split experts, `input_scale` coalescing,
/// `MTP` `FP8_PB_WO` `BF16` `weight_scale_inv`, native 3D `BF16` `MTP`, and standalone raw `PLE`
/// `Passthrough` shards with `0` `mmap` and `0` symlinks).
pub fn quantize_nvfp4_checkpoint_dir(
    in_dir: &Path,
    out_dir: &Path,
) -> Result<QuantizeSummary, String> {
    crate::next_gen_codec::nvfp4_e2m1_delta4_scales::streaming_ingest::quantize_nvfp4_checkpoint_streaming(
        in_dir, out_dir,
    )
}

/// Helper called by `verify_lossless.rs` to verify one `FormatId::Nvfp4E2M1Delta4Scales (9)` logical tensor
/// (either `2D` or `3D [E, M, K]` `Split2dExperts` MoE slab) bit-for-bit against its original weights & scales.
pub fn verify_nvfp4_descriptor_entry(
    logical_name: &str,
    desc: &TensorDescriptor,
    buf1_u32: &[u32],
    buf2_u32: &[u32],
    read_orig_bytes: &dyn Fn(&str) -> Result<Vec<u8>, String>,
    verified_orig_keys: &mut BTreeSet<String>,
    mismatches: &mut Vec<String>,
) -> Result<(), String> {
    let template = desc
        .source_name_template
        .as_deref()
        .ok_or_else(|| format!("{logical_name}: missing NVFP4 source_name_template"))?;
    let parts: Vec<&str> = template.split('|').collect();
    if parts.len() < 2 {
        return Err(format!("{logical_name}: invalid NVFP4 source_name_template '{template}'"));
    }
    let wp_tpl = parts[0];
    let ws_tpl = parts[1];
    let wgs_tpl = parts.get(2).copied().unwrap_or("");

    if desc.source_layout == SourceLayout::Split2dExperts {
        let decoded_experts = decode_nvfp4_e2m1_delta4_moe_3d_slab(buf1_u32, buf2_u32)?;
        for (exp_idx, dec) in decoded_experts.iter().enumerate() {
            let e_str = exp_idx.to_string();
            let wp_key = wp_tpl.replace("{e}", &e_str);
            let ws_key = ws_tpl.replace("{e}", &e_str);
            let orig_wp = read_orig_bytes(&wp_key)?;
            if orig_wp != dec.weight_packed_u8 {
                mismatches.push(format!("{wp_key}: NVFP4 3D MoE weight bit-exact mismatch"));
            }
            verified_orig_keys.insert(wp_key);
            let orig_ws = read_orig_bytes(&ws_key)?;
            if orig_ws != dec.weight_scale_u8 {
                mismatches.push(format!("{ws_key}: NVFP4 3D MoE weight_scale bit-exact mismatch"));
            }
            verified_orig_keys.insert(ws_key);
            if !wgs_tpl.is_empty() {
                let wgs_key = wgs_tpl.replace("{e}", &e_str);
                let orig_wgs = read_orig_bytes(&wgs_key)?;
                let expected_wgs = dec
                    .weight_global_scale_raw_f32_bits
                    .ok_or_else(|| format!("{logical_name}: missing decoded global scale for expert {exp_idx}"))?
                    .to_le_bytes()
                    .to_vec();
                if orig_wgs != expected_wgs {
                    mismatches.push(format!("{wgs_key}: NVFP4 3D MoE global scale bit-exact mismatch"));
                }
                verified_orig_keys.insert(wgs_key);
            }
        }
        return Ok(());
    }

    if desc.source_layout == SourceLayout::Native3dExperts {
        let decoded_experts = decode_nvfp4_e2m1_delta4_moe_3d_slab(buf1_u32, buf2_u32)?;
        let mut concat_wp = Vec::new();
        let mut concat_ws = Vec::new();
        let mut concat_wgs = Vec::new();
        for (exp_idx, dec) in decoded_experts.iter().enumerate() {
            concat_wp.extend_from_slice(&dec.weight_packed_u8);
            concat_ws.extend_from_slice(&dec.weight_scale_u8);
            if !wgs_tpl.is_empty() {
                let bits = dec.weight_global_scale_raw_f32_bits.ok_or_else(|| {
                    format!("{logical_name}: missing decoded global scale for expert {exp_idx}")
                })?;
                concat_wgs.extend_from_slice(&bits.to_le_bytes());
            }
        }
        let orig_wp = read_orig_bytes(wp_tpl)?;
        if orig_wp != concat_wp {
            mismatches.push(format!("{wp_tpl}: NVFP4 native 3D MoE weight bit-exact mismatch"));
        }
        verified_orig_keys.insert(wp_tpl.to_string());
        let orig_ws = read_orig_bytes(ws_tpl)?;
        if orig_ws != concat_ws {
            mismatches.push(format!(
                "{ws_tpl}: NVFP4 native 3D MoE weight_scale bit-exact mismatch"
            ));
        }
        verified_orig_keys.insert(ws_tpl.to_string());
        if !wgs_tpl.is_empty() {
            let orig_wgs = read_orig_bytes(wgs_tpl)?;
            let matches_scalar = orig_wgs.len() == 4
                && concat_wgs.chunks_exact(4).all(|c| c == orig_wgs.as_slice());
            if orig_wgs != concat_wgs && !matches_scalar {
                mismatches.push(format!(
                    "{wgs_tpl}: NVFP4 native 3D MoE global scale bit-exact mismatch"
                ));
            }
            verified_orig_keys.insert(wgs_tpl.to_string());
        }
        return Ok(());
    }

    let dec = decode_nvfp4_e2m1_delta4_tensor(buf1_u32, buf2_u32)?;
    let orig_wp = read_orig_bytes(wp_tpl)?;
    if orig_wp != dec.weight_packed_u8 {
        mismatches.push(format!("{wp_tpl}: NVFP4 weight_packed bit-exact mismatch"));
    }
    verified_orig_keys.insert(wp_tpl.to_string());

    let orig_ws = read_orig_bytes(ws_tpl)?;
    if orig_ws != dec.weight_scale_u8 {
        mismatches.push(format!("{ws_tpl}: NVFP4 weight_scale bit-exact mismatch"));
    }
    verified_orig_keys.insert(ws_tpl.to_string());

    if !wgs_tpl.is_empty() {
        let orig_wgs = read_orig_bytes(wgs_tpl)?;
        let expected_wgs = dec
            .weight_global_scale_raw_f32_bits
            .ok_or_else(|| format!("{logical_name}: missing decoded weight_global_scale"))?
            .to_le_bytes()
            .to_vec();
        if orig_wgs != expected_wgs {
            mismatches.push(format!("{wgs_tpl}: NVFP4 weight_global_scale bit-exact mismatch"));
        }
        verified_orig_keys.insert(wgs_tpl.to_string());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_codec::safetensors_io::encode_aligned_safetensors_bytes;
    use crate::next_gen_codec::verify_lossless::verify_loaded_pair;

    #[test]
    fn native_3d_nvfp4_and_companion_bf16_f16_lossless_roundtrip() {
        let dir = std::path::PathBuf::from(format!(
            "/dev/shm/bitlock_ephemeral_fixer7_nvfp4_3d_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("create dir");

        let (e_cnt, m, k) = (2usize, 16usize, 64usize);
        let wp_len = e_cnt * m * (k / 2);
        let ws_len = e_cnt * m * (k / 16);
        let wp_ct: Vec<u8> = (0..wp_len).map(|i| ((i * 37 + 13) & 0xFF) as u8).collect();
        let ws_ct: Vec<u8> = (0..ws_len).map(|i| 0x38u8 + ((i % 3) as u8)).collect();
        let mut wgs_ct = Vec::with_capacity(e_cnt * 4);
        wgs_ct.extend_from_slice(&0x4000_0000u32.to_le_bytes()); // 2.0
        wgs_ct.extend_from_slice(&0x4080_0000u32.to_le_bytes()); // 4.0

        let wp_mo: Vec<u8> = (0..wp_len).map(|i| ((i * 53 + 7) & 0xFF) as u8).collect();
        let ws_mo: Vec<u8> = (0..ws_len).map(|i| 0x30u8 + ((i % 2) as u8)).collect();
        let ws2_mo = 0x3D80_0000u32.to_le_bytes().to_vec(); // scalar F32

        let make_bf16 = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let bits: u16 = if i == 0 {
                    0x8000
                } else {
                    (((i * 5) & 1) as u16) << 15 | ((123u16 + ((i * 3) % 4) as u16) << 7) | ((i * 11) & 0x7F) as u16
                };
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };
        let make_fp16 = |n: usize| -> Vec<u8> {
            let mut out = Vec::with_capacity(n * 2);
            for i in 0..n {
                let bits: u16 = (((i * 7) & 1) as u16) << 15
                    | ((11u16 + ((i * 3) % 4) as u16) << 10)
                    | ((i * 13) & 0x3FF) as u16;
                out.extend_from_slice(&bits.to_le_bytes());
            }
            out
        };

        let tensors = vec![
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.weight_packed".to_string(),
                dtype: "U8".to_string(),
                shape: vec![e_cnt, m, k / 2],
                data: wp_ct,
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.weight_scale".to_string(),
                dtype: "F8_E4M3".to_string(),
                shape: vec![e_cnt, m, k / 16],
                data: ws_ct,
            },
            OutputTensor {
                name: "model.layers.0.mlp.experts.gate_up_proj.weight_global_scale".to_string(),
                dtype: "F32".to_string(),
                shape: vec![e_cnt],
                data: wgs_ct,
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.weight".to_string(),
                dtype: "U8".to_string(),
                shape: vec![e_cnt, m, k / 2],
                data: wp_mo,
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.weight_scale".to_string(),
                dtype: "F8_E4M3".to_string(),
                shape: vec![e_cnt, m, k / 16],
                data: ws_mo,
            },
            OutputTensor {
                name: "model.layers.1.mlp.experts.down_proj.weight_scale_2".to_string(),
                dtype: "F32".to_string(),
                shape: vec![],
                data: ws2_mo,
            },
            OutputTensor {
                name: "model.layers.0.experts.bf16_proj".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![2, 32, 128],
                data: make_bf16(2 * 32 * 128),
            },
            OutputTensor {
                name: "model.layers.0.experts.f16_proj".to_string(),
                dtype: "F16".to_string(),
                shape: vec![2, 32, 128],
                data: make_fp16(2 * 32 * 128),
            },
            OutputTensor {
                name: "vision_tower.embeddings.pos_embed".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![1, 32, 128],
                data: make_bf16(32 * 128),
            },
        ];

        let orig_path = dir.join("orig.safetensors");
        let quant_path = dir.join("quant.safetensors");
        std::fs::write(
            &orig_path,
            encode_aligned_safetensors_bytes(&BTreeMap::new(), &tensors).unwrap(),
        )
        .unwrap();

        let summary = quantize_nvfp4_safetensors_file(&orig_path, &quant_path).unwrap();
        let orig = LoadedSafetensors::open(&orig_path).unwrap();
        let quant = LoadedSafetensors::open(&quant_path).unwrap();
        let report = verify_loaded_pair(&orig, &quant).unwrap();
        assert!(
            report.outcome_lossless_match,
            "verify mismatches: {:?}",
            report.mismatches
        );
        assert_eq!(summary.fused_moe_slabs, 2);
        assert_eq!(summary.encoded_count, 4);
        assert_eq!(summary.passthrough_count, 1);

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
        assert_eq!(
            descs["model.layers.0.experts.bf16_proj"].format_id,
            FormatId::Bf16SubtractiveSevenOctave.as_u32()
        );
        assert_eq!(
            descs["model.layers.0.experts.f16_proj"].format_id,
            FormatId::Fp16SubtractiveFourOctave.as_u32()
        );
        assert_eq!(
            descs["vision_tower.embeddings.pos_embed"].format_id,
            FormatId::Passthrough.as_u32()
        );

        let _ = std::fs::remove_dir_all(&dir);
    }
}
