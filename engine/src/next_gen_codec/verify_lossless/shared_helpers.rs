// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Shared lossless verification helpers (`verify_lossless::shared_helpers`) for 256-byte shard
//! alignment checks, descriptor-map parsing, companion-key classification, inverse-permuted
//! passthrough verification, and minimal single-tensor `LoadedSafetensors` view construction.
//!
//! Defined once here and imported by both `indexed_shard_verify` and `loaded_shard_verify` to
//! guarantee identical alignment, descriptor, and companion-key rules with zero duplication.
//!
//! Used by: `verify_lossless`, `verify_lossless::indexed_shard_verify`,
//! `verify_lossless::loaded_shard_verify`, and `next_gen_codec::inspect_and_dequantize`.
//! Calls: `next_gen_codec::binary_format`, `next_gen_codec::safetensors_io`, `serde_json`.

use crate::next_gen_codec::binary_format::{
    le_bytes_to_u16_vec, u16_slice_to_le_bytes, FormatId, SourceLayout, TensorDescriptor,
    TensorDescriptorMap, SAFETENSORS_ALIGN_BYTES,
};
use crate::next_gen_codec::safetensors_io::{
    LoadedSafetensors, SafetensorMeta, SafetensorsHeaderIndex,
};
use std::collections::BTreeMap;

/// Verify strict 256-byte alignment for both the shard payload offset and every tensor's
/// `data_offsets[0]` inside a quantized `.safetensors` container.
///
/// Used by: `indexed_shard_verify::verify_one_quant_shard_indexed`,
/// `loaded_shard_verify::verify_one_quant_shard`.
/// Calls: None.
pub(super) fn check_shard_256_byte_alignment(
    shard_label: Option<&str>,
    payload_offset: usize,
    tensors: &BTreeMap<String, SafetensorMeta>,
    aligned_256_ok: &mut bool,
    mismatches: &mut Vec<String>,
) {
    if payload_offset % SAFETENSORS_ALIGN_BYTES != 0 {
        *aligned_256_ok = false;
        if let Some(label) = shard_label {
            mismatches.push(format!(
                "Quantized shard '{}' payload_offset {} is not 256-byte aligned",
                label, payload_offset
            ));
        } else {
            mismatches.push(format!(
                "Quantized payload_offset {} is not 256-byte aligned",
                payload_offset
            ));
        }
    }
    for (name, meta) in tensors {
        if meta.data_offsets[0] % SAFETENSORS_ALIGN_BYTES != 0 {
            *aligned_256_ok = false;
            mismatches.push(format!(
                "Quantized tensor '{}' data_offsets[0]={} is not 256-byte aligned",
                name, meta.data_offsets[0]
            ));
        }
    }
}

/// Extract and deserialize `__metadata__.tensor_descriptors_json` from a quantized shard header.
///
/// Used by: `indexed_shard_verify::verify_one_quant_shard_indexed`,
/// `loaded_shard_verify::verify_one_quant_shard`.
/// Calls: `serde_json::from_str`.
pub(super) fn parse_tensor_descriptor_map(
    metadata: &BTreeMap<String, String>,
) -> Result<TensorDescriptorMap, String> {
    let desc_json = metadata
        .get("tensor_descriptors_json")
        .ok_or_else(|| {
            "Quantized safetensors missing '__metadata__.tensor_descriptors_json'".to_string()
        })?;
    serde_json::from_str(desc_json)
        .map_err(|err| format!("Failed to parse tensor_descriptors_json: {}", err))
}

/// Return `true` when `name` is a BitLock sidecar/companion tensor (such as `.weight_buf1_u32`,
/// `.weight_buf2_u32`, `.column_shift_u32`, or a coalesced MoE `.input_scale`/`.weight_scale_inv`
/// sidecar) rather than an original passthrough tensor key.
///
/// Used by: `indexed_shard_verify`, `loaded_shard_verify`, `inspect_and_dequantize`.
/// Calls: `FormatId::as_u32`.
pub(crate) fn is_companion_tensor_key(name: &str, desc_map: Option<&TensorDescriptorMap>) -> bool {
    if name.ends_with(".weight_buf1_u32")
        || name.ends_with(".moe_3d_slab.weight_scale")
        || name.ends_with(".weight_buf2_u32")
        || name.ends_with(".column_shift_u32")
        || name.ends_with(".col_perm_u16")
        || name.ends_with(".verify_inv_perm_u16")
        || name.ends_with(".lm_head_fiber_perm_u32")
        || name.ends_with(".row_residual_norm_ceil_u16")
        || name.ends_with(".row_max_anchor_exp_u8")
    {
        return true;
    }
    if let Some(dm) = desc_map {
        if let Some(base) = name.strip_suffix(".input_scale") {
            if let Some(desc) = dm.get(base) {
                return desc.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32()
                    && desc.source_layout == SourceLayout::Split2dExperts;
            }
        }
        if let Some(base) = name.strip_suffix(".weight_scale_inv") {
            if let Some(desc) = dm.get(base) {
                return desc.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32()
                    && desc.source_layout == SourceLayout::Split2dExperts;
            }
        }
    }
    false
}

/// Verify a co-permuted 16-bit passthrough bias tensor against `orig_bytes` by applying its
/// `.verify_inv_perm_u16` inverse index map.
///
/// Used by: `indexed_shard_verify::verify_one_quant_shard_indexed`,
/// `loaded_shard_verify::verify_loaded_passthrough_tensors`.
/// Calls: `le_bytes_to_u16_vec`, `u16_slice_to_le_bytes`.
pub(super) fn verify_inverse_permuted_u16_bytes(
    tensor_name: &str,
    inv_perm_bytes: &[u8],
    quant_bytes: &[u8],
    orig_bytes: &[u8],
    mismatches: &mut Vec<String>,
) -> Result<(), String> {
    let inv_perm = le_bytes_to_u16_vec(inv_perm_bytes)?;
    let quant_u16 = le_bytes_to_u16_vec(quant_bytes)?;
    let restored: Vec<u16> = inv_perm.iter().map(|&idx| quant_u16[idx as usize]).collect();
    if u16_slice_to_le_bytes(&restored) != orig_bytes {
        mismatches.push(format!(
            "Co-permuted bias '{}' inverse-permutation mismatch",
            tensor_name
        ));
    }
    Ok(())
}

/// Construct an empty 256-byte-aligned in-memory `LoadedSafetensors` container.
///
/// Used by: `import_tensor_family_into_mini`.
/// Calls: `LoadedSafetensors::from_bytes`.
fn new_empty_aligned_safetensors() -> Result<LoadedSafetensors, String> {
    let mut empty_header = Vec::with_capacity(SAFETENSORS_ALIGN_BYTES);
    let pad_json_len = SAFETENSORS_ALIGN_BYTES - 8;
    empty_header.extend_from_slice(&(pad_json_len as u64).to_le_bytes());
    empty_header.extend_from_slice(b"{}");
    empty_header.resize(SAFETENSORS_ALIGN_BYTES, b' ');
    LoadedSafetensors::from_bytes(empty_header)
}

/// Load ONLY the companion tensors belonging to `base_name` (plus any shared column shift or
/// shared GPTQ column permutation referenced by `desc.shared_column_shift_ref`) from a header-only
/// `SafetensorsHeaderIndex` into a minimal `LoadedSafetensors` view (`0` full-shard RAM load).
///
/// Used by: `indexed_shard_verify::verify_one_quant_shard_indexed`.
/// Calls: `new_empty_aligned_safetensors`, `SafetensorsHeaderIndex::read_tensor_bytes`,
/// `LoadedSafetensors::import_tensor`.
pub(super) fn import_tensor_family_into_mini(
    quant: &SafetensorsHeaderIndex,
    base_name: &str,
    desc: &TensorDescriptor,
    embed_single_descriptor: bool,
) -> Result<LoadedSafetensors, String> {
    let mut mini = new_empty_aligned_safetensors()?;
    let prefix_dot = format!("{base_name}.");
    for (tensor_key, tensor_meta) in &quant.tensors {
        if tensor_key == base_name || tensor_key.starts_with(&prefix_dot) {
            let bytes = quant.read_tensor_bytes(tensor_key)?;
            mini.import_tensor(
                tensor_key.clone(),
                tensor_meta.dtype.clone(),
                tensor_meta.shape.clone(),
                &bytes,
            );
        }
    }
    if let Some(ref shared_ref) = desc.shared_column_shift_ref {
        let shift_key = format!("{shared_ref}.column_shift_u32");
        if let Some(tensor_meta) = quant.tensors.get(&shift_key) {
            let bytes = quant.read_tensor_bytes(&shift_key)?;
            mini.import_tensor(
                shift_key,
                tensor_meta.dtype.clone(),
                tensor_meta.shape.clone(),
                &bytes,
            );
        } else if let Some(tensor_meta) = quant.tensors.get(shared_ref) {
            // `GptqInt4SplitThreeBitCore` stores the full shared `.col_perm_u16` tensor name here.
            let bytes = quant.read_tensor_bytes(shared_ref)?;
            mini.import_tensor(
                shared_ref.clone(),
                tensor_meta.dtype.clone(),
                tensor_meta.shape.clone(),
                &bytes,
            );
        }
    }
    if embed_single_descriptor {
        let mut single_map = TensorDescriptorMap::new();
        single_map.insert(base_name.to_string(), desc.clone());
        mini.metadata.insert(
            "tensor_descriptors_json".to_string(),
            serde_json::to_string(&single_map)
                .map_err(|err| format!("Failed serializing single desc: {err}"))?,
        );
    }
    Ok(mini)
}
