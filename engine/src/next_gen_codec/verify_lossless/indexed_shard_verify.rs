// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Header-only streaming shard verifier (`verify_lossless::indexed_shard_verify`) for bounded-RAM
//! multi-shard directory verification (`0` `mmap`, `<= 512 MiB` peak RAM on `125 GiB` checkpoints).
//!
//! Uses a worker-local read-only `File` cache to avoid opening/closing shard files hundreds of
//! thousands of times across split-expert checkpoints, streams `Passthrough` tensors in `64 KiB`
//! chunks, and isolates each encoded tensor family into a tiny in-memory `LoadedSafetensors` view
//! delegated to `loaded_shard_verify::verify_one_quant_shard`.
//!
//! Used by: `verify_lossless::verify_quantized_dir`.
//! Calls: `verify_lossless::shared_helpers`, `verify_lossless::bf16_decoder`,
//! `verify_lossless::loaded_shard_verify`, `nvfp4_e2m1_delta4_scales`, `fp8_seven_octave`.

use super::bf16_decoder::decode_described_bf16;
use super::loaded_shard_verify::verify_one_quant_shard;
use super::shared_helpers::{
    check_shard_256_byte_alignment, import_tensor_family_into_mini, is_companion_tensor_key,
    parse_tensor_descriptor_map, verify_inverse_permuted_u16_bytes,
};
use crate::next_gen_codec::binary_format::{
    le_bytes_to_u32_vec, u16_slice_to_le_bytes, FormatId, SourceLayout, TensorDescriptor,
    TensorDescriptorMap,
};
use crate::next_gen_codec::safetensors_io::{SafetensorMeta, SafetensorsHeaderIndex};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::File;

/// Open and reuse one read-only `File` handle per original shard inside a worker-local cache
/// (avoids `~300k` open/close syscalls when verifying `296k+` split-expert tensors; cleared per
/// shard to respect OS file-descriptor limits).
///
/// Used by: `verify_one_quant_shard_indexed`.
/// Calls: `File::open`, `SafetensorsHeaderIndex::read_tensor_bytes_with_file`.
fn read_orig_bytes_cached(
    orig_indices: &[SafetensorsHeaderIndex],
    orig_owner: &BTreeMap<String, usize>,
    file_cache: &RefCell<BTreeMap<usize, File>>,
    name: &str,
) -> Result<Vec<u8>, String> {
    let &owner = orig_owner
        .get(name)
        .ok_or_else(|| format!("Original tensor '{}' not found", name))?;
    let mut cache = file_cache.borrow_mut();
    let file = match cache.entry(owner) {
        std::collections::btree_map::Entry::Occupied(entry) => entry.into_mut(),
        std::collections::btree_map::Entry::Vacant(vacant) => {
            let path = &orig_indices[owner].path;
            let opened = File::open(path)
                .map_err(|err| format!("Failed to open {}: {}", path.display(), err))?;
            vacant.insert(opened)
        }
    };
    orig_indices[owner].read_tensor_bytes_with_file(file, name)
}

/// Lightweight header-only shard verifier (`0` `mmap`, `<= 512 MiB` peak RAM on `125 GiB`
/// checkpoints; streams `Passthrough` tensors in `64 KiB` chunks and verifies coalesced
/// `.input_scale` and `.weight_scale_inv` sidecars bit-for-bit).
///
/// Used by: `verify_lossless::verify_quantized_dir`.
/// Calls: `check_shard_256_byte_alignment`, `parse_tensor_descriptor_map`,
/// `verify_indexed_nvfp4_entry`, `verify_indexed_fp8_split_experts_entry`,
/// `verify_indexed_tied_head_entry`, `import_tensor_family_into_mini`,
/// `loaded_shard_verify::verify_one_quant_shard`, `verify_indexed_passthrough_tensors`.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_one_quant_shard_indexed(
    quant: &SafetensorsHeaderIndex,
    orig_indices: &[SafetensorsHeaderIndex],
    orig_owner: &BTreeMap<String, usize>,
    verified_orig_keys: &mut BTreeSet<String>,
    encoded_tensors: &mut usize,
    passthrough_tensors: &mut usize,
    aligned_256_ok: &mut bool,
    mismatches: &mut Vec<String>,
) -> Result<(), String> {
    let shard_label = quant.path.display().to_string();
    check_shard_256_byte_alignment(
        Some(&shard_label),
        quant.payload_offset,
        &quant.tensors,
        aligned_256_ok,
        mismatches,
    );

    let desc_map = parse_tensor_descriptor_map(&quant.metadata)?;

    let orig_file_cache: RefCell<BTreeMap<usize, File>> = RefCell::new(BTreeMap::new());
    let get_orig_meta = |name: &str| -> Result<&SafetensorMeta, String> {
        let &owner = orig_owner
            .get(name)
            .ok_or_else(|| format!("Original tensor '{}' not found", name))?;
        Ok(&orig_indices[owner].tensors[name])
    };
    let get_orig_bytes = |name: &str| -> Result<Vec<u8>, String> {
        read_orig_bytes_cached(orig_indices, orig_owner, &orig_file_cache, name)
    };

    for (base_name, desc) in &desc_map {
        if desc.format_id == FormatId::Passthrough.as_u32() {
            continue;
        }
        if desc.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32() {
            verify_indexed_nvfp4_entry(
                quant,
                base_name,
                desc,
                &get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }
        if desc.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32()
            && desc.source_layout == SourceLayout::Split2dExperts
        {
            verify_indexed_fp8_split_experts_entry(
                quant,
                base_name,
                desc,
                &get_orig_meta,
                &get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }
        if let Some(ref tied_target) = desc.tied_target_ref {
            verify_indexed_tied_head_entry(
                quant,
                &desc_map,
                base_name,
                desc,
                tied_target,
                &get_orig_meta,
                &get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }

        // For all other encoded tensors (BF16/FP16/FP32/FP8 dense/GPTQ/INT8), load ONLY this
        // tensor's companion entries into a minimal `LoadedSafetensors` view and reuse the
        // canonical in-memory verifier verbatim (`0` full-shard RAM load).
        let mini = import_tensor_family_into_mini(quant, base_name, desc, true)?;
        verify_one_quant_shard(
            &mini,
            &get_orig_meta,
            &get_orig_bytes,
            verified_orig_keys,
            encoded_tensors,
            &mut 0usize,
            aligned_256_ok,
            mismatches,
        )?;
    }

    verify_indexed_passthrough_tensors(
        quant,
        &desc_map,
        orig_indices,
        orig_owner,
        verified_orig_keys,
        passthrough_tensors,
        mismatches,
    )
}

/// Verify one streaming `NVFP4` descriptor entry plus its optional coalesced per-expert
/// `.input_scale` sidecar.
///
/// Used by: `verify_one_quant_shard_indexed`.
/// Calls: `nvfp4_e2m1_delta4_scales::verify_nvfp4_descriptor_entry`.
#[allow(clippy::too_many_arguments)]
fn verify_indexed_nvfp4_entry<FBytes>(
    quant: &SafetensorsHeaderIndex,
    base_name: &str,
    desc: &TensorDescriptor,
    get_orig_bytes: &FBytes,
    verified_orig_keys: &mut BTreeSet<String>,
    encoded_tensors: &mut usize,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    let b1_key = format!("{base_name}.weight_buf1_u32");
    let b2_key = format!("{base_name}.weight_buf2_u32");
    let b1_u32 = le_bytes_to_u32_vec(&quant.read_tensor_bytes(&b1_key)?)?;
    let b2_u32 = le_bytes_to_u32_vec(&quant.read_tensor_bytes(&b2_key)?)?;
    crate::next_gen_codec::nvfp4_e2m1_delta4_scales::verify_nvfp4_descriptor_entry(
        base_name,
        desc,
        &b1_u32,
        &b2_u32,
        get_orig_bytes,
        verified_orig_keys,
        mismatches,
    )?;

    let is_key = format!("{base_name}.input_scale");
    if desc.source_layout == SourceLayout::Split2dExperts && quant.tensors.contains_key(&is_key) {
        let is_bytes = quant.read_tensor_bytes(&is_key)?;
        let e_cnt = desc.orig_shape.first().copied().unwrap_or(0);
        if is_bytes.len() != e_cnt * 4 {
            mismatches.push(format!("{is_key}: len {} != {} * 4", is_bytes.len(), e_cnt));
        } else if let Some(tpl) = desc.source_name_template.as_deref() {
            let wp_tpl = tpl.split('|').next().unwrap_or("");
            let is_tpl = if wp_tpl.ends_with(".weight_packed") {
                wp_tpl.replace(".weight_packed", ".input_scale")
            } else {
                wp_tpl.replace(".weight", ".input_scale")
            };
            for expert_idx in 0..e_cnt {
                let orig_is_key = is_tpl.replace("{e}", &expert_idx.to_string());
                let orig_is = get_orig_bytes(&orig_is_key)?;
                if orig_is != is_bytes[expert_idx * 4..(expert_idx + 1) * 4] {
                    mismatches.push(format!("{orig_is_key}: coalesced input_scale mismatch"));
                }
                verified_orig_keys.insert(orig_is_key);
            }
        }
    }
    *encoded_tensors += 1;
    Ok(())
}

/// Verify one streaming `FP8 E4M3` fused `Split2dExperts` descriptor entry including coalesced
/// `.weight_scale_inv` or embedded per-expert `.weight_scale` sidecars.
///
/// Used by: `verify_one_quant_shard_indexed`.
/// Calls: `fp8_seven_octave::decode_fp8_seven_octave_tensor`,
/// `fp8_seven_octave::decode_fp8_expert_scales_bf16`.
#[allow(clippy::too_many_arguments)]
fn verify_indexed_fp8_split_experts_entry<'a, FMeta, FBytes>(
    quant: &SafetensorsHeaderIndex,
    base_name: &str,
    desc: &TensorDescriptor,
    get_orig_meta: &FMeta,
    get_orig_bytes: &FBytes,
    verified_orig_keys: &mut BTreeSet<String>,
    encoded_tensors: &mut usize,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FMeta: Fn(&str) -> Result<&'a SafetensorMeta, String>,
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    let b1_key = format!("{base_name}.weight_buf1_u32");
    let b2_key = format!("{base_name}.weight_buf2_u32");
    let b1_u32 = le_bytes_to_u32_vec(&quant.read_tensor_bytes(&b1_key)?)?;
    let b2_u32 = le_bytes_to_u32_vec(&quant.read_tensor_bytes(&b2_key)?)?;
    let (rec_bytes, m_rows, k_cols, _scale) =
        crate::next_gen_codec::fp8_seven_octave::decode_fp8_seven_octave_tensor(&b1_u32, &b2_u32)?;

    let template = desc.source_name_template.as_deref().ok_or_else(|| {
        format!("Fp8SevenOctave Split2dExperts '{base_name}' missing source_name_template")
    })?;
    let (e_cnt, m_exp, k_exp) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
    if m_rows != m_exp || k_cols != k_exp {
        mismatches.push(format!(
            "Fp8SevenOctave '{base_name}' 3D shape mismatch: ({m_rows}, {k_cols}) vs ({m_exp}, {k_exp})"
        ));
    }
    let inv_key = format!("{base_name}.weight_scale_inv");
    let inv_bytes_opt = if quant.tensors.contains_key(&inv_key) {
        Some(quant.read_tensor_bytes(&inv_key)?)
    } else {
        None
    };
    let inv_stride = inv_bytes_opt
        .as_ref()
        .map(|bytes| bytes.len() / e_cnt.max(1))
        .unwrap_or(0);
    let dec_scales = if inv_bytes_opt.is_none() {
        crate::next_gen_codec::fp8_seven_octave::decode_fp8_expert_scales_bf16(&b1_u32)?
    } else {
        Vec::new()
    };
    let elems_per_exp = m_exp * k_exp;
    for expert_idx in 0..e_cnt {
        let orig_key = template.replace("{e}", &expert_idx.to_string());
        let slice = &rec_bytes[expert_idx * elems_per_exp..(expert_idx + 1) * elems_per_exp];
        match (get_orig_meta(&orig_key), get_orig_bytes(&orig_key)) {
            (Ok(orig_meta), Ok(orig_bytes)) => {
                if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != vec![m_exp, k_exp] {
                    mismatches.push(format!(
                        "Fp8SevenOctave expert '{orig_key}' schema mismatch"
                    ));
                }
                if slice != orig_bytes {
                    mismatches.push(format!("Fp8SevenOctave expert '{orig_key}' bit mismatch"));
                }
                if let Some(ref inv_bytes) = inv_bytes_opt {
                    let ik = orig_key
                        .strip_suffix(".weight")
                        .map(|prefix| format!("{prefix}.weight_scale_inv"))
                        .unwrap_or_default();
                    let orig_inv = get_orig_bytes(&ik)?;
                    let expected = &inv_bytes[expert_idx * inv_stride..(expert_idx + 1) * inv_stride];
                    if orig_inv != expected {
                        mismatches.push(format!("{ik}: fused BF16 weight_scale_inv mismatch"));
                    }
                    verified_orig_keys.insert(ik);
                } else if let Some(sk) = orig_key
                    .strip_suffix(".weight")
                    .map(|prefix| format!("{prefix}.weight_scale"))
                {
                    if let Ok(sb) = get_orig_bytes(&sk) {
                        if sb.len() >= 2 {
                            let orig_sc = u16::from_le_bytes([sb[0], sb[1]]);
                            if dec_scales.get(expert_idx).copied() != Some(orig_sc) {
                                mismatches.push(format!(
                                    "Fp8SevenOctave expert '{orig_key}' weight_scale mismatch"
                                ));
                            }
                        }
                    }
                }
                if !verified_orig_keys.insert(orig_key.clone()) {
                    mismatches.push(format!("Duplicate Fp8SevenOctave expert '{orig_key}'"));
                }
            }
            _ => mismatches.push(format!("Missing original FP8 expert '{orig_key}'")),
        }
    }
    *encoded_tensors += 1;
    Ok(())
}

/// Verify a streaming tied head (`lm_head.weight` -> `model.embed_tokens.weight`) by decoding
/// `tied_target` in an isolated minimal view and recording ONLY `base_name` so `tied_target` is
/// not double-counted when its own descriptor is verified.
///
/// Used by: `verify_one_quant_shard_indexed`.
/// Calls: `import_tensor_family_into_mini`, `decode_described_bf16`, `u16_slice_to_le_bytes`.
#[allow(clippy::too_many_arguments)]
fn verify_indexed_tied_head_entry<'a, FMeta, FBytes>(
    quant: &SafetensorsHeaderIndex,
    desc_map: &TensorDescriptorMap,
    base_name: &str,
    desc: &TensorDescriptor,
    tied_target: &str,
    get_orig_meta: &FMeta,
    get_orig_bytes: &FBytes,
    verified_orig_keys: &mut BTreeSet<String>,
    encoded_tensors: &mut usize,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FMeta: Fn(&str) -> Result<&'a SafetensorMeta, String>,
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    if desc.source_layout != SourceLayout::TiedBothPresent {
        return Ok(());
    }
    if let Ok(orig_meta) = get_orig_meta(base_name) {
        if desc.orig_dtype != orig_meta.dtype || desc.orig_shape != orig_meta.shape {
            mismatches.push(format!(
                "Tied tensor '{}' schema mismatch: desc ({}, {:?}) vs orig ({}, {:?})",
                base_name, desc.orig_dtype, desc.orig_shape, orig_meta.dtype, orig_meta.shape
            ));
        }
        let target_desc = desc_map.get(tied_target).ok_or_else(|| {
            format!(
                "Tied tensor '{}' references missing descriptor '{}'",
                base_name, tied_target
            )
        })?;
        let mini = import_tensor_family_into_mini(quant, tied_target, target_desc, false)?;
        let decoded_u16 = decode_described_bf16(&mini, tied_target, target_desc, mismatches)?;
        let decoded_bytes = u16_slice_to_le_bytes(&decoded_u16);
        let orig_bytes = get_orig_bytes(base_name)?;
        if decoded_bytes != orig_bytes {
            mismatches.push(format!(
                "Tied tensor '{}' byte mismatch against '{}'",
                base_name, tied_target
            ));
        }
        if !verified_orig_keys.insert(base_name.to_string()) {
            mismatches.push(format!("Duplicate verification of tied key '{}'", base_name));
        }
        *encoded_tensors += 1;
    } else {
        mismatches.push(format!(
            "TiedBothPresent '{}' not found in original checkpoint",
            base_name
        ));
    }
    Ok(())
}

/// Stream-verify all `Passthrough` tensors in `64 KiB` chunks (`0` full-tensor allocation),
/// handling optional `.verify_inv_perm_u16` co-permuted biases.
///
/// Used by: `verify_one_quant_shard_indexed`.
/// Calls: `is_companion_tensor_key`, `verify_inverse_permuted_u16_bytes`,
/// `SafetensorsHeaderIndex::stream_compare_tensor_bytes`.
fn verify_indexed_passthrough_tensors(
    quant: &SafetensorsHeaderIndex,
    desc_map: &TensorDescriptorMap,
    orig_indices: &[SafetensorsHeaderIndex],
    orig_owner: &BTreeMap<String, usize>,
    verified_orig_keys: &mut BTreeSet<String>,
    passthrough_tensors: &mut usize,
    mismatches: &mut Vec<String>,
) -> Result<(), String> {
    for (q_name, q_meta) in &quant.tensors {
        if is_companion_tensor_key(q_name, Some(desc_map)) {
            continue;
        }
        let Some(&owner_idx) = orig_owner.get(q_name) else {
            mismatches.push(format!(
                "Unexpected non-companion tensor '{}' in quantized shard '{}'",
                q_name,
                quant.path.display()
            ));
            continue;
        };
        if verified_orig_keys.contains(q_name) {
            mismatches.push(format!(
                "Duplicate tensor '{}' emitted both encoded and passthrough",
                q_name
            ));
            continue;
        }
        let orig_meta = &orig_indices[owner_idx].tensors[q_name];
        if q_meta.dtype != orig_meta.dtype || q_meta.shape != orig_meta.shape {
            mismatches.push(format!(
                "Passthrough tensor '{}' meta mismatch: orig ({}, {:?}) vs quant ({}, {:?})",
                q_name, orig_meta.dtype, orig_meta.shape, q_meta.dtype, q_meta.shape
            ));
        } else {
            let inv_perm_key = format!("{q_name}.verify_inv_perm_u16");
            if quant.tensors.contains_key(&inv_perm_key) {
                let inv_bytes = quant.read_tensor_bytes(&inv_perm_key)?;
                let quant_bytes = quant.read_tensor_bytes(q_name)?;
                let orig_bytes = orig_indices[owner_idx].read_tensor_bytes(q_name)?;
                verify_inverse_permuted_u16_bytes(
                    q_name,
                    &inv_bytes,
                    &quant_bytes,
                    &orig_bytes,
                    mismatches,
                )?;
            } else if !quant.stream_compare_tensor_bytes(q_name, &orig_indices[owner_idx], q_name)?
            {
                mismatches.push(format!("Passthrough tensor '{}' byte mismatch", q_name));
            }
        }
        verified_orig_keys.insert(q_name.clone());
        *passthrough_tensors += 1;
    }
    Ok(())
}
