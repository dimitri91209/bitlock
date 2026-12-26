// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! In-memory `LoadedSafetensors` shard verifier (`verify_lossless::loaded_shard_verify`) handling
//! all BitLock `v0.6.0` tensor formats (`NVFP4`, `GPTQ INT4`, `FP8`, `INT8`, `BF16`, `FP16`, `FP32`),
//! tied heads, 3D MoE slabs, lowered convolutions, and passthrough tensors.
//!
//! Used by: `verify_lossless::verify_loaded_pair`, `verify_lossless::indexed_shard_verify`.
//! Calls: `verify_lossless::shared_helpers`, `verify_lossless::bf16_decoder`,
//! `nvfp4_e2m1_delta4_scales`, `gptq_int4_split_three_bit_core`, `fp8_seven_octave`,
//! `int8_split_draft`, `conv_lowering`.

use super::bf16_decoder::decode_described_bf16;
use super::shared_helpers::{
    check_shard_256_byte_alignment, is_companion_tensor_key, parse_tensor_descriptor_map,
    verify_inverse_permuted_u16_bytes,
};
use crate::next_gen_codec::binary_format::{
    le_bytes_to_u32_vec, u16_slice_to_le_bytes, FormatId, SourceLayout, TensorDescriptor,
    TensorDescriptorMap,
};
use crate::next_gen_codec::conv_lowering::verify_conv_shape_product;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, SafetensorMeta};
use std::collections::BTreeSet;

/// Verify every described encoded tensor and every passthrough tensor inside an in-memory
/// `LoadedSafetensors` quantized shard against original metadata and byte accessors.
///
/// Used by: `verify_lossless::verify_loaded_pair`,
/// `indexed_shard_verify::verify_one_quant_shard_indexed`.
/// Calls: `check_shard_256_byte_alignment`, `parse_tensor_descriptor_map`,
/// `verify_tied_head_descriptor`, `verify_fp8_seven_octave_descriptor`,
/// `verify_int8_split_draft_descriptor`, `verify_decoded_bf16_layout`,
/// `verify_loaded_passthrough_tensors`.
#[allow(clippy::too_many_arguments)]
pub(super) fn verify_one_quant_shard<'a, FMeta, FBytes>(
    quant: &LoadedSafetensors,
    get_orig_meta: &FMeta,
    get_orig_bytes: &FBytes,
    verified_orig_keys: &mut BTreeSet<String>,
    encoded_tensors: &mut usize,
    passthrough_tensors: &mut usize,
    aligned_256_ok: &mut bool,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FMeta: Fn(&str) -> Result<&'a SafetensorMeta, String>,
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    check_shard_256_byte_alignment(
        None,
        quant.payload_offset,
        &quant.tensors,
        aligned_256_ok,
        mismatches,
    );

    let desc_map = parse_tensor_descriptor_map(&quant.metadata)?;

    for (base_name, desc) in &desc_map {
        if desc.format_id == FormatId::Passthrough.as_u32() {
            continue;
        }
        if desc.format_id == FormatId::Nvfp4E2M1Delta4Scales.as_u32() {
            let b1_key = format!("{base_name}.weight_buf1_u32");
            let b2_key = format!("{base_name}.weight_buf2_u32");
            let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b1_key)?)?;
            let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
            crate::next_gen_codec::nvfp4_e2m1_delta4_scales::verify_nvfp4_descriptor_entry(
                base_name,
                desc,
                &b1_u32,
                &b2_u32,
                get_orig_bytes,
                verified_orig_keys,
                mismatches,
            )?;
            *encoded_tensors += 1;
            continue;
        }
        if desc.format_id == FormatId::GptqInt4SplitThreeBitCore.as_u32() {
            let has_orig = |key: &str| get_orig_meta(key).is_ok();
            crate::next_gen_codec::gptq_int4_split_three_bit_core::verify_gptq_int4_descriptor_lossless(
                &has_orig,
                get_orig_bytes,
                quant,
                base_name,
                desc,
                verified_orig_keys,
                mismatches,
            )?;
            *encoded_tensors += 1;
            continue;
        }
        if let Some(ref tied_target) = desc.tied_target_ref {
            verify_tied_head_descriptor(
                quant,
                &desc_map,
                base_name,
                desc,
                tied_target,
                get_orig_meta,
                get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }
        if desc.format_id == FormatId::Fp8E4M3SevenOctaveSplitDraft.as_u32() {
            verify_fp8_seven_octave_descriptor(
                quant,
                base_name,
                desc,
                get_orig_meta,
                get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }
        if desc.format_id == FormatId::Int8Centered7BitSwarTile.as_u32() {
            verify_int8_split_draft_descriptor(
                quant,
                base_name,
                desc,
                get_orig_meta,
                get_orig_bytes,
                verified_orig_keys,
                encoded_tensors,
                mismatches,
            )?;
            continue;
        }

        let decoded_u16 = decode_described_bf16(quant, base_name, desc, mismatches)?;
        verify_decoded_bf16_layout(
            base_name,
            desc,
            &decoded_u16,
            get_orig_meta,
            get_orig_bytes,
            verified_orig_keys,
            encoded_tensors,
            mismatches,
        )?;
    }

    verify_loaded_passthrough_tensors(
        quant,
        &desc_map,
        get_orig_meta,
        get_orig_bytes,
        verified_orig_keys,
        passthrough_tensors,
        mismatches,
    )
}

/// Verify a tied head descriptor (`SourceLayout::TiedBothPresent`) against its target embedding.
///
/// Used by: `verify_one_quant_shard`.
/// Calls: `decode_described_bf16`, `u16_slice_to_le_bytes`.
#[allow(clippy::too_many_arguments)]
fn verify_tied_head_descriptor<'a, FMeta, FBytes>(
    quant: &LoadedSafetensors,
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
        let decoded_u16 = decode_described_bf16(quant, tied_target, target_desc, mismatches)?;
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

/// Verify an `FP8 E4M3` seven-octave split-draft tensor (dense, native 3D MoE, or fused
/// split-2D experts) including embedded per-expert BF16 scales.
///
/// Used by: `verify_one_quant_shard`.
/// Calls: `fp8_seven_octave::decode_fp8_seven_octave_tensor`,
/// `fp8_seven_octave::decode_fp8_expert_scales_bf16`.
#[allow(clippy::too_many_arguments)]
fn verify_fp8_seven_octave_descriptor<'a, FMeta, FBytes>(
    quant: &LoadedSafetensors,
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
    let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b1_key)?)?;
    let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
    let (rec_bytes, m_rows, k_cols, _scale) =
        crate::next_gen_codec::fp8_seven_octave::decode_fp8_seven_octave_tensor(&b1_u32, &b2_u32)?;

    if desc.source_layout == SourceLayout::Split2dExperts {
        let template = desc.source_name_template.as_deref().ok_or_else(|| {
            format!("Fp8SevenOctave Split2dExperts '{base_name}' missing source_name_template")
        })?;
        if desc.orig_shape.len() != 3 {
            return Err(format!(
                "Fp8SevenOctave Split2dExperts '{base_name}' orig_shape {:?} must have rank 3",
                desc.orig_shape
            ));
        }
        let (e_cnt, m_exp, k_exp) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
        if m_rows != m_exp || k_cols != k_exp {
            mismatches.push(format!(
                "Fp8SevenOctave '{base_name}' 3D tile shape mismatch: ({m_rows}, {k_cols}) vs ({m_exp}, {k_exp})"
            ));
        }
        let dec_scales =
            crate::next_gen_codec::fp8_seven_octave::decode_fp8_expert_scales_bf16(&b1_u32)?;
        let elems_per_exp = m_exp * k_exp;
        for expert_idx in 0..e_cnt {
            let orig_key = template.replace("{e}", &expert_idx.to_string());
            let slice = &rec_bytes[expert_idx * elems_per_exp..(expert_idx + 1) * elems_per_exp];
            match (get_orig_meta(&orig_key), get_orig_bytes(&orig_key)) {
                (Ok(orig_meta), Ok(orig_bytes)) => {
                    if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != vec![m_exp, k_exp] {
                        mismatches.push(format!(
                            "Fp8SevenOctave expert '{orig_key}' schema mismatch: ({}, {:?}) vs ({}, [{m_exp}, {k_exp}])",
                            orig_meta.dtype, orig_meta.shape, desc.orig_dtype
                        ));
                    }
                    if slice != orig_bytes {
                        mismatches.push(format!("Fp8SevenOctave expert '{orig_key}' bit mismatch"));
                    }
                    let scale_key = orig_key
                        .strip_suffix(".weight")
                        .map(|prefix| format!("{prefix}.weight_scale"));
                    if let Some(sk) = scale_key {
                        if let Ok(sb) = get_orig_bytes(&sk) {
                            if sb.len() >= 2 {
                                let orig_sc = u16::from_le_bytes([sb[0], sb[1]]);
                                if dec_scales.get(expert_idx).copied() != Some(orig_sc) {
                                    mismatches.push(format!(
                                        "Fp8SevenOctave expert '{orig_key}' weight_scale mismatch: {:?} vs 0x{orig_sc:04X}",
                                        dec_scales.get(expert_idx)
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
        return Ok(());
    }

    match (get_orig_meta(base_name), get_orig_bytes(base_name)) {
        (Ok(orig_meta), Ok(orig_bytes)) => {
            if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != desc.orig_shape {
                mismatches.push(format!(
                    "Fp8SevenOctave '{}' schema mismatch: orig ({}, {:?}) vs desc ({}, {:?})",
                    base_name, orig_meta.dtype, orig_meta.shape, desc.orig_dtype, desc.orig_shape
                ));
            }
            if rec_bytes != orig_bytes {
                mismatches.push(format!("Fp8SevenOctave '{}' bit mismatch", base_name));
            }
            if desc.source_layout == SourceLayout::Native3dExperts && desc.orig_shape.len() == 3 {
                let e_cnt = desc.orig_shape[0];
                let dec_scales =
                    crate::next_gen_codec::fp8_seven_octave::decode_fp8_expert_scales_bf16(&b1_u32)?;
                let prefix = base_name.strip_suffix(".weight").unwrap_or(base_name);
                let scale_key = format!("{prefix}.weight_scale");
                if let Ok(sb) = get_orig_bytes(&scale_key) {
                    let is_scalar = sb.len() == 2;
                    for expert_idx in 0..e_cnt {
                        let off = if is_scalar { 0 } else { expert_idx * 2 };
                        if off + 2 <= sb.len() {
                            let orig_sc = u16::from_le_bytes([sb[off], sb[off + 1]]);
                            if dec_scales.get(expert_idx).copied() != Some(orig_sc) {
                                mismatches.push(format!(
                                    "Fp8SevenOctave Native3dExperts '{base_name}' expert {expert_idx} weight_scale mismatch: {:?} vs 0x{orig_sc:04X}",
                                    dec_scales.get(expert_idx)
                                ));
                            }
                        }
                    }
                }
            }
            if !verified_orig_keys.insert(base_name.to_string()) {
                mismatches.push(format!("Duplicate Fp8SevenOctave key '{}'", base_name));
            }
            *encoded_tensors += 1;
        }
        _ => {
            mismatches.push(format!("Missing original FP8 tensor '{}'", base_name));
        }
    }
    Ok(())
}

/// Verify an `INT8` centered 7-bit SWAR split-draft tensor (dense or fused split-2D experts,
/// including coalesced `.weight_scale` sidecars).
///
/// Used by: `verify_one_quant_shard`.
/// Calls: `int8_split_draft::decode_int8_split_draft_tensor`.
#[allow(clippy::too_many_arguments)]
fn verify_int8_split_draft_descriptor<'a, FMeta, FBytes>(
    quant: &LoadedSafetensors,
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
    let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b1_key)?)?;
    let b2_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
    let decoded_i8 =
        crate::next_gen_codec::int8_split_draft::decode_int8_split_draft_tensor(&b1_u32, &b2_u32)?;
    let rec_bytes: Vec<u8> = decoded_i8.iter().map(|&val| val as u8).collect();

    if desc.source_layout == SourceLayout::Split2dExperts {
        let template = desc.source_name_template.as_deref().ok_or_else(|| {
            format!("Int8SplitDraft Split2dExperts '{base_name}' missing source_name_template")
        })?;
        if desc.orig_shape.len() != 3 {
            return Err(format!(
                "Int8SplitDraft Split2dExperts '{base_name}' orig_shape {:?} must have rank 3",
                desc.orig_shape
            ));
        }
        let (e_cnt, m_exp, k_exp) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
        let elems_per_exp = m_exp * k_exp;
        let fused_scale_key = format!("{base_name}.weight_scale");
        let fused_scale_bytes = quant.tensor_bytes(&fused_scale_key).ok();
        for expert_idx in 0..e_cnt {
            let orig_key = template.replace("{e}", &expert_idx.to_string());
            let slice = &rec_bytes[expert_idx * elems_per_exp..(expert_idx + 1) * elems_per_exp];
            match (get_orig_meta(&orig_key), get_orig_bytes(&orig_key)) {
                (Ok(orig_meta), Ok(orig_bytes)) => {
                    if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != vec![m_exp, k_exp] {
                        mismatches.push(format!(
                            "Int8SplitDraft expert '{orig_key}' schema mismatch: ({}, {:?}) vs ({}, [{m_exp}, {k_exp}])",
                            orig_meta.dtype, orig_meta.shape, desc.orig_dtype
                        ));
                    }
                    if slice != orig_bytes {
                        mismatches.push(format!("Int8SplitDraft expert '{orig_key}' bit mismatch"));
                    }
                    if !verified_orig_keys.insert(orig_key.clone()) {
                        mismatches.push(format!("Duplicate Int8SplitDraft expert '{orig_key}'"));
                    }
                }
                (Err(err), _) | (_, Err(err)) => mismatches.push(err),
            }
            if let Some(prefix) = orig_key.strip_suffix(".weight") {
                let scale_key = format!("{prefix}.weight_scale");
                if let (Some(fused), Ok(orig_sc)) = (fused_scale_bytes, get_orig_bytes(&scale_key)) {
                    let row_bytes = m_exp * 2;
                    let start = expert_idx * row_bytes;
                    if start + row_bytes > fused.len()
                        || &fused[start..start + row_bytes] != orig_sc
                    {
                        mismatches.push(format!(
                            "Int8SplitDraft fused weight_scale mismatch for '{scale_key}'"
                        ));
                    } else {
                        verified_orig_keys.insert(scale_key);
                    }
                }
            }
        }
        *encoded_tensors += 1;
        return Ok(());
    }

    match (get_orig_meta(base_name), get_orig_bytes(base_name)) {
        (Ok(orig_meta), Ok(orig_bytes)) => {
            if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != desc.orig_shape {
                mismatches.push(format!(
                    "Int8SplitDraft '{}' schema mismatch: orig ({}, {:?}) vs desc ({}, {:?})",
                    base_name, orig_meta.dtype, orig_meta.shape, desc.orig_dtype, desc.orig_shape
                ));
            }
            if rec_bytes != orig_bytes {
                mismatches.push(format!("Int8SplitDraft '{}' bit mismatch", base_name));
            }
            if !verified_orig_keys.insert(base_name.to_string()) {
                mismatches.push(format!("Duplicate Int8SplitDraft key '{}'", base_name));
            }
            *encoded_tensors += 1;
        }
        (Err(err), _) | (_, Err(err)) => mismatches.push(err),
    }
    Ok(())
}

/// Compare already-decoded `BF16` / `FP16` / `FP32` `u16` words against original tensor metadata
/// and raw bytes across `Split2dExperts`, lowered `Conv1d`/`Conv2d`/`Conv3d`, and standard layouts.
///
/// Used by: `verify_one_quant_shard`.
/// Calls: `u16_slice_to_le_bytes`, `verify_conv_shape_product`.
#[allow(clippy::too_many_arguments)]
fn verify_decoded_bf16_layout<'a, FMeta, FBytes>(
    base_name: &str,
    desc: &TensorDescriptor,
    decoded_u16: &[u16],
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
    match desc.source_layout {
        SourceLayout::Split2dExperts => {
            let template = desc.source_name_template.as_deref().ok_or_else(|| {
                format!(
                    "Split2dExperts '{}' missing source_name_template",
                    base_name
                )
            })?;
            if desc.orig_shape.len() != 3 {
                return Err(format!(
                    "Split2dExperts '{}' orig_shape {:?} must have rank 3",
                    base_name, desc.orig_shape
                ));
            }
            let (e_cnt, rows, cols) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
            for expert_idx in 0..e_cnt {
                let orig_key = template.replace("{e}", &expert_idx.to_string());
                let slice =
                    &decoded_u16[expert_idx * rows * cols..(expert_idx + 1) * rows * cols];
                let rec_bytes = u16_slice_to_le_bytes(slice);
                match (get_orig_meta(&orig_key), get_orig_bytes(&orig_key)) {
                    (Ok(orig_meta), Ok(orig_bytes)) => {
                        if orig_meta.dtype != desc.orig_dtype
                            || orig_meta.shape != vec![rows, cols]
                        {
                            mismatches.push(format!(
                                "3D MoE expert '{}' schema mismatch: orig ({}, {:?}) vs expected ({}, [{}, {}])",
                                orig_key, orig_meta.dtype, orig_meta.shape, desc.orig_dtype, rows, cols
                            ));
                        }
                        if rec_bytes != orig_bytes {
                            mismatches.push(format!(
                                "3D MoE expert '{}' (from '{}') bit mismatch",
                                orig_key, base_name
                            ));
                        }
                        if !verified_orig_keys.insert(orig_key.clone()) {
                            mismatches.push(format!("Duplicate MoE expert key '{}'", orig_key));
                        }
                        *encoded_tensors += 1;
                    }
                    (Err(err), _) | (_, Err(err)) => mismatches.push(err),
                }
            }
        }
        SourceLayout::Conv1dLowered
        | SourceLayout::Conv2dLowered
        | SourceLayout::Conv3dLowered => {
            let orig_meta = get_orig_meta(base_name)?;
            if desc.orig_dtype != orig_meta.dtype || desc.orig_shape != orig_meta.shape {
                mismatches.push(format!(
                    "Conv tensor '{}' schema mismatch: desc ({}, {:?}) vs orig ({}, {:?})",
                    base_name, desc.orig_dtype, desc.orig_shape, orig_meta.dtype, orig_meta.shape
                ));
            }
            let rows = desc.orig_shape[0];
            let cols: usize = desc.orig_shape[1..].iter().product();
            verify_conv_shape_product(&desc.orig_shape, rows, cols)?;
            let rec_bytes = u16_slice_to_le_bytes(decoded_u16);
            let orig_bytes = get_orig_bytes(base_name)?;
            if rec_bytes != orig_bytes {
                mismatches.push(format!("Conv lowered tensor '{}' bit mismatch", base_name));
            }
            if !verified_orig_keys.insert(base_name.to_string()) {
                mismatches.push(format!("Duplicate encoded key '{}'", base_name));
            }
            *encoded_tensors += 1;
        }
        _ => {
            let orig_meta = get_orig_meta(base_name)?;
            if desc.orig_dtype != orig_meta.dtype || desc.orig_shape != orig_meta.shape {
                mismatches.push(format!(
                    "Encoded tensor '{}' schema mismatch: desc ({}, {:?}) vs orig ({}, {:?})",
                    base_name, desc.orig_dtype, desc.orig_shape, orig_meta.dtype, orig_meta.shape
                ));
            }
            let rec_bytes = u16_slice_to_le_bytes(decoded_u16);
            let orig_bytes = get_orig_bytes(base_name)?;
            if rec_bytes != orig_bytes {
                mismatches.push(format!("Encoded tensor '{}' bit mismatch", base_name));
            }
            if !verified_orig_keys.insert(base_name.to_string()) {
                mismatches.push(format!("Duplicate encoded key '{}'", base_name));
            }
            *encoded_tensors += 1;
        }
    }
    Ok(())
}

/// Verify all passthrough (unwrapped) tensors present inside an in-memory `LoadedSafetensors`
/// shard, handling optional `.verify_inv_perm_u16` co-permuted biases.
///
/// Used by: `verify_one_quant_shard`.
/// Calls: `is_companion_tensor_key`, `verify_inverse_permuted_u16_bytes`.
#[allow(clippy::too_many_arguments)]
fn verify_loaded_passthrough_tensors<'a, FMeta, FBytes>(
    quant: &LoadedSafetensors,
    desc_map: &TensorDescriptorMap,
    get_orig_meta: &FMeta,
    get_orig_bytes: &FBytes,
    verified_orig_keys: &mut BTreeSet<String>,
    passthrough_tensors: &mut usize,
    mismatches: &mut Vec<String>,
) -> Result<(), String>
where
    FMeta: Fn(&str) -> Result<&'a SafetensorMeta, String>,
    FBytes: Fn(&str) -> Result<Vec<u8>, String>,
{
    for (q_name, q_meta) in &quant.tensors {
        if is_companion_tensor_key(q_name, Some(desc_map)) {
            continue;
        }
        let Ok(orig_meta) = get_orig_meta(q_name) else {
            mismatches.push(format!(
                "Unexpected non-companion tensor '{}' in quantized shard",
                q_name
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
        let orig_bytes = get_orig_bytes(q_name)?;
        let q_bytes = quant.tensor_bytes(q_name)?;
        if q_meta.dtype != orig_meta.dtype || q_meta.shape != orig_meta.shape {
            mismatches.push(format!(
                "Passthrough tensor '{}' meta mismatch: orig ({}, {:?}) vs quant ({}, {:?})",
                q_name, orig_meta.dtype, orig_meta.shape, q_meta.dtype, q_meta.shape
            ));
        } else {
            let inv_perm_key = format!("{q_name}.verify_inv_perm_u16");
            if let Ok(inv_bytes) = quant.tensor_bytes(&inv_perm_key) {
                verify_inverse_permuted_u16_bytes(
                    q_name,
                    inv_bytes,
                    q_bytes,
                    &orig_bytes,
                    mismatches,
                )?;
            } else if q_bytes != orig_bytes {
                mismatches.push(format!("Passthrough tensor '{}' byte mismatch", q_name));
            }
        }
        verified_orig_keys.insert(q_name.clone());
        *passthrough_tensors += 1;
    }
    Ok(())
}
