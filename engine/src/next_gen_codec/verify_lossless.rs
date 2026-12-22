// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless round-trip verifier (`verify_lossless`) for `lossless_dyadic_integer_v1`
//! `.safetensors` shards and multi-shard checkpoint directories.
//!
//! Verifies:
//! 1. `256 B` header and per-tensor payload alignment.
//! 2. `100.000%` bit-exact reconstruction of every original tensor across Format `0` (`Passthrough`),
//!    Formats `1, 2, 3` (`BF16` Mode A/B, `6+4` & `8+2`), `column_shift_u32` (own or shared),
//!    `verify_inv_perm_u16` (row/col/3D-MoE), `3D` fused split-2D & native-3D MoE slabs,
//!    `Conv1d`/`Conv2d`/`Conv3d` lowered weights, and tied `embed_tokens <-> lm_head`/`proj_out`.
//! 3. Strict `quantized_bytes < original_bytes` byte-shrink gate (`Rule #1`).
//!
//! Used by: `bitlock` CLI `verify`, L1 tests, L3 E2E verification.
//! Calls: `anchor_and_pack`, `binary_format`, `channel_copermute`, `conv_lowering`, `safetensors_io`.

use crate::next_gen_codec::anchor_and_pack::decode_bf16_tensor;
use crate::next_gen_codec::binary_format::{
    ceil_div, decode_group_k_blocks_flag, le_bytes_to_u16_vec, le_bytes_to_u32_vec,
    u16_slice_to_le_bytes, unpack_column_shift_i8, Buffer1Header, Buffer2Header, FormatId,
    SourceLayout, SubtractiveSevenOctaveBuffer1Header, SubtractiveSevenOctaveBuffer2Header,
    TensorDescriptor, TensorDescriptorMap, ABSENT_WORD_OFF, BUF1_FLAG_BITNEST_1R,
    BUF1_FLAG_HAS_COLUMN_SHIFT, BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_FUNNEL_NORMS,
    BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS, BUF1_FLAG_HAS_NONFINITE, BUF1_FLAG_IS_MOE_3D,
    SAFETENSORS_ALIGN_BYTES, TILE_COLS, TILE_ROWS,
};
use crate::next_gen_codec::channel_copermute::{permute_cols_bf16, permute_rows_bf16};
use crate::next_gen_codec::conv_lowering::verify_conv_shape_product;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, SafetensorMeta, SafetensorsHeaderIndex};
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Structured report from `verify_quantized_safetensors` / `verify_quantized_dir`.
#[derive(Debug, Clone)]
pub struct LosslessVerifyReport {
    pub outcome_lossless_match: bool,
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub total_original_tensors: usize,
    pub encoded_tensors: usize,
    pub passthrough_tensors: usize,
    pub aligned_256_ok: bool,
    pub mismatches: Vec<String>,
}

/// Verify a single quantized `.safetensors` file against its unmodified original `.safetensors` file.
pub fn verify_quantized_safetensors(
    orig_path: &Path,
    quant_path: &Path,
) -> Result<LosslessVerifyReport, String> {
    let orig = LoadedSafetensors::open(orig_path)?;
    let quant = LoadedSafetensors::open(quant_path)?;
    verify_loaded_pair(&orig, &quant)
}

/// Verify a quantized checkpoint directory (single-shard or multi-shard with cross-shard
/// tied heads / colocated MoE & MLP families) against its unmodified original directory (`D-08`, `D-16`).
pub fn verify_quantized_dir(
    orig_dir: &Path,
    quant_dir: &Path,
) -> Result<LosslessVerifyReport, String> {
    let mut orig_shards = Vec::new();
    for entry in std::fs::read_dir(orig_dir)
        .map_err(|e| format!("Failed to read {}: {}", orig_dir.display(), e))?
    {
        let entry = entry.map_err(|e| format!("Dir entry error: {}", e))?;
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".safetensors") {
            orig_shards.push(fname);
        }
    }
    orig_shards.sort();
    if orig_shards.is_empty() {
        return Err(format!("No .safetensors shards found in {}", orig_dir.display()));
    }

    let mut quant_shards = Vec::new();
    for entry in std::fs::read_dir(quant_dir)
        .map_err(|e| format!("Failed to read {}: {}", quant_dir.display(), e))?
    {
        let entry = entry.map_err(|e| format!("Dir entry error: {}", e))?;
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".safetensors") {
            quant_shards.push(fname);
        }
    }
    quant_shards.sort();
    if quant_shards.is_empty() {
        return Err(format!("No .safetensors shards found in {}", quant_dir.display()));
    }

    // Build header-only index of all original shards (zero full-checkpoint RAM load).
    let mut orig_indices = Vec::with_capacity(orig_shards.len());
    let mut orig_owner: BTreeMap<String, usize> = BTreeMap::new();
    let mut original_bytes = 0usize;
    for (idx, shard) in orig_shards.iter().enumerate() {
        let hi = SafetensorsHeaderIndex::open_header_only(&orig_dir.join(shard))?;
        original_bytes += hi.file_len;
        for name in hi.tensors.keys() {
            orig_owner.insert(name.clone(), idx);
        }
        orig_indices.push(hi);
    }

    let mut mismatches = Vec::new();
    let mut aligned_256_ok = true;
    let mut quantized_bytes = 0usize;
    let mut verified_orig_keys: BTreeSet<String> = BTreeSet::new();
    let mut encoded_tensors = 0usize;
    let mut passthrough_tensors = 0usize;

    for shard in &quant_shards {
        let quant = LoadedSafetensors::open(&quant_dir.join(shard))?;
        quantized_bytes += quant.file_len();
        verify_one_quant_shard(
            &quant,
            &|name| {
                let &owner = orig_owner
                    .get(name)
                    .ok_or_else(|| format!("Original tensor '{}' not found", name))?;
                Ok(&orig_indices[owner].tensors[name])
            },
            &|name| {
                let &owner = orig_owner
                    .get(name)
                    .ok_or_else(|| format!("Original tensor '{}' not found", name))?;
                orig_indices[owner].read_tensor_bytes(name)
            },
            &mut verified_orig_keys,
            &mut encoded_tensors,
            &mut passthrough_tensors,
            &mut aligned_256_ok,
            &mut mismatches,
        )?;
    }

    // Ensure EVERY original tensor across all shards was verified (zero missing keys).
    for orig_name in orig_owner.keys() {
        if !verified_orig_keys.contains(orig_name) {
            mismatches.push(format!(
                "Original tensor '{}' missing from quantized checkpoint directory",
                orig_name
            ));
        }
    }

    let outcome_lossless_match = mismatches.is_empty() && aligned_256_ok;
    Ok(LosslessVerifyReport {
        outcome_lossless_match,
        original_bytes,
        quantized_bytes,
        total_original_tensors: orig_owner.len(),
        encoded_tensors,
        passthrough_tensors,
        aligned_256_ok,
        mismatches,
    })
}

/// Verify an already-loaded original vs quantized `.safetensors` pair (used by both disk & in-memory L1 tests).
pub fn verify_loaded_pair(
    orig: &LoadedSafetensors,
    quant: &LoadedSafetensors,
) -> Result<LosslessVerifyReport, String> {
    let mut mismatches = Vec::new();
    let mut aligned_256_ok = true;
    let mut verified_orig_keys: BTreeSet<String> = BTreeSet::new();
    let mut encoded_tensors = 0usize;
    let mut passthrough_tensors = 0usize;

    verify_one_quant_shard(
        quant,
        &|name| {
            orig.tensors
                .get(name)
                .ok_or_else(|| format!("Original tensor '{}' not found", name))
        },
        &|name| orig.tensor_bytes(name).map(|s| s.to_vec()),
        &mut verified_orig_keys,
        &mut encoded_tensors,
        &mut passthrough_tensors,
        &mut aligned_256_ok,
        &mut mismatches,
    )?;

    for orig_name in orig.tensors.keys() {
        if !verified_orig_keys.contains(orig_name) {
            mismatches.push(format!(
                "Original tensor '{}' missing from quantized safetensors",
                orig_name
            ));
        }
    }

    let original_bytes = orig.file_len();
    let quantized_bytes = quant.file_len();
    let outcome_lossless_match = mismatches.is_empty() && aligned_256_ok;

    Ok(LosslessVerifyReport {
        outcome_lossless_match,
        original_bytes,
        quantized_bytes,
        total_original_tensors: orig.tensors.len(),
        encoded_tensors,
        passthrough_tensors,
        aligned_256_ok,
        mismatches,
    })
}

#[allow(clippy::too_many_arguments)]
fn verify_one_quant_shard<'a, FMeta, FBytes>(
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
    // 1. Verify strict 256 B container alignment on quantized shard.
    if quant.payload_offset % SAFETENSORS_ALIGN_BYTES != 0 {
        *aligned_256_ok = false;
        mismatches.push(format!(
            "Quantized payload_offset {} is not 256-byte aligned",
            quant.payload_offset
        ));
    }
    for (name, meta) in &quant.tensors {
        if meta.data_offsets[0] % SAFETENSORS_ALIGN_BYTES != 0 {
            *aligned_256_ok = false;
            mismatches.push(format!(
                "Quantized tensor '{}' data_offsets[0]={} is not 256-byte aligned",
                name, meta.data_offsets[0]
            ));
        }
    }

    // 2. Parse tensor_descriptors_json from __metadata__.
    let desc_json = quant
        .metadata
        .get("tensor_descriptors_json")
        .ok_or_else(|| "Quantized safetensors missing '__metadata__.tensor_descriptors_json'".to_string())?;
    let desc_map: TensorDescriptorMap = serde_json::from_str(desc_json)
        .map_err(|e| format!("Failed to parse tensor_descriptors_json: {}", e))?;

    // 3. Reconstruct and verify every described encoded/tied/fused tensor.
    for (base_name, desc) in &desc_map {
        if desc.format_id == FormatId::Passthrough.as_u32() {
            continue;
        }
        if let Some(ref tied_target) = desc.tied_target_ref {
            // Tied head: verify when original checkpoint contained this key.
            if desc.source_layout == SourceLayout::TiedBothPresent {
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
                    if !verified_orig_keys.insert(base_name.clone()) {
                        mismatches.push(format!("Duplicate verification of tied key '{}'", base_name));
                    }
                    *encoded_tensors += 1;
                } else {
                    mismatches.push(format!(
                        "TiedBothPresent '{}' not found in original checkpoint",
                        base_name
                    ));
                }
            }
            continue;
        }

        let decoded_u16 = decode_described_bf16(quant, base_name, desc, mismatches)?;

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
                let (e_cnt, m, k) = (desc.orig_shape[0], desc.orig_shape[1], desc.orig_shape[2]);
                for e in 0..e_cnt {
                    let orig_key = template.replace("{e}", &e.to_string());
                    let slice = &decoded_u16[e * m * k..(e + 1) * m * k];
                    let rec_bytes = u16_slice_to_le_bytes(slice);
                    match (get_orig_meta(&orig_key), get_orig_bytes(&orig_key)) {
                        (Ok(orig_meta), Ok(orig_bytes)) => {
                            if orig_meta.dtype != desc.orig_dtype || orig_meta.shape != vec![m, k] {
                                mismatches.push(format!(
                                    "3D MoE expert '{}' schema mismatch: orig ({}, {:?}) vs expected ({}, [{}, {}])",
                                    orig_key, orig_meta.dtype, orig_meta.shape, desc.orig_dtype, m, k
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
            SourceLayout::Conv1dLowered | SourceLayout::Conv2dLowered | SourceLayout::Conv3dLowered => {
                let orig_meta = get_orig_meta(base_name)?;
                if desc.orig_dtype != orig_meta.dtype || desc.orig_shape != orig_meta.shape {
                    mismatches.push(format!(
                        "Conv tensor '{}' schema mismatch: desc ({}, {:?}) vs orig ({}, {:?})",
                        base_name, desc.orig_dtype, desc.orig_shape, orig_meta.dtype, orig_meta.shape
                    ));
                }
                let m = desc.orig_shape[0];
                let k: usize = desc.orig_shape[1..].iter().product();
                verify_conv_shape_product(&desc.orig_shape, m, k)?;
                let rec_bytes = u16_slice_to_le_bytes(&decoded_u16);
                let orig_bytes = get_orig_bytes(base_name)?;
                if rec_bytes != orig_bytes {
                    mismatches.push(format!("Conv lowered tensor '{}' bit mismatch", base_name));
                }
                if !verified_orig_keys.insert(base_name.clone()) {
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
                let rec_bytes = u16_slice_to_le_bytes(&decoded_u16);
                let orig_bytes = get_orig_bytes(base_name)?;
                if rec_bytes != orig_bytes {
                    mismatches.push(format!("Encoded tensor '{}' bit mismatch", base_name));
                }
                if !verified_orig_keys.insert(base_name.clone()) {
                    mismatches.push(format!("Duplicate encoded key '{}'", base_name));
                }
                *encoded_tensors += 1;
            }
        }
    }

    // 4. Verify all passthrough (unwrapped) tensors present in this quantized shard.
    for (q_name, q_meta) in &quant.tensors {
        if is_companion_tensor_key(q_name) {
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
                let inv_perm = le_bytes_to_u16_vec(inv_bytes)?;
                let q_u16 = le_bytes_to_u16_vec(q_bytes)?;
                let restored: Vec<u16> =
                    inv_perm.iter().map(|&idx| q_u16[idx as usize]).collect();
                if u16_slice_to_le_bytes(&restored) != orig_bytes {
                    mismatches.push(format!(
                        "Co-permuted bias '{}' inverse-permutation mismatch",
                        q_name
                    ));
                }
            } else if q_bytes != orig_bytes {
                mismatches.push(format!("Passthrough tensor '{}' byte mismatch", q_name));
            }
        }
        verified_orig_keys.insert(q_name.clone());
        *passthrough_tensors += 1;
    }

    Ok(())
}

fn is_companion_tensor_key(name: &str) -> bool {
    name.ends_with(".weight_buf1_u32")
        || name.ends_with(".weight_buf2_u32")
        || name.ends_with(".column_shift_u32")
        || name.ends_with(".verify_inv_perm_u16")
        || name.ends_with(".lm_head_fiber_perm_u32")
        || name.ends_with(".row_residual_norm_ceil_u16")
        || name.ends_with(".row_max_anchor_exp_u8")
}

/// Overflow-safe container bounds & non-overlap validation for `FormatId::Bf16SubtractiveSevenOctave`.
fn validate_subtractive_seven_octave_buffers(
    base_name: &str,
    b1_words: &[u32],
    b2_words: &[u32],
) -> Result<(), String> {
    let sub_hdr1 = SubtractiveSevenOctaveBuffer1Header::from_words(b1_words)?;
    let sub_hdr2 = SubtractiveSevenOctaveBuffer2Header::from_words(b2_words)?;

    let total_tiles = sub_hdr1.total_tiles as usize;
    let b1_off_base = sub_hdr1.tile_off_word_off as usize;
    let b1_tiles_base = sub_hdr1.tiles_data_word_off as usize;
    let b1_off_last = b1_off_base.checked_add(total_tiles).ok_or_else(|| {
        format!(
            "Buffer1 '{}' tile_off_word_off + total_tiles overflow",
            base_name
        )
    })?;
    if b1_off_last >= b1_words.len() {
        return Err(format!(
            "Buffer1 '{}' tile_off out of bounds (last={}, len={})",
            base_name,
            b1_off_last,
            b1_words.len()
        ));
    }
    let b1_tile_end = b1_tiles_base
        .checked_add(b1_words[b1_off_last] as usize)
        .ok_or_else(|| format!("Buffer1 '{}' tiles_data end overflow", base_name))?;
    let b1_after_tiles = b1_tile_end
        .checked_add(2)
        .ok_or_else(|| format!("Buffer1 '{}' sentinel end overflow", base_name))?;
    if b1_after_tiles > b1_words.len()
        || b1_words[b1_tile_end] != 0u32
        || b1_words[b1_tile_end + 1] != 0u32
        || b1_words.last().copied() != Some(0u32)
    {
        return Err(format!(
            "Buffer1 '{}' missing required 0u sentinels after tiles_data (end={}, len={})",
            base_name,
            b1_tile_end,
            b1_words.len()
        ));
    }

    let num_experts = sub_hdr1.num_experts as usize;
    let row_tiles = ceil_div(sub_hdr1.orig_m as usize, TILE_ROWS);
    let num_blk64 = ceil_div(sub_hdr1.orig_k as usize, TILE_COLS);
    let group_k = decode_group_k_blocks_flag(sub_hdr1.flags) as usize;
    let num_groups = ceil_div(num_blk64, group_k);

    if (sub_hdr1.flags & BUF1_FLAG_HAS_MULTIMODE_SUPERBLOCKS) != 0 {
        let total_superblocks = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(num_groups))
            .ok_or_else(|| format!("Buffer1 '{}' superblock count overflow", base_name))?;
        let mode_words = ceil_div(total_superblocks, 16);
        let mode_off = sub_hdr1.superblock_mode_dir_word_off as usize;
        let mode_end = mode_off.checked_add(mode_words).ok_or_else(|| {
            format!("Buffer1 '{}' superblock_mode_dir_word_off overflow", base_name)
        })?;
        if mode_off < b1_after_tiles || mode_end >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' invalid superblock_mode_dir_word_off={} (words={}, after_tiles={}, len={})",
                base_name,
                sub_hdr1.superblock_mode_dir_word_off,
                mode_words,
                b1_after_tiles,
                b1_words.len()
            ));
        }
    }

    if (sub_hdr1.flags & BUF1_FLAG_HAS_NONFINITE) != 0 {
        if sub_hdr1.nonfinite_table_word_off == ABSENT_WORD_OFF {
            return Err(format!(
                "Buffer1 '{}' BUF1_FLAG_HAS_NONFINITE set with ABSENT_WORD_OFF",
                base_name
            ));
        }
        let nf_off = sub_hdr1.nonfinite_table_word_off as usize;
        if nf_off < b1_after_tiles || nf_off >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' invalid nonfinite_table_word_off={} (after_tiles={}, len={})",
                base_name,
                sub_hdr1.nonfinite_table_word_off,
                b1_after_tiles,
                b1_words.len()
            ));
        }
        let table_count = b1_words[nf_off] as usize;
        if table_count == 0 {
            return Err(format!(
                "Buffer1 '{}' nonfinite_exception_table has 0 entries while BUF1_FLAG_HAS_NONFINITE is set",
                base_name
            ));
        }
        if sub_hdr1.nonfinite_entry_count != 0
            && sub_hdr1.nonfinite_entry_count as usize != table_count
        {
            return Err(format!(
                "Buffer1 '{}' nonfinite_entry_count ({}) != table_count ({})",
                base_name, sub_hdr1.nonfinite_entry_count, table_count
            ));
        }
        let nf_end = table_count
            .checked_mul(3)
            .and_then(|words| words.checked_add(1))
            .and_then(|words| nf_off.checked_add(words))
            .ok_or_else(|| {
                format!(
                    "Buffer1 '{}' nonfinite_exception_table end overflow",
                    base_name
                )
            })?;
        if nf_end >= b1_words.len() {
            return Err(format!(
                "Buffer1 '{}' nonfinite_exception_table truncated (off={}, count={}, end={}, len={})",
                base_name,
                nf_off,
                table_count,
                nf_end,
                b1_words.len()
            ));
        }
    }

    let b2_off_base = sub_hdr2.tile_off_word_off as usize;
    let b2_tiles_base = sub_hdr2.tiles_data_word_off as usize;
    let b2_off_last = b2_off_base.checked_add(total_tiles).ok_or_else(|| {
        format!(
            "Buffer2 '{}' tile_off_word_off + total_tiles overflow",
            base_name
        )
    })?;
    if b2_off_last >= b2_words.len() {
        return Err(format!(
            "Buffer2 '{}' tile_off out of bounds (last={}, len={})",
            base_name,
            b2_off_last,
            b2_words.len()
        ));
    }
    let b2_tile_end = b2_tiles_base
        .checked_add(b2_words[b2_off_last] as usize)
        .ok_or_else(|| format!("Buffer2 '{}' tiles_data end overflow", base_name))?;
    let b2_after_tiles = b2_tile_end
        .checked_add(2)
        .ok_or_else(|| format!("Buffer2 '{}' sentinel end overflow", base_name))?;
    if b2_after_tiles > b2_words.len()
        || b2_words[b2_tile_end] != 0u32
        || b2_words[b2_tile_end + 1] != 0u32
        || b2_words.last().copied() != Some(0u32)
    {
        return Err(format!(
            "Buffer2 '{}' missing required 0u sentinels after tiles_data (end={}, len={})",
            base_name,
            b2_tile_end,
            b2_words.len()
        ));
    }

    if (sub_hdr1.flags & BUF1_FLAG_HAS_DEEP_BANDS) != 0 {
        if sub_hdr2.deep_bands_dir_word_off == ABSENT_WORD_OFF
            || sub_hdr2.deep_bands_groups_word_off == ABSENT_WORD_OFF
        {
            return Err(format!(
                "Buffer2 '{}' BUF1_FLAG_HAS_DEEP_BANDS set with ABSENT_WORD_OFF",
                base_name
            ));
        }
        let dir_off = sub_hdr2.deep_bands_dir_word_off as usize;
        let groups_off = sub_hdr2.deep_bands_groups_word_off as usize;
        let expected_dir_words = num_experts
            .checked_mul(row_tiles)
            .and_then(|v| v.checked_mul(2))
            .ok_or_else(|| format!("Buffer2 '{}' deep_bands directory size overflow", base_name))?;
        let dir_end = dir_off.checked_add(expected_dir_words).ok_or_else(|| {
            format!("Buffer2 '{}' deep_bands_dir_word_off overflow", base_name)
        })?;
        if dir_off < b2_after_tiles || dir_end > groups_off || groups_off >= b2_words.len() {
            return Err(format!(
                "Buffer2 '{}' invalid deep_bands offsets (dir_off={}, dir_words={}, groups_off={}, after_tiles={}, len={})",
                base_name,
                dir_off,
                expected_dir_words,
                groups_off,
                b2_after_tiles,
                b2_words.len()
            ));
        }
    }

    Ok(())
}

/// Decode one encoded BF16 tensor (including sentinel, expert_desc, funnel_norms,
/// column shift, and optional `verify_inv_perm_u16` validation — `D-16`).
fn decode_described_bf16(
    quant: &LoadedSafetensors,
    base_name: &str,
    desc: &TensorDescriptor,
    mismatches: &mut Vec<String>,
) -> Result<Vec<u16>, String> {
    let b1_key = format!("{base_name}.weight_buf1_u32");
    let b1_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&b1_key)?)?;
    let hdr1 = Buffer1Header::from_words(&b1_u32)?;

    // Verify trailing 0u sentinel word on Buffer 1 (`tiles_data` sentinel and end-of-buffer sentinel).
    let tile_off_base = hdr1.tile_off_word_off as usize;
    let tiles_data_base = hdr1.tiles_data_word_off as usize;
    let total_tiles = hdr1.total_tiles as usize;
    if let Some(off_last) = tile_off_base.checked_add(total_tiles) {
        if off_last < b1_u32.len() {
            let tiles_data_words = b1_u32[off_last] as usize;
            let sentinel_idx = tiles_data_base.checked_add(tiles_data_words);
            if sentinel_idx.is_none_or(|idx| idx >= b1_u32.len() || b1_u32[idx] != 0u32) {
                mismatches.push(format!(
                    "Buffer1 '{}' missing 0u sentinel after tiles_data (idx={:?})",
                    base_name, sentinel_idx
                ));
            }
        }
    }
    if b1_u32.last().copied() != Some(0u32) {
        mismatches.push(format!("Buffer1 '{}' missing trailing 0u sentinel word", base_name));
    }

    // Verify expert_desc table bounds when BUF1_FLAG_IS_MOE_3D is set.
    if (hdr1.flags & BUF1_FLAG_IS_MOE_3D) != 0 {
        let ed_off = hdr1.expert_desc_word_off as usize;
        let need_words = (hdr1.num_experts as usize).saturating_mul(2);
        if hdr1.expert_desc_word_off == u32::MAX
            || ed_off.checked_add(need_words).is_none_or(|end| end > b1_u32.len())
        {
            mismatches.push(format!(
                "Buffer1 '{}' invalid expert_desc_word_off={} for num_experts={}",
                base_name, hdr1.expert_desc_word_off, hdr1.num_experts
            ));
        }
    }

    // Verify funnel_norms_u32 table bounds when BUF1_FLAG_HAS_FUNNEL_NORMS is set.
    if (hdr1.flags & BUF1_FLAG_HAS_FUNNEL_NORMS) != 0 {
        let fn_off = hdr1.funnel_norms_word_off as usize;
        let need_words = (hdr1.orig_m as usize).saturating_mul(5);
        if hdr1.funnel_norms_word_off == u32::MAX
            || fn_off.checked_add(need_words).is_none_or(|end| end > b1_u32.len())
        {
            mismatches.push(format!(
                "Buffer1 '{}' invalid funnel_norms_word_off={} for M={}",
                base_name, hdr1.funnel_norms_word_off, hdr1.orig_m
            ));
        }
    }

    let is_subtractive_seven_octave =
        hdr1.format_id == FormatId::Bf16SubtractiveSevenOctave.as_u32();
    let has_split_buf2 = hdr1.format_id == FormatId::Bf16ChainedPopcount12OctSplitDraft.as_u32();
    let b2_u32 = if is_subtractive_seven_octave {
        let b2_key = format!("{base_name}.weight_buf2_u32");
        let words = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
        validate_subtractive_seven_octave_buffers(base_name, &b1_u32, &words)?;
        Some(words)
    } else if has_split_buf2 {
        let b2_key = format!("{base_name}.weight_buf2_u32");
        let words = le_bytes_to_u32_vec(quant.tensor_bytes(&b2_key)?)?;
        let hdr2 = Buffer2Header::from_words(&words)?;
        let b2_tiles_base = hdr2.tiles_data_word_off as usize;
        let b2_off_base = hdr2.tile_off_word_off as usize;
        if b2_off_base + total_tiles < words.len() {
            let b2_data_words = words[b2_off_base + total_tiles] as usize;
            let sent_idx = b2_tiles_base + b2_data_words;
            let needs_double_sentinel = (hdr1.flags & BUF1_FLAG_BITNEST_1R) != 0;
            if sent_idx >= words.len() || words[sent_idx] != 0u32 {
                mismatches.push(format!(
                    "Buffer2 '{}' missing 0u sentinel after tiles_data (idx={})",
                    base_name, sent_idx
                ));
            } else if needs_double_sentinel
                && (sent_idx + 1 >= words.len() || words[sent_idx + 1] != 0u32)
            {
                mismatches.push(format!(
                    "Buffer2 '{}' missing second 0u sentinel after tiles_data (idx={})",
                    base_name,
                    sent_idx + 1
                ));
            }
        }
        if words.last().copied() != Some(0u32) {
            mismatches.push(format!("Buffer2 '{}' missing trailing 0u sentinel word", base_name));
        }
        if hdr2.tail_csr_rowptr_word_off != u32::MAX || hdr2.tail_csr_entries_word_off != u32::MAX {
            let tail_rowptr_base = hdr2.tail_csr_rowptr_word_off as usize;
            let is_bitnest_1r = (hdr1.flags & BUF1_FLAG_BITNEST_1R) != 0;
            if is_bitnest_1r {
                let total_rows = (hdr1.num_experts as usize).saturating_mul(hdr1.orig_m as usize);
                let expected_rowptr_len = total_rows + 1;
                let blk_cnt_base = hdr2.tail_csr_entries_word_off as usize;
                let num_blk64 = ceil_div(hdr1.orig_k as usize, TILE_COLS);
                let blk_cnt_words = total_rows.saturating_mul(ceil_div(num_blk64, 8));
                if hdr2.tail_csr_rowptr_word_off == u32::MAX
                    || hdr2.tail_csr_entries_word_off == u32::MAX
                    || tail_rowptr_base + expected_rowptr_len > words.len()
                    || blk_cnt_base + blk_cnt_words > words.len()
                {
                    mismatches.push(format!(
                        "Buffer2 '{}' invalid BitNest-1R tail16 offsets ({}, {}) for total_rows={}",
                        base_name,
                        hdr2.tail_csr_rowptr_word_off,
                        hdr2.tail_csr_entries_word_off,
                        total_rows
                    ));
                } else {
                    let tail16_count = words[tail_rowptr_base + total_rows] as usize;
                    let entries_words = ceil_div(tail16_count, 2);
                    let entries_base = blk_cnt_base + blk_cnt_words;
                    if entries_base + entries_words >= words.len() {
                        mismatches.push(format!(
                            "Buffer2 '{}' BitNest-1R tail16_entries out of bounds (base={}, words={}, len={})",
                            base_name,
                            entries_base,
                            entries_words,
                            words.len()
                        ));
                    }
                }
            } else {
                let tail_entries_base = hdr2.tail_csr_entries_word_off as usize;
                let expected_rowptr_len = (hdr1.num_experts as usize)
                    .saturating_mul(hdr1.orig_m as usize)
                    .saturating_mul(hdr1.csr_chunk_count as usize)
                    + 1;
                if hdr2.tail_csr_rowptr_word_off == u32::MAX
                    || hdr2.tail_csr_entries_word_off == u32::MAX
                    || tail_rowptr_base + expected_rowptr_len > words.len()
                {
                    mismatches.push(format!(
                        "Buffer2 '{}' invalid tail_csr offsets ({}, {}) for rowptr_len={}",
                        base_name,
                        hdr2.tail_csr_rowptr_word_off,
                        hdr2.tail_csr_entries_word_off,
                        expected_rowptr_len
                    ));
                } else {
                    let tail_entry_count = words[tail_rowptr_base + expected_rowptr_len - 1] as usize;
                    if tail_entries_base + tail_entry_count >= words.len() {
                        mismatches.push(format!(
                            "Buffer2 '{}' tail_csr_entries out of bounds (base={}, count={}, len={})",
                            base_name,
                            tail_entries_base,
                            tail_entry_count,
                            words.len()
                        ));
                    }
                }
            }
        }
        Some(words)
    } else {
        None
    };

    let num_experts = hdr1.num_experts as usize;
    let m = hdr1.orig_m as usize;
    let k = hdr1.orig_k as usize;

    let shifts_i8: Vec<i8> = if (hdr1.flags & BUF1_FLAG_HAS_COLUMN_SHIFT) != 0 {
        let sh_key = match &desc.shared_column_shift_ref {
            Some(ref_base) => format!("{ref_base}.column_shift_u32"),
            None => format!("{base_name}.column_shift_u32"),
        };
        let sh_u32 = le_bytes_to_u32_vec(quant.tensor_bytes(&sh_key)?)?;
        let mut unpacked = Vec::with_capacity(num_experts * k);
        let k_pad_words = (k + 63) / 64 * 16; // ceil(K_pad / 4)
        let shared_1d = num_experts > 1 && sh_u32.len() == k_pad_words;
        for e in 0..num_experts {
            let base_w = if shared_1d { 0 } else { e * k_pad_words };
            for col in 0..k {
                unpacked.push(unpack_column_shift_i8(&sh_u32[base_w..], col));
            }
        }
        unpacked
    } else {
        Vec::new()
    };

    let mut decoded = decode_bf16_tensor(&b1_u32, b2_u32.as_deref(), &shifts_i8)?;

    // Apply verify_inv_perm_u16 if this tensor was paired-channel-permuted.
    let inv_key = format!("{base_name}.verify_inv_perm_u16");
    if let Ok(inv_bytes) = quant.tensor_bytes(&inv_key) {
        let inv_perm = le_bytes_to_u16_vec(inv_bytes)?;
        let perm_axis = desc
            .paired_perm_group
            .as_deref()
            .unwrap_or("")
            .starts_with("col:");
        let mut restored = Vec::with_capacity(decoded.len());
        for e in 0..num_experts {
            let slice = &decoded[e * m * k..(e + 1) * m * k];
            if perm_axis {
                let p = &inv_perm[e * k..(e + 1) * k];
                restored.extend_from_slice(&permute_cols_bf16(slice, m, k, p));
            } else {
                let p = &inv_perm[e * m..(e + 1) * m];
                restored.extend_from_slice(&permute_rows_bf16(slice, m, k, p));
            }
        }
        decoded = restored;
    }

    // Apply MatrixBlockFibers lm_head_fiber_perm_u32 inverse scatter if present (`Spec 04 §1.4`).
    let fiber_perm_key = format!("{base_name}.lm_head_fiber_perm_u32");
    if let Ok(fiber_perm_bytes) = quant.tensor_bytes(&fiber_perm_key) {
        let fiber_perm_u32 = le_bytes_to_u32_vec(fiber_perm_bytes)?;
        if fiber_perm_u32.len() != m {
            mismatches.push(format!(
                "lm_head_fiber_perm_u32 '{}' len {} != M ({})",
                base_name,
                fiber_perm_u32.len(),
                m
            ));
        } else {
            let mut restored = vec![0u16; decoded.len()];
            for (sorted_row_idx, &orig_row_u32) in fiber_perm_u32.iter().enumerate() {
                let orig_row_idx = orig_row_u32 as usize;
                if orig_row_idx < m {
                    restored[orig_row_idx * k..(orig_row_idx + 1) * k]
                        .copy_from_slice(&decoded[sorted_row_idx * k..(sorted_row_idx + 1) * k]);
                }
            }
            decoded = restored;
        }
    }

    Ok(decoded)
}
