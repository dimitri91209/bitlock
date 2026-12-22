// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-copy `256 B`-aligned `.safetensors` checkpoint loader & VRAM arena
//! (`engine/src/next_gen_runtime/buffer_arena.rs`).
//!
//! Loads both next-generation quantized `.safetensors` checkpoints (`codec_schema_version = 1.0.0`,
//! `Format IDs 0..9`) and unmodified native `.safetensors` checkpoints (`Format 0` Passthrough)
//! directly into `DEVICE_LOCAL` VRAM:
//! - Parses `Buffer1Header` (`64 B`) and `Buffer2Header` (`24 B`) from host file bytes BEFORE
//!   upload (`0` D2H downloads, `Core Rule 1`).
//! - Skips `*.verify_inv_perm_u16` completely (`0` VRAM bytes).
//! - Deduplicates `tied_target_ref` (`embed_tokens` <-> `lm_head` / `language_model.lm_head` /
//!   `proj_out`) and `shared_column_shift_ref` (`0` duplicate VRAM allocations).
//!
//! Used by: `crate::next_gen_runtime::{embed_and_lm_head, transformer_runner}`.
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`, `serde_json`.

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{
    Buffer1Header, Buffer2Header, FormatId, BUFFER1_MAGIC_U32, BUFFER2_MAGIC_U32,
    BUF1_FLAG_BITNEST_1R, BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_FITS_STICKY_I32,
    BUF1_FLAG_HAS_DEEP_BANDS, BUF1_FLAG_HAS_FUNNEL_NORMS, BUF1_FLAG_HAS_NONFINITE,
    BUF1_FLAG_HAS_NON_PRIMARY_MODES, BUF1_FLAG_HAS_ROW_CSR, BUF1_FLAG_IS_MOE_3D,
    BUF1_FLAG_RAGGED_ZERO_PAD, NEXTGEN_TENSOR_ALIGN_BYTES, WORD_OFFSET_ABSENT,
};
use crate::next_gen_runtime::vulkan_context::NextGenVulkanContext;
use serde::Deserialize;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Per-tensor metadata entry stored inside `"__metadata__"."tensor_descriptors_json"`.
#[derive(Clone, Debug, Deserialize)]
pub struct NextGenTensorDescriptor {
    pub format_id: u32,
    pub orig_dtype: String,
    pub orig_shape: Vec<usize>,
    #[serde(default)]
    pub flags: u32,
    #[serde(default)]
    pub source_layout: Option<String>,
    #[serde(default)]
    pub source_name_template: Option<String>,
    #[serde(default)]
    pub shared_column_shift_ref: Option<String>,
    #[serde(default)]
    pub paired_perm_group: Option<String>,
    #[serde(default)]
    pub tied_target_ref: Option<String>,
}

/// Raw `.safetensors` entry parsed from a shard's JSON header.
#[derive(Clone, Debug)]
struct RawTensorEntry {
    shard_path: PathBuf,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    data_end: u64,
}

/// Parsed shard-level metadata and tensor table (host-only, `0` VRAM allocated yet).
#[derive(Clone, Debug)]
pub struct ParsedSafetensorsCheckpoint {
    pub is_nextgen_quantized: bool,
    pub speculative_mode: String,
    pub descriptors: HashMap<String, NextGenTensorDescriptor>,
    raw_entries: HashMap<String, RawTensorEntry>,
    pub total_file_bytes: u64,
}

/// A loaded logical weight tensor residing in `DEVICE_LOCAL` VRAM.
pub struct LoadedNextGenWeight {
    pub logical_name: String,
    pub format_id: FormatId,
    pub orig_dtype: String,
    pub orig_shape: Vec<usize>,
    pub buf1_header: Option<Buffer1Header>,
    pub buf2_header: Option<Buffer2Header>,
    pub weight_buf1: Arc<VulkanDeviceBuffer>,
    pub weight_buf2: Option<Arc<VulkanDeviceBuffer>>,
    pub column_shift_buf: Option<Arc<VulkanDeviceBuffer>>,
    pub paired_perm_group: Option<String>,
}

/// Complete VRAM-resident weight arena for a single model checkpoint.
pub struct NextGenModelArena {
    pub is_nextgen_quantized: bool,
    pub speculative_mode: String,
    pub total_file_bytes: u64,
    pub vram_weight_bytes: u64,
    pub weights: HashMap<String, Arc<LoadedNextGenWeight>>,
    pub shared_column_shifts: HashMap<String, Arc<VulkanDeviceBuffer>>,
    /// Optional load-time `MatrixBlockFibers` `lm_head` vocab-row permutation (`lm_head_fiber_perm_u32[V]`).
    pub lm_head_fiber_perm_buf: Option<Arc<VulkanDeviceBuffer>>,
    /// Optional load-time `FlashProve` Ball-and-Box `lm_head` ceiling residual norms (`row_residual_norm_ceil_u16[V]`).
    pub lm_head_residual_norm_ceil_buf: Option<Arc<VulkanDeviceBuffer>>,
    /// Optional load-time `FlashProve` `lm_head` per-row common anchor exponents (`row_max_anchor_exp_u8[V]`).
    pub lm_head_max_anchor_exp_buf: Option<Arc<VulkanDeviceBuffer>>,
}

impl ParsedSafetensorsCheckpoint {
    /// Discover and parse all `.safetensors` shards inside a checkpoint directory (or single file).
    pub fn open(model_path: &Path) -> Result<Self, String> {
        let shard_paths = discover_safetensors_shards(model_path)?;
        let mut is_nextgen_quantized = false;
        let mut speculative_mode = "mode_b_direct".to_string();
        let mut descriptors: HashMap<String, NextGenTensorDescriptor> = HashMap::new();
        let mut raw_entries: HashMap<String, RawTensorEntry> = HashMap::new();
        let mut total_file_bytes: u64 = 0;

        for shard_path in &shard_paths {
            let mut file = File::open(shard_path)
                .map_err(|e| format!("failed to open {}: {e}", shard_path.display()))?;
            let file_len = file
                .metadata()
                .map_err(|e| format!("failed to stat {}: {e}", shard_path.display()))?
                .len();
            total_file_bytes = total_file_bytes.saturating_add(file_len);

            let mut len_buf = [0u8; 8];
            file.read_exact(&mut len_buf)
                .map_err(|e| format!("failed reading header_len in {}: {e}", shard_path.display()))?;
            let header_len = u64::from_le_bytes(len_buf);
            let payload_base = 8u64
                .checked_add(header_len)
                .ok_or_else(|| "safetensors header_len overflow".to_string())?;
            if payload_base > file_len {
                return Err(format!(
                    "safetensors header_len {header_len} exceeds file size {file_len}"
                ));
            }
            let mut header_bytes = vec![0u8; header_len as usize];
            file.read_exact(&mut header_bytes)
                .map_err(|e| format!("failed reading JSON header in {}: {e}", shard_path.display()))?;

            let root: serde_json::Map<String, serde_json::Value> =
                serde_json::from_slice(&header_bytes)
                    .map_err(|e| format!("invalid safetensors JSON header: {e}"))?;

            if let Some(meta_val) = root.get("__metadata__").and_then(|v| v.as_object()) {
                if let Some(family) = meta_val.get("codec_family").and_then(|v| v.as_str()) {
                    if family == "lossless_dyadic_integer_v1" {
                        is_nextgen_quantized = true;
                        if payload_base % (NEXTGEN_TENSOR_ALIGN_BYTES as u64) != 0 {
                            return Err(format!(
                                "next-gen shard {} payload_base {} is not 256-byte aligned",
                                shard_path.display(),
                                payload_base
                            ));
                        }
                    }
                }
                if let Some(sm) = meta_val.get("speculative_mode").and_then(|v| v.as_str()) {
                    speculative_mode = sm.to_string();
                }
                if let Some(desc_str) = meta_val
                    .get("tensor_descriptors_json")
                    .and_then(|v| v.as_str())
                {
                    let shard_descs: HashMap<String, NextGenTensorDescriptor> =
                        serde_json::from_str(desc_str)
                            .map_err(|e| format!("invalid tensor_descriptors_json: {e}"))?;
                    descriptors.extend(shard_descs);
                }
            }

            for (key, val) in &root {
                if key == "__metadata__" {
                    continue;
                }
                let obj = val
                    .as_object()
                    .ok_or_else(|| format!("tensor entry {key} is not a JSON object"))?;
                let dtype = obj
                    .get("dtype")
                    .and_then(|v| v.as_str())
                    .ok_or_else(|| format!("tensor {key} missing dtype"))?
                    .to_string();
                let shape: Vec<usize> = obj
                    .get("shape")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("tensor {key} missing shape"))?
                    .iter()
                    .map(|n| n.as_u64().unwrap_or(0) as usize)
                    .collect();
                let offsets = obj
                    .get("data_offsets")
                    .and_then(|v| v.as_array())
                    .ok_or_else(|| format!("tensor {key} missing data_offsets"))?;
                if offsets.len() != 2 {
                    return Err(format!("tensor {key} data_offsets must have length 2"));
                }
                let rel_start = offsets[0].as_u64().unwrap_or(0);
                let rel_end = offsets[1].as_u64().unwrap_or(0);
                if is_nextgen_quantized
                    && !key.ends_with(".verify_inv_perm_u16")
                    && rel_start % (NEXTGEN_TENSOR_ALIGN_BYTES as u64) != 0
                {
                    return Err(format!(
                        "next-gen tensor {key} offset {rel_start} is not 256-byte aligned"
                    ));
                }
                raw_entries.insert(
                    key.clone(),
                    RawTensorEntry {
                        shard_path: shard_path.clone(),
                        dtype,
                        shape,
                        data_start: payload_base + rel_start,
                        data_end: payload_base + rel_end,
                    },
                );
            }
        }

        Ok(Self {
            is_nextgen_quantized,
            speculative_mode,
            descriptors,
            raw_entries,
            total_file_bytes,
        })
    }

    fn read_raw_bytes(&self, key: &str) -> Result<Vec<u8>, String> {
        let entry = self
            .raw_entries
            .get(key)
            .ok_or_else(|| format!("missing tensor key '{key}' in safetensors checkpoint"))?;
        let byte_len = (entry.data_end - entry.data_start) as usize;
        let mut file = File::open(&entry.shard_path)
            .map_err(|e| format!("failed to reopen {}: {e}", entry.shard_path.display()))?;
        file.seek(SeekFrom::Start(entry.data_start))
            .map_err(|e| format!("seek failed for {key}: {e}"))?;
        let mut buf = vec![0u8; byte_len];
        file.read_exact(&mut buf)
            .map_err(|e| format!("read failed for {key}: {e}"))?;
        Ok(buf)
    }
}

impl NextGenModelArena {
    /// Load an entire checkpoint (quantized or native baseline) into `DEVICE_LOCAL` VRAM with
    /// zero D2H downloads, zero verify-only VRAM overhead, and zero duplicate tied/shift buffers.
    pub fn load_checkpoint(
        ctx: &NextGenVulkanContext,
        model_path: &Path,
    ) -> Result<Self, String> {
        let parsed = ParsedSafetensorsCheckpoint::open(model_path)?;
        let mut weights: HashMap<String, Arc<LoadedNextGenWeight>> = HashMap::new();
        let mut shared_column_shifts: HashMap<String, Arc<VulkanDeviceBuffer>> = HashMap::new();
        let mut vram_weight_bytes: u64 = 0;

        // 1. Upload all unique *.column_shift_u32 buffers once.
        for key in parsed.raw_entries.keys() {
            if let Some(base) = key.strip_suffix(".column_shift_u32") {
                let bytes = parsed.read_raw_bytes(key)?;
                vram_weight_bytes += bytes.len() as u64;
                let dev_buf = Arc::new(ctx.alloc_and_upload_device(&bytes)?);
                shared_column_shifts.insert(base.to_string(), dev_buf);
            }
        }

        // 1b. Load-time row-stacking of compatible sibling projections (`{Q, K, V}` or `{Q, K}`
        //     and `{Gate, Up}`, `ZERO_TO_ONE_SPEC.md` §3.2 #3, backed formally by Lean theorem
        //     `wave111_sibling_row_stacking_bijection_exact`): merges `tile_off_u32`, `tiles_data`,
        //     and `Row-CSR` on host before upload with `0` extra VRAM and `0` on-disk `.safetensors`
        //     modifications (`nextgen-verify` 100% untouched).
        let mut consumed_raw_keys: std::collections::HashSet<String> =
            std::collections::HashSet::new();
        let mut stacked_consumed_logical: std::collections::HashSet<String> =
            std::collections::HashSet::new();

        // Discover all candidate `{Q, K, V}` / `{Q, K}` and `{Gate, Up}` sibling groups deterministically.
        let mut qkv_prefixes: std::collections::BTreeSet<String> = std::collections::BTreeSet::new();
        let mut gate_up_prefixes: std::collections::BTreeSet<String> =
            std::collections::BTreeSet::new();
        for logical_name in parsed.descriptors.keys() {
            if let Some(prefix) = logical_name.strip_suffix(".self_attn.q_proj.weight") {
                qkv_prefixes.insert(prefix.to_string());
            } else if let Some(prefix) = logical_name.strip_suffix(".gate_proj.weight") {
                gate_up_prefixes.insert(prefix.to_string());
            }
        }

        let try_stack_group = |stacked_name: String,
                                   member_names: &[String],
                                   weights: &mut HashMap<String, Arc<LoadedNextGenWeight>>,
                                   vram_weight_bytes: &mut u64,
                                   consumed_raw_keys: &mut std::collections::HashSet<String>,
                                   stacked_consumed_logical: &mut std::collections::HashSet<String>|
         -> Result<bool, String> {
            if member_names.len() < 2 {
                return Ok(false);
            }
            let mut descs: Vec<&NextGenTensorDescriptor> = Vec::with_capacity(member_names.len());
            let mut shift_owners: Vec<&str> = Vec::with_capacity(member_names.len());
            for name in member_names {
                let Some(desc) = parsed.descriptors.get(name) else {
                    return Ok(false);
                };
                if desc.tied_target_ref.is_some() || desc.orig_dtype != "BF16" {
                    return Ok(false);
                }
                let Some(fmt) = FormatId::from_u32(desc.format_id) else {
                    return Ok(false);
                };
                if fmt == FormatId::Passthrough || !fmt.is_bf16() {
                    return Ok(false);
                }
                if desc.orig_shape.len() != 2 || desc.orig_shape[0] % 16 != 0 {
                    return Ok(false);
                }
                let owner = desc
                    .shared_column_shift_ref
                    .as_deref()
                    .unwrap_or(name.as_str());
                descs.push(desc);
                shift_owners.push(owner);
            }
            let fmt0 = FormatId::from_u32(descs[0].format_id).unwrap();
            let k0 = descs[0].orig_shape[1];
            let shift0 = shared_column_shifts
                .get(shift_owners[0])
                .map(|b| Arc::as_ptr(b) as usize);
            for i in 1..descs.len() {
                if descs[i].format_id != descs[0].format_id || descs[i].orig_shape[1] != k0 {
                    return Ok(false);
                }
                let shift_i = shared_column_shifts
                    .get(shift_owners[i])
                    .map(|b| Arc::as_ptr(b) as usize);
                if shift_i != shift0 {
                    return Ok(false);
                }
            }

            let mut raw_b1: Vec<Vec<u8>> = Vec::with_capacity(member_names.len());
            let mut raw_b2: Vec<Option<Vec<u8>>> = Vec::with_capacity(member_names.len());
            let mut hdrs: Vec<Buffer1Header> = Vec::with_capacity(member_names.len());
            for name in member_names {
                let b1_key = format!("{name}.weight_buf1_u32");
                let b1_bytes = parsed.read_raw_bytes(&b1_key)?;
                let b1_hdr = Buffer1Header::parse_bytes(&b1_bytes)?;
                hdrs.push(b1_hdr);
                raw_b1.push(b1_bytes);
                if fmt0.uses_buffer2() {
                    let b2_key = format!("{name}.weight_buf2_u32");
                    if parsed.raw_entries.contains_key(&b2_key) {
                        raw_b2.push(Some(parsed.read_raw_bytes(&b2_key)?));
                    } else {
                        raw_b2.push(None);
                    }
                } else {
                    raw_b2.push(None);
                }
            }
            if !can_row_stack_headers(&hdrs) {
                return Ok(false);
            }
            let has_b2_0 = raw_b2[0].is_some();
            if !raw_b2.iter().all(|b| b.is_some() == has_b2_0) {
                return Ok(false);
            }
            let pairs: Vec<(&[u8], Option<&[u8]>)> = raw_b1
                .iter()
                .zip(raw_b2.iter())
                .map(|(b1, b2)| (b1.as_slice(), b2.as_deref()))
                .collect();
            let (stacked_hdr1, stacked_b1_bytes, stacked_b2) =
                stack_sibling_weight_buffers(&pairs)?;

            *vram_weight_bytes += stacked_b1_bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&stacked_b1_bytes)?);
            let (buf2_header, weight_buf2) = if let Some((hdr2, b2_bytes)) = stacked_b2 {
                *vram_weight_bytes += b2_bytes.len() as u64;
                let dev = Arc::new(ctx.alloc_and_upload_device(&b2_bytes)?);
                (Some(hdr2), Some(dev))
            } else {
                (None, None)
            };
            let column_shift_buf = shared_column_shifts.get(shift_owners[0]).cloned();
            let total_m: usize = descs.iter().map(|d| d.orig_shape[0]).sum();

            for name in member_names {
                consumed_raw_keys.insert(format!("{name}.weight_buf1_u32"));
                if has_b2_0 {
                    consumed_raw_keys.insert(format!("{name}.weight_buf2_u32"));
                }
                stacked_consumed_logical.insert(name.clone());
            }
            weights.insert(
                stacked_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: stacked_name,
                    format_id: fmt0,
                    orig_dtype: "BF16".to_string(),
                    orig_shape: vec![total_m, k0],
                    buf1_header: Some(stacked_hdr1),
                    buf2_header,
                    weight_buf1,
                    weight_buf2,
                    column_shift_buf,
                    paired_perm_group: descs[0].paired_perm_group.clone(),
                }),
            );
            Ok(true)
        };

        for prefix in qkv_prefixes {
            let q_name = format!("{prefix}.self_attn.q_proj.weight");
            let k_name = format!("{prefix}.self_attn.k_proj.weight");
            let v_name = format!("{prefix}.self_attn.v_proj.weight");
            // Guard against non-fused per-head q_norm/k_norm with head_dim != 128 where
            // strided RMSNorm cannot skip across K/V between tokens on N >= 2.
            let q_m = parsed
                .descriptors
                .get(&q_name)
                .and_then(|d| d.orig_shape.first().copied())
                .unwrap_or(0);
            let qnorm_key = format!("{prefix}.self_attn.q_norm.weight");
            let knorm_key = format!("{prefix}.self_attn.k_norm.weight");
            let qknorm_stack_ok = match (
                parsed.raw_entries.get(&qnorm_key),
                parsed.raw_entries.get(&knorm_key),
            ) {
                (None, None) => true,
                (Some(qn), Some(kn)) => {
                    let qd = qn.shape.first().copied().unwrap_or(0);
                    let kd = kn.shape.first().copied().unwrap_or(0);
                    (qd == 128 && kd == 128) || (qd == q_m && q_m % 128 == 0)
                }
                _ => false,
            };
            if !qknorm_stack_ok {
                continue;
            }
            let stacked_qkv = try_stack_group(
                format!("{prefix}.self_attn.qkv_stacked.weight"),
                &[q_name.clone(), k_name.clone(), v_name],
                &mut weights,
                &mut vram_weight_bytes,
                &mut consumed_raw_keys,
                &mut stacked_consumed_logical,
            )?;
            if !stacked_qkv {
                let _ = try_stack_group(
                    format!("{prefix}.self_attn.qk_stacked.weight"),
                    &[q_name, k_name],
                    &mut weights,
                    &mut vram_weight_bytes,
                    &mut consumed_raw_keys,
                    &mut stacked_consumed_logical,
                )?;
            }
        }

        for prefix in gate_up_prefixes {
            let g_name = format!("{prefix}.gate_proj.weight");
            let u_name = format!("{prefix}.up_proj.weight");
            let _ = try_stack_group(
                format!("{prefix}.gate_up_stacked.weight"),
                &[g_name, u_name],
                &mut weights,
                &mut vram_weight_bytes,
                &mut consumed_raw_keys,
                &mut stacked_consumed_logical,
            )?;
        }

        // 2. Load all remaining non-tied described next-gen tensors first.
        let mut tied_pending: Vec<(String, NextGenTensorDescriptor)> = Vec::new();

        for (logical_name, desc) in &parsed.descriptors {
            if stacked_consumed_logical.contains(logical_name) {
                continue;
            }
            if desc.tied_target_ref.is_some() {
                tied_pending.push((logical_name.clone(), desc.clone()));
                continue;
            }
            let fmt = FormatId::from_u32(desc.format_id)
                .ok_or_else(|| format!("unknown format_id {} for {logical_name}", desc.format_id))?;
            if fmt == FormatId::Passthrough {
                continue;
            }
            let b1_key = format!("{logical_name}.weight_buf1_u32");
            let b1_bytes = parsed.read_raw_bytes(&b1_key)?;
            let b1_header = Buffer1Header::parse_bytes(&b1_bytes)?;
            consumed_raw_keys.insert(b1_key);
            vram_weight_bytes += b1_bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&b1_bytes)?);

            let (buf2_header, weight_buf2) = if fmt.uses_buffer2() {
                let b2_key = format!("{logical_name}.weight_buf2_u32");
                if parsed.raw_entries.contains_key(&b2_key) {
                    let b2_bytes = parsed.read_raw_bytes(&b2_key)?;
                    let b2_hdr = Buffer2Header::parse_bytes(&b2_bytes)?;
                    consumed_raw_keys.insert(b2_key);
                    vram_weight_bytes += b2_bytes.len() as u64;
                    let b2_dev = Arc::new(ctx.alloc_and_upload_device(&b2_bytes)?);
                    (Some(b2_hdr), Some(b2_dev))
                } else {
                    (None, None)
                }
            } else {
                (None, None)
            };

            let shift_owner = desc
                .shared_column_shift_ref
                .as_deref()
                .unwrap_or(logical_name.as_str());
            let column_shift_buf = shared_column_shifts.get(shift_owner).cloned();

            weights.insert(
                logical_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: logical_name.clone(),
                    format_id: fmt,
                    orig_dtype: desc.orig_dtype.clone(),
                    orig_shape: desc.orig_shape.clone(),
                    buf1_header: Some(b1_header),
                    buf2_header,
                    weight_buf1,
                    weight_buf2,
                    column_shift_buf,
                    paired_perm_group: desc.paired_perm_group.clone(),
                }),
            );
        }

        // 3. Load all remaining verbatim Passthrough tensors (norms, biases, native baseline weights),
        //    strictly skipping verify-only *.verify_inv_perm_u16 and already-loaded companion tensors.
        //    For unmodified native split-2D MoE checkpoints (`<prefix>.experts.<e>.<role>.weight`),
        //    upload each expert's unmodified raw BF16 bytes contiguously into ONE 3D [E, M, K]
        //    FormatId::Passthrough VRAM buffer (`0` extra VRAM, `0` repacking, `D-04`).
        let mut native_moe_groups: std::collections::BTreeMap<
            (String, String),
            std::collections::BTreeMap<usize, String>,
        > = std::collections::BTreeMap::new();
        for (raw_key, entry) in &parsed.raw_entries {
            if consumed_raw_keys.contains(raw_key)
                || entry.dtype != "BF16"
                || entry.shape.len() != 2
            {
                continue;
            }
            if let Some(pos) = raw_key.find(".experts.") {
                let prefix = &raw_key[..pos];
                let rest = &raw_key[pos + ".experts.".len()..];
                let parts: Vec<&str> = rest.split('.').collect();
                if parts.len() == 3 && parts[2] == "weight" {
                    if let Ok(e_idx) = parts[0].parse::<usize>() {
                        native_moe_groups
                            .entry((prefix.to_string(), parts[1].to_string()))
                            .or_default()
                            .insert(e_idx, raw_key.clone());
                    }
                }
            }
        }
        for ((prefix, role), exp_map) in native_moe_groups {
            let e_cnt = exp_map.len();
            if e_cnt < 2 {
                continue;
            }
            let mut ordered_keys = Vec::with_capacity(e_cnt);
            let mut expected_shape: Option<[usize; 2]> = None;
            let mut valid = true;
            for e in 0..e_cnt {
                let Some(k) = exp_map.get(&e) else {
                    valid = false;
                    break;
                };
                let sh = &parsed.raw_entries[k].shape;
                match expected_shape {
                    None => expected_shape = Some([sh[0], sh[1]]),
                    Some(exp) if exp != [sh[0], sh[1]] => {
                        valid = false;
                        break;
                    }
                    _ => {}
                }
                ordered_keys.push(k.clone());
            }
            if !valid {
                continue;
            }
            let [m, k] = expected_shape.unwrap();
            let expert_bytes = m * k * 2;
            let total_bytes = e_cnt * expert_bytes;
            let slab_buf = ctx.allocator.alloc_device_buffer(total_bytes.max(NEXTGEN_TENSOR_ALIGN_BYTES))?;
            for (e, raw_key) in ordered_keys.iter().enumerate() {
                let bytes = parsed.read_raw_bytes(raw_key)?;
                ctx.upload_into_device(&slab_buf, (e * expert_bytes) as u64, &bytes)?;
                consumed_raw_keys.insert(raw_key.clone());
            }
            vram_weight_bytes += total_bytes as u64;
            let slab_name = format!("{prefix}.{role}.native_3d_passthrough");
            weights.insert(
                slab_name.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: slab_name,
                    format_id: FormatId::Passthrough,
                    orig_dtype: "BF16".to_string(),
                    orig_shape: vec![e_cnt, m, k],
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1: Arc::new(slab_buf),
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }

        for (raw_key, entry) in &parsed.raw_entries {
            if consumed_raw_keys.contains(raw_key)
                || raw_key.ends_with(".verify_inv_perm_u16")
                || raw_key.ends_with(".column_shift_u32")
                || raw_key.ends_with(".weight_buf1_u32")
                || raw_key.ends_with(".weight_buf2_u32")
                || raw_key.ends_with(".lm_head_fiber_perm_u32")
                || raw_key.ends_with(".row_residual_norm_ceil_u16")
                || raw_key.ends_with(".row_max_anchor_exp_u8")
            {
                continue;
            }
            let bytes = parsed.read_raw_bytes(raw_key)?;
            vram_weight_bytes += bytes.len() as u64;
            let weight_buf1 = Arc::new(ctx.alloc_and_upload_device(&bytes)?);
            weights.insert(
                raw_key.clone(),
                Arc::new(LoadedNextGenWeight {
                    logical_name: raw_key.clone(),
                    format_id: FormatId::Passthrough,
                    orig_dtype: entry.dtype.clone(),
                    orig_shape: entry.shape.clone(),
                    buf1_header: None,
                    buf2_header: None,
                    weight_buf1,
                    weight_buf2: None,
                    column_shift_buf: None,
                    paired_perm_group: None,
                }),
            );
        }

        // 4. Bind tied tensors (e.g. lm_head.weight -> model.embed_tokens.weight) with 0 duplicate VRAM.
        for (logical_name, desc) in tied_pending {
            let target_ref = desc.tied_target_ref.as_deref().unwrap_or_default();
            let target = weights.get(target_ref).cloned().ok_or_else(|| {
                format!("tied tensor '{logical_name}' references missing target '{target_ref}'")
            })?;
            weights.insert(logical_name, target);
        }

        // 5. Upload optional `lm_head` `MatrixBlockFibers` / `FlashProve` sidecar tables once at load time (`0` D2H).
        let mut upload_optional_lm_head_sidecar =
            |suffix: &str| -> Result<Option<Arc<VulkanDeviceBuffer>>, String> {
                let candidate_key = parsed
                    .raw_entries
                    .keys()
                    .find(|name| name.ends_with(suffix))
                    .cloned();
                let Some(key) = candidate_key else {
                    return Ok(None);
                };
                let bytes = parsed.read_raw_bytes(&key)?;
                vram_weight_bytes += bytes.len() as u64;
                let device_buf = ctx.alloc_and_upload_device(&bytes)?;
                Ok(Some(Arc::new(device_buf)))
            };
        let lm_head_fiber_perm_buf = upload_optional_lm_head_sidecar(".lm_head_fiber_perm_u32")?;
        let lm_head_residual_norm_ceil_buf =
            upload_optional_lm_head_sidecar(".row_residual_norm_ceil_u16")?;
        let lm_head_max_anchor_exp_buf =
            upload_optional_lm_head_sidecar(".row_max_anchor_exp_u8")?;

        Ok(Self {
            is_nextgen_quantized: parsed.is_nextgen_quantized,
            speculative_mode: parsed.speculative_mode,
            total_file_bytes: parsed.total_file_bytes,
            vram_weight_bytes,
            weights,
            shared_column_shifts,
            lm_head_fiber_perm_buf,
            lm_head_residual_norm_ceil_buf,
            lm_head_max_anchor_exp_buf,
        })
    }
}

fn discover_safetensors_shards(model_path: &Path) -> Result<Vec<PathBuf>, String> {
    if model_path.is_file() {
        return Ok(vec![model_path.to_path_buf()]);
    }
    if !model_path.is_dir() {
        return Err(format!("model path does not exist: {}", model_path.display()));
    }
    let index_path = model_path.join("model.safetensors.index.json");
    if index_path.is_file() {
        let text = std::fs::read_to_string(&index_path)
            .map_err(|e| format!("failed reading {}: {e}", index_path.display()))?;
        let val: serde_json::Value = serde_json::from_str(&text)
            .map_err(|e| format!("invalid {}: {e}", index_path.display()))?;
        let mut unique = std::collections::BTreeSet::new();
        if let Some(map) = val.get("weight_map").and_then(|v| v.as_object()) {
            for shard in map.values().filter_map(|v| v.as_str()) {
                unique.insert(model_path.join(shard));
            }
        }
        if !unique.is_empty() {
            return Ok(unique.into_iter().collect());
        }
    }
    let single = model_path.join("model.safetensors");
    if single.is_file() {
        return Ok(vec![single]);
    }
    let mut shards: Vec<PathBuf> = std::fs::read_dir(model_path)
        .map_err(|e| format!("failed reading dir {}: {e}", model_path.display()))?
        .filter_map(|e| e.ok().map(|entry| entry.path()))
        .filter(|p| p.extension().and_then(|s| s.to_str()) == Some("safetensors"))
        .collect();
    shards.sort();
    if shards.is_empty() {
        return Err(format!(
            "no .safetensors files found in {}",
            model_path.display()
        ));
    }
    Ok(shards)
}

/// Check whether `>= 2` sibling `Buffer1Header`s satisfy the exact Lean-proved row-stacking
/// preconditions (`wave111_sibling_row_stacking_bijection_exact`): identical `format_id`,
/// `orig_k`, `csr_chunk_count`, layout flags, `num_experts == 1`, `orig_m % 16 == 0`, and no
/// `IS_MOE_3D` / `HAS_FUNNEL_NORMS` flags.
pub fn can_row_stack_headers(headers: &[Buffer1Header]) -> bool {
    if headers.len() < 2 {
        return false;
    }
    let h0 = headers[0];
    if h0.num_experts != 1 || h0.orig_m == 0 || h0.orig_m % 16 != 0 {
        return false;
    }
    if (h0.flags & (BUF1_FLAG_IS_MOE_3D | BUF1_FLAG_HAS_FUNNEL_NORMS)) != 0 {
        return false;
    }
    if h0.is_subtractive_seven_octave()
        && (h0.flags
            & (BUF1_FLAG_HAS_NON_PRIMARY_MODES | BUF1_FLAG_HAS_NONFINITE | BUF1_FLAG_RAGGED_ZERO_PAD))
            != 0
    {
        return false;
    }
    let layout_mask = !(BUF1_FLAG_FITS_STICKY_I32
        | BUF1_FLAG_HAS_ROW_CSR
        | BUF1_FLAG_BUF2_HAS_TAIL_CSR
        | BUF1_FLAG_HAS_DEEP_BANDS);
    let layout0 = h0.flags & layout_mask;
    let mut sum_m: u32 = h0.orig_m;
    let mut sum_tiles: u32 = h0.total_tiles;
    let mut sum_csr: u32 = h0.n_csr_entries;
    for h in &headers[1..] {
        if h.format_id != h0.format_id
            || h.orig_k != h0.orig_k
            || h.num_experts != 1
            || h.csr_chunk_count != h0.csr_chunk_count
            || h.orig_m == 0
            || h.orig_m % 16 != 0
            || (h.flags & layout_mask) != layout0
        {
            return false;
        }
        let Some(nm) = sum_m.checked_add(h.orig_m) else {
            return false;
        };
        let Some(nt) = sum_tiles.checked_add(h.total_tiles) else {
            return false;
        };
        let Some(nc) = sum_csr.checked_add(h.n_csr_entries) else {
            return false;
        };
        sum_m = nm;
        sum_tiles = nt;
        sum_csr = nc;
    }
    true
}

/// Concatenate `>= 2` compatible sibling `(weight_buf1_bytes, Option<weight_buf2_bytes>)`
/// payloads along the output row axis `M` (`M_total = sum(M_i)`), preserving every tile's
/// internal bitstream verbatim and shifting `tile_off_u32` and `Row-CSR` pointers exactly
/// (`wave111_sibling_row_stacking_bijection_exact`, `0` float ops, `0` tile re-encoding).
#[allow(clippy::type_complexity)]
pub fn stack_sibling_weight_buffers(
    siblings: &[(&[u8], Option<&[u8]>)],
) -> Result<(Buffer1Header, Vec<u8>, Option<(Buffer2Header, Vec<u8>)>), String> {
    if siblings.len() < 2 {
        return Err("stack_sibling_weight_buffers requires at least 2 siblings".to_string());
    }
    let mut hdr1s: Vec<Buffer1Header> = Vec::with_capacity(siblings.len());
    let mut b1_words_list: Vec<Vec<u32>> = Vec::with_capacity(siblings.len());
    let mut b2_list: Vec<Option<(Buffer2Header, Vec<u32>)>> = Vec::with_capacity(siblings.len());

    for (idx, &(b1_bytes, b2_opt)) in siblings.iter().enumerate() {
        if b1_bytes.len() % 4 != 0 {
            return Err(format!("sibling {idx} weight_buf1 length not 4-byte aligned"));
        }
        let h1 = Buffer1Header::parse_bytes(b1_bytes)?;
        let words1: Vec<u32> = b1_bytes
            .chunks_exact(4)
            .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
            .collect();
        hdr1s.push(h1);
        b1_words_list.push(words1);

        if let Some(b2_bytes) = b2_opt {
            if b2_bytes.len() % 4 != 0 {
                return Err(format!("sibling {idx} weight_buf2 length not 4-byte aligned"));
            }
            let h2 = Buffer2Header::parse_bytes(b2_bytes)?;
            let words2: Vec<u32> = b2_bytes
                .chunks_exact(4)
                .map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                .collect();
            b2_list.push(Some((h2, words2)));
        } else {
            b2_list.push(None);
        }
    }

    if !can_row_stack_headers(&hdr1s) {
        return Err("siblings failed can_row_stack_headers preconditions".to_string());
    }
    let has_b2 = b2_list[0].is_some();
    if !b2_list.iter().all(|b| b.is_some() == has_b2) {
        return Err("inconsistent weight_buf2 presence across siblings".to_string());
    }

    let h0 = hdr1s[0];
    let total_m: u32 = hdr1s.iter().map(|h| h.orig_m).sum();
    let total_tiles: u32 = hdr1s.iter().map(|h| h.total_tiles).sum();
    let total_csr_entries: u32 = hdr1s.iter().map(|h| h.n_csr_entries).sum();
    let fits_sticky_i32 = hdr1s
        .iter()
        .all(|h| (h.flags & BUF1_FLAG_FITS_STICKY_I32) != 0);

    // 1. Merge `tile_off1` and `tiles_data1` verbatim with cumulative word offset `data1_base`.
    let mut stacked_tile_off1: Vec<u32> = Vec::with_capacity(total_tiles as usize + 1);
    let mut stacked_tiles_data1: Vec<u32> = Vec::new();
    let mut data1_base: u32 = 0;

    for (idx, (h1, w1)) in hdr1s.iter().zip(b1_words_list.iter()).enumerate() {
        let to_base = h1.tile_off_word_off as usize;
        let td_base = h1.tiles_data_word_off as usize;
        let n_tiles = h1.total_tiles as usize;
        let orig_to = &w1[to_base..to_base + n_tiles + 1];
        let data_words_len = orig_to[n_tiles] as usize;
        if td_base + data_words_len > w1.len() {
            return Err(format!("sibling {idx} tiles_data1 exceeds buffer bounds"));
        }
        for &off in &orig_to[..n_tiles] {
            let shifted = off
                .checked_add(data1_base)
                .ok_or_else(|| "stacked tile_off1 u32 overflow".to_string())?;
            stacked_tile_off1.push(shifted);
        }
        stacked_tiles_data1.extend_from_slice(&w1[td_base..td_base + data_words_len]);
        data1_base = data1_base
            .checked_add(data_words_len as u32)
            .ok_or_else(|| "stacked tiles_data1 word count overflow".to_string())?;
    }
    stacked_tile_off1.push(data1_base);

    // 2. Merge `Row-CSR` (`csr_rowptr_u32` + `csr_entries_u32`) when any sibling has CSR entries.
    let mut stacked_csr_rowptr: Vec<u32> = Vec::new();
    let mut stacked_csr_entries: Vec<u32> = Vec::new();
    if total_csr_entries > 0 {
        let chunks = h0.csr_chunk_count as usize;
        stacked_csr_rowptr.reserve((total_m as usize) * chunks + 1);
        stacked_csr_entries.reserve(total_csr_entries as usize);
        let mut csr_base: u32 = 0;
        for (idx, (h1, w1)) in hdr1s.iter().zip(b1_words_list.iter()).enumerate() {
            let rp_count = (h1.orig_m as usize) * chunks;
            if h1.n_csr_entries > 0 {
                let rp_base = h1.csr_rowptr_word_off as usize;
                let ent_base = h1.csr_entries_word_off as usize;
                let n_ent = h1.n_csr_entries as usize;
                if rp_base + rp_count + 1 > w1.len() || ent_base + n_ent > w1.len() {
                    return Err(format!("sibling {idx} Row-CSR exceeds buffer bounds"));
                }
                for &rp in &w1[rp_base..rp_base + rp_count] {
                    let shifted = rp
                        .checked_add(csr_base)
                        .ok_or_else(|| "stacked csr_rowptr u32 overflow".to_string())?;
                    stacked_csr_rowptr.push(shifted);
                }
                stacked_csr_entries.extend_from_slice(&w1[ent_base..ent_base + n_ent]);
                csr_base = csr_base
                    .checked_add(h1.n_csr_entries)
                    .ok_or_else(|| "stacked csr_entries count overflow".to_string())?;
            } else {
                stacked_csr_rowptr.resize(stacked_csr_rowptr.len() + rp_count, csr_base);
            }
        }
        stacked_csr_rowptr.push(csr_base);
    }

    let hdr1_words = core::mem::size_of::<Buffer1Header>() / 4;
    let tile_off_word_off = hdr1_words as u32;
    let tiles_data_word_off = tile_off_word_off + stacked_tile_off1.len() as u32;
    let mut cursor_words = tiles_data_word_off + stacked_tiles_data1.len() as u32;
    let (csr_rowptr_word_off, csr_entries_word_off) = if total_csr_entries > 0 {
        let rp_off = cursor_words;
        cursor_words += stacked_csr_rowptr.len() as u32;
        let ent_off = cursor_words;
        cursor_words += stacked_csr_entries.len() as u32;
        (rp_off, ent_off)
    } else {
        (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
    };

    let is_subtractive_seven_octave = h0.is_subtractive_seven_octave();
    let any_buf2_tail_csr = !is_subtractive_seven_octave
        && has_b2
        && b2_list
            .iter()
            .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_tail_csr()));
    let any_deep_bands = is_subtractive_seven_octave
        && has_b2
        && b2_list
            .iter()
            .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_deep_bands()));
    let mut flags = h0.flags
        & !(BUF1_FLAG_FITS_STICKY_I32
            | BUF1_FLAG_HAS_ROW_CSR
            | BUF1_FLAG_BUF2_HAS_TAIL_CSR
            | BUF1_FLAG_HAS_DEEP_BANDS);
    if fits_sticky_i32 {
        flags |= BUF1_FLAG_FITS_STICKY_I32;
    }
    if total_csr_entries > 0 {
        flags |= BUF1_FLAG_HAS_ROW_CSR;
    }
    if any_buf2_tail_csr {
        flags |= BUF1_FLAG_BUF2_HAS_TAIL_CSR;
    }
    if any_deep_bands {
        flags |= BUF1_FLAG_HAS_DEEP_BANDS;
    }

    let stacked_hdr1 = Buffer1Header {
        magic_u32: BUFFER1_MAGIC_U32,
        format_id: h0.format_id,
        flags,
        orig_m: total_m,
        orig_k: h0.orig_k,
        num_experts: 1,
        tile_off_word_off,
        tiles_data_word_off,
        csr_rowptr_word_off,
        csr_entries_word_off,
        expert_desc_word_off: WORD_OFFSET_ABSENT,
        funnel_norms_word_off: WORD_OFFSET_ABSENT,
        csr_chunk_count: h0.csr_chunk_count,
        n_csr_entries: total_csr_entries,
        total_tiles,
        reserved_zero: 0,
    };

    let mut buf1_bytes = Vec::with_capacity((cursor_words as usize + 2) * 4);
    buf1_bytes.extend_from_slice(bytemuck::bytes_of(&stacked_hdr1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tile_off1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tiles_data1));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_csr_rowptr));
    buf1_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_csr_entries));
    buf1_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 0
    buf1_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 1 (+8 B guard)
    stacked_hdr1.validate(buf1_bytes.len() / 4)?;

    // 3. Merge optional `weight_buf2_u32` (Mode-A split Plane-B) verbatim.
    let stacked_b2 = if has_b2 {
        let mut stacked_tile_off2: Vec<u32> = Vec::with_capacity(total_tiles as usize + 1);
        let mut stacked_tiles_data2: Vec<u32> = Vec::new();
        let mut data2_base: u32 = 0;
        for (idx, (h1, b2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
            let (h2, w2) = b2_opt.as_ref().unwrap();
            let to_base = h2.tile_off_word_off as usize;
            let td_base = h2.tiles_data_word_off as usize;
            let n_tiles = h1.total_tiles as usize;
            if to_base + n_tiles + 1 > w2.len() {
                return Err(format!("sibling {idx} tile_off2 exceeds buffer bounds"));
            }
            let orig_to = &w2[to_base..to_base + n_tiles + 1];
            let data_words_len = orig_to[n_tiles] as usize;
            if td_base + data_words_len > w2.len() {
                return Err(format!("sibling {idx} tiles_data2 exceeds buffer bounds"));
            }
            for &off in &orig_to[..n_tiles] {
                let shifted = off
                    .checked_add(data2_base)
                    .ok_or_else(|| "stacked tile_off2 u32 overflow".to_string())?;
                stacked_tile_off2.push(shifted);
            }
            stacked_tiles_data2.extend_from_slice(&w2[td_base..td_base + data_words_len]);
            data2_base = data2_base
                .checked_add(data_words_len as u32)
                .ok_or_else(|| "stacked tiles_data2 word count overflow".to_string())?;
        }
        stacked_tile_off2.push(data2_base);

        // Merge optional `Buffer 2` `Tail-CSR`:
        // - `BitNest-1R` (`BUF1_FLAG_BITNEST_1R`): `16b` tile-local `Tail-CSR` where `word[4]` is
        //   `tail16_row_ptr_word_off` (`M + 1` u16-entry indices), `word[5]` is overloaded as
        //   `tail16_blk_cnt_word_off` (`M * ceil(num_blk64 / 8)` u32s), followed immediately by
        //   packed `tail16_entries_u16` (`2 x u16` per `u32`).
        // - Legacy Mode-A (`e84e768`): chunked `32b` `Tail-CSR` (`M * csr_chunk_count + 1` rowptr + u32 entries).
        let is_bitnest_1r = (h0.flags & BUF1_FLAG_BITNEST_1R) != 0;
        let any_tail_csr = !is_subtractive_seven_octave
            && b2_list
                .iter()
                .any(|opt| opt.as_ref().is_some_and(|(header2, _)| header2.has_tail_csr()));
        let mut stacked_tail_csr_rowptr: Vec<u32> = Vec::new();
        let mut stacked_tail16_blk_cnt: Vec<u32> = Vec::new();
        let mut stacked_tail_csr_entries: Vec<u32> = Vec::new();
        let mut tail_csr_base: u32 = 0;
        if any_deep_bands {
            // Merge `SubtractiveSevenOctave` per-row-tile deep-band directories (`2 u32` per row tile:
            // `[first_group_word_off, total_groups]`) and concatenated group payloads.
            // Preserve the +2 `0u` sentinel words between `tiles_data2` and `deep_bands_dir`.
            stacked_tiles_data2.push(0u32);
            stacked_tiles_data2.push(0u32);
            let total_row_tiles = (total_m as usize).div_ceil(16);
            let hdr2_words_preview = (core::mem::size_of::<Buffer2Header>() / 4) as u32;
            let b2_dir_word_off = hdr2_words_preview
                + stacked_tile_off2.len() as u32
                + stacked_tiles_data2.len() as u32;
            let b2_groups_word_off = b2_dir_word_off + (total_row_tiles as u32) * 2;
            stacked_tail_csr_rowptr.reserve(total_row_tiles * 2);
            let mut groups_rel_cursor: u32 = 0;
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let sibling_row_tiles = (header1.orig_m as usize).div_ceil(16);
                if header2.has_deep_bands() {
                    let dir_base = header2.deep_bands_dir_word_off() as usize;
                    let groups_base = header2.deep_bands_groups_word_off() as usize;
                    let groups_end = words2.len().saturating_sub(1);
                    if dir_base + sibling_row_tiles * 2 > words2.len() || groups_base > groups_end {
                        return Err(format!(
                            "sibling {idx} SubtractiveSevenOctave deep-band offsets exceed buffer bounds"
                        ));
                    }
                    for row_tile in 0..sibling_row_tiles {
                        let orig_first_off = words2[dir_base + row_tile * 2];
                        let total_groups = words2[dir_base + row_tile * 2 + 1];
                        if total_groups == 0 {
                            stacked_tail_csr_rowptr.push(0u32);
                            stacked_tail_csr_rowptr.push(0u32);
                        } else {
                            let rel_off = orig_first_off
                                .checked_sub(groups_base as u32)
                                .ok_or_else(|| {
                                    format!(
                                        "sibling {idx} deep-band first_group_word_off ({orig_first_off}) < groups_base ({groups_base})"
                                    )
                                })?;
                            let shifted_abs = b2_groups_word_off
                                .checked_add(groups_rel_cursor)
                                .and_then(|v| v.checked_add(rel_off))
                                .ok_or_else(|| "stacked deep-band group word offset overflow".to_string())?;
                            stacked_tail_csr_rowptr.push(shifted_abs);
                            stacked_tail_csr_rowptr.push(total_groups);
                        }
                    }
                    let sibling_groups_words = &words2[groups_base..groups_end];
                    stacked_tail_csr_entries.extend_from_slice(sibling_groups_words);
                    groups_rel_cursor = groups_rel_cursor
                        .checked_add(sibling_groups_words.len() as u32)
                        .ok_or_else(|| "stacked deep-band groups length overflow".to_string())?;
                } else {
                    for _ in 0..sibling_row_tiles {
                        stacked_tail_csr_rowptr.push(0u32);
                        stacked_tail_csr_rowptr.push(0u32);
                    }
                }
            }
            tail_csr_base = groups_rel_cursor.max(1);
        } else if any_tail_csr && is_bitnest_1r {
            let num_blk64 = h0.orig_k.div_ceil(64).max(1) as usize;
            let blk_cnt_words_per_row = num_blk64.div_ceil(8);
            stacked_tail_csr_rowptr.reserve(total_m as usize + 1);
            stacked_tail16_blk_cnt.reserve((total_m as usize) * blk_cnt_words_per_row);
            let mut stacked_tail16_u16: Vec<u16> = Vec::new();
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let sibling_rows = header1.orig_m as usize;
                let sibling_blk_cnt_words = sibling_rows * blk_cnt_words_per_row;
                if header2.has_tail_csr() {
                    let rowptr_base = header2.tail_csr_rowptr_word_off as usize;
                    let blk_cnt_base = header2.tail_csr_entries_word_off as usize;
                    let entries_base = blk_cnt_base + sibling_blk_cnt_words;
                    if rowptr_base + sibling_rows + 1 > words2.len()
                        || entries_base > words2.len()
                    {
                        return Err(format!(
                            "sibling {idx} BitNest-1R Tail-CSR rowptr/blk_cnt exceeds buffer bounds"
                        ));
                    }
                    let sibling_u16_count = words2[rowptr_base + sibling_rows] as usize;
                    let sibling_entry_words = sibling_u16_count.div_ceil(2);
                    if entries_base + sibling_entry_words > words2.len() {
                        return Err(format!(
                            "sibling {idx} BitNest-1R Tail-CSR entries exceed buffer bounds"
                        ));
                    }
                    for &rowptr_val in &words2[rowptr_base..rowptr_base + sibling_rows] {
                        let shifted = rowptr_val
                            .checked_add(tail_csr_base)
                            .ok_or_else(|| "stacked tail16_row_ptr u32 overflow".to_string())?;
                        stacked_tail_csr_rowptr.push(shifted);
                    }
                    stacked_tail16_blk_cnt
                        .extend_from_slice(&words2[blk_cnt_base..blk_cnt_base + sibling_blk_cnt_words]);
                    for entry_idx in 0..sibling_u16_count {
                        let packed_word = words2[entries_base + (entry_idx >> 1)];
                        let entry_u16 = ((packed_word >> ((entry_idx & 1) * 16)) & 0xFFFF) as u16;
                        stacked_tail16_u16.push(entry_u16);
                    }
                    tail_csr_base = tail_csr_base
                        .checked_add(sibling_u16_count as u32)
                        .ok_or_else(|| "stacked tail16_entries u16 count overflow".to_string())?;
                } else {
                    stacked_tail_csr_rowptr
                        .resize(stacked_tail_csr_rowptr.len() + sibling_rows, tail_csr_base);
                    stacked_tail16_blk_cnt
                        .resize(stacked_tail16_blk_cnt.len() + sibling_blk_cnt_words, 0u32);
                }
            }
            stacked_tail_csr_rowptr.push(tail_csr_base);
            let packed_words = stacked_tail16_u16.len().div_ceil(2);
            stacked_tail_csr_entries.reserve(packed_words);
            for pair in stacked_tail16_u16.chunks(2) {
                let lo = pair[0] as u32;
                let hi = if pair.len() > 1 { pair[1] as u32 } else { 0u32 };
                stacked_tail_csr_entries.push(lo | (hi << 16));
            }
        } else if any_tail_csr {
            let chunk_count = h0.csr_chunk_count as usize;
            stacked_tail_csr_rowptr.reserve((total_m as usize) * chunk_count + 1);
            for (idx, (header1, buf2_opt)) in hdr1s.iter().zip(b2_list.iter()).enumerate() {
                let (header2, words2) = buf2_opt.as_ref().unwrap();
                let rowptr_count = (header1.orig_m as usize) * chunk_count;
                if header2.has_tail_csr() {
                    let rowptr_base = header2.tail_csr_rowptr_word_off as usize;
                    let entries_base = header2.tail_csr_entries_word_off as usize;
                    if rowptr_base + rowptr_count + 1 > words2.len() {
                        return Err(format!("sibling {idx} Tail-CSR rowptr exceeds buffer bounds"));
                    }
                    let sibling_tail_entries = words2[rowptr_base + rowptr_count] as usize;
                    if entries_base + sibling_tail_entries > words2.len() {
                        return Err(format!("sibling {idx} Tail-CSR entries exceed buffer bounds"));
                    }
                    for &rowptr_val in &words2[rowptr_base..rowptr_base + rowptr_count] {
                        let shifted = rowptr_val
                            .checked_add(tail_csr_base)
                            .ok_or_else(|| "stacked tail_csr_rowptr u32 overflow".to_string())?;
                        stacked_tail_csr_rowptr.push(shifted);
                    }
                    stacked_tail_csr_entries
                        .extend_from_slice(&words2[entries_base..entries_base + sibling_tail_entries]);
                    tail_csr_base = tail_csr_base
                        .checked_add(sibling_tail_entries as u32)
                        .ok_or_else(|| "stacked tail_csr_entries count overflow".to_string())?;
                } else {
                    stacked_tail_csr_rowptr
                        .resize(stacked_tail_csr_rowptr.len() + rowptr_count, tail_csr_base);
                }
            }
            stacked_tail_csr_rowptr.push(tail_csr_base);
        }

        let hdr2_words = core::mem::size_of::<Buffer2Header>() / 4;
        let b2_to_off = hdr2_words as u32;
        let b2_td_off = b2_to_off + stacked_tile_off2.len() as u32;
        let mut buf2_cursor_words = b2_td_off + stacked_tiles_data2.len() as u32;
        let (tail_csr_rowptr_word_off, tail_csr_entries_word_off) = if tail_csr_base > 0 {
            let rowptr_off = buf2_cursor_words;
            buf2_cursor_words += stacked_tail_csr_rowptr.len() as u32;
            let second_off = buf2_cursor_words;
            buf2_cursor_words += stacked_tail16_blk_cnt.len() as u32;
            buf2_cursor_words += stacked_tail_csr_entries.len() as u32;
            (rowptr_off, second_off)
        } else {
            stacked_tail_csr_rowptr.clear();
            stacked_tail16_blk_cnt.clear();
            stacked_tail_csr_entries.clear();
            (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
        };
        let stacked_hdr2 = Buffer2Header {
            magic_u32: BUFFER2_MAGIC_U32,
            format_id: h0.format_id,
            tile_off_word_off: b2_to_off,
            tiles_data_word_off: b2_td_off,
            tail_csr_rowptr_word_off,
            tail_csr_entries_word_off,
        };
        let mut buf2_bytes = Vec::with_capacity((buf2_cursor_words as usize + 2) * 4);
        buf2_bytes.extend_from_slice(bytemuck::bytes_of(&stacked_hdr2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tile_off2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tiles_data2));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail_csr_rowptr));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail16_blk_cnt));
        buf2_bytes.extend_from_slice(bytemuck::cast_slice(&stacked_tail_csr_entries));
        buf2_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 0
        buf2_bytes.extend_from_slice(&0u32.to_le_bytes()); // buffer-end sentinel word 1 (+8 B guard)
        let parsed_h2 = Buffer2Header::parse_bytes(&buf2_bytes)?;
        Some((parsed_h2, buf2_bytes))
    } else {
        None
    };

    Ok((stacked_hdr1, buf1_bytes, stacked_b2))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next_gen_runtime::abi::{BUF1_FLAG_BUF2_HAS_TAIL_CSR, BUF1_FLAG_USE_SWAR_4LANE};

    #[test]
    fn test_stack_sibling_weight_buffers_merges_buf2_tail_csr() {
        let make_sibling = |tail_entries_row0: &[u32]| -> (Vec<u8>, Vec<u8>) {
            let hdr1_words = (core::mem::size_of::<Buffer1Header>() / 4) as u32;
            let header1 = Buffer1Header {
                magic_u32: BUFFER1_MAGIC_U32,
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft as u32,
                flags: BUF1_FLAG_USE_SWAR_4LANE | BUF1_FLAG_BUF2_HAS_TAIL_CSR,
                orig_m: 16,
                orig_k: 64,
                num_experts: 1,
                tile_off_word_off: hdr1_words,
                tiles_data_word_off: hdr1_words + 2,
                csr_rowptr_word_off: WORD_OFFSET_ABSENT,
                csr_entries_word_off: WORD_OFFSET_ABSENT,
                expert_desc_word_off: WORD_OFFSET_ABSENT,
                funnel_norms_word_off: WORD_OFFSET_ABSENT,
                csr_chunk_count: 1,
                n_csr_entries: 0,
                total_tiles: 1,
                reserved_zero: 0,
            };
            let mut buf1_bytes = Vec::new();
            buf1_bytes.extend_from_slice(bytemuck::bytes_of(&header1));
            buf1_bytes.extend_from_slice(bytemuck::cast_slice(&[0u32, 1u32, 0xCAFE_BABEu32, 0u32]));

            let hdr2_words = (core::mem::size_of::<Buffer2Header>() / 4) as u32;
            let tile_off2 = [0u32, 1u32];
            let tiles_data2 = [0x1234_5678u32];
            let b2_to_off = hdr2_words;
            let b2_td_off = b2_to_off + tile_off2.len() as u32;
            let mut tail_rowptr = vec![0u32; 17];
            for slot in &mut tail_rowptr[1..] {
                *slot = tail_entries_row0.len() as u32;
            }
            let (tail_rp_off, tail_ent_off) = if tail_entries_row0.is_empty() {
                (WORD_OFFSET_ABSENT, WORD_OFFSET_ABSENT)
            } else {
                let rowptr_off = b2_td_off + tiles_data2.len() as u32;
                let entries_off = rowptr_off + tail_rowptr.len() as u32;
                (rowptr_off, entries_off)
            };
            let header2 = Buffer2Header {
                magic_u32: BUFFER2_MAGIC_U32,
                format_id: FormatId::Bf16ChainedPopcount12OctSplitDraft as u32,
                tile_off_word_off: b2_to_off,
                tiles_data_word_off: b2_td_off,
                tail_csr_rowptr_word_off: tail_rp_off,
                tail_csr_entries_word_off: tail_ent_off,
            };
            let mut buf2_bytes = Vec::new();
            buf2_bytes.extend_from_slice(bytemuck::bytes_of(&header2));
            buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tile_off2));
            buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tiles_data2));
            if !tail_entries_row0.is_empty() {
                buf2_bytes.extend_from_slice(bytemuck::cast_slice(&tail_rowptr));
                buf2_bytes.extend_from_slice(bytemuck::cast_slice(tail_entries_row0));
            }
            buf2_bytes.extend_from_slice(&0u32.to_le_bytes());
            (buf1_bytes, buf2_bytes)
        };

        let (sib0_b1, sib0_b2) = make_sibling(&[0x0001_3F80u32, 0x0002_BF80u32]);
        let (sib1_b1, sib1_b2) = make_sibling(&[0x0005_4000u32]);
        let (stacked_h1, _stacked_b1, stacked_b2_opt) = stack_sibling_weight_buffers(&[
            (sib0_b1.as_slice(), Some(sib0_b2.as_slice())),
            (sib1_b1.as_slice(), Some(sib1_b2.as_slice())),
        ])
        .expect("stack siblings with Buffer 2 Tail-CSR");
        assert_eq!(stacked_h1.orig_m, 32);
        assert_ne!(stacked_h1.flags & BUF1_FLAG_BUF2_HAS_TAIL_CSR, 0);
        let (stacked_h2, stacked_b2_bytes) = stacked_b2_opt.expect("stacked buf2 present");
        assert_eq!(stacked_h2.tile_off_word_off, 6);
        assert!(stacked_h2.has_tail_csr());
        let words2: &[u32] = bytemuck::cast_slice(&stacked_b2_bytes);
        let rowptr_start = stacked_h2.tail_csr_rowptr_word_off as usize;
        let entries_start = stacked_h2.tail_csr_entries_word_off as usize;
        assert_eq!(words2[rowptr_start], 0);
        assert_eq!(words2[rowptr_start + 1], 2);
        assert_eq!(words2[rowptr_start + 16], 2);
        assert_eq!(words2[rowptr_start + 17], 3);
        assert_eq!(words2[rowptr_start + 32], 3);
        assert_eq!(
            &words2[entries_start..entries_start + 3],
            &[0x0001_3F80u32, 0x0002_BF80u32, 0x0005_4000u32]
        );
    }
}
