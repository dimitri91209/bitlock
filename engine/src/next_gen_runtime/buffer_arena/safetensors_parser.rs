// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! `.safetensors` shard discovery, JSON metadata header parser, and raw byte reader
//! (`engine/src/next_gen_runtime/buffer_arena/safetensors_parser.rs`).
//!
//! Used by: `crate::next_gen_runtime::buffer_arena::checkpoint_loader`, `crate::next_gen_runtime::qwen4_hybrid_moe`.
//! Calls: `std::fs`, `serde_json`.

use super::{NextGenTensorDescriptor, ParsedSafetensorsCheckpoint, RawTensorEntry};
use crate::next_gen_runtime::abi::NEXTGEN_TENSOR_ALIGN_BYTES;
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};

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

    pub(crate) fn read_raw_bytes(&self, key: &str) -> Result<Vec<u8>, String> {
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

