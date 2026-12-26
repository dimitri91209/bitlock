// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Strict `256 B`-aligned `.safetensors` reader and writer for `lossless_dyadic_integer_v1`.
//!
//! Guarantees:
//! - `(8 + header_len_u64) % 256 == 0` via trailing ASCII space (`0x20`) padding in JSON header.
//! - Every tensor's `data_offsets[0] % 256 == 0` for zero-copy `VkBuffer` alignment.
//! - Preserves arbitrary original `"__metadata__"` keys while writing `"codec_schema_version"`,
//!   `"codec_family"`, `"speculative_mode"`, and `"tensor_descriptors_json"`.
//! - Pure Rust `std` + `crate::common::positioned_io` (`0` `libc::mmap`, `0` Unix-only imports).
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `nvfp4_e2m1_delta4_scales`, `next_gen_runtime`.
//! Calls: `binary_format::{align_up_256, SAFETENSORS_ALIGN_BYTES}`, `crate::common::positioned_io`.

use crate::common::positioned_io::read_exact_at;
use crate::next_gen_codec::binary_format::{align_up_256, SAFETENSORS_ALIGN_BYTES};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufReader, BufWriter, Read, Write};
use std::path::{Path, PathBuf};

/// One parsed tensor entry from a `.safetensors` header.
#[derive(Debug, Clone)]
pub struct SafetensorMeta {
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data_offsets: [usize; 2],
}

/// Lightweight header-only `.safetensors` index (reads only the JSON header;
/// fetches individual tensor payloads on demand via file seek with `0` full-shard load).
#[derive(Debug, Clone)]
pub struct SafetensorsHeaderIndex {
    pub path: PathBuf,
    pub file_len: usize,
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorMeta>,
    pub payload_offset: usize,
}

impl SafetensorsHeaderIndex {
    /// Parse only the `8 B` length prefix + UTF-8 JSON header of a `.safetensors` file.
    pub fn open_header_only(path: &Path) -> Result<Self, String> {
        let mut file = File::open(path)
            .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?
            .len() as usize;
        if file_len < 8 {
            return Err(format!(
                "Safetensors file {} shorter than 8-byte header length",
                path.display()
            ));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf)
            .map_err(|e| format!("Failed to read header len {}: {}", path.display(), e))?;
        let header_len = u64::from_le_bytes(len_buf) as usize;
        let payload_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "Safetensors header length overflow".to_string())?;
        if payload_offset > file_len {
            return Err(format!(
                "Safetensors header length {} exceeds file size {} in {}",
                header_len,
                file_len,
                path.display()
            ));
        }
        let mut header_bytes = vec![0u8; header_len];
        file.read_exact(&mut header_bytes)
            .map_err(|e| format!("Failed to read header {}: {}", path.display(), e))?;
        let (metadata, tensors) =
            parse_safetensors_header_json(&header_bytes, file_len - payload_offset)?;
        Ok(Self {
            path: path.to_path_buf(),
            file_len,
            metadata,
            tensors,
            payload_offset,
        })
    }

    /// Read a single tensor's raw bytes on demand via OS-agnostic positioned I/O (`0` full-shard load).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", name, self.path.display()))?;
        let len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut buf = vec![0u8; len];
        self.read_tensor_range_at(name, 0, &mut buf)?;
        Ok(buf)
    }

    /// Read a slice `[rel_offset .. rel_offset + dst.len())` of one tensor via positioned I/O.
    pub fn read_tensor_range_at(
        &self,
        name: &str,
        rel_offset: usize,
        dst: &mut [u8],
    ) -> Result<(), String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", name, self.path.display()))?;
        let tensor_len = meta.data_offsets[1] - meta.data_offsets[0];
        let rel_end = rel_offset
            .checked_add(dst.len())
            .ok_or_else(|| format!("Tensor '{}' range overflow", name))?;
        if rel_end > tensor_len {
            return Err(format!(
                "Tensor '{}' range [{}..{}] exceeds len {}",
                name, rel_offset, rel_end, tensor_len
            ));
        }
        if dst.is_empty() {
            return Ok(());
        }
        let file = File::open(&self.path)
            .map_err(|e| format!("Failed to open {}: {}", self.path.display(), e))?;
        let abs_offset = (self.payload_offset as u64)
            .checked_add(meta.data_offsets[0] as u64)
            .and_then(|v| v.checked_add(rel_offset as u64))
            .ok_or_else(|| format!("Tensor '{}' file offset overflow", name))?;
        read_exact_at(&file, abs_offset, dst).map_err(|e| {
            format!(
                "Failed to read '{}' [{}..{}] from {}: {}",
                name,
                rel_offset,
                rel_end,
                self.path.display(),
                e
            )
        })
    }

    /// Read a slice using an already-opened `File` handle (avoids reopening per expert during streaming).
    pub fn read_tensor_bytes_with_file(&self, file: &File, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", name, self.path.display()))?;
        let len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut buf = vec![0u8; len];
        if len > 0 {
            let abs_offset = (self.payload_offset as u64)
                .checked_add(meta.data_offsets[0] as u64)
                .ok_or_else(|| format!("Tensor '{}' file offset overflow", name))?;
            read_exact_at(file, abs_offset, &mut buf).map_err(|e| {
                format!(
                    "Failed to read '{}' from {}: {}",
                    name,
                    self.path.display(),
                    e
                )
            })?;
        }
        Ok(buf)
    }

    /// Compare two tensors' raw bytes bit-for-bit in `64 KiB` chunks (`0` full-tensor allocation).
    pub fn stream_compare_tensor_bytes(
        &self,
        name: &str,
        other: &SafetensorsHeaderIndex,
        other_name: &str,
    ) -> Result<bool, String> {
        const CHUNK: usize = 64 * 1024;
        let meta_a = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", name, self.path.display()))?;
        let meta_b = other.tensors.get(other_name).ok_or_else(|| {
            format!(
                "Tensor '{}' not found in {}",
                other_name,
                other.path.display()
            )
        })?;
        let len_a = meta_a.data_offsets[1] - meta_a.data_offsets[0];
        let len_b = meta_b.data_offsets[1] - meta_b.data_offsets[0];
        if len_a != len_b {
            return Ok(false);
        }
        let file_a = File::open(&self.path)
            .map_err(|e| format!("Failed to open {}: {}", self.path.display(), e))?;
        let file_b = File::open(&other.path)
            .map_err(|e| format!("Failed to open {}: {}", other.path.display(), e))?;
        let base_a = (self.payload_offset as u64) + (meta_a.data_offsets[0] as u64);
        let base_b = (other.payload_offset as u64) + (meta_b.data_offsets[0] as u64);
        let mut buf_a = vec![0u8; CHUNK.min(len_a.max(1))];
        let mut buf_b = vec![0u8; CHUNK.min(len_b.max(1))];
        let mut pos = 0usize;
        while pos < len_a {
            let n = (len_a - pos).min(CHUNK);
            read_exact_at(&file_a, base_a + pos as u64, &mut buf_a[..n]).map_err(|e| {
                format!("Failed reading '{}' from {}: {}", name, self.path.display(), e)
            })?;
            read_exact_at(&file_b, base_b + pos as u64, &mut buf_b[..n]).map_err(|e| {
                format!(
                    "Failed reading '{}' from {}: {}",
                    other_name,
                    other.path.display(),
                    e
                )
            })?;
            if buf_a[..n] != buf_b[..n] {
                return Ok(false);
            }
            pos += n;
        }
        Ok(true)
    }
}

fn parse_safetensors_header_json(
    header_bytes: &[u8],
    payload_len: usize,
) -> Result<(BTreeMap<String, String>, BTreeMap<String, SafetensorMeta>), String> {
    let header_str = std::str::from_utf8(header_bytes)
        .map_err(|e| format!("Invalid UTF-8 in safetensors header: {}", e))?;
    let root: Value = serde_json::from_str(header_str)
        .map_err(|e| format!("Invalid JSON in safetensors header: {}", e))?;
    let obj = root
        .as_object()
        .ok_or_else(|| "Safetensors header root is not a JSON object".to_string())?;

    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();

    for (key, val) in obj {
        if key == "__metadata__" {
            if let Some(meta_obj) = val.as_object() {
                for (mk, mv) in meta_obj {
                    if let Some(ms) = mv.as_str() {
                        metadata.insert(mk.clone(), ms.to_string());
                    }
                }
            }
            continue;
        }
        let entry = val
            .as_object()
            .ok_or_else(|| format!("Tensor '{}' header entry is not an object", key))?;
        let dtype = entry
            .get("dtype")
            .and_then(Value::as_str)
            .ok_or_else(|| format!("Tensor '{}' missing string 'dtype'", key))?
            .to_string();
        let shape_arr = entry
            .get("shape")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("Tensor '{}' missing array 'shape'", key))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for dim in shape_arr {
            let d = dim
                .as_u64()
                .ok_or_else(|| format!("Tensor '{}' has non-u64 shape dim", key))?
                as usize;
            shape.push(d);
        }
        let offs_arr = entry
            .get("data_offsets")
            .and_then(Value::as_array)
            .ok_or_else(|| format!("Tensor '{}' missing 'data_offsets'", key))?;
        if offs_arr.len() != 2 {
            return Err(format!("Tensor '{}' data_offsets must have length 2", key));
        }
        let start = offs_arr[0]
            .as_u64()
            .ok_or_else(|| format!("Tensor '{}' start offset not u64", key))?
            as usize;
        let end = offs_arr[1]
            .as_u64()
            .ok_or_else(|| format!("Tensor '{}' end offset not u64", key))?
            as usize;
        if start > end || end > payload_len {
            return Err(format!(
                "Tensor '{}' invalid data_offsets [{}, {}] for payload_len {}",
                key, start, end, payload_len
            ));
        }
        tensors.insert(
            key.clone(),
            SafetensorMeta {
                dtype,
                shape,
                data_offsets: [start, end],
            },
        );
    }

    Ok((metadata, tensors))
}

/// Loaded `.safetensors` file backed by pure-Rust `std` owned bytes
/// (zero `libc::mmap`, zero Unix-only imports), plus optional cross-shard imported tensors.
#[derive(Debug)]
pub struct LoadedSafetensors {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorMeta>,
    pub payload_offset: usize,
    backing: Vec<u8>,
    imported_tensors: BTreeMap<String, Vec<u8>>,
}

impl LoadedSafetensors {
    /// Open and read a `.safetensors` file from disk using pure Rust `std` I/O.
    /// For multi-gigabyte checkpoints use `SafetensorsHeaderIndex` + `StreamingSafetensorsWriter`.
    pub fn open(path: &Path) -> Result<Self, String> {
        let bytes = std::fs::read(path)
            .map_err(|e| format!("Failed to read {}: {}", path.display(), e))?;
        Self::from_bytes(bytes)
    }

    /// Parse a `.safetensors` buffer from owned bytes.
    pub fn from_bytes(raw_file: Vec<u8>) -> Result<Self, String> {
        let slice: &[u8] = &raw_file;
        if slice.len() < 8 {
            return Err("Safetensors file shorter than 8-byte header length".to_string());
        }
        let header_len = u64::from_le_bytes(slice[0..8].try_into().unwrap()) as usize;
        let payload_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| "Safetensors header length overflow".to_string())?;
        if payload_offset > slice.len() {
            return Err(format!(
                "Safetensors header length {} exceeds file size {}",
                header_len,
                slice.len()
            ));
        }
        let (metadata, tensors) = parse_safetensors_header_json(
            &slice[8..payload_offset],
            slice.len() - payload_offset,
        )?;
        Ok(Self {
            metadata,
            tensors,
            payload_offset,
            backing: raw_file,
            imported_tensors: BTreeMap::new(),
        })
    }

    /// Total byte length of the backing `.safetensors` file.
    #[inline]
    pub fn file_len(&self) -> usize {
        self.backing.len()
    }

    /// Borrow the raw little-endian bytes of a tensor (`0` copy).
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8], String> {
        if let Some(imported) = self.imported_tensors.get(name) {
            return Ok(imported.as_slice());
        }
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in safetensors", name))?;
        let start = self.payload_offset + meta.data_offsets[0];
        let end = self.payload_offset + meta.data_offsets[1];
        Ok(&self.backing[start..end])
    }

    /// Remove tensors that were relocated to another shard during cross-shard colocation.
    pub fn remove_tensor(&mut self, name: &str) {
        self.tensors.remove(name);
        self.imported_tensors.remove(name);
    }

    /// Import a tensor's bytes from another shard.
    pub fn import_tensor(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        bytes: &[u8],
    ) {
        let len = bytes.len();
        self.imported_tensors.insert(name.clone(), bytes.to_vec());
        self.tensors.insert(
            name,
            SafetensorMeta {
                dtype,
                shape,
                data_offsets: [0, len],
            },
        );
    }
}

/// Pure-`std` streaming `256 B`-aligned `.safetensors` writer (`0` full-shard RAM buffering).
///
/// Writes `256 B`-aligned tensor payloads sequentially to `<out_path>.body.tmp`, allowing callers
/// to drop every tensor buffer immediately after writing, then prepends the `256 B`-aligned JSON
/// header via `std::io::copy` and removes `<out_path>.body.tmp`.
pub struct StreamingSafetensorsWriter {
    out_path: PathBuf,
    body_tmp_path: PathBuf,
    body_writer: BufWriter<File>,
    cursor: usize,
    entries: Vec<(String, SafetensorMeta)>,
}

impl StreamingSafetensorsWriter {
    /// Open a new streaming writer targeting `out_path`.
    pub fn create(out_path: &Path) -> Result<Self, String> {
        if let Some(parent) = out_path.parent() {
            if !parent.as_os_str().is_empty() {
                std::fs::create_dir_all(parent)
                    .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
            }
        }
        let tmp_name = format!(
            "{}.body.tmp",
            out_path
                .file_name()
                .and_then(|s| s.to_str())
                .unwrap_or("shard")
        );
        let body_tmp_path = out_path.with_file_name(tmp_name);
        let file = File::create(&body_tmp_path)
            .map_err(|e| format!("Failed to create {}: {}", body_tmp_path.display(), e))?;
        Ok(Self {
            out_path: out_path.to_path_buf(),
            body_tmp_path,
            body_writer: BufWriter::with_capacity(4 << 20, file),
            cursor: 0,
            entries: Vec::new(),
        })
    }

    fn write_zeros(&mut self, mut count: usize) -> Result<(), String> {
        let zeros = [0u8; SAFETENSORS_ALIGN_BYTES];
        while count > 0 {
            let chunk = count.min(zeros.len());
            self.body_writer
                .write_all(&zeros[..chunk])
                .map_err(|e| format!("Failed writing alignment pad to {}: {}", self.body_tmp_path.display(), e))?;
            count -= chunk;
        }
        Ok(())
    }

    /// Append one tensor's raw bytes at the next `256 B`-aligned offset.
    pub fn push_tensor(
        &mut self,
        name: String,
        dtype: String,
        shape: Vec<usize>,
        data: &[u8],
    ) -> Result<(), String> {
        let start = align_up_256(self.cursor);
        let end = start
            .checked_add(data.len())
            .ok_or_else(|| format!("Streaming payload overflow on tensor '{}'", name))?;
        if start > self.cursor {
            self.write_zeros(start - self.cursor)?;
        }
        self.body_writer
            .write_all(data)
            .map_err(|e| format!("Failed writing tensor '{}' to {}: {}", name, self.body_tmp_path.display(), e))?;
        self.cursor = end;
        self.entries.push((
            name,
            SafetensorMeta {
                dtype,
                shape,
                data_offsets: [start, end],
            },
        ));
        Ok(())
    }

    /// Copy one tensor directly from a source `SafetensorsHeaderIndex` in `16 MiB` chunks
    /// (`0` full-tensor allocation — ideal for `400 MiB` raw `PLE` parts).
    pub fn push_tensor_from_index(
        &mut self,
        src_index: &SafetensorsHeaderIndex,
        src_file: &File,
        src_name: &str,
        dst_name: String,
    ) -> Result<usize, String> {
        const CHUNK: usize = 16 << 20;
        let meta = src_index
            .tensors
            .get(src_name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", src_name, src_index.path.display()))?;
        let tensor_len = meta.data_offsets[1] - meta.data_offsets[0];
        let start = align_up_256(self.cursor);
        let end = start
            .checked_add(tensor_len)
            .ok_or_else(|| format!("Streaming payload overflow on tensor '{}'", dst_name))?;
        if start > self.cursor {
            self.write_zeros(start - self.cursor)?;
        }
        let abs_base = (src_index.payload_offset as u64)
            .checked_add(meta.data_offsets[0] as u64)
            .ok_or_else(|| format!("Source offset overflow on tensor '{}'", src_name))?;
        let mut buf = vec![0u8; CHUNK.min(tensor_len.max(1))];
        let mut copied = 0usize;
        while copied < tensor_len {
            let n = (tensor_len - copied).min(CHUNK);
            read_exact_at(src_file, abs_base + copied as u64, &mut buf[..n]).map_err(|e| {
                format!("Failed reading '{}' chunk from {}: {}", src_name, src_index.path.display(), e)
            })?;
            self.body_writer
                .write_all(&buf[..n])
                .map_err(|e| format!("Failed writing '{}' chunk to {}: {}", dst_name, self.body_tmp_path.display(), e))?;
            copied += n;
        }
        self.cursor = end;
        self.entries.push((
            dst_name,
            SafetensorMeta {
                dtype: meta.dtype.clone(),
                shape: meta.shape.clone(),
                data_offsets: [start, end],
            },
        ));
        Ok(tensor_len)
    }

    /// Return the tensor map recorded so far (for `model.safetensors.index.json` emission).
    pub fn recorded_names(&self) -> Vec<String> {
        self.entries.iter().map(|(k, _)| k.clone()).collect()
    }

    /// Finalize the `256 B`-aligned `.safetensors` output file and delete `.body.tmp`.
    /// Returns `(total_file_bytes, payload_offset)`.
    pub fn finish(mut self, metadata: &BTreeMap<String, String>) -> Result<(usize, usize), String> {
        let total_payload = align_up_256(self.cursor);
        if total_payload > self.cursor {
            self.write_zeros(total_payload - self.cursor)?;
        }
        self.body_writer
            .flush()
            .map_err(|e| format!("Failed to flush {}: {}", self.body_tmp_path.display(), e))?;
        drop(self.body_writer);

        let mut header_map = Map::new();
        if !metadata.is_empty() {
            let mut meta_val = Map::new();
            for (k, v) in metadata {
                meta_val.insert(k.clone(), Value::String(v.clone()));
            }
            header_map.insert("__metadata__".to_string(), Value::Object(meta_val));
        }
        for (name, meta) in &self.entries {
            if header_map.contains_key(name) {
                let _ = std::fs::remove_file(&self.body_tmp_path);
                return Err(format!("Duplicate output tensor key '{}' in streaming writer", name));
            }
            let mut entry = Map::new();
            entry.insert("dtype".to_string(), Value::String(meta.dtype.clone()));
            entry.insert(
                "shape".to_string(),
                Value::Array(meta.shape.iter().map(|&d| Value::from(d as u64)).collect()),
            );
            entry.insert(
                "data_offsets".to_string(),
                Value::Array(vec![
                    Value::from(meta.data_offsets[0] as u64),
                    Value::from(meta.data_offsets[1] as u64),
                ]),
            );
            header_map.insert(name.clone(), Value::Object(entry));
        }
        let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))
            .map_err(|e| format!("Failed to serialize streaming JSON header: {}", e))?;
        let payload_offset = align_up_256(8 + header_bytes.len());
        header_bytes.resize(payload_offset - 8, b' ');
        debug_assert_eq!((8 + header_bytes.len()) % SAFETENSORS_ALIGN_BYTES, 0);

        let out_file = File::create(&self.out_path)
            .map_err(|e| format!("Failed to create {}: {}", self.out_path.display(), e))?;
        let mut out_writer = BufWriter::with_capacity(4 << 20, out_file);
        out_writer
            .write_all(&(header_bytes.len() as u64).to_le_bytes())
            .map_err(|e| format!("Failed to write header len {}: {}", self.out_path.display(), e))?;
        out_writer
            .write_all(&header_bytes)
            .map_err(|e| format!("Failed to write header {}: {}", self.out_path.display(), e))?;

        let body_file = File::open(&self.body_tmp_path)
            .map_err(|e| format!("Failed to reopen {}: {}", self.body_tmp_path.display(), e))?;
        let mut body_reader = BufReader::with_capacity(4 << 20, body_file);
        let copied = std::io::copy(&mut body_reader, &mut out_writer)
            .map_err(|e| format!("Failed copying body -> {}: {}", self.out_path.display(), e))?;
        if copied as usize != total_payload {
            return Err(format!(
                "Streaming body byte mismatch for {}: copied {} != expected {}",
                self.out_path.display(),
                copied,
                total_payload
            ));
        }
        out_writer
            .flush()
            .map_err(|e| format!("Failed to flush {}: {}", self.out_path.display(), e))?;
        drop(body_reader);
        drop(out_writer);
        let _ = std::fs::remove_file(&self.body_tmp_path);
        Ok((payload_offset + total_payload, payload_offset))
    }
}

/// One tensor to be written into a `256 B`-aligned `.safetensors` output file.
#[derive(Debug, Clone)]
pub struct OutputTensor {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}

/// Build the `256 B`-aligned JSON header, per-tensor `[start, end)` offsets, and total
/// `256 B`-aligned payload length.
fn build_aligned_header(
    metadata: &BTreeMap<String, String>,
    tensors: &[OutputTensor],
) -> Result<(Vec<u8>, Vec<(usize, usize)>, usize), String> {
    let mut header_map = Map::new();
    if !metadata.is_empty() {
        let mut meta_val = Map::new();
        for (k, v) in metadata {
            meta_val.insert(k.clone(), Value::String(v.clone()));
        }
        header_map.insert("__metadata__".to_string(), Value::Object(meta_val));
    }

    let mut cursor: usize = 0;
    let mut offsets: Vec<(usize, usize)> = Vec::with_capacity(tensors.len());
    for t in tensors {
        if header_map.contains_key(&t.name) {
            return Err(format!(
                "Duplicate output tensor key '{}' in safetensors serialization",
                t.name
            ));
        }
        let start = align_up_256(cursor);
        let end = start
            .checked_add(t.data.len())
            .ok_or_else(|| format!("Payload size overflow on tensor '{}'", t.name))?;
        offsets.push((start, end));
        cursor = end;

        let mut entry = Map::new();
        entry.insert("dtype".to_string(), Value::String(t.dtype.clone()));
        entry.insert(
            "shape".to_string(),
            Value::Array(t.shape.iter().map(|&d| Value::from(d as u64)).collect()),
        );
        entry.insert(
            "data_offsets".to_string(),
            Value::Array(vec![Value::from(start as u64), Value::from(end as u64)]),
        );
        header_map.insert(t.name.clone(), Value::Object(entry));
    }

    let mut header_bytes = serde_json::to_vec(&Value::Object(header_map))
        .map_err(|e| format!("Failed to serialize safetensors JSON header: {}", e))?;
    let total_prefix = align_up_256(8 + header_bytes.len());
    let pad_spaces = total_prefix - (8 + header_bytes.len());
    header_bytes.resize(header_bytes.len() + pad_spaces, b' ');

    debug_assert_eq!((8 + header_bytes.len()) % SAFETENSORS_ALIGN_BYTES, 0);

    let total_payload = align_up_256(cursor);
    Ok((header_bytes, offsets, total_payload))
}

/// Stream tensors + metadata directly into a `256 B`-aligned `.safetensors` file via `BufWriter`
/// (`0` full-shard output `Vec<u8>` materialization in RAM, `D-14`).
///
/// Both `(8 + header_len) % 256 == 0` and every tensor's `data_offsets[0] % 256 == 0`
/// are enforced mechanically.
pub fn write_aligned_safetensors(
    path: &Path,
    metadata: &BTreeMap<String, String>,
    tensors: &[OutputTensor],
) -> Result<usize, String> {
    let (header_bytes, offsets, total_payload) = build_aligned_header(metadata, tensors)?;
    if let Some(parent) = path.parent() {
        if !parent.as_os_str().is_empty() {
            std::fs::create_dir_all(parent)
                .map_err(|e| format!("Failed to create dir {}: {}", parent.display(), e))?;
        }
    }
    let file = File::create(path)
        .map_err(|e| format!("Failed to create {}: {}", path.display(), e))?;
    let mut writer = BufWriter::with_capacity(1 << 20, file);
    writer
        .write_all(&(header_bytes.len() as u64).to_le_bytes())
        .map_err(|e| format!("Failed to write header len {}: {}", path.display(), e))?;
    writer
        .write_all(&header_bytes)
        .map_err(|e| format!("Failed to write header {}: {}", path.display(), e))?;

    let zeros = [0u8; SAFETENSORS_ALIGN_BYTES];
    let mut written_payload = 0usize;
    for (t, &(start, end)) in tensors.iter().zip(offsets.iter()) {
        debug_assert_eq!(start % SAFETENSORS_ALIGN_BYTES, 0);
        if start > written_payload {
            let mut rem = start - written_payload;
            while rem > 0 {
                let chunk = rem.min(zeros.len());
                writer
                    .write_all(&zeros[..chunk])
                    .map_err(|e| format!("Failed to write pad {}: {}", path.display(), e))?;
                rem -= chunk;
            }
        }
        writer
            .write_all(&t.data)
            .map_err(|e| format!("Failed to write tensor '{}' to {}: {}", t.name, path.display(), e))?;
        written_payload = end;
    }
    if total_payload > written_payload {
        let mut rem = total_payload - written_payload;
        while rem > 0 {
            let chunk = rem.min(zeros.len());
            writer
                .write_all(&zeros[..chunk])
                .map_err(|e| format!("Failed to write tail pad {}: {}", path.display(), e))?;
            rem -= chunk;
        }
    }
    writer
        .flush()
        .map_err(|e| format!("Failed to flush {}: {}", path.display(), e))?;
    Ok(8 + header_bytes.len() + total_payload)
}

/// Serialize tensors + metadata into an in-memory `256 B`-aligned `.safetensors` byte buffer.
pub fn encode_aligned_safetensors_bytes(
    metadata: &BTreeMap<String, String>,
    tensors: &[OutputTensor],
) -> Result<Vec<u8>, String> {
    let (header_bytes, offsets, total_payload) = build_aligned_header(metadata, tensors)?;
    let mut out = Vec::with_capacity(8 + header_bytes.len() + total_payload);
    out.extend_from_slice(&(header_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&header_bytes);

    let mut written_payload = 0usize;
    for (t, &(start, end)) in tensors.iter().zip(offsets.iter()) {
        debug_assert_eq!(start % SAFETENSORS_ALIGN_BYTES, 0);
        if start > written_payload {
            out.resize(out.len() + (start - written_payload), 0u8);
        }
        out.extend_from_slice(&t.data);
        written_payload = end;
    }
    if total_payload > written_payload {
        out.resize(out.len() + (total_payload - written_payload), 0u8);
    }
    Ok(out)
}

pub(crate) fn collect_safetensors_paths(path: &Path) -> Vec<PathBuf> {
    if path.is_file() {
        return if path.extension().and_then(|e| e.to_str()) == Some("safetensors") {
            vec![path.to_path_buf()]
        } else {
            Vec::new()
        };
    }
    let Ok(rd) = std::fs::read_dir(path) else {
        return Vec::new();
    };
    let mut paths: Vec<PathBuf> = rd
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .filter(|p| p.is_file() && p.extension().and_then(|e| e.to_str()) == Some("safetensors"))
        .collect();
    paths.sort();
    paths
}

/// Header-only check (`0` weight bytes read): returns `true` when `path` is a `.safetensors`
/// file or directory written by `next_gen_codec` (`lossless_dyadic_integer_v1` / `tensor_descriptors_json`).
pub fn is_next_gen_quantized_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_paths(path);
    if shards.is_empty() {
        return false;
    }
    shards.iter().all(|shard| {
        let Ok(idx) = SafetensorsHeaderIndex::open_header_only(shard) else {
            return false;
        };
        idx.metadata
            .get("codec_family")
            .map(String::as_str)
            == Some("lossless_dyadic_integer_v1")
            || idx.metadata.contains_key("tensor_descriptors_json")
    })
}

/// Header-only check (`0` weight bytes read): returns `true` when every `>= 2D` weight tensor
/// across all `.safetensors` shards is `BF16` (excluding already-quantized BitLock checkpoints
/// and mixed-dtype / non-`BF16` models).
pub fn is_pure_bf16_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_paths(path);
    if shards.is_empty() {
        return false;
    }
    let mut saw_matrix = false;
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
        for (name, meta) in &idx.tensors {
            if name.ends_with(".bitlock_desc")
                || name.ends_with(".bitlock_plane")
                || name.ends_with(".weight_scale")
                || name.ends_with(".qzeros")
                || name.ends_with(".g_idx")
            {
                return false;
            }
            if meta.shape.len() >= 2 {
                if meta.dtype != "BF16" {
                    return false;
                }
                saw_matrix = true;
            }
        }
    }
    saw_matrix
}

/// Return `true` when `path` is an unmodified `W8A8 INT8` `.safetensors` file or checkpoint
/// directory containing `I8` 2D linear weights paired with `.weight_scale` (and no `.qzeros`/`.g_idx`),
/// alongside `BF16` embeddings/head/norms.
pub fn is_w8a8_int8_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_paths(path);
    if shards.is_empty() {
        return false;
    }
    let mut saw_i8_matrix = false;
    let mut saw_weight_scale = false;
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
        for (name, meta) in &idx.tensors {
            if name.ends_with(".bitlock_desc")
                || name.ends_with(".bitlock_plane")
                || name.ends_with(".qzeros")
                || name.ends_with(".g_idx")
            {
                return false;
            }
            if name.ends_with(".weight_scale") {
                saw_weight_scale = true;
                continue;
            }
            if meta.shape.len() >= 2 {
                if meta.dtype == "I8" {
                    saw_i8_matrix = true;
                } else if meta.dtype != "BF16" && meta.dtype != "U8" && meta.dtype != "BOOL" {
                    return false;
                }
            }
        }
    }
    saw_i8_matrix && saw_weight_scale
}

/// Return `true` when `path` is an unmodified `.safetensors` file or checkpoint directory
/// whose 2D+ floating-point weight matrices are strictly `F16` (allowing non-float `U8`/`BOOL`
/// static causal mask tensors such as GPT-NeoX `attention.bias` alongside `F16` weights).
pub fn is_pure_fp16_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_paths(path);
    if shards.is_empty() {
        return false;
    }
    let mut saw_matrix = false;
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
        for (name, meta) in &idx.tensors {
            if name.ends_with(".bitlock_desc")
                || name.ends_with(".bitlock_plane")
                || name.ends_with(".weight_scale")
                || name.ends_with(".qzeros")
                || name.ends_with(".g_idx")
            {
                return false;
            }
            if meta.shape.len() >= 2 {
                if meta.dtype == "U8" || meta.dtype == "BOOL" {
                    continue;
                }
                if meta.dtype != "F16" {
                    return false;
                }
                saw_matrix = true;
            }
        }
    }
    saw_matrix
}

/// Return `true` when `path` is an unmodified `.safetensors` file or checkpoint directory
/// whose 2D+ floating-point weight matrices are strictly `F32` (allowing non-float `U8`/`BOOL`
/// static causal mask tensors alongside `F32` weights).
pub fn is_pure_fp32_checkpoint(path: &Path) -> bool {
    let shards = collect_safetensors_paths(path);
    if shards.is_empty() {
        return false;
    }
    let mut saw_matrix = false;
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
        for (name, meta) in &idx.tensors {
            if name.ends_with(".bitlock_desc")
                || name.ends_with(".bitlock_plane")
                || name.ends_with(".weight_scale")
                || name.ends_with(".qzeros")
                || name.ends_with(".g_idx")
            {
                return false;
            }
            if meta.shape.len() >= 2 {
                if meta.dtype == "U8" || meta.dtype == "BOOL" {
                    continue;
                }
                if meta.dtype != "F32" {
                    return false;
                }
                saw_matrix = true;
            }
        }
    }
    saw_matrix
}
