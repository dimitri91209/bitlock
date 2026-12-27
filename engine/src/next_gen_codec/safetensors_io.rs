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

    fn build_header_json_bytes(
        &self,
        metadata: &BTreeMap<String, String>,
    ) -> Result<Vec<u8>, String> {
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
                return Err(format!(
                    "Duplicate output tensor key '{}' in streaming writer",
                    name
                ));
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
        serde_json::to_vec(&Value::Object(header_map))
            .map_err(|e| format!("Failed to serialize streaming JSON header: {}", e))
    }

    /// Compute the exact `256 B`-aligned output byte length that `finish(metadata)` would produce.
    pub fn aligned_total_bytes(&self, metadata: &BTreeMap<String, String>) -> Result<usize, String> {
        let header_bytes = self.build_header_json_bytes(metadata)?;
        let payload_offset = align_up_256(8 + header_bytes.len());
        let total_payload = align_up_256(self.cursor);
        Ok(payload_offset + total_payload)
    }

    /// Finalize the `256 B`-aligned `.safetensors` output file and delete `.body.tmp`.
    /// Returns `(total_file_bytes, payload_offset)`.
    pub fn finish(mut self, metadata: &BTreeMap<String, String>) -> Result<(usize, usize), String> {
        let mut header_bytes = self.build_header_json_bytes(metadata).inspect_err(|_| {
            let _ = std::fs::remove_file(&self.body_tmp_path);
        })?;
        let total_payload = align_up_256(self.cursor);
        if total_payload > self.cursor {
            self.write_zeros(total_payload - self.cursor)?;
        }
        self.body_writer
            .flush()
            .map_err(|e| format!("Failed to flush {}: {}", self.body_tmp_path.display(), e))?;
        drop(self.body_writer);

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

/// Compute the exact `256 B`-aligned `.safetensors` file size (header + payload) for `metadata` and `tensors`.
pub fn aligned_safetensors_total_bytes(
    metadata: &BTreeMap<String, String>,
    tensors: &[OutputTensor],
) -> Result<usize, String> {
    let (header_bytes, _offsets, total_payload) = build_aligned_header(metadata, tensors)?;
    Ok(8 + header_bytes.len() + total_payload)
}

/// Normalize an empty directory path (`""`) to `"."`.
#[inline]
fn normalize_dir_or_dot(dir: &Path) -> &Path {
    if dir.as_os_str().is_empty() {
        Path::new(".")
    } else {
        dir
    }
}

/// Return the parent directory of `path`, normalizing `None` or an empty parent
/// (`Path::new("")` for bare relative filenames like `"model.safetensors"`) to `"."`.
#[inline]
pub fn parent_dir_or_dot(path: &Path) -> &Path {
    path.parent().map_or_else(|| Path::new("."), normalize_dir_or_dot)
}

/// Return shard indices `[1, 2, ..., shard_count - 1, 0]` so multi-shard quantizers
/// write shards `1..N` first and stamp shard `0` last with the exact remaining
/// checkpoint-wide `Rule #1` byte budget (`total_original_bytes - other_shards_quantized_bytes`).
#[inline]
pub(crate) fn shard_order_zero_last(shard_count: usize) -> Vec<usize> {
    if shard_count == 0 {
        Vec::new()
    } else {
        (1..shard_count).chain(std::iter::once(0)).collect()
    }
}

/// Emit `model.safetensors.index.json` when a checkpoint directory has multiple shards
/// or an existing `model.safetensors.index.json` in `input_dir`.
pub(crate) fn write_checkpoint_index_json_if_needed(
    input_dir: &Path,
    output_dir: &Path,
    shard_count: usize,
    total_quantized_bytes: usize,
    weight_map: &BTreeMap<String, String>,
) -> Result<(), String> {
    if shard_count <= 1 && !input_dir.join("model.safetensors.index.json").exists() {
        return Ok(());
    }
    let index_obj = serde_json::json!({
        "metadata": {
            "total_size": total_quantized_bytes,
            "codec_family": "lossless_dyadic_integer_v1"
        },
        "weight_map": weight_map
    });
    let index_bytes = serde_json::to_vec_pretty(&index_obj)
        .map_err(|e| format!("Failed to serialize model.safetensors.index.json: {e}"))?;
    std::fs::write(output_dir.join("model.safetensors.index.json"), index_bytes)
        .map_err(|e| format!("Failed to write model.safetensors.index.json: {e}"))
}

fn maybe_stamp_sampling_defaults_with_sizer<F>(
    source_dir: &Path,
    out_meta: &mut BTreeMap<String, String>,
    original_bytes: usize,
    measure_total_bytes: F,
) -> Result<(), String>
where
    F: Fn(&BTreeMap<String, String>) -> Result<usize, String>,
{
    let source_dir = normalize_dir_or_dot(source_dir);
    let gen_cfg = crate::common::sampling_config::read_optional_json_file(
        &source_dir.join("generation_config.json"),
    );
    let model_cfg = crate::common::sampling_config::read_optional_json_file(
        &source_dir.join("config.json"),
    );
    let tok_cfg = crate::common::sampling_config::read_optional_json_file(
        &source_dir.join("tokenizer_config.json"),
    );
    if gen_cfg.is_none() && model_cfg.is_none() && tok_cfg.is_none() {
        return Ok(());
    }
    // Resolve strictly from `source_dir` JSON sidecars + THIS shard's bare upstream metadata
    // (`0` scans of unrelated/previously-quantized sibling `.safetensors` files in `source_dir`,
    // whose `bitlock.sampling.*` keys would otherwise shadow `config.json` at Tier 2b).
    let mut upstream_meta = Map::new();
    for (k, v) in out_meta.iter() {
        if !k.starts_with("bitlock.sampling.") {
            upstream_meta.insert(k.clone(), Value::String(v.clone()));
        }
    }
    let defaults = crate::common::sampling_config::CheckpointSamplingDefaults::resolve_from_sources(
        gen_cfg.as_ref(),
        std::slice::from_ref(&upstream_meta),
        model_cfg.as_ref(),
        tok_cfg.as_ref(),
        u64::from(u32::MAX),
    );
    let mut candidate = out_meta.clone();
    defaults.stamp_into_metadata(&mut candidate);
    if candidate == *out_meta {
        return Ok(());
    }
    let base_total = measure_total_bytes(out_meta)?;
    let stamped_total = measure_total_bytes(&candidate)?;
    if stamped_total <= base_total || stamped_total < original_bytes {
        *out_meta = candidate;
    }
    Ok(())
}

/// Mirror non-default resolved sampling/EOS defaults from `source_dir` (`generation_config.json` /
/// `config.json` / `tokenizer_config.json`) into shard-`0` `out_meta` under `"bitlock.sampling.*"`,
/// strictly when adding those keys either fits inside the existing `256 B` `.safetensors` header
/// padding OR keeps `quantized_bytes < original_bytes` (`§1.3` #3).
pub fn maybe_stamp_sampling_defaults_for_output(
    source_dir: &Path,
    out_meta: &mut BTreeMap<String, String>,
    tensors: &[OutputTensor],
    original_bytes: usize,
) -> Result<(), String> {
    maybe_stamp_sampling_defaults_with_sizer(source_dir, out_meta, original_bytes, |meta| {
        aligned_safetensors_total_bytes(meta, tensors)
    })
}

/// Streaming variant of `maybe_stamp_sampling_defaults_for_output` for `StreamingSafetensorsWriter`.
pub fn maybe_stamp_sampling_defaults_for_streaming(
    source_dir: &Path,
    out_meta: &mut BTreeMap<String, String>,
    writer: &StreamingSafetensorsWriter,
    original_bytes: usize,
) -> Result<(), String> {
    maybe_stamp_sampling_defaults_with_sizer(source_dir, out_meta, original_bytes, |meta| {
        writer.aligned_total_bytes(meta)
    })
}

/// Copy every non-weight checkpoint sidecar file from `input_dir` into `output_dir`
/// (`generation_config.json`, `config.json`, `tokenizer*.json`, `chat_template.jinja`, etc.),
/// skipping `*.safetensors` shards and stale `model.safetensors.index.json`, and returning the
/// sorted list of `.safetensors` shard filenames in `input_dir`.
///
/// Propagates any directory read or file copy error immediately (`0` silent `let _ = fs::copy`).
pub fn copy_checkpoint_sidecar_files(
    input_dir: &Path,
    output_dir: &Path,
) -> Result<Vec<String>, String> {
    std::fs::create_dir_all(output_dir)
        .map_err(|e| format!("Failed to create {}: {}", output_dir.display(), e))?;
    let mut shard_names: Vec<String> = Vec::new();
    let entries = std::fs::read_dir(input_dir)
        .map_err(|e| format!("Failed to read dir {}: {}", input_dir.display(), e))?;
    for entry in entries {
        let entry = entry.map_err(|e| format!("Dir entry error in {}: {}", input_dir.display(), e))?;
        let path = entry.path();
        if !path.is_file() {
            continue;
        }
        let fname = entry.file_name().to_string_lossy().to_string();
        if fname.ends_with(".safetensors") {
            shard_names.push(fname);
        } else if fname != "model.safetensors.index.json" {
            let dst = output_dir.join(&fname);
            std::fs::copy(&path, &dst).map_err(|e| {
                format!("Failed to copy {} -> {}: {}", path.display(), dst.display(), e)
            })?;
        }
    }
    shard_names.sort();
    Ok(shard_names)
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

#[cfg(test)]
mod g41_sampling_metadata_tests {
    use super::*;
    use crate::common::sampling_config::{CheckpointSamplingDefaults, SamplingDecimal};
    use crate::next_gen_codec::fp8_seven_octave::quantize_fp8_checkpoint_dir;
    use crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_checkpoint_dir;
    use crate::next_gen_codec::inspect_and_dequantize::dequantize_safetensors_path;
    use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_checkpoint_dir;
    use crate::next_gen_codec::quantize_model::{
        quantize_bf16_checkpoint_dir, quantize_fp16_checkpoint_dir, quantize_fp32_checkpoint_dir,
        QuantizeConfig,
    };

    struct EphemeralDirGuard(PathBuf);
    impl Drop for EphemeralDirGuard {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn ephemeral_test_dir(tag: &str) -> (PathBuf, EphemeralDirGuard) {
        let base_root = if Path::new("/dev/shm").is_dir() {
            PathBuf::from("/dev/shm")
        } else {
            std::env::temp_dir()
        };
        let root = base_root.join(format!("bitlock_ephemeral_{tag}_{}", std::process::id()));
        let guard = EphemeralDirGuard(root.clone());
        (root, guard)
    }

    fn synthetic_bf16_matrix_bytes(m: usize, k: usize) -> Vec<u8> {
        (0..m * k)
            .flat_map(|i| (0x3F80u16 | ((i & 0x07) as u16)).to_le_bytes())
            .collect()
    }

    fn synthetic_q_proj_bf16(m: usize, k: usize) -> Vec<OutputTensor> {
        vec![OutputTensor {
            name: "model.layers.0.self_attn.q_proj.weight".to_string(),
            dtype: "BF16".to_string(),
            shape: vec![m, k],
            data: synthetic_bf16_matrix_bytes(m, k),
        }]
    }

    fn synthetic_q_proj_fp8(m: usize, k: usize) -> Vec<OutputTensor> {
        vec![
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                dtype: "F8_E4M3".to_string(),
                shape: vec![m, k],
                data: (0..m * k).map(|i| 0x38u8 | ((i & 0x03) as u8)).collect(),
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![1],
                data: 0x3F80u16.to_le_bytes().to_vec(),
            },
        ]
    }

    fn synthetic_q_proj_gptq(m: usize, k: usize) -> Vec<OutputTensor> {
        vec![
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.qweight".to_string(),
                dtype: "I32".to_string(),
                shape: vec![k / 8, m],
                data: (0..(k / 8) * m)
                    .flat_map(|_| 0x7777_7777u32.to_le_bytes())
                    .collect(),
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.scales".to_string(),
                dtype: "F16".to_string(),
                shape: vec![2, m],
                data: (0..2 * m).flat_map(|_| 0x3C00u16.to_le_bytes()).collect(),
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.qzeros".to_string(),
                dtype: "I32".to_string(),
                shape: vec![2, m / 8],
                data: (0..2 * (m / 8))
                    .flat_map(|_| 0x7777_7777u32.to_le_bytes())
                    .collect(),
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.g_idx".to_string(),
                dtype: "I32".to_string(),
                shape: vec![k],
                data: (0..k).flat_map(|c| ((c / 128) as i32).to_le_bytes()).collect(),
            },
        ]
    }

    fn synthetic_q_proj_nvfp4(m: usize, nvfp4_k: usize) -> Vec<OutputTensor> {
        vec![
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight_packed".to_string(),
                dtype: "U8".to_string(),
                shape: vec![m, nvfp4_k / 2],
                data: vec![0x11u8; m * (nvfp4_k / 2)],
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
                dtype: "F8_E4M3".to_string(),
                shape: vec![m, nvfp4_k / 16],
                data: vec![0x38u8; m * (nvfp4_k / 16)],
            },
            OutputTensor {
                name: "model.layers.0.self_attn.q_proj.weight_global_scale".to_string(),
                dtype: "F32".to_string(),
                shape: vec![1],
                data: 0x3F80_0000u32.to_le_bytes().to_vec(),
            },
        ]
    }

    #[test]
    fn gate_g41_seven_dtype_quantize_and_dequantize_sampling_metadata_roundtrip() {
        let (root, _guard) = ephemeral_test_dir("g41");

        let gen_json = r#"{"do_sample": true, "top_k": 20, "top_p": 0.95}"#;
        let cfg_json = r#"{"model_type": "llama", "text_config": {"eos_token_id": [151645, 151643], "repetition_penalty": 1.1}}"#;
        let mut upstream_meta = BTreeMap::new();
        upstream_meta.insert("upstream_marker".to_string(), "keep_me".to_string());
        upstream_meta.insert("min_p".to_string(), "0.05".to_string());

        let m = 256usize;
        let k = 256usize;

        let fp16_bytes: Vec<u8> = (0..m * k)
            .flat_map(|i| (0x3C00u16 | ((i & 0x07) as u16)).to_le_bytes())
            .collect();
        let fp32_bytes: Vec<u8> = (0..m * k)
            .flat_map(|i| (0x3F80_0000u32 | (((i & 0x07) as u32) << 16)).to_le_bytes())
            .collect();
        let i8_bytes: Vec<u8> = (0..m * k).map(|i| (((i % 7) as i8) - 3) as u8).collect();
        let i8_scale_bytes: Vec<u8> = (0..m).flat_map(|_| 0x3C00u16.to_le_bytes()).collect();

        let cases: Vec<(&str, Vec<OutputTensor>)> = vec![
            ("bf16", synthetic_q_proj_bf16(m, k)),
            (
                "fp16",
                vec![OutputTensor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    dtype: "F16".to_string(),
                    shape: vec![m, k],
                    data: fp16_bytes,
                }],
            ),
            (
                "fp32",
                vec![OutputTensor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    dtype: "F32".to_string(),
                    shape: vec![m, k],
                    data: fp32_bytes,
                }],
            ),
            (
                "int8",
                vec![
                    OutputTensor {
                        name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                        dtype: "I8".to_string(),
                        shape: vec![m, k],
                        data: i8_bytes,
                    },
                    OutputTensor {
                        name: "model.layers.0.self_attn.q_proj.weight_scale".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![m],
                        data: i8_scale_bytes,
                    },
                ],
            ),
            ("fp8", synthetic_q_proj_fp8(m, k)),
            ("gptq_int4", synthetic_q_proj_gptq(m, k)),
            ("nvfp4", synthetic_q_proj_nvfp4(m, 512)),
        ];

        for (label, tensors) in cases {
            let in_dir = root.join(label).join("in");
            let out_dir = root.join(label).join("out");
            let deq_dir = root.join(label).join("deq");
            std::fs::create_dir_all(&in_dir).expect("mkdir in");
            std::fs::write(in_dir.join("generation_config.json"), gen_json).expect("write gen");
            std::fs::write(in_dir.join("config.json"), cfg_json).expect("write cfg");
            write_aligned_safetensors(
                &in_dir.join("model.safetensors"),
                &upstream_meta,
                &tensors,
            )
            .expect("write input shard");

            let orig_defs =
                CheckpointSamplingDefaults::resolve_from_dir(&in_dir).expect("resolve orig");
            assert!(orig_defs.do_sample, "{label}: do_sample");
            assert_eq!(orig_defs.temperature, SamplingDecimal::ONE, "{label}: HF omitted temp -> 1.0");
            assert_eq!(orig_defs.top_k, 20, "{label}: top_k");
            assert_eq!(orig_defs.top_p, SamplingDecimal::new(95, 2), "{label}: top_p");
            assert_eq!(orig_defs.min_p, SamplingDecimal::new(5, 2), "{label}: min_p");
            assert_eq!(orig_defs.repetition_penalty, SamplingDecimal::new(11, 1), "{label}: text_config rep");
            assert_eq!(orig_defs.eos_token_ids, vec![151645, 151643], "{label}: text_config eos");

            match label {
                "bf16" | "int8" => {
                    quantize_bf16_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                }
                "fp16" => {
                    quantize_fp16_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                }
                "fp32" => {
                    quantize_fp32_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                }
                "fp8" => {
                    quantize_fp8_checkpoint_dir(&in_dir, &out_dir, &QuantizeConfig::default())
                }
                "gptq_int4" => quantize_gptq_int4_checkpoint_dir(&in_dir, &out_dir),
                "nvfp4" => quantize_nvfp4_checkpoint_dir(&in_dir, &out_dir),
                _ => unreachable!(),
            }
            .unwrap_or_else(|e| panic!("{label}: quantize failed: {e}"));

            // Sidecars copied cleanly.
            assert!(out_dir.join("generation_config.json").is_file(), "{label}: gen copied");
            assert!(out_dir.join("config.json").is_file(), "{label}: cfg copied");

            // Delete sidecars and verify Tier 2a + Tier 2b (`bitlock.sampling.*`) recover 100%!
            std::fs::remove_file(out_dir.join("generation_config.json")).expect("rm gen");
            std::fs::remove_file(out_dir.join("config.json")).expect("rm cfg");
            let recovered =
                CheckpointSamplingDefaults::resolve_from_dir(&out_dir).expect("resolve meta-only");
            assert!(recovered.do_sample, "{label}: recovered do_sample");
            assert_eq!(recovered.temperature, SamplingDecimal::ONE, "{label}: recovered temp");
            assert_eq!(recovered.top_k, 20, "{label}: recovered top_k");
            assert_eq!(recovered.top_p, SamplingDecimal::new(95, 2), "{label}: recovered top_p");
            assert_eq!(recovered.min_p, SamplingDecimal::new(5, 2), "{label}: recovered min_p");
            assert_eq!(recovered.repetition_penalty, SamplingDecimal::new(11, 1), "{label}: recovered rep");
            assert_eq!(
                recovered.eos_token_ids,
                vec![151645, 151643],
                "{label}: recovered eos"
            );

            // Verify upstream `__metadata__` preserved on quantized shard.
            let q_shards = collect_safetensors_paths(&out_dir);
            assert!(!q_shards.is_empty(), "{label}: quantized shard missing");
            let q_hdr = SafetensorsHeaderIndex::open_header_only(&q_shards[0]).expect("q hdr");
            assert_eq!(
                q_hdr.metadata.get("upstream_marker").map(String::as_str),
                Some("keep_me"),
                "{label}: upstream_marker lost on quantize"
            );

            // Dequantize and verify original `__metadata__` restored with 0 `bitlock.sampling.*` keys.
            dequantize_safetensors_path(&out_dir, &deq_dir)
                .unwrap_or_else(|e| panic!("{label}: dequantize failed: {e}"));
            let deq_shards = collect_safetensors_paths(&deq_dir);
            let deq_hdr = SafetensorsHeaderIndex::open_header_only(&deq_shards[0]).expect("deq hdr");
            assert_eq!(
                deq_hdr.metadata.get("upstream_marker").map(String::as_str),
                Some("keep_me"),
                "{label}: upstream_marker lost on dequantize"
            );
            assert_eq!(
                deq_hdr.metadata.get("min_p").map(String::as_str),
                Some("0.05"),
                "{label}: min_p lost on dequantize"
            );
            assert!(
                deq_hdr
                    .metadata
                    .keys()
                    .all(|k| !k.starts_with("bitlock.sampling.")),
                "{label}: bitlock.sampling.* leaked after dequantize: {:?}",
                deq_hdr.metadata
            );
        }
    }

    #[test]
    fn parent_dir_or_dot_normalizes_bare_and_empty_paths() {
        assert_eq!(parent_dir_or_dot(Path::new("model.safetensors")), Path::new("."));
        assert_eq!(parent_dir_or_dot(Path::new("")), Path::new("."));
        assert_eq!(parent_dir_or_dot(Path::new("./model.safetensors")), Path::new("."));
        assert_eq!(parent_dir_or_dot(Path::new("/")), Path::new("."));
        assert_eq!(
            parent_dir_or_dot(Path::new("sub/dir/model.safetensors")),
            Path::new("sub/dir")
        );
        assert_eq!(
            parent_dir_or_dot(Path::new("/tmp/dir/model.safetensors")),
            Path::new("/tmp/dir")
        );
        assert_eq!(shard_order_zero_last(0), Vec::<usize>::new());
        assert_eq!(shard_order_zero_last(1), vec![0]);
        assert_eq!(shard_order_zero_last(4), vec![1, 2, 3, 0]);
    }

    #[test]
    fn bare_relative_filename_stamps_sampling_defaults_all_single_file_codecs() {
        use crate::next_gen_codec::fp8_seven_octave::quantize_fp8_safetensors_file;
        use crate::next_gen_codec::gptq_int4_split_three_bit_core::quantize_gptq_int4_safetensors_file;
        use crate::next_gen_codec::nvfp4_e2m1_delta4_scales::quantize_nvfp4_safetensors_file;
        use crate::next_gen_codec::quantize_model::quantize_bf16_safetensors_file;

        const CHILD_ENV: &str = "BITLOCK_TEST_BARE_REL_CWD_CHILD";
        if std::env::var_os(CHILD_ENV).is_none() {
            let (work_dir, _guard) = ephemeral_test_dir("bare_rel");
            std::fs::create_dir_all(&work_dir).expect("mkdir bare_rel work_dir");

            // Spawn an isolated child test binary with `.current_dir(&work_dir)` so
            // process-global CWD is never mutated during parallel `cargo test --lib`.
            let output = std::process::Command::new(
                std::env::current_exe().expect("current_exe"),
            )
            .current_dir(&work_dir)
            .env(CHILD_ENV, "1")
            .args([
                "--exact",
                "next_gen_codec::safetensors_io::g41_sampling_metadata_tests::bare_relative_filename_stamps_sampling_defaults_all_single_file_codecs",
                "--nocapture",
            ])
            .output()
            .expect("spawn bare relative-path child test");
            assert!(
                output.status.success(),
                "bare relative-path child test failed:\nstdout:\n{}\nstderr:\n{}",
                String::from_utf8_lossy(&output.stdout),
                String::from_utf8_lossy(&output.stderr)
            );
            return;
        }

        // Running inside isolated child process whose CWD is the ephemeral work_dir.
        let gen_json = r#"{"do_sample": true, "temperature": 0.7, "top_k": 20, "top_p": 0.95}"#;
        let cfg_json =
            r#"{"model_type": "llama", "eos_token_id": [151645, 151643], "repetition_penalty": 1.1}"#;
        std::fs::write("generation_config.json", gen_json).expect("write gen");
        std::fs::write("config.json", cfg_json).expect("write cfg");

        let (m, k) = (256usize, 256usize);
        let empty_meta = BTreeMap::new();
        write_aligned_safetensors(
            Path::new("in_bf16.safetensors"),
            &empty_meta,
            &synthetic_q_proj_bf16(m, k),
        )
        .expect("write bf16");
        write_aligned_safetensors(
            Path::new("in_fp8.safetensors"),
            &empty_meta,
            &synthetic_q_proj_fp8(m, k),
        )
        .expect("write fp8");
        write_aligned_safetensors(
            Path::new("in_gptq.safetensors"),
            &empty_meta,
            &synthetic_q_proj_gptq(m, k),
        )
        .expect("write gptq");
        write_aligned_safetensors(
            Path::new("in_nvfp4.safetensors"),
            &empty_meta,
            &synthetic_q_proj_nvfp4(m, 512),
        )
        .expect("write nvfp4");

        // All four single-file entrypoints invoked with bare relative filenames (`parent() == Some("")`).
        quantize_bf16_safetensors_file(
            Path::new("in_bf16.safetensors"),
            Path::new("out_bf16.safetensors"),
            &QuantizeConfig::default(),
        )
        .expect("quantize bare bf16");
        quantize_fp8_safetensors_file(
            Path::new("in_fp8.safetensors"),
            Path::new("out_fp8.safetensors"),
            &QuantizeConfig::default(),
        )
        .expect("quantize bare fp8");
        quantize_gptq_int4_safetensors_file(
            Path::new("in_gptq.safetensors"),
            Path::new("out_gptq.safetensors"),
        )
        .expect("quantize bare gptq");
        quantize_nvfp4_safetensors_file(
            Path::new("in_nvfp4.safetensors"),
            Path::new("out_nvfp4.safetensors"),
        )
        .expect("quantize bare nvfp4");

        for out_name in [
            "out_bf16.safetensors",
            "out_fp8.safetensors",
            "out_gptq.safetensors",
            "out_nvfp4.safetensors",
        ] {
            let hdr = SafetensorsHeaderIndex::open_header_only(Path::new(out_name))
                .expect("open bare output");
            assert_eq!(
                hdr.metadata.get("bitlock.sampling.top_k").map(String::as_str),
                Some("20"),
                "{out_name}: missing bitlock.sampling.top_k on bare relative filename"
            );
            assert_eq!(
                hdr.metadata
                    .get("bitlock.sampling.temperature")
                    .map(String::as_str),
                Some("0.7"),
                "{out_name}: missing bitlock.sampling.temperature on bare relative filename"
            );
            assert_eq!(
                hdr.metadata
                    .get("bitlock.sampling.eos_token_ids")
                    .map(String::as_str),
                Some("[151645,151643]"),
                "{out_name}: missing bitlock.sampling.eos_token_ids on bare relative filename"
            );
        }

        // Direct call with `Path::new("")` must also normalize to `"."` and stamp cleanly.
        let mut direct_meta = BTreeMap::new();
        let dummy = vec![OutputTensor {
            name: "w".to_string(),
            dtype: "U8".to_string(),
            shape: vec![256],
            data: vec![0u8; 256],
        }];
        maybe_stamp_sampling_defaults_for_output(
            Path::new(""),
            &mut direct_meta,
            &dummy,
            4096,
        )
        .expect("direct empty source_dir");
        assert_eq!(
            direct_meta
                .get("bitlock.sampling.top_k")
                .map(String::as_str),
            Some("20")
        );
    }

    #[test]
    fn relocated_and_passthrough_shard0_stamps_sampling_defaults_within_checkpoint_budget() {
        let (root, _guard) = ephemeral_test_dir("multishard_stamp");

        // > 256 B of `"bitlock.sampling.*"` metadata so stamping ALWAYS crosses a 256 B header boundary.
        let gen_json = r#"{
            "do_sample": true,
            "temperature": 0.7,
            "top_k": 20,
            "top_p": 0.95,
            "min_p": 0.05,
            "repetition_penalty": 1.1,
            "frequency_penalty": 0.2,
            "presence_penalty": 0.3,
            "max_new_tokens": 512,
            "bos_token_id": 1,
            "pad_token_id": 0
        }"#;
        let cfg_json = r#"{"model_type": "llama", "eos_token_id": [151645, 151643]}"#;
        let empty_meta = BTreeMap::new();

        // Case 1: BF16 multi-shard where shard 0 imports cross-shard GQA weights (`k_proj`, `v_proj`, `o_proj`)
        // from shard 1, making quantized shard 0 strictly larger than shard 0's pre-import `file_len`
        // while the total multi-shard checkpoint strictly shrinks (`Rule #1`).
        {
            let in_dir = root.join("bf16_reloc/in");
            let out_dir = root.join("bf16_reloc/out");
            std::fs::create_dir_all(&in_dir).expect("mkdir bf16_reloc");
            std::fs::write(in_dir.join("generation_config.json"), gen_json).expect("write gen");
            std::fs::write(in_dir.join("config.json"), cfg_json).expect("write cfg");

            let q_small = synthetic_bf16_matrix_bytes(64, 64);
            let big_mat = synthetic_bf16_matrix_bytes(256, 256);

            let orig_s0_len = write_aligned_safetensors(
                &in_dir.join("model-00001-of-00002.safetensors"),
                &empty_meta,
                &[OutputTensor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![64, 64],
                    data: q_small,
                }],
            )
            .expect("write bf16 s0");
            write_aligned_safetensors(
                &in_dir.join("model-00002-of-00002.safetensors"),
                &empty_meta,
                &[
                    OutputTensor {
                        name: "model.layers.0.self_attn.k_proj.weight".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![256, 256],
                        data: big_mat.clone(),
                    },
                    OutputTensor {
                        name: "model.layers.0.self_attn.v_proj.weight".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![256, 256],
                        data: big_mat.clone(),
                    },
                    OutputTensor {
                        name: "model.layers.0.self_attn.o_proj.weight".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![256, 256],
                        data: big_mat.clone(),
                    },
                    OutputTensor {
                        name: "model.layers.1.mlp.gate_proj.weight".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![256, 256],
                        data: big_mat,
                    },
                ],
            )
            .expect("write bf16 s1");

            let summary =
                quantize_bf16_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                    .expect("quantize bf16_reloc");
            assert!(
                summary.quantized_bytes < summary.original_bytes,
                "bf16_reloc must strictly shrink overall"
            );
            let q0_hdr = SafetensorsHeaderIndex::open_header_only(
                &out_dir.join("model-00001-of-00002.safetensors"),
            )
            .expect("open q0");
            assert!(
                q0_hdr.file_len > orig_s0_len,
                "test setup: relocated shard 0 ({}) should exceed pre-import shard 0 ({})",
                q0_hdr.file_len,
                orig_s0_len
            );
            assert_eq!(
                q0_hdr
                    .metadata
                    .get("bitlock.sampling.top_k")
                    .map(String::as_str),
                Some("20"),
                "bf16_reloc: shard 0 must stamp bitlock.sampling.* despite cross-shard imports"
            );
            std::fs::remove_file(out_dir.join("generation_config.json")).expect("rm gen");
            std::fs::remove_file(out_dir.join("config.json")).expect("rm cfg");
            let recovered =
                CheckpointSamplingDefaults::resolve_from_dir(&out_dir).expect("recover");
            assert_eq!(recovered.top_k, 20);
            assert_eq!(recovered.eos_token_ids, vec![151645, 151643]);
        }

        // Case 2: BF16 multi-shard where shard 0 holds ONLY 1D Passthrough tensors while shard 1 shrinks.
        {
            let in_dir = root.join("bf16_pass_s0/in");
            let out_dir = root.join("bf16_pass_s0/out");
            std::fs::create_dir_all(&in_dir).expect("mkdir bf16_pass_s0");
            std::fs::write(in_dir.join("generation_config.json"), gen_json).expect("write gen");
            std::fs::write(in_dir.join("config.json"), cfg_json).expect("write cfg");

            let norm_1d: Vec<u8> = (0..256).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
            let big_mat = synthetic_bf16_matrix_bytes(256, 256);

            let orig_s0_len = write_aligned_safetensors(
                &in_dir.join("model-00001-of-00002.safetensors"),
                &empty_meta,
                &[OutputTensor {
                    name: "model.norm.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![256],
                    data: norm_1d,
                }],
            )
            .expect("write pass s0");
            write_aligned_safetensors(
                &in_dir.join("model-00002-of-00002.safetensors"),
                &empty_meta,
                &[OutputTensor {
                    name: "model.layers.0.self_attn.q_proj.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![256, 256],
                    data: big_mat,
                }],
            )
            .expect("write pass s1");

            let summary =
                quantize_bf16_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                    .expect("quantize bf16_pass_s0");
            assert!(summary.quantized_bytes < summary.original_bytes);
            let q0_hdr = SafetensorsHeaderIndex::open_header_only(
                &out_dir.join("model-00001-of-00002.safetensors"),
            )
            .expect("open pass q0");
            assert!(
                q0_hdr.file_len > orig_s0_len,
                "test setup: stamped Passthrough shard 0 ({}) should exceed original ({})",
                q0_hdr.file_len,
                orig_s0_len
            );
            assert_eq!(
                q0_hdr
                    .metadata
                    .get("bitlock.sampling.top_k")
                    .map(String::as_str),
                Some("20"),
                "bf16_pass_s0: Passthrough shard 0 must stamp when total checkpoint shrinks"
            );
            std::fs::remove_file(out_dir.join("generation_config.json")).expect("rm gen");
            std::fs::remove_file(out_dir.join("config.json")).expect("rm cfg");
            let recovered =
                CheckpointSamplingDefaults::resolve_from_dir(&out_dir).expect("recover pass");
            assert_eq!(recovered.top_k, 20);
            assert_eq!(recovered.eos_token_ids, vec![151645, 151643]);
        }

        // Case 3: FP8 multi-shard where shard 0 imports cross-shard split-2D MoE experts from shard 1.
        {
            let in_dir = root.join("fp8_reloc/in");
            let out_dir = root.join("fp8_reloc/out");
            std::fs::create_dir_all(&in_dir).expect("mkdir fp8_reloc");
            std::fs::write(in_dir.join("generation_config.json"), gen_json).expect("write gen");
            std::fs::write(in_dir.join("config.json"), cfg_json).expect("write cfg");

            let (m, k) = (128usize, 256usize);
            let mk_fp8 = |seed: usize| -> Vec<u8> {
                (0..m * k)
                    .map(|i| 0x38u8 | (((i + seed) & 0x03) as u8))
                    .collect()
            };
            let sc_bf16 = 0x3F80u16.to_le_bytes().to_vec();

            let orig_s0_len = write_aligned_safetensors(
                &in_dir.join("model-00001-of-00002.safetensors"),
                &empty_meta,
                &[
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.0.gate_proj.weight".to_string(),
                        dtype: "F8_E4M3".to_string(),
                        shape: vec![m, k],
                        data: mk_fp8(0),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.0.gate_proj.weight_scale".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![1],
                        data: sc_bf16.clone(),
                    },
                ],
            )
            .expect("write fp8 s0");
            let orig_s1_len = write_aligned_safetensors(
                &in_dir.join("model-00002-of-00002.safetensors"),
                &empty_meta,
                &[
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.1.gate_proj.weight".to_string(),
                        dtype: "F8_E4M3".to_string(),
                        shape: vec![m, k],
                        data: mk_fp8(1),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.1.gate_proj.weight_scale".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![1],
                        data: sc_bf16.clone(),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.2.gate_proj.weight".to_string(),
                        dtype: "F8_E4M3".to_string(),
                        shape: vec![m, k],
                        data: mk_fp8(2),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.2.gate_proj.weight_scale".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![1],
                        data: sc_bf16.clone(),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.3.gate_proj.weight".to_string(),
                        dtype: "F8_E4M3".to_string(),
                        shape: vec![m, k],
                        data: mk_fp8(3),
                    },
                    OutputTensor {
                        name: "model.layers.0.mlp.experts.3.gate_proj.weight_scale".to_string(),
                        dtype: "BF16".to_string(),
                        shape: vec![1],
                        data: sc_bf16,
                    },
                ],
            )
            .expect("write fp8 s1");

            let summary =
                quantize_fp8_checkpoint_dir(&in_dir, &out_dir, &QuantizeConfig::default())
                    .expect("quantize fp8_reloc");
            assert_eq!(summary.fused_moe_slabs, 1);
            let q0_hdr = SafetensorsHeaderIndex::open_header_only(
                &out_dir.join("model-00001-of-00002.safetensors"),
            )
            .expect("open fp8 q0");
            assert!(
                q0_hdr.file_len > orig_s0_len,
                "test setup: relocated FP8 shard 0 ({}) should exceed pre-import shard 0 ({})",
                q0_hdr.file_len,
                orig_s0_len
            );
            assert!(
                summary.quantized_bytes < orig_s0_len + orig_s1_len,
                "fp8_reloc must strictly shrink total checkpoint bytes"
            );
            assert_eq!(
                q0_hdr
                    .metadata
                    .get("bitlock.sampling.top_k")
                    .map(String::as_str),
                Some("20"),
                "fp8_reloc: shard 0 must stamp bitlock.sampling.* despite cross-shard MoE imports"
            );
        }

        // Case 4: Non-shrinking pure-Passthrough multi-shard checkpoint must NOT bloat (`Rule #1`).
        {
            let in_dir = root.join("bf16_nobloat/in");
            let out_dir = root.join("bf16_nobloat/out");
            std::fs::create_dir_all(&in_dir).expect("mkdir bf16_nobloat");
            std::fs::write(in_dir.join("generation_config.json"), gen_json).expect("write gen");
            std::fs::write(in_dir.join("config.json"), cfg_json).expect("write cfg");

            let norm_1d: Vec<u8> = (0..128).flat_map(|_| 0x3F80u16.to_le_bytes()).collect();
            let orig_s0 = write_aligned_safetensors(
                &in_dir.join("model-00001-of-00002.safetensors"),
                &empty_meta,
                &[OutputTensor {
                    name: "model.norm0.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![128],
                    data: norm_1d.clone(),
                }],
            )
            .expect("write nobloat s0");
            let orig_s1 = write_aligned_safetensors(
                &in_dir.join("model-00002-of-00002.safetensors"),
                &empty_meta,
                &[OutputTensor {
                    name: "model.norm1.weight".to_string(),
                    dtype: "BF16".to_string(),
                    shape: vec![128],
                    data: norm_1d,
                }],
            )
            .expect("write nobloat s1");

            let _summary =
                quantize_bf16_checkpoint_dir(&in_dir, &out_dir, QuantizeConfig::default())
                    .expect("quantize nobloat");
            let q0_hdr = SafetensorsHeaderIndex::open_header_only(
                &out_dir.join("model-00001-of-00002.safetensors"),
            )
            .expect("open nobloat q0");
            // Adding > 256 B of metadata cannot fit in free padding and total checkpoint did not shrink.
            assert!(
                q0_hdr
                    .metadata
                    .keys()
                    .all(|k| !k.starts_with("bitlock.sampling.")),
                "non-shrinking checkpoint must skip >256B sampling metadata stamp to avoid bloat (orig={}, q0={})",
                orig_s0 + orig_s1,
                q0_hdr.file_len
            );
        }
    }
}
