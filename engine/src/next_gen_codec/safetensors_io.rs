// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Strict `256 B`-aligned `.safetensors` reader and writer for `lossless_dyadic_integer_v1`.
//!
//! Guarantees:
//! - `(8 + header_len_u64) % 256 == 0` via trailing ASCII space (`0x20`) padding in JSON header.
//! - Every tensor's `data_offsets[0] % 256 == 0` for zero-copy `mmap -> VkBuffer` in-place binding.
//! - Preserves arbitrary original `"__metadata__"` keys while writing `"codec_schema_version"`,
//!   `"codec_family"`, `"speculative_mode"`, and `"tensor_descriptors_json"`.
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `next_gen_runtime`.
//! Calls: `binary_format::{align_up_256, SAFETENSORS_ALIGN_BYTES}`.

use crate::next_gen_codec::binary_format::{align_up_256, SAFETENSORS_ALIGN_BYTES};
use serde_json::{Map, Value};
use std::collections::BTreeMap;
use std::fs::File;
use std::io::{BufWriter, Read, Seek, SeekFrom, Write};
use std::ops::Deref;
use std::os::unix::io::AsRawFd;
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

    /// Read a single tensor's raw bytes on demand via seek (`0` full-shard load).
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, String> {
        let meta = self
            .tensors
            .get(name)
            .ok_or_else(|| format!("Tensor '{}' not found in {}", name, self.path.display()))?;
        let len = meta.data_offsets[1] - meta.data_offsets[0];
        let mut file = File::open(&self.path)
            .map_err(|e| format!("Failed to open {}: {}", self.path.display(), e))?;
        let offset = (self.payload_offset + meta.data_offsets[0]) as u64;
        file.seek(SeekFrom::Start(offset))
            .map_err(|e| format!("Failed to seek {}: {}", self.path.display(), e))?;
        let mut buf = vec![0u8; len];
        file.read_exact(&mut buf)
            .map_err(|e| format!("Failed to read '{}' from {}: {}", name, self.path.display(), e))?;
        Ok(buf)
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

/// RAII read-only `libc::mmap` backing for zero-copy `.safetensors` reads (`D-14`).
struct MmapBacking {
    ptr: *mut libc::c_void,
    len: usize,
}

// SAFETY: Read-only `MAP_PRIVATE` mapping is immutable and safe to share across threads.
unsafe impl Send for MmapBacking {}
unsafe impl Sync for MmapBacking {}

impl MmapBacking {
    fn map_file(file: &File, len: usize, path: &Path) -> Result<Self, String> {
        if len == 0 {
            return Ok(Self {
                ptr: std::ptr::null_mut(),
                len: 0,
            });
        }
        // SAFETY: `fd` is an open file descriptor of length `len > 0`; `PROT_READ | MAP_PRIVATE`
        // creates an immutable read-only mapping owned by this RAII struct.
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_PRIVATE,
                file.as_raw_fd(),
                0,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(format!("libc::mmap failed for {}", path.display()));
        }
        Ok(Self { ptr, len })
    }

    #[inline]
    fn as_slice(&self) -> &[u8] {
        if self.len == 0 || self.ptr.is_null() {
            &[]
        } else {
            // SAFETY: `ptr` is valid for `len` bytes for the lifetime of `self`.
            unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
        }
    }
}

impl Drop for MmapBacking {
    fn drop(&mut self) {
        if self.len > 0 && !self.ptr.is_null() {
            // SAFETY: `ptr` and `len` came directly from `libc::mmap`.
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
        }
    }
}

impl std::fmt::Debug for MmapBacking {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmapBacking").field("len", &self.len).finish()
    }
}

#[derive(Debug)]
enum FileBacking {
    Owned(Vec<u8>),
    Mmap(MmapBacking),
}

impl Deref for FileBacking {
    type Target = [u8];

    #[inline]
    fn deref(&self) -> &[u8] {
        match self {
            FileBacking::Owned(v) => v.as_slice(),
            FileBacking::Mmap(m) => m.as_slice(),
        }
    }
}

/// Loaded `.safetensors` file (zero-copy `mmap` on disk or owned bytes in memory,
/// plus optional cross-shard imported tensors).
#[derive(Debug)]
pub struct LoadedSafetensors {
    pub metadata: BTreeMap<String, String>,
    pub tensors: BTreeMap<String, SafetensorMeta>,
    pub payload_offset: usize,
    backing: FileBacking,
    imported_tensors: BTreeMap<String, Vec<u8>>,
}

impl LoadedSafetensors {
    /// Zero-copy `mmap` open and parse of a `.safetensors` file from disk (`D-14`).
    pub fn open(path: &Path) -> Result<Self, String> {
        let file = File::open(path)
            .map_err(|e| format!("Failed to open {}: {}", path.display(), e))?;
        let file_len = file
            .metadata()
            .map_err(|e| format!("Failed to stat {}: {}", path.display(), e))?
            .len() as usize;
        let mmap = MmapBacking::map_file(&file, file_len, path)?;
        Self::from_backing(FileBacking::Mmap(mmap))
    }

    /// Parse a `.safetensors` buffer from owned bytes.
    pub fn from_bytes(raw_file: Vec<u8>) -> Result<Self, String> {
        Self::from_backing(FileBacking::Owned(raw_file))
    }

    fn from_backing(backing: FileBacking) -> Result<Self, String> {
        let slice: &[u8] = &backing;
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
            backing,
            imported_tensors: BTreeMap::new(),
        })
    }

    /// Total byte length of the backing `.safetensors` file.
    #[inline]
    pub fn file_len(&self) -> usize {
        self.backing.len()
    }

    /// Borrow the raw little-endian bytes of a tensor (`0` copy for mapped tensors).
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

    /// Import a tensor's bytes from another shard without mutating a read-only `mmap`.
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

fn collect_safetensors_paths(path: &Path) -> Vec<PathBuf> {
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
            if name.ends_with(".lsi4_desc")
                || name.ends_with(".lsi4_plane")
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
