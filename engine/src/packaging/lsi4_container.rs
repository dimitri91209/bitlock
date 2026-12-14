// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Version 0.2 (`LSI4\x02`) and version 0.3 (`LSI4\x03`) dual-dispatch `.lsi4` streaming container
//! reader, writer, memory-mapped (`mmap`) zero-copy accessor, strict end-of-file (`EOF`) verifier,
//! and Shannon-entropy / tier-distribution inspector.
//!
//! Ordered top-to-bottom in chronological execution order:
//! 1. Container magic tags, header flags, codec identifiers, and 24-byte / 32-byte chunk headers
//!    (`ChunkHeader`, `ChunkHeaderV3`, `FooterChunkEntry`).
//! 2. Read-only POSIX memory-mapped zero-copy `.lsi4` file accessor (`MmapLsi4File`) validating
//!    `CRC32C` header checksums and strict-`EOF` footer offsets on open.
//! 3. Streaming options, JSON report schemas (`QuantizeSummary`, `DequantizeSummary`, `InspectReport`,
//!    `VerifyReport`), and bounded-RAM `.safetensors -> .lsi4` version 0.2 and version 0.3 encoders.
//! 4. Dual-dispatch streaming reader (`Lsi4StreamReader`), chunk payload decoder, `.lsi4 -> .safetensors`
//!    dequantizer, tier/entropy accumulator (`RunningInspector`), verifier, and inspector.
//!
//! Used by: `crate::packaging::checkpoint_packager`, `crate::stream`, `crate::runtime_exec`,
//! `crate::cli::commands_quantize`, and integration tests in `engine/tests/`.
//! Calls: `crate::common::{binary_io, checksum, disable_flags, dtypes, float_formats, gpu_abi_layout, safetensors_header}`,
//! `crate::codec::{cascade_selector, descriptor_types}`, and `crate::packaging::{memory_budget, safetensors_io}`.

use crate::codec::cascade_selector::{
    decode_float_chunk, decode_nvfp4_chunk, decode_cascade_chunk, encode_cascade_chunk, encode_bitlock_v3,
};
use crate::codec::descriptor_types::{
    parse_cascade_tags, parse_v3_payload_directory, BitLockV3EncodeSpec, QuantTier, QuantTierStats,
    QuantTierV3,
};
use crate::common::binary_io::{
    ensure_rlimit_nofile_4096, fadvise_dontneed_range, hex_encode, host_page_size, pad8,
    read_proc_self_rss_kib,
};
use crate::common::checksum::{crc32c, crc32c_update};
use crate::common::disable_flags::DisabledDtypesMask;
use crate::common::dtypes::{
    passthrough_elem_width, safetensors_dtype_to_code, DtypeCode, FloatFormat, CascadeInputFormat,
    DTYPE_CODE_F64, DTYPE_CODE_I4_PACKED, DTYPE_CODE_NVFP4, DTYPE_CODE_U4_PACKED,
};
use crate::common::float_formats::canonical_neg_zero_flush;
use crate::common::gpu_abi_layout::{
    parse_v3_payload_directory_slice, v3_plane_slice, AccuracyMode, BasisFlags, ResidencyHint,
    RuntimeIntPrecisionTier, TensorRole, TensorRuntimeDesc, CODEC_BITLOCK_V3,
    DESC_FLAG_HAS_W_SUM, DESC_FLAG_IS_PASSTHROUGH,
    DESC_FLAG_STRICT, DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_PASSTHROUGH,
    ENC_LEGACY_CASCADE_V2_COMPAT, LSI4_DESC_MAGIC_V3, LSI4_MULTI_CHUNK_MAGIC, PLANE_FLAG_CSR_PATCH,
    PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD,
};
use crate::common::safetensors_header::{
    build_safetensors_header_json, is_companion_tensor_name, parse_safetensors_header, TensorMeta,
};
use crate::packaging::memory_budget::MemBudget;
use crate::packaging::safetensors_io::{
    compute_checkpoint_downstream_alphas, decode_compact_st_header, decode_bitlock_v3_chunk_adapter,
    denormalize_lsi4_packed_chunk_if_needed, detect_all_companions,
    detect_checkpoint_activation_dtype, detect_nvfp4_tensor_names, encode_compact_st_header,
    neg_zero_canonicalize_slice, read_scalar_f32_from_file, resolve_bitlock_v3_encode_role,
    resolve_tensor_encode_policy,
    v3_payload_plane_a_and_b_bytes, validate_v3_payload_disabled_dtypes, OutSink, PackLayout,
};
use crate::packaging::tensor_role_policy::{
    align_chunk_rows_for_role, can_quantize_safetensors_tensor, classify_tensor_role,
    detect_tie_word_embeddings, is_tied_embed_source_tensor, resolve_matrix_geometry_for_role,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs::File;
use std::io::{self, BufReader, Read, Seek, SeekFrom, Write};
#[cfg(unix)]
use std::os::unix::io::AsRawFd;
#[cfg(target_os = "windows")]
use std::os::windows::io::AsRawHandle;
use std::ptr::NonNull;
use std::time::Instant;

// ============================================================================
// Stage 1: Container Magic Tags, Header Flags, Codec Codes & Chunk Wire Structs
// ============================================================================

/// 8-byte preamble magic (`b"LSI4\x02\x00\x00\x00"`) identifying a version 0.2 `.lsi4` container.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming`, `checkpoint_packager`, and tests.
/// Calls: None (constant).
pub const LSI4_MAGIC: &[u8; 8] = b"LSI4\x02\x00\x00\x00";

/// 8-byte trailer magic (`b"LSI4END\x02"`) terminating a version 0.2 `.lsi4` container footer.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming`, and tests.
/// Calls: None (constant).
pub const LSI4_END_MAGIC: &[u8; 8] = b"LSI4END\x02";

/// 8-byte preamble magic (`b"LSI4\x03\x00\x00\x00"`) identifying a version 0.3 `.lsi4` container.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming_v3`, `checkpoint_packager`, and tests.
/// Calls: None (constant).
pub const LSI4_V3_MAGIC: &[u8; 8] = b"LSI4\x03\x00\x00\x00";

/// 8-byte trailer magic (`b"LSI4END\x03"`) terminating a version 0.3 `.lsi4` container footer.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming_v3`, and tests.
/// Calls: None (constant).
pub const LSI4_V3_END_MAGIC: &[u8; 8] = b"LSI4END\x03";

/// 32-bit sentinel (`0xFFFF_FFFF`) marking the end of the chunk stream and start of the `.lsi4` footer index.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming`, and `quantize_safetensors_streaming_v3`.
/// Calls: None (constant).
pub const FOOTER_SENTINEL_TENSOR_ID: u32 = 0xFFFF_FFFF;

/// Container header flag bit 0 (`1 << 0`): strict bitwise (`0.0`-ULP, `-0.0` preserving) quantization.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, and `.lsi4` writers.
/// Calls: None (constant).
pub const LSI4_FLAG_STRICT: u32 = 1 << 0;

/// Container header flag bit 1 (`1 << 1`): input `.safetensors` was subsetted via `--max-tensors`.
/// Used by: `Lsi4StreamReader`, `verify_lsi4_against_safetensors`, and `.lsi4` writers.
/// Calls: None (constant).
pub const LSI4_FLAG_SLICED: u32 = 1 << 1;

/// Container header flag bit 2 (`1 << 2`): version 0.3 `LSI4\x03` extension header and descriptor table active.
/// Used by: `quantize_safetensors_streaming_v3` and `crate::stream`.
/// Calls: None (constant).
pub const LSI4_FLAG_V3: u32 = 1 << 2;

/// Container header flag bit 3 (`1 << 3`): compact `0.0`-ULP output-referred accuracy mode active.
/// Used by: `quantize_safetensors_streaming_v3` and `crate::stream`.
/// Calls: None (constant).
pub const LSI4_FLAG_OUTPUT_REFERRED: u32 = 1 << 3;

/// Container header flag bit 4 (`1 << 4`): `.safetensors` header stored in `b"CH"` compact binary format.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming_v3`, and tests.
/// Calls: None (constant).
pub const LSI4_FLAG_COMPACT_HEADER: u32 = 1 << 4;

/// Container header flag bit 5 (`1 << 5`): frameless raw passthrough shard guaranteeing `output_bytes <= input_bytes`.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming_v3`, and tests.
/// Calls: None (constant).
pub const LSI4_FLAG_PASSTHROUGH_SHARD: u32 = 1 << 5;

/// Legacy chunk codec code (`0`): 7-substream `BAOST-4` floating-point octave-sliced encoding.
/// Used by: `decode_octave_2of4_clz_compact_payload`, `decode_chunk_payload_any`, and `crate::runtime_exec`.
/// Calls: None (constant).
pub const CODEC_OCTAVE_2OF4_CLZ_FLOAT: u8 = 0;

/// Chunk codec code (`1`): direct 2-nibbles-per-byte `NVFP4` (`E2M1`) passthrough.
/// Used by: `quantize_safetensors_streaming`, `encode_bitlock_v3_chunk_spec`, `decode_chunk_payload_any`, and `crate::runtime_exec`.
/// Calls: None (constant).
pub const CODEC_DIRECT_NVFP4: u8 = 1;

/// Chunk codec code (`2`): unquantized native element byte passthrough.
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, `decode_chunk_payload_any`, `checkpoint_packager`, and `crate::runtime_exec`.
/// Calls: None (constant).
pub const CODEC_PASSTHROUGH: u8 = 2;

/// Version 0.2 chunk codec code (`3`): 7-tier `TOPS-Cascade` block-tagged encoding (`CODEC_CASCADE_V2`).
/// Used by: `quantize_safetensors_streaming`, `decode_chunk_payload_any`, `observe_payload_quant_tiers`, and `crate::runtime_exec`.
/// Calls: None (constant).
pub const CODEC_CASCADE_V2: u8 = 3;

/// Legacy chunk codec code (`4`): 7-substream `BAOST-4` `NVFP4` encoding.
/// Used by: `decode_octave_2of4_clz_compact_payload`, `decode_chunk_payload_any`, and `crate::runtime_exec`.
/// Calls: None (constant).
pub const CODEC_OCTAVE_2OF4_CLZ_NVFP4: u8 = 4;

/// Compatibility alias for `LSI4_DESC_MAGIC_V3` (`0x3349_534C`, `"LSI3"`).
/// Used by: `crate::stream::TENSOR_RUNTIME_DESC_MAGIC`.
/// Calls: None (constant).
pub const TENSOR_RUNTIME_DESC_MAGIC: u32 = LSI4_DESC_MAGIC_V3;

/// Compatibility alias for `LSI4_MULTI_CHUNK_MAGIC` (`0x434D_334C`, `"L3MC"`).
/// Used by: `checkpoint_packager`, `crate::stream`, and `engine/tests/v03_streaming_packager.rs`.
/// Calls: None (constant).
pub const MULTI_CHUNK_MAGIC: u32 = LSI4_MULTI_CHUNK_MAGIC;

/// Compatibility alias for `DESC_FLAG_HAS_W_SUM` (`1 << 4`).
/// Used by: `crate::stream::DESC_FLAG_HAS_WSUM`.
/// Calls: None (constant).
pub const DESC_FLAG_HAS_WEIGHT_SUM: u16 = DESC_FLAG_HAS_W_SUM;

/// Compatibility alias for `DESC_FLAG_HAS_POST_SCALE` (`1 << 7`).
/// Used by: `crate::stream::DESC_FLAG_HAS_POST_SCALE_SDOWN`.
/// Calls: None (constant).

/// 24-byte little-endian wire header preceding every version 0.2 chunk (and forming the base of `ChunkHeaderV3`).
///
/// Exactness: `4 + 4 + 8 + 4 + 4 * 1 == 24` bytes (`8`-byte multiple), so adding the 8-byte
/// `[stored_len, orig_raw_len]` length pair keeps every chunk payload 8-byte aligned for zero-copy `mmap`.
///
/// Used by: `ChunkHeaderV3`, `MmapLsi4File`, `Lsi4StreamReader`, `quantize_safetensors_streaming`,
/// `RunningInspector`, and `checkpoint_packager`.
/// Calls: `ChunkHeader::write_le`, `ChunkHeader::from_bytes`, `ChunkHeader::read_after_tensor_id`.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ChunkHeader {
    /// Zero-based tensor index within the `.safetensors` header table (`0xFFFF_FFFF` reserved for footer sentinel).
    pub tensor_id: u32,
    /// Zero-based sequential chunk index within `tensor_id`.
    pub chunk_idx: u32,
    /// Starting scalar/storage element offset of this chunk inside `tensor_id`.
    pub elem_offset: u64,
    /// Number of scalar/storage elements stored in this chunk.
    pub num_elems: u32,
    /// Chunk codec identifier (`CODEC_PASSTHROUGH`, `CODEC_CASCADE_V2`, `CODEC_BITLOCK_V3`, etc.).
    pub codec: u8,
    /// Bit flags encoding strictness (`0x01`), uniform tier (`0x02`), and `GPTQ` (`0x04`) / `AWQ` (`0x08`) transpose tags.
    pub mode_flags: u8,
    /// Nominal 4-bit slice count of the source data type.
    pub n_slices: u8,
    /// Canonical C-ABI `dtype_code` (`1..=20`) of the source tensor.
    pub dtype_code: u8,
}

impl ChunkHeader {
    /// Serialize all 24 bytes of `self` in little-endian wire order to `w`.
    ///
    /// Used by: `ChunkHeaderV3::write_le` and `quantize_safetensors_streaming`.
    /// Calls: `Write::write_all`.
    pub fn write_le<W: Write>(&self, w: &mut W) -> io::Result<()> {
        w.write_all(&self.tensor_id.to_le_bytes())?;
        w.write_all(&self.chunk_idx.to_le_bytes())?;
        w.write_all(&self.elem_offset.to_le_bytes())?;
        w.write_all(&self.num_elems.to_le_bytes())?;
        w.write_all(&[self.codec, self.mode_flags, self.n_slices, self.dtype_code])?;
        Ok(())
    }

    /// Parse a 24-byte little-endian slice into a `ChunkHeader`.
    ///
    /// Used by: `ChunkHeaderV3::from_bytes` and `MmapLsi4File::chunk_payload_slice_v3`.
    /// Calls: `u32::from_le_bytes`, `u64::from_le_bytes`.
    pub fn from_bytes(buf: &[u8; 24]) -> Self {
        ChunkHeader {
            tensor_id: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            chunk_idx: u32::from_le_bytes([buf[4], buf[5], buf[6], buf[7]]),
            elem_offset: u64::from_le_bytes([
                buf[8], buf[9], buf[10], buf[11], buf[12], buf[13], buf[14], buf[15],
            ]),
            num_elems: u32::from_le_bytes([buf[16], buf[17], buf[18], buf[19]]),
            codec: buf[20],
            mode_flags: buf[21],
            n_slices: buf[22],
            dtype_code: buf[23],
        }
    }

    /// Read the remaining 20 bytes of a `ChunkHeader` from `r` after `tensor_id` has already been read
    /// and checked against `FOOTER_SENTINEL_TENSOR_ID`.
    ///
    /// Used by: `ChunkHeaderV3::read_after_tensor_id` and `Lsi4StreamReader::next_chunk`.
    /// Calls: `Read::read_exact`.
    pub fn read_after_tensor_id<R: Read>(tensor_id: u32, r: &mut R) -> io::Result<Self> {
        let mut buf = [0u8; 20];
        r.read_exact(&mut buf)?;
        Ok(ChunkHeader {
            tensor_id,
            chunk_idx: u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]),
            elem_offset: u64::from_le_bytes([
                buf[4], buf[5], buf[6], buf[7], buf[8], buf[9], buf[10], buf[11],
            ]),
            num_elems: u32::from_le_bytes([buf[12], buf[13], buf[14], buf[15]]),
            codec: buf[16],
            mode_flags: buf[17],
            n_slices: buf[18],
            dtype_code: buf[19],
        })
    }
}

/// 32-byte little-endian wire header preceding every version 0.3 (`LSI4\x03`) chunk (`24`-byte `ChunkHeader`
/// base plus `8`-byte version 0.3 tier/basis/accuracy/disable-mask extension).
///
/// Exactness: `24 + 8 == 32` bytes (`8`-byte multiple), preserving 8-byte payload alignment across all chunks.
///
/// Used by: `MmapLsi4File`, `Lsi4StreamReader`, and `quantize_safetensors_streaming_v3`.
/// Calls: `ChunkHeader` serialization helpers.
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct ChunkHeaderV3 {
    /// 24-byte version 0.2 compatible base chunk header.
    pub base: ChunkHeader,
    /// Bitmask of `QuantTierV3` tiers present in this chunk.
    pub tier_mask: u8,
    /// Orthogonal transform basis flags (`BasisFlags`) applied to this chunk.
    pub basis_flags: u8,
    /// Effective lossless accuracy mode (`0` strict bitwise, `1` compact `0.0`-ULP output-referred) used when encoding this chunk.
    pub accuracy_mode: u8,
    /// Number of residual refinement planes in this chunk (`0` default).
    pub residual_depth: u8,
    /// Reserved layout flags (`u16` little-endian).
    pub layout_flags: u16,
    /// Low 16 bits of the `DisabledDtypesMask` enforced on this chunk.
    pub disabled_dtypes_lo: u16,
}

impl ChunkHeaderV3 {
    /// Serialize all 32 bytes of `self` in little-endian wire order to `w`.
    ///
    /// Used by: `quantize_safetensors_streaming_v3`.
    /// Calls: `ChunkHeader::write_le`, `Write::write_all`.
    pub fn write_le<W: Write>(&self, w: &mut W) -> io::Result<()> {
        self.base.write_le(w)?;
        w.write_all(&[
            self.tier_mask,
            self.basis_flags,
            self.accuracy_mode,
            self.residual_depth,
        ])?;
        w.write_all(&self.layout_flags.to_le_bytes())?;
        w.write_all(&self.disabled_dtypes_lo.to_le_bytes())?;
        Ok(())
    }

    /// Parse a 32-byte little-endian slice into a `ChunkHeaderV3`.
    ///
    /// Used by: `MmapLsi4File::chunk_payload_slice_v3`.
    /// Calls: `ChunkHeader::from_bytes`, `u16::from_le_bytes`.
    pub fn from_bytes(buf: &[u8; 32]) -> Self {
        let base_arr: &[u8; 24] = buf[0..24].try_into().unwrap();
        Self {
            base: ChunkHeader::from_bytes(base_arr),
            tier_mask: buf[24],
            basis_flags: buf[25],
            accuracy_mode: buf[26],
            residual_depth: buf[27],
            layout_flags: u16::from_le_bytes([buf[28], buf[29]]),
            disabled_dtypes_lo: u16::from_le_bytes([buf[30], buf[31]]),
        }
    }

    /// Read the remaining 28 bytes of a `ChunkHeaderV3` from `r` after `tensor_id` has been read.
    ///
    /// Used by: `Lsi4StreamReader::next_chunk`.
    /// Calls: `ChunkHeader::read_after_tensor_id`, `Read::read_exact`.
    pub fn read_after_tensor_id<R: Read>(tensor_id: u32, r: &mut R) -> io::Result<Self> {
        let base = ChunkHeader::read_after_tensor_id(tensor_id, r)?;
        let mut ext = [0u8; 8];
        r.read_exact(&mut ext)?;
        Ok(Self {
            base,
            tier_mask: ext[0],
            basis_flags: ext[1],
            accuracy_mode: ext[2],
            residual_depth: ext[3],
            layout_flags: u16::from_le_bytes([ext[4], ext[5]]),
            disabled_dtypes_lo: u16::from_le_bytes([ext[6], ext[7]]),
        })
    }
}

/// 24-byte random-access chunk index record stored inside the `.lsi4` footer table.
///
/// Exactness: Records exact 8-byte-aligned `file_offset` and total `byte_len` for each `(tensor_id, chunk_idx)`
/// so `MmapLsi4File` slices directly into mapped pages in `O(1)` time without scanning preceding chunks.
///
/// Used by: `MmapLsi4File`, `quantize_safetensors_streaming`, `quantize_safetensors_streaming_v3`,
/// `crate::runtime_exec`, and `engine/tests/v03_streaming_packager.rs`.
/// Calls: None (plain index struct).
#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
pub struct FooterChunkEntry {
    /// Zero-based tensor identifier matching `ChunkHeader::tensor_id`.
    pub tensor_id: u32,
    /// Zero-based chunk index within `tensor_id`.
    pub chunk_idx: u32,
    /// Absolute 8-byte-aligned byte offset of the chunk header in the `.lsi4` file.
    pub file_offset: u64,
    /// Total framed byte length of the chunk (header + 8-byte lengths + padded payload).
    pub byte_len: u64,
}

// ============================================================================
// Stage 2: Read-Only POSIX `mmap` Zero-Copy `.lsi4` Container Reader
// ============================================================================

/// Read-only POSIX memory-mapped (`mmap`) `.lsi4` container providing validated zero-copy 8-byte-aligned
/// payload slices across version 0.2 (`LSI4\x02`), version 0.3 (`LSI4\x03`), and frameless passthrough shards.
///
/// Used by: `crate::runtime_exec` (`Lsi4ModelHandle`) and `engine/tests/v03_streaming_packager.rs`.
/// Calls: `libc::mmap`, `libc::madvise`, `libc::munmap`, `crc32c`, `crc32c_update`,
/// `decode_compact_st_header`, `parse_safetensors_header`, `detect_all_companions`, `TensorRuntimeDesc::from_bytes`.
pub struct MmapLsi4File {
    ptr: NonNull<u8>,
    len: usize,
    #[cfg(target_os = "windows")]
    win_map_handle: *mut std::ffi::c_void,
    #[cfg(not(any(unix, target_os = "windows")))]
    _owned_backing: Vec<u8>,
    is_v3: bool,
    bitwise_strict: bool,
    is_passthrough_shard: bool,
    disabled_dtypes_mask: u32,
    accuracy_mode: u8,
    hdr_json: Vec<u8>,
    footer_entries: Vec<FooterChunkEntry>,
    runtime_descs: Vec<TensorRuntimeDesc>,
}

impl MmapLsi4File {
    /// Memory-map `path` read-only (`PROT_READ`, `MAP_PRIVATE`) and validate its header `CRC32C`,
    /// footer sentinel, strict end-of-file length (`0` trailing bytes), and `TensorRuntimeDesc` table.
    ///
    /// Used by: `crate::runtime_exec` and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: `File::open`, `libc::mmap`, `libc::madvise`, `MmapLsi4File::parse_and_validate_index`.
    pub fn open(path: &str) -> Result<Self, String> {
        let f =
            File::open(path).map_err(|e| format!("failed to open '{}' for mmap: {}", path, e))?;
        let meta = f
            .metadata()
            .map_err(|e| format!("failed to stat '{}' for mmap: {}", path, e))?;
        let len = usize::try_from(meta.len())
            .map_err(|_| format!("file '{}' exceeds platform usize address space", path))?;
        if len < 32 {
            return Err("file too small to be a valid .lsi4 container".to_string());
        }
        #[cfg(unix)]
        let ptr = {
            let raw_ptr = unsafe {
                libc::mmap(
                    std::ptr::null_mut(),
                    len,
                    libc::PROT_READ,
                    libc::MAP_PRIVATE,
                    f.as_raw_fd(),
                    0,
                )
            };
            if raw_ptr == libc::MAP_FAILED {
                return Err(format!("libc::mmap failed for '{}'", path));
            }
            unsafe {
                let _ = libc::madvise(raw_ptr, len, libc::MADV_SEQUENTIAL);
            }
            NonNull::new(raw_ptr as *mut u8)
                .ok_or_else(|| "libc::mmap returned null pointer".to_string())?
        };
        #[cfg(target_os = "windows")]
        let (ptr, win_map_handle) = {
            const PAGE_READONLY: u32 = 0x02;
            const FILE_MAP_READ: u32 = 0x0004;
            #[link(name = "kernel32")]
            extern "system" {
                fn CreateFileMappingW(
                    h_file: *mut std::ffi::c_void,
                    lp_attrs: *mut std::ffi::c_void,
                    fl_protect: u32,
                    dw_max_size_high: u32,
                    dw_max_size_low: u32,
                    lp_name: *const u16,
                ) -> *mut std::ffi::c_void;
                fn MapViewOfFile(
                    h_file_mapping_object: *mut std::ffi::c_void,
                    dw_desired_access: u32,
                    dw_file_offset_high: u32,
                    dw_file_offset_low: u32,
                    dw_number_of_bytes_to_map: usize,
                ) -> *mut std::ffi::c_void;
                fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
            }
            let h_map = unsafe {
                CreateFileMappingW(
                    f.as_raw_handle() as *mut std::ffi::c_void,
                    std::ptr::null_mut(),
                    PAGE_READONLY,
                    0,
                    0,
                    std::ptr::null(),
                )
            };
            if h_map.is_null() {
                return Err(format!("Win32 CreateFileMappingW failed for '{}'", path));
            }
            let raw_ptr = unsafe { MapViewOfFile(h_map, FILE_MAP_READ, 0, 0, len) };
            if raw_ptr.is_null() {
                unsafe {
                    let _ = CloseHandle(h_map);
                }
                return Err(format!("Win32 MapViewOfFile failed for '{}'", path));
            }
            let ptr = NonNull::new(raw_ptr as *mut u8)
                .ok_or_else(|| "Win32 MapViewOfFile returned null pointer".to_string())?;
            (ptr, h_map)
        };
        #[cfg(not(any(unix, target_os = "windows")))]
        let (ptr, mut _owned_backing) = {
            let mut buf = Vec::with_capacity(len);
            let mut f_read = f;
            f_read
                .read_to_end(&mut buf)
                .map_err(|e| format!("failed reading '{}' for fallback mmap: {}", path, e))?;
            let ptr = NonNull::new(buf.as_mut_ptr())
                .ok_or_else(|| "fallback mmap buffer was null".to_string())?;
            (ptr, buf)
        };
        let mut obj = Self {
            ptr,
            len,
            #[cfg(target_os = "windows")]
            win_map_handle,
            #[cfg(not(any(unix, target_os = "windows")))]
            _owned_backing,
            is_v3: false,
            bitwise_strict: false,
            is_passthrough_shard: false,
            disabled_dtypes_mask: 0,
            accuracy_mode: 0,
            hdr_json: Vec::new(),
            footer_entries: Vec::new(),
            runtime_descs: Vec::new(),
        };
        obj.parse_and_validate_index()?;
        Ok(obj)
    }

    /// Parse and verify the version 0.2 or version 0.3 header, `CRC32C` digest, strict-`EOF` footer,
    /// chunk index, and `64`-byte `TensorRuntimeDesc` table in-place over the mapped byte slice.
    ///
    /// Used by: `MmapLsi4File::open`.
    /// Calls: `pad8`, `decode_compact_st_header`, `crc32c`, `crc32c_update`,
    /// `parse_safetensors_header`, `detect_all_companions`, `classify_tensor_role`,
    /// `safetensors_dtype_to_code`, `TensorRuntimeDesc::from_bytes`.
    fn parse_and_validate_index(&mut self) -> Result<(), String> {
        let bytes = unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) };
        let magic = &bytes[0..8];
        if magic == LSI4_MAGIC {
            self.is_v3 = false;
            let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
            self.bitwise_strict = (flags & LSI4_FLAG_STRICT) != 0;
            let meta_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            if 16 + meta_len > bytes.len() {
                return Err("LSI4 v0.2 header truncated".to_string());
            }
            self.hdr_json = bytes[16..16 + meta_len].to_vec();
            if bytes.len() < 16 + 80 || &bytes[bytes.len() - 8..] != LSI4_END_MAGIC {
                return Err("invalid or truncated LSI4 v0.2 footer".to_string());
            }
            let footer_offset =
                u64::from_le_bytes(bytes[bytes.len() - 16..bytes.len() - 8].try_into().unwrap())
                    as usize;
            if footer_offset + 16 > bytes.len() {
                return Err("LSI4 v0.2 footer_offset out of range".to_string());
            }
            let sentinel =
                u32::from_le_bytes(bytes[footer_offset..footer_offset + 4].try_into().unwrap());
            if sentinel != FOOTER_SENTINEL_TENSOR_ID {
                return Err("LSI4 v0.2 footer sentinel mismatch".to_string());
            }
            let num_chunks = u64::from_le_bytes(
                bytes[footer_offset + 8..footer_offset + 16]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let entries_start = footer_offset + 16;
            let entries_end = entries_start + num_chunks * 24;
            if entries_end + 80 != bytes.len() {
                return Err("LSI4 v0.2 footer size mismatch".to_string());
            }
            self.footer_entries.reserve(num_chunks);
            for i in 0..num_chunks {
                let p = entries_start + i * 24;
                self.footer_entries.push(FooterChunkEntry {
                    tensor_id: u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()),
                    chunk_idx: u32::from_le_bytes(bytes[p + 4..p + 8].try_into().unwrap()),
                    file_offset: u64::from_le_bytes(bytes[p + 8..p + 16].try_into().unwrap()),
                    byte_len: u64::from_le_bytes(bytes[p + 16..p + 24].try_into().unwrap()),
                });
            }
            Ok(())
        } else if magic == LSI4_V3_MAGIC {
            self.is_v3 = true;
            if bytes.len() < 32 + 88 || &bytes[bytes.len() - 8..] != LSI4_V3_END_MAGIC {
                return Err("invalid or truncated LSI4 v0.3 footer".to_string());
            }
            let flags = u32::from_le_bytes(bytes[8..12].try_into().unwrap());
            self.bitwise_strict = (flags & LSI4_FLAG_STRICT) != 0;
            self.is_passthrough_shard = (flags & LSI4_FLAG_PASSTHROUGH_SHARD) != 0;
            let meta_len = u32::from_le_bytes(bytes[12..16].try_into().unwrap()) as usize;
            let ext_off = 16 + meta_len + pad8(meta_len);
            if ext_off + 16 > bytes.len() {
                return Err("LSI4 v0.3 header extension truncated".to_string());
            }
            let raw_meta = &bytes[16..16 + meta_len];
            self.hdr_json = if (flags & LSI4_FLAG_COMPACT_HEADER) != 0 {
                decode_compact_st_header(raw_meta)?
            } else {
                raw_meta.to_vec()
            };
            self.disabled_dtypes_mask =
                u32::from_le_bytes(bytes[ext_off..ext_off + 4].try_into().unwrap());
            self.accuracy_mode = bytes[ext_off + 4];
            let got_crc = u32::from_le_bytes(bytes[ext_off + 12..ext_off + 16].try_into().unwrap());
            let mut exp_crc = crc32c(&bytes[ext_off..ext_off + 12]);
            exp_crc = crc32c_update(exp_crc, &self.hdr_json);
            if got_crc != exp_crc {
                return Err(format!(
                    "LSI4 v0.3 header CRC32C mismatch: got 0x{:08x}, expected 0x{:08x}",
                    got_crc, exp_crc
                ));
            }
            let footer_offset =
                u64::from_le_bytes(bytes[bytes.len() - 16..bytes.len() - 8].try_into().unwrap())
                    as usize;
            if footer_offset + 88 > bytes.len() {
                return Err("LSI4 v0.3 footer_offset out of range".to_string());
            }
            let sentinel =
                u32::from_le_bytes(bytes[footer_offset..footer_offset + 4].try_into().unwrap());
            if sentinel != FOOTER_SENTINEL_TENSOR_ID {
                return Err("LSI4 v0.3 footer sentinel mismatch".to_string());
            }

            if self.is_passthrough_shard {
                if footer_offset + 88 != bytes.len() {
                    return Err(
                        "LSI4 v0.3 strict-EOF passthrough footer length mismatch".to_string(),
                    );
                }
                let data_base = ext_off + 16;
                let (tmetas, _) = parse_safetensors_header(&self.hdr_json)?;
                let companions = detect_all_companions(&tmetas, None);
                self.footer_entries.reserve(tmetas.len());
                self.runtime_descs.reserve(tmetas.len());
                for (tid, t) in tmetas.iter().enumerate() {
                    let blen = t.byte_len();
                    let abs_off = data_base + (t.data_start as usize);
                    if abs_off + (blen as usize) > footer_offset {
                        return Err("LSI4 v0.3 passthrough tensor past footer".to_string());
                    }
                    self.footer_entries.push(FooterChunkEntry {
                        tensor_id: tid as u32,
                        chunk_idx: 0,
                        file_offset: abs_off as u64,
                        byte_len: blen,
                    });
                    let comp = companions.get(&t.name);
                    let dcode = if comp.map_or(false, |c| c.is_nvfp4) {
                        DTYPE_CODE_NVFP4
                    } else if comp.map_or(false, |c| c.is_packed_int4) {
                        if comp.map_or(false, |c| c.is_unsigned_int4) {
                            DTYPE_CODE_U4_PACKED
                        } else {
                            DTYPE_CODE_I4_PACKED
                        }
                    } else {
                        safetensors_dtype_to_code(&t.dtype)
                    };
                    let role =
                        classify_tensor_role(&t.name, &t.shape, is_companion_tensor_name(&t.name));
                    let is_nvfp4 = comp.map_or(false, |c| c.is_nvfp4);
                    let is_packed_int4 = comp.map_or(false, |c| c.is_packed_int4);
                    let geom = resolve_matrix_geometry_for_role(
                        role,
                        &t.shape,
                        blen as usize,
                        passthrough_elem_width(&t.dtype),
                        PackLayout::Row,
                        is_nvfp4,
                        is_packed_int4,
                    );
                    let (m, k, e) = (geom.m_rows, geom.k_cols, geom.num_experts);
                    let mut desc = TensorRuntimeDesc::default();
                    desc.role = role as u8;
                    desc.native_dtype = dcode;
                    desc.accuracy_mode = 0;
                    desc.residency_hint = ResidencyHint::Passthrough as u8;
                    desc.flags = DESC_FLAG_IS_PASSTHROUGH
                        | comp.map_or(0, |c| c.desc_flags)
                        | if self.bitwise_strict {
                            DESC_FLAG_STRICT
                        } else {
                            0
                        };
                    desc.tier_mask = 1 << 7;
                    desc.m_rows = m;
                    desc.k_cols = k;
                    desc.num_experts = e;
                    desc.disabled_dtypes_mask = self.disabled_dtypes_mask;
                    desc.planes_byte_len = blen;
                    self.runtime_descs.push(desc);
                }
                return Ok(());
            }

            if bytes.len() < 32 + 96 || footer_offset + 24 > bytes.len() {
                return Err("LSI4 v0.3 footer truncated".to_string());
            }
            let num_chunks = u64::from_le_bytes(
                bytes[footer_offset + 8..footer_offset + 16]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let num_descs = u64::from_le_bytes(
                bytes[footer_offset + 16..footer_offset + 24]
                    .try_into()
                    .unwrap(),
            ) as usize;
            let entries_start = footer_offset + 24;
            let entries_end = entries_start + num_chunks * 24;
            let descs_end = entries_end + num_descs * 64;
            if descs_end + 80 != bytes.len() {
                return Err("LSI4 v0.3 strict-EOF / footer length mismatch".to_string());
            }
            self.footer_entries.reserve(num_chunks);
            for i in 0..num_chunks {
                let p = entries_start + i * 24;
                self.footer_entries.push(FooterChunkEntry {
                    tensor_id: u32::from_le_bytes(bytes[p..p + 4].try_into().unwrap()),
                    chunk_idx: u32::from_le_bytes(bytes[p + 4..p + 8].try_into().unwrap()),
                    file_offset: u64::from_le_bytes(bytes[p + 8..p + 16].try_into().unwrap()),
                    byte_len: u64::from_le_bytes(bytes[p + 16..p + 24].try_into().unwrap()),
                });
            }
            self.runtime_descs.reserve(num_descs);
            for i in 0..num_descs {
                let p = entries_end + i * 64;
                let arr: &[u8; 64] = bytes[p..p + 64].try_into().unwrap();
                self.runtime_descs.push(TensorRuntimeDesc::from_bytes(arr)?);
            }
            Ok(())
        } else {
            Err("unrecognized .lsi4 magic (expected LSI4\\x02 or LSI4\\x03)".to_string())
        }
    }

    /// Borrow the reconstructed `.safetensors` UTF-8 JSON header bytes embedded in this container.
    /// Used by: `crate::runtime_exec` and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: None.
    #[inline]
    pub fn hdr_json_bytes(&self) -> &[u8] {
        &self.hdr_json
    }

    /// Borrow the entire memory-mapped file as a read-only byte slice.
    /// Used by: `MmapLsi4File::chunk_payload_slice_v3` and `crate::runtime_exec`.
    /// Calls: `std::slice::from_raw_parts`.
    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr.as_ptr(), self.len) }
    }

    /// Return `true` when this file uses the version 0.3 (`LSI4\x03`) container framing.
    /// Used by: `crate::runtime_exec`.
    /// Calls: None.
    #[inline]
    pub fn is_v3(&self) -> bool {
        self.is_v3
    }

    /// Return the container-level `DisabledDtypesMask` raw `u32` recorded in the version 0.3 extension header.
    /// Used by: `crate::runtime_exec` and tests.
    /// Calls: None.
    #[inline]
    pub fn disabled_dtypes_mask(&self) -> u32 {
        self.disabled_dtypes_mask
    }

    /// Return the container-level lossless `accuracy_mode` byte (`0` strict bitwise, `1` compact `0.0`-ULP output-referred).
    /// Used by: `crate::runtime::model_handle` and tests.
    /// Calls: None.
    #[inline]
    pub fn accuracy_mode(&self) -> u8 {
        self.accuracy_mode
    }

    /// Borrow the parsed random-access `FooterChunkEntry` table.
    /// Used by: `crate::runtime_exec` and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: None.
    #[inline]
    pub fn footer_entries(&self) -> &[FooterChunkEntry] {
        &self.footer_entries
    }

    /// Borrow the parsed per-tensor `64`-byte `TensorRuntimeDesc` table (populated on version 0.3 containers).
    /// Used by: `crate::runtime_exec` and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: None.
    #[inline]
    pub fn runtime_descs(&self) -> &[TensorRuntimeDesc] {
        &self.runtime_descs
    }

    /// Return `(base_chunk_header, orig_raw_byte_len, payload_slice)` for `entry` without copying bytes.
    ///
    /// Used by: `crate::runtime_exec`.
    /// Calls: `MmapLsi4File::chunk_payload_slice_v3`.
    pub fn chunk_payload_slice(
        &self,
        entry: &FooterChunkEntry,
    ) -> Result<(ChunkHeader, u32, &[u8]), String> {
        let (v3, raw_len, slice) = self.chunk_payload_slice_v3(entry)?;
        Ok((v3.base, raw_len, slice))
    }

    /// Return `(v3_chunk_header, orig_raw_byte_len, payload_slice)` for `entry`, verifying 8-byte
    /// alignment on framed chunks and synthesizing passthrough headers on `LSI4_FLAG_PASSTHROUGH_SHARD` files.
    ///
    /// Used by: `MmapLsi4File::chunk_payload_slice`, `crate::runtime_exec`, and `engine/tests/v03_streaming_packager.rs`.
    /// Calls: `MmapLsi4File::as_bytes`, `DtypeCode::from_u8`, `ChunkHeaderV3::from_bytes`, `ChunkHeader::from_bytes`.
    pub fn chunk_payload_slice_v3(
        &self,
        entry: &FooterChunkEntry,
    ) -> Result<(ChunkHeaderV3, u32, &[u8]), String> {
        let bytes = self.as_bytes();
        if self.is_passthrough_shard {
            let tid = entry.tensor_id as usize;
            let start = entry.file_offset as usize;
            let len = entry.byte_len as usize;
            if start.saturating_add(len) > self.len {
                return Err("passthrough-shard tensor slice past end of .lsi4 file".to_string());
            }
            let desc = self.runtime_descs.get(tid).copied().unwrap_or_default();
            let dt = DtypeCode::from_u8(desc.native_dtype).unwrap_or(DtypeCode::Other);
            let num_elems = if dt.is_packed_4bit() {
                len
            } else {
                len / dt.elem_byte_width().max(1)
            } as u32;
            let chdr = ChunkHeaderV3 {
                base: ChunkHeader {
                    tensor_id: entry.tensor_id,
                    chunk_idx: entry.chunk_idx,
                    elem_offset: 0,
                    num_elems,
                    codec: CODEC_PASSTHROUGH,
                    mode_flags: if self.bitwise_strict { 1 } else { 0 },
                    n_slices: 0,
                    dtype_code: desc.native_dtype,
                },
                tier_mask: 1 << 7,
                basis_flags: 0,
                accuracy_mode: 0,
                residual_depth: 0,
                layout_flags: 0,
                disabled_dtypes_lo: (self.disabled_dtypes_mask & 0xFFFF) as u16,
            };
            return Ok((chdr, len as u32, &bytes[start..start + len]));
        }

        let base = entry.file_offset as usize;
        if base % 8 != 0 {
            return Err(format!("chunk offset {} is not 8-byte aligned", base));
        }
        let hdr_len = if self.is_v3 { 32 } else { 24 };
        if base + hdr_len + 8 > self.len {
            return Err("chunk entry past end of mmapped .lsi4 file".to_string());
        }
        let chdr = if self.is_v3 {
            let hdr_arr: &[u8; 32] = bytes[base..base + 32].try_into().unwrap();
            ChunkHeaderV3::from_bytes(hdr_arr)
        } else {
            let hdr_arr: &[u8; 24] = bytes[base..base + 24].try_into().unwrap();
            ChunkHeaderV3 {
                base: ChunkHeader::from_bytes(hdr_arr),
                tier_mask: 0,
                basis_flags: 0,
                accuracy_mode: 0,
                residual_depth: 0,
                layout_flags: 0,
                disabled_dtypes_lo: 0,
            }
        };
        let len_off = base + hdr_len;
        let stored_len =
            u32::from_le_bytes(bytes[len_off..len_off + 4].try_into().unwrap()) as usize;
        let orig_raw_len =
            u32::from_le_bytes(bytes[len_off + 4..len_off + 8].try_into().unwrap());
        let p_start = len_off + 8;
        if p_start % 8 != 0 {
            return Err(format!("payload start {} is not 8-byte aligned", p_start));
        }
        let p_end = p_start + stored_len;
        if p_end > self.len {
            return Err("chunk payload truncated in mmapped .lsi4 file".to_string());
        }
        Ok((chdr, orig_raw_len, &bytes[p_start..p_end]))
    }

    /// Advise the kernel via `MADV_DONTNEED` on file-backed read-only pages `[offset, offset + len)`
    /// once a streamed chunk has been uploaded to GPU video memory or consumed on CPU.
    ///
    /// Safety: Because `MmapLsi4File` is file-backed `PROT_READ`, `MADV_DONTNEED` cleanly drops page-cache
    /// residency and re-faults pages from disk if accessed again (never zeroing data).
    ///
    /// Used by: `crate::runtime_exec`.
    /// Calls: `libc::madvise`.
    pub fn dontneed_range(&self, offset: usize, len: usize) {
        if len == 0 || offset >= self.len {
            return;
        }
        #[cfg(unix)]
        {
            let page = host_page_size();
            let aligned_off = (offset / page) * page;
            let end = offset.saturating_add(len).min(self.len);
            if end > aligned_off {
                unsafe {
                    let _ = libc::madvise(
                        self.ptr.as_ptr().add(aligned_off) as *mut libc::c_void,
                        end - aligned_off,
                        libc::MADV_DONTNEED,
                    );
                }
            }
        }
        #[cfg(not(unix))]
        {
            let _ = (offset, len);
        }
    }
}

impl Drop for MmapLsi4File {
    /// Unmap the memory-mapped region on drop (POSIX `munmap` or Win32 `UnmapViewOfFile` + `CloseHandle`).
    /// Used by: Rust drop glue when `MmapLsi4File` leaves scope.
    /// Calls: `libc::munmap` (Unix) or Win32 `UnmapViewOfFile`/`CloseHandle` (Windows).
    fn drop(&mut self) {
        #[cfg(unix)]
        unsafe {
            let _ = libc::munmap(self.ptr.as_ptr() as *mut libc::c_void, self.len);
        }
        #[cfg(target_os = "windows")]
        unsafe {
            #[link(name = "kernel32")]
            extern "system" {
                fn UnmapViewOfFile(lp_base_address: *const std::ffi::c_void) -> i32;
                fn CloseHandle(h_object: *mut std::ffi::c_void) -> i32;
            }
            let _ = UnmapViewOfFile(self.ptr.as_ptr() as *const std::ffi::c_void);
            if !self.win_map_handle.is_null() {
                let _ = CloseHandle(self.win_map_handle);
            }
        }
    }
}

// ============================================================================
// Stage 3: Report Schemas & Streaming `.safetensors -> .lsi4` Quantizers
// ============================================================================

/// JSON summary emitted by single-file `.safetensors -> .lsi4` quantization (`v2` or `v3`).
///
/// Used by: `quantize_safetensors_streaming`, `quantize_safetensors_streaming_v3`,
/// `quantize_model_streaming`, `crate::cli::commands_quantize::run_quantize`, and tests.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizeSummary {
    pub input_path: String,
    pub output_path: String,
    pub format_version: String,
    pub bitwise_strict: bool,
    pub chunk_elems: usize,
    pub num_tensors_encoded: usize,
    pub num_chunks: u64,
    pub input_safetensors_bytes: u64,
    pub output_lsi4_bytes: u64,
    pub native_payload_bytes: u64,
    pub stored_payload_bytes: u64,
    pub compression_ratio: f64,
    pub size_reduction_pct: f64,
    pub orig_safetensors_sha256: String,
    pub recon_expected_sha256: String,
    pub bit_exact_match: bool,
    pub outcome_lossless_match: bool,
    pub vram_plane_a_bytes: u64,
    pub vram_plane_a_bits_per_weight: f64,
    pub vram_plane_a_reduction_pct: f64,
    pub host_plane_b_bytes: u64,
    pub host_plane_b_bits_per_weight: f64,
    pub quant_tiers: QuantTierStats,
    pub aligned_8byte_payloads: bool,
    pub zero_decompression_on_load: bool,
    pub codec_tensor_counts: HashMap<String, usize>,
    pub elapsed_sec: f64,
    pub throughput_mib_s: f64,
    pub peak_rss_kib: u64,
    pub resolved_threads: usize,
}

/// JSON summary emitted by streaming `.lsi4 -> .safetensors` dequantization.
///
/// Used by: `dequantize_lsi4_streaming`, `dequantize_auto`, and tests.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DequantizeSummary {
    pub input_path: String,
    pub output_path: String,
    pub num_chunks: u64,
    pub output_safetensors_bytes: u64,
    pub reconstructed_sha256: String,
    pub expected_sha256: String,
    pub orig_safetensors_sha256: String,
    pub sha256_verified: bool,
    pub bit_exact_match: bool,
    pub outcome_lossless_match: bool,
    pub elapsed_sec: f64,
    pub throughput_mib_s: f64,
    pub peak_rss_kib: u64,
    pub resolved_threads: usize,
}

/// Per-tier element and byte accounting record inside `InspectReport`.
///
/// Used by: `InspectReport` and `RunningInspector::finalize`.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SubstreamStats {
    pub name: String,
    pub raw_bytes: u64,
    pub stored_bytes: u64,
}

/// Comprehensive structural compression, residency (`Plane-A` vs `Plane-B`), `TOPS` tier histogram,
/// and Shannon-entropy report produced by `inspect_lsi4_streaming` and `inspect_safetensors_shard`.
///
/// Used by: `RunningInspector::finalize`, `VerifyReport`, `inspect_lsi4_streaming`, and `checkpoint_packager`.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct InspectReport {
    pub lsi4_input: String,
    pub format_version: String,
    pub bitwise_strict: bool,
    pub num_tensors: usize,
    pub num_chunks: u64,
    pub original_safetensors_bytes: u64,
    pub total_lsi4_bytes: u64,
    pub raw_uncompressed_lsi4_payload_bytes: u64,
    pub stored_compressed_lsi4_payload_bytes: u64,
    pub overall_compression_ratio: f64,
    pub overall_size_reduction_pct: f64,
    pub raw_structural_compression_ratio: f64,
    pub total_encoded_weights: u64,
    pub original_bits_per_weight: f64,
    pub raw_payload_bits_per_weight: f64,
    pub final_lsi4_bits_per_weight: f64,
    pub vram_plane_a_bytes: u64,
    pub vram_plane_a_bits_per_weight: f64,
    pub host_plane_b_bytes: u64,
    pub host_plane_b_bits_per_weight: f64,
    pub quant_tiers: QuantTierStats,
    pub aligned_8byte_payloads: bool,
    pub zero_decompression_on_load: bool,
    pub original_byte_shannon_entropy_bits_per_byte: f64,
    pub original_u16_symbol_shannon_entropy_bits_per_elem: Option<f64>,
    pub stored_payload_shannon_entropy_bits_per_byte: f64,
    pub total_16w_blocks: u64,
    pub total_passes: u64,
    pub mean_passes_per_block: f64,
    pub pass_count_histogram: HashMap<String, u64>,
    pub quad_mode_counts: HashMap<String, u64>,
    pub quad_mode_shares_pct: HashMap<String, f64>,
    pub total_escapes: u64,
    pub substreams: Vec<SubstreamStats>,
    pub orig_safetensors_sha256: String,
    pub recon_expected_sha256: String,
    pub peak_rss_kib: u64,
}

/// JSON verification report produced by `verify_lsi4_against_safetensors` comparing a quantized
/// `.lsi4` container against its original `.safetensors` reference byte-by-byte and outcome-by-outcome.
///
/// Used by: `verify_lsi4_against_safetensors`, `verify_auto`, and integration tests.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct VerifyReport {
    pub lsi4_input: String,
    pub original_safetensors: String,
    pub bitwise_strict: bool,
    pub verified_bytes: u64,
    pub verified_chunks: u64,
    pub byte_mismatches: u64,
    pub outcome_mismatches: u64,
    pub reconstructed_sha256: String,
    pub footer_expected_sha256: String,
    pub bit_exact_match: bool,
    pub outcome_lossless_match: bool,
    pub vram_plane_a_bytes: u64,
    pub host_plane_b_bytes: u64,
    pub quant_tiers: QuantTierStats,
    pub elapsed_sec: f64,
    pub throughput_mib_s: f64,
    pub peak_rss_kib: u64,
    pub resolved_threads: usize,
    pub inspect: Option<InspectReport>,
}

/// Configuration options for version 0.3 (`LSI4\x03`) single-shard streaming quantization.
///
/// Used by: `quantize_safetensors_streaming_v3`, `quantize_model_streaming`,
/// `crate::cli::commands_quantize::run_quantize`, and integration tests.
/// Calls: `Lsi4V3StreamOpts::default`.
#[derive(Debug, Clone)]
pub struct Lsi4V3StreamOpts {
    /// Host memory budget specification (`"auto"`, `"8M"`, `"60G"`, etc.).
    pub mem_max: String,
    /// Target GPU video memory budget annotation (`"auto"`, `"28G"`, etc.).
    pub vram_max: String,
    /// Require `0`-bit-mismatch bitwise round-trip including signed `-0.0`.
    pub bitwise_strict: bool,
    /// Numeric lossless accuracy mode (`0` strict bitwise, `1` compact `0.0`-ULP output-referred).
    pub accuracy_mode: u8,
    /// Raw `DisabledDtypesMask` bitmask filtering emitted plane data types.
    pub disabled_dtypes_mask: u32,
    /// Optional cap on the number of physical `.safetensors` tensors to encode.
    pub max_tensors: Option<usize>,
}

impl Default for Lsi4V3StreamOpts {
    /// Construct default `"auto"` memory-budgeted strict `Lsi4V3StreamOpts` with zero disabled dtypes.
    /// Used by: CLI and integration tests.
    /// Calls: None.
    fn default() -> Self {
        Self {
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        }
    }
}

/// Estimate GPU `Plane-A` video-memory byte footprint for legacy version 0.2 or passthrough chunks
/// (`~8.5` bits/weight = `1` byte + `1/16` exponent byte for `>= 16`-bit floats; native bytes for `NVFP4`/`FP8`/non-float).
///
/// Used by: `quantize_safetensors_streaming`, `quantize_safetensors_streaming_v3`,
/// `RunningInspector::observe_chunk`, and `verify_lsi4_against_safetensors`.
/// Calls: None (integer arithmetic).
#[inline]
pub(crate) fn estimate_vram_plane_a_chunk_bytes(
    is_nvfp4: bool,
    float_fmt: Option<FloatFormat>,
    num_elems: usize,
    take_bytes: usize,
) -> u64 {
    if is_nvfp4 {
        take_bytes as u64
    } else if let Some(ff) = float_fmt {
        match ff {
            FloatFormat::F8E4M3 | FloatFormat::F8E5M2 => take_bytes as u64,
            FloatFormat::BF16 | FloatFormat::F16 | FloatFormat::F32 | FloatFormat::F64 => {
                let n_blks = (num_elems + 15) / 16;
                (num_elems + n_blks) as u64
            }
        }
    } else {
        take_bytes as u64
    }
}

/// Stream a `.safetensors` shard into a version 0.2 (`LSI4\x02`) container in bounded `O(chunk_elems)`
/// host RAM using `CODEC_CASCADE_V2` with 8-byte-aligned payloads and `stored_bytes <= native_bytes` fallback.
///
/// Exactness: Computes dual streaming `SHA-256` digests (`orig_safetensors_sha256` and
/// `recon_expected_sha256`) and appends a strict-`EOF` random-access footer terminated by `LSI4END\x02`.
///
/// Used by: `crate::cli::commands_quantize::run_quantize` (`--format v2`) and integration tests.
/// Calls: `parse_safetensors_header`, `build_safetensors_header_json`, `detect_nvfp4_tensor_names`,
/// `OutSink`, `neg_zero_canonicalize_slice`, `encode_cascade_chunk`, `fadvise_dontneed_range`,
/// `read_proc_self_rss_kib`, `hex_encode`.
pub fn quantize_safetensors_streaming(
    input_path: &str,
    output_path: &str,
    bitwise_strict: bool,
    chunk_elems_arg: usize,
    max_tensors: Option<usize>,
) -> Result<QuantizeSummary, String> {
    let t0 = Instant::now();
    let chunk_elems = ((chunk_elems_arg.max(16) + 15) / 16) * 16;

    let mut in_file = File::open(input_path)
        .map_err(|e| format!("failed to open input '{}': {}", input_path, e))?;
    let mut hlen_buf = [0u8; 8];
    in_file
        .read_exact(&mut hlen_buf)
        .map_err(|e| format!("failed to read safetensors header length: {}", e))?;
    let orig_hlen = u64::from_le_bytes(hlen_buf) as usize;
    let mut orig_hdr_bytes = vec![0u8; orig_hlen];
    in_file
        .read_exact(&mut orig_hdr_bytes)
        .map_err(|e| format!("failed to read safetensors JSON header: {}", e))?;

    let (all_tensors, metadata_val) = parse_safetensors_header(&orig_hdr_bytes)?;
    let (tensors, effective_hdr_bytes, flags): (Vec<TensorMeta>, Vec<u8>, u32) =
        if let Some(limit) = max_tensors {
            let take_n = limit.min(all_tensors.len());
            let sub = all_tensors[..take_n].to_vec();
            let hdr = build_safetensors_header_json(&sub, &metadata_val);
            let flg = (if bitwise_strict { 1u32 } else { 0u32 }) | 2u32;
            (sub, hdr, flg)
        } else {
            let flg = if bitwise_strict { 1u32 } else { 0u32 };
            (all_tensors, orig_hdr_bytes, flg)
        };

    let nvfp4_names = detect_nvfp4_tensor_names(&tensors);
    let data_base_offset = 8u64 + (orig_hlen as u64);

    let mut orig_hasher = Sha256::new();
    orig_hasher.update(&(effective_hdr_bytes.len() as u64).to_le_bytes());
    orig_hasher.update(&effective_hdr_bytes);

    let mut recon_hasher = Sha256::new();
    recon_hasher.update(&(effective_hdr_bytes.len() as u64).to_le_bytes());
    recon_hasher.update(&effective_hdr_bytes);

    let mut sink = OutSink::open(output_path)?;
    sink.write_bytes(LSI4_MAGIC)?;
    sink.write_bytes(&flags.to_le_bytes())?;
    sink.write_bytes(&(effective_hdr_bytes.len() as u32).to_le_bytes())?;
    sink.write_bytes(&effective_hdr_bytes)?;
    sink.write_zero_pad(pad8(effective_hdr_bytes.len()))?;
    debug_assert_eq!(sink.pos() % 8, 0);

    let mut footer_entries: Vec<FooterChunkEntry> = Vec::new();
    let mut codec_tensor_counts: HashMap<String, usize> = HashMap::new();
    let mut quant_tiers = QuantTierStats::default();
    let mut vram_plane_a_bytes = 0u64;
    let mut host_plane_b_bytes = 0u64;
    let mut native_payload_bytes = 0u64;
    let mut stored_payload_bytes = 0u64;
    let mut total_weight_elems = 0u64;

    let mut raw_buf: Vec<u8> = Vec::new();
    let mut canon_buf: Vec<u8> = Vec::new();
    let mut expected_cursor = 0u64;

    for (tensor_id, tmeta) in tensors.iter().enumerate() {
        if tmeta.data_start != expected_cursor {
            return Err(format!(
                "non-contiguous data_offsets at tensor '{}': expected {}, got {}",
                tmeta.name, expected_cursor, tmeta.data_start
            ));
        }
        in_file
            .seek(SeekFrom::Start(data_base_offset + tmeta.data_start))
            .map_err(|e| format!("seek failed: {}", e))?;

        let tensor_bytes = tmeta.byte_len() as usize;
        let is_nvfp4 = nvfp4_names.contains(&tmeta.name);
        let float_fmt = if is_nvfp4 {
            None
        } else {
            FloatFormat::from_safetensors_dtype(&tmeta.dtype)
        };

        let (dtype_code, elem_byte_step, chunk_byte_cap, n_slices) = if is_nvfp4 {
            let u8_per_chunk = (chunk_elems / 2).max(8);
            (10u8, 1usize, u8_per_chunk, 2u8)
        } else if let Some(ff) = float_fmt {
            let sp = ff.spec();
            (
                sp.dtype_code,
                sp.byte_width,
                chunk_elems * sp.byte_width,
                sp.n_slices as u8,
            )
        } else {
            let w = passthrough_elem_width(&tmeta.dtype);
            (20u8, w, chunk_elems * w, 0u8)
        };

        let mut tensor_codec_label: Option<&'static str> = None;
        let mut bytes_done = 0usize;
        let mut chunk_idx = 0u32;

        loop {
            let take_bytes = (tensor_bytes - bytes_done).min(chunk_byte_cap);
            raw_buf.resize(take_bytes, 0u8);
            if take_bytes > 0 {
                in_file
                    .read_exact(&mut raw_buf[..take_bytes])
                    .map_err(|e| format!("read error in tensor '{}': {}", tmeta.name, e))?;
                orig_hasher.update(&raw_buf[..take_bytes]);
                fadvise_dontneed_range(
                    &in_file,
                    data_base_offset + tmeta.data_start + (bytes_done as u64),
                    take_bytes as u64,
                );
            }
            native_payload_bytes += take_bytes as u64;

            let elem_off = (bytes_done / elem_byte_step) as u64;
            let num_elems_in_chunk = (take_bytes / elem_byte_step) as u32;
            let weights_in_chunk = if is_nvfp4 {
                (take_bytes as u64) * 2
            } else {
                num_elems_in_chunk as u64
            };
            total_weight_elems += weights_in_chunk;

            vram_plane_a_bytes += estimate_vram_plane_a_chunk_bytes(
                is_nvfp4,
                float_fmt,
                num_elems_in_chunk as usize,
                take_bytes,
            );

            let (chosen_codec, payload_vec, chunk_tier_stats, mode_flags): (
                u8,
                Vec<u8>,
                QuantTierStats,
                u8,
            ) = if is_nvfp4 {
                if bitwise_strict {
                    recon_hasher.update(&raw_buf[..take_bytes]);
                } else {
                    canon_buf.clear();
                    canon_buf.extend_from_slice(&raw_buf[..take_bytes]);
                    neg_zero_canonicalize_slice(CascadeInputFormat::Nvfp4, &mut canon_buf);
                    recon_hasher.update(&canon_buf);
                }
                let tcas = encode_cascade_chunk(
                    CascadeInputFormat::Nvfp4,
                    &raw_buf[..take_bytes],
                    None,
                    bitwise_strict,
                );
                let mut mflags = if bitwise_strict { 1u8 } else { 0u8 } | 0x80u8;
                if !tcas.passthrough_preferred && tcas.payload.len() < take_bytes {
                    if tcas.is_uniform {
                        mflags |= 2;
                    }
                    (CODEC_CASCADE_V2, tcas.payload, tcas.tier_stats, mflags)
                } else {
                    let fallback_bytes = if bitwise_strict {
                        raw_buf[..take_bytes].to_vec()
                    } else {
                        canon_buf.clone()
                    };
                    let mut st = QuantTierStats::new(QuantTier::DenseInt4);
                    st.native_bytes = take_bytes as u64;
                    st.stored_bytes = take_bytes as u64;
                    let n_blks = (take_bytes + 7) / 8;
                    for b in 0..n_blks {
                        let valid_b = (take_bytes - b * 8).min(8);
                        st.record_block(
                            QuantTier::DenseInt4,
                            (valid_b * 2) as u64,
                            valid_b as u64,
                        );
                    }
                    (CODEC_DIRECT_NVFP4, fallback_bytes, st, mflags)
                }
            } else if let Some(ff) = float_fmt {
                if bitwise_strict {
                    recon_hasher.update(&raw_buf[..take_bytes]);
                } else {
                    canon_buf.clear();
                    canon_buf.extend_from_slice(&raw_buf[..take_bytes]);
                    neg_zero_canonicalize_slice(CascadeInputFormat::Float(ff), &mut canon_buf);
                    recon_hasher.update(&canon_buf);
                }
                let tcas = encode_cascade_chunk(ff, &raw_buf[..take_bytes], None, bitwise_strict);
                let mut mflags = if bitwise_strict { 1u8 } else { 0u8 } | 0x80u8;
                if !tcas.passthrough_preferred && tcas.payload.len() < take_bytes {
                    if tcas.is_uniform {
                        mflags |= 2;
                    }
                    (CODEC_CASCADE_V2, tcas.payload, tcas.tier_stats, mflags)
                } else {
                    let mut st = QuantTierStats::new(QuantTier::Passthrough);
                    st.native_bytes = take_bytes as u64;
                    st.stored_bytes = take_bytes as u64;
                    let ne = num_elems_in_chunk as usize;
                    let w_b = ff.spec().byte_width;
                    let n_blks = (ne + 15) / 16;
                    for b in 0..n_blks {
                        let valid_e = (ne - b * 16).min(16);
                        st.record_block(
                            QuantTier::Passthrough,
                            valid_e as u64,
                            (valid_e * w_b) as u64,
                        );
                    }
                    let fb = if bitwise_strict {
                        raw_buf[..take_bytes].to_vec()
                    } else {
                        canon_buf.clone()
                    };
                    (CODEC_PASSTHROUGH, fb, st, mflags)
                }
            } else {
                recon_hasher.update(&raw_buf[..take_bytes]);
                let mut st = QuantTierStats::new(QuantTier::Passthrough);
                st.native_bytes = take_bytes as u64;
                st.stored_bytes = take_bytes as u64;
                let ne = num_elems_in_chunk as usize;
                let n_blks = (ne + 15) / 16;
                for b in 0..n_blks {
                    let valid_e = (ne - b * 16).min(16);
                    st.record_block(
                        QuantTier::Passthrough,
                        valid_e as u64,
                        (valid_e * elem_byte_step) as u64,
                    );
                }
                (
                    CODEC_PASSTHROUGH,
                    raw_buf[..take_bytes].to_vec(),
                    st,
                    (if bitwise_strict { 1u8 } else { 0u8 }) | 0x80u8,
                )
            };

            debug_assert!(payload_vec.len() <= take_bytes);
            stored_payload_bytes += payload_vec.len() as u64;
            host_plane_b_bytes += payload_vec.len() as u64;
            quant_tiers.merge(&chunk_tier_stats);

            let label = match chosen_codec {
                CODEC_CASCADE_V2 => "CASCADE_V2",
                CODEC_DIRECT_NVFP4 => "DIRECT_NVFP4",
                _ => "PASSTHROUGH",
            };
            if tensor_codec_label.is_none() {
                tensor_codec_label = Some(label);
            } else if tensor_codec_label != Some(label) {
                tensor_codec_label = Some("CASCADE_HYBRID");
            }

            let chunk_file_off = sink.pos();
            debug_assert_eq!(chunk_file_off % 8, 0);

            let chdr = ChunkHeader {
                tensor_id: tensor_id as u32,
                chunk_idx,
                elem_offset: elem_off,
                num_elems: num_elems_in_chunk,
                codec: chosen_codec,
                mode_flags,
                n_slices,
                dtype_code,
            };
            let mut hdr_tmp = Vec::with_capacity(24);
            chdr.write_le(&mut hdr_tmp).unwrap();
            sink.write_bytes(&hdr_tmp)?;

            let stored_len_u32 = payload_vec.len() as u32;
            let raw_len_u32 = take_bytes as u32;
            sink.write_bytes(&stored_len_u32.to_le_bytes())?;
            sink.write_bytes(&raw_len_u32.to_le_bytes())?;
            debug_assert_eq!(sink.pos() % 8, 0);

            sink.write_bytes(&payload_vec)?;
            sink.write_zero_pad(pad8(payload_vec.len()))?;
            debug_assert_eq!(sink.pos() % 8, 0);

            drop(payload_vec);

            let chunk_byte_len = sink.pos() - chunk_file_off;
            footer_entries.push(FooterChunkEntry {
                tensor_id: tensor_id as u32,
                chunk_idx,
                file_offset: chunk_file_off,
                byte_len: chunk_byte_len,
            });

            bytes_done += take_bytes;
            chunk_idx += 1;
            if bytes_done >= tensor_bytes {
                break;
            }
        }

        let final_label = if is_nvfp4 {
            format!("{}_NVFP4", tensor_codec_label.unwrap_or("DIRECT_NVFP4"))
        } else if let Some(ff) = float_fmt {
            format!("{}_{}", tensor_codec_label.unwrap_or("CASCADE_V2"), ff.short_name())
        } else {
            format!(
                "{}_{}",
                tensor_codec_label.unwrap_or("PASSTHROUGH"),
                tmeta.dtype
            )
        };
        *codec_tensor_counts.entry(final_label).or_insert(0) += 1;

        expected_cursor = tmeta.data_end;
    }

    let orig_sha_arr: [u8; 32] = orig_hasher.finalize().into();
    let recon_sha_arr: [u8; 32] = recon_hasher.finalize().into();
    let footer_offset = sink.pos();
    debug_assert_eq!(footer_offset % 8, 0);

    sink.write_bytes(&FOOTER_SENTINEL_TENSOR_ID.to_le_bytes())?;
    sink.write_zero_pad(4)?;
    let num_chunks = footer_entries.len() as u64;
    sink.write_bytes(&num_chunks.to_le_bytes())?;
    for fe in &footer_entries {
        sink.write_bytes(&fe.tensor_id.to_le_bytes())?;
        sink.write_bytes(&fe.chunk_idx.to_le_bytes())?;
        sink.write_bytes(&fe.file_offset.to_le_bytes())?;
        sink.write_bytes(&fe.byte_len.to_le_bytes())?;
    }
    sink.write_bytes(&orig_sha_arr)?;
    sink.write_bytes(&recon_sha_arr)?;
    sink.write_bytes(&footer_offset.to_le_bytes())?;
    sink.write_bytes(LSI4_END_MAGIC)?;

    let out_bytes = sink.finish()?;
    let in_bytes = 8u64 + (effective_hdr_bytes.len() as u64) + expected_cursor;
    let elapsed = t0.elapsed().as_secs_f64();
    let (hwm_kib, _) = read_proc_self_rss_kib();
    let w_denom = total_weight_elems.max(1) as f64;
    let bit_exact = orig_sha_arr == recon_sha_arr;

    Ok(QuantizeSummary {
        input_path: input_path.to_string(),
        output_path: output_path.to_string(),
        format_version: "LSI4v2".to_string(),
        bitwise_strict,
        chunk_elems,
        num_tensors_encoded: tensors.len(),
        num_chunks,
        input_safetensors_bytes: in_bytes,
        output_lsi4_bytes: out_bytes,
        native_payload_bytes,
        stored_payload_bytes,
        compression_ratio: (in_bytes as f64) / (out_bytes.max(1) as f64),
        size_reduction_pct: (1.0 - (out_bytes as f64) / (in_bytes.max(1) as f64)) * 100.0,
        orig_safetensors_sha256: hex_encode(&orig_sha_arr),
        recon_expected_sha256: hex_encode(&recon_sha_arr),
        bit_exact_match: bit_exact,
        outcome_lossless_match: true,
        vram_plane_a_bytes,
        vram_plane_a_bits_per_weight: (vram_plane_a_bytes as f64 * 8.0) / w_denom,
        vram_plane_a_reduction_pct: (1.0
            - (vram_plane_a_bytes as f64) / (native_payload_bytes.max(1) as f64))
            * 100.0,
        host_plane_b_bytes,
        host_plane_b_bits_per_weight: (host_plane_b_bytes as f64 * 8.0) / w_denom,
        quant_tiers,
        aligned_8byte_payloads: true,
        zero_decompression_on_load: true,
        codec_tensor_counts,
        elapsed_sec: elapsed,
        throughput_mib_s: (in_bytes as f64 / (1024.0 * 1024.0)) / elapsed.max(1e-9),
        peak_rss_kib: hwm_kib,
        resolved_threads: 1,
    })
}

/// Encode a single chunk for `LSI4\x03` via `encode_bitlock_v3` (`CODEC_BITLOCK_V3`), falling back to
/// `CODEC_DIRECT_NVFP4` (when `FP4` is permitted) or `CODEC_PASSTHROUGH` whenever `stored >= native_bytes`
/// or `role.is_mandatory_exact_keep()` applies on small tensors.
///
/// Used by: `quantize_safetensors_streaming_v3` and `crate::stream::encode_bitlock_v3_chunk_spec`.
/// Calls: `DtypeCode::from_u8`, `resolve_tensor_encode_policy`, `canonical_neg_zero_flush`,
/// `DisabledDtypesMask::allows_fp4`, `encode_bitlock_v3`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn encode_bitlock_v3_chunk_spec(
    tensor_name: &str,
    dtype_code: u8,
    activation_dtype: u8,
    role: TensorRole,
    can_quantize: bool,
    raw_bytes: &[u8],
    m_rows: u32,
    k_cols: u32,
    accuracy_mode: u8,
    bitwise_strict: bool,
    disabled_dtypes_mask: u32,
    companion_flags: u16,
    allow_h64: bool,
    tied_embed_lm_head: bool,
    tensor_scale_secondary: f32,
    post_scale_f32: f32,
    input_scale: f32,
    downstream_alpha: f32,
) -> Result<(u8, Vec<u8>, QuantTierStats, u8, u8, u8, TensorRuntimeDesc), String> {
    let take_bytes = raw_bytes.len();
    let dcode = DtypeCode::from_u8(dtype_code).unwrap_or(DtypeCode::Other);
    let (eff_acc, tkind, sign_seed, enable_exact_funnel) = resolve_tensor_encode_policy(
        tensor_name,
        dcode,
        role,
        k_cols,
        accuracy_mode,
        bitwise_strict,
        allow_h64,
        tied_embed_lm_head,
    );
    let mflags_base = if bitwise_strict { 1u8 } else { 0u8 } | 0x80u8;
    let total_elems = if dcode.is_packed_4bit() {
        take_bytes * 2
    } else {
        take_bytes / dcode.elem_byte_width().max(1)
    };
    let use_24_flag = if RuntimeIntPrecisionTier::select(dtype_code, activation_dtype).uses_bfp24()
    {
        DESC_FLAG_USE_24BIT_ACT_LOW
    } else {
        0
    };

    let make_passthrough = || {
        let mut fb = raw_bytes.to_vec();
        if !bitwise_strict {
            canonical_neg_zero_flush(dcode, &mut fb);
        }
        let use_direct_nvfp4 =
            dcode == DtypeCode::Nvfp4 && DisabledDtypesMask(disabled_dtypes_mask).allows_fp4();
        let tier = if use_direct_nvfp4 {
            QuantTier::DenseInt4
        } else {
            QuantTier::Passthrough
        };
        let codec = if use_direct_nvfp4 {
            CODEC_DIRECT_NVFP4
        } else {
            CODEC_PASSTHROUGH
        };
        let mut st = QuantTierStats::new(tier);
        st.native_bytes = take_bytes as u64;
        st.stored_bytes = take_bytes as u64;
        let blk_cap = 16usize;
        let n_blks = if total_elems == 0 {
            0
        } else {
            (total_elems + blk_cap - 1) / blk_cap
        };
        let w = dcode.elem_byte_width().max(1);
        for b in 0..n_blks {
            let valid = (total_elems - b * blk_cap).min(blk_cap);
            let nb = if dcode.is_packed_4bit() {
                (valid + 1) / 2
            } else {
                valid * w
            };
            st.record_block(tier, valid as u64, nb as u64);
        }
        let mut desc = TensorRuntimeDesc::default();
        desc.role = role as u8;
        desc.native_dtype = dtype_code;
        desc.accuracy_mode = eff_acc as u8;
        desc.residency_hint = ResidencyHint::Passthrough as u8;
        desc.flags = companion_flags
            | DESC_FLAG_IS_PASSTHROUGH
            | use_24_flag
            | if bitwise_strict { DESC_FLAG_STRICT } else { 0 }
            | if tied_embed_lm_head {
                DESC_FLAG_TIED_EMBED_LM_HEAD
            } else {
                0
            };
        desc.tier_mask = 1u8 << (tier as u8);
        desc.m_rows = m_rows;
        desc.k_cols = k_cols;
        desc.disabled_dtypes_mask = disabled_dtypes_mask;
        desc.tensor_scale_secondary = tensor_scale_secondary;
        desc.post_scale_f32 = post_scale_f32;
        desc.input_scale_f32 = input_scale;
        desc.downstream_alpha_f32 = downstream_alpha;
        desc.planes_byte_len = take_bytes as u64;
        (codec, fb, st, mflags_base, desc.tier_mask, 0u8, desc)
    };

    if take_bytes == 0 || !can_quantize || (role.is_mandatory_exact_keep() && take_bytes < 4096) {
        return Ok(make_passthrough());
    }

    let spec = BitLockV3EncodeSpec {
        native_dtype: dcode,
        activation_dtype,
        role: resolve_bitlock_v3_encode_role(tensor_name, role, dcode),
        m_rows: m_rows.max(1),
        k_cols,
        num_experts: 1,
        accuracy_mode: eff_acc,
        disabled_dtypes: DisabledDtypesMask(disabled_dtypes_mask),
        bitwise_strict,
        transform_kind: tkind,
        sign_seed_u64: sign_seed,
        dispersion_mod_b: 0,
        tensor_scale_secondary,
        post_scale_f32,
        input_scale,
        downstream_alpha,
        enable_exact_funnel,
        tied_embed_lm_head,
        companion_flags,
        ..Default::default()
    };

    let encoded = encode_bitlock_v3(&spec, raw_bytes)?;
    let conv_non_mc = role == TensorRole::Conv1dWeight
        && parse_v3_payload_directory_slice(&encoded.payload)
            .map_or(true, |(h, _)| h.block_size != 64);
    if !encoded.passthrough_preferred
        && !conv_non_mc
        && !encoded.payload.is_empty()
        && encoded.payload.len() < take_bytes
    {
        let mut out_desc = encoded.desc;
        out_desc.role = role as u8;
        let mut st = encoded.legacy_tier_stats;
        st.native_bytes = take_bytes as u64;
        st.stored_bytes = encoded.payload.len() as u64;
        let uniform = out_desc.tier_mask.count_ones() <= 1;
        let mflags = mflags_base | if uniform { 2 } else { 0 };
        Ok((
            CODEC_BITLOCK_V3,
            encoded.payload,
            st,
            mflags,
            out_desc.tier_mask,
            out_desc.basis_flags,
            out_desc,
        ))
    } else {
        Ok(make_passthrough())
    }
}

/// Stream `.safetensors -> .lsi4` version 0.3 (`LSI4\x03`, `ChunkHeaderV3`, `CODEC_BITLOCK_V3`,
/// `16`-row tiling, adaptive `--mem-max` budgeting, `--disable-*` filters, `CRC32C` header checksum,
/// and `64`-byte `TensorRuntimeDesc` footer table).
///
/// Exactness: If per-tensor framing ever pushes `out_bytes > in_bytes` on a seekable output file
/// (for example, when `--disable-*` forces every tensor to passthrough), rewrites the container as a
/// compact-header (`b"CH"`) frameless `LSI4_FLAG_PASSTHROUGH_SHARD` guaranteeing `out_bytes <= in_bytes`.
///
/// Used by: `quantize_model_streaming`, `crate::cli::commands_quantize::run_quantize`, and integration tests.
/// Calls: `ensure_rlimit_nofile_4096`, `MemBudget::resolve`, `parse_safetensors_header`,
/// `detect_all_companions`, `read_scalar_f32_from_file`, `encode_bitlock_v3_chunk_spec`,
/// `encode_compact_st_header`, `crc32c`, `crc32c_update`, `OutSink`.
pub fn quantize_safetensors_streaming_v3(
    input_path: &str,
    output_path: &str,
    opts: &Lsi4V3StreamOpts,
) -> Result<QuantizeSummary, String> {
    quantize_safetensors_streaming_v3_with_threads(input_path, output_path, opts, None)
}

/// Out-of-core `.safetensors -> .lsi4` version 0.3 streaming quantizer with an optional explicit
/// worker-thread override (`--threads <N>`), executing inside a scoped RAM- and CPU-bounded `rayon`
/// thread pool (`<= 80%` CPU threads and strictly within `MemBudget`).
///
/// Used by: `quantize_safetensors_streaming_v3`, `quantize_model_streaming_with_options`, and `run_quantize`.
/// Calls: `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`.
pub fn quantize_safetensors_streaming_v3_with_threads(
    input_path: &str,
    output_path: &str,
    opts: &Lsi4V3StreamOpts,
    threads_override: Option<usize>,
) -> Result<QuantizeSummary, String> {
    if !opts.bitwise_strict && AccuracyMode::from_u8(opts.accuracy_mode).is_none() {
        return Err(format!(
            "unsupported accuracy_mode {} (only lossless modes 0=strict and 1=compact/output_referred are supported)",
            opts.accuracy_mode
        ));
    }
    let _ = ensure_rlimit_nofile_4096();
    let budget = MemBudget::resolve_with_threads(&opts.mem_max, threads_override)?;
    budget.install_in_pool(|| {
        quantize_safetensors_streaming_v3_inner(input_path, output_path, opts, &budget)
    })?
}

pub(crate) fn quantize_safetensors_streaming_v3_inner(
    input_path: &str,
    output_path: &str,
    opts: &Lsi4V3StreamOpts,
    budget: &MemBudget,
) -> Result<QuantizeSummary, String> {
    let t0 = Instant::now();

    let mut in_file = File::open(input_path)
        .map_err(|e| format!("failed to open input '{}': {}", input_path, e))?;
    let mut hlen_buf = [0u8; 8];
    in_file
        .read_exact(&mut hlen_buf)
        .map_err(|e| format!("failed to read safetensors header length: {}", e))?;
    let orig_hlen = u64::from_le_bytes(hlen_buf) as usize;
    let mut orig_hdr_bytes = vec![0u8; orig_hlen];
    in_file
        .read_exact(&mut orig_hdr_bytes)
        .map_err(|e| format!("failed to read safetensors JSON header: {}", e))?;

    let (all_tensors, metadata_val) = parse_safetensors_header(&orig_hdr_bytes)?;
    let (tensors, effective_hdr_bytes, flags): (Vec<TensorMeta>, Vec<u8>, u32) =
        if let Some(limit) = opts.max_tensors {
            let take_n = limit.min(all_tensors.len());
            let sub = all_tensors[..take_n].to_vec();
            let hdr = build_safetensors_header_json(&sub, &metadata_val);
            let mut flg =
                if opts.bitwise_strict { 1u32 } else { 0u32 } | LSI4_FLAG_SLICED | LSI4_FLAG_V3;
            if opts.accuracy_mode != 0 && !opts.bitwise_strict {
                flg |= LSI4_FLAG_OUTPUT_REFERRED;
            }
            (sub, hdr, flg)
        } else {
            let mut flg = if opts.bitwise_strict { 1u32 } else { 0u32 } | LSI4_FLAG_V3;
            if opts.accuracy_mode != 0 && !opts.bitwise_strict {
                flg |= LSI4_FLAG_OUTPUT_REFERRED;
            }
            (all_tensors, orig_hdr_bytes, flg)
        };

    let companions = detect_all_companions(&tensors, None);
    let checkpoint_act_dtype = detect_checkpoint_activation_dtype(&tensors, None);
    let tensor_by_name: HashMap<&str, &TensorMeta> =
        tensors.iter().map(|t| (t.name.as_str(), t)).collect();
    let data_base_offset = 8u64 + (orig_hlen as u64);

    let mut orig_hasher = Sha256::new();
    orig_hasher.update(&(effective_hdr_bytes.len() as u64).to_le_bytes());
    orig_hasher.update(&effective_hdr_bytes);

    let mut recon_hasher = Sha256::new();
    recon_hasher.update(&(effective_hdr_bytes.len() as u64).to_le_bytes());
    recon_hasher.update(&effective_hdr_bytes);

    let mut sink = OutSink::open(output_path)?;
    sink.write_bytes(LSI4_V3_MAGIC)?;
    sink.write_bytes(&flags.to_le_bytes())?;
    sink.write_bytes(&(effective_hdr_bytes.len() as u32).to_le_bytes())?;
    sink.write_bytes(&effective_hdr_bytes)?;
    sink.write_zero_pad(pad8(effective_hdr_bytes.len()))?;

    let mut ext_hdr = [0u8; 16];
    ext_hdr[0..4].copy_from_slice(&opts.disabled_dtypes_mask.to_le_bytes());
    ext_hdr[4] = if opts.bitwise_strict {
        0
    } else {
        opts.accuracy_mode
    };
    ext_hdr[5] = 3;
    ext_hdr[8..12].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
    let mut crc = crc32c(&ext_hdr[0..12]);
    crc = crc32c_update(crc, &effective_hdr_bytes);
    ext_hdr[12..16].copy_from_slice(&crc.to_le_bytes());
    sink.write_bytes(&ext_hdr)?;
    debug_assert_eq!(sink.pos() % 8, 0);

    let mut footer_entries: Vec<FooterChunkEntry> = Vec::new();
    let mut runtime_descs: Vec<TensorRuntimeDesc> = Vec::with_capacity(tensors.len());
    let mut codec_tensor_counts: HashMap<String, usize> = HashMap::new();
    let mut quant_tiers = QuantTierStats::default();
    let mut vram_plane_a_bytes = 0u64;
    let mut host_plane_b_bytes = 0u64;
    let mut native_payload_bytes = 0u64;
    let mut stored_payload_bytes = 0u64;
    let mut total_weight_elems = 0u64;

    let mut raw_buf: Vec<u8> = Vec::new();
    let mut canon_buf: Vec<u8> = Vec::new();
    let mut expected_cursor = 0u64;

    let shard_tied_embed = detect_tie_word_embeddings(tensors.iter().map(|t| t.name.as_str()), None);
    let shard_downstream_alphas = compute_checkpoint_downstream_alphas(
        &tensors,
        &HashMap::new(),
        Some((std::path::Path::new(input_path), data_base_offset)),
        None,
        shard_tied_embed,
    );

    let read_scalar_f32 = |f: &mut File, name: &str| -> Option<f32> {
        let tm = tensor_by_name.get(name)?;
        read_scalar_f32_from_file(f, data_base_offset, tm)
    };

    for (tensor_id, tmeta) in tensors.iter().enumerate() {
        if tmeta.data_start != expected_cursor {
            return Err(format!(
                "non-contiguous data_offsets at tensor '{}': expected {}, got {}",
                tmeta.name, expected_cursor, tmeta.data_start
            ));
        }

        let comp = companions.get(&tmeta.name);
        let tensor_scale_secondary = comp
            .and_then(|c| {
                c.weight_scale_2_name
                    .as_deref()
                    .map(|n| (n, c.weight_scale_2_is_inv))
            })
            .and_then(|(n, is_inv)| {
                let v = read_scalar_f32(&mut in_file, n)?;
                Some(if is_inv && v != 0.0 { 1.0 / v } else { v })
            })
            .unwrap_or(1.0);
        let input_scale_f32 = comp
            .and_then(|c| c.input_scale_name.as_deref())
            .and_then(|n| read_scalar_f32(&mut in_file, n))
            .unwrap_or(1.0);

        in_file
            .seek(SeekFrom::Start(data_base_offset + tmeta.data_start))
            .map_err(|e| format!("seek failed: {}", e))?;
        let is_nvfp4 = comp.map_or(false, |c| c.is_nvfp4);
        let is_packed_int4 = comp.map_or(false, |c| c.is_packed_int4);
        let role =
            classify_tensor_role(&tmeta.name, &tmeta.shape, is_companion_tensor_name(&tmeta.name));
        let can_quantize = can_quantize_safetensors_tensor(
            &tmeta.name,
            &tmeta.shape,
            &tmeta.dtype,
            role,
            is_nvfp4,
            is_packed_int4,
        ) && tmeta.byte_len() >= 128;

        let dtype_code = if is_nvfp4 {
            DTYPE_CODE_NVFP4
        } else if is_packed_int4 {
            if comp.map_or(false, |c| c.is_unsigned_int4) {
                DTYPE_CODE_U4_PACKED
            } else {
                DTYPE_CODE_I4_PACKED
            }
        } else {
            safetensors_dtype_to_code(&tmeta.dtype)
        };
        let float_fmt = if is_nvfp4 || is_packed_int4 {
            None
        } else {
            FloatFormat::from_safetensors_dtype(&tmeta.dtype)
        };

        let elem_byte_step = if is_nvfp4 {
            1usize
        } else if let Some(ff) = float_fmt {
            ff.spec().byte_width
        } else {
            passthrough_elem_width(&tmeta.dtype)
        };
        let n_slices = if is_nvfp4 || is_packed_int4 {
            2u8
        } else if let Some(ff) = float_fmt {
            ff.spec().n_slices as u8
        } else {
            0u8
        };

        let is_awq_kn8 = is_packed_int4
            && elem_byte_step == 4
            && tmeta.shape.len() == 2
            && comp
                .and_then(|c| c.weight_scale_name.as_ref())
                .and_then(|sn| tensor_by_name.get(sn.as_str()))
                .map_or(false, |sc| {
                    sc.shape.len() == 2
                        && sc.shape[1] == tmeta.shape[1] * 8
                        && sc.shape[1] != tmeta.shape[1]
                });
        let is_gptq_k8n =
            is_packed_int4 && elem_byte_step == 4 && tmeta.shape.len() == 2 && !is_awq_kn8;

        let layout = if is_gptq_k8n {
            PackLayout::GptqK8NI32
        } else if is_awq_kn8 {
            PackLayout::AwqKN8I32
        } else {
            PackLayout::Row
        };
        let (num_experts, m_rows, k_cols, row_byte_stride, chunk_byte_cap) =
            if tmeta.shape.len() == 2 && role.is_mandatory_exact_keep() && tmeta.shape[0] < 16 {
                let cap = budget.chunk_elems_for_width(elem_byte_step) * elem_byte_step;
                let ne = tmeta.elem_count() as u32;
                (1u32, ne, 1u32, elem_byte_step, cap)
            } else {
                let geom = resolve_matrix_geometry_for_role(
                    role,
                    &tmeta.shape,
                    tmeta.byte_len() as usize,
                    elem_byte_step,
                    layout,
                    is_nvfp4,
                    is_packed_int4,
                );
                let cap = if matches!(layout, PackLayout::GptqK8NI32 | PackLayout::AwqKN8I32) {
                    (tmeta.byte_len() as usize)
                        .max(budget.target_chunk_bytes)
                        .max(1)
                } else if tmeta.shape.len() == 2
                    || (role == TensorRole::MoeExpert3D && tmeta.shape.len() == 3)
                    || (role == TensorRole::Conv1dWeight && tmeta.shape.len() >= 3)
                {
                    let cr = align_chunk_rows_for_role(
                        role,
                        geom.m_rows as usize,
                        geom.total_rows,
                        budget
                            .chunk_rows_for_shape(geom.total_rows, geom.row_bytes)
                            .max(1),
                    );
                    cr.saturating_mul(geom.row_bytes).max(elem_byte_step).max(1)
                } else {
                    budget.chunk_elems_for_width(elem_byte_step) * elem_byte_step
                };
                (
                    geom.num_experts,
                    geom.m_rows,
                    geom.k_cols,
                    geom.row_bytes,
                    cap,
                )
            };

        let tensor_bytes = tmeta.byte_len() as usize;
        let mut tensor_codec_label: Option<&'static str> = None;
        let mut tensor_tier_mask = 0u8;
        let mut tensor_basis_flags = 0u8;
        let mut tensor_transform_kind = 0u8;
        let mut tensor_encoding_variant = 0u8;
        let mut tensor_residency_hint = 0u8;
        let mut tensor_eff_acc_mode: u8;
        let mut tensor_extra_flags = 0u16;
        let mut tensor_sign_seed_u64 = 0u64;
        let mut tensor_planes_bytes = 0u64;
        let mut bytes_done = 0usize;
        let mut chunk_idx = 0u32;
        let mut recon_tmp = Vec::new();
        let mut norm_buf = Vec::new();
        let tied_embed = shard_tied_embed
            && role == TensorRole::EmbedOrTiedLmHead
            && is_tied_embed_source_tensor(&tmeta.name);
        let k_varying_companion = comp.map_or(false, |c| {
            c.qzeros_name.is_some()
                || c.g_idx_name.is_some()
                || c.weight_scale_inv_name.is_some()
                || c.weight_scale_name
                    .as_ref()
                    .and_then(|sn| tensor_by_name.get(sn.as_str()))
                    .map_or(false, |st| {
                        st.shape.len() >= 2 && st.shape[st.shape.len() - 1] > 1
                    })
        });
        let allow_h64 = !k_varying_companion && !is_nvfp4 && !is_packed_int4;

        loop {
            let take_bytes = (tensor_bytes - bytes_done).min(chunk_byte_cap);
            raw_buf.resize(take_bytes, 0u8);
            if take_bytes > 0 {
                in_file
                    .read_exact(&mut raw_buf[..take_bytes])
                    .map_err(|e| format!("read error in tensor '{}': {}", tmeta.name, e))?;
                orig_hasher.update(&raw_buf[..take_bytes]);
                fadvise_dontneed_range(
                    &in_file,
                    data_base_offset + tmeta.data_start + (bytes_done as u64),
                    take_bytes as u64,
                );
            }
            native_payload_bytes += take_bytes as u64;

            let elem_off = (bytes_done / elem_byte_step) as u64;
            let num_elems_in_chunk = (take_bytes / elem_byte_step) as u32;
            let is_packed_4 = is_nvfp4 || is_packed_int4;
            let weights_in_chunk = if is_packed_4 {
                (take_bytes as u64) * 2
            } else {
                num_elems_in_chunk as u64
            };
            total_weight_elems += weights_in_chunk;

            let mut layout_mode_bit = 0u8;
            let enc_input_slice: &[u8] =
                if take_bytes == tensor_bytes && take_bytes > 0 && is_gptq_k8n {
                    let k8 = tmeta.shape[0];
                    let n_out = tmeta.shape[1];
                    let k_in = k8 * 8;
                    norm_buf.clear();
                    norm_buf.resize(take_bytes, 0u8);
                    for k_word in 0..k8 {
                        for col_n in 0..n_out {
                            let ioff = (k_word * n_out + col_n) * 4;
                            let u = u32::from_le_bytes(raw_buf[ioff..ioff + 4].try_into().unwrap());
                            let dst_row_off = col_n * (k_in / 2) + k_word * 4;
                            norm_buf[dst_row_off..dst_row_off + 4]
                                .copy_from_slice(&u.to_le_bytes());
                        }
                    }
                    layout_mode_bit = 0x04;
                    &norm_buf[..]
                } else if take_bytes == tensor_bytes && take_bytes > 0 && is_awq_kn8 {
                    const AWQ_ORD: [usize; 8] = [0, 2, 4, 6, 1, 3, 5, 7];
                    let k_in = tmeta.shape[0];
                    let n8 = tmeta.shape[1];
                    norm_buf.clear();
                    norm_buf.resize(take_bytes, 0u8);
                    for k_idx in 0..k_in {
                        for cg in 0..n8 {
                            let ioff = (k_idx * n8 + cg) * 4;
                            let u = u32::from_le_bytes(raw_buf[ioff..ioff + 4].try_into().unwrap());
                            for sub in 0..8usize {
                                let n_col = cg * 8 + sub;
                                let nib = ((u >> (AWQ_ORD[sub] * 4)) & 0xF) as u8;
                                let byte_pos = n_col * (k_in / 2) + (k_idx >> 1);
                                if (k_idx & 1) == 0 {
                                    norm_buf[byte_pos] |= nib;
                                } else {
                                    norm_buf[byte_pos] |= nib << 4;
                                }
                            }
                        }
                    }
                    layout_mode_bit = 0x08;
                    &norm_buf[..]
                } else {
                    &raw_buf[..take_bytes]
                };

            let chunk_rows_u32 = if row_byte_stride > 0 && k_cols > 1 {
                ((take_bytes / row_byte_stride).max(1)) as u32
            } else {
                num_elems_in_chunk.max(1)
            };

            let tensor_downstream_alpha = shard_downstream_alphas
                .get(&tmeta.name)
                .copied()
                .unwrap_or(1.0f32);
            let (
                chosen_codec,
                mut payload_vec,
                chunk_tier_stats,
                mut mode_flags,
                c_tier_mask,
                basis_flags,
                chunk_desc,
            ) = encode_bitlock_v3_chunk_spec(
                &tmeta.name,
                dtype_code,
                checkpoint_act_dtype,
                role,
                can_quantize,
                enc_input_slice,
                chunk_rows_u32,
                k_cols,
                opts.accuracy_mode,
                opts.bitwise_strict,
                opts.disabled_dtypes_mask,
                comp.map_or(0, |c| c.desc_flags),
                allow_h64,
                tied_embed,
                tensor_scale_secondary,
                1.0,
                input_scale_f32,
                tensor_downstream_alpha,
            )?;
            tensor_eff_acc_mode = chunk_desc.accuracy_mode;
            if chosen_codec == CODEC_BITLOCK_V3 {
                mode_flags |= layout_mode_bit;
            } else if layout_mode_bit != 0 {
                payload_vec.clear();
                payload_vec.extend_from_slice(&raw_buf[..take_bytes]);
            }

            if chosen_codec == CODEC_BITLOCK_V3 {
                if let Some((pa, pb)) = v3_payload_plane_a_and_b_bytes(&payload_vec) {
                    vram_plane_a_bytes += pa;
                    host_plane_b_bytes += pb;
                } else {
                    vram_plane_a_bytes += payload_vec.len() as u64;
                }
            } else {
                vram_plane_a_bytes += estimate_vram_plane_a_chunk_bytes(
                    is_nvfp4,
                    float_fmt,
                    num_elems_in_chunk as usize,
                    take_bytes,
                );
            }

            if opts.bitwise_strict {
                recon_hasher.update(&raw_buf[..take_bytes]);
            } else if opts.accuracy_mode != 0 && chosen_codec == CODEC_BITLOCK_V3 {
                decode_bitlock_v3_chunk_adapter(
                    dtype_code,
                    num_elems_in_chunk as usize,
                    take_bytes,
                    chunk_desc.sign_seed_u64,
                    &payload_vec,
                    &mut recon_tmp,
                )?;
                denormalize_lsi4_packed_chunk_if_needed(mode_flags, &tmeta.shape, &mut recon_tmp);
                recon_hasher.update(&recon_tmp);
            } else if is_nvfp4 {
                canon_buf.clear();
                canon_buf.extend_from_slice(&raw_buf[..take_bytes]);
                neg_zero_canonicalize_slice(CascadeInputFormat::Nvfp4, &mut canon_buf);
                recon_hasher.update(&canon_buf);
            } else if let Some(ff) = float_fmt {
                canon_buf.clear();
                canon_buf.extend_from_slice(&raw_buf[..take_bytes]);
                neg_zero_canonicalize_slice(CascadeInputFormat::Float(ff), &mut canon_buf);
                recon_hasher.update(&canon_buf);
            } else {
                recon_hasher.update(&raw_buf[..take_bytes]);
            }

            debug_assert!(payload_vec.len() <= take_bytes);
            tensor_tier_mask |= c_tier_mask;
            tensor_basis_flags = if chunk_idx == 0 {
                basis_flags
            } else if tensor_basis_flags != basis_flags {
                BasisFlags::Mixed as u8
            } else {
                tensor_basis_flags
            };
            if chunk_desc.transform_kind != 0 {
                tensor_transform_kind = chunk_desc.transform_kind;
            }
            if chunk_desc.sign_seed_u64 != 0 {
                tensor_sign_seed_u64 = chunk_desc.sign_seed_u64;
            }
            if chunk_desc.encoding_variant != 0 {
                tensor_encoding_variant = chunk_desc.encoding_variant;
            }
            if tensor_residency_hint == 0 {
                tensor_residency_hint = chunk_desc.residency_hint;
            }
            tensor_extra_flags |= chunk_desc.flags;
            tensor_planes_bytes += payload_vec.len() as u64;
            stored_payload_bytes += payload_vec.len() as u64;
            quant_tiers.merge(&chunk_tier_stats);

            let label = match chosen_codec {
                CODEC_BITLOCK_V3 => "BITLOCK_V3",
                CODEC_CASCADE_V2 => "CASCADE_V2",
                CODEC_DIRECT_NVFP4 => "DIRECT_NVFP4",
                _ => "PASSTHROUGH",
            };
            if tensor_codec_label.is_none() {
                tensor_codec_label = Some(label);
            } else if tensor_codec_label != Some(label) {
                tensor_codec_label = Some("BITLOCK_V3_HYBRID");
            }

            let chunk_file_off = sink.pos();
            debug_assert_eq!(chunk_file_off % 8, 0);

            let chdr = ChunkHeaderV3 {
                base: ChunkHeader {
                    tensor_id: tensor_id as u32,
                    chunk_idx,
                    elem_offset: elem_off,
                    num_elems: num_elems_in_chunk,
                    codec: chosen_codec,
                    mode_flags,
                    n_slices,
                    dtype_code,
                },
                tier_mask: c_tier_mask,
                basis_flags,
                accuracy_mode: chunk_desc.accuracy_mode,
                residual_depth: 0,
                layout_flags: 0,
                disabled_dtypes_lo: (opts.disabled_dtypes_mask & 0xFFFF) as u16,
            };
            let mut hdr_tmp = Vec::with_capacity(32);
            chdr.write_le(&mut hdr_tmp).unwrap();
            sink.write_bytes(&hdr_tmp)?;

            let stored_len_u32 = payload_vec.len() as u32;
            let raw_len_u32 = take_bytes as u32;
            sink.write_bytes(&stored_len_u32.to_le_bytes())?;
            sink.write_bytes(&raw_len_u32.to_le_bytes())?;
            debug_assert_eq!(sink.pos() % 8, 0);

            sink.write_bytes(&payload_vec)?;
            sink.write_zero_pad(pad8(payload_vec.len()))?;
            debug_assert_eq!(sink.pos() % 8, 0);

            let chunk_byte_len = sink.pos() - chunk_file_off;
            footer_entries.push(FooterChunkEntry {
                tensor_id: tensor_id as u32,
                chunk_idx,
                file_offset: chunk_file_off,
                byte_len: chunk_byte_len,
            });

            bytes_done += take_bytes;
            chunk_idx += 1;
            if bytes_done >= tensor_bytes {
                break;
            }
        }

        let mut desc = TensorRuntimeDesc::default();
        desc.role = role as u8;
        desc.native_dtype = dtype_code;
        desc.transform_kind = tensor_transform_kind;
        desc.encoding_variant = tensor_encoding_variant;
        desc.accuracy_mode = tensor_eff_acc_mode;
        desc.residency_hint = if role == TensorRole::MoeExpert3D {
            ResidencyHint::CpuColdMoe as u8
        } else {
            tensor_residency_hint
        };
        desc.flags = tensor_extra_flags
            | comp.map_or(0, |c| c.desc_flags)
            | if opts.bitwise_strict {
                DESC_FLAG_STRICT
            } else {
                0
            };
        desc.tier_mask = tensor_tier_mask;
        desc.basis_flags = tensor_basis_flags;
        desc.m_rows = m_rows;
        desc.k_cols = k_cols;
        desc.num_experts = num_experts;
        desc.disabled_dtypes_mask = opts.disabled_dtypes_mask;
        desc.sign_seed_u64 = tensor_sign_seed_u64;
        desc.tensor_scale_secondary = tensor_scale_secondary;
        desc.input_scale_f32 = input_scale_f32;
        desc.downstream_alpha_f32 = shard_downstream_alphas
            .get(&tmeta.name)
            .copied()
            .unwrap_or(1.0f32);
        desc.planes_byte_len = tensor_planes_bytes;
        runtime_descs.push(desc);

        let final_label = if is_nvfp4 {
            format!("{}_NVFP4", tensor_codec_label.unwrap_or("DIRECT_NVFP4"))
        } else if let Some(ff) = float_fmt {
            format!(
                "{}_{}",
                tensor_codec_label.unwrap_or("BITLOCK_V3"),
                ff.short_name()
            )
        } else {
            format!(
                "{}_{}",
                tensor_codec_label.unwrap_or("PASSTHROUGH"),
                tmeta.dtype
            )
        };
        *codec_tensor_counts.entry(final_label).or_insert(0) += 1;

        expected_cursor = tmeta.data_end;
    }

    let orig_sha_arr: [u8; 32] = orig_hasher.finalize().into();
    let recon_sha_arr: [u8; 32] = recon_hasher.finalize().into();
    let footer_offset = sink.pos();
    debug_assert_eq!(footer_offset % 8, 0);

    sink.write_bytes(&FOOTER_SENTINEL_TENSOR_ID.to_le_bytes())?;
    sink.write_zero_pad(4)?;
    let num_chunks = footer_entries.len() as u64;
    let num_descs = runtime_descs.len() as u64;
    sink.write_bytes(&num_chunks.to_le_bytes())?;
    sink.write_bytes(&num_descs.to_le_bytes())?;
    for fe in &footer_entries {
        sink.write_bytes(&fe.tensor_id.to_le_bytes())?;
        sink.write_bytes(&fe.chunk_idx.to_le_bytes())?;
        sink.write_bytes(&fe.file_offset.to_le_bytes())?;
        sink.write_bytes(&fe.byte_len.to_le_bytes())?;
    }
    for d in &runtime_descs {
        sink.write_bytes(&d.to_bytes())?;
    }
    sink.write_bytes(&orig_sha_arr)?;
    sink.write_bytes(&recon_sha_arr)?;
    sink.write_bytes(&footer_offset.to_le_bytes())?;
    sink.write_bytes(LSI4_V3_END_MAGIC)?;

    let out_bytes = sink.finish()?;
    let in_bytes = 8u64 + (effective_hdr_bytes.len() as u64) + expected_cursor;

    if output_path != "-" && out_bytes > in_bytes {
        let (wire_hdr, compact_bit) = match encode_compact_st_header(&effective_hdr_bytes) {
            Some(ch) => (ch, LSI4_FLAG_COMPACT_HEADER),
            None => (effective_hdr_bytes.clone(), 0u32),
        };
        let hdr_pad = pad8(wire_hdr.len());
        let payload_pad = pad8(expected_cursor as usize);
        let passthrough_bytes = 16u64
            + (wire_hdr.len() as u64)
            + (hdr_pad as u64)
            + 16
            + expected_cursor
            + (payload_pad as u64)
            + 88;
        if passthrough_bytes <= in_bytes {
            let pt_flags =
                (flags & !LSI4_FLAG_OUTPUT_REFERRED) | compact_bit | LSI4_FLAG_PASSTHROUGH_SHARD;
            let mut pt_sink = OutSink::open(output_path)?;
            pt_sink.write_bytes(LSI4_V3_MAGIC)?;
            pt_sink.write_bytes(&pt_flags.to_le_bytes())?;
            pt_sink.write_bytes(&(wire_hdr.len() as u32).to_le_bytes())?;
            pt_sink.write_bytes(&wire_hdr)?;
            pt_sink.write_zero_pad(hdr_pad)?;

            let mut ext_hdr = [0u8; 16];
            ext_hdr[0..4].copy_from_slice(&opts.disabled_dtypes_mask.to_le_bytes());
            ext_hdr[4] = 0;
            ext_hdr[5] = 3;
            ext_hdr[8..12].copy_from_slice(&(tensors.len() as u32).to_le_bytes());
            let mut crc = crc32c(&ext_hdr[0..12]);
            crc = crc32c_update(crc, &effective_hdr_bytes);
            ext_hdr[12..16].copy_from_slice(&crc.to_le_bytes());
            pt_sink.write_bytes(&ext_hdr)?;

            let mut pt_tiers = QuantTierStats::new(QuantTier::Passthrough);
            let mut pt_counts: HashMap<String, usize> = HashMap::new();
            let mut copy_buf = Vec::new();
            let mut pt_chunks = 0u64;
            let mut pt_vram = 0u64;
            let step_cap = 4 * 1024 * 1024usize;
            for tmeta in &tensors {
                let dcode = safetensors_dtype_to_code(&tmeta.dtype);
                let float_fmt = FloatFormat::from_dtype_code(dcode);
                let mut rem = tmeta.byte_len();
                let mut cur = data_base_offset + tmeta.data_start;
                in_file
                    .seek(SeekFrom::Start(cur))
                    .map_err(|e| format!("seek failed during compact passthrough rewrite: {}", e))?;
                if rem == 0 {
                    pt_chunks += 1;
                }
                while rem > 0 {
                    let take = (rem as usize).min(step_cap);
                    copy_buf.resize(take, 0u8);
                    in_file
                        .read_exact(&mut copy_buf[..take])
                        .map_err(|e| {
                            format!("read failed during compact passthrough rewrite: {}", e)
                        })?;
                    pt_sink.write_bytes(&copy_buf[..take])?;
                    fadvise_dontneed_range(&in_file, cur, take as u64);
                    cur += take as u64;
                    rem -= take as u64;
                    pt_chunks += 1;
                }
                let blen = tmeta.byte_len();
                let ne = tmeta.elem_count();
                pt_vram +=
                    estimate_vram_plane_a_chunk_bytes(false, float_fmt, ne as usize, blen as usize);
                pt_tiers.native_bytes += blen;
                pt_tiers.stored_bytes += blen;
                let blk_cap = 16u64;
                let nb = if ne == 0 {
                    0
                } else {
                    (ne + blk_cap - 1) / blk_cap
                };
                let avg_b = if nb > 0 { blen / nb } else { 0 };
                for b in 0..nb {
                    let valid = (ne - b * blk_cap).min(blk_cap);
                    pt_tiers.record_block(QuantTier::Passthrough, valid, avg_b);
                }
                *pt_counts
                    .entry(format!("PASSTHROUGH_{}", tmeta.dtype))
                    .or_insert(0) += 1;
            }
            pt_sink.write_zero_pad(payload_pad)?;
            let pt_footer_off = pt_sink.pos();
            pt_sink.write_bytes(&FOOTER_SENTINEL_TENSOR_ID.to_le_bytes())?;
            pt_sink.write_zero_pad(4)?;
            pt_sink.write_bytes(&orig_sha_arr)?;
            pt_sink.write_bytes(&orig_sha_arr)?;
            pt_sink.write_bytes(&pt_footer_off.to_le_bytes())?;
            pt_sink.write_bytes(LSI4_V3_END_MAGIC)?;
            let final_out_bytes = pt_sink.finish()?;

            let elapsed = t0.elapsed().as_secs_f64();
            let (hwm_kib, _) = read_proc_self_rss_kib();
            let w_denom = total_weight_elems.max(1) as f64;
            let orig_hex = hex_encode(&orig_sha_arr);
            return Ok(QuantizeSummary {
                input_path: input_path.to_string(),
                output_path: output_path.to_string(),
                format_version: "LSI4v3".to_string(),
                bitwise_strict: opts.bitwise_strict,
                chunk_elems: budget.target_chunk_bytes,
                num_tensors_encoded: tensors.len(),
                num_chunks: pt_chunks,
                input_safetensors_bytes: in_bytes,
                output_lsi4_bytes: final_out_bytes,
                native_payload_bytes,
                stored_payload_bytes: native_payload_bytes,
                compression_ratio: (in_bytes as f64) / (final_out_bytes.max(1) as f64),
                size_reduction_pct: (1.0 - (final_out_bytes as f64) / (in_bytes.max(1) as f64))
                    * 100.0,
                orig_safetensors_sha256: orig_hex.clone(),
                recon_expected_sha256: orig_hex,
                bit_exact_match: true,
                outcome_lossless_match: true,
                vram_plane_a_bytes: pt_vram,
                vram_plane_a_bits_per_weight: (pt_vram as f64 * 8.0) / w_denom,
                vram_plane_a_reduction_pct: (1.0
                    - (pt_vram as f64) / (native_payload_bytes.max(1) as f64))
                    * 100.0,
                host_plane_b_bytes: native_payload_bytes,
                host_plane_b_bits_per_weight: (native_payload_bytes as f64 * 8.0) / w_denom,
                quant_tiers: pt_tiers,
                aligned_8byte_payloads: true,
                zero_decompression_on_load: true,
                codec_tensor_counts: pt_counts,
                elapsed_sec: elapsed,
                throughput_mib_s: (in_bytes as f64 / (1024.0 * 1024.0)) / elapsed.max(1e-9),
                peak_rss_kib: hwm_kib,
                resolved_threads: budget.resolved_threads,
            });
        }
    }

    let elapsed = t0.elapsed().as_secs_f64();
    let (hwm_kib, _) = read_proc_self_rss_kib();
    let w_denom = total_weight_elems.max(1) as f64;
    let eff_stream_acc = if opts.bitwise_strict {
        AccuracyMode::StrictBitwise
    } else {
        AccuracyMode::from_u8(opts.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise)
    };
    let bit_exact = orig_sha_arr == recon_sha_arr;

    Ok(QuantizeSummary {
        input_path: input_path.to_string(),
        output_path: output_path.to_string(),
        format_version: "LSI4v3".to_string(),
        bitwise_strict: opts.bitwise_strict,
        chunk_elems: budget.target_chunk_bytes,
        num_tensors_encoded: tensors.len(),
        num_chunks,
        input_safetensors_bytes: in_bytes,
        output_lsi4_bytes: out_bytes,
        native_payload_bytes,
        stored_payload_bytes,
        compression_ratio: (in_bytes as f64) / (out_bytes.max(1) as f64),
        size_reduction_pct: (1.0 - (out_bytes as f64) / (in_bytes.max(1) as f64)) * 100.0,
        orig_safetensors_sha256: hex_encode(&orig_sha_arr),
        recon_expected_sha256: hex_encode(&recon_sha_arr),
        bit_exact_match: bit_exact,
        outcome_lossless_match: eff_stream_acc.is_lossless() || bit_exact,
        vram_plane_a_bytes,
        vram_plane_a_bits_per_weight: (vram_plane_a_bytes as f64 * 8.0) / w_denom,
        vram_plane_a_reduction_pct: (1.0
            - (vram_plane_a_bytes as f64) / (native_payload_bytes.max(1) as f64))
            * 100.0,
        host_plane_b_bytes,
        host_plane_b_bits_per_weight: (host_plane_b_bytes as f64 * 8.0) / w_denom,
        quant_tiers,
        aligned_8byte_payloads: true,
        zero_decompression_on_load: true,
        codec_tensor_counts,
        elapsed_sec: elapsed,
        throughput_mib_s: (in_bytes as f64 / (1024.0 * 1024.0)) / elapsed.max(1e-9),
        peak_rss_kib: hwm_kib,
        resolved_threads: budget.resolved_threads,
    })
}

// ============================================================================
// Stage 4: Streaming `.lsi4` Reader, Chunk Decoder, Dequantizer & Verifier
// ============================================================================

/// Read the 8-byte `[stored_len, orig_raw_len]` length pair, `stored_len` payload bytes, and trailing
/// 8-byte alignment padding from `r`.
///
/// Used by: `Lsi4StreamReader::next_chunk`.
/// Calls: `Read::read_exact`, `pad8`.
fn read_chunk_payload_len_and_body<R: Read>(r: &mut R) -> Result<(Vec<u8>, usize, usize), String> {
    let mut lb = [0u8; 8];
    r.read_exact(&mut lb)
        .map_err(|e| format!("failed reading chunk payload header: {}", e))?;
    let stored_len = u32::from_le_bytes([lb[0], lb[1], lb[2], lb[3]]) as usize;
    let orig_raw_len = u32::from_le_bytes([lb[4], lb[5], lb[6], lb[7]]) as usize;
    let mut buf = vec![0u8; stored_len];
    if stored_len > 0 {
        r.read_exact(&mut buf)
            .map_err(|e| format!("failed reading chunk payload: {}", e))?;
    }
    let p = pad8(stored_len);
    if p > 0 {
        let mut pad_b = [0u8; 8];
        r.read_exact(&mut pad_b[..p])
            .map_err(|e| format!("failed reading chunk alignment padding: {}", e))?;
    }
    Ok((buf, orig_raw_len, 8 + stored_len + p))
}

/// Decode a legacy 7-substream `BAOST-4` payload (`CODEC_OCTAVE_2OF4_CLZ_FLOAT` or `CODEC_OCTAVE_2OF4_CLZ_NVFP4`) into `out_buf`.
///
/// Used by: `decode_chunk_payload_any`.
/// Calls: `FloatFormat::from_dtype_code`, `decode_float_chunk`, `decode_nvfp4_chunk`.
fn decode_octave_2of4_clz_compact_payload(
    chdr: &ChunkHeader,
    payload: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<(), String> {
    if payload.len() < 28 {
        return Err("truncated BAOST4 v2 payload".to_string());
    }
    let mut pos = 28usize;
    let mut subs: [Vec<u8>; 7] = Default::default();
    for i in 0..7 {
        let len = u32::from_le_bytes(payload[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
        if pos + len > payload.len() {
            return Err("corrupt BAOST4 v2 substream length".to_string());
        }
        subs[i] = payload[pos..pos + len].to_vec();
        pos += len;
    }
    match chdr.codec {
        CODEC_OCTAVE_2OF4_CLZ_FLOAT => {
            let ff = FloatFormat::from_dtype_code(chdr.dtype_code)
                .ok_or_else(|| format!("unknown float dtype_code {}", chdr.dtype_code))?;
            decode_float_chunk(ff, chdr.num_elems as usize, &subs, out_buf)
        }
        CODEC_OCTAVE_2OF4_CLZ_NVFP4 => decode_nvfp4_chunk(chdr.num_elems as usize, &subs, out_buf, None),
        _ => unreachable!(),
    }
}

/// Dispatch any `.lsi4` chunk codec (`CODEC_CASCADE_V2`, `CODEC_BITLOCK_V3`, `CODEC_DIRECT_NVFP4`,
/// `CODEC_PASSTHROUGH`, `CODEC_OCTAVE_2OF4_CLZ_FLOAT`, `CODEC_OCTAVE_2OF4_CLZ_NVFP4`) to reconstruct raw bytes in `out_buf`.
///
/// Used by: `dequantize_lsi4_streaming`, `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`,
/// and `crate::runtime_exec`.
/// Calls: `decode_cascade_chunk`, `decode_bitlock_v3_chunk_adapter`, `decode_octave_2of4_clz_compact_payload`.
pub(crate) fn decode_chunk_payload_any(
    chdr: &ChunkHeader,
    orig_raw_len: usize,
    payload: &[u8],
    out_buf: &mut Vec<u8>,
) -> Result<(), String> {
    match chdr.codec {
        CODEC_CASCADE_V2 => {
            let tfmt = CascadeInputFormat::from_dtype_code(chdr.dtype_code)
                .ok_or_else(|| format!("unknown TCAS dtype_code {}", chdr.dtype_code))?;
            decode_cascade_chunk(tfmt, chdr.num_elems as usize, payload, out_buf)
        }
        CODEC_BITLOCK_V3 => decode_bitlock_v3_chunk_adapter(
            chdr.dtype_code,
            chdr.num_elems as usize,
            orig_raw_len,
            0,
            payload,
            out_buf,
        ),
        CODEC_DIRECT_NVFP4 | CODEC_PASSTHROUGH => {
            out_buf.clear();
            out_buf.extend_from_slice(payload);
            Ok(())
        }
        CODEC_OCTAVE_2OF4_CLZ_FLOAT | CODEC_OCTAVE_2OF4_CLZ_NVFP4 => {
            decode_octave_2of4_clz_compact_payload(chdr, payload, out_buf)
        }
        other => Err(format!("unknown chunk codec {}", other)),
    }
}

/// Sequential streaming reader dual-dispatching version 0.2 (`LSI4\x02`), version 0.3 (`LSI4\x03`),
/// and passthrough-shard containers over files or standard input (`"-"`), enforcing `CRC32C` header
/// validation and strict end-of-file (`0` trailing bytes) footer checks.
///
/// Used by: `dequantize_lsi4_streaming`, `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, and `crate::stream`.
/// Calls: `Lsi4StreamReader::open`, `Lsi4StreamReader::next_chunk`, `Lsi4StreamReader::finish_footer`.
pub(crate) struct Lsi4StreamReader<'a> {
    pub reader: Box<dyn Read + 'a>,
    pub is_v3: bool,
    #[allow(dead_code)]
    pub flags: u32,
    pub bitwise_strict: bool,
    pub is_sliced: bool,
    pub is_passthrough_shard: bool,
    pub disabled_dtypes_mask: u32,
    pub accuracy_mode: u8,
    pub meta_len: usize,
    pub hdr_json: Vec<u8>,
    pub bytes_read: u64,
    pub expected_footer_offset: u64,
    pt_tensors: Vec<TensorMeta>,
    pt_tensor_idx: usize,
    pt_tensor_chunk_idx: u32,
    pt_tensor_bytes_done: u64,
    pt_total_payload_bytes: u64,
    pt_chunks_emitted: u64,
}

impl<'a> Lsi4StreamReader<'a> {
    /// Open `input_path` (`"-"` for `stdin` or a regular file path), read the `.lsi4` preamble and
    /// `.safetensors` header, and verify the version 0.3 `CRC32C` header digest.
    ///
    /// Used by: `dequantize_lsi4_streaming`, `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`.
    /// Calls: `File::open`, `BufReader::with_capacity`, `pad8`, `decode_compact_st_header`,
    /// `crc32c`, `crc32c_update`, `parse_safetensors_header`.
    pub(crate) fn open(
        input_path: &str,
        stdin_holder: &'a mut Option<io::Stdin>,
    ) -> Result<Self, String> {
        let mut reader: Box<dyn Read + 'a> = if input_path == "-" {
            *stdin_holder = Some(io::stdin());
            Box::new(BufReader::with_capacity(
                4 * 1024 * 1024,
                stdin_holder.as_ref().unwrap().lock(),
            ))
        } else {
            let f = File::open(input_path)
                .map_err(|e| format!("failed to open '{}': {}", input_path, e))?;
            Box::new(BufReader::with_capacity(4 * 1024 * 1024, f))
        };

        let mut preamble = [0u8; 16];
        reader
            .read_exact(&mut preamble)
            .map_err(|e| format!("failed reading LSI4 header: {}", e))?;
        let is_v3 = if &preamble[0..8] == LSI4_MAGIC {
            false
        } else if &preamble[0..8] == LSI4_V3_MAGIC {
            true
        } else {
            return Err("invalid LSI4 magic (expected LSI4\\x02 or LSI4\\x03)".to_string());
        };
        let flags = u32::from_le_bytes([preamble[8], preamble[9], preamble[10], preamble[11]]);
        let bitwise_strict = (flags & LSI4_FLAG_STRICT) != 0;
        let is_sliced = (flags & LSI4_FLAG_SLICED) != 0;
        let is_compact_hdr = is_v3 && (flags & LSI4_FLAG_COMPACT_HEADER) != 0;
        let is_passthrough_shard = is_v3 && (flags & LSI4_FLAG_PASSTHROUGH_SHARD) != 0;
        let wire_meta_len =
            u32::from_le_bytes([preamble[12], preamble[13], preamble[14], preamble[15]]) as usize;
        let mut raw_hdr = vec![0u8; wire_meta_len];
        reader
            .read_exact(&mut raw_hdr)
            .map_err(|e| format!("failed reading LSI4 JSON metadata: {}", e))?;
        let hdr_pad = pad8(wire_meta_len);
        if hdr_pad > 0 {
            let mut pb = [0u8; 8];
            reader
                .read_exact(&mut pb[..hdr_pad])
                .map_err(|e| format!("failed reading LSI4 header padding: {}", e))?;
        }
        let mut bytes_read = 16u64 + (wire_meta_len as u64) + (hdr_pad as u64);

        let hdr_json = if is_compact_hdr {
            decode_compact_st_header(&raw_hdr)?
        } else {
            raw_hdr
        };
        let meta_len = hdr_json.len();

        let mut disabled_dtypes_mask = 0u32;
        let mut accuracy_mode = 0u8;
        if is_v3 {
            let mut ext = [0u8; 16];
            reader
                .read_exact(&mut ext)
                .map_err(|e| format!("failed reading LSI4 v0.3 extension header: {}", e))?;
            disabled_dtypes_mask = u32::from_le_bytes(ext[0..4].try_into().unwrap());
            accuracy_mode = ext[4];
            let got_crc = u32::from_le_bytes(ext[12..16].try_into().unwrap());
            let mut exp_crc = crc32c(&ext[0..12]);
            exp_crc = crc32c_update(exp_crc, &hdr_json);
            if got_crc != exp_crc {
                return Err(format!(
                    "LSI4 v0.3 header CRC32C mismatch: got 0x{:08x}, expected 0x{:08x}",
                    got_crc, exp_crc
                ));
            }
            bytes_read += 16;
        }

        let pt_tensors = if is_passthrough_shard {
            parse_safetensors_header(&hdr_json)?.0
        } else {
            Vec::new()
        };

        Ok(Self {
            reader,
            is_v3,
            flags,
            bitwise_strict,
            is_sliced,
            is_passthrough_shard,
            disabled_dtypes_mask,
            accuracy_mode,
            meta_len,
            hdr_json,
            bytes_read,
            expected_footer_offset: 0,
            pt_tensors,
            pt_tensor_idx: 0,
            pt_tensor_chunk_idx: 0,
            pt_tensor_bytes_done: 0,
            pt_total_payload_bytes: 0,
            pt_chunks_emitted: 0,
        })
    }

    /// Read the next `(ChunkHeaderV3, payload_bytes, orig_raw_byte_len)` from the stream, returning
    /// `Ok(None)` when `FOOTER_SENTINEL_TENSOR_ID` (`0xFFFF_FFFF`) is reached.
    ///
    /// Used by: `dequantize_lsi4_streaming`, `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`.
    /// Calls: `ChunkHeaderV3::read_after_tensor_id`, `ChunkHeader::read_after_tensor_id`,
    /// `read_chunk_payload_len_and_body`, `passthrough_elem_width`, `safetensors_dtype_to_code`.
    pub(crate) fn next_chunk(&mut self) -> Result<Option<(ChunkHeaderV3, Vec<u8>, usize)>, String> {
        if self.is_passthrough_shard {
            if self.pt_tensor_idx >= self.pt_tensors.len() {
                let p = pad8(self.pt_total_payload_bytes as usize);
                if p > 0 {
                    let mut pad_b = [0u8; 8];
                    self.reader.read_exact(&mut pad_b[..p]).map_err(|e| {
                        format!("failed reading passthrough payload padding: {}", e)
                    })?;
                    self.bytes_read += p as u64;
                }
                let mut tid_b = [0u8; 4];
                self.reader.read_exact(&mut tid_b).map_err(|e| {
                    format!("unexpected EOF reading passthrough footer sentinel: {}", e)
                })?;
                let tid = u32::from_le_bytes(tid_b);
                if tid != FOOTER_SENTINEL_TENSOR_ID {
                    return Err("LSI4 passthrough footer sentinel mismatch".to_string());
                }
                self.expected_footer_offset = self.bytes_read;
                self.bytes_read += 4;
                return Ok(None);
            }
            let tid = self.pt_tensor_idx as u32;
            let cidx = self.pt_tensor_chunk_idx;
            let t = &self.pt_tensors[self.pt_tensor_idx];
            let blen = t.byte_len();
            let rem = blen - self.pt_tensor_bytes_done;
            let take = (rem as usize).min(4 * 1024 * 1024);
            let mut buf = vec![0u8; take];
            if take > 0 {
                self.reader.read_exact(&mut buf).map_err(|e| {
                    format!("failed reading passthrough tensor '{}': {}", t.name, e)
                })?;
                self.bytes_read += take as u64;
            }
            let elem_w = passthrough_elem_width(&t.dtype);
            let dcode = safetensors_dtype_to_code(&t.dtype);
            let elem_offset = self.pt_tensor_bytes_done / (elem_w as u64);
            let num_elems = (take / elem_w) as u32;

            self.pt_tensor_bytes_done += take as u64;
            self.pt_total_payload_bytes += take as u64;
            self.pt_tensor_chunk_idx += 1;
            self.pt_chunks_emitted += 1;
            if self.pt_tensor_bytes_done >= blen {
                self.pt_tensor_idx += 1;
                self.pt_tensor_chunk_idx = 0;
                self.pt_tensor_bytes_done = 0;
            }

            let chdr = ChunkHeaderV3 {
                base: ChunkHeader {
                    tensor_id: tid,
                    chunk_idx: cidx,
                    elem_offset,
                    num_elems,
                    codec: CODEC_PASSTHROUGH,
                    mode_flags: if self.bitwise_strict { 1 } else { 0 },
                    n_slices: 0,
                    dtype_code: dcode,
                },
                tier_mask: 1 << 7,
                basis_flags: 0,
                accuracy_mode: 0,
                residual_depth: 0,
                layout_flags: 0,
                disabled_dtypes_lo: (self.disabled_dtypes_mask & 0xFFFF) as u16,
            };
            return Ok(Some((chdr, buf, take)));
        }

        let mut tid_b = [0u8; 4];
        self.reader
            .read_exact(&mut tid_b)
            .map_err(|e| format!("unexpected EOF reading chunk tensor_id: {}", e))?;
        let tid = u32::from_le_bytes(tid_b);
        if tid == FOOTER_SENTINEL_TENSOR_ID {
            self.expected_footer_offset = self.bytes_read;
            self.bytes_read += 4;
            return Ok(None);
        }

        let chdr = if self.is_v3 {
            let h = ChunkHeaderV3::read_after_tensor_id(tid, &mut self.reader)
                .map_err(|e| format!("failed reading ChunkHeaderV3: {}", e))?;
            self.bytes_read += 32;
            h
        } else {
            let b = ChunkHeader::read_after_tensor_id(tid, &mut self.reader)
                .map_err(|e| format!("failed reading ChunkHeader: {}", e))?;
            self.bytes_read += 24;
            ChunkHeaderV3 {
                base: b,
                tier_mask: 0,
                basis_flags: 0,
                accuracy_mode: 0,
                residual_depth: 0,
                layout_flags: 0,
                disabled_dtypes_lo: 0,
            }
        };

        let (payload, orig_raw_len, payload_wire_bytes) =
            read_chunk_payload_len_and_body(&mut self.reader)?;
        self.bytes_read += payload_wire_bytes as u64;
        Ok(Some((chdr, payload, orig_raw_len)))
    }

    /// Consume and validate the `.lsi4` footer index, `TensorRuntimeDesc` records, `SHA-256` digests,
    /// `footer_offset`, `LSI4END` trailer magic, and strict end-of-file (`0` trailing bytes).
    ///
    /// Used by: `dequantize_lsi4_streaming`, `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`.
    /// Calls: `Read::read_exact`, `Read::read`, `TensorRuntimeDesc::from_bytes`.
    pub(crate) fn finish_footer(&mut self) -> Result<(u64, [u8; 32], [u8; 32], u64), String> {
        let mut b4 = [0u8; 4];
        self.reader
            .read_exact(&mut b4)
            .map_err(|e| format!("failed reading footer pad: {}", e))?;
        self.bytes_read += 4;

        let num_chunks = if self.is_passthrough_shard {
            self.pt_chunks_emitted
        } else {
            let mut b8 = [0u8; 8];
            self.reader
                .read_exact(&mut b8)
                .map_err(|e| format!("failed reading footer num_chunks: {}", e))?;
            let nc = u64::from_le_bytes(b8);
            self.bytes_read += 8;

            let num_descs = if self.is_v3 {
                let mut db = [0u8; 8];
                self.reader
                    .read_exact(&mut db)
                    .map_err(|e| format!("failed reading footer num_descs: {}", e))?;
                self.bytes_read += 8;
                u64::from_le_bytes(db)
            } else {
                0
            };

            let mut entry_buf = [0u8; 24];
            for _ in 0..nc {
                self.reader
                    .read_exact(&mut entry_buf)
                    .map_err(|e| format!("failed reading footer entry: {}", e))?;
            }
            self.bytes_read += nc * 24;

            if self.is_v3 {
                let mut desc_buf = [0u8; 64];
                for _ in 0..num_descs {
                    self.reader
                        .read_exact(&mut desc_buf)
                        .map_err(|e| format!("failed reading footer TensorRuntimeDesc: {}", e))?;
                    let _ = TensorRuntimeDesc::from_bytes(&desc_buf)?;
                }
                self.bytes_read += num_descs * 64;
            }
            nc
        };

        let mut orig_sha = [0u8; 32];
        self.reader
            .read_exact(&mut orig_sha)
            .map_err(|e| format!("failed reading footer orig_sha256: {}", e))?;
        let mut recon_sha = [0u8; 32];
        self.reader
            .read_exact(&mut recon_sha)
            .map_err(|e| format!("failed reading footer recon_sha256: {}", e))?;
        let mut foff_b = [0u8; 8];
        self.reader
            .read_exact(&mut foff_b)
            .map_err(|e| format!("failed reading footer_offset: {}", e))?;
        let foff = u64::from_le_bytes(foff_b);
        let mut end_magic = [0u8; 8];
        self.reader
            .read_exact(&mut end_magic)
            .map_err(|e| format!("failed reading end magic: {}", e))?;
        self.bytes_read += 80;

        let expected_end = if self.is_v3 {
            LSI4_V3_END_MAGIC
        } else {
            LSI4_END_MAGIC
        };
        if &end_magic != expected_end {
            return Err("invalid LSI4END footer magic".to_string());
        }
        if foff != self.expected_footer_offset {
            return Err(format!(
                "LSI4 footer_offset mismatch: header says {}, actual {}",
                foff, self.expected_footer_offset
            ));
        }
        let mut trailing = [0u8; 1];
        match self.reader.read(&mut trailing) {
            Ok(0) => {}
            Ok(_) => {
                return Err(
                    "LSI4 strict-EOF check failed: trailing bytes after LSI4END".to_string(),
                )
            }
            Err(e) => return Err(format!("LSI4 strict-EOF check failed: {}", e)),
        }
        Ok((num_chunks, orig_sha, recon_sha, foff))
    }
}

/// Stream-dequantize an `.lsi4` container (`v0.2` or `v0.3`, file or `"-"` stdin) into `.safetensors`
/// (`output_path` or `"-"` stdout) in bounded RAM, verifying `SHA-256` against the footer digest.
///
/// Used by: `dequantize_auto`, `crate::stream`, and integration tests in `engine/tests/`.
/// Calls: `Lsi4StreamReader`, `parse_safetensors_header`, `OutSink`, `decode_chunk_payload_any`,
/// `denormalize_lsi4_packed_chunk_if_needed`, `read_proc_self_rss_kib`, `hex_encode`.
pub fn dequantize_lsi4_streaming(
    input_path: &str,
    output_path: &str,
) -> Result<DequantizeSummary, String> {
    dequantize_lsi4_streaming_with_budget(input_path, output_path, "auto", None)
}

/// Streaming `.lsi4 -> .safetensors` dequantizer using an explicit `mem_max` and optional worker-thread
/// count (`--threads <N>`), decoding RAM-bounded chunk batches deterministically inside a scoped `rayon` pool.
///
/// Used by: `dequantize_lsi4_streaming` and `dequantize_auto_with_budget`.
/// Calls: `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`, `decode_chunk_payload_any`.
pub fn dequantize_lsi4_streaming_with_budget(
    input_path: &str,
    output_path: &str,
    mem_max: &str,
    threads_override: Option<usize>,
) -> Result<DequantizeSummary, String> {
    let budget = MemBudget::resolve_with_threads(mem_max, threads_override)?;
    budget.install_in_pool(|| {
        dequantize_lsi4_streaming_inner(input_path, output_path, &budget)
    })?
}

pub(crate) fn dequantize_lsi4_streaming_inner(
    input_path: &str,
    output_path: &str,
    budget: &MemBudget,
) -> Result<DequantizeSummary, String> {
    let t0 = Instant::now();
    let mut stdin_holder = None;
    let mut lsi4 = Lsi4StreamReader::open(input_path, &mut stdin_holder)?;
    let (hdr_tensors, _) = parse_safetensors_header(&lsi4.hdr_json)?;

    let mut sink = OutSink::open(output_path)?;
    let mut hasher = Sha256::new();

    let st_hlen_le = (lsi4.meta_len as u64).to_le_bytes();
    sink.write_bytes(&st_hlen_le)?;
    hasher.update(&st_hlen_le);
    sink.write_bytes(&lsi4.hdr_json)?;
    hasher.update(&lsi4.hdr_json);

    let mut chunks_seen = 0u64;

    if budget.resolved_threads > 1 {
        let batch_ram_cap = budget.batch_ram_cap_bytes();
        let max_batch_len = budget.resolved_threads.saturating_mul(2).max(2);
        let mut pending: Vec<(ChunkHeaderV3, Vec<u8>, usize)> = Vec::with_capacity(max_batch_len);
        let mut pending_bytes = 0usize;

        let flush_batch = |batch: &mut Vec<(ChunkHeaderV3, Vec<u8>, usize)>,
                           sink: &mut OutSink,
                           hasher: &mut Sha256,
                           chunks_seen: &mut u64|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            let decoded_vec: Vec<Vec<u8>> = batch
                .par_iter()
                .map(|(chdr, payload, orig_raw_len)| crate::common::size_parser::with_outer_tensor_parallel_guard(|| {
                    let mut out = Vec::new();
                    decode_chunk_payload_any(&chdr.base, *orig_raw_len, payload, &mut out)?;
                    if let Some(tm) = hdr_tensors.get(chdr.base.tensor_id as usize) {
                        denormalize_lsi4_packed_chunk_if_needed(
                            chdr.base.mode_flags,
                            &tm.shape,
                            &mut out,
                        );
                    }
                    if out.len() != *orig_raw_len {
                        return Err(format!(
                            "chunk decoded len mismatch: got {}, expected {}",
                            out.len(),
                            orig_raw_len
                        ));
                    }
                    Ok(out)
                }))
                .collect::<Result<Vec<_>, String>>()?;
            for decoded_buf in &decoded_vec {
                sink.write_bytes(decoded_buf)?;
                hasher.update(decoded_buf);
                *chunks_seen += 1;
            }
            batch.clear();
            Ok(())
        };

        while let Some((chdr, payload, orig_raw_len)) = lsi4.next_chunk()? {
            let est_bytes = payload.len().saturating_add(orig_raw_len.saturating_mul(2));
            if !pending.is_empty()
                && (pending.len() >= max_batch_len
                    || pending_bytes.saturating_add(est_bytes) > batch_ram_cap)
            {
                flush_batch(&mut pending, &mut sink, &mut hasher, &mut chunks_seen)?;
                pending_bytes = 0;
            }
            pending_bytes = pending_bytes.saturating_add(est_bytes);
            pending.push((chdr, payload, orig_raw_len));
            if pending.len() >= max_batch_len || pending_bytes >= batch_ram_cap {
                flush_batch(&mut pending, &mut sink, &mut hasher, &mut chunks_seen)?;
                pending_bytes = 0;
            }
        }
        flush_batch(&mut pending, &mut sink, &mut hasher, &mut chunks_seen)?;
    } else {
        let mut decoded_buf = Vec::new();
        while let Some((chdr, payload, orig_raw_len)) = lsi4.next_chunk()? {
            decode_chunk_payload_any(&chdr.base, orig_raw_len, &payload, &mut decoded_buf)?;
            if let Some(tm) = hdr_tensors.get(chdr.base.tensor_id as usize) {
                denormalize_lsi4_packed_chunk_if_needed(
                    chdr.base.mode_flags,
                    &tm.shape,
                    &mut decoded_buf,
                );
            }
            if decoded_buf.len() != orig_raw_len {
                return Err(format!(
                    "chunk decoded len mismatch: got {}, expected {}",
                    decoded_buf.len(),
                    orig_raw_len
                ));
            }
            sink.write_bytes(&decoded_buf)?;
            hasher.update(&decoded_buf);
            chunks_seen += 1;
        }
    }

    let (footer_chunks, orig_sha, recon_expected_sha, _) = lsi4.finish_footer()?;
    if chunks_seen != footer_chunks {
        return Err(format!(
            "chunk count mismatch: decoded {}, footer expected {}",
            chunks_seen, footer_chunks
        ));
    }

    let total_out_bytes = sink.finish()?;
    let actual_sha: [u8; 32] = hasher.finalize().into();
    let sha_ok = actual_sha == recon_expected_sha;
    let bit_exact = actual_sha == orig_sha;
    let elapsed = t0.elapsed().as_secs_f64();
    let (hwm_kib, _) = read_proc_self_rss_kib();

    if !sha_ok {
        return Err(format!(
            "SHA-256 mismatch on dequantize! actual={}, expected={}",
            hex_encode(&actual_sha),
            hex_encode(&recon_expected_sha)
        ));
    }

    let deq_acc = if lsi4.bitwise_strict || !lsi4.is_v3 {
        AccuracyMode::StrictBitwise
    } else {
        AccuracyMode::from_u8(lsi4.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise)
    };

    Ok(DequantizeSummary {
        input_path: input_path.to_string(),
        output_path: output_path.to_string(),
        num_chunks: chunks_seen,
        output_safetensors_bytes: total_out_bytes,
        reconstructed_sha256: hex_encode(&actual_sha),
        expected_sha256: hex_encode(&recon_expected_sha),
        orig_safetensors_sha256: hex_encode(&orig_sha),
        sha256_verified: sha_ok,
        bit_exact_match: bit_exact,
        outcome_lossless_match: sha_ok && (deq_acc.is_lossless() || bit_exact),
        elapsed_sec: elapsed,
        throughput_mib_s: (total_out_bytes as f64 / (1024.0 * 1024.0)) / elapsed.max(1e-9),
        peak_rss_kib: hwm_kib,
        resolved_threads: budget.resolved_threads,
    })
}

/// Compute empirical Shannon entropy $H = -\sum_i p_i \log_2(p_i)$ in bits per symbol from `counts`.
///
/// Mathematical exactness: Skips zero-frequency bins (`0 * log2(0) == 0`) and returns `0.0` when `total == 0`.
///
/// Used by: `RunningInspector::finalize` and `crate::stream`.
/// Calls: `f64::log2`.
pub(crate) fn shannon_entropy_from_counts(counts: &[u64], total: u64) -> f64 {
    if total == 0 {
        return 0.0;
    }
    let inv_tot = 1.0 / (total as f64);
    let mut h = 0.0f64;
    for &c in counts {
        if c > 0 {
            let p = (c as f64) * inv_tot;
            h -= p * p.log2();
        }
    }
    h
}

/// Count mathematical value mismatches between `orig` and `recon` raw tensor bytes, treating
/// `+0.0` and `-0.0` (`0x0` vs `0x8` in `NVFP4`, IEEE signed zeros in floats) as equal outcomes.
///
/// Exactness: Any non-zero bit difference (including `NaN` bit differences since `va != 0.0`)
/// increments `mis` by `1`.
///
/// Used by: `verify_lsi4_against_safetensors` and `verify_safetensors_shard` in `checkpoint_packager`.
/// Calls: `FloatFormat::from_dtype_code`, `FloatFormat::raw_bits_to_f64`.
pub(crate) fn count_outcome_mismatches(dtype_code: u8, orig: &[u8], recon: &[u8]) -> u64 {
    if orig.len() != recon.len() {
        return (orig.len().max(recon.len())) as u64;
    }
    if dtype_code == DTYPE_CODE_NVFP4 {
        let mut mis = 0u64;
        for (&a, &b) in orig.iter().zip(recon.iter()) {
            let n0a = a & 0xF;
            let n1a = a >> 4;
            let n0b = b & 0xF;
            let n1b = b >> 4;
            if n0a != n0b && !((n0a == 0 || n0a == 8) && (n0b == 0 || n0b == 8)) {
                mis += 1;
            }
            if n1a != n1b && !((n1a == 0 || n1a == 8) && (n1b == 0 || n1b == 8)) {
                mis += 1;
            }
        }
        return mis;
    }
    if let Some(ff) = FloatFormat::from_dtype_code(dtype_code) {
        let w = ff.spec().byte_width;
        let mut mis = 0u64;
        for (ac, bc) in orig.chunks_exact(w).zip(recon.chunks_exact(w)) {
            if ac == bc {
                continue;
            }
            let va = match w {
                1 => ff.raw_bits_to_f64(ac[0] as u32),
                2 => ff.raw_bits_to_f64(u16::from_le_bytes([ac[0], ac[1]]) as u32),
                4 => ff.raw_bits_to_f64(u32::from_le_bytes(ac.try_into().unwrap())),
                8 => f64::from_bits(u64::from_le_bytes(ac.try_into().unwrap())),
                _ => unreachable!(),
            };
            let vb = match w {
                1 => ff.raw_bits_to_f64(bc[0] as u32),
                2 => ff.raw_bits_to_f64(u16::from_le_bytes([bc[0], bc[1]]) as u32),
                4 => ff.raw_bits_to_f64(u32::from_le_bytes(bc.try_into().unwrap())),
                8 => f64::from_bits(u64::from_le_bytes(bc.try_into().unwrap())),
                _ => unreachable!(),
            };
            if va == 0.0 && vb == 0.0 {
                continue;
            }
            mis += 1;
        }
        return mis;
    }
    orig.iter().zip(recon.iter()).filter(|(a, b)| a != b).count() as u64
}

/// Accumulate per-block `QuantTierStats` across `CODEC_BITLOCK_V3`, `CODEC_CASCADE_V2`, `CODEC_DIRECT_NVFP4`,
/// and `CODEC_PASSTHROUGH` chunk payloads during streaming verification and inspection.
///
/// Used by: `RunningInspector::observe_chunk`, `verify_lsi4_against_safetensors`, and `verify_safetensors_shard`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `QuantTierV3::from_u8`, `parse_cascade_tags`.
pub(crate) fn observe_payload_quant_tiers(
    chdr: &ChunkHeader,
    payload: &[u8],
    decoded_bytes: &[u8],
    quant_tiers: &mut QuantTierStats,
) -> Result<(), String> {
    if chdr.codec == CODEC_BITLOCK_V3 {
        let (hdr, entries) = parse_v3_payload_directory(payload)?;
        let dcode = DtypeCode::from_u8(chdr.dtype_code).unwrap_or(DtypeCode::Other);
        let is_4bit = dcode.is_packed_4bit();
        let total_weights = if is_4bit {
            decoded_bytes.len() * 2
        } else {
            decoded_bytes.len() / dcode.elem_byte_width().max(1)
        };
        let blk_sz = (hdr.block_size as usize).max(16);

        if entries.is_empty() {
            quant_tiers.native_bytes += decoded_bytes.len() as u64;
            quant_tiers.stored_bytes += payload.len() as u64;
            let n_blks = if total_weights == 0 {
                0
            } else {
                (total_weights + blk_sz - 1) / blk_sz
            };
            let avg = if n_blks > 0 {
                (payload.len() as u64) / (n_blks as u64)
            } else {
                0
            };
            for blk in 0..n_blks {
                let valid = (total_weights - blk * blk_sz).min(blk_sz);
                quant_tiers.record_block(QuantTier::Zero, valid as u64, avg);
            }
            return Ok(());
        }

        if entries.len() == 1 && entries[0].encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
            let inner = v3_plane_slice(payload, &entries[0])?;
            let mut inner_hdr = *chdr;
            inner_hdr.codec = CODEC_CASCADE_V2;
            return observe_payload_quant_tiers(&inner_hdr, inner, decoded_bytes, quant_tiers);
        }

        if entries.len() == 1
            && entries[0].encoding == ENC_PASSTHROUGH
            && (entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
        {
            let tier = if dcode == DtypeCode::Nvfp4 {
                QuantTier::DenseInt4
            } else {
                QuantTier::Passthrough
            };
            let n_blks = if total_weights == 0 {
                0
            } else {
                (total_weights + blk_sz - 1) / blk_sz
            };
            quant_tiers.native_bytes += decoded_bytes.len() as u64;
            quant_tiers.stored_bytes += payload.len() as u64;
            let avg = if n_blks > 0 {
                (payload.len() as u64) / (n_blks as u64)
            } else {
                0
            };
            for blk in 0..n_blks {
                let valid = (total_weights - blk * blk_sz).min(blk_sz);
                quant_tiers.record_block(tier, valid as u64, avg);
            }
            return Ok(());
        }

        quant_tiers.native_bytes += decoded_bytes.len() as u64;
        quant_tiers.stored_bytes += payload.len() as u64;
        let mut weights_left = total_weights;
        for e in entries.iter() {
            if e.tier_id >= 0x80 || (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
                continue;
            }
            let tier_v3 = QuantTierV3::from_u8(e.tier_id).unwrap_or(QuantTierV3::T7Fp64OrPassthrough);
            let is_f64_cascade =
                e.elem_dtype == DTYPE_CODE_F64 && e.encoding != ENC_PASSTHROUGH;
            let tier = tier_v3.to_legacy_quant_tier(is_f64_cascade);

            if (e.plane_flags & (PLANE_FLAG_CSR_PATCH | PLANE_FLAG_PLANE_B)) != 0 {
                quant_tiers.tier_bytes[tier as usize] += e.byte_len_u32 as u64;
                continue;
            }

            let count_blks = if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0
                && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) == 0
            {
                let ps = v3_plane_slice(payload, e)?;
                if ps.len() >= 4 {
                    u32::from_le_bytes(ps[0..4].try_into().unwrap()) as usize
                } else {
                    0
                }
            } else {
                (e.elem_count as usize).div_ceil(blk_sz)
            };
            if count_blks == 0 {
                continue;
            }
            let avg_b = (e.byte_len_u32 as u64) / (count_blks as u64);
            for _ in 0..count_blks {
                let w = weights_left.min(blk_sz);
                weights_left -= w;
                quant_tiers.record_block(tier, w as u64, avg_b);
            }
        }
        return Ok(());
    }

    if chdr.codec == CODEC_CASCADE_V2 {
        if payload.is_empty() {
            return Ok(());
        }
        let flags = payload[0];
        let tfmt = CascadeInputFormat::from_dtype_code(chdr.dtype_code)
            .ok_or_else(|| format!("unknown TCAS dtype_code {}", chdr.dtype_code))?;
        let (num_items, weights_per_elem, native_blk_cap) = match tfmt {
            CascadeInputFormat::Nvfp4 => (chdr.num_elems as usize, 2usize, 8usize),
            CascadeInputFormat::Float(_ff) => (chdr.num_elems as usize, 1usize, 16usize),
        };
        let num_blocks = if num_items == 0 {
            0
        } else {
            (num_items + native_blk_cap - 1) / native_blk_cap
        };
        quant_tiers.native_bytes += decoded_bytes.len() as u64;
        quant_tiers.stored_bytes += payload.len() as u64;
        if num_blocks == 0 {
            return Ok(());
        }
        let avg_blk_bytes = (payload.len() as u64) / (num_blocks as u64).max(1);
        let (tag_reader, _) = parse_cascade_tags(flags, num_blocks, &payload[1..])?;
        for blk in 0..num_blocks {
            let tier = tag_reader.tier_at(blk)?;
            let valid_items = (num_items - blk * native_blk_cap).min(native_blk_cap);
            quant_tiers.record_block(
                tier,
                (valid_items * weights_per_elem) as u64,
                avg_blk_bytes,
            );
        }
        return Ok(());
    }

    let tier = if chdr.codec == CODEC_DIRECT_NVFP4 {
        QuantTier::DenseInt4
    } else {
        QuantTier::Passthrough
    };
    let (items, blk_cap, wpe) = if chdr.dtype_code == DTYPE_CODE_NVFP4 {
        (chdr.num_elems as usize, 8usize, 2usize)
    } else {
        (chdr.num_elems as usize, 16usize, 1usize)
    };
    let n_blks = if items == 0 {
        0
    } else {
        (items + blk_cap - 1) / blk_cap
    };
    quant_tiers.native_bytes += decoded_bytes.len() as u64;
    quant_tiers.stored_bytes += payload.len() as u64;
    let avg_bytes = if n_blks > 0 {
        (payload.len() as u64) / (n_blks as u64)
    } else {
        0
    };
    for blk in 0..n_blks {
        let valid = (items - blk * blk_cap).min(blk_cap);
        quant_tiers.record_block(tier, (valid * wpe) as u64, avg_bytes);
    }
    Ok(())
}

/// Canonical 8-tier JSON histogram labels reported in `InspectReport`.
/// Used by: `RunningInspector::finalize`.
/// Calls: None (constant).
const V2_TIER_NAMES: [&str; 8] = [
    "tier0_zero_0op",
    "tier1_sparse_2of4_int4",
    "tier2_dense_int4",
    "tier3_int8_or_fp8",
    "tier4_cascade_bf16",
    "tier5_cascade_fp32",
    "tier6_cascade_fp64",
    "tier7_passthrough",
];

/// Bounded-memory streaming accumulator computing byte/symbol Shannon entropies, `Plane-A` vs `Plane-B`
/// footprints, and 8-tier histograms across `.lsi4` or BitLock `.safetensors` shards.
///
/// Used by: `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, and `inspect_safetensors_shard`.
/// Calls: `RunningInspector::new`, `RunningInspector::observe_chunk`, `RunningInspector::finalize`.
pub(crate) struct RunningInspector {
    pub num_tensors: usize,
    pub format_version: String,
    pub bitwise_strict: bool,
    pub all_bf16_or_f16: bool,
    pub orig_byte_hist: [u64; 256],
    pub orig_u16_hist: Vec<u64>,
    pub stored_byte_hist: [u64; 256],
    pub quant_tiers: QuantTierStats,
    pub vram_plane_a_bytes: u64,
    pub host_plane_b_bytes: u64,
    pub total_weights: u64,
    pub orig_payload_bytes: u64,
    pub stored_payload_bytes: u64,
    pub header_bytes: u64,
}

impl RunningInspector {
    /// Initialize a `RunningInspector` for `tensors`, allocating a `65,536`-entry `u16` symbol histogram
    /// iff every tensor in the shard is 16-bit floating-point (`BF16` or `F16`).
    ///
    /// Used by: `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, and `inspect_safetensors_shard`.
    /// Calls: None.
    pub(crate) fn new(
        tensors: &[TensorMeta],
        st_header_total_bytes: u64,
        bitwise_strict: bool,
        format_version: &str,
    ) -> Self {
        let all_16 =
            !tensors.is_empty() && tensors.iter().all(|t| t.dtype == "BF16" || t.dtype == "F16");
        Self {
            num_tensors: tensors.len(),
            format_version: format_version.to_string(),
            bitwise_strict,
            all_bf16_or_f16: all_16,
            orig_byte_hist: [0; 256],
            orig_u16_hist: if all_16 {
                vec![0u64; 65536]
            } else {
                Vec::new()
            },
            stored_byte_hist: [0; 256],
            quant_tiers: QuantTierStats::default(),
            vram_plane_a_bytes: 0,
            host_plane_b_bytes: 0,
            total_weights: 0,
            orig_payload_bytes: 0,
            stored_payload_bytes: 0,
            header_bytes: st_header_total_bytes,
        }
    }

    /// Update byte histograms, residency byte totals, and `QuantTierStats` with a single decoded chunk.
    ///
    /// Used by: `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, and `inspect_safetensors_shard`.
    /// Calls: `DtypeCode::from_u8`, `FloatFormat::from_dtype_code`, `v3_payload_plane_a_and_b_bytes`,
    /// `estimate_vram_plane_a_chunk_bytes`, `observe_payload_quant_tiers`.
    pub(crate) fn observe_chunk(
        &mut self,
        chdr: &ChunkHeader,
        payload: &[u8],
        decoded_bytes: &[u8],
    ) -> Result<(), String> {
        self.stored_payload_bytes += payload.len() as u64;
        for &b in payload {
            self.stored_byte_hist[b as usize] += 1;
        }
        self.orig_payload_bytes += decoded_bytes.len() as u64;
        for &b in decoded_bytes {
            self.orig_byte_hist[b as usize] += 1;
        }
        if self.all_bf16_or_f16 {
            for pair in decoded_bytes.chunks_exact(2) {
                let sym = u16::from_le_bytes([pair[0], pair[1]]) as usize;
                self.orig_u16_hist[sym] += 1;
            }
        }

        let is_nvfp4 = chdr.dtype_code == DTYPE_CODE_NVFP4;
        let is_packed_4bit =
            DtypeCode::from_u8(chdr.dtype_code).map_or(false, |d| d.is_packed_4bit());
        let float_fmt = if is_packed_4bit {
            None
        } else {
            FloatFormat::from_dtype_code(chdr.dtype_code)
        };
        let w_in_chunk = if is_packed_4bit {
            (decoded_bytes.len() as u64) * 2
        } else {
            chdr.num_elems as u64
        };
        self.total_weights += w_in_chunk;
        if chdr.codec == CODEC_BITLOCK_V3 {
            if let Some((pa, pb)) = v3_payload_plane_a_and_b_bytes(payload) {
                self.vram_plane_a_bytes += pa;
                self.host_plane_b_bytes += pb;
            } else {
                self.vram_plane_a_bytes += payload.len() as u64;
            }
        } else {
            self.vram_plane_a_bytes += estimate_vram_plane_a_chunk_bytes(
                is_nvfp4,
                float_fmt,
                chdr.num_elems as usize,
                decoded_bytes.len(),
            );
            self.host_plane_b_bytes += payload.len() as u64;
        }
        observe_payload_quant_tiers(chdr, payload, decoded_bytes, &mut self.quant_tiers)
    }

    /// Consume `self` and produce the finalized `InspectReport`.
    ///
    /// Used by: `verify_lsi4_against_safetensors`, `inspect_lsi4_streaming`, and `inspect_safetensors_shard`.
    /// Calls: `shannon_entropy_from_counts`, `read_proc_self_rss_kib`, `QuantTierStats::compute_effective_uniform_tier`.
    pub(crate) fn finalize(
        self,
        lsi4_input: &str,
        num_chunks: u64,
        total_lsi4_bytes: u64,
        orig_sha_hex: String,
        recon_sha_hex: String,
    ) -> InspectReport {
        let orig_total = self.header_bytes + self.orig_payload_bytes;
        let w_denom = self.total_weights.max(1) as f64;
        let orig_byte_tot: u64 = self.orig_byte_hist.iter().sum();
        let stored_byte_tot: u64 = self.stored_byte_hist.iter().sum();
        let u16_ent = if self.all_bf16_or_f16 {
            let u16_tot: u64 = self.orig_u16_hist.iter().sum();
            Some(shannon_entropy_from_counts(&self.orig_u16_hist, u16_tot))
        } else {
            None
        };

        let mut pass_map = HashMap::new();
        for (idx, name) in V2_TIER_NAMES.iter().enumerate() {
            let cnt = self.quant_tiers.tier_blocks[idx];
            if cnt > 0 {
                pass_map.insert((*name).to_string(), cnt);
            }
        }

        let b_tot = self.quant_tiers.total_blocks.max(1) as f64;
        let mut q_counts = HashMap::new();
        q_counts.insert("0_op_zero".to_string(), self.quant_tiers.tier_blocks[0]);
        q_counts.insert(
            "1_op_sparse_2of4".to_string(),
            self.quant_tiers.tier_blocks[1],
        );
        let mut rest_dense = 0u64;
        for idx in 2..8 {
            rest_dense += self.quant_tiers.tier_blocks[idx];
        }
        q_counts.insert("2_op_disjoint_dense".to_string(), rest_dense);

        let mut q_shares = HashMap::new();
        q_shares.insert(
            "0_op_zero_pct".to_string(),
            (self.quant_tiers.tier_blocks[0] as f64 / b_tot) * 100.0,
        );
        q_shares.insert(
            "1_op_sparse_2of4_pct".to_string(),
            (self.quant_tiers.tier_blocks[1] as f64 / b_tot) * 100.0,
        );
        q_shares.insert(
            "2_op_disjoint_dense_pct".to_string(),
            (rest_dense as f64 / b_tot) * 100.0,
        );

        let substreams = (0..8)
            .map(|i| SubstreamStats {
                name: V2_TIER_NAMES[i].to_string(),
                raw_bytes: self.quant_tiers.tier_elements[i],
                stored_bytes: self.quant_tiers.tier_bytes[i],
            })
            .collect();

        let (hwm_kib, _) = read_proc_self_rss_kib();
        let mut stats = self.quant_tiers;
        stats.uniform_base_tier = stats.compute_effective_uniform_tier();

        InspectReport {
            lsi4_input: lsi4_input.to_string(),
            format_version: self.format_version,
            bitwise_strict: self.bitwise_strict,
            num_tensors: self.num_tensors,
            num_chunks,
            original_safetensors_bytes: orig_total,
            total_lsi4_bytes,
            raw_uncompressed_lsi4_payload_bytes: self.orig_payload_bytes,
            stored_compressed_lsi4_payload_bytes: self.stored_payload_bytes,
            overall_compression_ratio: (orig_total as f64) / (total_lsi4_bytes.max(1) as f64),
            overall_size_reduction_pct: (1.0
                - (total_lsi4_bytes as f64) / (orig_total.max(1) as f64))
                * 100.0,
            raw_structural_compression_ratio: (self.orig_payload_bytes as f64)
                / (self.stored_payload_bytes.max(1) as f64),
            total_encoded_weights: self.total_weights,
            original_bits_per_weight: (self.orig_payload_bytes as f64 * 8.0) / w_denom,
            raw_payload_bits_per_weight: (self.stored_payload_bytes as f64 * 8.0) / w_denom,
            final_lsi4_bits_per_weight: (self.stored_payload_bytes as f64 * 8.0) / w_denom,
            vram_plane_a_bytes: self.vram_plane_a_bytes,
            vram_plane_a_bits_per_weight: (self.vram_plane_a_bytes as f64 * 8.0) / w_denom,
            host_plane_b_bytes: self.host_plane_b_bytes,
            host_plane_b_bits_per_weight: (self.host_plane_b_bytes as f64 * 8.0) / w_denom,
            quant_tiers: stats.clone(),
            aligned_8byte_payloads: true,
            zero_decompression_on_load: true,
            original_byte_shannon_entropy_bits_per_byte: shannon_entropy_from_counts(
                &self.orig_byte_hist,
                orig_byte_tot,
            ),
            original_u16_symbol_shannon_entropy_bits_per_elem: u16_ent,
            stored_payload_shannon_entropy_bits_per_byte: shannon_entropy_from_counts(
                &self.stored_byte_hist,
                stored_byte_tot,
            ),
            total_16w_blocks: stats.total_blocks,
            total_passes: stats.total_blocks,
            mean_passes_per_block: 1.0,
            pass_count_histogram: pass_map,
            quad_mode_counts: q_counts,
            quad_mode_shares_pct: q_shares,
            total_escapes: stats.tier_elements[7],
            substreams,
            orig_safetensors_sha256: orig_sha_hex,
            recon_expected_sha256: recon_sha_hex,
            peak_rss_kib: hwm_kib,
        }
    }
}

/// Stream-verify an `.lsi4` container (`v0.2` or `v0.3`, file or `"-"` stdin) against its original
/// `.safetensors` shard, checking verbatim header bytes, `--disable-*` compliance, `SHA-256` footer
/// digests, strict end-of-file framing, and zero byte/outcome mismatches.
///
/// Used by: `verify_auto`, `crate::stream`, and integration tests in `engine/tests/`.
/// Calls: `Lsi4StreamReader`, `parse_safetensors_header`, `validate_v3_payload_disabled_dtypes`,
/// `decode_chunk_payload_any`, `denormalize_lsi4_packed_chunk_if_needed`, `count_outcome_mismatches`,
/// `RunningInspector`, `fadvise_dontneed_range`, `read_proc_self_rss_kib`, `hex_encode`.
pub fn verify_lsi4_against_safetensors(
    lsi4_input: &str,
    orig_safetensors_path: &str,
    compute_inspect: bool,
) -> Result<VerifyReport, String> {
    verify_lsi4_against_safetensors_with_budget(
        lsi4_input,
        orig_safetensors_path,
        compute_inspect,
        "auto",
        None,
    )
}

/// Streaming `.lsi4` vs original `.safetensors` verifier using an explicit `mem_max` and optional
/// worker-thread count (`--threads <N>`), verifying RAM-bounded chunk batches deterministically
/// inside a scoped `rayon` thread pool.
///
/// Used by: `verify_lsi4_against_safetensors` and `verify_auto_with_budget`.
/// Calls: `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`, `decode_chunk_payload_any`.
pub fn verify_lsi4_against_safetensors_with_budget(
    lsi4_input: &str,
    orig_safetensors_path: &str,
    compute_inspect: bool,
    mem_max: &str,
    threads_override: Option<usize>,
) -> Result<VerifyReport, String> {
    let budget = MemBudget::resolve_with_threads(mem_max, threads_override)?;
    budget.install_in_pool(|| {
        verify_lsi4_against_safetensors_inner(
            lsi4_input,
            orig_safetensors_path,
            compute_inspect,
            &budget,
        )
    })?
}

pub(crate) fn verify_lsi4_against_safetensors_inner(
    lsi4_input: &str,
    orig_safetensors_path: &str,
    compute_inspect: bool,
    budget: &MemBudget,
) -> Result<VerifyReport, String> {
    let t0 = Instant::now();
    let mut stdin_holder = None;
    let mut lsi4 = Lsi4StreamReader::open(lsi4_input, &mut stdin_holder)?;

    let mut orig_file = File::open(orig_safetensors_path)
        .map_err(|e| format!("failed to open original '{}': {}", orig_safetensors_path, e))?;

    let (tensors, _) = parse_safetensors_header(&lsi4.hdr_json)?;

    let mut orig_hlen_b = [0u8; 8];
    orig_file
        .read_exact(&mut orig_hlen_b)
        .map_err(|e| format!("failed reading orig header_len: {}", e))?;
    let orig_hlen = u64::from_le_bytes(orig_hlen_b) as usize;
    let mut orig_hdr_json = vec![0u8; orig_hlen];
    orig_file
        .read_exact(&mut orig_hdr_json)
        .map_err(|e| format!("failed reading orig JSON: {}", e))?;

    let mut byte_mismatches = 0u64;
    let mut outcome_mismatches = 0u64;
    let mut verified_bytes = 0u64;
    if !lsi4.is_sliced {
        if orig_hlen != lsi4.meta_len || orig_hdr_json != lsi4.hdr_json {
            return Err("safetensors JSON header bytes do not match verbatim!".to_string());
        }
        verified_bytes += 8 + (orig_hlen as u64);
    }

    let mut recon_hasher = Sha256::new();
    recon_hasher.update(&(lsi4.meta_len as u64).to_le_bytes());
    recon_hasher.update(&lsi4.hdr_json);

    let fmt_ver = if lsi4.is_v3 { "LSI4v3" } else { "LSI4v2" };
    let mut inspector = if compute_inspect {
        Some(RunningInspector::new(
            &tensors,
            8 + (lsi4.meta_len as u64),
            lsi4.bitwise_strict,
            fmt_ver,
        ))
    } else {
        None
    };
    let mut fallback_tiers = QuantTierStats::default();
    let mut fallback_pa = 0u64;
    let mut fallback_pb = 0u64;

    let mut chunks_seen = 0u64;
    let mut orig_data_cursor = (8 + orig_hlen) as u64;

    if budget.resolved_threads > 1 {
        struct VerifyChunkTask {
            chdr: ChunkHeaderV3,
            payload: Vec<u8>,
            orig_raw_len: usize,
            orig_bytes: Vec<u8>,
        }
        struct VerifyChunkDone {
            chdr: ChunkHeaderV3,
            payload: Vec<u8>,
            decoded: Vec<u8>,
            chunk_mismatches: u64,
            chunk_outcome_mismatches: u64,
            fallback_pa: u64,
            fallback_pb: u64,
            chunk_tiers: QuantTierStats,
        }

        let is_v3 = lsi4.is_v3;
        let disabled_mask = lsi4.disabled_dtypes_mask;
        let batch_ram_cap = budget.batch_ram_cap_bytes();
        let max_batch_len = budget.resolved_threads.saturating_mul(2).max(2);
        let mut pending: Vec<VerifyChunkTask> = Vec::with_capacity(max_batch_len);
        let mut pending_bytes = 0usize;

        let flush_verify_batch = |batch: &mut Vec<VerifyChunkTask>,
                                  recon_hasher: &mut Sha256,
                                  byte_mismatches: &mut u64,
                                  outcome_mismatches: &mut u64,
                                  verified_bytes: &mut u64,
                                  inspector: &mut Option<RunningInspector>,
                                  fallback_tiers: &mut QuantTierStats,
                                  fallback_pa: &mut u64,
                                  fallback_pb: &mut u64,
                                  chunks_seen: &mut u64|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            let want_inspect = inspector.is_some();
            let drained = std::mem::take(batch);
            let done_vec: Vec<VerifyChunkDone> = drained
                .into_par_iter()
                .map(|task| crate::common::size_parser::with_outer_tensor_parallel_guard(|| {
                    if is_v3 && disabled_mask != 0 {
                        if task.chdr.base.codec == CODEC_BITLOCK_V3 {
                            validate_v3_payload_disabled_dtypes(
                                &task.payload,
                                task.chdr.base.dtype_code,
                                disabled_mask,
                            )?;
                        } else if task.chdr.base.codec == CODEC_DIRECT_NVFP4
                            && !DisabledDtypesMask(disabled_mask).allows_fp4()
                        {
                            return Err(format!(
                                "disabled dtype violation: CODEC_DIRECT_NVFP4 emitted under mask 0x{:x}",
                                disabled_mask
                            ));
                        }
                    }
                    let mut decoded = Vec::new();
                    decode_chunk_payload_any(
                        &task.chdr.base,
                        task.orig_raw_len,
                        &task.payload,
                        &mut decoded,
                    )?;
                    if let Some(tm) = tensors.get(task.chdr.base.tensor_id as usize) {
                        denormalize_lsi4_packed_chunk_if_needed(
                            task.chdr.base.mode_flags,
                            &tm.shape,
                            &mut decoded,
                        );
                    }
                    if decoded.len() != task.orig_raw_len {
                        return Err(format!(
                            "chunk decoded len mismatch: decoded {}, header expected {}",
                            decoded.len(),
                            task.orig_raw_len
                        ));
                    }
                    let mut chunk_mismatches = 0u64;
                    for (&a, &b) in decoded.iter().zip(task.orig_bytes.iter()) {
                        if a != b {
                            chunk_mismatches += 1;
                        }
                    }
                    let chunk_outcome_mismatches = if chunk_mismatches > 0 {
                        count_outcome_mismatches(
                            task.chdr.base.dtype_code,
                            &task.orig_bytes,
                            &decoded,
                        )
                    } else {
                        0
                    };
                    let mut local_pa = 0u64;
                    let mut local_pb = 0u64;
                    let mut local_tiers = QuantTierStats::default();
                    if !want_inspect {
                        if task.chdr.base.codec == CODEC_BITLOCK_V3 {
                            if let Some((pa, pb)) = v3_payload_plane_a_and_b_bytes(&task.payload) {
                                local_pa = pa;
                                local_pb = pb;
                            } else {
                                local_pa = task.payload.len() as u64;
                            }
                        } else {
                            let is_nvfp4 = task.chdr.base.dtype_code == DTYPE_CODE_NVFP4;
                            let float_fmt = if is_nvfp4 {
                                None
                            } else {
                                FloatFormat::from_dtype_code(task.chdr.base.dtype_code)
                            };
                            local_pa = estimate_vram_plane_a_chunk_bytes(
                                is_nvfp4,
                                float_fmt,
                                task.chdr.base.num_elems as usize,
                                decoded.len(),
                            );
                            local_pb = task.payload.len() as u64;
                        }
                        observe_payload_quant_tiers(
                            &task.chdr.base,
                            &task.payload,
                            &decoded,
                            &mut local_tiers,
                        )?;
                    }
                    Ok(VerifyChunkDone {
                        chdr: task.chdr,
                        payload: task.payload,
                        decoded,
                        chunk_mismatches,
                        chunk_outcome_mismatches,
                        fallback_pa: local_pa,
                        fallback_pb: local_pb,
                        chunk_tiers: local_tiers,
                    })
                }))
                .collect::<Result<Vec<_>, String>>()?;

            for done in done_vec {
                recon_hasher.update(&done.decoded);
                *byte_mismatches += done.chunk_mismatches;
                *outcome_mismatches += done.chunk_outcome_mismatches;
                *verified_bytes += done.decoded.len() as u64;
                if let Some(ref mut insp) = inspector {
                    insp.observe_chunk(&done.chdr.base, &done.payload, &done.decoded)?;
                } else {
                    *fallback_pa += done.fallback_pa;
                    *fallback_pb += done.fallback_pb;
                    fallback_tiers.merge(&done.chunk_tiers);
                }
                *chunks_seen += 1;
            }
            Ok(())
        };

        while let Some((chdr, payload, orig_raw_len)) = lsi4.next_chunk()? {
            let mut orig_bytes = vec![0u8; orig_raw_len];
            if orig_raw_len > 0 {
                orig_file
                    .read_exact(&mut orig_bytes)
                    .map_err(|e| format!("orig read error: {}", e))?;
                fadvise_dontneed_range(&orig_file, orig_data_cursor, orig_raw_len as u64);
                orig_data_cursor += orig_raw_len as u64;
            }
            let est_bytes = payload.len().saturating_add(orig_raw_len.saturating_mul(3));
            if !pending.is_empty()
                && (pending.len() >= max_batch_len
                    || pending_bytes.saturating_add(est_bytes) > batch_ram_cap)
            {
                flush_verify_batch(
                    &mut pending,
                    &mut recon_hasher,
                    &mut byte_mismatches,
                    &mut outcome_mismatches,
                    &mut verified_bytes,
                    &mut inspector,
                    &mut fallback_tiers,
                    &mut fallback_pa,
                    &mut fallback_pb,
                    &mut chunks_seen,
                )?;
                pending_bytes = 0;
            }
            pending_bytes = pending_bytes.saturating_add(est_bytes);
            pending.push(VerifyChunkTask {
                chdr,
                payload,
                orig_raw_len,
                orig_bytes,
            });
            if pending.len() >= max_batch_len || pending_bytes >= batch_ram_cap {
                flush_verify_batch(
                    &mut pending,
                    &mut recon_hasher,
                    &mut byte_mismatches,
                    &mut outcome_mismatches,
                    &mut verified_bytes,
                    &mut inspector,
                    &mut fallback_tiers,
                    &mut fallback_pa,
                    &mut fallback_pb,
                    &mut chunks_seen,
                )?;
                pending_bytes = 0;
            }
        }
        flush_verify_batch(
            &mut pending,
            &mut recon_hasher,
            &mut byte_mismatches,
            &mut outcome_mismatches,
            &mut verified_bytes,
            &mut inspector,
            &mut fallback_tiers,
            &mut fallback_pa,
            &mut fallback_pb,
            &mut chunks_seen,
        )?;
    } else {
        let mut decoded_buf = Vec::new();
        let mut orig_cmp_buf = Vec::new();
        while let Some((chdr, payload, orig_raw_len)) = lsi4.next_chunk()? {
            if lsi4.is_v3 && lsi4.disabled_dtypes_mask != 0 {
                if chdr.base.codec == CODEC_BITLOCK_V3 {
                    validate_v3_payload_disabled_dtypes(
                        &payload,
                        chdr.base.dtype_code,
                        lsi4.disabled_dtypes_mask,
                    )?;
                } else if chdr.base.codec == CODEC_DIRECT_NVFP4
                    && !DisabledDtypesMask(lsi4.disabled_dtypes_mask).allows_fp4()
                {
                    return Err(format!(
                        "disabled dtype violation: CODEC_DIRECT_NVFP4 emitted under mask 0x{:x}",
                        lsi4.disabled_dtypes_mask
                    ));
                }
            }
            decode_chunk_payload_any(&chdr.base, orig_raw_len, &payload, &mut decoded_buf)?;
            if let Some(tm) = tensors.get(chdr.base.tensor_id as usize) {
                denormalize_lsi4_packed_chunk_if_needed(
                    chdr.base.mode_flags,
                    &tm.shape,
                    &mut decoded_buf,
                );
            }
            if decoded_buf.len() != orig_raw_len {
                return Err(format!(
                    "chunk decoded len mismatch: decoded {}, header expected {}",
                    decoded_buf.len(),
                    orig_raw_len
                ));
            }
            recon_hasher.update(&decoded_buf);

            orig_cmp_buf.resize(decoded_buf.len(), 0u8);
            if !decoded_buf.is_empty() {
                orig_file
                    .read_exact(&mut orig_cmp_buf)
                    .map_err(|e| format!("orig read error: {}", e))?;
                fadvise_dontneed_range(&orig_file, orig_data_cursor, decoded_buf.len() as u64);
                orig_data_cursor += decoded_buf.len() as u64;
            }

            let mut chunk_mismatches = 0u64;
            for (&a, &b) in decoded_buf.iter().zip(orig_cmp_buf.iter()) {
                if a != b {
                    chunk_mismatches += 1;
                }
            }
            if chunk_mismatches > 0 {
                byte_mismatches += chunk_mismatches;
                outcome_mismatches +=
                    count_outcome_mismatches(chdr.base.dtype_code, &orig_cmp_buf, &decoded_buf);
            }
            verified_bytes += decoded_buf.len() as u64;

            if let Some(ref mut insp) = inspector {
                insp.observe_chunk(&chdr.base, &payload, &decoded_buf)?;
            } else {
                if chdr.base.codec == CODEC_BITLOCK_V3 {
                    if let Some((pa, pb)) = v3_payload_plane_a_and_b_bytes(&payload) {
                        fallback_pa += pa;
                        fallback_pb += pb;
                    } else {
                        fallback_pa += payload.len() as u64;
                    }
                } else {
                    let is_nvfp4 = chdr.base.dtype_code == DTYPE_CODE_NVFP4;
                    let float_fmt = if is_nvfp4 {
                        None
                    } else {
                        FloatFormat::from_dtype_code(chdr.base.dtype_code)
                    };
                    fallback_pa += estimate_vram_plane_a_chunk_bytes(
                        is_nvfp4,
                        float_fmt,
                        chdr.base.num_elems as usize,
                        decoded_buf.len(),
                    );
                    fallback_pb += payload.len() as u64;
                }
                observe_payload_quant_tiers(&chdr.base, &payload, &decoded_buf, &mut fallback_tiers)?;
            }
            chunks_seen += 1;
        }
    }

    let (footer_chunks, orig_sha, recon_expected_sha, _) = lsi4.finish_footer()?;
    let total_lsi4_bytes_read = lsi4.bytes_read;

    let actual_sha: [u8; 32] = recon_hasher.finalize().into();
    let sha_match = actual_sha == recon_expected_sha && chunks_seen == footer_chunks;
    let bit_exact = sha_match && actual_sha == orig_sha && byte_mismatches == 0;
    let outcome_ok = sha_match && outcome_mismatches == 0;
    let verify_ok = sha_match && outcome_mismatches == 0;
    let elapsed = t0.elapsed().as_secs_f64();
    let (hwm_kib, _) = read_proc_self_rss_kib();

    let (vram_pa, host_pb, mut tiers_rep, inspect_rep) = if let Some(insp) = inspector {
        let pa = insp.vram_plane_a_bytes;
        let pb = insp.host_plane_b_bytes;
        let tr = insp.quant_tiers.clone();
        let rep = insp.finalize(
            lsi4_input,
            chunks_seen,
            total_lsi4_bytes_read,
            hex_encode(&orig_sha),
            hex_encode(&recon_expected_sha),
        );
        (pa, pb, tr, Some(rep))
    } else {
        (fallback_pa, fallback_pb, fallback_tiers, None)
    };
    tiers_rep.uniform_base_tier = tiers_rep.compute_effective_uniform_tier();

    if !verify_ok || (lsi4.bitwise_strict && !bit_exact) {
        return Err(format!(
            "verify failed! byte_mismatches={}, outcome_mismatches={}, actual_sha={}, expected_sha={}",
            byte_mismatches,
            outcome_mismatches,
            hex_encode(&actual_sha),
            hex_encode(&recon_expected_sha)
        ));
    }

    Ok(VerifyReport {
        lsi4_input: lsi4_input.to_string(),
        original_safetensors: orig_safetensors_path.to_string(),
        bitwise_strict: lsi4.bitwise_strict,
        verified_bytes,
        verified_chunks: chunks_seen,
        byte_mismatches,
        outcome_mismatches,
        reconstructed_sha256: hex_encode(&actual_sha),
        footer_expected_sha256: hex_encode(&recon_expected_sha),
        bit_exact_match: bit_exact,
        outcome_lossless_match: outcome_ok,
        vram_plane_a_bytes: vram_pa,
        host_plane_b_bytes: host_pb,
        quant_tiers: tiers_rep,
        elapsed_sec: elapsed,
        throughput_mib_s: (verified_bytes as f64 / (1024.0 * 1024.0)) / elapsed.max(1e-9),
        peak_rss_kib: hwm_kib,
        resolved_threads: budget.resolved_threads,
        inspect: inspect_rep,
    })
}

/// Stream-inspect an `.lsi4` container (`v0.2` or `v0.3`, file or `"-"` stdin) in bounded RAM and
/// return its `InspectReport`.
///
/// Used by: `inspect_auto`, `crate::stream`, and integration tests in `engine/tests/`.
/// Calls: `Lsi4StreamReader`, `parse_safetensors_header`, `RunningInspector`,
/// `decode_chunk_payload_any`, `denormalize_lsi4_packed_chunk_if_needed`, `hex_encode`.
pub fn inspect_lsi4_streaming(lsi4_input: &str) -> Result<InspectReport, String> {
    let mut stdin_holder = None;
    let mut lsi4 = Lsi4StreamReader::open(lsi4_input, &mut stdin_holder)?;

    let (tensors, _) = parse_safetensors_header(&lsi4.hdr_json)?;
    let fmt_ver = if lsi4.is_v3 { "LSI4v3" } else { "LSI4v2" };
    let mut inspector = RunningInspector::new(
        &tensors,
        8 + (lsi4.meta_len as u64),
        lsi4.bitwise_strict,
        fmt_ver,
    );
    let mut decoded_buf = Vec::new();
    let mut chunks_seen = 0u64;

    while let Some((chdr, payload, orig_raw_len)) = lsi4.next_chunk()? {
        decode_chunk_payload_any(&chdr.base, orig_raw_len, &payload, &mut decoded_buf)?;
        if let Some(tm) = tensors.get(chdr.base.tensor_id as usize) {
            denormalize_lsi4_packed_chunk_if_needed(
                chdr.base.mode_flags,
                &tm.shape,
                &mut decoded_buf,
            );
        }
        inspector.observe_chunk(&chdr.base, &payload, &decoded_buf)?;
        chunks_seen += 1;
    }

    let (_, orig_sha, recon_sha, _) = lsi4.finish_footer()?;
    let total_lsi4_bytes = lsi4.bytes_read;

    Ok(inspector.finalize(
        lsi4_input,
        chunks_seen,
        total_lsi4_bytes,
        hex_encode(&orig_sha),
        hex_encode(&recon_sha),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify exact 24-byte `ChunkHeader` and 32-byte `ChunkHeaderV3` little-endian serialization round-trip.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `ChunkHeaderV3::write_le`, `ChunkHeaderV3::from_bytes`, `ChunkHeaderV3::read_after_tensor_id`.
    #[test]
    fn test_chunk_header_v2_and_v3_wire_roundtrip() {
        let hdr = ChunkHeaderV3 {
            base: ChunkHeader {
                tensor_id: 7,
                chunk_idx: 2,
                elem_offset: 131_072,
                num_elems: 65_536,
                codec: CODEC_BITLOCK_V3,
                mode_flags: 0x83,
                n_slices: 3,
                dtype_code: 3,
            },
            tier_mask: 0x1A,
            basis_flags: 1,
            accuracy_mode: 1,
            residual_depth: 0,
            layout_flags: 0,
            disabled_dtypes_lo: 0x0006,
        };
        let mut wire = Vec::new();
        hdr.write_le(&mut wire).unwrap();
        assert_eq!(wire.len(), 32);
        let arr: &[u8; 32] = wire.as_slice().try_into().unwrap();
        let parsed = ChunkHeaderV3::from_bytes(arr);
        assert_eq!(parsed.base.tensor_id, 7);
        assert_eq!(parsed.base.elem_offset, 131_072);
        assert_eq!(parsed.tier_mask, 0x1A);
        assert_eq!(parsed.disabled_dtypes_lo, 0x0006);

        let mut cursor = io::Cursor::new(&wire[4..]);
        let streamed = ChunkHeaderV3::read_after_tensor_id(7, &mut cursor).unwrap();
        assert_eq!(streamed.base.num_elems, 65_536);
        assert_eq!(streamed.accuracy_mode, 1);
    }
}
