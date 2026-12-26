// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! On-disk KV checkpoint binary header format, CRC32C checksum, and geometry metadata.
//!
//! Defines the little-endian `BITLOCKK` header wire format, exact integer KV stream byte
//! calculations, hardware-accelerated SSE4.2 / table-fallback CRC32C, model/RoPE
//! compatibility fingerprints, and multimodal image-span prefix matching.
//!
//! Used by: `crate::serve::kv_disk_cache::{disk_io, manager, persistence, worker, mod}`.
//! Calls: `std` only (optional SSE4.2 CRC32C intrinsic on `x86_64`).

use std::fs;
use std::path::{Path, PathBuf};

// ---- Constants & flags ------------------------------------------------------------------------

/// 8-byte magic `"BITLOCKK"` stored as little-endian bytes.
pub const CKPT_MAGIC: u64 = u64::from_le_bytes(*b"BITLOCKK");
/// Current on-disk header format version.
pub const CKPT_VERSION: u32 = 1;
/// Header flag marking a `fork_from()` prefix placeholder with no committed engine state yet.
/// Such slots are delta-extensible but skipped by `find_best_prefix()` until committed.
pub const CKPT_FLAG_UNCOMMITTED_FORK: u32 = 1 << 0;

/// Bytes per token entry in `tokens.bin`.
pub const CKPT_TOK_BYTES: usize = 4;
/// Target upper bound on one streaming chunk buffer (~32 MiB) to bound peak RAM.
pub const CKPT_TARGET_CHUNK_BYTES: usize = 32 * 1024 * 1024;
/// Upper cap on tokens per streaming chunk.
pub const CKPT_MAX_CHUNK_TOKENS: usize = 4096;

/// Default knobs confirmed in `PLAN_NATIVE_SERVER.md`.
pub const DEFAULT_MAX_SLOTS: usize = 8;
pub const DEFAULT_MIN_TOKENS: usize = 4096;
pub const DEFAULT_RESTORE_THREADS: usize = 5;
pub const DEFAULT_VERIFY_RESTORE: bool = true;

/// Serialized size in bytes of `BitlockKvCkptHeader` (fixed width, padding-free).
pub const CKPT_HEADER_SER_SIZE: usize = 8   // magic
    + 4   // version
    + 4   // model_hash
    + 4   // rope_hash
    + 4   // rope_type
    + 4   // rope_auto_yarn
    + 8   // rope_freq_base_bits
    + 8   // rope_factor_bits
    + 8   // rope_orig_ctx_bits
    + 8   // rope_ext_factor_bits
    + 4   // kv_dtype
    + 4   // num_layers
    + 4   // num_kv_heads
    + 4   // head_dim
    + 4   // k_scale_bytes_per_tok_layer
    + 4   // v_scale_bytes_per_tok_layer
    + 8   // tok_record_bytes
    + 8   // committed_len
    + 4   // next_tok
    + 4   // flags
    + 4   // last_target_prob_bits
    + 4   // last_target_margin_bits
    + 8   // state_size
    + 8   // kv_bytes
    + 4   // tok_crc32c
    + 4   // kv_crc32c
    + 4   // state_crc32c
    + 4;  // header_crc32c

// ---- OS-universal default checkpoint directory ------------------------------------------------

/// Resolves the OS-appropriate default KV checkpoint directory without extra crates:
/// - Linux / Android / Termux: `$XDG_CACHE_HOME/bitlock/kv_checkpoints` (fallback `$HOME/.cache/...`)
/// - macOS: `$HOME/Library/Caches/bitlock/kv_checkpoints`
/// - Windows: `%LOCALAPPDATA%\bitlock\kv_checkpoints` (fallback `%USERPROFILE%\.cache\...`)
pub fn default_ckpt_dir() -> PathBuf {
    #[cfg(target_os = "windows")]
    {
        if let Some(local) = non_empty_env_path("LOCALAPPDATA") {
            return local.join("bitlock").join("kv_checkpoints");
        }
        if let Some(profile) = non_empty_env_path("USERPROFILE") {
            return profile.join(".cache").join("bitlock").join("kv_checkpoints");
        }
        PathBuf::from("bitlock").join("kv_checkpoints")
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(home) = non_empty_env_path("HOME") {
            return home
                .join("Library")
                .join("Caches")
                .join("bitlock")
                .join("kv_checkpoints");
        }
        PathBuf::from(".cache").join("bitlock").join("kv_checkpoints")
    }
    #[cfg(not(any(target_os = "windows", target_os = "macos")))]
    {
        if let Some(xdg) = non_empty_env_path("XDG_CACHE_HOME") {
            return xdg.join("bitlock").join("kv_checkpoints");
        }
        if let Some(home) = non_empty_env_path("HOME") {
            return home.join(".cache").join("bitlock").join("kv_checkpoints");
        }
        PathBuf::from(".cache").join("bitlock").join("kv_checkpoints")
    }
}

fn non_empty_env_path(key: &str) -> Option<PathBuf> {
    let val = std::env::var_os(key)?;
    if val.is_empty() {
        return None;
    }
    Some(PathBuf::from(val))
}

// ---- CRC32C (Castagnoli, poly 0x1EDC6F41, reflected 0x82F63B78) -------------------------------

const fn build_crc32c_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut crc = i;
        let mut k = 0;
        while k < 8 {
            crc = if (crc & 1) != 0 {
                0x82F6_3B78_u32 ^ (crc >> 1)
            } else {
                crc >> 1
            };
            k += 1;
        }
        table[i as usize] = crc;
        i += 1;
    }
    table
}

static CRC32C_TABLE: [u32; 256] = build_crc32c_table();

/// Pure software Castagnoli CRC32C table path (always available, cross-checked against HW).
pub fn crc32c_table(data: &[u8], seed: u32) -> u32 {
    let mut crc = !seed;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = CRC32C_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.2")]
unsafe fn crc32c_sse42(data: &[u8], mut crc: u32) -> u32 {
    use std::arch::x86_64::{_mm_crc32_u64, _mm_crc32_u8};
    let mut offset = 0usize;
    let len = data.len();
    let mut crc64 = u64::from(crc);
    while offset + 8 <= len {
        let mut buf = [0u8; 8];
        buf.copy_from_slice(&data[offset..offset + 8]);
        let word = u64::from_ne_bytes(buf);
        crc64 = _mm_crc32_u64(crc64, word);
        offset += 8;
    }
    crc = crc64 as u32;
    while offset < len {
        crc = _mm_crc32_u8(crc, data[offset]);
        offset += 1;
    }
    crc
}

/// Returns `true` when runtime CPU detection enables hardware SSE4.2 CRC32C.
pub fn crc32c_uses_hw() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("sse4.2")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Castagnoli CRC32C with runtime-dispatched SSE4.2 hardware acceleration on `x86_64`
/// and identical software table fallback on all other architectures.
pub fn crc32c(data: &[u8], seed: u32) -> u32 {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("sse4.2") {
            let raw = unsafe { crc32c_sse42(data, !seed) };
            return !raw;
        }
    }
    crc32c_table(data, seed)
}

// ---- KV geometry & dtype ----------------------------------------------------------------------

/// On-disk KV element precision tag. Values `3..=5` are reserved for future quantized KV caches.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u32)]
pub enum KvCacheDtype {
    Bf16 = 0,
    Fp16 = 1,
    Fp32 = 2,
    /// Reserved (Roadmap #3).
    Fp8E4m3 = 3,
    /// Reserved (Roadmap #3).
    Int8 = 4,
    /// Reserved (Roadmap #3).
    Int4 = 5,
}

impl KvCacheDtype {
    pub fn from_u32(val: u32) -> Option<Self> {
        match val {
            0 => Some(Self::Bf16),
            1 => Some(Self::Fp16),
            2 => Some(Self::Fp32),
            3 => Some(Self::Fp8E4m3),
            4 => Some(Self::Int8),
            5 => Some(Self::Int4),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Fp16 => "fp16",
            Self::Fp32 => "fp32",
            Self::Fp8E4m3 => "fp8_e4m3",
            Self::Int8 => "int8",
            Self::Int4 => "int4",
        }
    }

    /// Parses a dtype string (`bf16`, `fp16`, `fp32`, etc.) case-insensitively.
    pub fn from_str_name(name: &str) -> Option<Self> {
        match name.trim().to_ascii_lowercase().as_str() {
            "bf16" | "bfloat16" => Some(Self::Bf16),
            "fp16" | "f16" | "float16" => Some(Self::Fp16),
            "fp32" | "f32" | "float32" => Some(Self::Fp32),
            "fp8" | "fp8_e4m3" => Some(Self::Fp8E4m3),
            "int8" | "i8" => Some(Self::Int8),
            "int4" | "i4" => Some(Self::Int4),
            _ => None,
        }
    }

    /// Exact byte size of `elem_count` packed elements (pure integer).
    /// Returns `None` if `Int4` receives an odd element count.
    pub fn packed_bytes(self, elem_count: usize) -> Option<usize> {
        match self {
            Self::Bf16 | Self::Fp16 => elem_count.checked_mul(2),
            Self::Fp32 => elem_count.checked_mul(4),
            Self::Fp8E4m3 | Self::Int8 => Some(elem_count),
            Self::Int4 => {
                if (elem_count & 1) != 0 {
                    None
                } else {
                    Some(elem_count / 2)
                }
            }
        }
    }
}

/// Model-derived KV cache geometry stored in the checkpoint header.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvGeometry {
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub kv_dtype: KvCacheDtype,
    /// Reserved per-token per-layer K scale byte count (`0` for native BF16/FP16/FP32).
    pub k_scale_bytes_per_tok_layer: u32,
    /// Reserved per-token per-layer V scale byte count (`0` for native BF16/FP16/FP32).
    pub v_scale_bytes_per_tok_layer: u32,
}

impl KvGeometry {
    /// Creates geometry for a standard native-precision attention model.
    pub fn native(num_layers: u32, num_kv_heads: u32, head_dim: u32, kv_dtype: KvCacheDtype) -> Self {
        Self {
            num_layers,
            num_kv_heads,
            head_dim,
            kv_dtype,
            k_scale_bytes_per_tok_layer: 0,
            v_scale_bytes_per_tok_layer: 0,
        }
    }

    /// Bytes for one token's K (or V) payload in one layer (excludes optional scale bytes).
    pub fn k_or_v_bytes_per_tok_layer(&self) -> Option<usize> {
        let elems = (self.num_kv_heads as usize).checked_mul(self.head_dim as usize)?;
        self.kv_dtype.packed_bytes(elems)
    }

    /// Total bytes for one layer of one token (`K + V + k_scale + v_scale`).
    pub fn layer_record_bytes(&self) -> Option<usize> {
        let kv_each = self.k_or_v_bytes_per_tok_layer()?;
        kv_each
            .checked_mul(2)?
            .checked_add(self.k_scale_bytes_per_tok_layer as usize)?
            .checked_add(self.v_scale_bytes_per_tok_layer as usize)
    }

    /// Canonical record bytes for one token across all layers.
    pub fn tok_record_bytes(&self) -> Option<usize> {
        (self.num_layers as usize).checked_mul(self.layer_record_bytes()?)
    }

    /// Total `kv_stream.bin` bytes for `token_count` tokens.
    pub fn kv_stream_bytes(&self, token_count: usize) -> Option<u64> {
        let rec = self.tok_record_bytes()? as u64;
        rec.checked_mul(token_count as u64)
    }

    /// Bounded chunk size in tokens so peak streaming buffer RAM stays near `~32 MiB`.
    pub fn chunk_tokens(&self) -> usize {
        let Some(rec) = self.tok_record_bytes() else {
            return 1;
        };
        if rec == 0 {
            return CKPT_MAX_CHUNK_TOKENS;
        }
        (CKPT_TARGET_CHUNK_BYTES / rec).clamp(1, CKPT_MAX_CHUNK_TOKENS)
    }
}

/// Exact bit-pattern inputs for RoPE compatibility fingerprinting (zero float math).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct RopeFingerprintInput {
    pub rope_type: i32,
    pub auto_yarn: bool,
    pub freq_base_bits: u64,
    pub factor_bits: u64,
    pub freq_scale_in_bits: u64,
    pub orig_ctx_bits: u64,
    pub ext_factor_bits: u64,
    pub attn_factor_bits: u64,
    pub beta_fast_bits: u64,
    pub beta_slow_bits: u64,
}

impl RopeFingerprintInput {
    /// Standard linear RoPE with the given `rope_theta` raw IEEE-754 bits.
    pub fn from_theta_f32_bits(theta_f32_bits: u32) -> Self {
        Self {
            rope_type: 0,
            auto_yarn: false,
            freq_base_bits: u64::from(theta_f32_bits),
            ..Self::default()
        }
    }
}

// ---- Header serialization ---------------------------------------------------------------------

struct ByteWriter {
    buf: Vec<u8>,
}

impl ByteWriter {
    fn with_capacity(cap: usize) -> Self {
        Self {
            buf: Vec::with_capacity(cap),
        }
    }
    fn u32(&mut self, val: u32) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
    fn i32(&mut self, val: i32) {
        self.u32(val as u32);
    }
    fn u64(&mut self, val: u64) {
        self.buf.extend_from_slice(&val.to_le_bytes());
    }
}

struct ByteReader<'a> {
    data: &'a [u8],
    offset: usize,
    ok: bool,
}

impl<'a> ByteReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            offset: 0,
            ok: true,
        }
    }
    fn u32(&mut self) -> u32 {
        if self.offset + 4 > self.data.len() {
            self.ok = false;
            return 0;
        }
        let mut bytes = [0u8; 4];
        bytes.copy_from_slice(&self.data[self.offset..self.offset + 4]);
        self.offset += 4;
        u32::from_le_bytes(bytes)
    }
    fn i32(&mut self) -> i32 {
        self.u32() as i32
    }
    fn u64(&mut self) -> u64 {
        if self.offset + 8 > self.data.len() {
            self.ok = false;
            return 0;
        }
        let mut bytes = [0u8; 8];
        bytes.copy_from_slice(&self.data[self.offset..self.offset + 8]);
        self.offset += 8;
        u64::from_le_bytes(bytes)
    }
}

/// On-disk checkpoint header serialized field-by-field in little-endian order.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BitlockKvCkptHeader {
    pub valid: bool,
    pub model_hash: u32,
    pub rope_hash: u32,
    pub rope_type: i32,
    pub rope_auto_yarn: i32,
    pub rope_freq_base_bits: u64,
    pub rope_factor_bits: u64,
    pub rope_orig_ctx_bits: u64,
    pub rope_ext_factor_bits: u64,
    pub kv_dtype: u32,
    pub num_layers: u32,
    pub num_kv_heads: u32,
    pub head_dim: u32,
    pub k_scale_bytes_per_tok_layer: u32,
    pub v_scale_bytes_per_tok_layer: u32,
    pub tok_record_bytes: u64,
    pub committed_len: u64,
    /// Continuation token sampled at `committed_len` (`-1` when unset).
    pub next_tok: i32,
    /// Bit flags (`CKPT_FLAG_UNCOMMITTED_FORK`, etc.).
    pub flags: u32,
    /// Exact raw bits of the last target confidence probability (default `1.0f32`).
    pub last_target_prob_bits: u32,
    /// Exact raw bits of the last target confidence margin (default `10.0f32`).
    pub last_target_margin_bits: u32,
    pub state_size: u64,
    pub kv_bytes: u64,
    pub tok_crc32c: u32,
    pub kv_crc32c: u32,
    pub state_crc32c: u32,
    pub header_crc32c: u32,
}

impl Default for BitlockKvCkptHeader {
    fn default() -> Self {
        Self {
            valid: false,
            model_hash: 0,
            rope_hash: 0,
            rope_type: 0,
            rope_auto_yarn: 0,
            rope_freq_base_bits: 0,
            rope_factor_bits: 0,
            rope_orig_ctx_bits: 0,
            rope_ext_factor_bits: 0,
            kv_dtype: KvCacheDtype::Bf16 as u32,
            num_layers: 0,
            num_kv_heads: 0,
            head_dim: 0,
            k_scale_bytes_per_tok_layer: 0,
            v_scale_bytes_per_tok_layer: 0,
            tok_record_bytes: 0,
            committed_len: 0,
            next_tok: -1,
            flags: 0,
            last_target_prob_bits: 0x3F80_0000,   // 1.0f32
            last_target_margin_bits: 0x4120_0000, // 10.0f32
            state_size: 0,
            kv_bytes: 0,
            tok_crc32c: 0,
            kv_crc32c: 0,
            state_crc32c: 0,
            header_crc32c: 0,
        }
    }
}

impl BitlockKvCkptHeader {
    fn write_fields(&self, writer: &mut ByteWriter, zero_header_crc: bool) {
        writer.u64(CKPT_MAGIC);
        writer.u32(CKPT_VERSION);
        writer.u32(self.model_hash);
        writer.u32(self.rope_hash);
        writer.i32(self.rope_type);
        writer.i32(self.rope_auto_yarn);
        writer.u64(self.rope_freq_base_bits);
        writer.u64(self.rope_factor_bits);
        writer.u64(self.rope_orig_ctx_bits);
        writer.u64(self.rope_ext_factor_bits);
        writer.u32(self.kv_dtype);
        writer.u32(self.num_layers);
        writer.u32(self.num_kv_heads);
        writer.u32(self.head_dim);
        writer.u32(self.k_scale_bytes_per_tok_layer);
        writer.u32(self.v_scale_bytes_per_tok_layer);
        writer.u64(self.tok_record_bytes);
        writer.u64(self.committed_len);
        writer.i32(self.next_tok);
        writer.u32(self.flags);
        writer.u32(self.last_target_prob_bits);
        writer.u32(self.last_target_margin_bits);
        writer.u64(self.state_size);
        writer.u64(self.kv_bytes);
        writer.u32(self.tok_crc32c);
        writer.u32(self.kv_crc32c);
        writer.u32(self.state_crc32c);
        writer.u32(if zero_header_crc { 0 } else { self.header_crc32c });
    }

    /// Serializes the header with a freshly computed `header_crc32c`.
    pub fn serialize(&self) -> [u8; CKPT_HEADER_SER_SIZE] {
        let mut writer = ByteWriter::with_capacity(CKPT_HEADER_SER_SIZE);
        self.write_fields(&mut writer, true);
        debug_assert_eq!(writer.buf.len(), CKPT_HEADER_SER_SIZE);
        let crc = crc32c(&writer.buf, 0);
        let crc_offset = CKPT_HEADER_SER_SIZE - 4;
        writer.buf[crc_offset..].copy_from_slice(&crc.to_le_bytes());
        let mut out = [0u8; CKPT_HEADER_SER_SIZE];
        out.copy_from_slice(&writer.buf);
        out
    }

    /// Deserializes and validates magic, version, and `header_crc32c`.
    pub fn deserialize(data: &[u8]) -> Option<Self> {
        if data.len() < CKPT_HEADER_SER_SIZE {
            return None;
        }
        let mut reader = ByteReader::new(&data[..CKPT_HEADER_SER_SIZE]);
        if reader.u64() != CKPT_MAGIC {
            return None;
        }
        if reader.u32() != CKPT_VERSION {
            return None;
        }
        let header = Self {
            valid: false,
            model_hash: reader.u32(),
            rope_hash: reader.u32(),
            rope_type: reader.i32(),
            rope_auto_yarn: reader.i32(),
            rope_freq_base_bits: reader.u64(),
            rope_factor_bits: reader.u64(),
            rope_orig_ctx_bits: reader.u64(),
            rope_ext_factor_bits: reader.u64(),
            kv_dtype: reader.u32(),
            num_layers: reader.u32(),
            num_kv_heads: reader.u32(),
            head_dim: reader.u32(),
            k_scale_bytes_per_tok_layer: reader.u32(),
            v_scale_bytes_per_tok_layer: reader.u32(),
            tok_record_bytes: reader.u64(),
            committed_len: reader.u64(),
            next_tok: reader.i32(),
            flags: reader.u32(),
            last_target_prob_bits: reader.u32(),
            last_target_margin_bits: reader.u32(),
            state_size: reader.u64(),
            kv_bytes: reader.u64(),
            tok_crc32c: reader.u32(),
            kv_crc32c: reader.u32(),
            state_crc32c: reader.u32(),
            header_crc32c: reader.u32(),
        };
        if !reader.ok {
            return None;
        }
        let mut zeroed = ByteWriter::with_capacity(CKPT_HEADER_SER_SIZE);
        header.write_fields(&mut zeroed, true);
        let expected_crc = crc32c(&zeroed.buf, 0);
        if expected_crc != header.header_crc32c {
            return None;
        }
        Some(Self {
            valid: true,
            ..header
        })
    }

    pub fn is_uncommitted_fork(&self) -> bool {
        (self.flags & CKPT_FLAG_UNCOMMITTED_FORK) != 0
    }

    /// Computes a deterministic CRC32C fingerprint of model identity files (read-only).
    pub fn fingerprint_model(model_dir: &Path) -> u32 {
        const IDENTITY_FILES: &[&str] = &[
            "config.json",
            "hf_quant_config.json",
            "model.safetensors.index.json",
            "generation_config.json",
            "tokenizer_config.json",
            "bitlock_manifest.json",
        ];
        let mut acc = 0u32;
        for name in IDENTITY_FILES {
            let path = model_dir.join(name);
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            acc = crc32c(name.as_bytes(), acc);
            acc = crc32c(&bytes, acc);
            let len_bytes = (bytes.len() as u64).to_le_bytes();
            acc = crc32c(&len_bytes, acc);
        }
        acc
    }

    /// Computes a deterministic CRC32C fingerprint for opt-in sibling-model checkpoint sharing
    /// (`BITLOCK_CKPT_ALLOW_SIBLING_MODELS=1`, e.g., normal & abliterated variants with identical
    /// `generation_config.json`, `tokenizer_config.json`, and RoPE/KV geometry).
    ///
    /// Strict per-model isolation (`fingerprint_model`) remains the default and is mandatory
    /// whenever `BITLOCK_CKPT_STRICT_MODEL_HASH=1` or during `Rule #1` verification.
    pub fn fingerprint_sibling_model(model_dir: &Path) -> u32 {
        const SIBLING_FILES: &[&str] = &["generation_config.json", "tokenizer_config.json"];
        let mut acc = 0x51B1_1F0Eu32;
        for name in SIBLING_FILES {
            let path = model_dir.join(name);
            let Ok(bytes) = fs::read(&path) else {
                continue;
            };
            acc = crc32c(name.as_bytes(), acc);
            acc = crc32c(&bytes, acc);
            let len_bytes = (bytes.len() as u64).to_le_bytes();
            acc = crc32c(&len_bytes, acc);
        }
        acc
    }

    /// Computes a deterministic CRC32C fingerprint of resolved RoPE parameters.
    pub fn fingerprint_rope(rope: &RopeFingerprintInput) -> u32 {
        let mut writer = ByteWriter::with_capacity(72);
        writer.i32(rope.rope_type);
        writer.u64(rope.freq_base_bits);
        writer.u64(rope.factor_bits);
        writer.u64(rope.freq_scale_in_bits);
        writer.u64(rope.orig_ctx_bits);
        writer.u64(rope.ext_factor_bits);
        writer.u64(rope.attn_factor_bits);
        writer.u64(rope.beta_fast_bits);
        writer.u64(rope.beta_slow_bits);
        writer.i32(i32::from(rope.auto_yarn));
        crc32c(&writer.buf, 0)
    }

    /// Returns `true` iff this header matches the model hash, RoPE hash, and KV geometry.
    pub fn matches_compatible(
        &self,
        model_hash: u32,
        rope_hash: u32,
        geometry: &KvGeometry,
    ) -> bool {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return false;
        };
        self.valid
            && self.model_hash == model_hash
            && self.rope_hash == rope_hash
            && self.kv_dtype == geometry.kv_dtype as u32
            && self.num_layers == geometry.num_layers
            && self.num_kv_heads == geometry.num_kv_heads
            && self.head_dim == geometry.head_dim
            && self.k_scale_bytes_per_tok_layer == geometry.k_scale_bytes_per_tok_layer
            && self.v_scale_bytes_per_tok_layer == geometry.v_scale_bytes_per_tok_layer
            && self.tok_record_bytes == rec_bytes as u64
    }
}

// ---- Multimodal image span metadata -----------------------------------------------------------

/// Optional multimodal image span entry stored in `images.bin` (16 bytes LE per span).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CkptImgSpan {
    pub cell: i32,
    pub n_tok: i32,
    pub hash: u64,
}

/// Checks whether all image spans intersecting `[0..prefix_len)` match identically
/// and none straddle the `prefix_len` boundary.
pub fn ckpt_img_prefix_matches(
    old_imgs: &[CkptImgSpan],
    new_imgs: &[CkptImgSpan],
    prefix_len: usize,
) -> bool {
    let old_in: Vec<&CkptImgSpan> = old_imgs
        .iter()
        .filter(|sp| sp.cell >= 0 && (sp.cell as usize) < prefix_len)
        .collect();
    let new_in: Vec<&CkptImgSpan> = new_imgs
        .iter()
        .filter(|sp| sp.cell >= 0 && (sp.cell as usize) < prefix_len)
        .collect();
    if old_in.len() != new_in.len() {
        return false;
    }
    for (old_sp, new_sp) in old_in.iter().zip(new_in.iter()) {
        if *old_sp != *new_sp || old_sp.n_tok < 0 {
            return false;
        }
        let end = (old_sp.cell as usize).saturating_add(old_sp.n_tok as usize);
        if end > prefix_len {
            return false;
        }
    }
    true
}

