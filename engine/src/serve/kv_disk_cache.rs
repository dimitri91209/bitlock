//! Persistent disk KV-cache checkpointing for arbitrary BitLock models.
//!
//! Pure-Rust, OS-universal port of `nvfp4_disk_ckpt.{hpp,cpp}` parameterized by
//! model-derived KV geometry `(num_layers, num_kv_heads, head_dim, kv_dtype)`.
//!
//! # On-disk slot layout (`<ckpt-dir>/slot_<id>/`)
//! - `tokens.bin`: committed little-endian `u32` token IDs (Tier-3 prefix index).
//! - `kv_stream.bin`: append-only canonical linear stream `[0..L)` independent of
//!   device/host split or `max_seq_len`. Each token record contains `num_layers`
//!   contiguous layer blocks of `K | V | optional k_scale | optional v_scale`.
//! - `images.bin` *(optional)*: multimodal `CkptImgSpan` entries for prefix matching.
//! - `state.bin.tmp` -> atomic rename **`state.bin`**: little-endian field-by-field
//!   header (`BITLOCKK` magic, CRCs, geometry, RoPE bit-patterns) followed by the
//!   optional opaque engine state blob. Committed strictly after KV/token bytes are
//!   durable so a crash mid-turn preserves the prior committed `state.bin`.
//!
//! All arithmetic is exact integer math (zero floating-point operations); IEEE-754
//! RoPE / confidence metadata fields are stored verbatim as raw bit patterns.
//!
//! Used by: `engine/src/serve/{http,openai_api}.rs`, `engine/src/cli/commands_serve.rs`.
//! Calls: `std` only (zero extra crates; optional SSE4.2 CRC32C on `x86_64`).

use std::collections::VecDeque;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Condvar, Mutex};
use std::thread::{self, JoinHandle};
use std::time::Instant;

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
    /// Reserved (Roadmap #2).
    Fp8E4m3 = 3,
    /// Reserved (Roadmap #2).
    Int8 = 4,
    /// Reserved (Roadmap #2).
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
            "lsi4_manifest.json",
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

// ---- Prefix resume & completed-turn persistence guards ----------------------------------------

/// Exact action to take when a disk slot matches a prefix of length `M` of a request of length `N`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PrefixResume {
    /// Slot cannot serve this request; re-prefill from scratch.
    None,
    /// `M == N` and greedy: reuse the committed `next_tok` directly (never re-step token `M - 1`).
    ReuseSavedNext,
    /// `M == N` and sampling: re-run only LM head + sampler from the saved final hidden row.
    ResampleFromHidden,
    /// `M < N`: restore `[0..M)` and prefill only the tail `[M..N)`.
    PrefillTail,
}

/// Decides how to resume a matching prefix of length `matched_len` (`M`) for request length
/// `request_len` (`N`) without ever double-stepping token `M - 1`.
pub fn decide_prefix_resume(
    matched_len: usize,
    request_len: usize,
    greedy: bool,
    final_hidden_len: i64,
) -> PrefixResume {
    if matched_len == 0 || matched_len > request_len {
        return PrefixResume::None;
    }
    if matched_len < request_len {
        return PrefixResume::PrefillTail;
    }
    if greedy {
        return PrefixResume::ReuseSavedNext;
    }
    if final_hidden_len >= 0 && (final_hidden_len as usize) == matched_len {
        PrefixResume::ResampleFromHidden
    } else {
        PrefixResume::None
    }
}

/// Tokenizer-derived special token IDs for conversation identity and end-of-turn checks.
/// Parameterized per model (never hardcoded to one vocabulary).
#[derive(Debug, Clone, Default)]
pub struct TurnMarkers {
    pub msg_start_ids: Vec<u32>,
    pub msg_end_ids: Vec<u32>,
    pub system_id: Option<u32>,
    pub think_open_ids: Vec<u32>,
    pub think_close_ids: Vec<u32>,
    pub tool_call_open_ids: Vec<u32>,
    pub tool_call_close_ids: Vec<u32>,
    pub whitespace_ids: Vec<u32>,
}

/// Returns `true` iff a generation ended at a clean, persistable assistant turn boundary:
/// - `stopped_cleanly` is `true` (EOS / stop sequence, not length cutoff or cancel),
/// - any `<think>` opened in the assistant turn was closed by `</think>`,
/// - no `<tool_call>` block remains open or was left as an incomplete intermediate step,
/// - if thinking was opened, non-whitespace post-think content or a closed tool call exists.
pub fn is_completed_assistant_turn(
    history: &[u32],
    prompt_len: usize,
    stopped_cleanly: bool,
    markers: &TurnMarkers,
) -> bool {
    if !stopped_cleanly || prompt_len >= history.len() {
        return false;
    }
    let mut scan_start = prompt_len;
    if !markers.msg_start_ids.is_empty() {
        for idx in (0..prompt_len).rev() {
            if markers.msg_start_ids.contains(&history[idx]) {
                scan_start = idx;
                break;
            }
        }
    }
    let mut saw_think_open = false;
    let mut in_think = false;
    let mut think_closed = false;
    let mut in_tool_call = false;
    let mut saw_tool_call = false;
    let mut has_post_think_content = false;

    for &tid in &history[scan_start..] {
        if markers.think_open_ids.contains(&tid) && !think_closed {
            saw_think_open = true;
            in_think = true;
        } else if markers.think_close_ids.contains(&tid) && in_think {
            in_think = false;
            think_closed = true;
        } else if !in_think {
            if markers.tool_call_open_ids.contains(&tid) {
                in_tool_call = true;
                saw_tool_call = true;
            } else if markers.tool_call_close_ids.contains(&tid) && in_tool_call {
                in_tool_call = false;
            } else if think_closed && !markers.whitespace_ids.contains(&tid) {
                has_post_think_content = true;
            }
        }
    }

    if in_think || in_tool_call || saw_tool_call {
        return false;
    }
    if saw_think_open && !has_post_think_content {
        return false;
    }
    true
}

fn first_user_msg_span(ids: &[u32], markers: &TurnMarkers) -> Option<(usize, usize)> {
    if markers.msg_start_ids.is_empty() {
        return None;
    }
    let mut i = 0usize;
    while i + 1 < ids.len() {
        if !markers.msg_start_ids.contains(&ids[i]) {
            i += 1;
            continue;
        }
        if markers.system_id == Some(ids[i + 1]) {
            i += 1;
            continue;
        }
        let lo = i;
        let cap = ids.len().min(i + 1024);
        let mut hi = cap;
        for (j, &tok) in ids.iter().enumerate().take(cap).skip(i + 2) {
            if markers.msg_end_ids.contains(&tok) || markers.msg_start_ids.contains(&tok) {
                hi = j;
                break;
            }
        }
        return (hi > lo + 2).then_some((lo, hi));
    }
    None
}

fn same_chat_tokens(a: &[u32], b: &[u32], markers: &TurnMarkers) -> bool {
    let (Some((la, ha)), Some((lb, hb))) = (
        first_user_msg_span(a, markers),
        first_user_msg_span(b, markers),
    ) else {
        return false;
    };
    ha - la == hb - lb && a[la..ha] == b[lb..hb]
}

// ---- Abstract KV & extra-state access traits --------------------------------------------------

/// Abstract canonical per-token KV source/sink decoupled from live VRAM/host layout.
///
/// Methods take `&self` and require `Sync` so `restore()` can scatter disjoint `[lo, hi)`
/// ranges concurrently across `restore_threads` worker threads without locking.
pub trait CkptKvAccess: Sync {
    /// Reads one token's `(K, V)` bytes for `layer` at position `pos`.
    fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]);
    /// Writes one token's `(K, V)` bytes for `layer` at position `pos`.
    fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]);

    /// Optional bulk gather of `[lo, hi)` into canonical layout (`(hi - lo) * tok_record_bytes`).
    /// Returns `false` to fall back to per-token `read_kv`.
    fn gather_range(&self, _lo: usize, _hi: usize, _dst: &mut [u8]) -> bool {
        false
    }
    /// Optional bulk scatter of canonical `[lo, hi)` into engine KV buffers.
    /// Must be safe to call concurrently with disjoint ranges. Returns `false` to fall back.
    fn scatter_range(&self, _lo: usize, _hi: usize, _src: &[u8]) -> bool {
        false
    }
    /// Sticky failure latch; checked after every gather/scatter step.
    fn ok(&self) -> bool {
        true
    }
}

/// Optional fixed-size opaque engine state blob (for models with recurrent/MTP/draft state).
/// Standard dense and MoE attention models can pass `NoExtraState`.
pub trait CkptStateAccess {
    fn size(&self) -> usize;
    fn write_to(&self, dst: &mut [u8]);
    fn read_from(&mut self, src: &[u8]);
    fn ok(&self) -> bool {
        true
    }
    /// History length belonging to the saved final post-norm hidden row, or `-1` if absent.
    fn restored_final_hidden_len(&self) -> i64 {
        -1
    }
}

/// Zero-sized state accessor for pure attention models with no extra recurrent state.
#[derive(Debug, Default, Clone, Copy)]
pub struct NoExtraState;

impl CkptStateAccess for NoExtraState {
    fn size(&self) -> usize {
        0
    }
    fn write_to(&self, _dst: &mut [u8]) {}
    fn read_from(&mut self, _src: &[u8]) {}
}

// ---- Cross-OS positional file I/O -------------------------------------------------------------

fn write_all_at(file: &File, offset: u64, data: &[u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < data.len() {
            let written = file.write_at(&data[done..], offset + done as u64)?;
            if written == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "short positional write",
                ));
            }
            done += written;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < data.len() {
            let written = file.seek_write(&data[done..], offset + done as u64)?;
            if written == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::WriteZero,
                    "short positional write",
                ));
            }
            done += written;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.write_all(data)
    }
}

fn read_exact_at(file: &File, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        use std::os::unix::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.read_at(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short positional read",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(windows)]
    {
        use std::os::windows::fs::FileExt;
        let mut done = 0usize;
        while done < dst.len() {
            let n = file.seek_read(&mut dst[done..], offset + done as u64)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "short positional read",
                ));
            }
            done += n;
        }
        Ok(())
    }
    #[cfg(not(any(unix, windows)))]
    {
        use std::io::{Read, Seek, SeekFrom};
        let mut f = file.try_clone()?;
        f.seek(SeekFrom::Start(offset))?;
        f.read_exact(dst)
    }
}

fn pwrite_all_file(path: &Path, offset: u64, data: &[u8]) -> std::io::Result<()> {
    let file = OpenOptions::new().write(true).create(true).open(path)?;
    write_all_at(&file, offset, data)?;
    file.sync_all()
}

fn pread_range_file(path: &Path, offset: u64, dst: &mut [u8]) -> std::io::Result<()> {
    let file = File::open(path)?;
    read_exact_at(&file, offset, dst)
}

#[cfg(all(target_os = "linux", target_env = "gnu"))]
fn try_copy_file_range(src: &File, dst: &File, mut src_off: i64, mut dst_off: i64, len: usize) -> Option<usize> {
    use std::os::unix::io::AsRawFd;
    extern "C" {
        fn copy_file_range(
            fd_in: i32,
            off_in: *mut i64,
            fd_out: i32,
            off_out: *mut i64,
            len: usize,
            flags: u32,
        ) -> isize;
    }
    let n = unsafe {
        copy_file_range(
            src.as_raw_fd(),
            &mut src_off,
            dst.as_raw_fd(),
            &mut dst_off,
            len,
            0,
        )
    };
    if n > 0 { Some(n as usize) } else { None }
}

fn clone_file_prefix(src_path: &Path, dst_path: &Path, bytes: u64, chunk_bytes: usize) -> std::io::Result<()> {
    let src = File::open(src_path)?;
    let dst = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(dst_path)?;
    let step = chunk_bytes.max(64 * 1024);
    let mut done = 0u64;
    let mut scratch = Vec::new();
    while done < bytes {
        let want = (bytes - done).min(step as u64) as usize;
        #[cfg(all(target_os = "linux", target_env = "gnu"))]
        if let Some(copied) = try_copy_file_range(&src, &dst, done as i64, done as i64, want) {
            done += copied as u64;
            continue;
        }
        scratch.resize(want, 0);
        read_exact_at(&src, done, &mut scratch)?;
        write_all_at(&dst, done, &scratch)?;
        done += want as u64;
    }
    dst.sync_all()
}

fn encode_token_ids(ids: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(ids.len() * CKPT_TOK_BYTES);
    for &id in ids {
        out.extend_from_slice(&id.to_le_bytes());
    }
    out
}

fn decode_token_ids(bytes: &[u8]) -> Vec<u32> {
    let count = bytes.len() / CKPT_TOK_BYTES;
    let mut ids = Vec::with_capacity(count);
    for chunk in bytes[..count * CKPT_TOK_BYTES].chunks_exact(4) {
        ids.push(u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
    }
    ids
}

fn read_images_bin(path: &Path) -> Vec<CkptImgSpan> {
    let Ok(raw) = fs::read(path) else {
        return Vec::new();
    };
    let mut out = Vec::with_capacity(raw.len() / 16);
    for chunk in raw.chunks_exact(16) {
        out.push(CkptImgSpan {
            cell: i32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]),
            n_tok: i32::from_le_bytes([chunk[4], chunk[5], chunk[6], chunk[7]]),
            hash: u64::from_le_bytes([
                chunk[8], chunk[9], chunk[10], chunk[11], chunk[12], chunk[13], chunk[14],
                chunk[15],
            ]),
        });
    }
    out
}

fn write_images_bin(path: &Path, imgs: &[CkptImgSpan]) -> std::io::Result<()> {
    if imgs.is_empty() {
        let _ = fs::remove_file(path);
        return Ok(());
    }
    let mut buf = Vec::with_capacity(imgs.len() * 16);
    for sp in imgs {
        buf.extend_from_slice(&sp.cell.to_le_bytes());
        buf.extend_from_slice(&sp.n_tok.to_le_bytes());
        buf.extend_from_slice(&sp.hash.to_le_bytes());
    }
    let file = OpenOptions::new()
        .write(true)
        .create(true)
        .truncate(true)
        .open(path)?;
    write_all_at(&file, 0, &buf)?;
    file.set_len(buf.len() as u64)?;
    file.sync_all()
}

fn sync_dir_if_supported(dir: &Path) {
    #[cfg(unix)]
    {
        if let Ok(d) = File::open(dir) {
            let _ = d.sync_all();
        }
    }
    #[cfg(not(unix))]
    {
        let _ = dir;
    }
}

fn crc_prefix_on_disk(
    slot_dir: &Path,
    geometry: &KvGeometry,
    prefix_len: usize,
) -> Option<(u32, u32)> {
    if prefix_len == 0 {
        return Some((0, 0));
    }
    let rec_bytes = geometry.tok_record_bytes()?;
    let need_kv = (prefix_len as u64).checked_mul(rec_bytes as u64)?;
    let need_tok = (prefix_len as u64).checked_mul(CKPT_TOK_BYTES as u64)?;

    let kv_path = slot_dir.join("kv_stream.bin");
    let tok_path = slot_dir.join("tokens.bin");
    if fs::metadata(&kv_path).ok()?.len() < need_kv
        || fs::metadata(&tok_path).ok()?.len() < need_tok
    {
        return None;
    }

    let kv_file = File::open(&kv_path).ok()?;
    let chunk_tokens = geometry.chunk_tokens();
    let mut kv_crc = 0u32;
    let mut buf = Vec::new();
    let mut base = 0usize;
    while base < prefix_len {
        let hi = (base + chunk_tokens).min(prefix_len);
        let want = (hi - base) * rec_bytes;
        buf.resize(want, 0);
        let off = (base as u64) * (rec_bytes as u64);
        read_exact_at(&kv_file, off, &mut buf).ok()?;
        kv_crc = crc32c(&buf, kv_crc);
        base = hi;
    }

    let tok_file = File::open(&tok_path).ok()?;
    buf.resize(need_tok as usize, 0);
    read_exact_at(&tok_file, 0, &mut buf).ok()?;
    let tok_crc = crc32c(&buf, 0);
    Some((kv_crc, tok_crc))
}

// ---- Manager configuration, slot index & public outcomes --------------------------------------

/// Runtime configuration for `DiskCkptManager`.
#[derive(Debug, Clone)]
pub struct DiskCkptConfig {
    pub dir: PathBuf,
    pub max_slots: usize,
    pub min_tokens: usize,
    pub restore_threads: usize,
    pub verify_restore: bool,
}

impl Default for DiskCkptConfig {
    fn default() -> Self {
        Self {
            dir: default_ckpt_dir(),
            max_slots: DEFAULT_MAX_SLOTS,
            min_tokens: DEFAULT_MIN_TOKENS,
            restore_threads: DEFAULT_RESTORE_THREADS,
            verify_restore: DEFAULT_VERIFY_RESTORE,
        }
    }
}

/// Snapshot metadata for one checkpoint slot under `--ckpt-dir`.
#[derive(Debug, Clone)]
pub struct DiskCkptSlot {
    pub id: u64,
    pub path: PathBuf,
    pub header: BitlockKvCkptHeader,
    pub committed_ids: Vec<u32>,
    pub committed_imgs: Vec<CkptImgSpan>,
    pub last_used: u64,
    pub header_ok: bool,
}

/// Outcome returned by `DiskCkptManager::restore`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RestoreOutcome {
    pub reused_tokens: usize,
    pub next_tok: Option<u32>,
    /// Elapsed restore wall-clock time in integer microseconds.
    pub elapsed_us: u64,
    pub verified: bool,
}

struct SlotIndex {
    slots: Vec<DiskCkptSlot>,
    clock: u64,
    next_id: u64,
}

struct SaveJob {
    slot: u64,
    prev_len: usize,
    ids_delta: Vec<u32>,
    imgs: Vec<CkptImgSpan>,
    kv_delta: Vec<u8>,
    state_blob: Vec<u8>,
    header: BitlockKvCkptHeader,
}

struct WorkerState {
    queue: VecDeque<SaveJob>,
    stop: bool,
}

struct WorkerInner {
    state: Mutex<WorkerState>,
    cv: Condvar,
    idle: AtomicBool,
}

/// LRU-bounded, crash-safe disk KV checkpoint manager with incremental delta saves,
/// async background persistence, multi-threaded bulk restore, and CoW prefix forking.
pub struct DiskCkptManager {
    cfg: DiskCkptConfig,
    geometry: KvGeometry,
    model_hash: u32,
    rope_hash: u32,
    rope: RopeFingerprintInput,
    markers: TurnMarkers,
    index: Arc<Mutex<SlotIndex>>,
    last_restore_error: Mutex<String>,
    worker_inner: Arc<WorkerInner>,
    worker_handle: Mutex<Option<JoinHandle<()>>>,
}

impl DiskCkptManager {
    pub fn new(
        cfg: DiskCkptConfig,
        model_dir: &Path,
        geometry: KvGeometry,
        rope: RopeFingerprintInput,
        markers: TurnMarkers,
    ) -> Self {
        let model_hash = BitlockKvCkptHeader::fingerprint_model(model_dir);
        let rope_hash = BitlockKvCkptHeader::fingerprint_rope(&rope);
        if cfg.max_slots > 0 {
            let _ = fs::create_dir_all(&cfg.dir);
        }
        Self {
            cfg,
            geometry,
            model_hash,
            rope_hash,
            rope,
            markers,
            index: Arc::new(Mutex::new(SlotIndex {
                slots: Vec::new(),
                clock: 0,
                next_id: 0,
            })),
            last_restore_error: Mutex::new(String::new()),
            worker_inner: Arc::new(WorkerInner {
                state: Mutex::new(WorkerState {
                    queue: VecDeque::new(),
                    stop: false,
                }),
                cv: Condvar::new(),
                idle: AtomicBool::new(true),
            }),
            worker_handle: Mutex::new(None),
        }
    }

    pub fn enabled(&self) -> bool {
        self.cfg.max_slots > 0 && self.geometry.tok_record_bytes().unwrap_or(0) > 0
    }

    pub fn config(&self) -> &DiskCkptConfig {
        &self.cfg
    }

    pub fn geometry(&self) -> &KvGeometry {
        &self.geometry
    }

    pub fn model_hash(&self) -> u32 {
        self.model_hash
    }

    pub fn rope_hash(&self) -> u32 {
        self.rope_hash
    }

    pub fn last_restore_error(&self) -> String {
        self.last_restore_error
            .lock()
            .map(|s| s.clone())
            .unwrap_or_default()
    }

    fn set_restore_error(&self, msg: impl Into<String>) {
        if let Ok(mut guard) = self.last_restore_error.lock() {
            *guard = msg.into();
        }
    }

    fn slot_path(&self, id: u64) -> PathBuf {
        self.cfg.dir.join(format!("slot_{id}"))
    }

    fn alloc_slot_dir(&self, id: u64) -> std::io::Result<PathBuf> {
        let path = self.slot_path(id);
        fs::create_dir_all(&path)?;
        Ok(path)
    }

    fn make_header_base(
        &self,
        committed_len: usize,
        next_tok: Option<u32>,
        flags: u32,
        last_target_prob_bits: u32,
        last_target_margin_bits: u32,
    ) -> BitlockKvCkptHeader {
        let rec_bytes = self.geometry.tok_record_bytes().unwrap_or(0) as u64;
        BitlockKvCkptHeader {
            valid: true,
            model_hash: self.model_hash,
            rope_hash: self.rope_hash,
            rope_type: self.rope.rope_type,
            rope_auto_yarn: i32::from(self.rope.auto_yarn),
            rope_freq_base_bits: self.rope.freq_base_bits,
            rope_factor_bits: self.rope.factor_bits,
            rope_orig_ctx_bits: self.rope.orig_ctx_bits,
            rope_ext_factor_bits: self.rope.ext_factor_bits,
            kv_dtype: self.geometry.kv_dtype as u32,
            num_layers: self.geometry.num_layers,
            num_kv_heads: self.geometry.num_kv_heads,
            head_dim: self.geometry.head_dim,
            k_scale_bytes_per_tok_layer: self.geometry.k_scale_bytes_per_tok_layer,
            v_scale_bytes_per_tok_layer: self.geometry.v_scale_bytes_per_tok_layer,
            tok_record_bytes: rec_bytes,
            committed_len: committed_len as u64,
            next_tok: next_tok.map_or(-1, |t| t as i32),
            flags,
            last_target_prob_bits,
            last_target_margin_bits,
            state_size: 0,
            kv_bytes: (committed_len as u64).saturating_mul(rec_bytes),
            tok_crc32c: 0,
            kv_crc32c: 0,
            state_crc32c: 0,
            header_crc32c: 0,
        }
    }

    fn read_state_header(&self, slot: u64) -> Option<BitlockKvCkptHeader> {
        let mut buf = [0u8; CKPT_HEADER_SER_SIZE];
        pread_range_file(&self.slot_path(slot).join("state.bin"), 0, &mut buf).ok()?;
        BitlockKvCkptHeader::deserialize(&buf)
    }

    fn atomic_write_state(
        slot_dir: &Path,
        state_blob: &[u8],
        header: &BitlockKvCkptHeader,
    ) -> std::io::Result<BitlockKvCkptHeader> {
        let mut finalized = header.clone();
        finalized.state_size = state_blob.len() as u64;
        finalized.state_crc32c = crc32c(state_blob, 0);
        let hdr_bytes = finalized.serialize();
        let tmp_path = slot_dir.join("state.bin.tmp");
        let final_path = slot_dir.join("state.bin");
        {
            let mut file = OpenOptions::new()
                .write(true)
                .create(true)
                .truncate(true)
                .open(&tmp_path)?;
            file.write_all(&hdr_bytes)?;
            if !state_blob.is_empty() {
                file.write_all(state_blob)?;
            }
            file.sync_all()?;
        }
        fs::rename(&tmp_path, &final_path)?;
        sync_dir_if_supported(slot_dir);
        Ok(finalized)
    }

    // ---- Gather / scatter helpers -------------------------------------------------------------

    /// Gathers tokens `[lo..hi)` from `kv` into a contiguous canonical buffer.
    pub fn gather_records(
        geometry: &KvGeometry,
        kv: &dyn CkptKvAccess,
        lo: usize,
        hi: usize,
        out: &mut Vec<u8>,
    ) -> bool {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return false;
        };
        let Some(kv_each) = geometry.k_or_v_bytes_per_tok_layer() else {
            return false;
        };
        let Some(layer_stride) = geometry.layer_record_bytes() else {
            return false;
        };
        let n = hi.saturating_sub(lo);
        out.resize(n * rec_bytes, 0);
        if n == 0 {
            return true;
        }
        if kv.gather_range(lo, hi, out) {
            if !kv.ok() {
                out.fill(0);
                return false;
            }
            return true;
        }
        let mut pos_idx = 0usize;
        for pos in lo..hi {
            let tok_base = pos_idx * rec_bytes;
            for layer in 0..geometry.num_layers as usize {
                let base = tok_base + layer * layer_stride;
                let (k_slice, rest) = out[base..base + layer_stride].split_at_mut(kv_each);
                let v_slice = &mut rest[..kv_each];
                kv.read_kv(layer, pos, k_slice, v_slice);
            }
            pos_idx += 1;
        }
        if !kv.ok() {
            out.fill(0);
            return false;
        }
        true
    }

    /// Scatters canonical buffer `[lo..hi)` into `kv`, fanning out across `threads` workers.
    pub fn scatter_records(
        geometry: &KvGeometry,
        kv: &dyn CkptKvAccess,
        lo: usize,
        hi: usize,
        src: &[u8],
        threads: usize,
    ) -> bool {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return false;
        };
        let Some(kv_each) = geometry.k_or_v_bytes_per_tok_layer() else {
            return false;
        };
        let Some(layer_stride) = geometry.layer_record_bytes() else {
            return false;
        };
        let n = hi.saturating_sub(lo);
        if n == 0 {
            return true;
        }
        if src.len() < n * rec_bytes {
            return false;
        }
        let worker_count = threads.max(1).min(n);
        let slice_tokens = n.div_ceil(worker_count);

        let scatter_slice = |a: usize, b: usize| {
            let buf = &src[a * rec_bytes..b * rec_bytes];
            if kv.scatter_range(lo + a, lo + b, buf) {
                return;
            }
            for offset in 0..(b - a) {
                let tok_base = offset * rec_bytes;
                let pos = lo + a + offset;
                for layer in 0..geometry.num_layers as usize {
                    let base = tok_base + layer * layer_stride;
                    let k_slice = &buf[base..base + kv_each];
                    let v_slice = &buf[base + kv_each..base + 2 * kv_each];
                    kv.write_kv(layer, pos, k_slice, v_slice);
                }
            }
        };

        if worker_count == 1 {
            scatter_slice(0, n);
        } else {
            thread::scope(|scope| {
                let mut a = 0usize;
                while a < n {
                    let b = (a + slice_tokens).min(n);
                    scope.spawn(move || scatter_slice(a, b));
                    a = b;
                }
            });
        }
        kv.ok()
    }

    fn gather_write_chunks(&self, kv: &dyn CkptKvAccess, path: &Path, lo: usize, hi: usize, crc: &mut u32) -> bool {
        let Some(rec_bytes) = self.geometry.tok_record_bytes() else {
            return false;
        };
        let chunk_tokens = self.geometry.chunk_tokens();
        let Ok(file) = OpenOptions::new().write(true).create(true).open(path) else {
            return false;
        };
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            if !Self::gather_records(&self.geometry, kv, base, chunk_hi, &mut buf) {
                return false;
            }
            let off = (base as u64) * (rec_bytes as u64);
            if write_all_at(&file, off, &buf).is_err() {
                return false;
            }
            *crc = crc32c(&buf, *crc);
            base = chunk_hi;
        }
        file.sync_all().is_ok()
    }

    fn pread_scatter_chunks(
        &self,
        kv: &dyn CkptKvAccess,
        path: &Path,
        lo: usize,
        hi: usize,
        crc: &mut u32,
        threads: usize,
    ) -> bool {
        let Some(rec_bytes) = self.geometry.tok_record_bytes() else {
            return false;
        };
        let Ok(file) = File::open(path) else {
            return false;
        };
        let chunk_tokens = self.geometry.chunk_tokens();
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            let want = (chunk_hi - base) * rec_bytes;
            buf.resize(want, 0);
            let off = (base as u64) * (rec_bytes as u64);
            if read_exact_at(&file, off, &mut buf).is_err() {
                return false;
            }
            *crc = crc32c(&buf, *crc);
            if !Self::scatter_records(&self.geometry, kv, base, chunk_hi, &buf, threads) {
                return false;
            }
            base = chunk_hi;
        }
        true
    }

    fn verify_gathered_crc(&self, kv: &dyn CkptKvAccess, lo: usize, hi: usize, expect_crc: u32) -> bool {
        let chunk_tokens = self.geometry.chunk_tokens();
        let mut got = 0u32;
        let mut buf = Vec::new();
        let mut base = lo;
        while base < hi {
            let chunk_hi = (base + chunk_tokens).min(hi);
            if !Self::gather_records(&self.geometry, kv, base, chunk_hi, &mut buf) {
                return false;
            }
            got = crc32c(&buf, got);
            base = chunk_hi;
        }
        got == expect_crc
    }

    // ---- Slot index operations ----------------------------------------------------------------

    /// Scans `<ckpt-dir>/slot_*/` into RAM, ignoring incompatible or corrupt slots without deleting them.
    /// Deduplicates multiple slots belonging to the same conversation (keeping the longest/newest).
    pub fn scan(&self) {
        if let Ok(mut idx) = self.index.lock() {
            idx.slots.clear();
        }
        if !self.enabled() {
            return;
        }
        let Ok(entries) = fs::read_dir(&self.cfg.dir) else {
            return;
        };
        let mut dirs: Vec<(u64, PathBuf)> = Vec::new();
        for entry in entries.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let Some(name) = path.file_name().and_then(|n| n.to_str()) else {
                continue;
            };
            let Some(id_str) = name.strip_prefix("slot_") else {
                continue;
            };
            if let Ok(id) = id_str.parse::<u64>() {
                dirs.push((id, path));
            }
        }
        dirs.sort_by_key(|(id, _)| *id);

        let mut max_seen: Option<u64> = None;
        let mut found = Vec::new();
        for (dir_id, dir_path) in dirs {
            max_seen = Some(max_seen.map_or(dir_id, |prev| prev.max(dir_id)));
            let mut hdr_buf = [0u8; CKPT_HEADER_SER_SIZE];
            if pread_range_file(&dir_path.join("state.bin"), 0, &mut hdr_buf).is_err() {
                continue;
            }
            let Some(header) = BitlockKvCkptHeader::deserialize(&hdr_buf) else {
                continue;
            };
            if !header.matches_compatible(self.model_hash, self.rope_hash, &self.geometry) {
                continue;
            }
            let committed_ids = fs::read(dir_path.join("tokens.bin"))
                .map(|raw| decode_token_ids(&raw))
                .unwrap_or_default();
            let committed_imgs = read_images_bin(&dir_path.join("images.bin"));
            found.push(DiskCkptSlot {
                id: dir_id,
                path: dir_path,
                header,
                committed_ids,
                committed_imgs,
                last_used: 0,
                header_ok: true,
            });
        }

        // Enforce strictly one committed slot per conversation when turn markers identify it.
        let mut i = 0usize;
        while i < found.len() {
            if found[i].header.is_uncommitted_fork() {
                i += 1;
                continue;
            }
            let mut j = i + 1;
            while j < found.len() {
                if !found[j].header.is_uncommitted_fork()
                    && same_chat_tokens(&found[i].committed_ids, &found[j].committed_ids, &self.markers)
                {
                    let j_better = found[j].committed_ids.len() > found[i].committed_ids.len()
                        || (found[j].committed_ids.len() == found[i].committed_ids.len()
                            && found[j].id > found[i].id);
                    if j_better {
                        let _ = fs::remove_dir_all(&found[i].path);
                        found[i] = found.remove(j);
                    } else {
                        let _ = fs::remove_dir_all(&found[j].path);
                        found.remove(j);
                    }
                } else {
                    j += 1;
                }
            }
            i += 1;
        }

        if let Ok(mut idx) = self.index.lock() {
            idx.slots = found;
            idx.next_id = max_seen.map_or(0, |m| m + 1);
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
    }

    /// Finds the committed slot with the longest exact token prefix `M <= req_ids.len()`.
    /// Returns `Some((slot_id, matched_len))`. Skips slots longer than `req_ids` and
    /// uncommitted `fork_from()` placeholders.
    pub fn find_best_prefix(&self, req_ids: &[u32], req_imgs: &[CkptImgSpan]) -> Option<(u64, usize)> {
        let req_len = req_ids.len();
        let idx = self.index.lock().ok()?;
        let mut best: Option<(u64, usize)> = None;
        for slot in &idx.slots {
            if !slot.header_ok || slot.header.is_uncommitted_fork() {
                continue;
            }
            let m = slot.committed_ids.len();
            if m == 0 || m > req_len {
                continue;
            }
            if !ckpt_img_prefix_matches(&slot.committed_imgs, req_imgs, m) {
                continue;
            }
            if slot.committed_ids[..m] == req_ids[..m]
                && best.is_none_or(|(_, best_len)| m > best_len)
            {
                best = Some((slot.id, m));
            }
        }
        best
    }

    pub fn committed_ids_of(&self, slot: u64) -> Option<Vec<u32>> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot) {
                return Some(s.committed_ids.clone());
            }
        }
        let raw = fs::read(self.slot_path(slot).join("tokens.bin")).ok()?;
        Some(decode_token_ids(&raw))
    }

    pub fn committed_imgs_of(&self, slot: u64) -> Vec<CkptImgSpan> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot) {
                return s.committed_imgs.clone();
            }
        }
        read_images_bin(&self.slot_path(slot).join("images.bin"))
    }

    pub fn committed_header(&self, slot: u64) -> Option<BitlockKvCkptHeader> {
        if let Ok(idx) = self.index.lock() {
            if let Some(s) = idx.slots.iter().find(|s| s.id == slot && s.header_ok) {
                return Some(s.header.clone());
            }
        }
        self.read_state_header(slot)
    }

    pub fn slot_count(&self) -> usize {
        self.index.lock().map_or(0, |idx| idx.slots.len())
    }

    pub fn slots_snapshot(&self) -> Vec<DiskCkptSlot> {
        self.index
            .lock()
            .map(|idx| idx.slots.clone())
            .unwrap_or_default()
    }

    fn evict_locked(idx: &mut SlotIndex, max_slots: usize) {
        if max_slots == 0 {
            return;
        }
        while idx.slots.len() > max_slots {
            let mut victim = 0usize;
            let mut oldest = idx.slots[0].last_used;
            for (i, slot) in idx.slots.iter().enumerate().skip(1) {
                if slot.last_used < oldest {
                    oldest = slot.last_used;
                    victim = i;
                }
            }
            let removed = idx.slots.remove(victim);
            let _ = fs::remove_dir_all(&removed.path);
        }
    }

    pub fn evict_to_max_slots(&self) {
        if let Ok(mut idx) = self.index.lock() {
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
    }

    // ---- Restore ------------------------------------------------------------------------------

    /// Restores `slot` into `kv` and `state` using multi-threaded chunked reads.
    /// Verifies header CRC, model/RoPE/geometry compatibility, `state.bin` CRC, `tokens.bin` CRC,
    /// `kv_stream.bin` CRC, and (when `verify_restore` is enabled) re-gathered device KV CRC.
    pub fn restore(
        &self,
        slot: u64,
        kv: &dyn CkptKvAccess,
        state: &mut dyn CkptStateAccess,
    ) -> Result<RestoreOutcome, String> {
        let start = Instant::now();
        let Some(header) = self.read_state_header(slot) else {
            let msg = "no valid state.bin header".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        };
        if !header.matches_compatible(self.model_hash, self.rope_hash, &self.geometry) {
            let msg = "model/rope/geometry fingerprint mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if header.is_uncommitted_fork() {
            let msg = "slot is an uncommitted fork placeholder".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if header.state_size != state.size() as u64 {
            let msg = "state blob size does not match engine".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let slot_dir = self.slot_path(slot);
        let state_size = header.state_size as usize;
        let mut state_blob = vec![0u8; state_size];
        if state_size > 0 {
            pread_range_file(
                &slot_dir.join("state.bin"),
                CKPT_HEADER_SER_SIZE as u64,
                &mut state_blob,
            )
            .map_err(|_| {
                let msg = "state.bin short read".to_string();
                self.set_restore_error(msg.clone());
                msg
            })?;
        }
        if crc32c(&state_blob, 0) != header.state_crc32c {
            let msg = "state.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        state.read_from(&state_blob);
        if !state.ok() {
            let msg = "state blob upload failed".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let len = header.committed_len as usize;
        let tok_bytes = len.checked_mul(CKPT_TOK_BYTES).ok_or_else(|| {
            let msg = "token count overflow".to_string();
            self.set_restore_error(msg.clone());
            msg
        })?;
        let mut tok_buf = vec![0u8; tok_bytes];
        if tok_bytes > 0 {
            pread_range_file(&slot_dir.join("tokens.bin"), 0, &mut tok_buf).map_err(|_| {
                let msg = "tokens.bin short read".to_string();
                self.set_restore_error(msg.clone());
                msg
            })?;
        }
        if crc32c(&tok_buf, 0) != header.tok_crc32c {
            let msg = "tokens.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let threads = self.cfg.restore_threads.max(1);
        let mut file_kv_crc = 0u32;
        if !self.pread_scatter_chunks(
            kv,
            &slot_dir.join("kv_stream.bin"),
            0,
            len,
            &mut file_kv_crc,
            threads,
        ) {
            let msg = if kv.ok() {
                "kv_stream.bin read failed"
            } else {
                "scatter copy failed"
            }
            .to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }
        if file_kv_crc != header.kv_crc32c {
            let msg = "kv_stream.bin CRC mismatch".to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        let verified = self.cfg.verify_restore && len > 0;
        if verified && !self.verify_gathered_crc(kv, 0, len, header.kv_crc32c) {
            let msg = if kv.ok() {
                "restored KV stream does not match committed CRC"
            } else {
                "verification gather copy failed"
            }
            .to_string();
            self.set_restore_error(msg.clone());
            return Err(msg);
        }

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            if let Some(s) = idx.slots.iter_mut().find(|s| s.id == slot) {
                s.last_used = clock;
            }
        }
        self.set_restore_error("");
        Ok(RestoreOutcome {
            reused_tokens: len,
            next_tok: (header.next_tok >= 0).then_some(header.next_tok as u32),
            elapsed_us: start.elapsed().as_micros().min(u64::MAX as u128) as u64,
            verified,
        })
    }

    // ---- Synchronous save & delta append ------------------------------------------------------

    /// Performs a full save of `[0..ids.len())` into a new slot directory.
    /// Returns `None` if disabled, below `min_tokens`, or on I/O failure.
    pub fn save_full(
        &self,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids: &[u32],
        next_tok: Option<u32>,
        imgs: &[CkptImgSpan],
    ) -> Option<u64> {
        if !self.enabled() || ids.len() < self.cfg.min_tokens || ids.is_empty() {
            return None;
        }
        let id = {
            let mut idx = self.index.lock().ok()?;
            let id = idx.next_id;
            idx.next_id += 1;
            id
        };
        let slot_dir = self.alloc_slot_dir(id).ok()?;

        let tok_bytes = encode_token_ids(ids);
        pwrite_all_file(&slot_dir.join("tokens.bin"), 0, &tok_bytes).ok()?;
        let tok_crc = crc32c(&tok_bytes, 0);

        let mut kv_crc = 0u32;
        if !self.gather_write_chunks(kv, &slot_dir.join("kv_stream.bin"), 0, ids.len(), &mut kv_crc) {
            let _ = fs::remove_dir_all(&slot_dir);
            return None;
        }

        write_images_bin(&slot_dir.join("images.bin"), imgs).ok()?;

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            let _ = fs::remove_dir_all(&slot_dir);
            return None;
        }

        let mut header = self.make_header_base(ids.len(), next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.tok_crc32c = tok_crc;
        header.kv_crc32c = kv_crc;
        let finalized = Self::atomic_write_state(&slot_dir, &state_blob, &header).ok()?;

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            idx.slots.push(DiskCkptSlot {
                id,
                path: slot_dir,
                header: finalized,
                committed_ids: ids.to_vec(),
                committed_imgs: imgs.to_vec(),
                last_used: clock,
                header_ok: true,
            });
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
        Some(id)
    }

    /// Incrementally appends `[prev_len..new_len)` into `slot` and atomically commits `state.bin`.
    pub fn save_delta(
        &self,
        slot: u64,
        prev_len: usize,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids_new: &[u32],
        next_tok: Option<u32>,
    ) -> bool {
        if !self.enabled() || ids_new.is_empty() {
            return false;
        }
        let new_len = prev_len + ids_new.len();
        let base_hdr = {
            let in_idx = self.index.lock().ok().and_then(|idx| {
                idx.slots
                    .iter()
                    .find(|s| s.id == slot && s.header_ok && s.header.committed_len == prev_len as u64)
                    .map(|s| s.header.clone())
            });
            in_idx.or_else(|| {
                self.read_state_header(slot)
                    .filter(|h| h.committed_len == prev_len as u64)
            })
        };
        let Some(base) = base_hdr else {
            return false;
        };

        let slot_dir = self.slot_path(slot);
        let mut kv_crc = base.kv_crc32c;
        if !self.gather_write_chunks(kv, &slot_dir.join("kv_stream.bin"), prev_len, new_len, &mut kv_crc) {
            return false;
        }

        let tok_bytes = encode_token_ids(ids_new);
        if pwrite_all_file(
            &slot_dir.join("tokens.bin"),
            (prev_len * CKPT_TOK_BYTES) as u64,
            &tok_bytes,
        )
        .is_err()
        {
            return false;
        }
        let tok_crc = crc32c(&tok_bytes, base.tok_crc32c);

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            return false;
        }

        let mut header = self.make_header_base(new_len, next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.tok_crc32c = tok_crc;
        header.kv_crc32c = kv_crc;
        let Ok(finalized) = Self::atomic_write_state(&slot_dir, &state_blob, &header) else {
            return false;
        };

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            if let Some(s) = idx.slots.iter_mut().find(|s| s.id == slot) {
                s.committed_ids.resize(prev_len, 0);
                s.committed_ids.extend_from_slice(ids_new);
                s.header = finalized;
                s.header_ok = true;
                s.last_used = clock;
            }
        }
        true
    }

    /// Clones prefix `[0..prefix_len)` from `src_slot` into a new slot using `copy_file_range`
    /// on Linux (portable buffered copy fallback elsewhere).
    /// Commits a placeholder `state.bin` flagged `CKPT_FLAG_UNCOMMITTED_FORK` so a subsequent
    /// `save_delta(new_slot, prefix_len, ...)` extends and commits it atomically.
    pub fn fork_from(&self, src_slot: u64, prefix_len: usize) -> Option<u64> {
        if !self.enabled() || prefix_len == 0 {
            return None;
        }
        let src_ids = self.committed_ids_of(src_slot)?;
        if src_ids.len() < prefix_len {
            return None;
        }
        let rec_bytes = self.geometry.tok_record_bytes()?;
        let chunk_bytes = self.geometry.chunk_tokens() * rec_bytes;

        let id = {
            let mut idx = self.index.lock().ok()?;
            let id = idx.next_id;
            idx.next_id += 1;
            id
        };
        let src_dir = self.slot_path(src_slot);
        let dst_dir = self.alloc_slot_dir(id).ok()?;

        let kv_bytes = (prefix_len as u64).checked_mul(rec_bytes as u64)?;
        let tok_bytes = (prefix_len as u64).checked_mul(CKPT_TOK_BYTES as u64)?;
        if clone_file_prefix(
            &src_dir.join("kv_stream.bin"),
            &dst_dir.join("kv_stream.bin"),
            kv_bytes,
            chunk_bytes,
        )
        .is_err()
        {
            let _ = fs::remove_dir_all(&dst_dir);
            return None;
        }
        if clone_file_prefix(
            &src_dir.join("tokens.bin"),
            &dst_dir.join("tokens.bin"),
            tok_bytes,
            self.geometry.chunk_tokens() * CKPT_TOK_BYTES,
        )
        .is_err()
        {
            let _ = fs::remove_dir_all(&dst_dir);
            return None;
        }

        let (kv_crc, tok_crc) = crc_prefix_on_disk(&dst_dir, &self.geometry, prefix_len)?;
        let mut header = self.make_header_base(
            prefix_len,
            None,
            CKPT_FLAG_UNCOMMITTED_FORK,
            0x3F80_0000,
            0x4120_0000,
        );
        header.kv_crc32c = kv_crc;
        header.tok_crc32c = tok_crc;
        let finalized = Self::atomic_write_state(&dst_dir, &[], &header).ok()?;

        if let Ok(mut idx) = self.index.lock() {
            idx.clock += 1;
            let clock = idx.clock;
            idx.slots.push(DiskCkptSlot {
                id,
                path: dst_dir,
                header: finalized,
                committed_ids: src_ids[..prefix_len].to_vec(),
                committed_imgs: Vec::new(),
                last_used: clock,
                header_ok: true,
            });
            Self::evict_locked(&mut idx, self.cfg.max_slots);
        }
        Some(id)
    }

    // ---- In-place async persistence -----------------------------------------------------------

    /// Snapshots only the changed tail `[common..ids.len())` synchronously on the caller thread
    /// and commits it durably off-thread, **always overwriting the active conversation's slot
    /// in place** (never creating duplicate slots for the same chat).
    ///
    /// Returns the slot ID owning this conversation (or `cur_slot` if skipped / below `min_tokens`).
    pub fn schedule_persist(
        &self,
        cur_slot: Option<u64>,
        kv: &dyn CkptKvAccess,
        state: &dyn CkptStateAccess,
        ids: &[u32],
        next_tok: Option<u32>,
        imgs: &[CkptImgSpan],
    ) -> Option<u64> {
        if !self.enabled() || ids.is_empty() || ids.len() < self.cfg.min_tokens {
            return cur_slot;
        }
        // Drain any in-flight write before inspecting on-disk prefix CRCs or slot lengths.
        if !self.idle() {
            self.flush();
        }

        let new_len = ids.len();
        let is_chat = first_user_msg_span(ids, &self.markers).is_some();
        let mut target_slot: Option<u64> = None;

        if let Ok(mut idx) = self.index.lock() {
            if is_chat {
                let mut best_common = 0usize;
                let mut dup_ids = Vec::new();
                for s in &idx.slots {
                    if !same_chat_tokens(&s.committed_ids, ids, &self.markers) {
                        continue;
                    }
                    let common = s
                        .committed_ids
                        .iter()
                        .zip(ids.iter())
                        .take_while(|(a, b)| a == b)
                        .count();
                    let is_better = match target_slot {
                        None => true,
                        Some(_) => common > best_common || (common == best_common && Some(s.id) == cur_slot),
                    };
                    if is_better {
                        if let Some(prev) = target_slot {
                            dup_ids.push(prev);
                        }
                        target_slot = Some(s.id);
                        best_common = common;
                    } else {
                        dup_ids.push(s.id);
                    }
                }
                for dup in dup_ids {
                    if let Some(pos) = idx.slots.iter().position(|s| s.id == dup) {
                        let removed = idx.slots.remove(pos);
                        let _ = fs::remove_dir_all(&removed.path);
                    }
                }
            } else if let Some(cs) = cur_slot {
                if idx
                    .slots
                    .iter()
                    .any(|s| s.id == cs && first_user_msg_span(&s.committed_ids, &self.markers).is_none())
                {
                    target_slot = Some(cs);
                }
            }
        }

        let (slot, prev_len, mut kv_crc, mut tok_crc) = if let Some(existing_id) = target_slot {
            let committed = self.committed_ids_of(existing_id).unwrap_or_default();
            let committed_imgs = self.committed_imgs_of(existing_id);
            let mut common = committed
                .iter()
                .zip(ids.iter())
                .take_while(|(a, b)| a == b)
                .count();
            while common > 0 && !ckpt_img_prefix_matches(&committed_imgs, imgs, common) {
                let mut next_common = 0usize;
                for sp in committed_imgs.iter().chain(imgs.iter()) {
                    if sp.cell >= 0 && (sp.cell as usize) < common {
                        next_common = next_common.max(sp.cell as usize);
                    }
                }
                if next_common == common {
                    common = 0;
                } else {
                    common = next_common;
                }
            }

            if let Some(hdr) = self.read_state_header(existing_id) {
                if common == committed.len()
                    && committed.len() <= new_len
                    && hdr.committed_len == committed.len() as u64
                {
                    (existing_id, committed.len(), hdr.kv_crc32c, hdr.tok_crc32c)
                } else if common > 0 {
                    if let Some((kc, tc)) =
                        crc_prefix_on_disk(&self.slot_path(existing_id), &self.geometry, common)
                    {
                        (existing_id, common, kc, tc)
                    } else {
                        (existing_id, 0, 0, 0)
                    }
                } else {
                    (existing_id, 0, 0, 0)
                }
            } else {
                (existing_id, 0, 0, 0)
            }
        } else {
            let id = {
                let mut idx = self.index.lock().ok()?;
                let id = idx.next_id;
                idx.next_id += 1;
                id
            };
            let path = self.alloc_slot_dir(id).ok()?;
            if let Ok(mut idx) = self.index.lock() {
                idx.clock += 1;
                let clock = idx.clock;
                idx.slots.push(DiskCkptSlot {
                    id,
                    path,
                    header: BitlockKvCkptHeader::default(),
                    committed_ids: ids.to_vec(),
                    committed_imgs: imgs.to_vec(),
                    last_used: clock,
                    header_ok: false,
                });
            }
            (id, 0, 0, 0)
        };

        let mut kv_delta = Vec::new();
        if prev_len < new_len
            && !Self::gather_records(&self.geometry, kv, prev_len, new_len, &mut kv_delta)
        {
            return cur_slot;
        }
        let ids_delta = ids[prev_len..new_len].to_vec();
        let tok_delta = encode_token_ids(&ids_delta);
        kv_crc = crc32c(&kv_delta, kv_crc);
        tok_crc = crc32c(&tok_delta, tok_crc);

        let mut state_blob = vec![0u8; state.size()];
        state.write_to(&mut state_blob);
        if !state.ok() {
            return cur_slot;
        }

        let mut header = self.make_header_base(new_len, next_tok, 0, 0x3F80_0000, 0x4120_0000);
        header.kv_crc32c = kv_crc;
        header.tok_crc32c = tok_crc;
        header.state_size = state_blob.len() as u64;

        let job = SaveJob {
            slot,
            prev_len,
            ids_delta,
            imgs: imgs.to_vec(),
            kv_delta,
            state_blob,
            header,
        };

        let has_worker = self.worker_handle.lock().ok().is_some_and(|h| h.is_some());
        if has_worker {
            if let Ok(mut ws) = self.worker_inner.state.lock() {
                if !ws.stop {
                    ws.queue.push_back(job);
                    self.worker_inner.idle.store(false, Ordering::Release);
                    self.worker_inner.cv.notify_one();
                    return Some(slot);
                }
            }
        }
        Self::execute_job(
            &self.cfg,
            &self.geometry,
            &self.index,
            job,
        );
        Some(slot)
    }

    fn execute_job(
        cfg: &DiskCkptConfig,
        geometry: &KvGeometry,
        index: &Arc<Mutex<SlotIndex>>,
        job: SaveJob,
    ) {
        let Some(rec_bytes) = geometry.tok_record_bytes() else {
            return;
        };
        let slot_dir = cfg.dir.join(format!("slot_{}", job.slot));
        if fs::create_dir_all(&slot_dir).is_err() {
            return;
        }
        let total_len = job.prev_len + job.ids_delta.len();
        let mut ok = true;

        let kv_path = slot_dir.join("kv_stream.bin");
        if let Ok(kv_file) = OpenOptions::new().write(true).create(true).open(&kv_path) {
            if !job.kv_delta.is_empty()
                && write_all_at(&kv_file, (job.prev_len * rec_bytes) as u64, &job.kv_delta).is_err()
            {
                ok = false;
            }
            if kv_file.set_len((total_len * rec_bytes) as u64).is_err() {
                ok = false;
            }
            if kv_file.sync_all().is_err() {
                ok = false;
            }
        } else {
            ok = false;
        }

        let tok_path = slot_dir.join("tokens.bin");
        if let Ok(tok_file) = OpenOptions::new().write(true).create(true).open(&tok_path) {
            if !job.ids_delta.is_empty() {
                let tok_bytes = encode_token_ids(&job.ids_delta);
                if write_all_at(
                    &tok_file,
                    (job.prev_len * CKPT_TOK_BYTES) as u64,
                    &tok_bytes,
                )
                .is_err()
                {
                    ok = false;
                }
            }
            if tok_file.set_len((total_len * CKPT_TOK_BYTES) as u64).is_err() {
                ok = false;
            }
            if tok_file.sync_all().is_err() {
                ok = false;
            }
        } else {
            ok = false;
        }

        if write_images_bin(&slot_dir.join("images.bin"), &job.imgs).is_err() {
            ok = false;
        }

        if ok {
            if let Ok(finalized) = Self::atomic_write_state(&slot_dir, &job.state_blob, &job.header) {
                if let Ok(mut idx) = index.lock() {
                    idx.clock += 1;
                    let clock = idx.clock;
                    if let Some(s) = idx.slots.iter_mut().find(|s| s.id == job.slot) {
                        s.header = finalized;
                        s.header_ok = true;
                        s.last_used = clock;
                        s.committed_imgs = job.imgs;
                        if job.prev_len == 0 {
                            s.committed_ids = job.ids_delta;
                        } else {
                            s.committed_ids.resize(job.prev_len, 0);
                            s.committed_ids.extend_from_slice(&job.ids_delta);
                        }
                    }
                    Self::evict_locked(&mut idx, cfg.max_slots);
                }
            }
        }
    }

    // ---- Background worker lifecycle ----------------------------------------------------------

    pub fn start_worker(&self) {
        if !self.enabled() {
            return;
        }
        let Ok(mut handle_guard) = self.worker_handle.lock() else {
            return;
        };
        if handle_guard.is_some() {
            return;
        }
        if let Ok(mut ws) = self.worker_inner.state.lock() {
            ws.stop = false;
        }
        let inner = Arc::clone(&self.worker_inner);
        let cfg = self.cfg.clone();
        let geometry = self.geometry;
        let index = Arc::clone(&self.index);
        let handle = thread::spawn(move || loop {
            let job = {
                let mut ws = match inner.state.lock() {
                    Ok(g) => g,
                    Err(_) => break,
                };
                while !ws.stop && ws.queue.is_empty() {
                    ws = match inner.cv.wait(ws) {
                        Ok(g) => g,
                        Err(_) => return,
                    };
                }
                if let Some(next) = ws.queue.pop_front() {
                    next
                } else {
                    break;
                }
            };
            Self::execute_job(&cfg, &geometry, &index, job);
            if let Ok(ws) = inner.state.lock() {
                if ws.queue.is_empty() {
                    inner.idle.store(true, Ordering::Release);
                    inner.cv.notify_all();
                }
            }
        });
        *handle_guard = Some(handle);
    }

    /// Blocks until all queued background writes finish durably.
    pub fn flush(&self) {
        let Ok(mut ws) = self.worker_inner.state.lock() else {
            return;
        };
        while !ws.queue.is_empty() || !self.worker_inner.idle.load(Ordering::Acquire) {
            ws = match self.worker_inner.cv.wait(ws) {
                Ok(g) => g,
                Err(_) => break,
            };
        }
    }

    /// Drains pending jobs and joins the background persistence thread cleanly.
    pub fn stop_worker(&self) {
        let handle = {
            let Ok(mut h) = self.worker_handle.lock() else {
                return;
            };
            h.take()
        };
        let Some(handle) = handle else {
            return;
        };
        if let Ok(mut ws) = self.worker_inner.state.lock() {
            ws.stop = true;
        }
        self.worker_inner.cv.notify_all();
        let _ = handle.join();
    }

    /// Lock-free check: `true` when no jobs are queued or in flight.
    pub fn idle(&self) -> bool {
        self.worker_inner.idle.load(Ordering::Acquire)
    }

    pub fn pending_jobs(&self) -> usize {
        self.worker_inner
            .state
            .lock()
            .map_or(0, |ws| ws.queue.len())
    }
}

impl Drop for DiskCkptManager {
    fn drop(&mut self) {
        self.stop_worker();
    }
}

// ---- Unit tests -------------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};

    static TEST_COUNTER: AtomicU64 = AtomicU64::new(0);

    fn temp_test_dir(tag: &str) -> PathBuf {
        let id = TEST_COUNTER.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "lsi4_kv_test_{}_{}_{}",
            tag,
            std::process::id(),
            id
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("create test dir");
        dir
    }

    struct MemKv {
        geom: KvGeometry,
        max_tokens: usize,
        // Per-layer K and V flat buffers wrapped in Mutex for thread-safe disjoint scatter tests.
        data: Vec<Mutex<Vec<u8>>>,
        corrupt_on_write: AtomicBool,
    }

    impl MemKv {
        fn new(geom: KvGeometry, max_tokens: usize) -> Self {
            let each = geom.k_or_v_bytes_per_tok_layer().unwrap();
            let mut data = Vec::with_capacity(geom.num_layers as usize * 2);
            for _ in 0..geom.num_layers as usize * 2 {
                data.push(Mutex::new(vec![0u8; max_tokens * each]));
            }
            Self {
                geom,
                max_tokens,
                data,
                corrupt_on_write: AtomicBool::new(false),
            }
        }

        fn fill_pattern(&self, lo: usize, hi: usize, seed: u8) {
            let each = self.geom.k_or_v_bytes_per_tok_layer().unwrap();
            for pos in lo..hi.min(self.max_tokens) {
                for layer in 0..self.geom.num_layers as usize {
                    let mut k = self.data[layer * 2].lock().unwrap();
                    let mut v = self.data[layer * 2 + 1].lock().unwrap();
                    for b in 0..each {
                        k[pos * each + b] = seed.wrapping_add(pos as u8).wrapping_add((layer * 13 + b) as u8);
                        v[pos * each + b] = seed.wrapping_add((pos * 7) as u8).wrapping_add((layer * 3 + b) as u8) ^ 0xA5;
                    }
                }
            }
        }
    }

    impl CkptKvAccess for MemKv {
        fn read_kv(&self, layer: usize, pos: usize, dst_k: &mut [u8], dst_v: &mut [u8]) {
            let each = dst_k.len();
            let k = self.data[layer * 2].lock().unwrap();
            let v = self.data[layer * 2 + 1].lock().unwrap();
            dst_k.copy_from_slice(&k[pos * each..(pos + 1) * each]);
            dst_v.copy_from_slice(&v[pos * each..(pos + 1) * each]);
        }

        fn write_kv(&self, layer: usize, pos: usize, src_k: &[u8], src_v: &[u8]) {
            let each = src_k.len();
            let mut k = self.data[layer * 2].lock().unwrap();
            let mut v = self.data[layer * 2 + 1].lock().unwrap();
            k[pos * each..(pos + 1) * each].copy_from_slice(src_k);
            v[pos * each..(pos + 1) * each].copy_from_slice(src_v);
            if self.corrupt_on_write.load(Ordering::Relaxed) && pos == 0 && layer == 0 {
                k[0] ^= 0xFF;
            }
        }
    }

    struct MemState {
        bytes: Vec<u8>,
        hidden_len: i64,
    }

    impl CkptStateAccess for MemState {
        fn size(&self) -> usize {
            self.bytes.len()
        }
        fn write_to(&self, dst: &mut [u8]) {
            dst.copy_from_slice(&self.bytes);
        }
        fn read_from(&mut self, src: &[u8]) {
            self.bytes.copy_from_slice(src);
        }
        fn restored_final_hidden_len(&self) -> i64 {
            self.hidden_len
        }
    }

    fn chatml_markers() -> TurnMarkers {
        TurnMarkers {
            msg_start_ids: vec![1000],
            msg_end_ids: vec![1001],
            system_id: Some(1002),
            think_open_ids: vec![1003],
            think_close_ids: vec![1004],
            tool_call_open_ids: vec![1005],
            tool_call_close_ids: vec![1006],
            whitespace_ids: vec![198, 220],
        }
    }

    #[test]
    fn crc32c_hw_matches_table() {
        let mut buf = vec![0u8; 4099];
        for (i, b) in buf.iter_mut().enumerate() {
            *b = (i.wrapping_mul(37) ^ (i >> 3)) as u8;
        }
        let t = crc32c_table(&buf, 0);
        let h = crc32c(&buf, 0);
        assert_eq!(t, h);
        // Split chaining must match single-pass.
        let split = crc32c(&buf[137..], crc32c(&buf[..137], 0));
        assert_eq!(t, split);
    }

    #[test]
    fn header_roundtrip_and_tamper_rejection() {
        let mut h = BitlockKvCkptHeader {
            model_hash: 0x1234_5678,
            rope_hash: 0x9ABC_DEF0,
            kv_dtype: KvCacheDtype::Bf16 as u32,
            num_layers: 22,
            num_kv_heads: 4,
            head_dim: 64,
            tok_record_bytes: 22 * 2 * 4 * 64 * 2,
            committed_len: 128,
            next_tok: 42,
            ..BitlockKvCkptHeader::default()
        };
        let mut raw = h.serialize();
        let parsed = BitlockKvCkptHeader::deserialize(&raw).expect("valid header");
        h.valid = true;
        h.header_crc32c = parsed.header_crc32c;
        assert_eq!(parsed, h);
        raw[20] ^= 0x01;
        assert!(BitlockKvCkptHeader::deserialize(&raw).is_none());
    }

    #[test]
    fn prefix_resume_and_completed_turn_guards() {
        assert_eq!(decide_prefix_resume(0, 10, true, 0), PrefixResume::None);
        assert_eq!(decide_prefix_resume(12, 10, true, 12), PrefixResume::None);
        assert_eq!(decide_prefix_resume(6, 10, true, 6), PrefixResume::PrefillTail);
        assert_eq!(decide_prefix_resume(10, 10, true, -1), PrefixResume::ReuseSavedNext);
        assert_eq!(decide_prefix_resume(10, 10, false, 10), PrefixResume::ResampleFromHidden);
        assert_eq!(decide_prefix_resume(10, 10, false, 9), PrefixResume::None);

        let m = chatml_markers();
        // Clean post-think answer
        assert!(is_completed_assistant_turn(&[1000, 1003, 5, 1004, 198, 9, 1001], 1, true, &m));
        // Unclosed <think>
        assert!(!is_completed_assistant_turn(&[1000, 1003, 5, 6], 1, true, &m));
        // Think-only with no post-think content
        assert!(!is_completed_assistant_turn(&[1000, 1003, 5, 1004, 198], 1, true, &m));
        // Tool call turn (skip intermediate disk write)
        assert!(!is_completed_assistant_turn(&[1000, 1005, 7, 1006], 1, true, &m));
        // Length/abort stop
        assert!(!is_completed_assistant_turn(&[1000, 5, 6], 1, false, &m));
    }

    #[test]
    fn save_restore_delta_fork_and_verify_corruption() {
        let dir = temp_test_dir("roundtrip");
        let model_dir = dir.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), b"{\"num_hidden_layers\":2}").unwrap();

        let geom = KvGeometry::native(2, 2, 4, KvCacheDtype::Bf16);
        let cfg = DiskCkptConfig {
            dir: dir.join("ckpts"),
            max_slots: 2,
            min_tokens: 4,
            restore_threads: 5,
            verify_restore: true,
        };
        let mgr = DiskCkptManager::new(
            cfg,
            &model_dir,
            geom,
            RopeFingerprintInput::from_theta_f32_bits(10000.0f32.to_bits()),
            chatml_markers(),
        );

        let kv = MemKv::new(geom, 64);
        kv.fill_pattern(0, 16, 17);
        let state = MemState {
            bytes: vec![1, 2, 3, 4, 5],
            hidden_len: 16,
        };
        let ids: Vec<u32> = (10..26).collect();
        let slot0 = mgr.save_full(&kv, &state, &ids, Some(99), &[]).expect("save_full");

        // Delta append [16..24)
        kv.fill_pattern(16, 24, 17);
        let state2 = MemState {
            bytes: vec![9, 8, 7, 6, 5],
            hidden_len: 24,
        };
        assert!(mgr.save_delta(slot0, 16, &kv, &state2, &(26..34).collect::<Vec<_>>(), Some(123)));

        // Multi-threaded restore into fresh buffers
        let kv_out = MemKv::new(geom, 64);
        let mut st_out = MemState {
            bytes: vec![0; 5],
            hidden_len: -1,
        };
        let outcome = mgr.restore(slot0, &kv_out, &mut st_out).expect("restore");
        assert_eq!(outcome.reused_tokens, 24);
        assert_eq!(outcome.next_tok, Some(123));
        assert!(outcome.verified);
        assert_eq!(st_out.bytes, state2.bytes);

        let mut buf_a = Vec::new();
        let mut buf_b = Vec::new();
        assert!(DiskCkptManager::gather_records(&geom, &kv, 0, 24, &mut buf_a));
        assert!(DiskCkptManager::gather_records(&geom, &kv_out, 0, 24, &mut buf_b));
        assert_eq!(buf_a, buf_b);

        // verify_restore catches silent write corruption
        kv_out.corrupt_on_write.store(true, Ordering::Relaxed);
        let err = mgr.restore(slot0, &kv_out, &mut st_out).unwrap_err();
        assert!(err.contains("CRC"), "unexpected err: {err}");

        // Fork [0..12): placeholder is skipped by find_best_prefix until delta-committed
        let fork_id = mgr.fork_from(slot0, 12).expect("fork_from");
        let query: Vec<u32> = (10..22).collect();
        assert!(mgr.find_best_prefix(&query, &[]).is_none());
        kv.fill_pattern(12, 18, 41);
        let fork_state = MemState {
            bytes: vec![4, 4, 4, 4, 4],
            hidden_len: 18,
        };
        assert!(mgr.save_delta(fork_id, 12, &kv, &fork_state, &(22..28).collect::<Vec<_>>(), None));
        let mut full_fork_query: Vec<u32> = (10..22).collect();
        full_fork_query.extend(22..28);
        assert_eq!(mgr.find_best_prefix(&full_fork_query, &[]), Some((fork_id, 18)));

        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn schedule_persist_overwrites_active_chat_in_place_and_evicts() {
        let dir = temp_test_dir("inplace");
        let model_dir = dir.join("model");
        fs::create_dir_all(&model_dir).unwrap();
        fs::write(model_dir.join("config.json"), b"{}").unwrap();

        let geom = KvGeometry::native(2, 1, 4, KvCacheDtype::Fp16);
        let cfg = DiskCkptConfig {
            dir: dir.join("ckpts"),
            max_slots: 2,
            min_tokens: 4,
            restore_threads: 3,
            verify_restore: true,
        };
        let mgr = DiskCkptManager::new(
            cfg,
            &model_dir,
            geom,
            RopeFingerprintInput::from_theta_f32_bits(10000.0f32.to_bits()),
            chatml_markers(),
        );
        mgr.start_worker();

        let kv = MemKv::new(geom, 64);
        kv.fill_pattern(0, 20, 5);
        let st = NoExtraState;

        // Turn 1 of chat A
        let chat_a_t1 = vec![1000, 10, 11, 12, 1001, 50, 51];
        let slot_a = mgr.schedule_persist(None, &kv, &st, &chat_a_t1, Some(52), &[]).unwrap();
        mgr.flush();
        assert_eq!(mgr.slot_count(), 1);

        // Turn 2 of chat A (appends -> overwrites same slot in place)
        let chat_a_t2 = vec![1000, 10, 11, 12, 1001, 50, 51, 52, 53];
        let slot_a2 = mgr.schedule_persist(Some(slot_a), &kv, &st, &chat_a_t2, Some(54), &[]).unwrap();
        mgr.flush();
        assert_eq!(slot_a, slot_a2);
        assert_eq!(mgr.slot_count(), 1);

        // Regenerated/edited branch of chat A (shortened -> still overwrites same slot in place)
        let chat_a_edit = vec![1000, 10, 11, 12, 1001, 99];
        let slot_a3 = mgr.schedule_persist(Some(slot_a), &kv, &st, &chat_a_edit, None, &[]).unwrap();
        mgr.flush();
        assert_eq!(slot_a, slot_a3);
        assert_eq!(mgr.slot_count(), 1);
        assert_eq!(mgr.committed_ids_of(slot_a).unwrap(), chat_a_edit);

        // Add chat B and chat C -> LRU evicts down to max_slots = 2
        let chat_b = vec![1000, 20, 21, 22, 1001, 60];
        let chat_c = vec![1000, 30, 31, 32, 1001, 70];
        let _sb = mgr.schedule_persist(None, &kv, &st, &chat_b, None, &[]).unwrap();
        let _sc = mgr.schedule_persist(None, &kv, &st, &chat_c, None, &[]).unwrap();
        mgr.flush();
        assert_eq!(mgr.slot_count(), 2);

        // Re-scan restores exactly the 2 surviving slots
        mgr.scan();
        assert_eq!(mgr.slot_count(), 2);

        mgr.stop_worker();
        let _ = fs::remove_dir_all(&dir);
    }

    #[test]
    fn default_ckpt_dir_is_non_empty() {
        assert!(!default_ckpt_dir().as_os_str().is_empty());
    }
}
