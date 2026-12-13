// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Out-of-core multi-shard checkpoint packager (`quantize_model_streaming`) and format-agnostic
//! `.safetensors` / `.lsi4` / directory dispatcher (`dequantize_auto`, `verify_auto`, `inspect_auto`).
//!
//! Ordered top-to-bottom in chronological execution order:
//! 1. Output container format selector (`ModelOutputFormat`), checkpoint quantization options
//!    (`QuantizeModelOpts`), and per-shard / full-checkpoint JSON report schemas.
//! 2. Directory hash accumulator (`CRC32C` + `SHA-256`), `64`-byte `TensorRuntimeDesc` builder,
//!    per-shard `.safetensors` (`quant_method: "lsi4"`) streaming quantizer, and HuggingFace
//!    shard/sidecar file discovery.
//! 3. Full multi-shard checkpoint packager (`quantize_model_streaming`) emitting `config.json`,
//!    `model.safetensors.index.json`, `model.lsi4.index.json`, and sidecar tokenizer assets.
//! 4. Format-agnostic `.safetensors` shard inspection/verification and top-level `dequantize_auto`,
//!    `verify_auto`, and `inspect_auto` entrypoints.
//!
//! Used by: `crate::model_packager`, `crate::cli::{commands_quantize, commands_verify_inspect}`,
//! and integration tests in `engine/tests/v03_streaming_packager.rs`.
//! Calls: `crate::common::{binary_io, checksum, disable_flags, dtypes, gpu_abi_layout, safetensors_header}`,
//! `crate::codec::descriptor_types`, and `crate::packaging::{memory_budget, safetensors_io, lsi4_container}`.

use crate::codec::descriptor_types::TopsTierStats;
use crate::common::binary_io::{
    ensure_rlimit_nofile_4096, fadvise_dontneed_range, hex_encode, pad8, read_proc_self_rss_kib,
};
use crate::common::checksum::crc32c_update;
use crate::common::disable_flags::disabled_dtypes_names;
use crate::common::dtypes::{
    passthrough_elem_width, safetensors_dtype_to_code, DtypeCode, FloatFormat,
    DTYPE_CODE_I4_PACKED, DTYPE_CODE_I8, DTYPE_CODE_NVFP4, DTYPE_CODE_U4_PACKED,
};
use crate::common::gpu_abi_layout::{
    AccuracyMode, BasisFlags, RuntimeIntPrecisionTier, TensorRole, TensorRuntimeDesc,
    CODEC_TCAS_V3, DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE, DESC_FLAG_IS_MULTI_CHUNK_PLANES,
    DESC_FLAG_STRICT, DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24_XLO, PLANE_FLAG_CSR_PATCH,
    PLANE_FLAG_GIDX_CANON_SORTED, PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND,
};
use crate::common::safetensors_header::{
    is_companion_tensor_name, read_safetensors_header_from_file, strip_weight_suffix, TensorMeta,
};
use crate::packaging::lsi4_container::{
    count_outcome_mismatches, dequantize_lsi4_streaming_inner, inspect_lsi4_streaming,
    observe_tcas_payload_tiers, quantize_safetensors_streaming_v3_inner,
    verify_lsi4_against_safetensors_inner, ChunkHeader, Lsi4V3StreamOpts, RunningInspector,
    CODEC_PASSTHROUGH, LSI4_MAGIC, LSI4_V3_MAGIC, MULTI_CHUNK_MAGIC,
};
use crate::packaging::memory_budget::MemBudget;
use crate::packaging::safetensors_io::{
    canonical_activation_dtype_name, companion_binding_json,
    compute_checkpoint_downstream_alphas, decode_tcas_v3_chunk_adapter,
    dequantize_safetensors_shard, detect_all_companions, detect_checkpoint_activation_dtype,
    detect_pack_layout, encode_for_safetensors_planes_ex, read_normalized_rows,
    resolve_companion_scalars, safetensors_tensor_byte_len, shift_file_payload_in_place,
    stream_copy_raw_range, stream_hash_tensor_for_recon, v3_payload_plane_a_and_b_bytes,
    validate_v3_payload_disabled_dtypes, CompanionInfo, OutSink, PackLayout,
    SafetensorsShardReader, TensorSpecRecord,
};
use crate::packaging::tensor_role_policy::{
    align_chunk_rows_for_role, can_quantize_safetensors_tensor, classify_tensor_role,
    detect_tie_word_embeddings, is_tied_embed_source_tensor, resolve_matrix_geometry_for_role,
};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{Read, Seek, SeekFrom, Write};
use std::path::{Path, PathBuf};
use std::time::Instant;

// ============================================================================
// Stage 1: Checkpoint Format Selector, Options & JSON Summary Schemas
// ============================================================================

/// Target output container format for `bitlock quantize-model` (`--format safetensors|lsi4|both`).
///
/// Used by: `QuantizeModelOpts`, `quantize_model_streaming`, `crate::cli::commands_quantize`, and tests.
/// Calls: `ModelOutputFormat::from_str`, `ModelOutputFormat::as_str`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelOutputFormat {
    /// Emit directly loadable HuggingFace `.safetensors` shards (`quant_method: "lsi4"`).
    Safetensors,
    /// Emit standalone memory-mappable `.lsi4` version 0.3 containers.
    Lsi4,
    /// Emit both `.safetensors` and `.lsi4` shards side-by-side inside the output directory.
    Both,
}

impl ModelOutputFormat {
    /// Parse a command-line or YAML `--format` string (`"safetensors"`, `"lsi4"`, `"both"`).
    ///
    /// Used by: `crate::cli::commands_quantize::run_quantize_model`.
    /// Calls: `str::to_ascii_lowercase`.
    pub fn from_str(s: &str) -> Result<Self, String> {
        match s.trim().to_ascii_lowercase().as_str() {
            "safetensors" | "st" => Ok(ModelOutputFormat::Safetensors),
            "lsi4" => Ok(ModelOutputFormat::Lsi4),
            "both" | "all" => Ok(ModelOutputFormat::Both),
            other => Err(format!(
                "unknown --format '{}' (expected safetensors|lsi4|both)",
                other
            )),
        }
    }

    /// Return the canonical lowercase string label for JSON reports.
    ///
    /// Used by: `quantize_model_streaming` and integration tests.
    /// Calls: None.
    pub fn as_str(self) -> &'static str {
        match self {
            ModelOutputFormat::Safetensors => "safetensors",
            ModelOutputFormat::Lsi4 => "lsi4",
            ModelOutputFormat::Both => "both",
        }
    }
}

/// Configuration options for out-of-core single-shard or multi-shard checkpoint packaging.
///
/// Used by: `quantize_model_streaming`, `quantize_shard_to_safetensors`, `crate::cli::commands_quantize`, and tests.
/// Calls: `QuantizeModelOpts::default`.
#[derive(Debug, Clone)]
pub struct QuantizeModelOpts {
    /// Input HuggingFace checkpoint directory or single `.safetensors` shard path.
    pub input: String,
    /// Output directory, `.safetensors` / `.lsi4` file path, or `"-"` (stdout).
    pub output: String,
    /// Selected output container format (`Safetensors`, `Lsi4`, or `Both`).
    pub format: ModelOutputFormat,
    /// Host memory budget specification (`"auto"`, `"8M"`, `"60G"`, etc.).
    pub mem_max: String,
    /// Target GPU video memory budget annotation (`"auto"`, `"28G"`, etc.).
    pub vram_max: String,
    /// Require `0`-bit-mismatch bitwise round-trip including `-0.0` and exact original header UTF-8.
    pub bitwise_strict: bool,
    /// Numeric lossless accuracy mode (`0` strict bitwise, `1` compact `0.0`-ULP output-referred).
    pub accuracy_mode: u8,
    /// Raw `DisabledDtypesMask` bitmask filtering emitted plane data types.
    pub disabled_dtypes_mask: u32,
    /// Optional cap on tensors encoded per shard.
    pub max_tensors: Option<usize>,
}

impl Default for QuantizeModelOpts {
    /// Construct default `Safetensors`-mode `QuantizeModelOpts` with `"auto"` memory budgets.
    /// Used by: CLI and integration tests.
    /// Calls: None.
    fn default() -> Self {
        Self {
            input: String::new(),
            output: String::new(),
            format: ModelOutputFormat::Safetensors,
            mem_max: "auto".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        }
    }
}

/// Per-shard byte-size, tensor-count, and `SHA-256` summary recorded in `QuantizeModelSummary`
/// and `model.lsi4.index.json`.
///
/// Used by: `ShardQuantOutput`, `QuantizeModelSummary`, and `quantize_model_streaming`.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ShardSummary {
    pub input_shard: String,
    pub output_safetensors: Option<String>,
    pub output_lsi4: Option<String>,
    pub orig_bytes: u64,
    pub out_safetensors_bytes: Option<u64>,
    pub out_lsi4_bytes: Option<u64>,
    pub num_tensors_total: usize,
    pub num_tensors_quantized: usize,
    pub num_tensors_passthrough: usize,
    pub orig_sha256: String,
    pub recon_expected_sha256: String,
    pub size_le_native: bool,
}

/// Full checkpoint packaging report emitted by `quantize_model_streaming`.
///
/// Used by: `quantize_model_streaming`, `crate::cli::commands_quantize::run_quantize_model`, and tests.
/// Calls: None (serializable report struct).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct QuantizeModelSummary {
    pub format: String,
    pub format_version: String,
    pub quant_method: String,
    pub input_path: String,
    pub output_path: String,
    pub mem_max: String,
    pub vram_max: String,
    pub resolved_mem_budget_bytes: u64,
    pub target_chunk_bytes: usize,
    pub available_cpus: usize,
    pub resolved_threads: usize,
    pub disabled_dtypes: Vec<String>,
    pub disabled_dtypes_mask: u32,
    pub bitwise_strict: bool,
    pub accuracy_mode: u8,
    pub num_shards: usize,
    pub num_tensors_total: usize,
    pub num_tensors_quantized: usize,
    pub num_tensors_passthrough: usize,
    pub orig_total_bytes: u64,
    pub output_total_bytes: u64,
    pub all_shards_le_native: bool,
    pub model_hash_crc32c: String,
    pub model_sha256: String,
    pub vram_plane_a_bytes: u64,
    pub host_plane_b_bytes: u64,
    pub cpu_cold_moe_bytes: u64,
    pub tops_tiers: TopsTierStats,
    pub rlimit_nofile: u64,
    pub elapsed_sec: f64,
    pub peak_rss_kib: u64,
    pub shards: Vec<ShardSummary>,
}

/// Discovered input `.safetensors` shard relative filename and absolute path.
///
/// Used by: `discover_shards_and_sidecars`, `quantize_shard_to_safetensors`, and `quantize_model_streaming`.
/// Calls: None.
#[derive(Debug, Clone)]
struct ShardIoSpec {
    rel_name: String,
    in_path: PathBuf,
}

/// Internal accumulator returned by `quantize_shard_to_safetensors` to `quantize_model_streaming`.
///
/// Used by: `quantize_shard_to_safetensors` and `quantize_model_streaming`.
/// Calls: None.
struct ShardQuantOutput {
    summary: ShardSummary,
    new_weight_map_entries: Vec<(String, String)>,
    #[allow(dead_code)]
    converted_prefixes: Vec<String>,
    passthrough_names: Vec<String>,
    companion_bindings: BTreeMap<String, Value>,
    tensor_descs_json: Vec<Value>,
    vram_plane_a_bytes: u64,
    host_plane_b_bytes: u64,
    cpu_cold_moe_bytes: u64,
    tops_tiers: TopsTierStats,
    new_tensor_total_bytes: u64,
}

/// Pending `.safetensors` JSON header tensor record accumulated while streaming shard payloads.
///
/// Used by: `quantize_shard_to_safetensors`.
/// Calls: None.
#[derive(Clone)]
struct PendingEntry {
    name: String,
    dtype: String,
    shape: Vec<usize>,
    data_start: u64,
    data_end: u64,
}

// ============================================================================
// Stage 2: Directory Hashes, Descriptor Assembly & Per-Shard `.safetensors` Writer
// ============================================================================

/// Compute deterministic checkpoint-level `(crc32c_hex, sha256_hex)` identity hashes over sidecar
/// configuration/tokenizer files inside `dir` and ordered `(shard_name, orig_sha256, recon_sha256)` tuples.
///
/// Exactness: Uses length-prefixed framing (`"{name}:{len}:"`) over a fixed canonical candidate list
/// via `crate::common::checksum::crc32c_update` and `Sha256` so runtime cache keys uniquely bind
/// every configuration file and shard digest without ambiguity.
///
/// Used by: `quantize_model_streaming`.
/// Calls: `fs::read`, `crc32c_update`, `Sha256::update`, `hex_encode`.
fn compute_dir_model_hashes(
    dir: &Path,
    shard_shas: &[(String, String, String)],
) -> (String, String) {
    let mut crc = 0u32;
    let mut sha = Sha256::new();
    let cfg_candidates = [
        "config.json",
        "tokenizer_config.json",
        "generation_config.json",
        "special_tokens_map.json",
        "chat_template.jinja",
        "chat_template.json",
        "tokenizer.json",
    ];
    for name in cfg_candidates {
        let p = dir.join(name);
        if let Ok(bytes) = fs::read(&p) {
            let hdr = format!("{}:{}:", name, bytes.len());
            crc = crc32c_update(crc, hdr.as_bytes());
            crc = crc32c_update(crc, &bytes);
            sha.update(hdr.as_bytes());
            sha.update(&bytes);
        }
    }
    for (s_name, orig_s, recon_s) in shard_shas {
        let tag = format!("{}:{}:{}", s_name, orig_s, recon_s);
        crc = crc32c_update(crc, tag.as_bytes());
        sha.update(tag.as_bytes());
    }
    (format!("{:08x}", crc), hex_encode(&sha.finalize()))
}

/// Populate a `64`-byte `TensorRuntimeDesc` for `<prefix>.lsi4_desc`, folding cross-shard scalar
/// companions (`tensor_scale_s2`, `input_scale_f32`) and multi-chunk / tied-embedding flags.
///
/// Used by: `quantize_shard_to_safetensors`.
/// Calls: `TensorRuntimeDesc::default`, `resolve_companion_scalars`.
#[allow(clippy::too_many_arguments)]
fn build_tensor_runtime_desc(
    t: &TensorMeta,
    shard_path: &Path,
    data_base: u64,
    global_tensors: &HashMap<String, TensorMeta>,
    global_tensor_shards: &HashMap<String, (PathBuf, u64)>,
    comp: Option<&CompanionInfo>,
    role: TensorRole,
    dtype_code: u8,
    activation_dtype: u8,
    m_rows: u32,
    k_cols: u32,
    num_experts: u32,
    tier_mask: u8,
    basis_flags: u8,
    opts: &QuantizeModelOpts,
    tie_word_embeddings: bool,
    is_multi_chunk: bool,
    planes_byte_len: u64,
    downstream_alpha: f32,
) -> TensorRuntimeDesc {
    let mut desc = TensorRuntimeDesc::default();
    desc.role = role as u8;
    desc.native_dtype = dtype_code;
    desc.transform_kind = if basis_flags != 0 { 1 } else { 0 };
    desc.encoding_variant = 0;
    desc.accuracy_mode = if opts.bitwise_strict || role.is_mandatory_exact_keep() {
        0
    } else {
        opts.accuracy_mode
    };
    desc.residency_hint = if role == TensorRole::MoeExpert3D {
        3
    } else {
        1
    };
    let mut flags = comp.map_or(0, |c| c.desc_flags);
    if opts.bitwise_strict {
        flags |= DESC_FLAG_STRICT;
    }
    if is_multi_chunk {
        flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
    }
    if tie_word_embeddings
        && role == TensorRole::EmbedOrTiedLmHead
        && is_tied_embed_source_tensor(&t.name)
    {
        flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
    }
    if RuntimeIntPrecisionTier::select(dtype_code, activation_dtype).uses_bfp24() {
        flags |= DESC_FLAG_USE_24_XLO;
    }
    desc.flags = flags;
    desc.tier_mask = tier_mask;
    desc.basis_flags = basis_flags;
    desc.m_rows = m_rows;
    desc.k_cols = k_cols;
    desc.num_experts = num_experts;
    desc.disabled_dtypes_mask = opts.disabled_dtypes_mask;
    desc.planes_byte_len = planes_byte_len;
    desc.downstream_alpha_f32 = downstream_alpha;

    let (s2, ins) = resolve_companion_scalars(
        shard_path,
        data_base,
        global_tensors,
        global_tensor_shards,
        comp,
    );
    desc.tensor_scale_s2 = s2;
    desc.input_scale_f32 = ins;
    desc
}

/// Format a `TensorRuntimeDesc` as a JSON summary entry for `model.lsi4.index.json`.
///
/// Used by: `quantize_shard_to_safetensors`.
/// Calls: `serde_json::json!`.
fn desc_to_json_summary(prefix: &str, d: &TensorRuntimeDesc) -> Value {
    json!({
        "prefix": prefix,
        "role": d.role,
        "native_dtype": d.native_dtype,
        "m_rows": d.m_rows,
        "k_cols": d.k_cols,
        "num_experts": d.num_experts,
        "tier_mask": d.tier_mask,
        "basis_flags": d.basis_flags,
        "accuracy_mode": d.accuracy_mode,
        "residency_hint": d.residency_hint,
        "flags": d.flags,
        "disabled_dtypes_mask": d.disabled_dtypes_mask,
        "downstream_alpha_f32": d.downstream_alpha_f32,
        "planes_byte_len": d.planes_byte_len,
    })
}

/// Stream-quantize one `.safetensors` shard into a directly loadable BitLock `.safetensors` file
/// (`<prefix>.lsi4_desc` `64 B` + `<prefix>.lsi4_planes` 8-byte aligned) in bounded `MemBudget` RAM.
///
/// Exactness:
/// - Writes 8-byte-aligned quantized and native passthrough payloads first before trailing unaligned
///   passthrough tensors so every `<prefix>.lsi4_desc` and `<prefix>.lsi4_planes` sits on an 8-byte
///   file boundary for zero-copy `mmap` and GPU direct memory access.
/// - Enforces strict shard non-expansion (`final_shard_bytes <= orig_shard_bytes`): if JSON metadata
///   framing exceeds compression savings on an incompressible shard, copies the exact original shard verbatim.
///
/// Used by: `quantize_model_streaming`.
/// Calls: `read_safetensors_header_from_file`, `classify_tensor_role`, `detect_pack_layout`,
/// `OutSink::open_rw`, `read_normalized_rows`, `encode_for_safetensors_planes_ex`,
/// `build_tensor_runtime_desc`, `shift_file_payload_in_place`, `stream_copy_raw_range`, `stream_hash_tensor_for_recon`.

/// Load `.g_idx` bytes and compute canonical sorted column permutation `order[new_c] = orig_c`
/// ordered by `(g_idx[col], col)` when `.g_idx` is scrambled (non-uniform within `16`-column sub-blocks)
/// and sorting yields exact `16`-column uniform groups.
fn try_load_canon_gidx_perm(
    in_shard_path: &Path,
    in_file: &mut File,
    global_tensors: &HashMap<String, TensorMeta>,
    global_tensor_shards: &HashMap<String, (PathBuf, u64)>,
    comp: Option<&CompanionInfo>,
    k_cols: usize,
) -> Result<Option<Vec<usize>>, String> {
    let Some(gi_name) = comp.and_then(|c| c.g_idx_name.as_ref()) else {
        return Ok(None);
    };
    let Some(gi_meta) = global_tensors.get(gi_name) else {
        return Ok(None);
    };
    let Some((gi_path, gi_data_base)) = global_tensor_shards.get(gi_name) else {
        return Ok(None);
    };
    let need = k_cols.saturating_mul(4);
    if (gi_meta.byte_len() as usize) < need || k_cols < 16 || (k_cols % 16) != 0 {
        return Ok(None);
    }
    let mut gi_bytes = vec![0u8; need];
    if gi_path == in_shard_path {
        in_file
            .seek(SeekFrom::Start(*gi_data_base + gi_meta.data_start))
            .map_err(|e| format!("seek g_idx '{}' failed: {}", gi_name, e))?;
        in_file
            .read_exact(&mut gi_bytes)
            .map_err(|e| format!("read g_idx '{}' failed: {}", gi_name, e))?;
    } else {
        let mut f = File::open(gi_path)
            .map_err(|e| format!("open g_idx shard '{}' failed: {}", gi_path.display(), e))?;
        f.seek(SeekFrom::Start(*gi_data_base + gi_meta.data_start))
            .map_err(|e| format!("seek g_idx '{}' failed: {}", gi_name, e))?;
        f.read_exact(&mut gi_bytes)
            .map_err(|e| format!("read g_idx '{}' failed: {}", gi_name, e))?;
    }
    let g_at = |c: usize| -> u32 {
        u32::from_le_bytes(gi_bytes[c * 4..c * 4 + 4].try_into().unwrap())
    };
    let already_g16 = (0..(k_cols / 16)).all(|b16| {
        let g0 = g_at(b16 * 16);
        (1..16).all(|j| g_at(b16 * 16 + j) == g0)
    });
    if already_g16 {
        return Ok(None);
    }
    let mut order: Vec<usize> = (0..k_cols).collect();
    order.sort_by_key(|&c| (g_at(c), c));
    let sorted_g16 = (0..(k_cols / 16)).all(|b16| {
        let g0 = g_at(order[b16 * 16]);
        (1..16).all(|j| g_at(order[b16 * 16 + j]) == g0)
    });
    if !sorted_g16 {
        return Ok(None);
    }
    Ok(Some(order))
}

/// Permute packed `U4` nibbles (`low nibble = even col`, `high nibble = odd col`) across every row
/// in `raw_buf` so column `new_c` holds the weight of original column `order[new_c]`.
fn permute_u4_rows_by_order(
    raw_buf: &mut [u8],
    rows: usize,
    k_cols: usize,
    order: &[usize],
    scratch_row: &mut Vec<u8>,
) {
    let row_bytes_u4 = k_cols / 2;
    scratch_row.resize(row_bytes_u4, 0u8);
    for r in 0..rows {
        let row_slice = &mut raw_buf[r * row_bytes_u4..(r + 1) * row_bytes_u4];
        scratch_row.fill(0u8);
        for (new_c, &orig_c) in order.iter().enumerate() {
            let nib = (row_slice[orig_c >> 1] >> ((orig_c & 1) * 4)) & 0xF;
            scratch_row[new_c >> 1] |= nib << ((new_c & 1) * 4);
        }
        row_slice.copy_from_slice(&scratch_row[..row_bytes_u4]);
    }
}

/// Stamp `PLANE_FLAG_GIDX_CANON_SORTED` onto every non-sideband Plane-A directory entry in a
/// single-chunk TCAS v3 payload so runtime binders know columns are canonically sorted.
fn stamp_gidx_canon_sorted_flag(planes_bytes: &mut [u8]) {
    if planes_bytes.len() < 8 {
        return;
    }
    let num_p = u32::from_le_bytes(planes_bytes[0..4].try_into().unwrap()) as usize;
    if planes_bytes.len() < 8 + num_p * 16 {
        return;
    }
    for p_i in 0..num_p {
        let base = 8 + p_i * 16;
        let tid = planes_bytes[base];
        let pf = planes_bytes[base + 1];
        if tid > 0
            && tid < 0x80
            && (pf & (PLANE_FLAG_SIDEBAND | PLANE_FLAG_PLANE_B | PLANE_FLAG_CSR_PATCH)) == 0
        {
            planes_bytes[base + 1] |= PLANE_FLAG_GIDX_CANON_SORTED;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn quantize_shard_to_safetensors(
    shard: &ShardIoSpec,
    out_path: &Path,
    opts: &QuantizeModelOpts,
    _roofline_passthrough: bool,
    budget: &MemBudget,
    global_tensors: &HashMap<String, TensorMeta>,
    global_tensor_shards: &HashMap<String, (PathBuf, u64)>,
    global_companions: &HashMap<String, CompanionInfo>,
    downstream_alphas: &HashMap<String, f32>,
    config_json: Option<&Value>,
    tie_word_embeddings: bool,
    activation_dtype: u8,
) -> Result<ShardQuantOutput, String> {
    let orig_shard_bytes = fs::metadata(&shard.in_path)
        .map_err(|e| format!("failed stating '{}': {}", shard.in_path.display(), e))?
        .len();
    let (orig_hlen, orig_hdr_bytes, all_tensors, orig_metadata) =
        read_safetensors_header_from_file(&shard.in_path)?;
    let tensors: Vec<TensorMeta> = if let Some(lim) = opts.max_tensors {
        all_tensors.into_iter().take(lim).collect()
    } else {
        all_tensors
    };
    let data_base = 8u64 + (orig_hlen as u64);

    let mut in_file = File::open(&shard.in_path)
        .map_err(|e| format!("failed opening '{}': {}", shard.in_path.display(), e))?;
    let mut orig_hasher = Sha256::new();
    orig_hasher.update(&(orig_hdr_bytes.len() as u64).to_le_bytes());
    orig_hasher.update(&orig_hdr_bytes);

    let orig_hdr_utf8_str = if opts.bitwise_strict && opts.max_tensors.is_none() {
        std::str::from_utf8(&orig_hdr_bytes)
            .ok()
            .map(|s| s.to_string())
    } else {
        None
    };

    let mut roles = Vec::with_capacity(tensors.len());
    let mut pack_layouts = Vec::with_capacity(tensors.len());
    let mut can_quantize = Vec::with_capacity(tensors.len());

    let mut est_hdr_upper = 256usize;
    if let Some(Value::Object(m)) = &orig_metadata {
        for (k, v) in m {
            est_hdr_upper += k.len() + v.as_str().map_or(32, |s| s.len()) + 8;
        }
    }

    for t in &tensors {
        let comp = global_companions.get(&t.name);
        let role = classify_tensor_role(&t.name, &t.shape, is_companion_tensor_name(&t.name));
        let layout = detect_pack_layout(t, comp, global_tensors, config_json);
        let is_nvfp4 = comp.map_or(false, |c| c.is_nvfp4);
        let is_packed_int4 = comp.map_or(false, |c| c.is_packed_int4);
        let cq = can_quantize_safetensors_tensor(
            &t.name,
            &t.shape,
            &t.dtype,
            role,
            is_nvfp4,
            is_packed_int4,
        ) && t.byte_len() >= 128;
        roles.push(role);
        pack_layouts.push(layout);
        can_quantize.push(cq);

        let prefix = strip_weight_suffix(&t.name);
        est_hdr_upper += 260 + prefix.len() * 3 + t.name.len() * 3 + t.shape.len() * 12;
    }
    if let Some(ref s) = orig_hdr_utf8_str {
        let escaped_len = serde_json::to_string(s)
            .map(|j| j.len())
            .unwrap_or_else(|_| s.len() * 2 + 16);
        est_hdr_upper += escaped_len + 64;
    }
    est_hdr_upper += 2048;
    let reserved_hdr_len = ((est_hdr_upper + 7) / 8) * 8;

    let has_float_savings_headroom = !opts.bitwise_strict
        && opts.accuracy_mode != 0
        && tensors
            .iter()
            .enumerate()
            .filter(|&(i, tm)| {
                can_quantize[i]
                    && matches!(tm.dtype.as_str(), "BF16" | "F16" | "F32")
                    && tm.byte_len() >= 1024 * 1024
            })
            .map(|(_, tm)| tm.byte_len())
            .sum::<u64>()
            >= 4 * 1024 * 1024;

    let out_str = out_path.to_str().ok_or("invalid output path UTF-8")?;
    let mut sink = OutSink::open_rw(out_str)?;
    let zero_hdr_pad = vec![b' '; 8 + reserved_hdr_len];
    sink.write_bytes(&zero_hdr_pad)?;
    debug_assert_eq!(sink.pos() % 8, 0);

    let mut pending_group_a: Vec<PendingEntry> = Vec::new();
    let mut deferred_unaligned: Vec<usize> = Vec::new();
    let mut deferred_always_native_aligned: Vec<usize> = Vec::new();
    let mut tensor_specs: BTreeMap<String, TensorSpecRecord> = BTreeMap::new();
    let orig_tensor_order: Vec<String> = tensors.iter().map(|t| t.name.clone()).collect();
    let mut converted_prefixes = Vec::new();
    let mut passthrough_names = Vec::new();
    let mut companion_bindings = BTreeMap::new();
    let mut tensor_descs_json = Vec::new();
    let mut tops_tiers = TopsTierStats::default();
    let mut vram_plane_a_bytes = 0u64;
    let mut host_plane_b_bytes = 0u64;
    let mut cpu_cold_moe_bytes = 0u64;

    let mut num_quantized = 0usize;
    let mut num_passthrough = 0usize;
    let mut raw_buf = Vec::new();
    let mut canon_buf = Vec::new();
    let mut copy_buf = Vec::new();

    let recon_canon_hdr_bytes = if let Some(ref s) = orig_hdr_utf8_str {
        s.as_bytes().to_vec()
    } else {
        let mut recon_canon_hdr_map = serde_json::Map::new();
        if let Some(Value::Object(om)) = &orig_metadata {
            if !om.is_empty() {
                recon_canon_hdr_map.insert("__metadata__".to_string(), Value::Object(om.clone()));
            }
        }
        let mut recon_canon_cursor = 0u64;
        for t in &tensors {
            let blen = t.byte_len();
            let mut obj = serde_json::Map::new();
            obj.insert("dtype".to_string(), Value::String(t.dtype.clone()));
            obj.insert(
                "shape".to_string(),
                Value::Array(
                    t.shape
                        .iter()
                        .map(|&d| Value::Number((d as u64).into()))
                        .collect(),
                ),
            );
            obj.insert(
                "data_offsets".to_string(),
                Value::Array(vec![
                    Value::Number(recon_canon_cursor.into()),
                    Value::Number((recon_canon_cursor + blen).into()),
                ]),
            );
            recon_canon_hdr_map.insert(t.name.clone(), Value::Object(obj));
            recon_canon_cursor += blen;
        }
        let mut b = serde_json::to_vec(&Value::Object(recon_canon_hdr_map)).unwrap();
        while b.len() % 8 != 0 {
            b.push(b' ');
        }
        b
    };
    let mut recon_hasher = Sha256::new();
    recon_hasher.update(&(recon_canon_hdr_bytes.len() as u64).to_le_bytes());
    recon_hasher.update(&recon_canon_hdr_bytes);

    let hash_step = budget.target_chunk_bytes.min(16 * 1024 * 1024);
    let batch_ram_cap = budget.batch_ram_cap_bytes();
    let max_batch_len = budget.resolved_threads.saturating_mul(2).max(2);

    struct SingleChunkEncodeTask {
        orig_idx: usize,
        role: TensorRole,
        layout: PackLayout,
        is_nvfp4: bool,
        dtype_code: u8,
        float_fmt: Option<FloatFormat>,
        num_experts: u32,
        m_rows: u32,
        k_cols: u32,
        total_rows: usize,
        prefix: String,
        est_json_delta: usize,
        orig_bytes: usize,
        tied_embed: bool,
        comp_flags: u16,
        allow_h64: bool,
        tensor_scale_s2: f32,
        input_scale_f32: f32,
        tensor_downstream_alpha: f32,
        allow_comp_preswizzle: bool,
        did_gidx_canon_perm: bool,
        raw_buf: Vec<u8>,
    }

    struct SingleChunkEncodeDone {
        orig_idx: usize,
        role: TensorRole,
        layout: PackLayout,
        is_nvfp4: bool,
        dtype_code: u8,
        float_fmt: Option<FloatFormat>,
        num_experts: u32,
        m_rows: u32,
        k_cols: u32,
        prefix: String,
        orig_bytes: usize,
        tensor_downstream_alpha: f32,
        accepted: bool,
        planes_bytes: Vec<u8>,
        tops: TopsTierStats,
        tier_mask: u8,
        basis_flags: u8,
        chunk_desc: TensorRuntimeDesc,
        tensor_pa: u64,
        tensor_pb: u64,
        decoded_canon: Option<Vec<u8>>,
    }

    let mut orig_idx = 0usize;
    while orig_idx < tensors.len() {
        if budget.resolved_threads > 1 && can_quantize[orig_idx] {
            let mut batch_indices: Vec<usize> = Vec::new();
            let mut batch_est_bytes = 0usize;
            let mut probe = orig_idx;
            while probe < tensors.len() && batch_indices.len() < max_batch_len {
                if !can_quantize[probe] {
                    break;
                }
                let pt = &tensors[probe];
                let pcomp = global_companions.get(&pt.name);
                let prole = roles[probe];
                let playout = pack_layouts[probe];
                let p_nvfp4 = pcomp.map_or(false, |c| c.is_nvfp4);
                let p_i4 = pcomp.map_or(false, |c| c.is_packed_int4);
                let p_dcode = if p_nvfp4 {
                    DTYPE_CODE_NVFP4
                } else if p_i4 {
                    if pcomp.map_or(false, |c| c.is_unsigned_int4) {
                        DTYPE_CODE_U4_PACKED
                    } else {
                        DTYPE_CODE_I4_PACKED
                    }
                } else {
                    safetensors_dtype_to_code(&pt.dtype)
                };
                let p_ff = if p_nvfp4 || p_i4 {
                    None
                } else {
                    FloatFormat::from_dtype_code(p_dcode)
                };
                let p_ew = if p_nvfp4 {
                    1usize
                } else if let Some(ff) = p_ff {
                    ff.spec().byte_width
                } else {
                    passthrough_elem_width(&pt.dtype)
                };
                let p_geom = resolve_matrix_geometry_for_role(
                    prole,
                    &pt.shape,
                    pt.byte_len() as usize,
                    p_ew,
                    playout,
                    p_nvfp4,
                    p_i4,
                );
                let p_raw_cr = if p_geom.total_rows >= 16 && pt.shape.len() >= 2 {
                    budget
                        .chunk_rows_for_shape(p_geom.total_rows, p_geom.row_bytes)
                        .max(1)
                } else {
                    let cap_rows = (budget.target_chunk_bytes / p_geom.row_bytes.max(1)).max(16);
                    cap_rows.min(p_geom.total_rows.max(1))
                };
                let p_cr = align_chunk_rows_for_role(
                    prole,
                    p_geom.m_rows as usize,
                    p_geom.total_rows,
                    p_raw_cr,
                );
                let p_chunks = p_geom.total_rows.max(1).div_ceil(p_cr.max(1));
                if p_chunks > 1 {
                    break;
                }
                let est_work = (pt.byte_len() as usize)
                    .saturating_mul(5)
                    .saturating_add(4 * 1024 * 1024);
                if !batch_indices.is_empty()
                    && batch_est_bytes.saturating_add(est_work) > batch_ram_cap
                {
                    break;
                }
                batch_est_bytes = batch_est_bytes.saturating_add(est_work);
                batch_indices.push(probe);
                probe += 1;
            }

            if batch_indices.len() >= 2 {
                let mut tasks: Vec<SingleChunkEncodeTask> = Vec::with_capacity(batch_indices.len());
                for &b_idx in &batch_indices {
                    let bt = &tensors[b_idx];
                    let bcomp = global_companions.get(&bt.name);
                    let brole = roles[b_idx];
                    let blayout = pack_layouts[b_idx];
                    let b_nvfp4 = bcomp.map_or(false, |c| c.is_nvfp4);
                    let b_i4 = bcomp.map_or(false, |c| c.is_packed_int4);
                    let b_dcode = if b_nvfp4 {
                        DTYPE_CODE_NVFP4
                    } else if b_i4 {
                        if bcomp.map_or(false, |c| c.is_unsigned_int4) {
                            DTYPE_CODE_U4_PACKED
                        } else {
                            DTYPE_CODE_I4_PACKED
                        }
                    } else {
                        safetensors_dtype_to_code(&bt.dtype)
                    };
                    let b_ff = if b_nvfp4 || b_i4 {
                        None
                    } else {
                        FloatFormat::from_dtype_code(b_dcode)
                    };

                    {
                        in_file
                            .seek(SeekFrom::Start(data_base + bt.data_start))
                            .map_err(|e| format!("seek hash failed: {}", e))?;
                        let mut rem = bt.byte_len();
                        let mut cur = data_base + bt.data_start;
                        while rem > 0 {
                            let take = (rem as usize).min(hash_step);
                            raw_buf.resize(take, 0u8);
                            in_file
                                .read_exact(&mut raw_buf[..take])
                                .map_err(|e| format!("read hash failed: {}", e))?;
                            orig_hasher.update(&raw_buf[..take]);
                            fadvise_dontneed_range(&in_file, cur, take as u64);
                            cur += take as u64;
                            rem -= take as u64;
                        }
                    }

                    let b_ew = if b_nvfp4 {
                        1usize
                    } else if let Some(ff) = b_ff {
                        ff.spec().byte_width
                    } else {
                        passthrough_elem_width(&bt.dtype)
                    };
                    let b_geom = resolve_matrix_geometry_for_role(
                        brole,
                        &bt.shape,
                        bt.byte_len() as usize,
                        b_ew,
                        blayout,
                        b_nvfp4,
                        b_i4,
                    );
                    let b_prefix = strip_weight_suffix(&bt.name).to_string();
                    let b_est_json_delta = 140 + b_prefix.len() * 2;
                    let b_tied_embed = tie_word_embeddings
                        && brole == TensorRole::EmbedOrTiedLmHead
                        && is_tied_embed_source_tensor(&bt.name);
                    let b_comp_flags = bcomp.map_or(0, |c| c.desc_flags);
                    let b_k_var = bcomp.map_or(false, |c| {
                        c.qzeros_name.is_some()
                            || c.g_idx_name.is_some()
                            || c.weight_scale_inv_name.is_some()
                            || c.weight_scale_name
                                .as_ref()
                                .and_then(|sn| global_tensors.get(sn))
                                .map_or(false, |st| {
                                    st.shape.len() >= 2 && st.shape[st.shape.len() - 1] > 1
                                })
                    });
                    let b_allow_h64 = !b_k_var && !b_nvfp4 && !b_i4;
                    let (b_scale_s2, b_in_scale) = resolve_companion_scalars(
                        &shard.in_path,
                        data_base,
                        global_tensors,
                        global_tensor_shards,
                        bcomp,
                    );
                    let b_alpha = downstream_alphas.get(&bt.name).copied().unwrap_or(1.0f32);
                    let b_allow_preswizzle = has_float_savings_headroom
                        && brole == TensorRole::LinearWeight2D
                        && (b_comp_flags & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS)) != 0
                        && matches!(
                            b_dcode,
                            DTYPE_CODE_U4_PACKED
                                | DTYPE_CODE_I4_PACKED
                                | DTYPE_CODE_NVFP4
                                | DTYPE_CODE_I8
                        );
                    let b_gidx_order = if !opts.bitwise_strict
                        && opts.accuracy_mode != 0
                        && brole == TensorRole::LinearWeight2D
                        && b_dcode == DTYPE_CODE_U4_PACKED
                        && b_geom.m_rows >= 16
                        && (b_geom.m_rows % 16) == 0
                        && b_geom.k_cols >= 64
                        && (b_geom.k_cols % 64) == 0
                    {
                        try_load_canon_gidx_perm(
                            &shard.in_path,
                            &mut in_file,
                            global_tensors,
                            global_tensor_shards,
                            bcomp,
                            b_geom.k_cols as usize,
                        )?
                    } else {
                        None
                    };
                    let b_did_gidx = b_gidx_order.is_some();
                    let mut task_raw = Vec::new();
                    read_normalized_rows(
                        &mut in_file,
                        data_base + bt.data_start,
                        bt,
                        blayout,
                        0,
                        b_geom.total_rows,
                        &mut task_raw,
                    )?;
                    if let Some(ref order) = b_gidx_order {
                        permute_u4_rows_by_order(
                            &mut task_raw,
                            b_geom.total_rows,
                            b_geom.k_cols as usize,
                            order,
                            &mut canon_buf,
                        );
                    }
                    tasks.push(SingleChunkEncodeTask {
                        orig_idx: b_idx,
                        role: brole,
                        layout: blayout,
                        is_nvfp4: b_nvfp4,
                        dtype_code: b_dcode,
                        float_fmt: b_ff,
                        num_experts: b_geom.num_experts,
                        m_rows: b_geom.m_rows,
                        k_cols: b_geom.k_cols,
                        total_rows: b_geom.total_rows,
                        prefix: b_prefix,
                        est_json_delta: b_est_json_delta,
                        orig_bytes: bt.byte_len() as usize,
                        tied_embed: b_tied_embed,
                        comp_flags: b_comp_flags,
                        allow_h64: b_allow_h64,
                        tensor_scale_s2: b_scale_s2,
                        input_scale_f32: b_in_scale,
                        tensor_downstream_alpha: b_alpha,
                        allow_comp_preswizzle: b_allow_preswizzle,
                        did_gidx_canon_perm: b_did_gidx,
                        raw_buf: task_raw,
                    });
                }

                let encoded_batch: Vec<SingleChunkEncodeDone> = tasks
                    .into_par_iter()
                    .map(|task| {
                        let t_ref = &tensors[task.orig_idx];
                        let (mut planes_bytes, st, c_tmask, c_basis, chunk_desc, is_pt) =
                            encode_for_safetensors_planes_ex(
                                &t_ref.name,
                                task.dtype_code,
                                activation_dtype,
                                task.role,
                                &task.raw_buf,
                                task.total_rows as u32,
                                task.k_cols,
                                opts.accuracy_mode,
                                opts.bitwise_strict,
                                opts.disabled_dtypes_mask,
                                task.comp_flags,
                                task.allow_h64,
                                task.tied_embed,
                                task.tensor_scale_s2,
                                1.0,
                                task.input_scale_f32,
                                task.tensor_downstream_alpha,
                                task.allow_comp_preswizzle,
                            )?;
                        if task.did_gidx_canon_perm && !is_pt {
                            stamp_gidx_canon_sorted_flag(&mut planes_bytes);
                        }
                        let (pa_meas, pb_meas) = v3_payload_plane_a_and_b_bytes(&planes_bytes)
                            .unwrap_or((planes_bytes.len() as u64, 0));
                        let accept_cap = if task.allow_comp_preswizzle {
                            task.orig_bytes.saturating_add(4096)
                        } else {
                            task.orig_bytes
                        };
                        let accepted =
                            !(is_pt || (64 + planes_bytes.len() + task.est_json_delta) >= accept_cap);
                        let decoded_canon = if accepted
                            && !opts.bitwise_strict
                            && opts.accuracy_mode != 0
                            && task.layout == PackLayout::Row
                            && !task.did_gidx_canon_perm
                        {
                            let dcode =
                                DtypeCode::from_u8(task.dtype_code).unwrap_or(DtypeCode::Other);
                            let ne = if dcode.is_packed_4bit() {
                                task.raw_buf.len() * 2
                            } else {
                                task.raw_buf.len() / dcode.elem_byte_width().max(1)
                            };
                            let mut dec = Vec::new();
                            decode_tcas_v3_chunk_adapter(
                                task.dtype_code,
                                ne,
                                task.raw_buf.len(),
                                chunk_desc.sign_seed_u64,
                                &planes_bytes,
                                &mut dec,
                            )?;
                            Some(dec)
                        } else {
                            None
                        };
                        Ok(SingleChunkEncodeDone {
                            orig_idx: task.orig_idx,
                            role: task.role,
                            layout: task.layout,
                            is_nvfp4: task.is_nvfp4,
                            dtype_code: task.dtype_code,
                            float_fmt: task.float_fmt,
                            num_experts: task.num_experts,
                            m_rows: task.m_rows,
                            k_cols: task.k_cols,
                            prefix: task.prefix,
                            orig_bytes: task.orig_bytes,
                            tensor_downstream_alpha: task.tensor_downstream_alpha,
                            accepted,
                            planes_bytes: if accepted { planes_bytes } else { Vec::new() },
                            tops: st,
                            tier_mask: c_tmask,
                            basis_flags: c_basis,
                            chunk_desc,
                            tensor_pa: pa_meas,
                            tensor_pb: pb_meas,
                            decoded_canon,
                        })
                    })
                    .collect::<Result<Vec<_>, String>>()?;

                for done in encoded_batch {
                    let t = &tensors[done.orig_idx];
                    let comp = global_companions.get(&t.name);
                    let tensor_start_file_pos = sink.pos();
                    debug_assert_eq!(tensor_start_file_pos % 8, 0);
                    let planes_data_start_rel =
                        tensor_start_file_pos - (8 + reserved_hdr_len as u64);

                    if !done.accepted {
                        if (done.orig_bytes % 8) == 0 {
                            stream_copy_raw_range(
                                &mut in_file,
                                data_base + t.data_start,
                                t.byte_len(),
                                &mut sink,
                                &mut copy_buf,
                            )?;
                            let rel_end = sink.pos() - (8 + reserved_hdr_len as u64);
                            pending_group_a.push(PendingEntry {
                                name: t.name.clone(),
                                dtype: t.dtype.clone(),
                                shape: t.shape.clone(),
                                data_start: planes_data_start_rel,
                                data_end: rel_end,
                            });
                        } else {
                            deferred_unaligned.push(done.orig_idx);
                        }
                        num_passthrough += 1;
                        passthrough_names.push(t.name.clone());
                        stream_hash_tensor_for_recon(
                            &mut recon_hasher,
                            &mut in_file,
                            data_base + t.data_start,
                            t.byte_len(),
                            false,
                            done.is_nvfp4,
                            done.float_fmt,
                            &mut raw_buf,
                            &mut canon_buf,
                            hash_step,
                        )?;
                        continue;
                    }

                    let total_planes_len = done.planes_bytes.len();
                    let mut desc = build_tensor_runtime_desc(
                        t,
                        &shard.in_path,
                        data_base,
                        global_tensors,
                        global_tensor_shards,
                        comp,
                        done.role,
                        done.dtype_code,
                        activation_dtype,
                        done.m_rows,
                        done.k_cols,
                        done.num_experts,
                        done.tier_mask,
                        done.basis_flags,
                        opts,
                        tie_word_embeddings,
                        false,
                        total_planes_len as u64,
                        done.tensor_downstream_alpha,
                    );
                    desc.transform_kind = done.chunk_desc.transform_kind;
                    desc.encoding_variant = done.chunk_desc.encoding_variant;
                    desc.accuracy_mode = done.chunk_desc.accuracy_mode;
                    desc.sign_seed_u64 = done.chunk_desc.sign_seed_u64;
                    if done.chunk_desc.residency_hint != 0
                        && done.role != TensorRole::MoeExpert3D
                    {
                        desc.residency_hint = done.chunk_desc.residency_hint;
                    }
                    desc.flags |= done.chunk_desc.flags;

                    if let Some(ref dec) = done.decoded_canon {
                        recon_hasher.update(dec);
                    } else {
                        stream_hash_tensor_for_recon(
                            &mut recon_hasher,
                            &mut in_file,
                            data_base + t.data_start,
                            t.byte_len(),
                            !opts.bitwise_strict,
                            done.is_nvfp4,
                            done.float_fmt,
                            &mut raw_buf,
                            &mut canon_buf,
                            hash_step,
                        )?;
                    }
                    sink.write_bytes(&desc.to_bytes())?;
                    sink.write_bytes(&done.planes_bytes)?;
                    let rel_desc_start = planes_data_start_rel;
                    let rel_planes_start = rel_desc_start + 64;
                    let rel_planes_end = rel_planes_start + (total_planes_len as u64);
                    pending_group_a.push(PendingEntry {
                        name: format!("{}.lsi4_desc", done.prefix),
                        dtype: "U8".to_string(),
                        shape: vec![64],
                        data_start: rel_desc_start,
                        data_end: rel_planes_start,
                    });
                    pending_group_a.push(PendingEntry {
                        name: format!("{}.lsi4_planes", done.prefix),
                        dtype: "U8".to_string(),
                        shape: vec![total_planes_len],
                        data_start: rel_planes_start,
                        data_end: rel_planes_end,
                    });
                    tensor_descs_json.push(desc_to_json_summary(&done.prefix, &desc));

                    num_quantized += 1;
                    converted_prefixes.push(done.prefix.clone());
                    tensor_specs.insert(
                        done.prefix.clone(),
                        TensorSpecRecord {
                            orig_name: t.name.clone(),
                            orig_dtype: t.dtype.clone(),
                            orig_shape: t.shape.clone(),
                            orig_idx: done.orig_idx,
                            pack_layout: done.layout,
                        },
                    );
                    if let Some(c) = comp {
                        companion_bindings.insert(done.prefix, companion_binding_json(c, done.layout));
                    }
                    tops_tiers.merge(&done.tops);
                    if done.role == TensorRole::MoeExpert3D {
                        cpu_cold_moe_bytes += total_planes_len as u64;
                        host_plane_b_bytes += total_planes_len as u64;
                    } else {
                        vram_plane_a_bytes += done.tensor_pa;
                        host_plane_b_bytes += done.tensor_pb;
                    }
                }
                orig_idx = probe;
                continue;
            }
        }

        let t = &tensors[orig_idx];
        let comp = global_companions.get(&t.name);
        let role = roles[orig_idx];
        let layout = pack_layouts[orig_idx];
        let is_nvfp4 = comp.map_or(false, |c| c.is_nvfp4);
        let is_packed_int4 = comp.map_or(false, |c| c.is_packed_int4);

        let dtype_code = if is_nvfp4 {
            DTYPE_CODE_NVFP4
        } else if is_packed_int4 {
            if comp.map_or(false, |c| c.is_unsigned_int4) {
                DTYPE_CODE_U4_PACKED
            } else {
                DTYPE_CODE_I4_PACKED
            }
        } else {
            safetensors_dtype_to_code(&t.dtype)
        };
        let float_fmt = if is_nvfp4 || is_packed_int4 {
            None
        } else {
            FloatFormat::from_dtype_code(dtype_code)
        };

        {
            in_file
                .seek(SeekFrom::Start(data_base + t.data_start))
                .map_err(|e| format!("seek hash failed: {}", e))?;
            let mut rem = t.byte_len();
            let mut cur = data_base + t.data_start;
            while rem > 0 {
                let take = (rem as usize).min(hash_step);
                raw_buf.resize(take, 0u8);
                in_file
                    .read_exact(&mut raw_buf[..take])
                    .map_err(|e| format!("read hash failed: {}", e))?;
                orig_hasher.update(&raw_buf[..take]);
                if !can_quantize[orig_idx] {
                    recon_hasher.update(&raw_buf[..take]);
                }
                fadvise_dontneed_range(&in_file, cur, take as u64);
                cur += take as u64;
                rem -= take as u64;
            }
        }

        if !can_quantize[orig_idx] {
            if (t.byte_len() % 8) == 0 {
                deferred_always_native_aligned.push(orig_idx);
            } else {
                deferred_unaligned.push(orig_idx);
            }
            num_passthrough += 1;
            passthrough_names.push(t.name.clone());
            orig_idx += 1;
            continue;
        }

        let elem_w = if is_nvfp4 {
            1usize
        } else if let Some(ff) = float_fmt {
            ff.spec().byte_width
        } else {
            passthrough_elem_width(&t.dtype)
        };
        let geom = resolve_matrix_geometry_for_role(
            role,
            &t.shape,
            t.byte_len() as usize,
            elem_w,
            layout,
            is_nvfp4,
            is_packed_int4,
        );
        let (num_experts, m_rows, k_cols, row_bytes, total_rows) = (
            geom.num_experts,
            geom.m_rows,
            geom.k_cols,
            geom.row_bytes,
            geom.total_rows,
        );

        let raw_chunk_rows = if total_rows >= 16 && t.shape.len() >= 2 {
            budget.chunk_rows_for_shape(total_rows, row_bytes).max(1)
        } else {
            let cap_rows = (budget.target_chunk_bytes / row_bytes.max(1)).max(16);
            cap_rows.min(total_rows.max(1))
        };
        let chunk_rows =
            align_chunk_rows_for_role(role, m_rows as usize, total_rows, raw_chunk_rows);
        let num_chunks = total_rows.max(1).div_ceil(chunk_rows.max(1));
        let prefix = strip_weight_suffix(&t.name).to_string();
        let est_json_delta = 140 + prefix.len() * 2;
        let orig_bytes = t.byte_len() as usize;

        let tensor_start_file_pos = sink.pos();
        debug_assert_eq!(tensor_start_file_pos % 8, 0);

        let mut tier_mask = 0u8;
        let mut basis_flags = 0u8;
        let mut extra_transform_kind = 0u8;
        let mut extra_enc_variant = 0u8;
        let mut extra_residency_hint = 0u8;
        let mut extra_accuracy_mode = if opts.bitwise_strict || role.is_mandatory_exact_keep() {
            0
        } else {
            opts.accuracy_mode
        };
        let mut extra_desc_flags = 0u16;
        let mut extra_sign_seed_u64 = 0u64;
        let mut recon_already_hashed = false;
        let mut tensor_tops = TopsTierStats::default();
        let mut tensor_pa = 0u64;
        let mut tensor_pb = 0u64;
        let mut all_chunks_passthrough = true;
        let planes_data_start_rel: u64;
        let total_planes_len: usize;
        let tied_embed = tie_word_embeddings
            && role == TensorRole::EmbedOrTiedLmHead
            && is_tied_embed_source_tensor(&t.name);
        let comp_flags = comp.map_or(0, |c| c.desc_flags);
        let k_varying_companion = comp.map_or(false, |c| {
            c.qzeros_name.is_some()
                || c.g_idx_name.is_some()
                || c.weight_scale_inv_name.is_some()
                || c.weight_scale_name
                    .as_ref()
                    .and_then(|sn| global_tensors.get(sn))
                    .map_or(false, |st| {
                        st.shape.len() >= 2 && st.shape[st.shape.len() - 1] > 1
                    })
        });
        let allow_h64 = !k_varying_companion && !is_nvfp4 && !is_packed_int4;
        let (tensor_scale_s2, input_scale_f32) = resolve_companion_scalars(
            &shard.in_path,
            data_base,
            global_tensors,
            global_tensor_shards,
            comp,
        );
        let tensor_downstream_alpha = downstream_alphas.get(&t.name).copied().unwrap_or(1.0f32);
        let allow_comp_preswizzle = has_float_savings_headroom
            && role == TensorRole::LinearWeight2D
            && (comp_flags & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS)) != 0
            && matches!(
                dtype_code,
                DTYPE_CODE_U4_PACKED | DTYPE_CODE_I4_PACKED | DTYPE_CODE_NVFP4 | DTYPE_CODE_I8
            );
        let canon_gidx_order = if !opts.bitwise_strict
            && opts.accuracy_mode != 0
            && role == TensorRole::LinearWeight2D
            && dtype_code == DTYPE_CODE_U4_PACKED
            && m_rows >= 16
            && (m_rows % 16) == 0
            && k_cols >= 64
            && (k_cols % 64) == 0
        {
            try_load_canon_gidx_perm(
                &shard.in_path,
                &mut in_file,
                global_tensors,
                global_tensor_shards,
                comp,
                k_cols as usize,
            )?
        } else {
            None
        };
        let did_gidx_canon_perm = canon_gidx_order.is_some();

        if num_chunks <= 1 {
            read_normalized_rows(
                &mut in_file,
                data_base + t.data_start,
                t,
                layout,
                0,
                total_rows,
                &mut raw_buf,
            )?;
            if let Some(ref order) = canon_gidx_order {
                permute_u4_rows_by_order(
                    &mut raw_buf,
                    total_rows,
                    k_cols as usize,
                    order,
                    &mut canon_buf,
                );
            }
            let (mut planes_bytes, st, c_tmask, c_basis, chunk_desc, is_pt) =
                encode_for_safetensors_planes_ex(
                    &t.name,
                    dtype_code,
                    activation_dtype,
                    role,
                    &raw_buf,
                    total_rows as u32,
                    k_cols,
                    opts.accuracy_mode,
                    opts.bitwise_strict,
                    opts.disabled_dtypes_mask,
                    comp_flags,
                    allow_h64,
                    tied_embed,
                    tensor_scale_s2,
                    1.0,
                    input_scale_f32,
                    tensor_downstream_alpha,
                    allow_comp_preswizzle,
                )?;
            if did_gidx_canon_perm && !is_pt {
                stamp_gidx_canon_sorted_flag(&mut planes_bytes);
            }
            tier_mask = c_tmask;
            basis_flags = c_basis;
            extra_transform_kind = chunk_desc.transform_kind;
            extra_enc_variant = chunk_desc.encoding_variant;
            extra_residency_hint = chunk_desc.residency_hint;
            extra_accuracy_mode = chunk_desc.accuracy_mode;
            extra_desc_flags = chunk_desc.flags;
            extra_sign_seed_u64 = chunk_desc.sign_seed_u64;
            tensor_tops = st;
            let (pa_meas, pb_meas) = v3_payload_plane_a_and_b_bytes(&planes_bytes)
                .unwrap_or((planes_bytes.len() as u64, 0));
            tensor_pa = pa_meas;
            tensor_pb = pb_meas;
            total_planes_len = planes_bytes.len();
            planes_data_start_rel = tensor_start_file_pos - (8 + reserved_hdr_len as u64);

            let accept_cap = if allow_comp_preswizzle {
                orig_bytes.saturating_add(4096)
            } else {
                orig_bytes
            };
            if is_pt || (64 + total_planes_len + est_json_delta) >= accept_cap {
                if (orig_bytes % 8) == 0 {
                    stream_copy_raw_range(
                        &mut in_file,
                        data_base + t.data_start,
                        t.byte_len(),
                        &mut sink,
                        &mut copy_buf,
                    )?;
                    let rel_end = sink.pos() - (8 + reserved_hdr_len as u64);
                    pending_group_a.push(PendingEntry {
                        name: t.name.clone(),
                        dtype: t.dtype.clone(),
                        shape: t.shape.clone(),
                        data_start: planes_data_start_rel,
                        data_end: rel_end,
                    });
                } else {
                    deferred_unaligned.push(orig_idx);
                }
                num_passthrough += 1;
                passthrough_names.push(t.name.clone());
                stream_hash_tensor_for_recon(
                    &mut recon_hasher,
                    &mut in_file,
                    data_base + t.data_start,
                    t.byte_len(),
                    false,
                    is_nvfp4,
                    float_fmt,
                    &mut raw_buf,
                    &mut canon_buf,
                    hash_step,
                )?;
                orig_idx += 1;
                continue;
            }

            let mut desc = build_tensor_runtime_desc(
                t,
                &shard.in_path,
                data_base,
                global_tensors,
                global_tensor_shards,
                comp,
                role,
                dtype_code,
                activation_dtype,
                m_rows,
                k_cols,
                num_experts,
                tier_mask,
                basis_flags,
                opts,
                tie_word_embeddings,
                false,
                total_planes_len as u64,
                tensor_downstream_alpha,
            );
            desc.transform_kind = extra_transform_kind;
            desc.encoding_variant = extra_enc_variant;
            desc.accuracy_mode = extra_accuracy_mode;
            desc.sign_seed_u64 = extra_sign_seed_u64;
            if extra_residency_hint != 0 && role != TensorRole::MoeExpert3D {
                desc.residency_hint = extra_residency_hint;
            }
            desc.flags |= extra_desc_flags;
            if !opts.bitwise_strict
                && opts.accuracy_mode != 0
                && layout == PackLayout::Row
                && !did_gidx_canon_perm
            {
                let dcode = DtypeCode::from_u8(dtype_code).unwrap_or(DtypeCode::Other);
                let ne = if dcode.is_packed_4bit() {
                    raw_buf.len() * 2
                } else {
                    raw_buf.len() / dcode.elem_byte_width().max(1)
                };
                decode_tcas_v3_chunk_adapter(
                    dtype_code,
                    ne,
                    raw_buf.len(),
                    desc.sign_seed_u64,
                    &planes_bytes,
                    &mut canon_buf,
                )?;
                recon_hasher.update(&canon_buf);
                recon_already_hashed = true;
            }
            sink.write_bytes(&desc.to_bytes())?;
            sink.write_bytes(&planes_bytes)?;
            let rel_desc_start = planes_data_start_rel;
            let rel_planes_start = rel_desc_start + 64;
            let rel_planes_end = rel_planes_start + (total_planes_len as u64);
            pending_group_a.push(PendingEntry {
                name: format!("{}.lsi4_desc", prefix),
                dtype: "U8".to_string(),
                shape: vec![64],
                data_start: rel_desc_start,
                data_end: rel_planes_start,
            });
            pending_group_a.push(PendingEntry {
                name: format!("{}.lsi4_planes", prefix),
                dtype: "U8".to_string(),
                shape: vec![total_planes_len],
                data_start: rel_planes_start,
                data_end: rel_planes_end,
            });
            tensor_descs_json.push(desc_to_json_summary(&prefix, &desc));
        } else {
            let desc_file_pos = sink.pos();
            sink.write_bytes(&[0u8; 64])?;
            let mc_hdr_file_pos = sink.pos();
            let mc_hdr_len = 8 + num_chunks * 16;
            sink.write_bytes(&vec![0u8; mc_hdr_len])?;

            let mut mc_entries: Vec<(u64, u32, u32)> = Vec::with_capacity(num_chunks);
            let mut mc_recon_hasher = recon_hasher.clone();
            let track_mc_recon = !opts.bitwise_strict
                && opts.accuracy_mode != 0
                && layout == PackLayout::Row
                && !did_gidx_canon_perm;
            let mut cur_row = 0usize;
            for c_idx in 0..num_chunks {
                let r_take = (total_rows - cur_row).min(chunk_rows);
                read_normalized_rows(
                    &mut in_file,
                    data_base + t.data_start,
                    t,
                    layout,
                    cur_row,
                    r_take,
                    &mut raw_buf,
                )?;
                if let Some(ref order) = canon_gidx_order {
                    permute_u4_rows_by_order(
                        &mut raw_buf,
                        r_take,
                        k_cols as usize,
                        order,
                        &mut canon_buf,
                    );
                }
                let (mut planes_bytes, st, c_tmask, c_basis, chunk_desc, is_pt) =
                    encode_for_safetensors_planes_ex(
                        &t.name,
                        dtype_code,
                        activation_dtype,
                        role,
                        &raw_buf,
                        r_take as u32,
                        k_cols,
                        opts.accuracy_mode,
                        opts.bitwise_strict,
                        opts.disabled_dtypes_mask,
                        comp_flags,
                        allow_h64,
                        tied_embed,
                        tensor_scale_s2,
                        1.0,
                        input_scale_f32,
                        tensor_downstream_alpha,
                        allow_comp_preswizzle,
                    )?;
                if did_gidx_canon_perm && !is_pt {
                    stamp_gidx_canon_sorted_flag(&mut planes_bytes);
                }
                if track_mc_recon {
                    let dcode = DtypeCode::from_u8(dtype_code).unwrap_or(DtypeCode::Other);
                    let ne = if dcode.is_packed_4bit() {
                        raw_buf.len() * 2
                    } else {
                        raw_buf.len() / dcode.elem_byte_width().max(1)
                    };
                    decode_tcas_v3_chunk_adapter(
                        dtype_code,
                        ne,
                        raw_buf.len(),
                        chunk_desc.sign_seed_u64,
                        &planes_bytes,
                        &mut canon_buf,
                    )?;
                    mc_recon_hasher.update(&canon_buf);
                }
                tier_mask |= c_tmask;
                basis_flags = if c_idx == 0 {
                    c_basis
                } else if basis_flags != c_basis {
                    BasisFlags::Mixed as u8
                } else {
                    basis_flags
                };
                if chunk_desc.transform_kind != 0 {
                    extra_transform_kind = chunk_desc.transform_kind;
                }
                if chunk_desc.sign_seed_u64 != 0 {
                    extra_sign_seed_u64 = chunk_desc.sign_seed_u64;
                }
                if chunk_desc.encoding_variant != 0 {
                    extra_enc_variant = chunk_desc.encoding_variant;
                }
                if extra_residency_hint == 0 {
                    extra_residency_hint = chunk_desc.residency_hint;
                }
                extra_accuracy_mode = chunk_desc.accuracy_mode;
                extra_desc_flags |= chunk_desc.flags;
                tensor_tops.merge(&st);
                let (pa_meas, pb_meas) = v3_payload_plane_a_and_b_bytes(&planes_bytes)
                    .unwrap_or((planes_bytes.len() as u64, 0));
                tensor_pa += pa_meas;
                tensor_pb += pb_meas;
                if !is_pt {
                    all_chunks_passthrough = false;
                }
                let rel_chunk_off = sink.pos() - mc_hdr_file_pos;
                sink.write_bytes(&planes_bytes)?;
                mc_entries.push((rel_chunk_off, planes_bytes.len() as u32, r_take as u32));
                cur_row += r_take;
            }

            let end_file_pos = sink.pos();
            total_planes_len = (end_file_pos - mc_hdr_file_pos) as usize;

            let accept_cap = if allow_comp_preswizzle {
                orig_bytes.saturating_add(4096usize.saturating_mul(num_chunks.max(1)))
            } else {
                orig_bytes
            };
            if all_chunks_passthrough || (64 + total_planes_len + est_json_delta) >= accept_cap {
                sink.seek_to(tensor_start_file_pos)?;
                if (orig_bytes % 8) == 0 {
                    let rel_start = sink.pos() - (8 + reserved_hdr_len as u64);
                    stream_copy_raw_range(
                        &mut in_file,
                        data_base + t.data_start,
                        t.byte_len(),
                        &mut sink,
                        &mut copy_buf,
                    )?;
                    let rel_end = sink.pos() - (8 + reserved_hdr_len as u64);
                    pending_group_a.push(PendingEntry {
                        name: t.name.clone(),
                        dtype: t.dtype.clone(),
                        shape: t.shape.clone(),
                        data_start: rel_start,
                        data_end: rel_end,
                    });
                } else {
                    deferred_unaligned.push(orig_idx);
                }
                num_passthrough += 1;
                passthrough_names.push(t.name.clone());
                stream_hash_tensor_for_recon(
                    &mut recon_hasher,
                    &mut in_file,
                    data_base + t.data_start,
                    t.byte_len(),
                    false,
                    is_nvfp4,
                    float_fmt,
                    &mut raw_buf,
                    &mut canon_buf,
                    hash_step,
                )?;
                orig_idx += 1;
                continue;
            }

            let mut desc = build_tensor_runtime_desc(
                t,
                &shard.in_path,
                data_base,
                global_tensors,
                global_tensor_shards,
                comp,
                role,
                dtype_code,
                activation_dtype,
                m_rows,
                k_cols,
                num_experts,
                tier_mask,
                basis_flags,
                opts,
                tie_word_embeddings,
                true,
                total_planes_len as u64,
                tensor_downstream_alpha,
            );
            desc.transform_kind = extra_transform_kind;
            desc.encoding_variant = extra_enc_variant;
            desc.accuracy_mode = extra_accuracy_mode;
            desc.sign_seed_u64 = extra_sign_seed_u64;
            if extra_residency_hint != 0 && role != TensorRole::MoeExpert3D {
                desc.residency_hint = extra_residency_hint;
            }
            desc.flags |= extra_desc_flags;
            if track_mc_recon {
                recon_hasher = mc_recon_hasher;
                recon_already_hashed = true;
            }
            sink.seek_to(desc_file_pos)?;
            sink.write_bytes(&desc.to_bytes())?;
            let mut mc_buf = Vec::with_capacity(mc_hdr_len);
            mc_buf.extend_from_slice(&MULTI_CHUNK_MAGIC.to_le_bytes());
            mc_buf.extend_from_slice(&(num_chunks as u32).to_le_bytes());
            for &(off, blen, rows_c) in &mc_entries {
                mc_buf.extend_from_slice(&off.to_le_bytes());
                mc_buf.extend_from_slice(&blen.to_le_bytes());
                mc_buf.extend_from_slice(&rows_c.to_le_bytes());
            }
            sink.write_bytes(&mc_buf)?;
            sink.seek_to(end_file_pos)?;

            let rel_desc_start = desc_file_pos - (8 + reserved_hdr_len as u64);
            let rel_planes_start = rel_desc_start + 64;
            let rel_planes_end = rel_planes_start + (total_planes_len as u64);
            pending_group_a.push(PendingEntry {
                name: format!("{}.lsi4_desc", prefix),
                dtype: "U8".to_string(),
                shape: vec![64],
                data_start: rel_desc_start,
                data_end: rel_planes_start,
            });
            pending_group_a.push(PendingEntry {
                name: format!("{}.lsi4_planes", prefix),
                dtype: "U8".to_string(),
                shape: vec![total_planes_len],
                data_start: rel_planes_start,
                data_end: rel_planes_end,
            });
            tensor_descs_json.push(desc_to_json_summary(&prefix, &desc));
        }

        if !recon_already_hashed {
            stream_hash_tensor_for_recon(
                &mut recon_hasher,
                &mut in_file,
                data_base + t.data_start,
                t.byte_len(),
                !opts.bitwise_strict,
                is_nvfp4,
                float_fmt,
                &mut raw_buf,
                &mut canon_buf,
                hash_step,
            )?;
        }
        num_quantized += 1;
        converted_prefixes.push(prefix.clone());
        tensor_specs.insert(
            prefix.clone(),
            TensorSpecRecord {
                orig_name: t.name.clone(),
                orig_dtype: t.dtype.clone(),
                orig_shape: t.shape.clone(),
                orig_idx,
                pack_layout: layout,
            },
        );
        if let Some(c) = comp {
            companion_bindings.insert(prefix, companion_binding_json(c, layout));
        }
        tops_tiers.merge(&tensor_tops);
        if role == TensorRole::MoeExpert3D {
            cpu_cold_moe_bytes += total_planes_len as u64;
            host_plane_b_bytes += total_planes_len as u64;
        } else {
            vram_plane_a_bytes += tensor_pa;
            host_plane_b_bytes += tensor_pb;
        }
        orig_idx += 1;
    }

    for idx in deferred_always_native_aligned {
        let t = &tensors[idx];
        let rel_start = sink.pos() - (8 + reserved_hdr_len as u64);
        stream_copy_raw_range(
            &mut in_file,
            data_base + t.data_start,
            t.byte_len(),
            &mut sink,
            &mut copy_buf,
        )?;
        let rel_end = sink.pos() - (8 + reserved_hdr_len as u64);
        pending_group_a.push(PendingEntry {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            data_start: rel_start,
            data_end: rel_end,
        });
    }
    for idx in deferred_unaligned {
        let t = &tensors[idx];
        let rel_start = sink.pos() - (8 + reserved_hdr_len as u64);
        stream_copy_raw_range(
            &mut in_file,
            data_base + t.data_start,
            t.byte_len(),
            &mut sink,
            &mut copy_buf,
        )?;
        let rel_end = sink.pos() - (8 + reserved_hdr_len as u64);
        pending_group_a.push(PendingEntry {
            name: t.name.clone(),
            dtype: t.dtype.clone(),
            shape: t.shape.clone(),
            data_start: rel_start,
            data_end: rel_end,
        });
    }

    let payload_written = sink.pos() - (8 + reserved_hdr_len as u64);
    let orig_sha_arr: [u8; 32] = orig_hasher.finalize().into();
    let recon_sha_arr: [u8; 32] = recon_hasher.finalize().into();
    let orig_sha_hex = hex_encode(&orig_sha_arr);
    let recon_sha_hex = hex_encode(&recon_sha_arr);

    let mut hdr_map = serde_json::Map::new();
    let mut meta_map = serde_json::Map::new();
    let mut orig_meta_keys: Vec<String> = Vec::new();
    if let Some(Value::Object(om)) = &orig_metadata {
        for (k, v) in om {
            orig_meta_keys.push(k.clone());
            meta_map.insert(k.clone(), v.clone());
        }
    }
    if num_quantized > 0 {
        meta_map.insert(
            "lsi4_format_version".to_string(),
            Value::String("0.3".to_string()),
        );
        meta_map.insert(
            "lsi4_disabled_dtypes_mask".to_string(),
            Value::String(opts.disabled_dtypes_mask.to_string()),
        );
        meta_map.insert(
            "lsi4_accuracy_mode".to_string(),
            Value::String(
                if opts.bitwise_strict {
                    0
                } else {
                    opts.accuracy_mode
                }
                .to_string(),
            ),
        );
        meta_map.insert(
            "lsi4_bitwise_strict".to_string(),
            Value::String(if opts.bitwise_strict { "1" } else { "0" }.to_string()),
        );
        meta_map.insert(
            "lsi4_orig_shard_sha256".to_string(),
            Value::String(orig_sha_hex.clone()),
        );
        meta_map.insert(
            "lsi4_recon_expected_sha256".to_string(),
            Value::String(recon_sha_hex.clone()),
        );
        meta_map.insert(
            "lsi4_orig_metadata_keys".to_string(),
            Value::String(serde_json::to_string(&orig_meta_keys).unwrap()),
        );
        meta_map.insert(
            "lsi4_orig_tensor_order".to_string(),
            Value::String(serde_json::to_string(&orig_tensor_order).unwrap()),
        );
        meta_map.insert(
            "lsi4_tensor_specs".to_string(),
            Value::String(serde_json::to_string(&tensor_specs).unwrap()),
        );
        if let Some(ref s) = orig_hdr_utf8_str {
            meta_map.insert("lsi4_orig_header_utf8".to_string(), Value::String(s.clone()));
        }
    }
    if !meta_map.is_empty() {
        hdr_map.insert("__metadata__".to_string(), Value::Object(meta_map));
    }
    for e in &pending_group_a {
        let mut obj = serde_json::Map::new();
        obj.insert("dtype".to_string(), Value::String(e.dtype.clone()));
        obj.insert(
            "shape".to_string(),
            Value::Array(
                e.shape
                    .iter()
                    .map(|&d| Value::Number((d as u64).into()))
                    .collect(),
            ),
        );
        obj.insert(
            "data_offsets".to_string(),
            Value::Array(vec![
                Value::Number(e.data_start.into()),
                Value::Number(e.data_end.into()),
            ]),
        );
        hdr_map.insert(e.name.clone(), Value::Object(obj));
    }

    let mut new_hdr_bytes =
        serde_json::to_vec(&Value::Object(hdr_map)).map_err(|e| e.to_string())?;
    let mut file = sink.into_file()?;

    let final_shard_bytes: u64;
    if num_quantized == 0 {
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        in_file
            .seek(SeekFrom::Start(0))
            .map_err(|e| e.to_string())?;
        let mut b = vec![0u8; 4 * 1024 * 1024];
        let mut rem = orig_shard_bytes;
        while rem > 0 {
            let step = (rem as usize).min(b.len());
            in_file
                .read_exact(&mut b[..step])
                .map_err(|e| e.to_string())?;
            file.write_all(&b[..step]).map_err(|e| e.to_string())?;
            rem -= step as u64;
        }
        file.set_len(orig_shard_bytes).map_err(|e| e.to_string())?;
        final_shard_bytes = orig_shard_bytes;
        pending_group_a.clear();
        for t in &tensors {
            pending_group_a.push(PendingEntry {
                name: t.name.clone(),
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                data_start: t.data_start,
                data_end: t.data_end,
            });
        }
    } else if new_hdr_bytes.len() <= reserved_hdr_len
        && if opts.bitwise_strict {
            (8 + (reserved_hdr_len as u64) + payload_written) <= orig_shard_bytes
        } else {
            (8 + (reserved_hdr_len as u64) + payload_written) < orig_shard_bytes
        }
    {
        new_hdr_bytes.resize(reserved_hdr_len, b' ');
        file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
        file.write_all(&(reserved_hdr_len as u64).to_le_bytes())
            .map_err(|e| e.to_string())?;
        file.write_all(&new_hdr_bytes).map_err(|e| e.to_string())?;
        final_shard_bytes = 8 + (reserved_hdr_len as u64) + payload_written;
        file.set_len(final_shard_bytes).map_err(|e| e.to_string())?;
    } else {
        let min_hdr_len = new_hdr_bytes.len() + pad8(new_hdr_bytes.len());
        if if opts.bitwise_strict {
            (8 + (min_hdr_len as u64) + payload_written) <= orig_shard_bytes
        } else {
            (8 + (min_hdr_len as u64) + payload_written) < orig_shard_bytes
        } {
            new_hdr_bytes.resize(min_hdr_len, b' ');
            shift_file_payload_in_place(
                &mut file,
                8 + (reserved_hdr_len as u64),
                8 + (min_hdr_len as u64),
                payload_written,
            )?;
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            file.write_all(&(min_hdr_len as u64).to_le_bytes())
                .map_err(|e| e.to_string())?;
            file.write_all(&new_hdr_bytes).map_err(|e| e.to_string())?;
            final_shard_bytes = 8 + (min_hdr_len as u64) + payload_written;
            file.set_len(final_shard_bytes).map_err(|e| e.to_string())?;
        } else {
            file.seek(SeekFrom::Start(0)).map_err(|e| e.to_string())?;
            in_file
                .seek(SeekFrom::Start(0))
                .map_err(|e| e.to_string())?;
            let mut b = vec![0u8; 4 * 1024 * 1024];
            let mut rem = orig_shard_bytes;
            while rem > 0 {
                let step = (rem as usize).min(b.len());
                in_file
                    .read_exact(&mut b[..step])
                    .map_err(|e| e.to_string())?;
                file.write_all(&b[..step]).map_err(|e| e.to_string())?;
                rem -= step as u64;
            }
            file.set_len(orig_shard_bytes).map_err(|e| e.to_string())?;
            final_shard_bytes = orig_shard_bytes;
            num_quantized = 0;
            num_passthrough = tensors.len();
            converted_prefixes.clear();
            tensor_descs_json.clear();
            companion_bindings.clear();
            tops_tiers = TopsTierStats::default();
            vram_plane_a_bytes = 0;
            host_plane_b_bytes = 0;
            cpu_cold_moe_bytes = 0;
            passthrough_names = tensors.iter().map(|t| t.name.clone()).collect();
            pending_group_a.clear();
            for t in &tensors {
                pending_group_a.push(PendingEntry {
                    name: t.name.clone(),
                    dtype: t.dtype.clone(),
                    shape: t.shape.clone(),
                    data_start: t.data_start,
                    data_end: t.data_end,
                });
            }
        }
    }

    if final_shard_bytes > orig_shard_bytes {
        return Err(format!(
            "shard size invariant violated on '{}': {} > {}",
            shard.rel_name, final_shard_bytes, orig_shard_bytes
        ));
    }

    let new_weight_map_entries = pending_group_a
        .iter()
        .map(|e| (e.name.clone(), shard.rel_name.clone()))
        .collect();

    Ok(ShardQuantOutput {
        summary: ShardSummary {
            input_shard: shard.rel_name.clone(),
            output_safetensors: Some(out_path.to_string_lossy().to_string()),
            output_lsi4: None,
            orig_bytes: orig_shard_bytes,
            out_safetensors_bytes: Some(final_shard_bytes),
            out_lsi4_bytes: None,
            num_tensors_total: tensors.len(),
            num_tensors_quantized: num_quantized,
            num_tensors_passthrough: num_passthrough,
            orig_sha256: orig_sha_hex,
            recon_expected_sha256: recon_sha_hex,
            size_le_native: final_shard_bytes <= orig_shard_bytes,
        },
        new_weight_map_entries,
        converted_prefixes,
        passthrough_names,
        companion_bindings,
        tensor_descs_json,
        vram_plane_a_bytes,
        host_plane_b_bytes,
        cpu_cold_moe_bytes,
        tops_tiers,
        new_tensor_total_bytes: payload_written,
    })
}

/// Discover `.safetensors` shards (via `model.safetensors.index.json` or sorted directory scan),
/// `config.json`, and non-weight sidecar files (`tokenizer.json`, `chat_template.jinja`, etc.) inside `input_path`.
///
/// Used by: `quantize_model_streaming`.
/// Calls: `fs::read_to_string`, `fs::read_dir`, `serde_json::from_str`.
#[allow(clippy::type_complexity)]
fn discover_shards_and_sidecars(
    input_path: &Path,
) -> Result<(bool, Vec<ShardIoSpec>, Option<Value>, Option<Value>, Vec<PathBuf>), String> {
    if input_path.is_file() {
        let fname = input_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("model.safetensors")
            .to_string();
        return Ok((
            false,
            vec![ShardIoSpec {
                rel_name: fname,
                in_path: input_path.to_path_buf(),
            }],
            None,
            None,
            Vec::new(),
        ));
    }
    if !input_path.is_dir() {
        return Err(format!(
            "input path '{}' does not exist",
            input_path.display()
        ));
    }

    let cfg_path = input_path.join("config.json");
    let config_json = if cfg_path.is_file() {
        let s = fs::read_to_string(&cfg_path)
            .map_err(|e| format!("failed reading config.json: {}", e))?;
        Some(
            serde_json::from_str::<Value>(&s)
                .map_err(|e| format!("invalid config.json: {}", e))?,
        )
    } else {
        None
    };

    let idx_path = input_path.join("model.safetensors.index.json");
    let orig_index_json = if idx_path.is_file() {
        let s = fs::read_to_string(&idx_path)
            .map_err(|e| format!("failed reading model.safetensors.index.json: {}", e))?;
        Some(
            serde_json::from_str::<Value>(&s)
                .map_err(|e| format!("invalid index.json: {}", e))?,
        )
    } else {
        None
    };

    let mut shard_names_set = HashSet::new();
    let mut shard_names = Vec::new();
    if let Some(Value::Object(idx_obj)) = &orig_index_json {
        if let Some(Value::Object(wm)) = idx_obj.get("weight_map") {
            for v in wm.values() {
                if let Some(sf) = v.as_str() {
                    if shard_names_set.insert(sf.to_string()) {
                        shard_names.push(sf.to_string());
                    }
                }
            }
        }
    }
    shard_names.sort();

    if shard_names.is_empty() {
        let rd = fs::read_dir(input_path)
            .map_err(|e| format!("failed reading dir '{}': {}", input_path.display(), e))?;
        for ent in rd.flatten() {
            let p = ent.path();
            if p.is_file() && p.extension().and_then(|s| s.to_str()) == Some("safetensors") {
                if let Some(n) = p.file_name().and_then(|s| s.to_str()) {
                    shard_names.push(n.to_string());
                }
            }
        }
        shard_names.sort();
    }
    if shard_names.is_empty() {
        return Err(format!(
            "no .safetensors shards found in '{}'",
            input_path.display()
        ));
    }

    let shards: Vec<ShardIoSpec> = shard_names
        .into_iter()
        .map(|rel| ShardIoSpec {
            in_path: input_path.join(&rel),
            rel_name: rel,
        })
        .collect();

    let mut sidecars = Vec::new();
    let rd = fs::read_dir(input_path)
        .map_err(|e| format!("failed reading dir '{}': {}", input_path.display(), e))?;
    for ent in rd.flatten() {
        let p = ent.path();
        if !p.is_file() {
            continue;
        }
        let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
        if name == "config.json"
            || name == "model.safetensors.index.json"
            || name == "model.lsi4.index.json"
            || name.ends_with(".safetensors")
            || name.ends_with(".lsi4")
            || name.starts_with('.')
        {
            continue;
        }
        sidecars.push(p);
    }

    Ok((true, shards, config_json, orig_index_json, sidecars))
}

// ============================================================================
// Stage 3: Full Out-of-Core Multi-Shard Checkpoint Packager
// ============================================================================

/// Stream-package a single `.safetensors` file or multi-shard HuggingFace checkpoint directory into
/// `--format safetensors|lsi4|both` under bounded `MemBudget` host RAM (`--max-memory`).
///
/// Exactness:
/// - Raises `RLIMIT_NOFILE >= 4096` before scanning cross-shard headers one file at a time so `200+`-shard
///   models never exhaust file descriptors and cross-shard companion tensors bind deterministically.
/// - Relocates any upstream `"quantization_config"` and `"compression_config"` inside
///   `quantization_config.{upstream_quantization_config, upstream_compression_config}` in `config.json`
///   and records `orig_config_json` verbatim in `model.lsi4.index.json` for lossless `dequantize_auto` restoration.
///
/// Used by: `crate::cli::commands_quantize::run_quantize_model`, `crate::model_packager`, and integration tests.
/// Calls: `ensure_rlimit_nofile_4096`, `MemBudget::resolve`, `discover_shards_and_sidecars`,
/// `read_safetensors_header_from_file`, `detect_all_companions`, `quantize_shard_to_safetensors`,
/// `quantize_safetensors_streaming_v3`, `disabled_dtypes_names`, `compute_dir_model_hashes`, `read_proc_self_rss_kib`.
pub fn quantize_model_streaming(opts: &QuantizeModelOpts) -> Result<QuantizeModelSummary, String> {
    quantize_model_streaming_with_options(opts, false, None)
}

/// Out-of-core checkpoint packager with optional offline roofline `Passthrough` (`--roofline-passthrough`).
///
/// When `roofline_passthrough && !opts.bitwise_strict`, dense `LinearWeight2D` `FP32` tensors remain
/// verbatim native `.weight` `Passthrough` (`0` `.lsi4_desc` metadata overhead) while
/// `EmbedOrTiedLmHead` (`lm_head`) still encodes into 2-Plane `ExactFunnel` so the checkpoint stays
/// strictly smaller and faster than native `FP32` across both HIP and Vulkan backends.
///
/// Used by: `quantize_model_streaming`, `crate::cli::commands_quantize::run_quantize_model`.
/// Calls: `quantize_model_streaming_with_options`.
pub fn quantize_model_streaming_with_roofline(
    opts: &QuantizeModelOpts,
    roofline_passthrough: bool,
) -> Result<QuantizeModelSummary, String> {
    quantize_model_streaming_with_options(opts, roofline_passthrough, None)
}

/// Out-of-core checkpoint packager with explicit offline roofline `Passthrough` and optional
/// worker-thread override (`--threads <N>`), executing inside a scoped RAM- and CPU-bounded `rayon`
/// thread pool (`<= 80%` CPU threads and strictly within `MemBudget`).
///
/// Used by: `quantize_model_streaming`, `quantize_model_streaming_with_roofline`,
/// `crate::cli::commands_quantize::run_quantize_model`, and determinism unit tests.
/// Calls: `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`,
/// `quantize_shard_to_safetensors`, `quantize_safetensors_streaming_v3_inner`.
pub fn quantize_model_streaming_with_options(
    opts: &QuantizeModelOpts,
    roofline_passthrough: bool,
    threads_override: Option<usize>,
) -> Result<QuantizeModelSummary, String> {
    if !opts.bitwise_strict && AccuracyMode::from_u8(opts.accuracy_mode).is_none() {
        return Err(format!(
            "unsupported accuracy_mode {} (only lossless modes 0=strict and 1=bh7/compact are supported)",
            opts.accuracy_mode
        ));
    }
    let t0 = Instant::now();
    let rlimit_nofile = ensure_rlimit_nofile_4096();
    let budget = MemBudget::resolve_with_threads(&opts.mem_max, threads_override)?;
    budget.install_in_pool(|| {
        quantize_model_streaming_inner(opts, roofline_passthrough, &budget, rlimit_nofile, t0)
    })?
}

fn quantize_model_streaming_inner(
    opts: &QuantizeModelOpts,
    roofline_passthrough: bool,
    budget: &MemBudget,
    rlimit_nofile: u64,
    t0: Instant,
) -> Result<QuantizeModelSummary, String> {

    let in_path = Path::new(&opts.input);
    let out_path = Path::new(&opts.output);
    let (is_dir_input, shards, config_json, orig_index_json, sidecars) =
        discover_shards_and_sidecars(in_path)?;

    let single_file_out = !is_dir_input
        && (opts.output == "-"
            || out_path
                .extension()
                .and_then(|s| s.to_str())
                .map_or(false, |ext| ext == "safetensors" || ext == "lsi4"));
    if !single_file_out {
        fs::create_dir_all(out_path).map_err(|e| {
            format!(
                "failed creating output dir '{}': {}",
                out_path.display(),
                e
            )
        })?;
    } else if let Some(parent) = out_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).ok();
        }
    }

    let mut global_tensors: HashMap<String, TensorMeta> = HashMap::new();
    let mut global_tensor_vec: Vec<TensorMeta> = Vec::new();
    let mut global_tensor_shards: HashMap<String, (PathBuf, u64)> = HashMap::new();
    for s in &shards {
        let (hlen, _, ts, _) = read_safetensors_header_from_file(&s.in_path)?;
        let db = 8u64 + (hlen as u64);
        for t in ts {
            global_tensor_shards.insert(t.name.clone(), (s.in_path.clone(), db));
            global_tensors.insert(t.name.clone(), t.clone());
            global_tensor_vec.push(t);
        }
    }
    let global_companions = detect_all_companions(&global_tensor_vec, config_json.as_ref());
    let checkpoint_act_dtype =
        detect_checkpoint_activation_dtype(&global_tensor_vec, config_json.as_ref());
    let tie_word_embeddings =
        detect_tie_word_embeddings(global_tensors.keys().map(|s| s.as_str()), config_json.as_ref());
    let downstream_alphas = compute_checkpoint_downstream_alphas(
        &global_tensor_vec,
        &global_tensor_shards,
        None,
        config_json.as_ref(),
        tie_word_embeddings,
    );

    let mut shard_summaries = Vec::with_capacity(shards.len());
    let mut weight_map = serde_json::Map::new();
    let mut modules_to_not_convert_set: HashSet<String> = HashSet::new();
    let mut all_companion_bindings: BTreeMap<String, Value> = BTreeMap::new();
    let mut all_tensor_descs = Vec::new();
    let mut total_tops = TopsTierStats::default();
    let mut vram_pa_tot = 0u64;
    let mut host_pb_tot = 0u64;
    let mut cpu_cold_moe_tot = 0u64;
    let mut num_tensors_total = 0usize;
    let mut num_tensors_quantized = 0usize;
    let mut num_tensors_passthrough = 0usize;
    let mut orig_total_bytes = 0u64;
    let mut output_total_bytes = 0u64;
    let mut all_shards_le_native = true;
    let mut new_tensor_payload_total = 0u64;
    let mut shard_shas = Vec::new();

    for s in &shards {
        let in_str = s.in_path.to_str().ok_or("invalid input shard path")?;
        let st_out_path_opt = match opts.format {
            ModelOutputFormat::Safetensors | ModelOutputFormat::Both => {
                if single_file_out
                    && out_path.extension().and_then(|x| x.to_str()) == Some("safetensors")
                {
                    Some(out_path.to_path_buf())
                } else {
                    Some(out_path.join(&s.rel_name))
                }
            }
            ModelOutputFormat::Lsi4 => None,
        };
        let lsi4_out_path_opt = match opts.format {
            ModelOutputFormat::Lsi4 | ModelOutputFormat::Both => {
                if single_file_out
                    && (opts.output == "-"
                        || out_path.extension().and_then(|x| x.to_str()) == Some("lsi4"))
                {
                    Some(out_path.to_path_buf())
                } else {
                    let stem = Path::new(&s.rel_name)
                        .file_stem()
                        .and_then(|x| x.to_str())
                        .unwrap_or("model");
                    Some(out_path.join(format!("{}.lsi4", stem)))
                }
            }
            ModelOutputFormat::Safetensors => None,
        };

        let mut shard_sum_opt: Option<ShardSummary> = None;

        if let Some(ref st_out) = st_out_path_opt {
            let res = quantize_shard_to_safetensors(
                s,
                st_out,
                opts,
                roofline_passthrough,
                &budget,
                &global_tensors,
                &global_tensor_shards,
                &global_companions,
                &downstream_alphas,
                config_json.as_ref(),
                tie_word_embeddings,
                checkpoint_act_dtype,
            )?;
            for (k, v) in res.new_weight_map_entries {
                weight_map.insert(k, Value::String(v));
            }
            for nm in res.passthrough_names {
                if !is_companion_tensor_name(&nm) {
                    modules_to_not_convert_set.insert(strip_weight_suffix(&nm).to_string());
                }
            }
            for (k, v) in res.companion_bindings {
                all_companion_bindings.insert(k, v);
            }
            all_tensor_descs.extend(res.tensor_descs_json);
            total_tops.merge(&res.tops_tiers);
            vram_pa_tot += res.vram_plane_a_bytes;
            host_pb_tot += res.host_plane_b_bytes;
            cpu_cold_moe_tot += res.cpu_cold_moe_bytes;
            new_tensor_payload_total += res.new_tensor_total_bytes;
            shard_sum_opt = Some(res.summary);
        }

        if let Some(ref lsi4_out) = lsi4_out_path_opt {
            let v3_opts = Lsi4V3StreamOpts {
                mem_max: budget.spec.clone(),
                vram_max: opts.vram_max.clone(),
                bitwise_strict: opts.bitwise_strict,
                accuracy_mode: opts.accuracy_mode,
                disabled_dtypes_mask: opts.disabled_dtypes_mask,
                max_tensors: opts.max_tensors,
            };
            let lsi4_str = lsi4_out.to_str().ok_or("invalid output lsi4 path")?;
            let qsum = quantize_safetensors_streaming_v3_inner(in_str, lsi4_str, &v3_opts, budget)?;
            let orig_sz = fs::metadata(&s.in_path)
                .map(|m| m.len())
                .unwrap_or(qsum.input_safetensors_bytes);
            if let Some(ref mut sm) = shard_sum_opt {
                sm.output_lsi4 = Some(lsi4_str.to_string());
                sm.out_lsi4_bytes = Some(qsum.output_lsi4_bytes);
            } else {
                total_tops.merge(&qsum.tops_tiers);
                vram_pa_tot += qsum.vram_plane_a_bytes;
                host_pb_tot += qsum.host_plane_b_bytes;
                shard_sum_opt = Some(ShardSummary {
                    input_shard: s.rel_name.clone(),
                    output_safetensors: None,
                    output_lsi4: Some(lsi4_str.to_string()),
                    orig_bytes: orig_sz,
                    out_safetensors_bytes: None,
                    out_lsi4_bytes: Some(qsum.output_lsi4_bytes),
                    num_tensors_total: qsum.num_tensors_encoded,
                    num_tensors_quantized: qsum.num_tensors_encoded,
                    num_tensors_passthrough: 0,
                    orig_sha256: qsum.orig_safetensors_sha256,
                    recon_expected_sha256: qsum.recon_expected_sha256,
                    size_le_native: qsum.output_lsi4_bytes <= orig_sz,
                });
            }
        }

        let sm = shard_sum_opt.unwrap();
        num_tensors_total += sm.num_tensors_total;
        num_tensors_quantized += sm.num_tensors_quantized;
        num_tensors_passthrough += sm.num_tensors_passthrough;
        orig_total_bytes += sm.orig_bytes;
        output_total_bytes += match opts.format {
            ModelOutputFormat::Safetensors => sm.out_safetensors_bytes.unwrap_or(0),
            ModelOutputFormat::Lsi4 => sm.out_lsi4_bytes.unwrap_or(0),
            ModelOutputFormat::Both => sm.out_safetensors_bytes.unwrap_or(0),
        };
        if !sm.size_le_native {
            all_shards_le_native = false;
        }
        shard_shas.push((
            sm.input_shard.clone(),
            sm.orig_sha256.clone(),
            sm.recon_expected_sha256.clone(),
        ));
        shard_summaries.push(sm);
    }

    if opts.format == ModelOutputFormat::Lsi4 {
        for (wname, c) in &global_companions {
            if let Some(tmeta) = global_tensors.get(wname) {
                let layout =
                    detect_pack_layout(tmeta, Some(c), &global_tensors, config_json.as_ref());
                let prefix = strip_weight_suffix(wname).to_string();
                all_companion_bindings.insert(prefix, companion_binding_json(c, layout));
            }
        }
    }

    let disabled_list = disabled_dtypes_names(opts.disabled_dtypes_mask);
    let eff_model_acc = if opts.bitwise_strict {
        AccuracyMode::StrictBitwise
    } else {
        AccuracyMode::from_u8(opts.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise)
    };
    let act_dtype_name = canonical_activation_dtype_name(checkpoint_act_dtype);
    let primary_w_dtype = global_tensor_vec
        .iter()
        .find(|t| !is_companion_tensor_name(&t.name) && t.shape.len() >= 2)
        .map(|t| {
            let c = global_companions.get(&t.name);
            if c.map_or(false, |ci| ci.is_nvfp4) {
                DTYPE_CODE_NVFP4
            } else if c.map_or(false, |ci| ci.is_packed_int4) {
                if c.map_or(false, |ci| ci.is_unsigned_int4) {
                    DTYPE_CODE_U4_PACKED
                } else {
                    DTYPE_CODE_I4_PACKED
                }
            } else {
                safetensors_dtype_to_code(&t.dtype)
            }
        })
        .unwrap_or(checkpoint_act_dtype);
    let checkpoint_prec_tier = RuntimeIntPrecisionTier::select(primary_w_dtype, checkpoint_act_dtype);
    let prec_tier_str = match checkpoint_prec_tier {
        RuntimeIntPrecisionTier::W8A8Int32Int64 => "w8a8_int32_int64",
        RuntimeIntPrecisionTier::Bfp16StickyInt64 => "bfp16_sticky_int64",
        RuntimeIntPrecisionTier::Bfp24StickyInt128 => "bfp24_sticky_int128",
    };

    let (model_hash_crc32c, model_sha256) = if !single_file_out {
        for sc in &sidecars {
            if let Some(name) = sc.file_name() {
                fs::copy(sc, out_path.join(name))
                    .map_err(|e| format!("failed copying sidecar '{}': {}", sc.display(), e))?;
            }
        }
        let mut mod_not_conv: Vec<String> = modules_to_not_convert_set.into_iter().collect();
        mod_not_conv.sort();

        if let Some(ref cfg_val) = config_json {
            let mut new_cfg = cfg_val.clone();
            if let Value::Object(ref mut m) = new_cfg {
                let upstream_qc = m.remove("quantization_config");
                let upstream_cc = m.remove("compression_config");
                let mut lsi4_qc = serde_json::Map::new();
                lsi4_qc.insert("quant_method".to_string(), Value::String("lsi4".to_string()));
                lsi4_qc.insert(
                    "format_version".to_string(),
                    Value::String("0.3".to_string()),
                );
                lsi4_qc.insert(
                    "accuracy_mode".to_string(),
                    Value::String(eff_model_acc.as_str().to_string()),
                );
                lsi4_qc.insert("lossless".to_string(), Value::Bool(true));
                lsi4_qc.insert(
                    "activation_dtype".to_string(),
                    Value::String(act_dtype_name.to_string()),
                );
                lsi4_qc.insert(
                    "activation_dtype_code".to_string(),
                    Value::Number(checkpoint_act_dtype.into()),
                );
                lsi4_qc.insert(
                    "runtime_precision_tier".to_string(),
                    Value::String(prec_tier_str.to_string()),
                );
                lsi4_qc.insert(
                    "bitwise_strict".to_string(),
                    Value::Bool(opts.bitwise_strict),
                );
                lsi4_qc.insert(
                    "disabled_dtypes".to_string(),
                    Value::Array(
                        disabled_list
                            .iter()
                            .map(|s| Value::String(s.clone()))
                            .collect(),
                    ),
                );
                lsi4_qc.insert(
                    "disabled_dtypes_mask".to_string(),
                    Value::Number(opts.disabled_dtypes_mask.into()),
                );
                lsi4_qc.insert(
                    "modules_to_not_convert".to_string(),
                    Value::Array(
                        mod_not_conv
                            .iter()
                            .map(|s| Value::String(s.clone()))
                            .collect(),
                    ),
                );
                if let Some(up) = upstream_qc {
                    lsi4_qc.insert("upstream_quantization_config".to_string(), up);
                }
                if let Some(cc) = upstream_cc {
                    lsi4_qc.insert("upstream_compression_config".to_string(), cc);
                }
                m.insert("quantization_config".to_string(), Value::Object(lsi4_qc));
            }
            let cfg_txt = serde_json::to_string_pretty(&new_cfg).unwrap();
            fs::write(out_path.join("config.json"), cfg_txt)
                .map_err(|e| format!("failed writing config.json: {}", e))?;
        }

        if (orig_index_json.is_some() || shards.len() > 1)
            && matches!(
                opts.format,
                ModelOutputFormat::Safetensors | ModelOutputFormat::Both
            )
        {
            let mut idx_map = serde_json::Map::new();
            idx_map.insert(
                "metadata".to_string(),
                json!({ "total_size": new_tensor_payload_total }),
            );
            idx_map.insert("weight_map".to_string(), Value::Object(weight_map));
            let idx_txt = serde_json::to_string_pretty(&Value::Object(idx_map)).unwrap();
            fs::write(out_path.join("model.safetensors.index.json"), idx_txt)
                .map_err(|e| format!("failed writing model.safetensors.index.json: {}", e))?;
        }

        let (mcrc, msha) = compute_dir_model_hashes(out_path, &shard_shas);
        let lsi4_idx = json!({
            "format_version": "0.3",
            "quant_method": "lsi4",
            "model_hash_crc32c": mcrc,
            "model_sha256": msha,
            "disabled_dtypes": disabled_list,
            "disabled_dtypes_mask": opts.disabled_dtypes_mask,
            "accuracy_mode": eff_model_acc.as_str(),
            "accuracy_mode_code": eff_model_acc as u8,
            "lossless": true,
            "activation_dtype": act_dtype_name,
            "activation_dtype_code": checkpoint_act_dtype,
            "runtime_precision_tier": prec_tier_str,
            "bitwise_strict": opts.bitwise_strict,
            "max_memory": budget.spec,
            "mem_max": budget.spec,
            "vram_max": opts.vram_max,
            "residency_budget": {
                "vram_plane_a_bytes": vram_pa_tot,
                "host_plane_b_bytes": host_pb_tot,
                "cpu_cold_moe_bytes": cpu_cold_moe_tot,
            },
            "orig_config_json": config_json,
            "orig_safetensors_index_json": orig_index_json,
            "shards": shard_summaries,
            "companion_bindings": all_companion_bindings,
            "tensor_descs": all_tensor_descs,
        });
        fs::write(
            out_path.join("model.lsi4.index.json"),
            serde_json::to_string_pretty(&lsi4_idx).unwrap(),
        )
        .map_err(|e| format!("failed writing model.lsi4.index.json: {}", e))?;
        (mcrc, msha)
    } else {
        compute_dir_model_hashes(in_path.parent().unwrap_or(Path::new(".")), &shard_shas)
    };

    let (hwm_kib, _) = read_proc_self_rss_kib();
    total_tops.uniform_base_tier = total_tops.compute_effective_uniform_tier();

    Ok(QuantizeModelSummary {
        format: opts.format.as_str().to_string(),
        format_version: "0.3".to_string(),
        quant_method: "lsi4".to_string(),
        input_path: opts.input.clone(),
        output_path: opts.output.clone(),
        mem_max: budget.spec.clone(),
        vram_max: opts.vram_max.clone(),
        resolved_mem_budget_bytes: budget.limit_bytes,
        target_chunk_bytes: budget.target_chunk_bytes,
        available_cpus: budget.available_cpus,
        resolved_threads: budget.resolved_threads,
        disabled_dtypes: disabled_list,
        disabled_dtypes_mask: opts.disabled_dtypes_mask,
        bitwise_strict: opts.bitwise_strict,
        accuracy_mode: if opts.bitwise_strict {
            0
        } else {
            opts.accuracy_mode
        },
        num_shards: shard_summaries.len(),
        num_tensors_total,
        num_tensors_quantized,
        num_tensors_passthrough,
        orig_total_bytes,
        output_total_bytes,
        all_shards_le_native,
        model_hash_crc32c,
        model_sha256,
        vram_plane_a_bytes: vram_pa_tot,
        host_plane_b_bytes: host_pb_tot,
        cpu_cold_moe_bytes: cpu_cold_moe_tot,
        tops_tiers: total_tops,
        rlimit_nofile,
        elapsed_sec: t0.elapsed().as_secs_f64(),
        peak_rss_kib: hwm_kib,
        shards: shard_summaries,
    })
}

// ============================================================================
// Stage 4: Format-Agnostic `dequantize_auto` / `verify_auto` / `inspect_auto`
// ============================================================================

/// Peek the first 8 bytes of `path` to determine whether it is an `.lsi4` container (`LSI4\x02` or `LSI4\x03`, or `"-"` stdin).
///
/// Used by: `dequantize_auto`, `verify_auto`, and `inspect_auto`.
/// Calls: `File::open`, `Read::read_exact`.
fn is_lsi4_magic_file(path: &str) -> Result<bool, String> {
    if path == "-" {
        return Ok(true);
    }
    let p = Path::new(path);
    if p.is_dir() {
        return Ok(false);
    }
    let mut f = File::open(p).map_err(|e| format!("failed to open '{}': {}", path, e))?;
    let mut m = [0u8; 8];
    if f.read_exact(&mut m).is_err() {
        return Ok(false);
    }
    Ok(&m == LSI4_MAGIC || &m == LSI4_V3_MAGIC)
}

/// Stream-inspect a BitLock-quantized `.safetensors` shard (`in_path`) in bounded RAM and return
/// its serialized `InspectReport` JSON `Value`.
///
/// Used by: `verify_safetensors_shard` and `inspect_auto`.
/// Calls: `SafetensorsShardReader::open`, `SafetensorsShardReader::decode_or_stream_tensor`,
/// `RunningInspector::new`, `RunningInspector::observe_chunk`, `RunningInspector::finalize`.
fn inspect_safetensors_shard(in_path: &Path) -> Result<Value, String> {
    let mut reader = SafetensorsShardReader::open(in_path)?;
    let bitwise_strict = reader.bitwise_strict;
    let st_bytes = fs::metadata(in_path).map(|m| m.len()).unwrap_or(0);
    let mut inspector = RunningInspector::new(
        &reader.tensors,
        reader.data_base,
        bitwise_strict,
        "SafetensorsLSI4v3",
    );
    let mut chunks_seen = 0u64;
    let mut decoded_tmp = Vec::new();
    let specs_cloned = reader.tensor_specs.clone();

    for (prefix, spec) in &specs_cloned {
        reader.decode_or_stream_tensor(prefix, spec, |_rs, _rc, pl, decoded, desc| {
            let elem_w = if matches!(
                desc.native_dtype,
                DTYPE_CODE_NVFP4 | DTYPE_CODE_I4_PACKED | DTYPE_CODE_U4_PACKED
            ) {
                1
            } else if let Some(ff) = FloatFormat::from_dtype_code(desc.native_dtype) {
                ff.spec().byte_width
            } else {
                passthrough_elem_width(&spec.orig_dtype)
            };
            let chdr = ChunkHeader {
                tensor_id: spec.orig_idx as u32,
                chunk_idx: chunks_seen as u32,
                elem_offset: 0,
                num_elems: (decoded.len() / elem_w.max(1)) as u32,
                codec: CODEC_TCAS_V3,
                mode_flags: if bitwise_strict { 1 } else { 0 },
                n_slices: 0,
                dtype_code: desc.native_dtype,
            };
            inspector.observe_chunk(&chdr, pl, decoded)?;
            chunks_seen += 1;
            Ok(())
        })?;
    }

    for t in &reader.tensors {
        if t.name.ends_with(".lsi4_desc") || t.name.ends_with(".lsi4_planes") {
            continue;
        }
        let dcode = safetensors_dtype_to_code(&t.dtype);
        let elem_w = passthrough_elem_width(&t.dtype);
        let blen = t.byte_len() as usize;
        let step_cap = 4 * 1024 * 1024;
        let mut done = 0usize;
        reader
            .in_file
            .seek(SeekFrom::Start(reader.data_base + t.data_start))
            .map_err(|e| e.to_string())?;
        while done < blen {
            let take = (blen - done).min(step_cap);
            decoded_tmp.resize(take, 0u8);
            reader
                .in_file
                .read_exact(&mut decoded_tmp[..take])
                .map_err(|e| e.to_string())?;
            let chdr = ChunkHeader {
                tensor_id: 0,
                chunk_idx: chunks_seen as u32,
                elem_offset: (done / elem_w.max(1)) as u64,
                num_elems: (take / elem_w.max(1)) as u32,
                codec: CODEC_PASSTHROUGH,
                mode_flags: 0,
                n_slices: 0,
                dtype_code: dcode,
            };
            inspector.observe_chunk(&chdr, &decoded_tmp, &decoded_tmp)?;
            chunks_seen += 1;
            done += take;
        }
    }

    let rep = inspector.finalize(
        &in_path.to_string_lossy(),
        chunks_seen,
        st_bytes,
        reader.orig_shard_sha256.unwrap_or_default(),
        reader.recon_expected_sha256.unwrap_or_default(),
    );
    Ok(serde_json::to_value(rep).unwrap())
}

/// Stream-verify a BitLock-quantized `.safetensors` shard (`in_path`) against its original `.safetensors`
/// reference (`orig_path`), enforcing `in_len <= orig_len`, `--disable-*` compliance, and zero
/// byte/outcome mismatches across both quantized `<prefix>.lsi4_planes` and native passthrough tensors.
///
/// Used by: `verify_auto`.
/// Calls: `SafetensorsShardReader::open`, `read_safetensors_header_from_file`, `read_normalized_rows`,
/// `validate_v3_payload_disabled_dtypes`, `count_outcome_mismatches`, `observe_tcas_payload_tiers`,
/// `fadvise_dontneed_range`, `inspect_safetensors_shard`, `read_proc_self_rss_kib`.
fn verify_safetensors_shard(
    in_path: &Path,
    orig_path: &Path,
    with_inspect: bool,
    budget: &MemBudget,
) -> Result<Value, String> {
    let t0 = Instant::now();
    let in_len = fs::metadata(in_path).map(|m| m.len()).unwrap_or(0);
    let orig_len = fs::metadata(orig_path).map(|m| m.len()).unwrap_or(0);
    if in_len > orig_len {
        return Err(format!(
            "shard size check failed: {} > {}",
            in_len, orig_len
        ));
    }

    let mut reader = SafetensorsShardReader::open(in_path)?;
    let (orig_hlen, _orig_hdr_bytes, orig_tensors, _) =
        read_safetensors_header_from_file(orig_path)?;
    let orig_data_base = 8u64 + (orig_hlen as u64);
    let mut orig_file = File::open(orig_path).map_err(|e| e.to_string())?;
    let mut orig_by_name = HashMap::new();
    for t in &orig_tensors {
        orig_by_name.insert(t.name.clone(), t.clone());
    }

    let mut byte_mismatches = 0u64;
    let mut outcome_mismatches = 0u64;
    let mut verified_bytes = 0u64;
    let mut chunks_seen = 0u64;
    let mut tops = TopsTierStats::default();

    let specs_cloned = reader.tensor_specs.clone();
    let bitwise_strict = reader.bitwise_strict;
    let accuracy_mode = reader.accuracy_mode;
    let disabled_mask = reader.disabled_dtypes_mask;
    let mut covered_orig_names = HashSet::new();
    let mut orig_cmp_buf = Vec::new();
    let mut gptq_buf = Vec::new();

    if budget.resolved_threads > 1 {
        struct VerifyTensorTask {
            orig_name: String,
            orig_dtype: String,
            orig_idx: usize,
            orig_raw_len: usize,
            desc: TensorRuntimeDesc,
            pl: Vec<u8>,
            orig_rows: Vec<u8>,
        }
        struct VerifyTensorDone {
            bm: u64,
            cm: u64,
            decoded_len: u64,
            chunk_tops: TopsTierStats,
        }

        let batch_ram_cap = budget.batch_ram_cap_bytes();
        let max_batch_len = budget.resolved_threads.saturating_mul(2).max(2);
        let mut pending: Vec<VerifyTensorTask> = Vec::with_capacity(max_batch_len);
        let mut pending_bytes = 0usize;

        let flush_verify_tensors = |batch: &mut Vec<VerifyTensorTask>,
                                    byte_mismatches: &mut u64,
                                    outcome_mismatches: &mut u64,
                                    verified_bytes: &mut u64,
                                    chunks_seen: &mut u64,
                                    tops: &mut TopsTierStats|
         -> Result<(), String> {
            if batch.is_empty() {
                return Ok(());
            }
            let drained = std::mem::take(batch);
            let base_chunk_idx = *chunks_seen;
            let done_vec: Vec<VerifyTensorDone> = drained
                .into_par_iter()
                .enumerate()
                .map(|(local_i, task)| {
                    let elem_w = if matches!(
                        task.desc.native_dtype,
                        DTYPE_CODE_NVFP4 | DTYPE_CODE_I4_PACKED | DTYPE_CODE_U4_PACKED
                    ) {
                        1
                    } else if let Some(ff) = FloatFormat::from_dtype_code(task.desc.native_dtype) {
                        ff.spec().byte_width
                    } else {
                        passthrough_elem_width(&task.orig_dtype)
                    };
                    let n_elems = task.orig_raw_len / elem_w.max(1);
                    let mut decoded = Vec::new();
                    decode_tcas_v3_chunk_adapter(
                        task.desc.native_dtype,
                        n_elems,
                        task.orig_raw_len,
                        task.desc.sign_seed_u64,
                        &task.pl,
                        &mut decoded,
                    )?;
                    if task.orig_rows.len() != decoded.len() {
                        return Err(format!("decoded length mismatch on '{}'", task.orig_name));
                    }
                    validate_v3_payload_disabled_dtypes(
                        &task.pl,
                        task.desc.native_dtype,
                        disabled_mask,
                    )?;
                    let mut bm = 0u64;
                    for (&a, &b) in decoded.iter().zip(task.orig_rows.iter()) {
                        if a != b {
                            bm += 1;
                        }
                    }
                    let mut cm = 0u64;
                    if bm > 0 {
                        cm = count_outcome_mismatches(
                            task.desc.native_dtype,
                            &task.orig_rows,
                            &decoded,
                        );
                        let tensor_acc = AccuracyMode::from_u8(task.desc.accuracy_mode)
                            .unwrap_or(AccuracyMode::StrictBitwise);
                        if cm > 0 {
                            return Err(format!(
                                "lossless tensor '{}' (accuracy_mode={}) had {} outcome mismatches",
                                task.orig_name,
                                tensor_acc.as_str(),
                                cm
                            ));
                        }
                    }
                    let chdr = ChunkHeader {
                        tensor_id: task.orig_idx as u32,
                        chunk_idx: (base_chunk_idx + local_i as u64) as u32,
                        elem_offset: 0,
                        num_elems: (decoded.len() / elem_w.max(1)) as u32,
                        codec: CODEC_TCAS_V3,
                        mode_flags: if bitwise_strict { 1 } else { 0 },
                        n_slices: 0,
                        dtype_code: task.desc.native_dtype,
                    };
                    let mut chunk_tops = TopsTierStats::default();
                    observe_tcas_payload_tiers(&chdr, &task.pl, &decoded, &mut chunk_tops)?;
                    Ok(VerifyTensorDone {
                        bm,
                        cm,
                        decoded_len: decoded.len() as u64,
                        chunk_tops,
                    })
                })
                .collect::<Result<Vec<_>, String>>()?;

            for done in done_vec {
                *byte_mismatches += done.bm;
                *outcome_mismatches += done.cm;
                *verified_bytes += done.decoded_len;
                tops.merge(&done.chunk_tops);
                *chunks_seen += 1;
            }
            Ok(())
        };

        for (prefix, spec) in &specs_cloned {
            covered_orig_names.insert(spec.orig_name.clone());
            let orig_t = orig_by_name
                .get(&spec.orig_name)
                .ok_or_else(|| format!("original missing '{}'", spec.orig_name))?
                .clone();

            let desc_name = format!("{}.lsi4_desc", prefix);
            let planes_name = format!("{}.lsi4_planes", prefix);
            let maybe_single = reader
                .tensors_by_name
                .get(&desc_name)
                .cloned()
                .zip(reader.tensors_by_name.get(&planes_name).cloned());

            let mut handled_in_batch = false;
            if let Some((desc_meta, planes_meta)) = maybe_single {
                let mut desc_buf = [0u8; 64];
                reader
                    .in_file
                    .seek(SeekFrom::Start(reader.data_base + desc_meta.data_start))
                    .map_err(|e| e.to_string())?;
                reader
                    .in_file
                    .read_exact(&mut desc_buf)
                    .map_err(|e| e.to_string())?;
                let desc = TensorRuntimeDesc::from_bytes(&desc_buf)?;

                if (desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0 {
                    let planes_abs = reader.data_base + planes_meta.data_start;
                    let mut pl = vec![0u8; planes_meta.byte_len() as usize];
                    reader
                        .in_file
                        .seek(SeekFrom::Start(planes_abs))
                        .map_err(|e| e.to_string())?;
                    reader
                        .in_file
                        .read_exact(&mut pl)
                        .map_err(|e| e.to_string())?;
                    fadvise_dontneed_range(&reader.in_file, planes_abs, pl.len() as u64);

                    let is_sorted = crate::common::gpu_abi_layout::parse_v3_payload_directory_slice(&pl)
                        .map(|(_, entries)| {
                            entries.iter().any(|e| {
                                e.tier_id > 0
                                    && e.tier_id < 0x80
                                    && (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                                    && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                                    && (e.plane_flags & PLANE_FLAG_CSR_PATCH) == 0
                                    && (e.plane_flags & PLANE_FLAG_GIDX_CANON_SORTED) != 0
                            })
                        })
                        .unwrap_or(false);

                    if !is_sorted {
                        let total_logical_rows = (desc.num_experts.max(1) as usize)
                            .saturating_mul(desc.m_rows.max(1) as usize);
                        let orig_raw_len =
                            safetensors_tensor_byte_len(&spec.orig_dtype, &spec.orig_shape);
                        let est_bytes = pl.len().saturating_add(orig_raw_len.saturating_mul(3));
                        if !pending.is_empty()
                            && (pending.len() >= max_batch_len
                                || pending_bytes.saturating_add(est_bytes) > batch_ram_cap)
                        {
                            flush_verify_tensors(
                                &mut pending,
                                &mut byte_mismatches,
                                &mut outcome_mismatches,
                                &mut verified_bytes,
                                &mut chunks_seen,
                                &mut tops,
                            )?;
                            pending_bytes = 0;
                        }
                        let mut orig_rows = Vec::new();
                        read_normalized_rows(
                            &mut orig_file,
                            orig_data_base + orig_t.data_start,
                            &orig_t,
                            spec.pack_layout,
                            0,
                            total_logical_rows,
                            &mut orig_rows,
                        )?;
                        pending_bytes = pending_bytes.saturating_add(est_bytes);
                        pending.push(VerifyTensorTask {
                            orig_name: spec.orig_name.clone(),
                            orig_dtype: spec.orig_dtype.clone(),
                            orig_idx: spec.orig_idx,
                            orig_raw_len,
                            desc,
                            pl,
                            orig_rows,
                        });
                        if pending.len() >= max_batch_len || pending_bytes >= batch_ram_cap {
                            flush_verify_tensors(
                                &mut pending,
                                &mut byte_mismatches,
                                &mut outcome_mismatches,
                                &mut verified_bytes,
                                &mut chunks_seen,
                                &mut tops,
                            )?;
                            pending_bytes = 0;
                        }
                        handled_in_batch = true;
                    }
                }
            }

            if !handled_in_batch {
                flush_verify_tensors(
                    &mut pending,
                    &mut byte_mismatches,
                    &mut outcome_mismatches,
                    &mut verified_bytes,
                    &mut chunks_seen,
                    &mut tops,
                )?;
                pending_bytes = 0;
                reader.decode_or_stream_tensor(prefix, spec, |row_start, row_count, pl, decoded, desc| {
                    read_normalized_rows(
                        &mut orig_file,
                        orig_data_base + orig_t.data_start,
                        &orig_t,
                        spec.pack_layout,
                        row_start,
                        row_count,
                        &mut gptq_buf,
                    )?;
                    if gptq_buf.len() != decoded.len() {
                        return Err(format!("decoded length mismatch on '{}'", spec.orig_name));
                    }
                    validate_v3_payload_disabled_dtypes(pl, desc.native_dtype, disabled_mask)?;
                    let mut bm = 0u64;
                    for (&a, &b) in decoded.iter().zip(gptq_buf.iter()) {
                        if a != b {
                            bm += 1;
                        }
                    }
                    if bm > 0 {
                        byte_mismatches += bm;
                        let cm = count_outcome_mismatches(desc.native_dtype, &gptq_buf, decoded);
                        let tensor_acc =
                            AccuracyMode::from_u8(desc.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise);
                        if cm > 0 {
                            return Err(format!(
                                "lossless tensor '{}' (accuracy_mode={}) had {} outcome mismatches",
                                spec.orig_name,
                                tensor_acc.as_str(),
                                cm
                            ));
                        }
                        outcome_mismatches += cm;
                    }
                    verified_bytes += decoded.len() as u64;
                    let elem_w = if matches!(
                        desc.native_dtype,
                        DTYPE_CODE_NVFP4 | DTYPE_CODE_I4_PACKED | DTYPE_CODE_U4_PACKED
                    ) {
                        1
                    } else if let Some(ff) = FloatFormat::from_dtype_code(desc.native_dtype) {
                        ff.spec().byte_width
                    } else {
                        passthrough_elem_width(&spec.orig_dtype)
                    };
                    let chdr = ChunkHeader {
                        tensor_id: spec.orig_idx as u32,
                        chunk_idx: chunks_seen as u32,
                        elem_offset: 0,
                        num_elems: (decoded.len() / elem_w.max(1)) as u32,
                        codec: CODEC_TCAS_V3,
                        mode_flags: if bitwise_strict { 1 } else { 0 },
                        n_slices: 0,
                        dtype_code: desc.native_dtype,
                    };
                    let mut chunk_tops = TopsTierStats::default();
                    observe_tcas_payload_tiers(&chdr, pl, decoded, &mut chunk_tops)?;
                    tops.merge(&chunk_tops);
                    chunks_seen += 1;
                    Ok(())
                })?;
            }
        }
        flush_verify_tensors(
            &mut pending,
            &mut byte_mismatches,
            &mut outcome_mismatches,
            &mut verified_bytes,
            &mut chunks_seen,
            &mut tops,
        )?;
    } else {
        for (prefix, spec) in &specs_cloned {
            covered_orig_names.insert(spec.orig_name.clone());
            let orig_t = orig_by_name
                .get(&spec.orig_name)
                .ok_or_else(|| format!("original missing '{}'", spec.orig_name))?
                .clone();

            reader.decode_or_stream_tensor(prefix, spec, |row_start, row_count, pl, decoded, desc| {
                read_normalized_rows(
                    &mut orig_file,
                    orig_data_base + orig_t.data_start,
                    &orig_t,
                    spec.pack_layout,
                    row_start,
                    row_count,
                    &mut gptq_buf,
                )?;
                if gptq_buf.len() != decoded.len() {
                    return Err(format!("decoded length mismatch on '{}'", spec.orig_name));
                }
                validate_v3_payload_disabled_dtypes(pl, desc.native_dtype, disabled_mask)?;
                let mut bm = 0u64;
                for (&a, &b) in decoded.iter().zip(gptq_buf.iter()) {
                    if a != b {
                        bm += 1;
                    }
                }
                if bm > 0 {
                    byte_mismatches += bm;
                    let cm = count_outcome_mismatches(desc.native_dtype, &gptq_buf, decoded);
                    let tensor_acc =
                        AccuracyMode::from_u8(desc.accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise);
                    if cm > 0 {
                        return Err(format!(
                            "lossless tensor '{}' (accuracy_mode={}) had {} outcome mismatches",
                            spec.orig_name,
                            tensor_acc.as_str(),
                            cm
                        ));
                    }
                    outcome_mismatches += cm;
                }
                verified_bytes += decoded.len() as u64;
                let elem_w = if matches!(
                    desc.native_dtype,
                    DTYPE_CODE_NVFP4 | DTYPE_CODE_I4_PACKED | DTYPE_CODE_U4_PACKED
                ) {
                    1
                } else if let Some(ff) = FloatFormat::from_dtype_code(desc.native_dtype) {
                    ff.spec().byte_width
                } else {
                    passthrough_elem_width(&spec.orig_dtype)
                };
                let chdr = ChunkHeader {
                    tensor_id: spec.orig_idx as u32,
                    chunk_idx: chunks_seen as u32,
                    elem_offset: 0,
                    num_elems: (decoded.len() / elem_w.max(1)) as u32,
                    codec: CODEC_TCAS_V3,
                    mode_flags: if bitwise_strict { 1 } else { 0 },
                    n_slices: 0,
                    dtype_code: desc.native_dtype,
                };
                let mut chunk_tops = TopsTierStats::default();
                observe_tcas_payload_tiers(&chdr, pl, decoded, &mut chunk_tops)?;
                tops.merge(&chunk_tops);
                chunks_seen += 1;
                Ok(())
            })?;
        }
    }

    for t in &reader.tensors {
        if t.name.ends_with(".lsi4_desc")
            || t.name.ends_with(".lsi4_planes")
            || covered_orig_names.contains(&t.name)
        {
            continue;
        }
        let orig_t = orig_by_name
            .get(&t.name)
            .ok_or_else(|| format!("original missing native tensor '{}'", t.name))?
            .clone();
        if orig_t.byte_len() != t.byte_len() {
            return Err(format!("byte_len mismatch on native tensor '{}'", t.name));
        }
        let mut rem = t.byte_len();
        let mut cur_in = reader.data_base + t.data_start;
        let mut cur_orig = orig_data_base + orig_t.data_start;
        reader
            .in_file
            .seek(SeekFrom::Start(cur_in))
            .map_err(|e| e.to_string())?;
        orig_file
            .seek(SeekFrom::Start(cur_orig))
            .map_err(|e| e.to_string())?;
        let mut in_buf = Vec::new();
        while rem > 0 {
            let step = (rem as usize).min(4 * 1024 * 1024);
            in_buf.resize(step, 0u8);
            orig_cmp_buf.resize(step, 0u8);
            reader
                .in_file
                .read_exact(&mut in_buf[..step])
                .map_err(|e| e.to_string())?;
            orig_file
                .read_exact(&mut orig_cmp_buf[..step])
                .map_err(|e| e.to_string())?;
            for (&a, &b) in in_buf.iter().zip(orig_cmp_buf.iter()) {
                if a != b {
                    return Err(format!(
                        "native passthrough tensor '{}' byte mismatch",
                        t.name
                    ));
                }
            }
            fadvise_dontneed_range(&reader.in_file, cur_in, step as u64);
            fadvise_dontneed_range(&orig_file, cur_orig, step as u64);
            cur_in += step as u64;
            cur_orig += step as u64;
            verified_bytes += step as u64;
            rem -= step as u64;
        }
    }

    let eff_shard_acc = if bitwise_strict {
        AccuracyMode::StrictBitwise
    } else {
        AccuracyMode::from_u8(accuracy_mode).unwrap_or(AccuracyMode::StrictBitwise)
    };
    if outcome_mismatches > 0 || (bitwise_strict && byte_mismatches > 0) {
        return Err(format!(
            "safetensors verify failed: byte_mismatches={}, outcome_mismatches={}",
            byte_mismatches, outcome_mismatches
        ));
    }

    let insp = if with_inspect {
        Some(inspect_safetensors_shard(in_path)?)
    } else {
        None
    };
    let (hwm_kib, _) = read_proc_self_rss_kib();
    Ok(json!({
        "format": "safetensors",
        "lsi4_input": in_path.to_string_lossy(),
        "original_safetensors": orig_path.to_string_lossy(),
        "bitwise_strict": reader.bitwise_strict,
        "accuracy_mode": eff_shard_acc.as_str(),
        "accuracy_mode_code": eff_shard_acc as u8,
        "lossless": true,
        "disabled_dtypes_mask": reader.disabled_dtypes_mask,
        "shard_bytes": in_len,
        "orig_shard_bytes": orig_len,
        "size_le_native": in_len <= orig_len,
        "verified_bytes": verified_bytes,
        "verified_chunks": chunks_seen,
        "byte_mismatches": byte_mismatches,
        "outcome_mismatches": outcome_mismatches,
        "bit_exact_match": byte_mismatches == 0,
        "outcome_lossless_match": outcome_mismatches == 0,
        "tops_tiers": tops,
        "elapsed_sec": t0.elapsed().as_secs_f64(),
        "peak_rss_kib": hwm_kib,
        "available_cpus": budget.available_cpus,
        "resolved_threads": budget.resolved_threads,
        "resolved_mem_budget_bytes": budget.limit_bytes,
        "inspect": insp,
    }))
}

/// Format-agnostic `dequantize` dispatcher accepting `.lsi4` (`v0.2` or `v0.3`), `"-"` (stdin),
/// BitLock `.safetensors` (`quant_method: "lsi4"`), or multi-shard checkpoint directories.
///
/// Used by: `crate::cli::commands_quantize::run_dequantize`, `crate::model_packager`, and tests.
/// Calls: `dequantize_auto_with_budget`.
pub fn dequantize_auto(input_path: &str, output_path: &str) -> Result<Value, String> {
    dequantize_auto_with_budget(input_path, output_path, "auto", None)
}

/// Format-agnostic `dequantize` dispatcher using an explicit `mem_max` and optional worker-thread
/// count (`--threads <N>`), executing inside a scoped RAM- and CPU-bounded `rayon` thread pool.
///
/// Used by: `dequantize_auto` and `crate::cli::commands_quantize::run_dequantize`.
/// Calls: `ensure_rlimit_nofile_4096`, `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`,
/// `dequantize_safetensors_shard`, `dequantize_lsi4_streaming_inner`, `is_lsi4_magic_file`.
pub fn dequantize_auto_with_budget(
    input_path: &str,
    output_path: &str,
    mem_max: &str,
    threads_override: Option<usize>,
) -> Result<Value, String> {
    let _ = ensure_rlimit_nofile_4096();
    let budget = MemBudget::resolve_with_threads(mem_max, threads_override)?;
    budget.install_in_pool(|| -> Result<Value, String> {
        let in_p = Path::new(input_path);
        if in_p.is_dir() {
            if output_path == "-" {
                return Err(format!(
                    "cannot dequantize multi-file directory '{}' to stdout '-'",
                    input_path
                ));
            }
            let out_p = Path::new(output_path);
            fs::create_dir_all(out_p).map_err(|e| e.to_string())?;
            let idx_p = in_p.join("model.lsi4.index.json");
            let idx_val: Value = serde_json::from_str(
                &fs::read_to_string(&idx_p)
                    .map_err(|e| format!("failed reading model.lsi4.index.json: {}", e))?,
            )
            .map_err(|e| e.to_string())?;
            for ent in fs::read_dir(in_p).map_err(|e| e.to_string())?.flatten() {
                let p = ent.path();
                let name = p.file_name().and_then(|s| s.to_str()).unwrap_or("");
                if p.is_file()
                    && !name.ends_with(".safetensors")
                    && !name.ends_with(".lsi4")
                    && name != "config.json"
                    && name != "model.safetensors.index.json"
                    && name != "model.lsi4.index.json"
                {
                    let _ = fs::copy(&p, out_p.join(name));
                }
            }
            if let Some(orig_cfg) = idx_val.get("orig_config_json").filter(|v| !v.is_null()) {
                fs::write(
                    out_p.join("config.json"),
                    serde_json::to_string_pretty(orig_cfg).unwrap(),
                )
                .map_err(|e| e.to_string())?;
            }
            if let Some(orig_idx) = idx_val
                .get("orig_safetensors_index_json")
                .filter(|v| !v.is_null())
            {
                fs::write(
                    out_p.join("model.safetensors.index.json"),
                    serde_json::to_string_pretty(orig_idx).unwrap(),
                )
                .map_err(|e| e.to_string())?;
            }
            let mut shard_reports = Vec::new();
            if let Some(arr) = idx_val.get("shards").and_then(|v| v.as_array()) {
                for s in arr {
                    let orig_name = s
                        .get("input_shard")
                        .and_then(|v| v.as_str())
                        .unwrap_or("model.safetensors");
                    let dst = out_p.join(orig_name);
                    if let Some(st_rel) = s.get("output_safetensors").and_then(|v| v.as_str()) {
                        let src_name = Path::new(st_rel).file_name().unwrap_or_default();
                        let src = in_p.join(src_name);
                        if src.is_file() {
                            let mut rep = dequantize_safetensors_shard(&src, &dst)?;
                            if let Value::Object(ref mut m) = rep {
                                m.insert(
                                    "resolved_threads".to_string(),
                                    Value::Number((budget.resolved_threads as u64).into()),
                                );
                            }
                            shard_reports.push(rep);
                            continue;
                        }
                    }
                    if let Some(lsi_rel) = s.get("output_lsi4").and_then(|v| v.as_str()) {
                        let src_name = Path::new(lsi_rel).file_name().unwrap_or_default();
                        let src = in_p.join(src_name);
                        let rep = dequantize_lsi4_streaming_inner(
                            src.to_str().unwrap(),
                            dst.to_str().unwrap(),
                            &budget,
                        )?;
                        shard_reports.push(serde_json::to_value(rep).unwrap());
                    }
                }
            }
            let all_sha_ok = shard_reports
                .iter()
                .all(|r| r.get("sha256_verified").and_then(|v| v.as_bool()).unwrap_or(false));
            let all_bit_exact = shard_reports
                .iter()
                .all(|r| r.get("bit_exact_match").and_then(|v| v.as_bool()).unwrap_or(false));
            let all_outcome_ok = shard_reports.iter().all(|r| {
                r.get("outcome_lossless_match")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            });
            return Ok(json!({
                "format": "directory",
                "sha256_verified": all_sha_ok,
                "bit_exact_match": all_bit_exact,
                "outcome_lossless_match": all_outcome_ok,
                "available_cpus": budget.available_cpus,
                "resolved_threads": budget.resolved_threads,
                "resolved_mem_budget_bytes": budget.limit_bytes,
                "shards": shard_reports,
            }));
        }

        if is_lsi4_magic_file(input_path)? {
            let rep = dequantize_lsi4_streaming_inner(input_path, output_path, &budget)?;
            Ok(serde_json::to_value(rep).unwrap())
        } else {
            let mut rep = dequantize_safetensors_shard(in_p, Path::new(output_path))?;
            if let Value::Object(ref mut m) = rep {
                m.insert(
                    "resolved_threads".to_string(),
                    Value::Number((budget.resolved_threads as u64).into()),
                );
            }
            Ok(rep)
        }
    })?
}

/// Format-agnostic `verify` dispatcher comparing `.lsi4`, BitLock `.safetensors`, or multi-shard
/// checkpoint directories against their original `.safetensors` reference.
///
/// Used by: `crate::cli::commands_verify_inspect::run_verify`, `crate::model_packager`, and tests.
/// Calls: `verify_auto_with_budget`.
pub fn verify_auto(input_path: &str, orig_path: &str, with_inspect: bool) -> Result<Value, String> {
    verify_auto_with_budget(input_path, orig_path, with_inspect, "auto", None)
}

/// Format-agnostic `verify` dispatcher using an explicit `mem_max` and optional worker-thread
/// count (`--threads <N>`), executing inside a scoped RAM- and CPU-bounded `rayon` thread pool.
///
/// Used by: `verify_auto`, `crate::cli::commands_verify_inspect::run_verify`, and determinism unit tests.
/// Calls: `ensure_rlimit_nofile_4096`, `MemBudget::resolve_with_threads`, `MemBudget::install_in_pool`,
/// `verify_safetensors_shard`, `verify_lsi4_against_safetensors_inner`, `is_lsi4_magic_file`.
pub fn verify_auto_with_budget(
    input_path: &str,
    orig_path: &str,
    with_inspect: bool,
    mem_max: &str,
    threads_override: Option<usize>,
) -> Result<Value, String> {
    let _ = ensure_rlimit_nofile_4096();
    let budget = MemBudget::resolve_with_threads(mem_max, threads_override)?;
    budget.install_in_pool(|| -> Result<Value, String> {
        let in_p = Path::new(input_path);
        let orig_p = Path::new(orig_path);
        if in_p.is_dir() {
            let idx_p = in_p.join("model.lsi4.index.json");
            let idx_val: Value = serde_json::from_str(
                &fs::read_to_string(&idx_p)
                    .map_err(|e| format!("failed reading model.lsi4.index.json: {}", e))?,
            )
            .map_err(|e| e.to_string())?;
            let mut shard_reports = Vec::new();
            if let Some(arr) = idx_val.get("shards").and_then(|v| v.as_array()) {
                for s in arr {
                    let orig_name = s
                        .get("input_shard")
                        .and_then(|v| v.as_str())
                        .unwrap_or("model.safetensors");
                    let o_shard = if orig_p.is_dir() {
                        orig_p.join(orig_name)
                    } else {
                        orig_p.to_path_buf()
                    };
                    if let Some(st_rel) = s.get("output_safetensors").and_then(|v| v.as_str()) {
                        let src_name = Path::new(st_rel).file_name().unwrap_or_default();
                        let src = in_p.join(src_name);
                        if src.is_file() {
                            shard_reports.push(verify_safetensors_shard(
                                &src,
                                &o_shard,
                                with_inspect,
                                &budget,
                            )?);
                        }
                    }
                    if let Some(lsi_rel) = s.get("output_lsi4").and_then(|v| v.as_str()) {
                        let src_name = Path::new(lsi_rel).file_name().unwrap_or_default();
                        let src = in_p.join(src_name);
                        if src.is_file() {
                            let rep = verify_lsi4_against_safetensors_inner(
                                src.to_str().unwrap(),
                                o_shard.to_str().unwrap(),
                                with_inspect,
                                &budget,
                            )?;
                            shard_reports.push(serde_json::to_value(rep).unwrap());
                        }
                    }
                }
            }
            let all_bit_exact = shard_reports
                .iter()
                .all(|r| r.get("bit_exact_match").and_then(|v| v.as_bool()).unwrap_or(false));
            let all_outcome_ok = shard_reports.iter().all(|r| {
                r.get("outcome_lossless_match")
                    .and_then(|v| v.as_bool())
                    .unwrap_or(false)
            });
            return Ok(json!({
                "format": "directory",
                "bit_exact_match": all_bit_exact,
                "outcome_lossless_match": all_outcome_ok,
                "num_shards_verified": shard_reports.len(),
                "available_cpus": budget.available_cpus,
                "resolved_threads": budget.resolved_threads,
                "resolved_mem_budget_bytes": budget.limit_bytes,
                "shards": shard_reports,
            }));
        }

        if is_lsi4_magic_file(input_path)? {
            let rep =
                verify_lsi4_against_safetensors_inner(input_path, orig_path, with_inspect, &budget)?;
            Ok(serde_json::to_value(rep).unwrap())
        } else {
            verify_safetensors_shard(in_p, orig_p, with_inspect, &budget)
        }
    })?
}

/// Format-agnostic `inspect` dispatcher accepting `.lsi4`, `"-"` (stdin), BitLock `.safetensors`,
/// or multi-shard checkpoint directories.
///
/// Used by: `crate::cli::commands_verify_inspect::run_inspect`, `crate::model_packager`, and tests.
/// Calls: `ensure_rlimit_nofile_4096`, `inspect_safetensors_shard`, `inspect_lsi4_streaming`, `is_lsi4_magic_file`.
pub fn inspect_auto(input_path: &str) -> Result<Value, String> {
    let _ = ensure_rlimit_nofile_4096();
    let in_p = Path::new(input_path);
    if in_p.is_dir() {
        let mut shard_reports = Vec::new();
        let mut names: Vec<_> = fs::read_dir(in_p)
            .map_err(|e| e.to_string())?
            .flatten()
            .map(|e| e.path())
            .filter(|p| p.is_file())
            .collect();
        names.sort();
        for p in names {
            let ext = p.extension().and_then(|s| s.to_str()).unwrap_or("");
            if ext == "safetensors" {
                shard_reports.push(inspect_safetensors_shard(&p)?);
            } else if ext == "lsi4" {
                let rep = inspect_lsi4_streaming(p.to_str().unwrap())?;
                shard_reports.push(serde_json::to_value(rep).unwrap());
            }
        }
        return Ok(json!({
            "format": "directory",
            "num_shards": shard_reports.len(),
            "shards": shard_reports,
        }));
    }

    if is_lsi4_magic_file(input_path)? {
        let rep = inspect_lsi4_streaming(input_path)?;
        Ok(serde_json::to_value(rep).unwrap())
    } else {
        inspect_safetensors_shard(in_p)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Verify `ModelOutputFormat` parser/formatter bijection across `"safetensors"`, `"lsi4"`, and `"both"`.
    ///
    /// Used by: `cargo test --lib`.
    /// Calls: `ModelOutputFormat::from_str`, `ModelOutputFormat::as_str`.
    #[test]
    fn test_model_output_format_roundtrip() {
        for (alias, canon, expected) in [
            ("safetensors", "safetensors", ModelOutputFormat::Safetensors),
            ("st", "safetensors", ModelOutputFormat::Safetensors),
            ("lsi4", "lsi4", ModelOutputFormat::Lsi4),
            ("both", "both", ModelOutputFormat::Both),
            ("all", "both", ModelOutputFormat::Both),
        ] {
            let parsed = ModelOutputFormat::from_str(alias).unwrap();
            assert_eq!(parsed, expected);
            assert_eq!(parsed.as_str(), canon);
        }
        assert!(ModelOutputFormat::from_str("unknown").is_err());
    }

    #[test]
    fn test_wave1a_fp32_cascade_and_h64_policy_roundtrip() {
        use crate::codec::descriptor_types::{
            AccuracyMode, DtypeCode, TensorRole, TransformKind,
        };
        use crate::packaging::safetensors_io::resolve_tensor_encode_policy;

        // 1. Verify `resolve_tensor_encode_policy` enables `Wht64Dyadic` (`H_64`) on high-precision
        // floating-point projections (`BF16`, `F16`, `F32`) when `allow_h64` is `true` outside `StrictBitwise`.
        for dt in [DtypeCode::BF16, DtypeCode::F16, DtypeCode::F32] {
            let pol = resolve_tensor_encode_policy(
                "model.layers.0.self_attn.q_proj.weight",
                dt,
                TensorRole::LinearWeight2D,
                128,
                1,
                false,
                true,
                false,
            );
            assert_eq!(pol.0, AccuracyMode::OutputReferredBH7);
            assert_eq!(pol.1, Some(TransformKind::Wht64Dyadic));

            let pol_strict = resolve_tensor_encode_policy(
                "model.layers.0.self_attn.q_proj.weight",
                dt,
                TensorRole::LinearWeight2D,
                128,
                0,
                true,
                true,
                false,
            );
            assert_eq!(pol_strict.1, None);
        }

        // 2. Verify `quantize_model_streaming` runs `FP32` `LinearWeight2D` through the TOPS-Cascade +
        // roofline gate (`stored_bytes < native_bytes`, `0` blanket `roofline_f32_passthrough` bypass)
        // and round-trips 100% bit-for-bit losslessly (`outcome_lossless_match == true`).
        struct EphemeralGuard(PathBuf);
        impl Drop for EphemeralGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let eph = EphemeralGuard(PathBuf::from(format!(
            "/dev/shm/lsi4_ephemeral_fp32_pkg_{}",
            std::process::id()
        )));
        fs::create_dir_all(&eph.0).unwrap();
        let in_st = eph.0.join("in_fp32.safetensors");
        let out_st = eph.0.join("out_fp32.safetensors");

        let (m, k) = (64usize, 128usize);
        let mut raw_f32 = Vec::with_capacity(m * k * 4);
        for i in 0..(m * k) {
            let q = ((i % 23) as i32) - 11;
            let v = (q as f32) * 0.0625f32;
            raw_f32.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let hdr_json = serde_json::to_vec(&json!({
            "model.layers.0.mlp.up_proj.weight": {
                "dtype": "F32",
                "shape": [m, k],
                "data_offsets": [0, raw_f32.len()]
            }
        }))
        .unwrap();
        let mut st_bytes = Vec::with_capacity(8 + hdr_json.len() + raw_f32.len());
        st_bytes.extend_from_slice(&(hdr_json.len() as u64).to_le_bytes());
        st_bytes.extend_from_slice(&hdr_json);
        st_bytes.extend_from_slice(&raw_f32);
        fs::write(&in_st, &st_bytes).unwrap();

        let rep = quantize_model_streaming(&QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out_st.to_string_lossy().to_string(),
            format: ModelOutputFormat::Safetensors,
            mem_max: "64M".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        })
        .unwrap();
        assert_eq!(rep.shards[0].num_tensors_quantized, 1);
        assert!(
            fs::metadata(&out_st).unwrap().len() < fs::metadata(&in_st).unwrap().len(),
            "expected quantized FP32 safetensors shard to shrink strictly below native bytes"
        );
        let vrep = verify_auto(out_st.to_str().unwrap(), in_st.to_str().unwrap(), false).unwrap();
        assert_eq!(vrep["outcome_lossless_match"], Value::Bool(true));
    }

    #[test]
    fn test_multithread_quantize_verify_dequantize_determinism() {
        struct EphemeralGuard(PathBuf);
        impl Drop for EphemeralGuard {
            fn drop(&mut self) {
                let _ = fs::remove_dir_all(&self.0);
            }
        }
        let eph = EphemeralGuard(PathBuf::from(format!(
            "/dev/shm/lsi4_ephemeral_mt_test_{}",
            std::process::id()
        )));
        fs::create_dir_all(&eph.0).unwrap();

        // Build a synthetic multi-tensor BF16 + FP16 + FP32 safetensors shard with enough rows/tiles
        // to exercise both tensor-batch parallelism and intra-tensor tile-row/tile parallelism.
        let mut payload = Vec::new();
        let mut hdr_map = serde_json::Map::new();

        // Two BF16 matrices (256 x 256 each -> 16 tile-rows x 4 col-blocks = 64 tiles each).
        for layer in 0..2usize {
            let (m, k) = (256usize, 256usize);
            let start = payload.len();
            for r in 0..m {
                for c in 0..k {
                    let idx = (layer * 7919 + r * 257 + c * 13) % 61;
                    let q = (idx as i32) - 30;
                    // Exact dyadic BF16 bit pattern via integer exponent/mantissa construction (0 float rounding).
                    let bf16_u16: u16 = if q == 0 {
                        0u16
                    } else {
                        let sign: u16 = if q < 0 { 0x8000 } else { 0 };
                        let mag = q.unsigned_abs();
                        let msb = 31 - mag.leading_zeros();
                        let exp = (127u32 - 5u32 + msb) as u16;
                        let mant = ((mag << (7 - msb)) & 0x7F) as u16;
                        sign | (exp << 7) | mant
                    };
                    payload.extend_from_slice(&bf16_u16.to_le_bytes());
                }
            }
            let end = payload.len();
            hdr_map.insert(
                format!("model.layers.{}.self_attn.q_proj.weight", layer),
                json!({
                    "dtype": "BF16",
                    "shape": [m, k],
                    "data_offsets": [start, end]
                }),
            );
        }

        // Two FP16 matrices (128 x 256 each -> 8 tile-rows x 4 col-blocks = 32 tiles each).
        for layer in 0..2usize {
            let (m, k) = (128usize, 256usize);
            let start = payload.len();
            for r in 0..m {
                for c in 0..k {
                    let idx = (layer * 3571 + r * 131 + c * 7) % 31;
                    let q = (idx as i32) - 15;
                    let fp16_u16: u16 = if q == 0 {
                        0u16
                    } else {
                        let sign: u16 = if q < 0 { 0x8000 } else { 0 };
                        let mag = q.unsigned_abs();
                        let msb = 31 - mag.leading_zeros();
                        let exp = (15u32 - 4u32 + msb) as u16;
                        let mant = ((mag << (10 - msb)) & 0x3FF) as u16;
                        sign | (exp << 10) | mant
                    };
                    payload.extend_from_slice(&fp16_u16.to_le_bytes());
                }
            }
            let end = payload.len();
            hdr_map.insert(
                format!("model.layers.{}.self_attn.k_proj.weight", layer),
                json!({
                    "dtype": "F16",
                    "shape": [m, k],
                    "data_offsets": [start, end]
                }),
            );
        }

        // Two FP32 matrices (64 x 128 each -> 4 tile-rows x 2 col-blocks = 8 tiles each).
        for layer in 0..2usize {
            let (m, k) = (64usize, 128usize);
            let start = payload.len();
            for r in 0..m {
                for c in 0..k {
                    let idx = (layer * 1237 + r * 97 + c * 5) % 23;
                    let q = (idx as i32) - 11;
                    let fp32_u32: u32 = if q == 0 {
                        0u32
                    } else {
                        let sign: u32 = if q < 0 { 0x8000_0000 } else { 0 };
                        let mag = q.unsigned_abs();
                        let msb = 31 - mag.leading_zeros();
                        let exp = 127u32 - 4u32 + msb;
                        let mant = (mag << (23 - msb)) & 0x7F_FFFF;
                        sign | (exp << 23) | mant
                    };
                    payload.extend_from_slice(&fp32_u32.to_le_bytes());
                }
            }
            let end = payload.len();
            hdr_map.insert(
                format!("model.layers.{}.mlp.up_proj.weight", layer),
                json!({
                    "dtype": "F32",
                    "shape": [m, k],
                    "data_offsets": [start, end]
                }),
            );
        }

        let mut hdr_bytes = serde_json::to_vec(&Value::Object(hdr_map)).unwrap();
        while hdr_bytes.len() % 8 != 0 {
            hdr_bytes.push(b' ');
        }
        let in_st = eph.0.join("orig.safetensors");
        let mut st_full = Vec::with_capacity(8 + hdr_bytes.len() + payload.len());
        st_full.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
        st_full.extend_from_slice(&hdr_bytes);
        st_full.extend_from_slice(&payload);
        fs::write(&in_st, &st_full).unwrap();

        let file_sha256 = |p: &Path| -> String {
            let b = fs::read(p).unwrap();
            let mut h = Sha256::new();
            h.update(&b);
            hex_encode(&h.finalize())
        };

        // 1. Safetensors format: 1-thread vs 4-thread vs tight 512M RAM-capped run.
        let out_st_1t = eph.0.join("quant_1t.safetensors");
        let out_st_4t = eph.0.join("quant_4t.safetensors");
        let out_st_512m = eph.0.join("quant_512m.safetensors");

        let make_opts = |out: &Path, fmt: ModelOutputFormat, mem: &str| QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out.to_string_lossy().to_string(),
            format: fmt,
            mem_max: mem.to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: true,
            accuracy_mode: 0,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        };

        let rep_1t = quantize_model_streaming_with_options(
            &make_opts(&out_st_1t, ModelOutputFormat::Safetensors, "2G"),
            false,
            Some(1),
        )
        .unwrap();
        let rep_4t = quantize_model_streaming_with_options(
            &make_opts(&out_st_4t, ModelOutputFormat::Safetensors, "2G"),
            false,
            Some(4),
        )
        .unwrap();
        let rep_512m = quantize_model_streaming_with_options(
            &make_opts(&out_st_512m, ModelOutputFormat::Safetensors, "512M"),
            false,
            Some(8),
        )
        .unwrap();

        assert_eq!(rep_1t.resolved_threads, 1);
        assert_eq!(rep_4t.resolved_threads, 4);
        assert!(
            rep_512m.resolved_threads <= 2,
            "512M budget must clamp threads to <= 2, got {}",
            rep_512m.resolved_threads
        );
        assert!(rep_1t.num_tensors_quantized >= 4);

        let sha_st_1t = file_sha256(&out_st_1t);
        let sha_st_4t = file_sha256(&out_st_4t);
        let sha_st_512m = file_sha256(&out_st_512m);
        assert_eq!(
            sha_st_1t, sha_st_4t,
            "safetensors 1-thread vs 4-thread SHA-256 must match bit-for-bit"
        );
        assert_eq!(
            sha_st_1t, sha_st_512m,
            "safetensors 1-thread vs 512M RAM-capped SHA-256 must match bit-for-bit"
        );
        assert_eq!(fs::read(&out_st_1t).unwrap(), fs::read(&out_st_4t).unwrap());

        // Verify with 1 thread and 4 threads.
        let v_1t = verify_auto_with_budget(
            out_st_4t.to_str().unwrap(),
            in_st.to_str().unwrap(),
            false,
            "2G",
            Some(1),
        )
        .unwrap();
        let v_4t = verify_auto_with_budget(
            out_st_4t.to_str().unwrap(),
            in_st.to_str().unwrap(),
            false,
            "2G",
            Some(4),
        )
        .unwrap();
        assert_eq!(v_1t["resolved_threads"], json!(1));
        assert_eq!(v_4t["resolved_threads"], json!(4));
        assert_eq!(v_1t["bit_exact_match"], Value::Bool(true));
        assert_eq!(v_4t["bit_exact_match"], Value::Bool(true));
        assert_eq!(v_1t["outcome_lossless_match"], Value::Bool(true));
        assert_eq!(v_4t["outcome_lossless_match"], Value::Bool(true));

        // Dequantize with 1 thread and 4 threads and assert bit-exact original reconstruction.
        let deq_1t = eph.0.join("deq_1t.safetensors");
        let deq_4t = eph.0.join("deq_4t.safetensors");
        let d_1t = dequantize_auto_with_budget(
            out_st_4t.to_str().unwrap(),
            deq_1t.to_str().unwrap(),
            "2G",
            Some(1),
        )
        .unwrap();
        let d_4t = dequantize_auto_with_budget(
            out_st_4t.to_str().unwrap(),
            deq_4t.to_str().unwrap(),
            "2G",
            Some(4),
        )
        .unwrap();
        assert_eq!(d_1t["resolved_threads"], json!(1));
        assert_eq!(d_4t["resolved_threads"], json!(4));
        assert_eq!(file_sha256(&in_st), file_sha256(&deq_1t));
        assert_eq!(file_sha256(&in_st), file_sha256(&deq_4t));

        // 2. LSI4v3 container format: 1-thread vs 4-thread determinism + parallel verify & dequantize.
        let out_lsi4_1t = eph.0.join("quant_1t.lsi4");
        let out_lsi4_4t = eph.0.join("quant_4t.lsi4");
        let l_1t = quantize_model_streaming_with_options(
            &make_opts(&out_lsi4_1t, ModelOutputFormat::Lsi4, "2G"),
            false,
            Some(1),
        )
        .unwrap();
        let l_4t = quantize_model_streaming_with_options(
            &make_opts(&out_lsi4_4t, ModelOutputFormat::Lsi4, "2G"),
            false,
            Some(4),
        )
        .unwrap();
        assert_eq!(l_1t.resolved_threads, 1);
        assert_eq!(l_4t.resolved_threads, 4);
        assert_eq!(
            file_sha256(&out_lsi4_1t),
            file_sha256(&out_lsi4_4t),
            "LSI4v3 1-thread vs 4-thread SHA-256 must match bit-for-bit"
        );
        let vl_4t = verify_auto_with_budget(
            out_lsi4_4t.to_str().unwrap(),
            in_st.to_str().unwrap(),
            false,
            "2G",
            Some(4),
        )
        .unwrap();
        assert_eq!(vl_4t["resolved_threads"], json!(4));
        assert_eq!(vl_4t["bit_exact_match"], Value::Bool(true));

        let deq_lsi4_4t = eph.0.join("deq_lsi4_4t.safetensors");
        let dl_4t = dequantize_auto_with_budget(
            out_lsi4_4t.to_str().unwrap(),
            deq_lsi4_4t.to_str().unwrap(),
            "2G",
            Some(4),
        )
        .unwrap();
        assert_eq!(dl_4t["resolved_threads"], json!(4));
        assert_eq!(file_sha256(&in_st), file_sha256(&deq_lsi4_4t));

        // 3. Compact mode (`accuracy_mode = 1`, `bitwise_strict = false`): exercises `U-D2P-BF16(4)`
        // tile-row parallelism + `H_64` cascade + parallel `decoded_canon` hashing.
        let out_compact_1t = eph.0.join("quant_compact_1t.safetensors");
        let out_compact_4t = eph.0.join("quant_compact_4t.safetensors");
        let make_compact_opts = |out: &Path| QuantizeModelOpts {
            input: in_st.to_string_lossy().to_string(),
            output: out.to_string_lossy().to_string(),
            format: ModelOutputFormat::Safetensors,
            mem_max: "2G".to_string(),
            vram_max: "auto".to_string(),
            bitwise_strict: false,
            accuracy_mode: 1,
            disabled_dtypes_mask: 0,
            max_tensors: None,
        };
        let c_1t = quantize_model_streaming_with_options(&make_compact_opts(&out_compact_1t), false, Some(1))
            .unwrap();
        let c_4t = quantize_model_streaming_with_options(&make_compact_opts(&out_compact_4t), false, Some(4))
            .unwrap();
        assert_eq!(c_1t.resolved_threads, 1);
        assert_eq!(c_4t.resolved_threads, 4);
        assert_eq!(
            file_sha256(&out_compact_1t),
            file_sha256(&out_compact_4t),
            "compact safetensors 1-thread vs 4-thread SHA-256 must match bit-for-bit"
        );
        let vc_4t = verify_auto_with_budget(
            out_compact_4t.to_str().unwrap(),
            in_st.to_str().unwrap(),
            false,
            "2G",
            Some(4),
        )
        .unwrap();
        assert_eq!(vc_4t["resolved_threads"], json!(4));
        assert_eq!(vc_4t["outcome_lossless_match"], Value::Bool(true));
    }
}
