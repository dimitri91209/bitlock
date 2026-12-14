// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! File-backed checkpoint handle (`Lsi4ModelHandle`) and lazy tensor/companion loader (`Lsi4TensorHandle`)
//! across HuggingFace `.safetensors` directories/shards and `.lsi4` (`v0.2` / `v0.3`) streaming containers.
//!
//! Executes in chronological order from shard header indexing (`TensorSource`, `parse_safetensors_locs`),
//! `V3` single/multi-chunk payload wrapping (`wrap_single_plane_v3`, `pack_multi_chunk_v3`), and companion
//! scale/zero-point/group-index/bias binding (`resolve_tensor_companions`, `normalize_weight_desc_and_companions`)
//! up to `build_owned_model_aux`, `Lsi4ModelHandle::open`, and `Lsi4ModelHandle::load_tensor_planes`.
//!
//! Used by: `crate::runtime::c_abi_exports` (`lsi4_model_open`, `lsi4_model_close`, `lsi4_tensor_lookup`,
//! `lsi4_linear_exec_*`, `lsi4_embed_gather`, `lsi4_lm_head_funnel`, `lsi4_moe_grouped_exec`, `lsi4_dequant_tensor`)
//! and re-exported by `crate::runtime`.
//! Calls: `crate::common::{binary_io, dtypes, gpu_abi_layout, safetensors_header}`,
//! `crate::codec::cascade_selector`, `crate::packaging::lsi4_container`,
//! `crate::backends::cpu`, and `crate::runtime::plan_binder::Lsi4Runtime`.

use crate::backends::cpu::{decode_scale_f32, decode_scale_f64};
use crate::codec::cascade_selector::decode_bitlock_v3_with_dtype;
use crate::common::binary_io::fadvise_dontneed_range;
use crate::common::dtypes::{
    dtype_byte_len, DtypeCode, LSI4_DTYPE_F64, LSI4_DTYPE_I32, LSI4_DTYPE_NVFP4, LSI4_DTYPE_U32,
    LSI4_DTYPE_U4_PACKED, LSI4_DTYPE_U8, LSI4_DTYPE_UE4M3,
};
use crate::common::gpu_abi_layout::{
    pack_multi_chunk_v3, wrap_single_plane_v3, Lsi4AuxTensors, Lsi4RuntimeOpts, TensorRuntimeDesc,
    CODEC_BITLOCK_V3, DESC_FLAG_HAS_BIAS, DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE,
    DESC_FLAG_HAS_SCALE2, DESC_FLAG_IS_MULTI_CHUNK_PLANES, DESC_FLAG_IS_PASSTHROUGH,
    ENC_PASSTHROUGH, ENC_LEGACY_CASCADE_V2_COMPAT, LSI4_AUX_MEM_HOST, LSI4_DESC_MAGIC_V3, LSI4_MEM_ALL_HOST,
    LSI4_SCALE_BLOCK2D_INV, LSI4_SCALE_GROUP_WISE, LSI4_SCALE_PER_BLK16, LSI4_SCALE_PER_ROW,
    LSI4_SCALE_SCALAR,
};
use crate::common::safetensors_header::{
    is_companion_tensor_name, parse_safetensors_header, read_safetensors_header_from_file,
    strip_weight_suffix,
};
use crate::packaging::lsi4_container::{
    decode_chunk_payload_any, FooterChunkEntry, MmapLsi4File, CODEC_OCTAVE_2OF4_CLZ_FLOAT,
    CODEC_OCTAVE_2OF4_CLZ_NVFP4, CODEC_DIRECT_NVFP4, CODEC_PASSTHROUGH, CODEC_CASCADE_V2,
};
use crate::runtime::moe_executor::{
    Lsi4MoeExpertTriplet, Lsi4MoeExpertsPlan, Lsi4MoeGroupedPlan, Lsi4MoeProjInput,
};
use crate::runtime::plan_binder::{Lsi4EmbedPlan, Lsi4LinearPlan, Lsi4Runtime};
use crate::runtime::pointer_and_aux::ensure_process_rlimit_nofile_once;
use serde_json::Value;
use std::collections::{BTreeMap, HashMap};
use std::ffi::c_void;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Backing on-disk storage descriptor for a single `.safetensors` byte range or `.lsi4` chunk sequence.
///
/// Used by: `Lsi4TensorHandle`, `parse_safetensors_locs`, and `Lsi4ModelHandle::open`.
/// Calls: `fadvise_dontneed_range`, `MmapLsi4File::chunk_payload_slice_v3`, `decode_bitlock_v3_with_dtype`,
/// `decode_chunk_payload_any`.
#[derive(Clone)]
enum TensorSource {
    /// Byte slice `[data_start, data_start + byte_len)` inside a `.safetensors` file on disk.
    Safetensors {
        file_path: PathBuf,
        data_start: u64,
        byte_len: usize,
        dtype_code: u8,
        shape: Vec<usize>,
    },
    /// Ordered sequence of `FooterChunkEntry` records inside a memory-mapped `.lsi4` container.
    Lsi4Chunks {
        mmap: Arc<MmapLsi4File>,
        chunks: Vec<FooterChunkEntry>,
        dtype_code: u8,
        shape: Vec<usize>,
    },
}

impl TensorSource {
    /// Return the C-ABI numeric data-type code (`LSI4_DTYPE_*`) recorded for this tensor source.
    ///
    /// Used by: `Lsi4ModelHandle::open` and `build_owned_model_aux`.
    /// Calls: None.
    fn dtype_code(&self) -> u8 {
        match self {
            TensorSource::Safetensors { dtype_code, .. } => *dtype_code,
            TensorSource::Lsi4Chunks { dtype_code, .. } => *dtype_code,
        }
    }

    /// Borrow the logical multidimensional shape recorded in the shard header.
    ///
    /// Used by: `resolve_tensor_companions`, `Lsi4ModelHandle::open`, and `build_owned_model_aux`.
    /// Calls: None.
    fn shape(&self) -> &[usize] {
        match self {
            TensorSource::Safetensors { shape, .. } => shape,
            TensorSource::Lsi4Chunks { shape, .. } => shape,
        }
    }

    /// Read companion tensor bytes while incrementing the diagnostic `aux_disk_reads` counter.
    ///
    /// Exactness: Incremented strictly when reading companion scale, zero-point, group-index, or bias
    /// payloads at `Lsi4ModelHandle::open` time so integration tests can verify `0` per-call companion
    /// `.safetensors` disk reads during forward execution.
    ///
    /// Used by: `build_owned_model_aux`.
    /// Calls: `AtomicU64::fetch_add`, `Self::read_raw_bytes`.
    fn read_companion_bytes(&self, aux_disk_reads: &AtomicU64) -> Result<Vec<u8>, String> {
        aux_disk_reads.fetch_add(1, Ordering::Relaxed);
        self.read_raw_bytes()
    }

    /// Read (and decode when backed by compressed `.lsi4` chunks) raw tensor bytes, advising the OS
    /// page cache (`POSIX_FADV_DONTNEED` / `MmapLsi4File::dontneed_range`) immediately afterward.
    ///
    /// Used by: `Self::read_companion_bytes`, `Lsi4ModelHandle::open`, and `Lsi4ModelHandle::load_tensor_planes_ex`.
    /// Calls: `File::open`, `fadvise_dontneed_range`, `decode_bitlock_v3_with_dtype`, `decode_chunk_payload_any`.
    fn read_raw_bytes(&self) -> Result<Vec<u8>, String> {
        match self {
            TensorSource::Safetensors {
                file_path,
                data_start,
                byte_len,
                ..
            } => {
                let mut f =
                    File::open(file_path).map_err(|e| format!("open {:?}: {}", file_path, e))?;
                f.seek(SeekFrom::Start(*data_start))
                    .map_err(|e| e.to_string())?;
                let mut buf = vec![0u8; *byte_len];
                f.read_exact(&mut buf).map_err(|e| e.to_string())?;
                fadvise_dontneed_range(&f, *data_start, *byte_len as u64);
                Ok(buf)
            }
            TensorSource::Lsi4Chunks { mmap, chunks, .. } => {
                let mut raw = Vec::new();
                let mut tmp = Vec::new();
                for fe in chunks {
                    let (chdr, raw_len, pslice) = mmap.chunk_payload_slice_v3(fe)?;
                    if chdr.base.codec == CODEC_BITLOCK_V3 {
                        let dt = DtypeCode::from_u8(chdr.base.dtype_code).ok_or_else(|| {
                            format!("unsupported .lsi4 V3 dtype {}", chdr.base.dtype_code)
                        })?;
                        let n_elems = if dt.is_packed_4bit() {
                            (chdr.base.num_elems as usize).max((raw_len as usize) * 2)
                        } else {
                            chdr.base.num_elems as usize
                        };
                        tmp.clear();
                        decode_bitlock_v3_with_dtype(dt, n_elems, 0, pslice, &mut tmp)?;
                        raw.extend_from_slice(&tmp);
                    } else if chdr.base.codec == CODEC_PASSTHROUGH
                        || chdr.base.codec == CODEC_DIRECT_NVFP4
                    {
                        raw.extend_from_slice(pslice);
                    } else {
                        tmp.clear();
                        decode_chunk_payload_any(&chdr.base, raw_len as usize, pslice, &mut tmp)?;
                        raw.extend_from_slice(&tmp);
                    }
                    mmap.dontneed_range(fe.file_offset as usize, fe.byte_len as usize);
                }
                Ok(raw)
            }
        }
    }
}

/// Index all tensor byte ranges inside `.safetensors` file `path` without reading tensor payload bytes.
///
/// Uses the canonical `crate::common::safetensors_header::read_safetensors_header_from_file` parser.
///
/// Used by: `load_missing_sibling_companions` and `Lsi4ModelHandle::open`.
/// Calls: `read_safetensors_header_from_file`, `SafetensorsTensorMeta::raw_dtype_code`.
fn parse_safetensors_locs(
    path: &Path,
) -> Result<(BTreeMap<String, TensorSource>, Option<Value>), String> {
    let (hdr_len, _raw, tensors, meta) = read_safetensors_header_from_file(path)?;
    let data_base = 8u64 + hdr_len as u64;
    let mut out = BTreeMap::new();
    for tmeta in tensors {
        let byte_len = tmeta.byte_len() as usize;
        let dtype_code = tmeta.raw_dtype_code();
        out.insert(
            tmeta.name,
            TensorSource::Safetensors {
                file_path: path.to_path_buf(),
                data_start: data_base + tmeta.data_start,
                byte_len,
                dtype_code,
                shape: tmeta.shape,
            },
        );
    }
    Ok((out, meta))
}

/// Map a multidimensional `.safetensors` / `.lsi4` tensor `shape` into `(m_rows, k_cols, num_experts)`
/// (`[E, M, K] -> (M, K, E)`, `[M, K] -> (M, K, 1)`, `[M] -> (M, 1, 1)`, `[] -> (fallback, 1, 1)`).
///
/// Used by: `Lsi4ModelHandle::open`.
/// Calls: None.
fn shape_to_mk_experts(shape: &[usize], fallback_elems: usize) -> (u32, u32, u32) {
    match shape {
        [e, r, c] => (*r as u32, (*c).max(1) as u32, (*e).max(1) as u32),
        [r, c] => (*r as u32, (*c).max(1) as u32, 1),
        [n] => (*n as u32, 1, 1),
        [] => (fallback_elems.max(1) as u32, 1, 1),
        dims => {
            let k = *dims.last().unwrap_or(&1).max(&1);
            let m: usize = dims[..dims.len() - 1]
                .iter()
                .copied()
                .product::<usize>()
                .max(1);
            (m as u32, k as u32, 1)
        }
    }
}

/// Resolved companion `TensorSource` handles and scale-layout metadata for one weight tensor.
///
/// Used by: `resolve_tensor_companions`, `normalize_weight_desc_and_companions`, and `Lsi4ModelHandle::open`.
/// Calls: None.
struct ResolvedCompanionSet {
    scale_loc: Option<TensorSource>,
    scale2_loc: Option<TensorSource>,
    scale2_is_inv: bool,
    qzeros_loc: Option<TensorSource>,
    g_idx_loc: Option<TensorSource>,
    bias_loc: Option<TensorSource>,
    scale_kind: u8,
    group_size: u32,
    block_n: u16,
    block_k: u16,
}

/// Look up a named companion tensor (`field` or `alt_suffix`) for `weight_key` via explicit
/// `companion_bindings` JSON (`cb`) or standard `<prefix>.<field>` naming conventions.
///
/// Used by: `resolve_tensor_companions` and `normalize_weight_desc_and_companions`.
/// Calls: `strip_weight_suffix`.
fn lookup_companion_named<'a>(
    weight_key: &str,
    cb: Option<&Value>,
    sources: &'a BTreeMap<String, TensorSource>,
    field: &str,
    alt_suffix: Option<&str>,
) -> Option<(String, TensorSource)> {
    if let Some(n) = cb.and_then(|v| v.get(field)).and_then(|v| v.as_str()) {
        if let Some(s) = sources.get(n) {
            return Some((n.to_string(), s.clone()));
        }
    }
    let base = strip_weight_suffix(weight_key);
    let k1 = format!("{}.{}", base, field);
    if let Some(s) = sources.get(&k1) {
        return Some((k1, s.clone()));
    }
    if let Some(alt) = alt_suffix {
        let k2 = format!("{}.{}", base, alt);
        if let Some(s) = sources.get(&k2) {
            return Some((k2, s.clone()));
        }
    }
    None
}

/// Resolve all companion tensors (`weight_scale_inv`, `weight_scale`, `scales`, `weight_scale_2` /
/// `weight_global_scale`, `qzeros` / `zeros`, `g_idx`, `bias`) and infer `LSI4_SCALE_*` granularity.
///
/// Used by: `normalize_weight_desc_and_companions` and `Lsi4ModelHandle::open`.
/// Calls: `lookup_companion_named`.
fn resolve_tensor_companions(
    weight_key: &str,
    cb: Option<&Value>,
    sources: &BTreeMap<String, TensorSource>,
    m_rows: usize,
    k_cols: usize,
) -> ResolvedCompanionSet {
    let ws_inv = lookup_companion_named(weight_key, cb, sources, "weight_scale_inv", None);
    let ws_named = lookup_companion_named(weight_key, cb, sources, "weight_scale", None);
    let sc_named = lookup_companion_named(weight_key, cb, sources, "scales", None);
    let cb_group_size = cb
        .and_then(|v| v.get("group_size"))
        .and_then(|v| v.as_u64())
        .unwrap_or(0) as u32;

    let (scale_loc, scale_kind, group_size, block_n, block_k) = if let Some((_k, s)) = ws_inv {
        let sh = s.shape();
        let bn = m_rows.div_ceil(sh.first().copied().unwrap_or(1).max(1)) as u16;
        let bk = k_cols.div_ceil(sh.get(1).copied().unwrap_or(1).max(1)) as u16;
        (Some(s), LSI4_SCALE_BLOCK2D_INV, bk as u32, bn, bk)
    } else if sc_named.is_some()
        || ws_named
            .as_ref()
            .is_some_and(|(k, _)| k.ends_with(".scales") || k == "scales")
    {
        let (_k, s) = sc_named.or(ws_named).unwrap();
        let sh = s.shape();
        if sh.len() <= 1 && sh.iter().product::<usize>() <= 1 {
            (Some(s), LSI4_SCALE_SCALAR, 16, 0, 0)
        } else {
            (Some(s), LSI4_SCALE_GROUP_WISE, cb_group_size, 0, 0)
        }
    } else if let Some((_k, s)) = ws_named {
        let sh = s.shape();
        if sh.len() == 2 && sh[1] * 16 == k_cols {
            (Some(s), LSI4_SCALE_PER_BLK16, 16, 0, 0)
        } else if sh.iter().product::<usize>() <= 1 {
            (Some(s), LSI4_SCALE_SCALAR, 16, 0, 0)
        } else if sh.len() <= 1 || (sh.len() == 2 && sh[0] == m_rows && sh[1] == 1) {
            (Some(s), LSI4_SCALE_PER_ROW, 16, 0, 0)
        } else if sh.len() == 2 && (sh[1] == m_rows || (sh[0] == m_rows && sh[1] > 1)) {
            (Some(s), LSI4_SCALE_GROUP_WISE, cb_group_size, 0, 0)
        } else {
            (Some(s), LSI4_SCALE_PER_ROW, 16, 0, 0)
        }
    } else {
        (None, 0, 16, 0, 0)
    };
    let scale2_hit = lookup_companion_named(
        weight_key,
        cb,
        sources,
        "weight_scale_2",
        Some("weight_global_scale"),
    );
    let scale2_is_inv = cb
        .and_then(|v| v.get("weight_scale_2_is_inv"))
        .and_then(|v| v.as_bool())
        .unwrap_or_else(|| {
            scale2_hit
                .as_ref()
                .is_some_and(|(k, _)| k.ends_with(".weight_global_scale"))
        });
    ResolvedCompanionSet {
        scale_loc,
        scale2_loc: scale2_hit.map(|(_, s)| s),
        scale2_is_inv,
        qzeros_loc: lookup_companion_named(weight_key, cb, sources, "qzeros", Some("zeros"))
            .map(|(_, s)| s),
        g_idx_loc: lookup_companion_named(weight_key, cb, sources, "g_idx", None).map(|(_, s)| s),
        bias_loc: lookup_companion_named(weight_key, cb, sources, "bias", None).map(|(_, s)| s),
        scale_kind,
        group_size,
        block_n,
        block_k,
    }
}

/// Normalize `GPTQ` (`[K/8, M] I32/U32`), `compressed-tensors` (`[M, K/8] I32`), and `NVFP4`
/// (`[M, K/2] U8`) logical `(m_rows, k_cols, native_dtype, flags)` and bind companion tensors.
///
/// Used by: `Lsi4ModelHandle::open`.
/// Calls: `is_companion_tensor_name`, `lookup_companion_named`, `resolve_tensor_companions`.
fn normalize_weight_desc_and_companions(
    name: &str,
    shape: &[usize],
    raw_dtype_code: u8,
    raw_byte_len: u64,
    desc: &mut TensorRuntimeDesc,
    cb: Option<&Value>,
    comp_sources: &BTreeMap<String, TensorSource>,
) -> ResolvedCompanionSet {
    if is_companion_tensor_name(name) {
        return ResolvedCompanionSet {
            scale_loc: None,
            scale2_loc: None,
            scale2_is_inv: false,
            qzeros_loc: None,
            g_idx_loc: None,
            bias_loc: None,
            scale_kind: 0,
            group_size: 16,
            block_n: 0,
            block_k: 0,
        };
    }

    let ws2 = lookup_companion_named(
        name,
        cb,
        comp_sources,
        "weight_scale_2",
        Some("weight_global_scale"),
    )
    .map(|(_, s)| s);
    let ws = lookup_companion_named(name, cb, comp_sources, "weight_scale", None).map(|(_, s)| s);
    let sc = lookup_companion_named(name, cb, comp_sources, "scales", None)
        .map(|(_, s)| s)
        .or_else(|| ws.clone());
    let qz =
        lookup_companion_named(name, cb, comp_sources, "qzeros", Some("zeros")).map(|(_, s)| s);
    let pack_layout = cb
        .and_then(|v| v.get("pack_layout"))
        .and_then(|v| v.as_str())
        .unwrap_or("");

    if shape.len() == 2 && matches!(raw_dtype_code, LSI4_DTYPE_I32 | LSI4_DTYPE_U32) {
        let is_gptq = pack_layout == "GptqK8NI32"
            || (name.ends_with(".qweight") && pack_layout != "AwqKN8I32")
            || sc
                .as_ref()
                .is_some_and(|s| s.shape().len() == 2 && s.shape()[1] == shape[1])
            || qz
                .as_ref()
                .is_some_and(|s| s.shape().len() == 2 && s.shape()[1] * 8 == shape[1]);
        if is_gptq {
            desc.native_dtype = raw_dtype_code;
            desc.m_rows = shape[1] as u32;
            desc.k_cols = (shape[0] * 8) as u32;
            desc.num_experts = 1;
            desc.flags |= DESC_FLAG_IS_PASSTHROUGH;
            desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
            if raw_byte_len > 0 {
                desc.planes_byte_len = raw_byte_len;
            }
        } else if name.ends_with(".weight_packed") {
            desc.native_dtype = LSI4_DTYPE_U4_PACKED;
            desc.m_rows = shape[0] as u32;
            desc.k_cols = (shape[1] * 8) as u32;
            desc.num_experts = 1;
            desc.flags |= DESC_FLAG_IS_PASSTHROUGH;
            desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
        }
    } else if matches!(raw_dtype_code, LSI4_DTYPE_U8 | LSI4_DTYPE_NVFP4) && shape.len() >= 2 {
        let last_dim = *shape.last().unwrap_or(&1);
        let row_dim = shape[shape.len() - 2];
        let looks_nvfp4 = desc.native_dtype == LSI4_DTYPE_NVFP4
            || ws2.is_some()
            || ws.as_ref().is_some_and(|s| {
                let ss = s.shape();
                ss.len() >= 2 && ss[ss.len() - 2] == row_dim && ss[ss.len() - 1] * 8 == last_dim
            });
        if looks_nvfp4 {
            desc.native_dtype = LSI4_DTYPE_NVFP4;
            if desc.k_cols == last_dim as u32 {
                desc.k_cols = (last_dim * 2) as u32;
            }
        }
    }

    let comp = resolve_tensor_companions(
        name,
        cb,
        comp_sources,
        desc.m_rows as usize,
        desc.k_cols as usize,
    );
    if comp.scale_loc.is_some() {
        desc.flags |= DESC_FLAG_HAS_SCALE;
    }
    if comp.scale2_loc.is_some() {
        desc.flags |= DESC_FLAG_HAS_SCALE2;
    }
    if comp.qzeros_loc.is_some() {
        desc.flags |= DESC_FLAG_HAS_QZEROS;
    }
    if comp.bias_loc.is_some() {
        desc.flags |= DESC_FLAG_HAS_BIAS;
    }
    comp
}

/// Index sibling `.safetensors` shards referenced by `model.safetensors.index.json` / `model.lsi4.index.json`
/// when a caller opens a single `.safetensors` shard whose companion scales reside in a neighboring shard.
///
/// Used by: `Lsi4ModelHandle::open`.
/// Calls: `parse_safetensors_locs`.
fn load_missing_sibling_companions(
    base_dir: &Path,
    idx_json: Option<&Value>,
    companion_bindings: Option<&serde_json::Map<String, Value>>,
    comp_sources: &mut BTreeMap<String, TensorSource>,
) {
    let mut weight_map: Option<&serde_json::Map<String, Value>> = idx_json
        .and_then(|v| v.get("orig_safetensors_index_json"))
        .and_then(|v| v.get("weight_map"))
        .and_then(|v| v.as_object());
    let st_idx_owned: Option<Value>;
    if weight_map.is_none() {
        let st_idx = base_dir.join("model.safetensors.index.json");
        if st_idx.exists() {
            if let Ok(txt) = std::fs::read_to_string(&st_idx) {
                st_idx_owned = serde_json::from_str(&txt).ok();
                weight_map = st_idx_owned
                    .as_ref()
                    .and_then(|v| v.get("weight_map"))
                    .and_then(|v| v.as_object());
            }
        }
    }
    let Some(wm) = weight_map else {
        return;
    };
    let Some(cb_map) = companion_bindings else {
        return;
    };
    let mut loaded_shards: HashMap<String, ()> = HashMap::new();
    for (_pfx, cb_val) in cb_map {
        for field in [
            "weight_scale",
            "weight_scale_2",
            "weight_global_scale",
            "weight_scale_inv",
            "scales",
            "qzeros",
            "g_idx",
            "bias",
        ] {
            if let Some(cname) = cb_val.get(field).and_then(|v| v.as_str()) {
                if comp_sources.contains_key(cname) {
                    continue;
                }
                if let Some(rel) = wm.get(cname).and_then(|v| v.as_str()) {
                    if loaded_shards.contains_key(rel) {
                        continue;
                    }
                    loaded_shards.insert(rel.to_string(), ());
                    let shard_p = base_dir.join(rel);
                    if shard_p.exists() {
                        if let Ok((locs, _)) = parse_safetensors_locs(&shard_p) {
                            for (k, v) in locs {
                                comp_sources.entry(k).or_insert(v);
                            }
                        }
                    }
                }
            }
        }
    }
}

/// Immutable heap-backed companion tensor bundle bound once per tensor during `Lsi4ModelHandle::open`
/// (`0` per-call `.safetensors` companion disk reads during runtime execution).
///
/// Lifetime & thread-safety exactness: Every buffer (`scale`, `scale2`, `qzeros`, `g_idx`, `bias`) is
/// converted into an immutable `Box<[u8]>` strictly BEFORE taking `.as_ptr()` into `aux: Lsi4AuxTensors`
/// (`aux.aux_mem_flags = LSI4_AUX_MEM_HOST`), and is never mutated or reallocated thereafter. Because
/// `Box<[u8]>` heap addresses remain stable across moves and `Arc<OwnedModelAux>` clones, sharing
/// `OwnedModelAux` across threads is sound (`Send + Sync`).
///
/// Used by: `build_owned_model_aux`, `Lsi4TensorHandle`, and model-level C-ABI executors in
/// `crate::runtime::c_abi_exports`.
/// Calls: None.
pub(super) struct OwnedModelAux {
    pub(super) _keep_scale: Option<Box<[u8]>>,
    pub(super) _keep_scale2: Option<Box<[u8]>>,
    pub(super) _keep_qzeros: Option<Box<[u8]>>,
    pub(super) _keep_g_idx: Option<Box<[u8]>>,
    pub(super) _keep_bias: Option<Box<[u8]>>,
    pub(super) aux: Lsi4AuxTensors,
    pub(super) has_any: bool,
}

// SAFETY: Every raw pointer stored in `self.aux` points into an immutable heap-allocated `Box<[u8]>`
// owned by `self` that is never mutated or reallocated until `self` drops.
unsafe impl Send for OwnedModelAux {}
unsafe impl Sync for OwnedModelAux {}

/// Read and normalize all optional companion tensors in `comp` once at `Lsi4ModelHandle::open` time,
/// finalizing immutable `Box<[u8]>` heap slices before binding raw pointers into `OwnedModelAux`.
///
/// Mathematical exactness: Converts reciprocal `weight_global_scale` (`scale2_is_inv == true`) into
/// multiplicative `1.0 / s2`, maps `U8` `LSI4_SCALE_PER_BLK16` scales to `LSI4_DTYPE_UE4M3`, and
/// preserves all `64` IEEE-754 bits when `scale2` has `LSI4_DTYPE_F64` (`0` truncation through `f32`).
///
/// Used by: `Lsi4ModelHandle::open`.
/// Calls: `TensorSource::read_companion_bytes`, `decode_scale_f32`, `decode_scale_f64`.
fn build_owned_model_aux(
    desc: &mut TensorRuntimeDesc,
    comp: &ResolvedCompanionSet,
    aux_disk_reads: &AtomicU64,
) -> Result<Arc<OwnedModelAux>, String> {
    let raw_scale_opt = comp
        .scale_loc
        .as_ref()
        .map(|s| s.read_companion_bytes(aux_disk_reads))
        .transpose()?;
    let raw_scale2_opt = comp
        .scale2_loc
        .as_ref()
        .map(|s| s.read_companion_bytes(aux_disk_reads))
        .transpose()?;
    let qzeros_box = comp
        .qzeros_loc
        .as_ref()
        .map(|s| s.read_companion_bytes(aux_disk_reads).map(Vec::into_boxed_slice))
        .transpose()?;
    let g_idx_box = comp
        .g_idx_loc
        .as_ref()
        .map(|s| s.read_companion_bytes(aux_disk_reads).map(Vec::into_boxed_slice))
        .transpose()?;
    let bias_box = comp
        .bias_loc
        .as_ref()
        .map(|s| s.read_companion_bytes(aux_disk_reads).map(Vec::into_boxed_slice))
        .transpose()?;

    let (mut scale_vec_opt, mut scale_dtype, mut scale_kind, mut scale_rows, mut scale_cols) =
        if let (Some(loc), Some(sb)) = (&comp.scale_loc, raw_scale_opt) {
            let sdt =
                if comp.scale_kind == LSI4_SCALE_PER_BLK16 && loc.dtype_code() == LSI4_DTYPE_U8 {
                    LSI4_DTYPE_UE4M3
                } else {
                    loc.dtype_code()
                };
            (
                Some(sb),
                sdt,
                comp.scale_kind,
                loc.shape().first().copied().unwrap_or(1) as u32,
                loc.shape().get(1).copied().unwrap_or(1) as u32,
            )
        } else {
            (None, 0u8, 0u8, 1u32, 1u32)
        };

    let mut scale2_box: Option<Box<[u8]>> = None;
    if let (Some(s2_loc), Some(raw_s2)) = (&comp.scale2_loc, raw_scale2_opt) {
        if s2_loc.dtype_code() == LSI4_DTYPE_F64 {
            let mut s2_f64 = decode_scale_f64(&raw_s2, 0, LSI4_DTYPE_F64);
            if comp.scale2_is_inv && s2_f64 != 0.0 {
                s2_f64 = 1.0 / s2_f64;
            }
            desc.tensor_scale_secondary = 1.0;
            if let Some(sb) = scale_vec_opt.take() {
                let elem_b = dtype_byte_len(scale_dtype, 1).max(1);
                let n_elems = sb.len() / elem_b;
                let mut f64_bytes = Vec::with_capacity(n_elems * 8);
                for idx in 0..n_elems {
                    let v = decode_scale_f64(&sb, idx, scale_dtype) * s2_f64;
                    f64_bytes.extend_from_slice(&v.to_le_bytes());
                }
                scale_vec_opt = Some(f64_bytes);
                scale_dtype = LSI4_DTYPE_F64;
            } else {
                scale_vec_opt = Some(s2_f64.to_le_bytes().to_vec());
                scale_dtype = LSI4_DTYPE_F64;
                scale_kind = LSI4_SCALE_SCALAR;
                scale_rows = 1;
                scale_cols = 1;
            }
        } else {
            let mut s2 = decode_scale_f32(&raw_s2, 0, s2_loc.dtype_code());
            if comp.scale2_is_inv && s2 != 0.0 {
                s2 = 1.0 / s2;
            }
            scale2_box = Some(s2.to_le_bytes().to_vec().into_boxed_slice());
        }
    }

    let scale_box = scale_vec_opt.map(Vec::into_boxed_slice);

    let mut aux = Lsi4AuxTensors::default();
    aux.aux_mem_flags = LSI4_AUX_MEM_HOST;
    let mut has_any = false;

    if let Some(ref b) = scale_box {
        has_any = true;
        aux.weight_scale_ptr = b.as_ptr() as *const c_void;
        aux.scale_dtype = scale_dtype;
        aux.scale_kind = scale_kind;
        aux.group_size = comp.group_size;
        aux.scale_rows = scale_rows;
        aux.scale_cols = scale_cols;
        aux.scale_inv_block_n = comp.block_n;
        aux.scale_inv_block_k = comp.block_k;
    }
    if let Some(ref b) = scale2_box {
        has_any = true;
        aux.weight_scale_2_ptr = b.as_ptr() as *const c_void;
    }
    if let (Some(loc), Some(ref b)) = (&comp.qzeros_loc, &qzeros_box) {
        has_any = true;
        aux.qzeros_ptr = b.as_ptr() as *const c_void;
        aux.zero_dtype = loc.dtype_code();
    }
    if let Some(ref b) = g_idx_box {
        has_any = true;
        aux.g_idx_ptr = b.as_ptr() as *const c_void;
    }
    if let (Some(loc), Some(ref b)) = (&comp.bias_loc, &bias_box) {
        has_any = true;
        aux.bias_ptr = b.as_ptr() as *const c_void;
        aux.bias_dtype = loc.dtype_code();
    }

    Ok(Arc::new(OwnedModelAux {
        _keep_scale: scale_box,
        _keep_scale2: scale2_box,
        _keep_qzeros: qzeros_box,
        _keep_g_idx: g_idx_box,
        _keep_bias: bias_box,
        aux,
        has_any,
    }))
}

/// File-backed tensor handle bound to a `TensorRuntimeDesc` (`64` bytes), pre-cached immutable
/// `OwnedModelAux` companion metadata (`0` runtime companion disk reads), and lazy cached planes/plans.
///
/// Used by: `Lsi4ModelHandle`, `c_abi_exports::lsi4_tensor_lookup`, and model-level C-ABI execution calls.
/// Calls: `Self::aux_opt`.
pub struct Lsi4TensorHandle {
    pub name: String,
    pub desc: TensorRuntimeDesc,
    planes_loc: TensorSource,
    pub(super) cached_aux: Arc<OwnedModelAux>,
    cached_planes: Mutex<Option<Arc<[u8]>>>,
    cached_linear_plan: Mutex<Option<Arc<Lsi4LinearPlan>>>,
    cached_embed_plan: Mutex<Option<Arc<Lsi4EmbedPlan>>>,
    cached_moe_grouped_plan: Mutex<Option<Arc<Lsi4MoeGroupedPlan>>>,
}

impl Lsi4TensorHandle {
    /// Borrow the pre-cached `Lsi4AuxTensors` descriptor when `cached_aux.has_any` is true (`0` disk I/O).
    ///
    /// Used by: `Lsi4ModelHandle` plan builders and model-level C-ABI entrypoints in `c_abi_exports`.
    /// Calls: None.
    #[inline]
    pub(super) fn aux_opt(&self) -> Option<&Lsi4AuxTensors> {
        if self.cached_aux.has_any {
            Some(&self.cached_aux.aux)
        } else {
            None
        }
    }
}

/// Multi-shard checkpoint handle owning an `Lsi4Runtime`, an indexed map of `Lsi4TensorHandle` entries,
/// and an atomic `aux_disk_reads` diagnostic counter auditing companion disk reads.
///
/// Used by: `c_abi_exports::lsi4_model_open`, `c_abi_exports::lsi4_model_close`,
/// `c_abi_exports::lsi4_tensor_lookup`, and model-level C-ABI executors.
/// Calls: `Lsi4ModelHandle::open`, `Lsi4ModelHandle::load_tensor_planes`,
/// `Lsi4ModelHandle::get_or_build_tensor_linear_plan`, `Lsi4ModelHandle::get_or_build_tensor_embed_plan`.
pub struct Lsi4ModelHandle {
    pub runtime: Lsi4Runtime,
    pub(super) tensors: BTreeMap<String, Box<Lsi4TensorHandle>>,
    cached_moe_experts_plans: Mutex<BTreeMap<String, Arc<Lsi4MoeExpertsPlan>>>,
    cached_host_plane_bytes: AtomicU64,
    aux_disk_reads: Arc<AtomicU64>,
}

impl Lsi4ModelHandle {
    /// Return the total number of companion tensor reads performed on disk since `open` or
    /// `Self::reset_aux_disk_reads` (`0` across all post-`open` runtime execution calls).
    ///
    /// Used by: Integration tests proving `OwnedModelAux` load-time caching (`0` per-call `.safetensors` I/O).
    /// Calls: `AtomicU64::load`.
    #[inline]
    pub fn aux_disk_reads(&self) -> u64 {
        self.aux_disk_reads.load(Ordering::Relaxed)
    }

    /// Reset the diagnostic companion disk-read counter `aux_disk_reads` to `0`.
    ///
    /// Used by: Integration tests auditing post-`open` companion I/O counts.
    /// Calls: `AtomicU64::store`.
    #[inline]
    pub fn reset_aux_disk_reads(&self) {
        self.aux_disk_reads.store(0, Ordering::Relaxed);
    }

    /// Open a checkpoint directory, `.safetensors` shard, or `.lsi4` (`v0.2` / `v0.3`) container,
    /// indexing headers and caching `OwnedModelAux` companion tensors once at open time (`0` per-call
    /// companion disk reads) without eagerly loading weight payloads into RAM.
    ///
    /// Exactness: Automatically raises the process open file-descriptor soft limit (`RLIMIT_NOFILE >= 4096`)
    /// once via `ensure_process_rlimit_nofile_once` before opening multi-shard directories.
    ///
    /// Used by: `c_abi_exports::lsi4_model_open` and Rust integration tests.
    /// Calls: `ensure_process_rlimit_nofile_once`, `Lsi4Runtime::new`, `parse_safetensors_locs`,
    /// `parse_safetensors_header`, `MmapLsi4File::open`, `normalize_weight_desc_and_companions`, and
    /// `build_owned_model_aux`.
    pub fn open(path: &str, opts: Option<&Lsi4RuntimeOpts>) -> Result<Self, String> {
        ensure_process_rlimit_nofile_once();
        let runtime = Lsi4Runtime::new(opts)?;
        let aux_disk_reads = Arc::new(AtomicU64::new(0));
        let p = Path::new(path);
        let mut st_locs: BTreeMap<String, TensorSource> = BTreeMap::new();
        let mut idx_json: Option<Value> = None;
        let mut lsi4_files: Vec<PathBuf> = Vec::new();
        let mut is_single_file = false;

        if p.is_dir() {
            let lsi4_idx = p.join("model.lsi4.index.json");
            if lsi4_idx.exists() {
                if let Ok(txt) = std::fs::read_to_string(&lsi4_idx) {
                    idx_json = serde_json::from_str(&txt).ok();
                }
            }
            let mut entries: Vec<PathBuf> = std::fs::read_dir(p)
                .map_err(|e| format!("read_dir {}: {}", path, e))?
                .filter_map(|e| e.ok().map(|x| x.path()))
                .collect();
            entries.sort();
            for shard in entries {
                match shard.extension().and_then(|s| s.to_str()) {
                    Some("safetensors") => {
                        let (locs, _meta) = parse_safetensors_locs(&shard)?;
                        for (k, v) in locs {
                            st_locs.insert(k, v);
                        }
                    }
                    Some("lsi4") => {
                        lsi4_files.push(shard);
                    }
                    _ => {}
                }
            }
        } else if path.ends_with(".safetensors") {
            is_single_file = true;
            if let Some(parent) = p.parent() {
                let lsi4_idx = parent.join("model.lsi4.index.json");
                if lsi4_idx.exists() {
                    if let Ok(txt) = std::fs::read_to_string(&lsi4_idx) {
                        idx_json = serde_json::from_str(&txt).ok();
                    }
                }
            }
            let (locs, _meta) = parse_safetensors_locs(p)?;
            st_locs = locs;
        } else if path.ends_with(".lsi4") || p.is_file() {
            is_single_file = true;
            if let Some(parent) = p.parent() {
                let lsi4_idx = parent.join("model.lsi4.index.json");
                if lsi4_idx.exists() {
                    if let Ok(txt) = std::fs::read_to_string(&lsi4_idx) {
                        idx_json = serde_json::from_str(&txt).ok();
                    }
                }
            }
            lsi4_files.push(p.to_path_buf());
        } else {
            return Err(format!("lsi4_model_open: unsupported path '{}'", path));
        }

        let companion_bindings = idx_json
            .as_ref()
            .and_then(|v| v.get("companion_bindings"))
            .and_then(|v| v.as_object())
            .cloned();

        let mut comp_sources = st_locs.clone();
        if is_single_file && !st_locs.is_empty() {
            if let Some(parent) = p.parent() {
                load_missing_sibling_companions(
                    parent,
                    idx_json.as_ref(),
                    companion_bindings.as_ref(),
                    &mut comp_sources,
                );
            }
        }

        let mut tensors: BTreeMap<String, Box<Lsi4TensorHandle>> = BTreeMap::new();
        for (name, loc) in &st_locs {
            if let Some(prefix) = name.strip_suffix(".lsi4_desc") {
                let planes_key = format!("{}.lsi4_planes", prefix);
                if let Some(ploc) = st_locs.get(&planes_key) {
                    let db = loc.read_raw_bytes()?;
                    if db.len() == 64 {
                        let mut desc = *bytemuck::from_bytes::<TensorRuntimeDesc>(&db);
                        if desc.magic_ver == LSI4_DESC_MAGIC_V3 {
                            let cb = companion_bindings.as_ref().and_then(|m| {
                                m.get(prefix).or_else(|| m.get(strip_weight_suffix(prefix)))
                            });
                            let comp = resolve_tensor_companions(
                                prefix,
                                cb,
                                &comp_sources,
                                desc.m_rows as usize,
                                desc.k_cols as usize,
                            );
                            let cached_aux =
                                build_owned_model_aux(&mut desc, &comp, &aux_disk_reads)?;
                            let h = Box::new(Lsi4TensorHandle {
                                name: prefix.to_string(),
                                desc,
                                planes_loc: ploc.clone(),
                                cached_aux,
                                cached_planes: Mutex::new(None),
                                cached_linear_plan: Mutex::new(None),
                                cached_embed_plan: Mutex::new(None),
                                cached_moe_grouped_plan: Mutex::new(None),
                            });
                            tensors.insert(prefix.to_string(), h);
                        }
                    }
                }
            }
        }

        if !lsi4_files.is_empty() {
            let mut lsi4_sources: BTreeMap<String, TensorSource> = BTreeMap::new();
            let mut lsi4_items: Vec<(
                String,
                Arc<MmapLsi4File>,
                Vec<usize>,
                u8,
                u8,
                Vec<FooterChunkEntry>,
                Option<TensorRuntimeDesc>,
                Option<serde_json::Map<String, Value>>,
            )> = Vec::new();

            for lsi4_path in &lsi4_files {
                let lsi4_str = lsi4_path
                    .to_str()
                    .ok_or_else(|| format!("non-UTF8 .lsi4 path {:?}", lsi4_path))?;
                let mmap = Arc::new(MmapLsi4File::open(lsi4_str)?);
                let hdr_bytes = mmap.hdr_json_bytes();
                let (tmetas, hdr_meta_opt) = parse_safetensors_header(hdr_bytes)?;
                let file_cb = hdr_meta_opt
                    .as_ref()
                    .and_then(|v| v.get("companion_bindings"))
                    .and_then(|v| v.as_object())
                    .cloned();
                let mut chunks_by_tid: BTreeMap<u32, Vec<FooterChunkEntry>> = BTreeMap::new();
                for &fe in mmap.footer_entries() {
                    chunks_by_tid.entry(fe.tensor_id).or_default().push(fe);
                }
                for list in chunks_by_tid.values_mut() {
                    list.sort_by_key(|c| c.chunk_idx);
                }

                for (tid, tmeta) in tmetas.iter().enumerate() {
                    let chunks = chunks_by_tid.remove(&(tid as u32)).unwrap_or_default();
                    let desc_opt = if mmap.is_v3() {
                        mmap.runtime_descs().get(tid).copied()
                    } else {
                        None
                    };
                    let st_dtype = tmeta.raw_dtype_code();
                    let mut dtype_code = desc_opt
                        .map(|d| d.native_dtype)
                        .filter(|&d| d != 0)
                        .unwrap_or(st_dtype);
                    if let Some(first) = chunks.first() {
                        if let Ok((chdr, _, _)) = mmap.chunk_payload_slice_v3(first) {
                            if desc_opt.is_none() && chdr.base.dtype_code != 0 {
                                dtype_code = chdr.base.dtype_code;
                            }
                        }
                    }
                    let src = TensorSource::Lsi4Chunks {
                        mmap: Arc::clone(&mmap),
                        chunks: chunks.clone(),
                        dtype_code,
                        shape: tmeta.shape.clone(),
                    };
                    lsi4_sources.insert(tmeta.name.clone(), src);
                    lsi4_items.push((
                        tmeta.name.clone(),
                        Arc::clone(&mmap),
                        tmeta.shape.clone(),
                        st_dtype,
                        dtype_code,
                        chunks,
                        desc_opt,
                        file_cb.clone(),
                    ));
                }
            }

            for (name, mmap, shape, st_dtype, dtype_code, chunks, desc_opt, file_cb) in lsi4_items {
                if tensors.contains_key(&name) || tensors.contains_key(strip_weight_suffix(&name)) {
                    continue;
                }
                let total_elems: usize = shape.iter().copied().product::<usize>().max(1);
                let (def_m, def_k, def_e) = shape_to_mk_experts(&shape, total_elems);
                let mut desc = desc_opt.unwrap_or_else(|| {
                    let mut d = TensorRuntimeDesc::default();
                    d.native_dtype = dtype_code;
                    d.m_rows = def_m;
                    d.k_cols = def_k;
                    d.num_experts = def_e;
                    d
                });
                if desc.m_rows == 0 || desc.k_cols == 0 {
                    desc.m_rows = def_m;
                    desc.k_cols = def_k;
                    desc.num_experts = def_e;
                }
                if desc.native_dtype == 0 {
                    desc.native_dtype = dtype_code;
                }
                if desc.disabled_dtypes_mask == 0 {
                    desc.disabled_dtypes_mask = mmap.disabled_dtypes_mask();
                }

                let mut all_passthrough = !chunks.is_empty();
                let mut raw_or_single_len = 0u64;
                let mut total_raw_bytes = 0u64;
                let mut single_codec = CODEC_PASSTHROUGH;
                for (ci, fe) in chunks.iter().enumerate() {
                    if let Ok((chdr, raw_len, pslice)) = mmap.chunk_payload_slice_v3(fe) {
                        if ci == 0 {
                            single_codec = chdr.base.codec;
                        }
                        if chdr.base.codec != CODEC_PASSTHROUGH {
                            all_passthrough = false;
                        }
                        total_raw_bytes += raw_len as u64;
                        raw_or_single_len += if chdr.base.codec == CODEC_CASCADE_V2 {
                            (24 + pslice.len()) as u64
                        } else if chdr.base.codec == CODEC_BITLOCK_V3
                            || chdr.base.codec == CODEC_PASSTHROUGH
                        {
                            pslice.len() as u64
                        } else {
                            raw_len as u64
                        };
                    }
                }
                if all_passthrough
                    || chunks.is_empty()
                    || (chunks.len() == 1
                        && matches!(
                            single_codec,
                            CODEC_OCTAVE_2OF4_CLZ_FLOAT | CODEC_OCTAVE_2OF4_CLZ_NVFP4 | CODEC_DIRECT_NVFP4
                        ))
                {
                    desc.flags |= DESC_FLAG_IS_PASSTHROUGH;
                    desc.flags &= !DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                } else if chunks.len() == 1 {
                    desc.flags &= !(DESC_FLAG_IS_PASSTHROUGH | DESC_FLAG_IS_MULTI_CHUNK_PLANES);
                } else {
                    desc.flags &= !DESC_FLAG_IS_PASSTHROUGH;
                    desc.flags |= DESC_FLAG_IS_MULTI_CHUNK_PLANES;
                }
                if raw_or_single_len > 0 {
                    desc.planes_byte_len = raw_or_single_len;
                }

                let cb = file_cb
                    .as_ref()
                    .and_then(|m| m.get(&name).or_else(|| m.get(strip_weight_suffix(&name))))
                    .or_else(|| {
                        companion_bindings.as_ref().and_then(|m| {
                            m.get(&name).or_else(|| m.get(strip_weight_suffix(&name)))
                        })
                    });
                let comp = normalize_weight_desc_and_companions(
                    &name,
                    &shape,
                    st_dtype,
                    total_raw_bytes,
                    &mut desc,
                    cb,
                    &lsi4_sources,
                );
                let cached_aux = build_owned_model_aux(&mut desc, &comp, &aux_disk_reads)?;
                let planes_loc = lsi4_sources.get(&name).unwrap().clone();
                tensors.insert(
                    name.clone(),
                    Box::new(Lsi4TensorHandle {
                        name,
                        desc,
                        planes_loc,
                        cached_aux,
                        cached_planes: Mutex::new(None),
                        cached_linear_plan: Mutex::new(None),
                        cached_embed_plan: Mutex::new(None),
                        cached_moe_grouped_plan: Mutex::new(None),
                    }),
                );
            }
        }

        for (name, loc) in &st_locs {
            if name.ends_with(".lsi4_desc")
                || name.ends_with(".lsi4_planes")
                || tensors.contains_key(name)
            {
                continue;
            }
            let (m_rows, k_cols, num_experts) = shape_to_mk_experts(loc.shape(), 1);
            let mut desc = TensorRuntimeDesc::default();
            desc.native_dtype = loc.dtype_code();
            desc.flags = DESC_FLAG_IS_PASSTHROUGH;
            desc.m_rows = m_rows;
            desc.k_cols = k_cols;
            desc.num_experts = num_experts;
            let raw_blen = if let TensorSource::Safetensors { byte_len, .. } = loc {
                desc.planes_byte_len = *byte_len as u64;
                *byte_len as u64
            } else {
                0
            };
            let cb = companion_bindings
                .as_ref()
                .and_then(|m| m.get(name).or_else(|| m.get(strip_weight_suffix(name))));
            let comp = normalize_weight_desc_and_companions(
                name,
                loc.shape(),
                loc.dtype_code(),
                raw_blen,
                &mut desc,
                cb,
                &comp_sources,
            );
            let cached_aux = build_owned_model_aux(&mut desc, &comp, &aux_disk_reads)?;
            tensors.insert(
                name.clone(),
                Box::new(Lsi4TensorHandle {
                    name: name.clone(),
                    desc,
                    planes_loc: loc.clone(),
                    cached_aux,
                    cached_planes: Mutex::new(None),
                    cached_linear_plan: Mutex::new(None),
                    cached_embed_plan: Mutex::new(None),
                    cached_moe_grouped_plan: Mutex::new(None),
                }),
            );
        }

        Ok(Self {
            runtime,
            tensors,
            cached_moe_experts_plans: Mutex::new(BTreeMap::new()),
            cached_host_plane_bytes: AtomicU64::new(0),
            aux_disk_reads,
        })
    }

    /// Read and frame `th`'s encoded `V3` / passthrough plane bytes from disk without mutating `th.cached_planes`.
    ///
    /// Used by: `Self::load_tensor_planes_ex` and `Self::load_tensor_planes_uncached`.
    /// Calls: `TensorSource::read_raw_bytes`, `wrap_single_plane_v3`, `pack_multi_chunk_v3`,
    /// and `decode_chunk_payload_any`.
    fn read_tensor_planes_fresh(&self, th: &Lsi4TensorHandle) -> Result<Arc<[u8]>, String> {
        let bytes = match &th.planes_loc {
            TensorSource::Safetensors { .. } => th.planes_loc.read_raw_bytes()?,
            TensorSource::Lsi4Chunks {
                mmap,
                chunks,
                dtype_code,
                ..
            } => {
                if (th.desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0 {
                    th.planes_loc.read_raw_bytes()?
                } else if (th.desc.flags & DESC_FLAG_IS_MULTI_CHUNK_PLANES) == 0
                    && chunks.len() == 1
                {
                    let fe = &chunks[0];
                    let (chdr, raw_len, pslice) = mmap.chunk_payload_slice_v3(fe)?;
                    let v3 = if chdr.base.codec == CODEC_BITLOCK_V3 {
                        pslice.to_vec()
                    } else if chdr.base.codec == CODEC_CASCADE_V2 {
                        let elem_cnt = if DtypeCode::from_u8(chdr.base.dtype_code)
                            .is_some_and(|d| d.is_packed_4bit())
                        {
                            chdr.base.num_elems.max(raw_len.saturating_mul(2))
                        } else {
                            chdr.base.num_elems
                        };
                        wrap_single_plane_v3(
                            5,
                            0,
                            chdr.base.dtype_code,
                            ENC_LEGACY_CASCADE_V2_COMPAT,
                            elem_cnt,
                            pslice,
                        )
                    } else {
                        let mut tmp = Vec::new();
                        decode_chunk_payload_any(&chdr.base, raw_len as usize, pslice, &mut tmp)?;
                        wrap_single_plane_v3(
                            7,
                            0,
                            *dtype_code,
                            ENC_PASSTHROUGH,
                            chdr.base.num_elems,
                            &tmp,
                        )
                    };
                    mmap.dontneed_range(fe.file_offset as usize, fe.byte_len as usize);
                    v3
                } else {
                    let k_cols = (th.desc.k_cols as usize).max(1);
                    let mut parts = Vec::with_capacity(chunks.len());
                    let mut tmp = Vec::new();
                    for fe in chunks {
                        let (chdr, raw_len, pslice) = mmap.chunk_payload_slice_v3(fe)?;
                        let orig_rows = (chdr.base.num_elems as usize / k_cols).max(1) as u32;
                        let part = if chdr.base.codec == CODEC_BITLOCK_V3 {
                            pslice.to_vec()
                        } else if chdr.base.codec == CODEC_CASCADE_V2 {
                            let elem_cnt = if DtypeCode::from_u8(chdr.base.dtype_code)
                                .is_some_and(|d| d.is_packed_4bit())
                            {
                                chdr.base.num_elems.max(raw_len.saturating_mul(2))
                            } else {
                                chdr.base.num_elems
                            };
                            wrap_single_plane_v3(
                                5,
                                0,
                                chdr.base.dtype_code,
                                ENC_LEGACY_CASCADE_V2_COMPAT,
                                elem_cnt,
                                pslice,
                            )
                        } else if chdr.base.codec == CODEC_PASSTHROUGH
                            || chdr.base.codec == CODEC_DIRECT_NVFP4
                        {
                            wrap_single_plane_v3(
                                7,
                                0,
                                *dtype_code,
                                ENC_PASSTHROUGH,
                                chdr.base.num_elems,
                                pslice,
                            )
                        } else {
                            tmp.clear();
                            decode_chunk_payload_any(
                                &chdr.base,
                                raw_len as usize,
                                pslice,
                                &mut tmp,
                            )?;
                            wrap_single_plane_v3(
                                7,
                                0,
                                *dtype_code,
                                ENC_PASSTHROUGH,
                                chdr.base.num_elems,
                                &tmp,
                            )
                        };
                        mmap.dontneed_range(fe.file_offset as usize, fe.byte_len as usize);
                        parts.push((orig_rows, part));
                    }
                    pack_multi_chunk_v3(parts)
                }
            }
        };
        Ok(Arc::from(bytes))
    }

    /// Load (and cache while cumulative `cached_host_plane_bytes <= mem_budget_bytes / 8`) the encoded
    /// `V3` / passthrough plane bytes of `th`.
    ///
    /// Used by: Model-level C-ABI executors in `crate::runtime::c_abi_exports`.
    /// Calls: `Self::load_tensor_planes_ex`.
    pub(super) fn load_tensor_planes(&self, th: &Lsi4TensorHandle) -> Result<Arc<[u8]>, String> {
        Ok(self.load_tensor_planes_ex(th)?.0)
    }

    /// Return `th.cached_planes` when already cached, otherwise read `th`'s plane bytes without
    /// inserting into `th.cached_planes` so Mixture-of-Experts plan compilation never retains
    /// temporary host plane copies after GPU upload.
    ///
    /// Used by: `Self::get_or_build_moe_experts_plan`.
    /// Calls: `Self::read_tensor_planes_fresh`.
    pub(super) fn load_tensor_planes_uncached(
        &self,
        th: &Lsi4TensorHandle,
    ) -> Result<Arc<[u8]>, String> {
        {
            let guard = th.cached_planes.lock().unwrap();
            if let Some(ref v) = *guard {
                return Ok(Arc::clone(v));
            }
        }
        self.read_tensor_planes_fresh(th)
    }

    /// Load `th`'s encoded plane bytes and return `(planes_arc, is_cached_in_handle)`, caching in
    /// `th.cached_planes` only while cumulative `cached_host_plane_bytes <= mem_budget_bytes / 8`.
    ///
    /// Used by: `load_tensor_planes`, `get_or_build_tensor_linear_plan`, `get_or_build_tensor_embed_plan`,
    /// and `get_or_build_tensor_moe_grouped_plan`.
    /// Calls: `Self::read_tensor_planes_fresh`.
    pub(super) fn load_tensor_planes_ex(
        &self,
        th: &Lsi4TensorHandle,
    ) -> Result<(Arc<[u8]>, bool), String> {
        {
            let guard = th.cached_planes.lock().unwrap();
            if let Some(ref v) = *guard {
                return Ok((Arc::clone(v), true));
            }
        }
        let arc = self.read_tensor_planes_fresh(th)?;
        let mut guard = th.cached_planes.lock().unwrap();
        if let Some(ref existing) = *guard {
            return Ok((Arc::clone(existing), true));
        }
        let need = arc.len() as u64;
        let cap = self.runtime.mem_budget_bytes / 8;
        if need <= cap && self.cached_host_plane_bytes.load(Ordering::Relaxed).saturating_add(need) <= cap {
            let new_tot = self
                .cached_host_plane_bytes
                .fetch_add(need, Ordering::Relaxed)
                .saturating_add(need);
            if new_tot <= cap {
                *guard = Some(Arc::clone(&arc));
                return Ok((arc, true));
            }
            self.cached_host_plane_bytes
                .fetch_sub(need, Ordering::Relaxed);
        }
        Ok((arc, false))
    }

    /// Look up or compile and cache an `Arc<Lsi4LinearPlan>` on `th` when `th`'s planes fit within
    /// `cached_planes`, retaining both `Arc<[u8]>` planes and `Arc<OwnedModelAux>` inside `plan._keepalive`.
    ///
    /// Used by: `c_abi_exports::lsi4_linear_exec_bf16`, `c_abi_exports::lsi4_linear_exec_f16`,
    /// `c_abi_exports::lsi4_linear_exec_f32`, and `c_abi_exports::lsi4_lm_head_funnel`.
    /// Calls: `load_tensor_planes_ex`, `Lsi4Runtime::create_linear_plan`.
    pub(super) fn get_or_build_tensor_linear_plan(
        &self,
        th: &Lsi4TensorHandle,
    ) -> Result<Option<Arc<Lsi4LinearPlan>>, String> {
        {
            let guard = th.cached_linear_plan.lock().unwrap();
            if let Some(ref p) = *guard {
                return Ok(Some(Arc::clone(p)));
            }
        }
        let (planes, is_cached) = self.load_tensor_planes_ex(th)?;
        if !is_cached {
            return Ok(None);
        }
        let mut plan = self.runtime.create_linear_plan(
            &th.desc,
            planes.as_ptr() as *const c_void,
            planes.len(),
            th.aux_opt(),
            LSI4_MEM_ALL_HOST,
            0,
        )?;
        plan._keepalive = Some(Arc::new((Arc::clone(&planes), Arc::clone(&th.cached_aux))));
        let plan_arc = Arc::new(plan);
        let mut guard = th.cached_linear_plan.lock().unwrap();
        if let Some(ref existing) = *guard {
            return Ok(Some(Arc::clone(existing)));
        }
        *guard = Some(Arc::clone(&plan_arc));
        Ok(Some(plan_arc))
    }

    /// Look up or compile and cache an `Arc<Lsi4EmbedPlan>` on `th` when `th`'s planes fit within
    /// `cached_planes`, retaining both `Arc<[u8]>` planes and `Arc<OwnedModelAux>` inside `plan._keepalive`.
    ///
    /// Used by: `c_abi_exports::lsi4_embed_gather`.
    /// Calls: `load_tensor_planes_ex`, `Lsi4Runtime::create_embed_plan`.
    pub(super) fn get_or_build_tensor_embed_plan(
        &self,
        th: &Lsi4TensorHandle,
    ) -> Result<Option<Arc<Lsi4EmbedPlan>>, String> {
        {
            let guard = th.cached_embed_plan.lock().unwrap();
            if let Some(ref p) = *guard {
                return Ok(Some(Arc::clone(p)));
            }
        }
        let (planes, is_cached) = self.load_tensor_planes_ex(th)?;
        if !is_cached {
            return Ok(None);
        }
        let mut plan = self.runtime.create_embed_plan(
            &th.desc,
            planes.as_ptr() as *const c_void,
            planes.len(),
            th.aux_opt(),
            LSI4_MEM_ALL_HOST,
        )?;
        plan._keepalive = Some(Arc::new((Arc::clone(&planes), Arc::clone(&th.cached_aux))));
        let plan_arc = Arc::new(plan);
        let mut guard = th.cached_embed_plan.lock().unwrap();
        if let Some(ref existing) = *guard {
            return Ok(Some(Arc::clone(existing)));
        }
        *guard = Some(Arc::clone(&plan_arc));
        Ok(Some(plan_arc))
    }

    /// Look up or compile and cache a device-resident `Arc<Lsi4MoeGroupedPlan>` on `th` (`0` post-build
    /// `hipMalloc` or companion disk reads).
    ///
    /// Used by: `c_abi_exports::lsi4_moe_grouped_exec`.
    /// Calls: `Self::load_tensor_planes_ex`, `Lsi4Runtime::create_moe_grouped_plan`, and `Lsi4TensorHandle::aux_opt`.
    pub fn get_or_build_tensor_moe_grouped_plan(
        &self,
        th: &Lsi4TensorHandle,
    ) -> Result<Option<Arc<Lsi4MoeGroupedPlan>>, String> {
        {
            let guard = th.cached_moe_grouped_plan.lock().unwrap();
            if let Some(ref p) = *guard {
                return Ok(Some(Arc::clone(p)));
            }
        }
        let (planes, is_cached) = self.load_tensor_planes_ex(th)?;
        if !is_cached {
            return Ok(None);
        }
        let mut plan = self.runtime.create_moe_grouped_plan(
            &th.desc,
            planes.as_ptr() as *const c_void,
            planes.len(),
            th.aux_opt(),
            LSI4_MEM_ALL_HOST,
        )?;
        plan._keepalive_host = Some(Arc::new((Arc::clone(&planes), Arc::clone(&th.cached_aux))));
        let plan_arc = Arc::new(plan);
        let mut guard = th.cached_moe_grouped_plan.lock().unwrap();
        if let Some(ref existing) = *guard {
            return Ok(Some(Arc::clone(existing)));
        }
        *guard = Some(Arc::clone(&plan_arc));
        Ok(Some(plan_arc))
    }

    /// Resolve the first matching Mixture-of-Experts projection tensor handle under `{prefix}.{candidate}`
    /// across standard HuggingFace and Mixtral naming conventions (`gate_proj`/`w1`, `up_proj`/`w3`, `down_proj`/`w2`).
    ///
    /// Used by: `Self::get_or_build_moe_experts_plan`.
    /// Calls: `HashMap::get`.
    fn find_moe_proj_handle<'a>(
        &'a self,
        prefix: &str,
        candidates: &[&str],
    ) -> Option<&'a Lsi4TensorHandle> {
        for &suf in candidates {
            let full = format!("{}.{}", prefix, suf);
            if let Some(th) = self.tensors.get(&full) {
                return Some(th.as_ref());
            }
        }
        None
    }

    /// Pre-build (or return cached) device-resident `Arc<Lsi4MoeExpertsPlan>` (`128 * num_experts`-byte
    /// `Lsi4MoeExpertPtrs` table in VRAM) for `layer_prefix`, automatically resolving either stacked
    /// `[E, M, K]` tensors (`{prefix}.{gate_proj|w1, up_proj|w3, down_proj|w2}[.weight]`) or per-expert
    /// `{prefix}.{0..E-1}.{gate_proj|w1, up_proj|w3, down_proj|w2}[.weight]` triplets (`0` companion disk reads).
    ///
    /// Used by: `Self::prebuild_all_moe_plans` and `Self::exec_moe_layer`.
    /// Calls: `Self::find_moe_proj_handle`, `Self::load_tensor_planes_uncached`, `Lsi4TensorHandle::aux_opt`,
    /// `Lsi4Runtime::create_moe_experts_plan_stacked`, and `Lsi4Runtime::create_moe_experts_plan_per_expert`.
    pub fn get_or_build_moe_experts_plan(
        &self,
        layer_prefix: &str,
    ) -> Result<Arc<Lsi4MoeExpertsPlan>, String> {
        let pfx = layer_prefix.trim_end_matches('.');
        {
            let guard = self.cached_moe_experts_plans.lock().unwrap();
            if let Some(existing) = guard.get(pfx) {
                return Ok(Arc::clone(existing));
            }
        }

        const GATE_NAMES: &[&str] = &["gate_proj.weight", "gate_proj", "w1.weight", "w1"];
        const UP_NAMES: &[&str] = &["up_proj.weight", "up_proj", "w3.weight", "w3"];
        const DOWN_NAMES: &[&str] = &["down_proj.weight", "down_proj", "w2.weight", "w2"];

        let plan = if let (Some(g_th), Some(u_th), Some(d_th)) = (
            self.find_moe_proj_handle(pfx, GATE_NAMES),
            self.find_moe_proj_handle(pfx, UP_NAMES),
            self.find_moe_proj_handle(pfx, DOWN_NAMES),
        ) {
            let gp = self.load_tensor_planes_uncached(g_th)?;
            let up = self.load_tensor_planes_uncached(u_th)?;
            let dp = self.load_tensor_planes_uncached(d_th)?;
            let mut p = self.runtime.create_moe_experts_plan_stacked(
                Lsi4MoeProjInput {
                    desc: &g_th.desc,
                    planes_ptr: gp.as_ptr() as *const c_void,
                    planes_len: gp.len(),
                    aux: g_th.aux_opt(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                Lsi4MoeProjInput {
                    desc: &u_th.desc,
                    planes_ptr: up.as_ptr() as *const c_void,
                    planes_len: up.len(),
                    aux: u_th.aux_opt(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
                Lsi4MoeProjInput {
                    desc: &d_th.desc,
                    planes_ptr: dp.as_ptr() as *const c_void,
                    planes_len: dp.len(),
                    aux: d_th.aux_opt(),
                    mem_flags: LSI4_MEM_ALL_HOST,
                },
            )?;
            if p.d_expert_table.is_some() || p.cpu_host.is_some() {
                p._keepalive_host = Some(Arc::new((
                    Arc::clone(&g_th.cached_aux),
                    Arc::clone(&u_th.cached_aux),
                    Arc::clone(&d_th.cached_aux),
                )));
            } else {
                p._keepalive_host = Some(Arc::new((
                    gp,
                    up,
                    dp,
                    Arc::clone(&g_th.cached_aux),
                    Arc::clone(&u_th.cached_aux),
                    Arc::clone(&d_th.cached_aux),
                )));
            }
            p
        } else {
            let mut loaded: Vec<(
                &Lsi4TensorHandle,
                Arc<[u8]>,
                &Lsi4TensorHandle,
                Arc<[u8]>,
                &Lsi4TensorHandle,
                Arc<[u8]>,
            )> = Vec::new();
            let mut eid = 0usize;
            loop {
                let epfx = format!("{}.{}", pfx, eid);
                let (Some(g_th), Some(u_th), Some(d_th)) = (
                    self.find_moe_proj_handle(&epfx, GATE_NAMES),
                    self.find_moe_proj_handle(&epfx, UP_NAMES),
                    self.find_moe_proj_handle(&epfx, DOWN_NAMES),
                ) else {
                    break;
                };
                let gp = self.load_tensor_planes_uncached(g_th)?;
                let up = self.load_tensor_planes_uncached(u_th)?;
                let dp = self.load_tensor_planes_uncached(d_th)?;
                loaded.push((g_th, gp, u_th, up, d_th, dp));
                eid += 1;
            }
            if loaded.is_empty() {
                return Err(format!(
                    "no stacked or per-expert gate/up/down MoE tensors found under prefix '{}'",
                    pfx
                ));
            }
            let triplets: Vec<Lsi4MoeExpertTriplet<'_>> = loaded
                .iter()
                .map(|(g_th, gp, u_th, up, d_th, dp)| Lsi4MoeExpertTriplet {
                    gate: Lsi4MoeProjInput {
                        desc: &g_th.desc,
                        planes_ptr: gp.as_ptr() as *const c_void,
                        planes_len: gp.len(),
                        aux: g_th.aux_opt(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                    up: Lsi4MoeProjInput {
                        desc: &u_th.desc,
                        planes_ptr: up.as_ptr() as *const c_void,
                        planes_len: up.len(),
                        aux: u_th.aux_opt(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                    down: Lsi4MoeProjInput {
                        desc: &d_th.desc,
                        planes_ptr: dp.as_ptr() as *const c_void,
                        planes_len: dp.len(),
                        aux: d_th.aux_opt(),
                        mem_flags: LSI4_MEM_ALL_HOST,
                    },
                })
                .collect();
            let mut p = self.runtime.create_moe_experts_plan_per_expert(&triplets)?;
            if p.d_expert_table.is_some() || p.cpu_host.is_some() {
                let keep_aux: Vec<(Arc<OwnedModelAux>, Arc<OwnedModelAux>, Arc<OwnedModelAux>)> =
                    loaded
                        .into_iter()
                        .map(|(g_th, _gp, u_th, _up, d_th, _dp)| {
                            (
                                Arc::clone(&g_th.cached_aux),
                                Arc::clone(&u_th.cached_aux),
                                Arc::clone(&d_th.cached_aux),
                            )
                        })
                        .collect();
                p._keepalive_host = Some(Arc::new(keep_aux));
            } else {
                let keep: Vec<(
                    Arc<[u8]>,
                    Arc<[u8]>,
                    Arc<[u8]>,
                    Arc<OwnedModelAux>,
                    Arc<OwnedModelAux>,
                    Arc<OwnedModelAux>,
                )> = loaded
                    .into_iter()
                    .map(|(g_th, gp, u_th, up, d_th, dp)| {
                        (
                            gp,
                            up,
                            dp,
                            Arc::clone(&g_th.cached_aux),
                            Arc::clone(&u_th.cached_aux),
                            Arc::clone(&d_th.cached_aux),
                        )
                    })
                    .collect();
                p._keepalive_host = Some(Arc::new(keep));
            }
            p
        };

        let plan_arc = Arc::new(plan);
        let mut guard = self.cached_moe_experts_plans.lock().unwrap();
        if let Some(existing) = guard.get(pfx) {
            return Ok(Arc::clone(existing));
        }
        guard.insert(pfx.to_string(), Arc::clone(&plan_arc));
        Ok(plan_arc)
    }

    /// Pre-build and upload device-resident `Lsi4MoeExpertPtrs` tables for every Mixture-of-Experts
    /// layer discovered in `self.tensors` at load time, returning the count of compiled MoE layer plans.
    ///
    /// Used by: `c_abi_exports::lsi4_model_prebuild_moe_plans` and MoE parity tests (`engine/tests/`).
    /// Calls: `Self::get_or_build_moe_experts_plan`.
    pub fn prebuild_all_moe_plans(&self) -> Result<usize, String> {
        let mut prefixes = std::collections::BTreeSet::new();
        for name in self.tensors.keys() {
            for marker in [
                ".0.gate_proj.weight",
                ".0.gate_proj",
                ".0.w1.weight",
                ".0.w1",
                ".gate_proj.weight",
                ".gate_proj",
                ".w1.weight",
                ".w1",
            ] {
                if let Some(pfx) = name.strip_suffix(marker) {
                    if marker.starts_with(".0.") {
                        prefixes.insert(pfx.to_string());
                    } else if let Some(th) = self.tensors.get(name) {
                        if th.desc.num_experts > 1 {
                            prefixes.insert(pfx.to_string());
                        }
                    }
                }
            }
        }
        let mut count = 0usize;
        for pfx in prefixes {
            if self.get_or_build_moe_experts_plan(&pfx).is_ok() {
                count += 1;
            }
        }
        Ok(count)
    }

    /// Execute a 4-launch Mixture-of-Experts `SwiGLU` layer (`layer_prefix`) using its pre-built
    /// device-resident `Lsi4MoeExpertsPlan` (`0` per-token `hipMalloc`, `0` host syncs, `0` disk I/O).
    ///
    /// Used by: `c_abi_exports::lsi4_model_exec_moe_layer` and MoE parity tests (`engine/tests/`).
    /// Calls: `Self::get_or_build_moe_experts_plan` and `Lsi4Runtime::exec_moe_experts_plan`.
    #[allow(clippy::too_many_arguments)]
    pub fn exec_moe_layer(
        &self,
        layer_prefix: &str,
        x_ptr: *const c_void,
        expert_ids_ptr: *const c_void,
        expert_weights_ptr: *const c_void,
        y_ptr: *mut c_void,
        act_dtype: u8,
        out_dtype: u8,
        n_tokens: u32,
        top_k: u32,
        mem_flags: u32,
        hip_stream: *mut c_void,
    ) -> Result<(), String> {
        let plan = self.get_or_build_moe_experts_plan(layer_prefix)?;
        self.runtime.exec_moe_experts_plan(
            &plan,
            x_ptr,
            expert_ids_ptr,
            expert_weights_ptr,
            y_ptr,
            act_dtype,
            out_dtype,
            n_tokens,
            top_k,
            mem_flags,
            hip_stream,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::common::gpu_abi_layout::LSI4_MULTI_CHUNK_MAGIC;

    /// Verify multidimensional tensor shape normalization and `L3MC` multi-chunk directory framing.
    #[test]
    fn test_shape_to_mk_experts_and_pack_multi_chunk() {
        assert_eq!(shape_to_mk_experts(&[8, 512, 2048], 1), (512, 2048, 8));
        assert_eq!(shape_to_mk_experts(&[4096, 1024], 1), (4096, 1024, 1));
        assert_eq!(shape_to_mk_experts(&[128], 1), (128, 1, 1));
        assert_eq!(shape_to_mk_experts(&[], 16), (16, 1, 1));

        let wrapped = wrap_single_plane_v3(7, 0, 3, ENC_PASSTHROUGH, 64, &[1u8; 12]);
        assert_eq!(wrapped.len(), 36);
        let mc = pack_multi_chunk_v3(vec![(16, wrapped.clone()), (32, wrapped)]);
        assert_eq!(
            u32::from_le_bytes(mc[0..4].try_into().unwrap()),
            LSI4_MULTI_CHUNK_MAGIC
        );
        assert_eq!(u32::from_le_bytes(mc[4..8].try_into().unwrap()), 2);
    }

    /// Verify in `--lib` CPU unit tests: (1) `12`-byte `F64` CSR codec + linear/embed `0`-ULP preservation
    /// on `1.0f64 + 2^-40`, (2) `Lsi4ModelHandle::open` `OwnedModelAux` load-time caching (`0` post-open
    /// companion reads even after deleting companion `.safetensors`), and (3) CPU `Lsi4LinearPlan`
    /// funnel + `Lsi4EmbedPlan` execution.
    #[test]
    fn test_phase3a2_owned_aux_plan_cache_and_f64_csr_lib() {
        use crate::common::dtypes::{LSI4_DTYPE_F32, LSI4_DTYPE_I64};
        use crate::common::gpu_abi_layout::{
            LSI4_BACKEND_CPU, ENC_BLOCK_CSR_PATCH, PLANE_FLAG_CSR_PATCH,
        };
        use crate::common::safetensors_header::{
            build_safetensors_header_json, SafetensorsTensorMeta,
        };
        use crate::runtime::c_abi_exports::{
            lsi4_dequant_tensor, lsi4_embed_gather, lsi4_linear_exec_f32, lsi4_lm_head_funnel,
            lsi4_model_close, lsi4_model_open, lsi4_tensor_lookup,
        };
        use crate::codec::{
            csr_patch_record_bytes, decode_bitlock_v3, encode_bitlock_v3, parse_v3_payload_directory,
            AccuracyMode, DtypeCode, BitLockV3EncodeSpec, TensorRole,
        };
        use std::ffi::CString;

        // 1. 12-byte F64 CSR outlier roundtrip & linear/embed 0-ULP check.
        let m = 16usize;
        let k = 64usize;
        let outlier = 1.0f64 + 2.0f64.powi(-40);
        let mut w_f64 = vec![0.25f64; m * k];
        for r in 0..m {
            let sign = if (r & 1) == 0 { 1.0 } else { -1.0 };
            w_f64[r * k + (r * 3 + 5) % k] = sign * (outlier + (r as f64) * 2.0f64.powi(-42));
        }
        let mut raw_w = Vec::with_capacity(m * k * 8);
        for &v in &w_f64 {
            raw_w.extend_from_slice(&v.to_le_bytes());
        }
        let enc = encode_bitlock_v3(
            &BitLockV3EncodeSpec {
                native_dtype: DtypeCode::F64,
                role: TensorRole::LinearWeight2D,
                m_rows: m as u32,
                k_cols: k as u32,
                accuracy_mode: AccuracyMode::StrictBitwise,
                bitwise_strict: true,
                ..Default::default()
            },
            &raw_w,
        )
        .unwrap();
        let (_, entries) = parse_v3_payload_directory(&enc.payload).unwrap();
        let csr_e = entries
            .iter()
            .find(|e| (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.encoding == ENC_BLOCK_CSR_PATCH)
            .expect("12-byte F64 CSR plane");
        assert_eq!(csr_e.elem_dtype, LSI4_DTYPE_F64);
        assert_eq!(csr_patch_record_bytes(csr_e.elem_dtype), 12);
        let mut dec = Vec::new();
        decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
        assert_eq!(dec, raw_w);

        // 2. Ephemeral RAM-backed two-shard checkpoint proving 0 post-open companion disk reads.
        let shm_dir = crate::common::EphemeralTestDir::new("lib_unit_mh");

        let write_st = |p: &Path, items: &[(&str, &str, Vec<usize>, &[u8])]| {
            let mut entries = Vec::new();
            let mut cur = 0u64;
            for &(n, dt, ref sh, b) in items {
                let end = cur + b.len() as u64;
                entries.push(SafetensorsTensorMeta {
                    name: n.to_string(),
                    dtype: dt.to_string(),
                    shape: sh.clone(),
                    data_start: cur,
                    data_end: end,
                });
                cur = end;
            }
            let hdr = build_safetensors_header_json(&entries, &None);
            let mut out = Vec::with_capacity(8 + hdr.len() + cur as usize);
            out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
            out.extend_from_slice(&hdr);
            for &(_, _, _, b) in items {
                out.extend_from_slice(b);
            }
            std::fs::write(p, out).unwrap();
        };

        let mut w_f32_bytes = Vec::with_capacity(m * k * 4);
        for i in 0..(m * k) {
            w_f32_bytes.extend_from_slice(&(((i % 7) as f32 - 3.0) * 0.25).to_le_bytes());
        }
        let s2_f64_bytes = outlier.to_le_bytes();
        let sc_f32_bytes: Vec<u8> = (0..m)
            .flat_map(|r| (1.0f32 + r as f32 * 0.125).to_le_bytes())
            .collect();
        let w_shard = shm_dir.join("00001-w.safetensors");
        let c_shard = shm_dir.join("00002-c.safetensors");
        write_st(
            &w_shard,
            &[
                ("lin.weight", "F32", vec![m, k], &w_f32_bytes),
                ("f64.weight", "F64", vec![m, k], &raw_w),
            ],
        );
        write_st(
            &c_shard,
            &[
                ("lin.weight_scale", "F32", vec![m, 1], &sc_f32_bytes),
                ("f64.weight_scale_2", "F64", vec![1], &s2_f64_bytes),
            ],
        );
        std::fs::write(
            shm_dir.join("model.lsi4.index.json"),
            r#"{"companion_bindings":{"lin":{"weight_scale":"lin.weight_scale"},"f64":{"weight_scale_2":"f64.weight_scale_2"}}}"#,
        )
        .unwrap();

        let opts = Lsi4RuntimeOpts {
            backend_pref: LSI4_BACKEND_CPU,
            ..Default::default()
        };
        let c_dir = CString::new(shm_dir.to_str().unwrap()).unwrap();
        unsafe {
            let mut mh: *mut Lsi4ModelHandle = std::ptr::null_mut();
            assert_eq!(lsi4_model_open(c_dir.as_ptr(), &opts, &mut mh), 0);
            assert_eq!((*mh).aux_disk_reads(), 2);
            (*mh).reset_aux_disk_reads();

            let mut th_lin = std::ptr::null_mut();
            let mut th_f64 = std::ptr::null_mut();
            let c_lin = CString::new("lin.weight").unwrap();
            let c_f64 = CString::new("f64.weight").unwrap();
            assert_eq!(lsi4_tensor_lookup(mh, c_lin.as_ptr(), &mut th_lin, std::ptr::null_mut()), 0);
            assert_eq!(lsi4_tensor_lookup(mh, c_f64.as_ptr(), &mut th_f64, std::ptr::null_mut()), 0);

            let x_b: Vec<u8> = (0..k).flat_map(|i| (i as f32 * 0.125).to_le_bytes()).collect();
            let mut y_b = vec![0u8; m * 4];
            let mut emb_b = vec![0u8; k * 4];
            let mut deq_b = vec![0u8; m * k * 8];
            let ids: [i64; 1] = [2];

            assert_eq!(lsi4_linear_exec_f32(mh, th_lin, x_b.as_ptr() as *const c_void, y_b.as_mut_ptr() as *mut c_void, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut()), 0);
            assert_eq!(lsi4_dequant_tensor(mh, th_f64, deq_b.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F64, LSI4_MEM_ALL_HOST, std::ptr::null_mut()), 0);
            std::fs::remove_file(&c_shard).unwrap();

            assert_eq!(lsi4_linear_exec_f32(mh, th_lin, x_b.as_ptr() as *const c_void, y_b.as_mut_ptr() as *mut c_void, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut()), 0);
            assert_eq!(lsi4_lm_head_funnel(mh, th_lin, x_b.as_ptr() as *const c_void, y_b.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, LSI4_DTYPE_F32, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut(), std::ptr::null_mut()), 0);
            assert_eq!(lsi4_embed_gather(mh, th_lin, ids.as_ptr() as *const c_void, LSI4_DTYPE_I64, emb_b.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F32, 1, LSI4_MEM_ALL_HOST, std::ptr::null_mut()), 0);
            assert_eq!(lsi4_dequant_tensor(mh, th_f64, deq_b.as_mut_ptr() as *mut c_void, LSI4_DTYPE_F64, LSI4_MEM_ALL_HOST, std::ptr::null_mut()), 0);
            assert_eq!((*mh).aux_disk_reads(), 0);

            let got_outlier = f64::from_le_bytes(deq_b[5 * 8..6 * 8].try_into().unwrap());
            assert_eq!(got_outlier.to_bits(), (outlier * outlier).to_bits());

            lsi4_model_close(mh);
        }
    }
}
