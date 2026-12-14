// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Single canonical `.safetensors` binary header parser, file header reader, and 8-byte-aligned JSON builder.
//!
//! Consolidates `.safetensors` header parsing (`8`-byte little-endian JSON length followed by UTF-8 JSON
//! mapping tensor names to `{"dtype", "shape", "data_offsets"}` plus optional `"__metadata__"`) so all
//! checkpoint packagers, streaming slicers, runtime shard loaders, and test suites share one verified parser.
//!
//! Used by: Streaming `.safetensors` readers/writers, model packagers, runtime checkpoint loaders, and tests.
//! Calls: `crate::common::dtypes::{DtypeCode, safetensors_dtype_to_code}`, `serde_json`, and `std::fs::File`.

use crate::common::dtypes::{safetensors_dtype_to_code, DtypeCode};
use serde_json::Value;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Parsed metadata entry for a single tensor inside a `.safetensors` shard header.
///
/// Stores the tensor's key name, `.safetensors` `"dtype"` string, multidimensional `shape`, and
/// byte offsets `[data_start, data_end)` relative to the start of the binary tensor data section
/// (`8 + header_json_byte_len`).
///
/// Used by: `parse_safetensors_header`, `read_safetensors_header_from_file`, and `build_safetensors_header_json`.
/// Calls: `DtypeCode::from_safetensors_dtype`, `safetensors_dtype_to_code`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsTensorMeta {
    /// Tensor dictionary key (for example, `"model.layers.0.self_attn.q_proj.weight"`).
    pub name: String,
    /// Raw `.safetensors` dtype string (for example, `"BF16"`, `"F16"`, `"F32"`, `"U8"`, `"I32"`).
    pub dtype: String,
    /// Tensor dimensions in row-major outer-to-inner order (`[]` for 0-dimensional scalars).
    pub shape: Vec<usize>,
    /// Inclusive starting byte offset relative to the end of the `.safetensors` JSON header.
    pub data_start: u64,
    /// Exclusive ending byte offset relative to the end of the `.safetensors` JSON header.
    pub data_end: u64,
}

/// Alias matching `stream::TensorMeta` for seamless drop-in compatibility across all modules.
pub type TensorMeta = SafetensorsTensorMeta;

impl SafetensorsTensorMeta {
    /// Return the exact raw byte length (`data_end - data_start`) of this tensor's payload.
    ///
    /// Used by: `elem_count` and streaming shard readers.
    /// Calls: None.
    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.data_end - self.data_start
    }

    /// Compute the total number of logical scalar elements (`product(shape)`, `1` for 0D scalars, `0` for empty tensors).
    ///
    /// Mathematical exactness: A 0-dimensional scalar (`shape == []`) has empty product `1`, whereas any tensor
    /// containing a `0` dimension (`byte_len == 0 && shape.contains(&0)`) has `0` elements; `saturating_mul`
    /// prevents integer wraparound on malformed headers.
    ///
    /// Used by: Companion scalar readers and chunk slicers.
    /// Calls: `byte_len`, `u64::saturating_mul`.
    #[inline]
    pub fn elem_count(&self) -> u64 {
        if self.byte_len() == 0 && !self.shape.is_empty() && self.shape.contains(&0) {
            return 0;
        }
        self.shape.iter().fold(1u64, |acc, &d| acc.saturating_mul(d as u64))
    }

    /// Return the typed `DtypeCode` corresponding to `self.dtype`.
    ///
    /// Used by: Codec and runtime tensor dispatchers.
    /// Calls: `DtypeCode::from_safetensors_dtype`.
    #[inline]
    pub fn dtype_code(&self) -> DtypeCode {
        DtypeCode::from_safetensors_dtype(&self.dtype)
    }

    /// Return the raw C-ABI numeric data-type code (`1..=20`) corresponding to `self.dtype`.
    ///
    /// Used by: Runtime `TensorSource::Safetensors` builders and `.lsi4` chunk headers.
    /// Calls: `safetensors_dtype_to_code`.
    #[inline]
    pub fn raw_dtype_code(&self) -> u8 {
        safetensors_dtype_to_code(&self.dtype)
    }
}

/// Parse a `.safetensors` UTF-8 JSON header byte slice into `(sorted_tensors, optional_metadata)`.
///
/// Sorts returned tensors deterministically by `(data_start, data_end)` in physical file layout order
/// so sequential streaming reads never seek backward, and validates `data_end >= data_start` on every entry.
///
/// Used by: `read_safetensors_header_from_file`, streaming quantizers, and integration tests.
/// Calls: `serde_json::from_slice`, `slice::sort_by_key`.
pub fn parse_safetensors_header(
    json_bytes: &[u8],
) -> Result<(Vec<SafetensorsTensorMeta>, Option<Value>), String> {
    let root: serde_json::Map<String, Value> = serde_json::from_slice(json_bytes)
        .map_err(|e| format!("failed to parse safetensors header JSON: {}", e))?;

    let mut metadata_val = None;
    let mut tensors = Vec::with_capacity(root.len());

    for (k, v) in root {
        if k == "__metadata__" {
            metadata_val = Some(v);
            continue;
        }
        let obj = v
            .as_object()
            .ok_or_else(|| format!("tensor '{}' entry not an object", k))?;
        let dtype = obj
            .get("dtype")
            .and_then(|x| x.as_str())
            .ok_or_else(|| format!("tensor '{}' missing dtype", k))?
            .to_string();
        let shape_arr = obj
            .get("shape")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("tensor '{}' missing shape", k))?;
        let mut shape = Vec::with_capacity(shape_arr.len());
        for d in shape_arr {
            let dim = d
                .as_u64()
                .ok_or_else(|| format!("tensor '{}' invalid dim", k))? as usize;
            shape.push(dim);
        }
        let offs = obj
            .get("data_offsets")
            .and_then(|x| x.as_array())
            .ok_or_else(|| format!("tensor '{}' missing data_offsets", k))?;
        if offs.len() != 2 {
            return Err(format!("tensor '{}' data_offsets len != 2", k));
        }
        let start = offs[0].as_u64().ok_or("invalid start offset")?;
        let end = offs[1].as_u64().ok_or("invalid end offset")?;
        if end < start {
            return Err(format!("tensor '{}' end < start", k));
        }
        tensors.push(SafetensorsTensorMeta {
            name: k,
            dtype,
            shape,
            data_start: start,
            data_end: end,
        });
    }

    tensors.sort_by_key(|t| (t.data_start, t.data_end));
    Ok((tensors, metadata_val))
}

/// Read ONLY the 8-byte length prefix and JSON header from a `.safetensors` file on disk without reading tensor bodies.
///
/// Returns `(header_byte_len, raw_header_bytes, sorted_tensors, optional_metadata)` where tensor data payloads
/// begin at file byte offset `8 + header_byte_len as u64`.
///
/// Used by: Multi-shard checkpoint packagers, runtime checkpoint loaders, and header inspection tools.
/// Calls: `File::open`, `Read::read_exact`, `parse_safetensors_header`.
pub fn read_safetensors_header_from_file(
    path: &Path,
) -> Result<(usize, Vec<u8>, Vec<SafetensorsTensorMeta>, Option<Value>), String> {
    let mut f = File::open(path).map_err(|e| format!("failed opening '{}': {}", path.display(), e))?;
    let mut header_len_bytes = [0u8; 8];
    f.read_exact(&mut header_len_bytes)
        .map_err(|e| format!("failed reading header len of '{}': {}", path.display(), e))?;
    let header_byte_len = u64::from_le_bytes(header_len_bytes) as usize;
    let mut raw = vec![0u8; header_byte_len];
    f.read_exact(&mut raw)
        .map_err(|e| format!("failed reading header JSON of '{}': {}", path.display(), e))?;
    let (tensors, meta) = parse_safetensors_header(&raw)?;
    Ok((header_byte_len, raw, tensors, meta))
}

/// Serialize `tensors` and optional `"__metadata__"` into an 8-byte ASCII-space-padded `.safetensors` JSON header.
///
/// Mathematical exactness: Padding `bytes` with ASCII `' '` (`0x20`) until `bytes.len() % 8 == 0` guarantees
/// that `8 + bytes.len()` is a multiple of 8 bytes so memory-mapped tensor payloads begin on an 8-byte aligned boundary.
///
/// Used by: `slice-safetensors`, `.safetensors` dequantizers, and `engine/tests/common/safetensors_builder.rs`.
/// Calls: `serde_json::to_vec`.
pub fn build_safetensors_header_json(
    tensors: &[SafetensorsTensorMeta],
    metadata_val: &Option<Value>,
) -> Vec<u8> {
    let mut map = serde_json::Map::new();
    if let Some(m) = metadata_val {
        map.insert("__metadata__".to_string(), m.clone());
    }
    for t in tensors {
        let mut tobj = serde_json::Map::new();
        tobj.insert("dtype".to_string(), Value::String(t.dtype.clone()));
        tobj.insert(
            "shape".to_string(),
            Value::Array(t.shape.iter().map(|&d| Value::Number((d as u64).into())).collect()),
        );
        tobj.insert(
            "data_offsets".to_string(),
            Value::Array(vec![
                Value::Number(t.data_start.into()),
                Value::Number(t.data_end.into()),
            ]),
        );
        map.insert(t.name.clone(), Value::Object(tobj));
    }
    let mut bytes = serde_json::to_vec(&Value::Object(map)).expect("serialize safetensors header");
    while bytes.len() % 8 != 0 {
        bytes.push(b' ');
    }
    bytes
}

/// Return `true` when `name` ends with a recognized companion scale, zero-point, group-index,
/// bias, or quantization-state suffix that must remain in exact native passthrough format.
#[inline]
pub fn is_companion_tensor_name(name: &str) -> bool {
    const SUFFIXES: &[&str] = &[
        ".weight_scale",
        ".weight_scale_2",
        ".weight_global_scale",
        ".weight_scale_inv",
        ".input_scale",
        ".input_global_scale",
        ".k_scale",
        ".v_scale",
        ".q_scale",
        ".scales",
        ".qzeros",
        ".zeros",
        ".zero_point",
        ".g_idx",
        ".SCB",
        ".bias",
        ".absmax",
        ".quant_state",
        "_scale",
    ];
    SUFFIXES.iter().any(|s| name.ends_with(s))
}

/// Strip `.weight`, `.qweight`, or `.weight_packed` from the end of `name` to obtain its layer module prefix.
#[inline]
pub fn strip_weight_suffix(name: &str) -> &str {
    if let Some(p) = name.strip_suffix(".weight") {
        p
    } else if let Some(p) = name.strip_suffix(".qweight") {
        p
    } else if let Some(p) = name.strip_suffix(".weight_packed") {
        p
    } else {
        name
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn test_safetensors_header_roundtrip_and_8b_padding() {
        let tensors = vec![
            SafetensorsTensorMeta {
                name: "b.weight".to_string(),
                dtype: "BF16".to_string(),
                shape: vec![16, 64],
                data_start: 4,
                data_end: 2052,
            },
            SafetensorsTensorMeta {
                name: "a.scale".to_string(),
                dtype: "F32".to_string(),
                shape: vec![],
                data_start: 0,
                data_end: 4,
            },
        ];
        let meta = Some(json!({"format": "pt"}));
        let hdr = build_safetensors_header_json(&tensors, &meta);
        assert_eq!(hdr.len() % 8, 0);

        let (parsed, parsed_meta) = parse_safetensors_header(&hdr).unwrap();
        assert_eq!(parsed_meta, meta);
        // Sorted by data_start: "a.scale" (0..4) before "b.weight" (4..2052)
        assert_eq!(parsed[0].name, "a.scale");
        assert_eq!(parsed[0].elem_count(), 1);
        assert_eq!(parsed[1].name, "b.weight");
        assert_eq!(parsed[1].elem_count(), 1024);
    }
}
