// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Canonical `.safetensors` shard builders shared across all Rust integration test suites.
//!
//! Uses `bitlock::common::safetensors_header::build_safetensors_header_json` to construct 8-byte
//! space-padded JSON headers and sequential tensor bodies without duplicating header serialization.
//!
//! Used by: `cli_and_abi_integration.rs`, `exhaustive_parity.rs`, `v03_streaming_packager.rs`,
//! and `runtime_parity/*`.
//! Calls: `bitlock::common::safetensors_header::{SafetensorsTensorMeta, build_safetensors_header_json}`
//! and `std::fs::File`.

use bitlock::common::safetensors_header::{build_safetensors_header_json, SafetensorsTensorMeta};
use serde_json::Value;
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// Assemble a complete `.safetensors` file in memory (`8`-byte header length + padded JSON header + bodies)
/// from borrowed `(name, dtype, shape, bytes)` entries and optional `"__metadata__"`.
///
/// Used by: `write_safetensors_borrowed` and SHA-256 round-trip tests in `exhaustive_parity.rs`.
/// Calls: `build_safetensors_header_json`.
pub fn build_safetensors_bytes(
    meta_opt: Option<Value>,
    entries: &[(&str, &str, Vec<usize>, &[u8])],
) -> Vec<u8> {
    let mut metas = Vec::with_capacity(entries.len());
    let mut cursor = 0u64;
    let mut total_body = 0usize;
    for (name, dt, shape, bytes) in entries {
        let start = cursor;
        let end = cursor + bytes.len() as u64;
        metas.push(SafetensorsTensorMeta {
            name: (*name).to_string(),
            dtype: (*dt).to_string(),
            shape: shape.clone(),
            data_start: start,
            data_end: end,
        });
        cursor = end;
        total_body += bytes.len();
    }
    let hdr_bytes = build_safetensors_header_json(&metas, &meta_opt);
    let mut out = Vec::with_capacity(8 + hdr_bytes.len() + total_body);
    out.extend_from_slice(&(hdr_bytes.len() as u64).to_le_bytes());
    out.extend_from_slice(&hdr_bytes);
    for (_, _, _, bytes) in entries {
        out.extend_from_slice(bytes);
    }
    out
}

/// Write a `.safetensors` file to `path` from borrowed `(name, dtype, shape, &[u8])` entries.
///
/// Used by: `cli_and_abi_integration.rs`, `exhaustive_parity.rs`, and `runtime_parity/*`.
/// Calls: `build_safetensors_header_json`, `File::create`, `Write::write_all`.
pub fn write_safetensors_borrowed(
    path: &Path,
    meta_opt: Option<Value>,
    entries: &[(&str, &str, Vec<usize>, &[u8])],
) {
    let mut metas = Vec::with_capacity(entries.len());
    let mut cursor = 0u64;
    for (name, dtype, shape, data) in entries {
        let end = cursor + data.len() as u64;
        metas.push(SafetensorsTensorMeta {
            name: (*name).to_string(),
            dtype: (*dtype).to_string(),
            shape: shape.clone(),
            data_start: cursor,
            data_end: end,
        });
        cursor = end;
    }
    let hdr_bytes = build_safetensors_header_json(&metas, &meta_opt);
    let mut f = File::create(path).expect("create test safetensors file");
    f.write_all(&(hdr_bytes.len() as u64).to_le_bytes()).unwrap();
    f.write_all(&hdr_bytes).unwrap();
    for (_, _, _, data) in entries {
        f.write_all(data).unwrap();
    }
}

/// Write a `.safetensors` file to `path` from owned `(name, dtype, shape, Vec<u8>)` entries.
///
/// Used by: `v03_streaming_packager.rs`.
/// Calls: `write_safetensors_borrowed`.
pub fn write_safetensors_file(
    path: &Path,
    meta_opt: Option<Value>,
    tensors: &[(&str, &str, Vec<usize>, Vec<u8>)],
) {
    let borrowed: Vec<(&str, &str, Vec<usize>, &[u8])> = tensors
        .iter()
        .map(|(n, dt, sh, b)| (*n, *dt, sh.clone(), b.as_slice()))
        .collect();
    write_safetensors_borrowed(path, meta_opt, &borrowed);
}
