// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-exact lossless round-trip verifier (`verify_lossless`) for `lossless_dyadic_integer_v1`
//! `.safetensors` shards and multi-shard checkpoint directories.
//!
//! Verifies:
//! 1. `256 B` header and per-tensor payload alignment.
//! 2. `100.000%` bit-exact reconstruction of every original tensor across Format `0` (`Passthrough`),
//!    all active `next_gen` formats (`BF16`, `FP16`, `FP32`, `FP8`, `INT8`, `GPTQ INT4`, `NVFP4`),
//!    `column_shift_u32` (own or shared), `verify_inv_perm_u16` (row/col/3D-MoE), `3D` fused
//!    split-2D & native-3D MoE slabs, `Conv1d`/`Conv2d`/`Conv3d` lowered weights, and tied
//!    `embed_tokens <-> lm_head`/`proj_out`.
//! 3. Zero missing or duplicated original tensors across single-shard and multi-shard checkpoints.
//!
//! Modular layout (Rust 2018 module-root keeping `verify_lossless.rs` on disk):
//! - `verify_lossless/shared_helpers.rs`: 256-byte alignment, descriptor parsing, companion keys,
//!   inverse-permuted bias check, and minimal per-tensor `LoadedSafetensors` view builder.
//! - `verify_lossless/bf16_decoder.rs`: Buffer 1 / Buffer 2 sentinel & bounds checks and described
//!   `BF16` / `FP16` / `FP32` decoding.
//! - `verify_lossless/loaded_shard_verify.rs`: In-memory `LoadedSafetensors` per-format verifier.
//! - `verify_lossless/indexed_shard_verify.rs`: Header-only streaming shard verifier (`0` `mmap`).
//!
//! Used by: `bitlock` CLI `verify`, `next_gen_codec::inspect_and_dequantize`, L1/L3 unit tests.
//! Calls: `verify_lossless::{bf16_decoder, indexed_shard_verify, loaded_shard_verify, shared_helpers}`,
//! `common::memory_budget`, `next_gen_codec::safetensors_io`, `rayon`.

mod bf16_decoder;
mod indexed_shard_verify;
mod loaded_shard_verify;
mod shared_helpers;

pub(crate) use bf16_decoder::decode_described_bf16;
pub(crate) use shared_helpers::is_companion_tensor_key;

use crate::common::memory_budget::MemBudget;
use crate::next_gen_codec::safetensors_io::{LoadedSafetensors, SafetensorsHeaderIndex};
use indexed_shard_verify::verify_one_quant_shard_indexed;
use loaded_shard_verify::verify_one_quant_shard;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

/// Structured report from `verify_quantized_safetensors`, `verify_quantized_dir`, and
/// `verify_loaded_pair`.
///
/// Used by: `cli::commands_verify_inspect`, `next_gen_codec` callers and unit tests.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct LosslessVerifyReport {
    pub outcome_lossless_match: bool,
    pub original_bytes: usize,
    pub quantized_bytes: usize,
    pub total_original_tensors: usize,
    pub encoded_tensors: usize,
    pub passthrough_tensors: usize,
    pub aligned_256_ok: bool,
    pub mismatches: Vec<String>,
}

/// Per-shard verification result folded deterministically in sorted shard order.
struct ShardVerifyOutcome {
    quantized_bytes: usize,
    verified_orig_keys: BTreeSet<String>,
    encoded_tensors: usize,
    passthrough_tensors: usize,
    aligned_256_ok: bool,
    mismatches: Vec<String>,
}

/// Verify a single quantized `.safetensors` file against its unmodified original `.safetensors`
/// file.
///
/// Used by: `cli::commands_verify_inspect`, `oracle_tests`, `multimodal_tests`.
/// Calls: `LoadedSafetensors::open`, `verify_loaded_pair`.
pub fn verify_quantized_safetensors(
    orig_path: &Path,
    quant_path: &Path,
) -> Result<LosslessVerifyReport, String> {
    let orig = LoadedSafetensors::open(orig_path)?;
    let quant = LoadedSafetensors::open(quant_path)?;
    verify_loaded_pair(&orig, &quant)
}

/// Verify a quantized checkpoint directory (single-shard or multi-shard with cross-shard tied
/// heads / colocated MoE & MLP families) against its unmodified original directory (`D-08`, `D-16`)
/// using auto-resolved [`MemBudget`].
///
/// Used by: `next_gen_codec` multi-shard tests and default directory-verify callers.
/// Calls: `MemBudget::resolve`, `verify_quantized_dir_with_budget`.
pub fn verify_quantized_dir(
    orig_dir: &Path,
    quant_dir: &Path,
) -> Result<LosslessVerifyReport, String> {
    let budget = MemBudget::resolve("auto")?;
    verify_quantized_dir_with_budget(orig_dir, quant_dir, &budget)
}

/// Verify a quantized checkpoint directory against its unmodified original directory inside a
/// scoped `rayon` pool bounded by `budget` (`512 MiB`/worker shard cap, `0` `mmap`, `0` float math),
/// folding per-shard outcomes deterministically in sorted shard order.
///
/// Used by: `cli::commands_verify_inspect`, `verify_quantized_dir`.
/// Calls: `collect_sorted_safetensors_shards`, `MemBudget::install_in_pool`,
/// `SafetensorsHeaderIndex::open_header_only`, `verify_one_quant_shard_indexed`.
pub fn verify_quantized_dir_with_budget(
    orig_dir: &Path,
    quant_dir: &Path,
    budget: &MemBudget,
) -> Result<LosslessVerifyReport, String> {
    const VERIFY_SHARD_RAM_PER_WORKER_BYTES: u64 = 512 * 1024 * 1024;

    let orig_shards = collect_sorted_safetensors_shards(orig_dir)?;
    let quant_shards = collect_sorted_safetensors_shards(quant_dir)?;

    // Build header-only index of all original shards (zero full-checkpoint RAM load).
    let mut orig_indices = Vec::with_capacity(orig_shards.len());
    let mut orig_owner: BTreeMap<String, usize> = BTreeMap::new();
    let mut original_bytes = 0usize;
    for (idx, shard) in orig_shards.iter().enumerate() {
        let header_index = SafetensorsHeaderIndex::open_header_only(&orig_dir.join(shard))?;
        original_bytes += header_index.file_len;
        for name in header_index.tensors.keys() {
            orig_owner.insert(name.clone(), idx);
        }
        orig_indices.push(header_index);
    }

    let shard_worker_cap = (budget.effective_ram_budget_bytes / VERIFY_SHARD_RAM_PER_WORKER_BYTES)
        .max(1)
        .min(usize::MAX as u64) as usize;
    let mut shard_budget = budget.clone();
    shard_budget.resolved_threads = budget
        .resolved_threads
        .min(shard_worker_cap)
        .min(quant_shards.len())
        .max(1);

    let shard_outcomes: Vec<Result<ShardVerifyOutcome, String>> = shard_budget.install_in_pool(|| {
        quant_shards
            .par_iter()
            .map(|shard_name| {
                let quant =
                    SafetensorsHeaderIndex::open_header_only(&quant_dir.join(shard_name))?;
                let mut outcome = ShardVerifyOutcome {
                    quantized_bytes: quant.file_len,
                    verified_orig_keys: BTreeSet::new(),
                    encoded_tensors: 0,
                    passthrough_tensors: 0,
                    aligned_256_ok: true,
                    mismatches: Vec::new(),
                };
                verify_one_quant_shard_indexed(
                    &quant,
                    &orig_indices,
                    &orig_owner,
                    &mut outcome.verified_orig_keys,
                    &mut outcome.encoded_tensors,
                    &mut outcome.passthrough_tensors,
                    &mut outcome.aligned_256_ok,
                    &mut outcome.mismatches,
                )?;
                Ok(outcome)
            })
            .collect()
    })?;

    let mut mismatches = Vec::new();
    let mut aligned_256_ok = true;
    let mut quantized_bytes = 0usize;
    let mut verified_orig_keys: BTreeSet<String> = BTreeSet::new();
    let mut encoded_tensors = 0usize;
    let mut passthrough_tensors = 0usize;

    for outcome in shard_outcomes {
        let outcome = outcome?;
        quantized_bytes += outcome.quantized_bytes;
        encoded_tensors += outcome.encoded_tensors;
        passthrough_tensors += outcome.passthrough_tensors;
        aligned_256_ok &= outcome.aligned_256_ok;
        mismatches.extend(outcome.mismatches);
        for key in outcome.verified_orig_keys {
            if !verified_orig_keys.insert(key.clone()) {
                mismatches.push(format!(
                    "Duplicate verification of original tensor '{}'",
                    key
                ));
            }
        }
    }

    // Ensure every original tensor across all shards was verified (zero missing keys).
    for orig_name in orig_owner.keys() {
        if !verified_orig_keys.contains(orig_name) {
            mismatches.push(format!(
                "Original tensor '{}' missing from quantized checkpoint directory",
                orig_name
            ));
        }
    }

    let outcome_lossless_match = mismatches.is_empty() && aligned_256_ok;
    Ok(LosslessVerifyReport {
        outcome_lossless_match,
        original_bytes,
        quantized_bytes,
        total_original_tensors: orig_owner.len(),
        encoded_tensors,
        passthrough_tensors,
        aligned_256_ok,
        mismatches,
    })
}

/// Verify an already-loaded original vs. quantized `.safetensors` pair (used by both disk and
/// in-memory L1 unit tests).
///
/// Used by: `verify_quantized_safetensors`, `next_gen_codec` and `next_gen_runtime` tests.
/// Calls: `loaded_shard_verify::verify_one_quant_shard`.
pub fn verify_loaded_pair(
    orig: &LoadedSafetensors,
    quant: &LoadedSafetensors,
) -> Result<LosslessVerifyReport, String> {
    let mut mismatches = Vec::new();
    let mut aligned_256_ok = true;
    let mut verified_orig_keys: BTreeSet<String> = BTreeSet::new();
    let mut encoded_tensors = 0usize;
    let mut passthrough_tensors = 0usize;

    verify_one_quant_shard(
        quant,
        &|name| {
            orig.tensors
                .get(name)
                .ok_or_else(|| format!("Original tensor '{}' not found", name))
        },
        &|name| orig.tensor_bytes(name).map(|slice| slice.to_vec()),
        &mut verified_orig_keys,
        &mut encoded_tensors,
        &mut passthrough_tensors,
        &mut aligned_256_ok,
        &mut mismatches,
    )?;

    for orig_name in orig.tensors.keys() {
        if !verified_orig_keys.contains(orig_name) {
            mismatches.push(format!(
                "Original tensor '{}' missing from quantized safetensors",
                orig_name
            ));
        }
    }

    let original_bytes = orig.file_len();
    let quantized_bytes = quant.file_len();
    let outcome_lossless_match = mismatches.is_empty() && aligned_256_ok;

    Ok(LosslessVerifyReport {
        outcome_lossless_match,
        original_bytes,
        quantized_bytes,
        total_original_tensors: orig.tensors.len(),
        encoded_tensors,
        passthrough_tensors,
        aligned_256_ok,
        mismatches,
    })
}

/// Collect and lexicographically sort all `.safetensors` filenames directly inside `dir`.
///
/// Used by: `verify_quantized_dir_with_budget`.
/// Calls: `std::fs::read_dir`.
fn collect_sorted_safetensors_shards(dir: &Path) -> Result<Vec<String>, String> {
    let mut shards = Vec::new();
    for entry in
        std::fs::read_dir(dir).map_err(|err| format!("Failed to read {}: {}", dir.display(), err))?
    {
        let entry = entry.map_err(|err| format!("Dir entry error: {}", err))?;
        let file_name = entry.file_name().to_string_lossy().to_string();
        if file_name.ends_with(".safetensors") {
            shards.push(file_name);
        }
    }
    shards.sort();
    if shards.is_empty() {
        return Err(format!("No .safetensors shards found in {}", dir.display()));
    }
    Ok(shards)
}
