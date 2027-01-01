// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Zero-copy `256 B`-aligned `.safetensors` checkpoint loader & VRAM arena
//! (`engine/src/next_gen_runtime/buffer_arena/`).
//!
//! Loads both next-generation quantized `.safetensors` checkpoints (`codec_schema_version = 1.0.0`,
//! `Format IDs 0..10`) and unmodified native `.safetensors` checkpoints (`Format 0` Passthrough)
//! directly into `DEVICE_LOCAL` VRAM:
//! - Parses `Buffer1Header` (`64 B`) and `Buffer2Header` (`24 B`) from host file bytes BEFORE
//!   upload (`0` D2H downloads, `Core Rule 1`).
//! - Skips `*.verify_inv_perm_u16` completely (`0` VRAM bytes).
//! - Deduplicates `tied_target_ref` (`embed_tokens` <-> `lm_head` / `language_model.lm_head` /
//!   `proj_out`) and `shared_column_shift_ref` (`0` duplicate VRAM allocations).
//!
//! Organized into single-purpose submodules (`Core Rules 2 & 4`):
//! - `safetensors_parser`: shard discovery, header JSON parsing, and byte slicing.
//! - `checkpoint_loader`: main VRAM upload arena passes (shifts, sibling stacking, quantized
//!   buffers, verbatim passthrough, tied bindings, and `lm_head` sidecars).
//! - `base_quantized_passthrough`: unmodified base `.safetensors` GPTQ INT4 and NVFP4
//!   split-2D MoE slab stacking and 2D passthrough binding.
//! - `sibling_row_stacking`: Lean-proved sibling projection (`Q/K/V`, `Gate/Up`) host-side
//!   row-stacking prior to VRAM upload.
//!
//! Used by: `crate::next_gen_runtime::{embed_and_lm_head, transformer_runner, model_families, qwen4_layer_dispatch, multimodal_vlm, multimodal_audio}`.
//! Calls: `crate::next_gen_runtime::{abi, vulkan_context}`, `serde_json`.

mod base_quantized_passthrough;
mod checkpoint_loader;
mod safetensors_parser;
mod sibling_row_stacking;

pub use sibling_row_stacking::{can_row_stack_headers, stack_sibling_weight_buffers};

use crate::backends::vulkan::allocator::VulkanDeviceBuffer;
use crate::next_gen_runtime::abi::{Buffer1Header, Buffer2Header, FormatId};
use serde::Deserialize;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;

/// Per-tensor metadata entry stored inside `"__metadata__"."tensor_descriptors_json"`.
#[derive(Clone, Debug, Deserialize)]
pub struct NextGenTensorDescriptor {
    pub format_id: u32,
    pub orig_dtype: String,
    pub orig_shape: Vec<usize>,
    #[serde(default)]
    pub flags: u32,
    #[serde(default)]
    pub source_layout: Option<String>,
    #[serde(default)]
    pub source_name_template: Option<String>,
    #[serde(default)]
    pub shared_column_shift_ref: Option<String>,
    #[serde(default)]
    pub paired_perm_group: Option<String>,
    #[serde(default)]
    pub tied_target_ref: Option<String>,
}

/// Raw `.safetensors` entry parsed from a shard's JSON header.
#[derive(Clone, Debug)]
pub(super) struct RawTensorEntry {
    pub(super) shard_path: PathBuf,
    pub(super) dtype: String,
    pub(super) shape: Vec<usize>,
    pub(super) data_start: u64,
    pub(super) data_end: u64,
}

/// Parsed shard-level metadata and tensor table (host-only, `0` VRAM allocated yet).
#[derive(Clone, Debug)]
pub struct ParsedSafetensorsCheckpoint {
    pub is_nextgen_quantized: bool,
    pub speculative_mode: String,
    pub descriptors: HashMap<String, NextGenTensorDescriptor>,
    pub(super) raw_entries: HashMap<String, RawTensorEntry>,
    pub total_file_bytes: u64,
}

/// A loaded logical weight tensor residing in `DEVICE_LOCAL` VRAM.
pub struct LoadedNextGenWeight {
    pub logical_name: String,
    pub format_id: FormatId,
    pub orig_dtype: String,
    pub orig_shape: Vec<usize>,
    pub buf1_header: Option<Buffer1Header>,
    pub buf2_header: Option<Buffer2Header>,
    pub weight_buf1: Arc<VulkanDeviceBuffer>,
    pub weight_buf2: Option<Arc<VulkanDeviceBuffer>>,
    pub column_shift_buf: Option<Arc<VulkanDeviceBuffer>>,
    pub paired_perm_group: Option<String>,
}

/// Load-time contiguous `[gate | up]` VRAM slab pairing identical-format dense `gate_proj` + `up_proj`
/// tensors for fused `M2` (`GateUp + Pure-Integer 0-ULP SwiGLU`) with `0` extra SSBO bindings and
/// `0` on-disk `.safetensors` changes (`Core Rule 1`, `Appendix B.2`).
pub struct ContiguousGateUpSlab {
    pub format_id: FormatId,
    pub intermediate_rows: u32,
    pub input_cols: u32,
    pub buf1_combined: Arc<VulkanDeviceBuffer>,
    pub up_buf1_u32_offset: u32,
    pub buf2_combined: Option<Arc<VulkanDeviceBuffer>>,
    pub up_buf2_u32_offset: u32,
    pub column_shift_buf: Option<Arc<VulkanDeviceBuffer>>,
}

/// Complete VRAM-resident weight arena for a single model checkpoint.
pub struct NextGenModelArena {
    pub is_nextgen_quantized: bool,
    pub speculative_mode: String,
    pub total_file_bytes: u64,
    pub vram_weight_bytes: u64,
    pub weights: HashMap<String, Arc<LoadedNextGenWeight>>,
    pub shared_column_shifts: HashMap<String, Arc<VulkanDeviceBuffer>>,
    /// Load-time contiguous `[gate | up]` slabs keyed by dense decoder `layer_idx` (`Appendix B.2`).
    pub contiguous_gate_up_slabs: HashMap<usize, Arc<ContiguousGateUpSlab>>,
    /// Optional load-time `MatrixBlockFibers` `lm_head` vocab-row permutation (`lm_head_fiber_perm_u32[V]`).
    pub lm_head_fiber_perm_buf: Option<Arc<VulkanDeviceBuffer>>,
    /// Host copy of `lm_head_fiber_perm_u32[V]` retained at load time so stochastic scratch and
    /// diagnostic logit unpermutation require `0` runtime D2H downloads (`Core Rule 1`).
    pub lm_head_fiber_perm_host: Option<Arc<[u32]>>,
}
