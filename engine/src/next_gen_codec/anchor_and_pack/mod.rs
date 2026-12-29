// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Bit-planar chained-popcount BF16 encoder & bit-exact decoder (`Format 2` for `lm_head` /
//! `embed_bf16_chained_popcount_gather_core13`) and delegated subtractive-octave dispatch (`Formats 10, 11`), supporting:
//! - `Format 2` (`Bf16ChainedPopcount12OctDirect`): single-buffer Direct `8+2` / `SINT8` `Plane-A`
//!   (`PLANE_A_IS_8BIT == 1`, `PLANE_A_IS_S8 == 1`) with `O(1)` per-row offsets and `20 B/row`
//!   `16`-sub-block `funnel_norms_u32` for `lm_head` / tied `embed_tokens`
//! - Delegated `Format 10` (`Bf16SubtractiveSevenOctave`) and `Format 11` (`Fp16SubtractiveFourOctave`)
//!
//! 100% pure integer / bit-exact (`0` hardware float math).
//! Backed formally by `BitLock.NextGenLosslessOperational`.
//!
//! Used by: `quantize_model.rs`, `verify_lossless.rs`, `column_shift.rs`, L1 tests.
//! Calls: `tensor_encoder`, `tile_encoders_standard`, `decoder`, `binary_format`, `funnel_norms`.

mod decoder;
mod tensor_encoder;
mod tile_encoders_standard;

pub use decoder::decode_bf16_tensor;
pub use tensor_encoder::encode_bf16_tensor;

use crate::next_gen_codec::binary_format::{Buffer1Header, FormatId};

/// Encoding options for a BF16 2D matrix (`E = 1`) or `3D [E, M, K]` MoE slab.
#[derive(Debug, Clone, Copy)]
pub struct Bf16EncodeOptions {
    pub format_id: FormatId,
    pub has_o1_row_offsets: bool,
    pub plane_a_is_8bit: bool,
    pub emit_funnel_norms: bool,
    pub has_column_shift: bool,
}

/// Encoded BF16 single-packed-SSBO result (plus optional `weight_buf2_u32` for Mode A).
#[derive(Debug, Clone)]
pub struct EncodedBf16Buffers {
    pub buf1_u32: Vec<u32>,
    pub buf2_u32: Option<Vec<u32>>,
    pub header1: Buffer1Header,
    pub n_csr_entries: usize,
}

pub(super) struct EncodedTile {
    pub(super) buf1_words: Vec<u32>,
    #[allow(dead_code)]
    pub(super) buf2_words: Vec<u32>,
    /// `(local_row_in_tile, global_col, raw_bf16_bits)` for `Buffer 1` `Row-CSR` (`delta >= 11`, subnormals, specials).
    pub(super) csr_entries: Vec<(usize, usize, u16)>,
    #[allow(dead_code)]
    pub(super) tail_csr_entries: Vec<(usize, usize, u16)>,
}

/// Flatten per-`(expert, row, chunk)` CSR buckets into contiguous `(rowptr_words, entry_words)`.
pub(super) fn flatten_chunked_csr_buckets(buckets: &[Vec<u32>], total_entries: usize) -> (Vec<u32>, Vec<u32>) {
    if total_entries == 0 {
        return (Vec::new(), Vec::new());
    }
    let mut rowptr_words: Vec<u32> = Vec::with_capacity(buckets.len() + 1);
    let mut entry_words: Vec<u32> = Vec::with_capacity(total_entries);
    let mut entry_cursor = 0u32;
    for bucket in buckets {
        rowptr_words.push(entry_cursor);
        entry_words.extend_from_slice(bucket);
        entry_cursor += bucket.len() as u32;
    }
    rowptr_words.push(entry_cursor);
    (rowptr_words, entry_words)
}
