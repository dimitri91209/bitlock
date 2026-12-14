// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! Multi-tier quantization cascade selectors, block encoders, and bit-exact payload decoders.
//!
//! Arranges the complete BitLock offline quantization cascade in chronological execution order:
//! 1. Version 0.1 seven-substream block-aligned octave-sliced 2-of-4 sparse 4-bit integer (`BAOST-4`)
//!    and dual-4-bit micro-scaled `NVFP4` chunk encoders and decoders (`encode_float_chunk`,
//!    `decode_float_chunk`, `encode_nvfp4_chunk`, `decode_nvfp4_chunk`).
//! 2. Shared 16-element lossless block helpers and version 0.2 seven-tier ascending throughput
//!    cascade (`CODEC_CASCADE_V2`, `encode_cascade_chunk`, `decode_cascade_chunk`).
//! 3. Version 0.3 64-element natural and Walsh-Hadamard (`H_64`) block quantizers (`QuantizedBlock64`,
//!    `tolerance_for_block_tier_mode`, `T1..T7` encoders and decoders).
//! 4. Version 0.3 multi-plane `CODEC_BITLOCK_V3` top-level cascade selector and universal tensor decoder
//!    (`encode_bitlock_v3`, `decode_bitlock_v3`, `decode_bitlock_v3_with_dtype`), routing 2D/3D Matrix-Core
//!    weights (`[16 x 64]` zero-padded at unaligned `(M, K)` boundaries) into `256`-byte-aligned
//!    Wave32 Structure-of-Arrays Matrix-Core tiles, untied `embed_tokens` into direct `O(1)` planes,
//!    and `lm_head` / tied embeddings into two-plane `ExactFunnel` layouts while strictly honoring
//!    `DisabledDtypesMask` and `stored_bytes <= native_bytes`.
//!
//! Used by: `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes}`, `crate::baost4`,
//! `crate::tops_cascade`, `crate::packaging`, `crate::runtime`, `crate::verification`, and `engine/tests/`.
//! Calls: `crate::common::binary_io::{pad8, read_width_u64_le, write_width_u64_le}`, and sibling
//! modules `crate::codec::{descriptor_types, dyadic_bijections, orthogonal_transforms,
//! swizzled_matrix_tiles, exact_funnel_planes}`.

use crate::codec::descriptor_types::{
    assemble_v3_passthrough, assemble_v3_payload, csr_patch_record_bytes, csr_patch_record_count,
    decode_csr_patch_record_f64, estimate_funnel_vs_single_roofline, estimate_v3_plane_a_bytes,
    pack_indexed_tier_plane, pack_cascade_payload_with_tags, parse_swizzled_tile_plane_header,
    parse_cascade_tags, parse_v3_payload_directory, push_bucket, read_swizzled_plane_logical_dims,
    roofline_tier_beats_native, subfmt_effective_peak_tops_rdna4, total_elems_u32,
    unpack_indexed_tier_plane, v3_plane_slice, AccuracyMode, BasisFlags, DisabledDtypesMask,
    DtypeCode, EncodedChunk, EncodingVariant, FloatFormat, PlaneBuild, ResidencyHint,
    RuntimeIntPrecisionTier, CascadeEncodedChunk, CascadeInputFormat, BitLockV3EncodeSpec, BitLockV3Encoded,
    TensorRole, TensorRuntimeDesc, QuantTier, QuantTierStats, QuantTierV3, QuantTierV3Stats,
    TransformKind, V3PlaneEntry, CSR_PATCH_RECORD_BYTES_DEFAULT, DESC_FLAG_HAS_POST_SCALE,
    DESC_FLAG_HAS_QZEROS, DESC_FLAG_HAS_SCALE, DESC_FLAG_HAS_SIGN_MASK,
    DESC_FLAG_HAS_WEIGHT_SCALE_INV, DESC_FLAG_HAS_W_SUM, DESC_FLAG_IS_PASSTHROUGH,
    DESC_FLAG_STRICT, DESC_FLAG_TIED_EMBED_LM_HEAD, DESC_FLAG_USE_24BIT_ACT_LOW, ENC_ASYM_AFFINE_INT4,
    ENC_BALANCED_DUAL_S4, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, ENC_BF16_CAST, ENC_BLOCK_CSR_PATCH,
    ENC_BLOCK_SCALES, ENC_COMPACT_DELTA_INT8, ENC_DIRECT_NVFP4, ENC_E2M1_PAIR_SPLIT, ENC_F16_CAST,
    ENC_F32_CAST, ENC_FINE_SLICE_2OF4, ENC_FP8_CAST, ENC_FP8_POS_COMPACT_5B,
    ENC_FP8_POS_COMPACT_6B, ENC_H64_SLICE1_INT4, ENC_INT8_SCALED, ENC_MIXED_S4_U4, ENC_NF4_LUT_Q16,
    ENC_PACKED_INT4, ENC_PASSTHROUGH, ENC_SIGN_MASK, ENC_SPARSE_2OF4, ENC_SPLIT3_BF16,
    ENC_STATIC_W_SUM, ENC_LEGACY_CASCADE_V2_COMPAT, ENC_UNSIGNED_MID_RISER, LSI4_DESC_MAGIC_V3,
    PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_NATIVE_REMAINDER,
    PLANE_FLAG_PLANE_B, PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EVEN_ODD, PLANE_TIER_ROW_ENVELOPE,
    PLANE_TIER_SCALE, PLANE_TIER_SIGN_MASK, PLANE_TIER_W_SUM, TILE_SUBFMT_BF16_TWO_PLANE_4BIT,
    TILE_SUBFMT_DENSE_INT8,
};
use crate::codec::gpu_execution_metadata::{
    parse_gpu_exec_meta_from_payload, try_attach_gpu_exec_meta_to_payload,
    visit_dyadic_outliers_in_meta, GpuExecMetaExtraInputs,
};
use crate::codec::dyadic_bijections::{
    balanced_dual_s4_combine, canonical_neg_zero_flush, classify_raw_bits, clz_recover_raw_bits,
    clz_recover_raw_bits_f64, combine_nibbles_to_q, combine_nibbles_to_q_i64,
    combine_nvfp4_dual_i4, decode_exp_delta_single_block64, decompose_block_16, e2m1_nib_to_f32,
    e2m1_nibble_to_q, encode_exp_delta_single_with_de_bits, encode_quad_3mode,
    encode_quad_3mode_i64, f32_to_bf16_bits_rne_nan_safe, f32_to_e2m1_nib_fast,
    f32_to_ue4m3_byte_exact, f64_exact_pow2_decomp, f64_to_nearest_raw_elem,
    f64_to_raw_u64_exact, float_exp_delta_params, mixed_s4u4_combine, neg_zero_dtype_pattern,
    neg_zero_float_mask, pack_dual_int4_block64_body, q_to_e2m1_nibble, raw_elem_to_f64,
    read_raw_elem_u64, scaled_int_to_raw_bits, select_2of4_quad_top2, select_exact_2of4_pair_quad,
    sign_extend_i4, split_nvfp4_dual_i4, split_q_i64_to_nibbles, split_q_to_nibbles,
    try_fit_exact_pow2_f32_scale_slice, try_fit_exact_scaled_int16, ue4m3_to_f32,
    unsigned_mid_riser_combine, write_raw_elem_u64, WeightClass, NF4_Q16_LEVELS,
};
use crate::codec::exact_funnel_planes::{
    count_voronoi_skippable_funnel_rows, decode_exp_delta_split_block64_f64,
    decode_exp_delta_two_plane_block64, decode_funnel_plane_b_into_bytes,
    is_split3_plane_b, is_supported_funnel_plane_a_subfmt, try_encode_v3_direct_o1_embed_grid,
    try_encode_v3_two_plane_funnel_grid,
};
use crate::codec::orthogonal_transforms::{
    block16_rademacher_signs, block64_rademacher_signs, forward_h64_block_exact,
    forward_k16_block_exact, inverse_h64_block_exact, inverse_k16_block_exact,
};
use crate::codec::swizzled_matrix_tiles::{
    decode_swizzled_tile_plane_blocks, encode_v3_swizzled_wave32_grid,
    try_fit_exact_dyadic_f64_row64,
};
use crate::common::binary_io::{pad8, read_width_u64_le, write_width_u64_le};

// ============================================================================
// Stage 1: Version 0.1 Seven-Substream Octave-Sliced Chunk Codecs
// ============================================================================

/// Pack per-block octave-pass counts (`counts`) into 4-bit nibbles (`0..=14` inline, `>= 15` marked
/// by sentinel `0xF` with exact `u8` values appended in a trailing overflow slice).
///
/// Mathematical exactness: Every pass count `0..=16` is uniquely recovered by reading the 4-bit nibble
/// at `blk` and consuming one overflow byte whenever the nibble equals `0xF`.
///
/// Used by: `encode_float_chunk_f64`, `encode_float_chunk`, `encode_nvfp4_chunk`.
/// Calls: None.
fn pack_pass_counts(counts: &[u8]) -> Vec<u8> {
    let mut out = Vec::with_capacity(counts.len().div_ceil(2));
    let mut nibble_buf: u8 = 0;
    let mut has_low = false;
    let mut overflow = Vec::new();
    for &c in counts {
        let code = if c <= 14 {
            c
        } else {
            overflow.push(c);
            0xF
        };
        if !has_low {
            nibble_buf = code & 0xF;
            has_low = true;
        } else {
            out.push(nibble_buf | ((code & 0xF) << 4));
            has_low = false;
        }
    }
    if has_low {
        out.push(nibble_buf);
    }
    out.extend_from_slice(&overflow);
    out
}

/// Unpack `num_blocks` per-block octave-pass counts from a buffer written by `pack_pass_counts`.
///
/// Used by: `decode_float_chunk_f64`, `decode_float_chunk`, `decode_nvfp4_chunk`.
/// Calls: None.
fn unpack_pass_counts(buf: &[u8], num_blocks: usize) -> Result<Vec<u8>, String> {
    let packed_bytes = num_blocks.div_ceil(2);
    if buf.len() < packed_bytes {
        return Err(format!(
            "corrupt block_pass_counts: expected >= {} bytes, got {}",
            packed_bytes,
            buf.len()
        ));
    }
    let mut out = Vec::with_capacity(num_blocks);
    let mut ovf_idx = packed_bytes;
    for blk in 0..num_blocks {
        let byte = buf[blk / 2];
        let nib = if (blk & 1) == 0 { byte & 0xF } else { byte >> 4 };
        if nib == 0xF {
            if ovf_idx >= buf.len() {
                return Err("corrupt block_pass_counts overflow stream".to_string());
            }
            out.push(buf[ovf_idx]);
            ovf_idx += 1;
        } else {
            out.push(nib);
        }
    }
    Ok(out)
}

/// Encode raw little-endian IEEE-754 64-bit floating-point (`F64`) bytes into a 7-substream `EncodedChunk`
/// using `15` four-bit slices per 4-octave pass (`52` mantissa bits + `4` octave-shift bits <= `60` signed bits).
///
/// Mathematical exactness: Normal `F64` numbers (`1 <= exp <= 2046`) peel cleanly in 4-octave windows
/// `delta = e_max - exp <= 3` without loss, while `-0.0`, subnormals, infinities, and `NaN` bit patterns
/// store verbatim `(rel_idx: u32, raw: u64)` records in `escape_stream`.
///
/// Used by: `encode_float_chunk`.
/// Calls: `encode_quad_3mode_i64`, `split_q_i64_to_nibbles`, `pack_pass_counts`.
fn encode_float_chunk_f64(raw_bytes: &[u8]) -> EncodedChunk {
    const N_SLICES: usize = 15;
    assert_eq!(raw_bytes.len() % 8, 0);
    let num_elems = raw_bytes.len() / 8;
    let num_blocks = num_elems.div_ceil(16);

    let mut pass_counts = Vec::with_capacity(num_blocks);
    let mut e_max_stream = Vec::with_capacity(num_blocks * 2);
    let mut quad_modes = Vec::with_capacity(num_blocks);
    let mut sel_nibbles = Vec::new();
    let mut slice_planes: Vec<Vec<u8>> = (0..N_SLICES).map(|_| Vec::new()).collect();
    let mut escape_stream = Vec::new();

    let mut pass_hist = [0u64; 17];
    let mut quad_mode_counts = [0u64; 3];
    let mut escape_count = 0u64;
    let m_mask = (1u64 << 52) - 1;

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (num_elems - base).min(16);
        let mut active_mask: u16 = 0;
        let mut exps = [0u16; 16];
        let mut mants = [0i64; 16];

        for j in 0..valid {
            let off = (base + j) * 8;
            let raw = u64::from_le_bytes(raw_bytes[off..off + 8].try_into().unwrap());
            if raw == 0 {
                continue;
            }
            let sign = (raw >> 63) & 1;
            let exp = ((raw >> 52) & 0x7FF) as u16;
            let mant = raw & m_mask;
            if exp == 0 || exp > 2046 {
                let rel_idx = (base + j) as u32;
                escape_stream.extend_from_slice(&rel_idx.to_le_bytes());
                escape_stream.extend_from_slice(&raw.to_le_bytes());
                escape_count += 1;
            } else {
                active_mask |= 1u16 << j;
                exps[j] = exp;
                let mag = ((1u64 << 52) | mant) as i64;
                mants[j] = if sign != 0 { -mag } else { mag };
            }
        }

        let mut np = 0usize;
        while active_mask != 0 {
            let mut e_max = 0u16;
            for j in 0..16 {
                if (active_mask & (1u16 << j)) != 0 && exps[j] > e_max {
                    e_max = exps[j];
                }
            }
            let mut q = [0i64; 16];
            for j in 0..16 {
                if (active_mask & (1u16 << j)) != 0 {
                    let delta = e_max - exps[j];
                    if delta <= 3 {
                        let k = 3 - delta;
                        q[j] = mants[j] << k;
                        active_mask &= !(1u16 << j);
                    }
                }
            }

            e_max_stream.extend_from_slice(&e_max.to_le_bytes());
            let mut mode_byte = 0u8;
            for q_idx in 0..4 {
                let quad = [
                    q[q_idx * 4],
                    q[q_idx * 4 + 1],
                    q[q_idx * 4 + 2],
                    q[q_idx * 4 + 3],
                ];
                let (mode, selector, active_vals, active_len) = encode_quad_3mode_i64(&quad);
                mode_byte |= (mode & 3) << (2 * q_idx);
                quad_mode_counts[mode as usize] += 1;
                if let Some(sel) = selector {
                    sel_nibbles.push(sel);
                }
                let mut nibs_a = [0u8; N_SLICES];
                let mut nibs_b = [0u8; N_SLICES];
                for pair in 0..(active_len / 2) {
                    split_q_i64_to_nibbles::<N_SLICES>(active_vals[2 * pair], &mut nibs_a);
                    split_q_i64_to_nibbles::<N_SLICES>(active_vals[2 * pair + 1], &mut nibs_b);
                    for r in 0..N_SLICES {
                        slice_planes[r].push((nibs_a[r] & 0xF) | ((nibs_b[r] & 0xF) << 4));
                    }
                }
            }
            quad_modes.push(mode_byte);
            np += 1;
        }
        pass_counts.push(np as u8);
        if np < pass_hist.len() {
            pass_hist[np] += 1;
        }
    }

    let mut sparse_selectors = Vec::with_capacity(sel_nibbles.len().div_ceil(2));
    for chunk in sel_nibbles.chunks(2) {
        let b0 = chunk[0] & 0xF;
        let b1 = if chunk.len() == 2 { chunk[1] & 0xF } else { 0 };
        sparse_selectors.push(b0 | (b1 << 4));
    }

    let total_slice_bytes: usize = slice_planes.iter().map(|v| v.len()).sum();
    let mut slice_payloads = Vec::with_capacity(total_slice_bytes);
    for r in (0..N_SLICES).rev() {
        slice_payloads.extend_from_slice(&slice_planes[r]);
    }

    let total_passes = quad_modes.len() as u64;
    EncodedChunk {
        substreams: [
            pack_pass_counts(&pass_counts),
            e_max_stream,
            quad_modes,
            sparse_selectors,
            slice_payloads,
            escape_stream,
            Vec::new(),
        ],
        num_blocks: num_blocks as u64,
        total_passes,
        pass_hist,
        quad_mode_counts,
        escape_count,
    }
}

/// Decode a 7-substream `F64` chunk written by `encode_float_chunk_f64` back into exact 64-bit IEEE bytes.
///
/// Used by: `decode_float_chunk`.
/// Calls: `unpack_pass_counts`, `combine_nibbles_to_q_i64`, `clz_recover_raw_bits_f64`.
fn decode_float_chunk_f64(
    num_elems: usize,
    substreams: &[Vec<u8>; 7],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    const N_SLICES: usize = 15;
    out_bytes.clear();
    out_bytes.resize(num_elems * 8, 0u8);
    if num_elems == 0 {
        return Ok(());
    }

    let num_blocks = num_elems.div_ceil(16);
    let pass_counts = unpack_pass_counts(&substreams[0], num_blocks)?;
    let e_max_stream = &substreams[1];
    let quad_modes = &substreams[2];
    let sparse_selectors = &substreams[3];
    let slice_payloads = &substreams[4];
    let escape_stream = &substreams[5];

    let total_passes: usize = pass_counts.iter().map(|&c| c as usize).sum();
    if e_max_stream.len() != total_passes * 2 || quad_modes.len() != total_passes {
        return Err(format!(
            "F64 pass stream length mismatch: total_passes={}, e_max_bytes={}, quad_modes={}",
            total_passes,
            e_max_stream.len(),
            quad_modes.len()
        ));
    }

    if slice_payloads.len() % N_SLICES != 0 {
        return Err("corrupt F64 slice_payloads: not divisible by 15".to_string());
    }
    let plane_len = slice_payloads.len() / N_SLICES;

    let mut pass_cursor = 0usize;
    let mut sel_cursor = 0usize;
    let mut pair_cursor = 0usize;

    let next_selector = |sel_idx: &mut usize| -> Result<u8, String> {
        let byte_idx = *sel_idx / 2;
        if byte_idx >= sparse_selectors.len() {
            return Err("corrupt sparse_selectors: truncated".to_string());
        }
        let val = if (*sel_idx & 1) == 0 {
            sparse_selectors[byte_idx] & 0xF
        } else {
            sparse_selectors[byte_idx] >> 4
        };
        *sel_idx += 1;
        Ok(val)
    };

    let read_pair_qs = |p_idx: &mut usize| -> Result<(i64, i64), String> {
        if *p_idx >= plane_len {
            return Err("corrupt F64 slice_payloads: truncated".to_string());
        }
        let mut nibs0 = [0u8; N_SLICES];
        let mut nibs1 = [0u8; N_SLICES];
        for plane_order in 0..N_SLICES {
            let r = (N_SLICES - 1) - plane_order;
            let byte = slice_payloads[plane_order * plane_len + *p_idx];
            nibs0[r] = byte & 0xF;
            nibs1[r] = byte >> 4;
        }
        *p_idx += 1;
        Ok((
            combine_nibbles_to_q_i64(&nibs0, N_SLICES),
            combine_nibbles_to_q_i64(&nibs1, N_SLICES),
        ))
    };

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (num_elems - base).min(16);
        let mut blk_raw = [0u64; 16];
        let np = pass_counts[blk] as usize;

        for _ in 0..np {
            let e_max = u16::from_le_bytes([
                e_max_stream[pass_cursor * 2],
                e_max_stream[pass_cursor * 2 + 1],
            ]);
            let m_byte = quad_modes[pass_cursor];
            pass_cursor += 1;

            for q_idx in 0..4 {
                let mode = (m_byte >> (2 * q_idx)) & 3;
                let mut quad_q = [0i64; 4];
                match mode {
                    0 => {}
                    1 => {
                        let sel = next_selector(&mut sel_cursor)?;
                        let l0 = (sel & 3) as usize;
                        let l1 = ((sel >> 2) & 3) as usize;
                        let (q0, q1) = read_pair_qs(&mut pair_cursor)?;
                        quad_q[l0] = q0;
                        quad_q[l1] = q1;
                    }
                    2 => {
                        let (q0, q1) = read_pair_qs(&mut pair_cursor)?;
                        let (q2, q3) = read_pair_qs(&mut pair_cursor)?;
                        quad_q = [q0, q1, q2, q3];
                    }
                    _ => return Err("invalid quad mode 3".to_string()),
                }

                for l in 0..4 {
                    let qv = quad_q[l];
                    if qv != 0 {
                        blk_raw[q_idx * 4 + l] |= clz_recover_raw_bits_f64(e_max, qv);
                    }
                }
            }
        }

        for j in 0..valid {
            let off = (base + j) * 8;
            out_bytes[off..off + 8].copy_from_slice(&blk_raw[j].to_le_bytes());
        }
    }

    let esc_rec_len = 4 + 8;
    if escape_stream.len() % esc_rec_len != 0 {
        return Err("corrupt F64 escape_stream length".to_string());
    }
    for rec in escape_stream.chunks_exact(esc_rec_len) {
        let rel_idx = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
        if rel_idx >= num_elems {
            return Err("escape index out of chunk bounds".to_string());
        }
        let off = rel_idx * 8;
        out_bytes[off..off + 8].copy_from_slice(&rec[4..12]);
    }

    Ok(())
}

/// Encode a chunk of floating-point elements (`F8E5M2`, `F8E4M3`, `BF16`, `F16`, `F32`, or `F64`)
/// into the 7 lossless `BAOST-4` substreams (`EncodedChunk`).
///
/// Mathematical exactness: Disjoint 4-octave passes decompose every normal value into exact integer
/// nibbles recovered via count-leading-zeros (`clz_recover_raw_bits`), while non-normal values store
/// verbatim in `substreams[5]`, guaranteeing `0.0`-ULP bitwise roundtrip identity.
///
/// Used by: `crate::packaging` (`.lsi4` v0.1 chunk writer), `crate::baost4`, and parity tests.
/// Calls: `encode_float_chunk_f64`, `FloatFormat::spec`, `read_width_u64_le`, `decompose_block_16`,
/// `encode_quad_3mode`, `split_q_to_nibbles`, `pack_pass_counts`.
pub fn encode_float_chunk(fmt: FloatFormat, raw_bytes: &[u8]) -> EncodedChunk {
    if fmt == FloatFormat::F64 {
        return encode_float_chunk_f64(raw_bytes);
    }
    let spec = fmt.spec();
    assert_eq!(raw_bytes.len() % spec.byte_width, 0);
    let num_elems = raw_bytes.len() / spec.byte_width;
    let num_blocks = num_elems.div_ceil(16);

    let mut pass_counts = Vec::with_capacity(num_blocks);
    let mut e_max_stream = Vec::with_capacity(num_blocks);
    let mut quad_modes = Vec::with_capacity(num_blocks);
    let mut sel_nibbles = Vec::new();
    let mut slice_planes: Vec<Vec<u8>> = (0..spec.n_slices).map(|_| Vec::new()).collect();
    let mut escape_stream = Vec::new();

    let mut pass_hist = [0u64; 17];
    let mut quad_mode_counts = [0u64; 3];
    let mut escape_count = 0u64;
    let mut block_escapes = Vec::with_capacity(16);

    for blk in 0..num_blocks {
        let base = blk * 16;
        let mut raw_blk = [0u32; 16];
        let valid = (num_elems - base).min(16);
        for j in 0..valid {
            raw_blk[j] = read_width_u64_le(raw_bytes, spec.byte_width, base + j) as u32;
        }

        block_escapes.clear();
        let passes = decompose_block_16(&spec, &raw_blk, &mut block_escapes);
        let np = passes.len();
        pass_counts.push(np as u8);
        if np < pass_hist.len() {
            pass_hist[np] += 1;
        }

        for &(j_in_blk, raw_val) in &block_escapes {
            let rel_idx = (base + j_in_blk) as u32;
            escape_stream.extend_from_slice(&rel_idx.to_le_bytes());
            match spec.byte_width {
                1 => escape_stream.push(raw_val as u8),
                2 => escape_stream.extend_from_slice(&(raw_val as u16).to_le_bytes()),
                4 => escape_stream.extend_from_slice(&raw_val.to_le_bytes()),
                _ => unreachable!(),
            }
            escape_count += 1;
        }

        for pass in &passes {
            e_max_stream.push(pass.e_max);
            let mut mode_byte = 0u8;
            for q_idx in 0..4 {
                let quad = [
                    pass.q[q_idx * 4],
                    pass.q[q_idx * 4 + 1],
                    pass.q[q_idx * 4 + 2],
                    pass.q[q_idx * 4 + 3],
                ];
                let enc = encode_quad_3mode(&quad);
                mode_byte |= (enc.mode & 3) << (2 * q_idx);
                quad_mode_counts[enc.mode as usize] += 1;

                if let Some(sel) = enc.selector {
                    sel_nibbles.push(sel);
                }

                let mut nibs_a = [0u8; 7];
                let mut nibs_b = [0u8; 7];
                for pair in 0..(enc.active_len / 2) {
                    split_q_to_nibbles(enc.active_vals[2 * pair], spec.n_slices, &mut nibs_a);
                    split_q_to_nibbles(enc.active_vals[2 * pair + 1], spec.n_slices, &mut nibs_b);
                    for r in 0..spec.n_slices {
                        slice_planes[r].push((nibs_a[r] & 0xF) | ((nibs_b[r] & 0xF) << 4));
                    }
                }
            }
            quad_modes.push(mode_byte);
        }
    }

    let mut sparse_selectors = Vec::with_capacity(sel_nibbles.len().div_ceil(2));
    for chunk in sel_nibbles.chunks(2) {
        let b0 = chunk[0] & 0xF;
        let b1 = if chunk.len() == 2 { chunk[1] & 0xF } else { 0 };
        sparse_selectors.push(b0 | (b1 << 4));
    }

    let total_slice_bytes: usize = slice_planes.iter().map(|v| v.len()).sum();
    let mut slice_payloads = Vec::with_capacity(total_slice_bytes);
    for r in (0..spec.n_slices).rev() {
        slice_payloads.extend_from_slice(&slice_planes[r]);
    }

    let total_passes = e_max_stream.len() as u64;
    EncodedChunk {
        substreams: [
            pack_pass_counts(&pass_counts),
            e_max_stream,
            quad_modes,
            sparse_selectors,
            slice_payloads,
            escape_stream,
            Vec::new(),
        ],
        num_blocks: num_blocks as u64,
        total_passes,
        pass_hist,
        quad_mode_counts,
        escape_count,
    }
}

/// Decode a 7-substream `BAOST-4` floating-point chunk back into exact little-endian raw bytes
/// (`encode_float_chunk` inverse).
///
/// Used by: `crate::packaging` (`.lsi4` v0.1 chunk reader), `crate::baost4`, and parity tests.
/// Calls: `decode_float_chunk_f64`, `unpack_pass_counts`, `combine_nibbles_to_q`,
/// `clz_recover_raw_bits`, `write_width_u64_le`.
pub fn decode_float_chunk(
    fmt: FloatFormat,
    num_elems: usize,
    substreams: &[Vec<u8>; 7],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    if fmt == FloatFormat::F64 {
        return decode_float_chunk_f64(num_elems, substreams, out_bytes);
    }
    let spec = fmt.spec();
    out_bytes.clear();
    out_bytes.resize(num_elems * spec.byte_width, 0u8);
    if num_elems == 0 {
        return Ok(());
    }

    let num_blocks = num_elems.div_ceil(16);
    let pass_counts = unpack_pass_counts(&substreams[0], num_blocks)?;
    let e_max_stream = &substreams[1];
    let quad_modes = &substreams[2];
    let sparse_selectors = &substreams[3];
    let slice_payloads = &substreams[4];
    let escape_stream = &substreams[5];

    let total_passes: usize = pass_counts.iter().map(|&c| c as usize).sum();
    if e_max_stream.len() != total_passes || quad_modes.len() != total_passes {
        return Err(format!(
            "pass stream length mismatch: total_passes={}, e_max={}, quad_modes={}",
            total_passes,
            e_max_stream.len(),
            quad_modes.len()
        ));
    }

    if slice_payloads.len() % spec.n_slices != 0 {
        return Err("corrupt slice_payloads: not divisible by n_slices".to_string());
    }
    let plane_len = slice_payloads.len() / spec.n_slices;

    let mut pass_cursor = 0usize;
    let mut sel_cursor = 0usize;
    let mut pair_cursor = 0usize;

    let next_selector = |sel_idx: &mut usize| -> Result<u8, String> {
        let byte_idx = *sel_idx / 2;
        if byte_idx >= sparse_selectors.len() {
            return Err("corrupt sparse_selectors: truncated".to_string());
        }
        let val = if (*sel_idx & 1) == 0 {
            sparse_selectors[byte_idx] & 0xF
        } else {
            sparse_selectors[byte_idx] >> 4
        };
        *sel_idx += 1;
        Ok(val)
    };

    let read_pair_qs = |p_idx: &mut usize| -> Result<(i32, i32), String> {
        if *p_idx >= plane_len {
            return Err("corrupt slice_payloads: truncated".to_string());
        }
        let mut nibs0 = [0u8; 7];
        let mut nibs1 = [0u8; 7];
        for plane_order in 0..spec.n_slices {
            let r = (spec.n_slices - 1) - plane_order;
            let byte = slice_payloads[plane_order * plane_len + *p_idx];
            nibs0[r] = byte & 0xF;
            nibs1[r] = byte >> 4;
        }
        *p_idx += 1;
        Ok((
            combine_nibbles_to_q(&nibs0, spec.n_slices),
            combine_nibbles_to_q(&nibs1, spec.n_slices),
        ))
    };

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (num_elems - base).min(16);
        let mut blk_raw = [0u32; 16];
        let np = pass_counts[blk] as usize;

        for _ in 0..np {
            let e_max = e_max_stream[pass_cursor];
            let m_byte = quad_modes[pass_cursor];
            pass_cursor += 1;

            for q_idx in 0..4 {
                let mode = (m_byte >> (2 * q_idx)) & 3;
                let mut quad_q = [0i32; 4];
                match mode {
                    0 => {}
                    1 => {
                        let sel = next_selector(&mut sel_cursor)?;
                        let l0 = (sel & 3) as usize;
                        let l1 = ((sel >> 2) & 3) as usize;
                        let (q0, q1) = read_pair_qs(&mut pair_cursor)?;
                        quad_q[l0] = q0;
                        quad_q[l1] = q1;
                    }
                    2 => {
                        let (q0, q1) = read_pair_qs(&mut pair_cursor)?;
                        let (q2, q3) = read_pair_qs(&mut pair_cursor)?;
                        quad_q = [q0, q1, q2, q3];
                    }
                    _ => return Err("invalid quad mode 3".to_string()),
                }

                for l in 0..4 {
                    let qv = quad_q[l];
                    if qv != 0 {
                        blk_raw[q_idx * 4 + l] |= clz_recover_raw_bits(&spec, e_max, qv);
                    }
                }
            }
        }

        for j in 0..valid {
            write_width_u64_le(out_bytes, spec.byte_width, base + j, blk_raw[j] as u64);
        }
    }

    let esc_rec_len = 4 + spec.byte_width;
    if escape_stream.len() % esc_rec_len != 0 {
        return Err("corrupt escape_stream length".to_string());
    }
    for rec in escape_stream.chunks_exact(esc_rec_len) {
        let rel_idx = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
        if rel_idx >= num_elems {
            return Err("escape index out of chunk bounds".to_string());
        }
        let raw_val = match spec.byte_width {
            1 => rec[4] as u64,
            2 => u16::from_le_bytes([rec[4], rec[5]]) as u64,
            4 => u32::from_le_bytes([rec[4], rec[5], rec[6], rec[7]]) as u64,
            _ => unreachable!(),
        };
        write_width_u64_le(out_bytes, spec.byte_width, rel_idx, raw_val);
    }

    Ok(())
}

/// Encode a packed 4-bit micro-scaled `NVFP4` (`2` `E2M1` nibbles per byte) chunk and optional
/// `UE4M3` block scales into a 7-substream `EncodedChunk` using exact `Dual-INT4` (`2*q = 2*hi + lo`) planes.
///
/// Mathematical exactness: Non-`-0.0` `E2M1` nibbles map bijectively to `2*E2M1 in {-12..=12}` and
/// split into two signed 4-bit integers (`split_nvfp4_dual_i4`), while `-0.0` (`0x8`) nibbles record
/// verbatim in `substreams[5]`.
///
/// Used by: `crate::packaging`, `crate::baost4`, and parity tests.
/// Calls: `e2m1_nibble_to_q`, `encode_quad_3mode`, `split_nvfp4_dual_i4`, `pack_pass_counts`.
pub fn encode_nvfp4_chunk(packed_u8: &[u8], optional_scales_e4m3: Option<&[u8]>) -> EncodedChunk {
    let num_nibbles = packed_u8.len() * 2;
    let num_blocks = num_nibbles.div_ceil(16);

    let mut pass_counts = Vec::with_capacity(num_blocks);
    let mut quad_modes = Vec::with_capacity(num_blocks);
    let mut sel_nibbles = Vec::new();
    let mut plane_hi = Vec::new();
    let mut plane_lo = Vec::new();
    let mut escape_stream = Vec::new();

    let mut pass_hist = [0u64; 17];
    let mut quad_mode_counts = [0u64; 3];
    let mut escape_count = 0u64;

    for blk in 0..num_blocks {
        let base_nib = blk * 16;
        let mut q_blk = [0i32; 16];
        let mut any_nz = false;

        let valid = (num_nibbles - base_nib).min(16);
        for j in 0..valid {
            let nib_idx = base_nib + j;
            let byte = packed_u8[nib_idx / 2];
            let nib = if (nib_idx & 1) == 0 { byte & 0xF } else { byte >> 4 };
            match e2m1_nibble_to_q(nib) {
                Some(qv) => {
                    q_blk[j] = qv;
                    if qv != 0 {
                        any_nz = true;
                    }
                }
                None => {
                    let idx_u32 = nib_idx as u32;
                    escape_stream.extend_from_slice(&idx_u32.to_le_bytes());
                    escape_stream.push(nib);
                    escape_count += 1;
                }
            }
        }

        if !any_nz {
            pass_counts.push(0);
            pass_hist[0] += 1;
        } else {
            pass_counts.push(1);
            pass_hist[1] += 1;
            let mut mode_byte = 0u8;
            for q_idx in 0..4 {
                let quad = [
                    q_blk[q_idx * 4],
                    q_blk[q_idx * 4 + 1],
                    q_blk[q_idx * 4 + 2],
                    q_blk[q_idx * 4 + 3],
                ];
                let enc = encode_quad_3mode(&quad);
                mode_byte |= (enc.mode & 3) << (2 * q_idx);
                quad_mode_counts[enc.mode as usize] += 1;
                if let Some(sel) = enc.selector {
                    sel_nibbles.push(sel);
                }
                for pair in 0..(enc.active_len / 2) {
                    let (hi0, lo0) = split_nvfp4_dual_i4(enc.active_vals[2 * pair]);
                    let (hi1, lo1) = split_nvfp4_dual_i4(enc.active_vals[2 * pair + 1]);
                    plane_hi.push(hi0 | (hi1 << 4));
                    plane_lo.push(lo0 | (lo1 << 4));
                }
            }
            quad_modes.push(mode_byte);
        }
    }

    let mut sparse_selectors = Vec::with_capacity(sel_nibbles.len().div_ceil(2));
    for chunk in sel_nibbles.chunks(2) {
        let b0 = chunk[0] & 0xF;
        let b1 = if chunk.len() == 2 { chunk[1] & 0xF } else { 0 };
        sparse_selectors.push(b0 | (b1 << 4));
    }

    let mut slice_payloads = Vec::with_capacity(plane_hi.len() + plane_lo.len());
    slice_payloads.extend_from_slice(&plane_hi);
    slice_payloads.extend_from_slice(&plane_lo);

    let scales_vec = optional_scales_e4m3.map(|s| s.to_vec()).unwrap_or_default();
    let total_passes = quad_modes.len() as u64;

    EncodedChunk {
        substreams: [
            pack_pass_counts(&pass_counts),
            Vec::new(),
            quad_modes,
            sparse_selectors,
            slice_payloads,
            escape_stream,
            scales_vec,
        ],
        num_blocks: num_blocks as u64,
        total_passes,
        pass_hist,
        quad_mode_counts,
        escape_count,
    }
}

/// Decode a 7-substream `NVFP4` chunk written by `encode_nvfp4_chunk` back into exact packed `E2M1`
/// bytes and optional `UE4M3` block scales.
///
/// Used by: `crate::packaging`, `crate::baost4`, and parity tests.
/// Calls: `unpack_pass_counts`, `combine_nvfp4_dual_i4`, `q_to_e2m1_nibble`.
pub fn decode_nvfp4_chunk(
    num_u8_bytes: usize,
    substreams: &[Vec<u8>; 7],
    out_packed_u8: &mut Vec<u8>,
    out_scales_e4m3: Option<&mut Vec<u8>>,
) -> Result<(), String> {
    out_packed_u8.clear();
    out_packed_u8.resize(num_u8_bytes, 0u8);
    if let Some(sc_out) = out_scales_e4m3 {
        sc_out.clear();
        sc_out.extend_from_slice(&substreams[6]);
    }
    if num_u8_bytes == 0 {
        return Ok(());
    }

    let num_nibbles = num_u8_bytes * 2;
    let num_blocks = num_nibbles.div_ceil(16);
    let pass_counts = unpack_pass_counts(&substreams[0], num_blocks)?;
    let quad_modes = &substreams[2];
    let sparse_selectors = &substreams[3];
    let slice_payloads = &substreams[4];
    let escape_stream = &substreams[5];

    if slice_payloads.len() % 2 != 0 {
        return Err("corrupt NVFP4 slice_payloads".to_string());
    }
    let plane_len = slice_payloads.len() / 2;
    let mut pass_cursor = 0usize;
    let mut sel_cursor = 0usize;
    let mut pair_cursor = 0usize;

    for blk in 0..num_blocks {
        let base_nib = blk * 16;
        let valid = (num_nibbles - base_nib).min(16);
        let mut nibs = [0u8; 16];

        if pass_counts[blk] != 0 {
            if pass_cursor >= quad_modes.len() {
                return Err("corrupt NVFP4 quad_modes".to_string());
            }
            let m_byte = quad_modes[pass_cursor];
            pass_cursor += 1;

            for q_idx in 0..4 {
                let mode = (m_byte >> (2 * q_idx)) & 3;
                let mut quad_q = [0i32; 4];
                let read_pair = |p_idx: &mut usize| -> Result<(i32, i32), String> {
                    if *p_idx >= plane_len {
                        return Err("truncated NVFP4 slice_payloads".to_string());
                    }
                    let b_hi = slice_payloads[*p_idx];
                    let b_lo = slice_payloads[plane_len + *p_idx];
                    *p_idx += 1;
                    Ok((
                        combine_nvfp4_dual_i4(b_hi & 0xF, b_lo & 0xF),
                        combine_nvfp4_dual_i4(b_hi >> 4, b_lo >> 4),
                    ))
                };

                match mode {
                    0 => {}
                    1 => {
                        let byte_idx = sel_cursor / 2;
                        if byte_idx >= sparse_selectors.len() {
                            return Err("truncated NVFP4 sparse_selectors".to_string());
                        }
                        let sel = if (sel_cursor & 1) == 0 {
                            sparse_selectors[byte_idx] & 0xF
                        } else {
                            sparse_selectors[byte_idx] >> 4
                        };
                        sel_cursor += 1;
                        let l0 = (sel & 3) as usize;
                        let l1 = ((sel >> 2) & 3) as usize;
                        let (q0, q1) = read_pair(&mut pair_cursor)?;
                        quad_q[l0] = q0;
                        quad_q[l1] = q1;
                    }
                    2 => {
                        let (q0, q1) = read_pair(&mut pair_cursor)?;
                        let (q2, q3) = read_pair(&mut pair_cursor)?;
                        quad_q = [q0, q1, q2, q3];
                    }
                    _ => return Err("invalid NVFP4 quad mode 3".to_string()),
                }

                for l in 0..4 {
                    nibs[q_idx * 4 + l] = q_to_e2m1_nibble(quad_q[l])?;
                }
            }
        }

        for j in 0..valid {
            let nib_idx = base_nib + j;
            if (nib_idx & 1) == 0 {
                out_packed_u8[nib_idx / 2] |= nibs[j] & 0xF;
            } else {
                out_packed_u8[nib_idx / 2] |= (nibs[j] & 0xF) << 4;
            }
        }
    }

    if escape_stream.len() % 5 != 0 {
        return Err("corrupt NVFP4 escape_stream".to_string());
    }
    for rec in escape_stream.chunks_exact(5) {
        let nib_idx = u32::from_le_bytes([rec[0], rec[1], rec[2], rec[3]]) as usize;
        if nib_idx >= num_nibbles {
            return Err("NVFP4 escape nibble out of bounds".to_string());
        }
        let raw_nib = rec[4] & 0xF;
        if (nib_idx & 1) == 0 {
            out_packed_u8[nib_idx / 2] = (out_packed_u8[nib_idx / 2] & 0xF0) | raw_nib;
        } else {
            out_packed_u8[nib_idx / 2] = (out_packed_u8[nib_idx / 2] & 0x0F) | (raw_nib << 4);
        }
    }

    Ok(())
}

// ============================================================================
// Stage 2: Shared 16-Element Block Helpers & Version 0.2 `CODEC_CASCADE_V2`
// ============================================================================

/// Zero-allocation compact single-pass (`K_b = 1`) `BAOST-4` packer for 16-element float blocks whose
/// nonzero normal exponents span at most 4 octaves (`max_exp - min_exp <= 3`).
///
/// `submode_overhead` accounts for any leading per-block sub-mode tag (`1` byte in `CODEC_CASCADE_V2`, `0` in `CODEC_BITLOCK_V3`)
/// when enforcing strict byte shrinkage `submode_overhead + total_len < valid * byte_width`.
///
/// Used by: `encode_cascade_float_chunk` (`submode_overhead = 1`) and `encode_v3_float_block16_filtered` (`submode_overhead = 0`).
/// Calls: `FloatFormat::spec`, `classify_raw_bits`.
fn try_pack_octave_2of4_clz_block_into(
    fmt: FloatFormat,
    raw_u64: &[u64; 16],
    valid: usize,
    submode_overhead: usize,
    out: &mut [u8; 128],
) -> Option<usize> {
    let spec = fmt.spec();
    let e_bytes = if fmt == FloatFormat::F64 { 2usize } else { 1usize };
    let plane_bytes = valid.div_ceil(2);
    let total_len = e_bytes + spec.n_slices * plane_bytes;
    if submode_overhead + total_len >= valid * spec.byte_width {
        return None;
    }

    let mut min_exp = u32::MAX;
    let mut max_exp = 0u32;
    let mut any_nz = false;
    let mut exps = [0u32; 16];
    let mut mants = [0i64; 16];
    let f64_m_mask = (1u64 << 52) - 1;

    for j in 0..valid {
        let raw = raw_u64[j];
        if raw == 0 {
            continue;
        }
        let (exp, smant) = if fmt == FloatFormat::F64 {
            let sign = (raw >> 63) & 1;
            let exp = ((raw >> 52) & 0x7FF) as u32;
            let mant = raw & f64_m_mask;
            if exp == 0 || exp > 2046 {
                return None;
            }
            let mag = ((1u64 << 52) | mant) as i64;
            (exp, if sign != 0 { -mag } else { mag })
        } else {
            match classify_raw_bits(&spec, raw as u32) {
                WeightClass::PlusZero => continue,
                WeightClass::Escape(_) => return None,
                WeightClass::Normal {
                    exp, signed_mant, ..
                } => (exp as u32, signed_mant as i64),
            }
        };
        min_exp = min_exp.min(exp);
        max_exp = max_exp.max(exp);
        exps[j] = exp;
        mants[j] = smant;
        any_nz = true;
    }
    if !any_nz || (max_exp - min_exp) > 3 {
        return None;
    }

    let mut qs = [0i64; 16];
    for j in 0..valid {
        if raw_u64[j] != 0 {
            let k = 3 - (max_exp - exps[j]);
            qs[j] = mants[j] << k;
        }
    }

    if fmt == FloatFormat::F64 {
        let eb = (max_exp as u16).to_le_bytes();
        out[0] = eb[0];
        out[1] = eb[1];
    } else {
        out[0] = max_exp as u8;
    }
    let mut cursor = e_bytes;
    for r in (0..spec.n_slices).rev() {
        let shift = 4 * r;
        for p in 0..plane_bytes {
            let n0 = ((qs[2 * p] >> shift) & 0xF) as u8;
            let n1 = if 2 * p + 1 < valid {
                ((qs[2 * p + 1] >> shift) & 0xF) as u8
            } else {
                0
            };
            out[cursor] = n0 | (n1 << 4);
            cursor += 1;
        }
    }
    Some(cursor)
}

/// Unpack a compact single-pass (`K_b = 1`) `BAOST-4` float block starting at `*pos` in `blk_payload`,
/// advancing `*pos` and recovering exact IEEE bit patterns via count-leading-zeros (`clz`).
///
/// Used by: `decode_cascade_float_payload` and `decode_block16_into`.
/// Calls: `FloatFormat::spec`, `sign_extend_i4`, `clz_recover_raw_bits_f64`, `clz_recover_raw_bits`.
fn unpack_octave_2of4_clz_block(
    fmt: FloatFormat,
    valid: usize,
    blk_payload: &[u8],
    pos: &mut usize,
    out_raw: &mut [u64; 16],
) -> Result<(), String> {
    let spec = fmt.spec();
    let e_bytes = if fmt == FloatFormat::F64 { 2usize } else { 1usize };
    let plane_bytes = valid.div_ceil(2);
    let need = e_bytes + spec.n_slices * plane_bytes;
    if *pos + need > blk_payload.len() {
        return Err("truncated TCAS Kb=1 BAOST-4 block".to_string());
    }
    let e_max = if fmt == FloatFormat::F64 {
        u16::from_le_bytes([blk_payload[*pos], blk_payload[*pos + 1]])
    } else {
        blk_payload[*pos] as u16
    };
    *pos += e_bytes;
    let planes = &blk_payload[*pos..*pos + spec.n_slices * plane_bytes];
    *pos += spec.n_slices * plane_bytes;

    for j in 0..valid {
        let b0 = planes[j / 2];
        let nib0 = if (j & 1) == 0 { b0 & 0xF } else { b0 >> 4 };
        let mut q = sign_extend_i4(nib0) as i64;
        for plane_idx in 1..spec.n_slices {
            let b = planes[plane_idx * plane_bytes + (j / 2)];
            let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
            q = (q << 4) | (nib as i64);
        }
        if q == 0 {
            out_raw[j] = 0;
        } else if fmt == FloatFormat::F64 {
            let abs_q = q.unsigned_abs();
            let msb = 63 - abs_q.leading_zeros();
            if msb < 52 || (msb - 52) > 3 {
                return Err("corrupt F64 Kb=1 Q value".to_string());
            }
            let k = msb - 52;
            if (e_max as u32) < (3 - k)
                || (e_max as u32 - (3 - k)) == 0
                || (e_max as u32 - (3 - k)) > 2046
            {
                return Err("corrupt F64 Kb=1 exponent".to_string());
            }
            out_raw[j] = clz_recover_raw_bits_f64(e_max, q);
        } else {
            let qi = q as i32;
            let abs_q = qi.unsigned_abs();
            let msb = 31 - abs_q.leading_zeros();
            if msb < spec.p_bits || (msb - spec.p_bits) > 3 {
                return Err("corrupt Kb=1 Q value".to_string());
            }
            let k = msb - spec.p_bits;
            let e = (e_max as u32).checked_sub(3 - k).unwrap_or(0);
            if e == 0 || e > spec.max_normal_exp {
                return Err("corrupt Kb=1 exponent".to_string());
            }
            out_raw[j] = clz_recover_raw_bits(&spec, e_max as u8, qi) as u64;
        }
    }
    Ok(())
}

/// Zero-allocation compact 2-octave (`5` bits/elem, sub-mode `3`) or 3-octave (`6` bits/elem, sub-mode `4`)
/// non-negative `F8E4M3` / `F8E5M2` packer for legacy v0.2 `CODEC_CASCADE_V2` chunks.
///
/// Used by: `encode_cascade_float_chunk`.
/// Calls: `FloatFormat::spec`, `classify_raw_bits`.
fn try_pack_fp8_sign_compact_block_into(
    fmt: FloatFormat,
    raw_u64: &[u64; 16],
    valid: usize,
    out: &mut [u8; 16],
) -> Option<(u8, usize)> {
    let spec = fmt.spec();
    let mut min_exp = u32::MAX;
    let mut max_exp = 0u32;
    let mut any_nz = false;
    let mut exps = [0u32; 16];
    let mut mants = [0u32; 16];

    for j in 0..valid {
        let raw = raw_u64[j];
        if raw == 0 {
            continue;
        }
        match classify_raw_bits(&spec, raw as u32) {
            WeightClass::PlusZero => continue,
            WeightClass::Escape(_) => return None,
            WeightClass::Normal {
                sign,
                exp,
                signed_mant,
            } => {
                if sign != 0 {
                    return None;
                }
                let e = exp as u32;
                min_exp = min_exp.min(e);
                max_exp = max_exp.max(e);
                exps[j] = e;
                mants[j] = signed_mant as u32;
                any_nz = true;
            }
        }
    }
    if !any_nz {
        return None;
    }
    let span = max_exp - min_exp;
    let (sub, k_cap, bits) = if span <= 1 {
        (3u8, 1u32, 5usize)
    } else if span <= 2 {
        (4u8, 2u32, 6usize)
    } else {
        return None;
    };
    let packed_bytes = (valid * bits).div_ceil(8);
    if 1 + 1 + packed_bytes >= valid {
        return None;
    }

    out.fill(0);
    out[0] = max_exp as u8;
    for j in 0..valid {
        if raw_u64[j] == 0 {
            continue;
        }
        let q = mants[j] << (k_cap - (max_exp - exps[j]));
        let bit_pos = j * bits;
        let byte_idx = 1 + (bit_pos >> 3);
        let bit_off = bit_pos & 7;
        let v16 = (q as u16) << bit_off;
        out[byte_idx] |= (v16 & 0xFF) as u8;
        if bit_off + bits > 8 {
            out[byte_idx + 1] |= (v16 >> 8) as u8;
        }
    }
    Some((sub, 1 + packed_bytes))
}

/// Unpack a compact 5-bit (`sub = 3`) or 6-bit (`sub = 4`) non-negative `F8E4M3` / `F8E5M2` block
/// starting at `*pos` in `blk_payload`.
///
/// Used by: `decode_cascade_float_payload` and `decode_block16_into` (`ENC_FP8_POS_COMPACT_5B`/`6B` reader).
/// Calls: `FloatFormat::spec`.
fn unpack_fp8_sign_compact_block(
    fmt: FloatFormat,
    sub: u8,
    valid: usize,
    blk_payload: &[u8],
    pos: &mut usize,
    out_raw: &mut [u64; 16],
) -> Result<(), String> {
    let (bits, k_cap) = match sub {
        3 => (5usize, 1u32),
        4 => (6usize, 2u32),
        _ => return Err(format!("invalid F8 compact sub-mode {}", sub)),
    };
    let packed_bytes = (valid * bits).div_ceil(8);
    let need = 1 + packed_bytes;
    if *pos + need > blk_payload.len() {
        return Err("truncated TCAS F8 compact block".to_string());
    }
    let e_max = blk_payload[*pos] as u32;
    let packed = &blk_payload[*pos + 1..*pos + need];
    *pos += need;

    let spec = fmt.spec();
    let mask = (1u32 << bits) - 1;
    for j in 0..valid {
        let bit_pos = j * bits;
        let byte_idx = bit_pos >> 3;
        let bit_off = bit_pos & 7;
        let mut w16 = packed[byte_idx] as u32;
        if bit_off + bits > 8 && byte_idx + 1 < packed.len() {
            w16 |= (packed[byte_idx + 1] as u32) << 8;
        }
        let q = (w16 >> bit_off) & mask;
        if q == 0 {
            out_raw[j] = 0;
        } else {
            let msb = 31 - q.leading_zeros();
            if msb < spec.p_bits || (msb - spec.p_bits) > k_cap {
                return Err("corrupt TCAS F8 compact Q".to_string());
            }
            let k = msb - spec.p_bits;
            let delta = k_cap - k;
            let e = e_max.checked_sub(delta).unwrap_or(0);
            if e == 0 || e > spec.max_normal_exp {
                return Err("corrupt TCAS F8 compact exp".to_string());
            }
            let m = (q >> k) - (1u32 << spec.p_bits);
            if fmt == FloatFormat::F8E4M3 && e == 15 && m == 7 {
                return Err("corrupt TCAS F8E4M3 NaN".to_string());
            }
            out_raw[j] = ((e << spec.p_bits) | m) as u64;
        }
    }
    Ok(())
}

/// Test whether `valid` elements of `src_fmt` narrow losslessly (`0.0`-ULP exact `f64` bit identity)
/// into `dst_fmt`, writing the little-endian `dst_fmt` bytes into `out[..valid * dst_w]`.
///
/// Used by: `encode_cascade_float_chunk` and `encode_v3_float_block16_filtered`.
/// Calls: `FloatFormat::raw_bits_u64_to_f64`, `f64_to_raw_u64_exact`, `write_width_u64_le`.
fn try_cast_block_lossless_into(
    src_fmt: FloatFormat,
    dst_fmt: FloatFormat,
    raw_u64: &[u64; 16],
    valid: usize,
    out: &mut [u8; 64],
) -> Option<usize> {
    let dst_w = dst_fmt.spec().byte_width;
    let total = valid * dst_w;
    for j in 0..valid {
        let src_raw = raw_u64[j];
        let dst_raw = if src_raw == 0 {
            0
        } else {
            let val = src_fmt.raw_bits_u64_to_f64(src_raw);
            let dr = f64_to_raw_u64_exact(dst_fmt, val)?;
            if dst_fmt.raw_bits_u64_to_f64(dr).to_bits() != val.to_bits() {
                return None;
            }
            dr
        };
        write_width_u64_le(&mut out[..total], dst_w, j, dst_raw);
    }
    Some(total)
}

/// Encode up to 16 dyadically scaled 4-bit integers `qs[0..valid]` with shared exponent `shift`
/// into a 2-of-4 structured sparse block (`[shift: i16, qmask: u8, sels..., nib_bytes...]`),
/// returning `None` if any 4-element quad has more than 2 nonzero entries.
///
/// Used by: `encode_cascade_float_chunk`, `encode_v3_float_block16_filtered`, and `encode_v3_int_block16`.
/// Calls: `select_exact_2of4_pair_quad`.
fn encode_sparse2of4_block16(shift: i16, qs: &[i16; 16], valid: usize) -> Option<Vec<u8>> {
    let mut qmask = 0u8;
    let mut sels = Vec::with_capacity(4);
    let mut nib_bytes = Vec::with_capacity(4);
    for q_idx in 0..4 {
        let qb = q_idx * 4;
        if qb >= valid {
            continue;
        }
        let active = [
            qb < valid && qs[qb] != 0,
            qb + 1 < valid && qs[qb + 1] != 0,
            qb + 2 < valid && qs[qb + 2] != 0,
            qb + 3 < valid && qs[qb + 3] != 0,
        ];
        if !active.iter().any(|&a| a) {
            continue;
        }
        let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
        qmask |= 1u8 << q_idx;
        sels.push(sel);
        nib_bytes.push(((qs[qb + l0] & 0xF) as u8) | (((qs[qb + l1] & 0xF) as u8) << 4));
    }
    let sel_bytes_len = sels.len().div_ceil(2);
    let mut out = Vec::with_capacity(3 + sel_bytes_len + nib_bytes.len());
    out.extend_from_slice(&shift.to_le_bytes());
    out.push(qmask);
    for ch in sels.chunks(2) {
        let s0 = ch[0] & 0xF;
        let s1 = if ch.len() == 2 { ch[1] & 0xF } else { 0 };
        out.push(s0 | (s1 << 4));
    }
    out.extend_from_slice(&nib_bytes);
    Some(out)
}

/// Decode a 16-element 2-of-4 sparse dyadic float block written by `encode_sparse2of4_block16`,
/// starting at `*pos` in `payload` and advancing `*pos`.
///
/// Used by: `decode_cascade_float_payload` and `decode_block16_into`.
/// Calls: `sign_extend_i4`, `scaled_int_to_raw_bits`.
fn decode_sparse2of4_float_block(
    fmt: FloatFormat,
    valid: usize,
    payload: &[u8],
    pos: &mut usize,
    out_raw: &mut [u64; 16],
) -> Result<(), String> {
    if *pos + 3 > payload.len() {
        return Err("corrupt TCAS Sparse2of4 block header".to_string());
    }
    let shift = i16::from_le_bytes([payload[*pos], payload[*pos + 1]]) as i32;
    let qmask = payload[*pos + 2] & 0xF;
    *pos += 3;
    let n_active = qmask.count_ones() as usize;
    let sel_bytes = n_active.div_ceil(2);
    if *pos + sel_bytes + n_active > payload.len() {
        return Err("corrupt TCAS Sparse2of4 block body".to_string());
    }
    let sel_slice = &payload[*pos..*pos + sel_bytes];
    let val_slice = &payload[*pos + sel_bytes..*pos + sel_bytes + n_active];
    *pos += sel_bytes + n_active;

    let mut active_idx = 0usize;
    for q_idx in 0..4 {
        if ((qmask >> q_idx) & 1) == 0 {
            continue;
        }
        let sel = if (active_idx & 1) == 0 {
            sel_slice[active_idx / 2] & 0xF
        } else {
            sel_slice[active_idx / 2] >> 4
        };
        let l0 = (sel & 3) as usize;
        let l1 = ((sel >> 2) & 3) as usize;
        let vb = val_slice[active_idx];
        active_idx += 1;
        let q0 = sign_extend_i4(vb & 0xF) as i64;
        let q1 = sign_extend_i4(vb >> 4) as i64;
        let base = q_idx * 4;
        if base + l0 < valid && q0 != 0 {
            out_raw[base + l0] = scaled_int_to_raw_bits(fmt, q0, shift)
                .ok_or_else(|| "invalid scaled i4 in TCAS Sparse2of4".to_string())?;
        }
        if base + l1 < valid && q1 != 0 {
            out_raw[base + l1] = scaled_int_to_raw_bits(fmt, q1, shift)
                .ok_or_else(|| "invalid scaled i4 in TCAS Sparse2of4".to_string())?;
        }
    }
    Ok(())
}

/// Decode a 16-element 2-of-4 sparse integer block (`shift == 0`) written by `encode_sparse2of4_block16`.
///
/// Used by: `decode_block16_into`.
/// Calls: `sign_extend_i4`.
fn decode_sparse2of4_int16(
    valid: usize,
    body: &[u8],
    out_raw: &mut [u64; 16],
) -> Result<(), String> {
    if body.len() < 3 {
        return Err("truncated V3 sparse2of4 int block16".to_string());
    }
    let qmask = body[2] & 0xF;
    let n_active = qmask.count_ones() as usize;
    let sel_bytes = n_active.div_ceil(2);
    if body.len() < 3 + sel_bytes + n_active {
        return Err("corrupt V3 sparse2of4 int block16 len".to_string());
    }
    let sel_slice = &body[3..3 + sel_bytes];
    let val_slice = &body[3 + sel_bytes..];
    let mut a_idx = 0usize;
    for q_idx in 0..4 {
        if ((qmask >> q_idx) & 1) == 0 {
            continue;
        }
        let sel = if (a_idx & 1) == 0 {
            sel_slice[a_idx / 2] & 0xF
        } else {
            sel_slice[a_idx / 2] >> 4
        };
        let l0 = (sel & 3) as usize;
        let l1 = ((sel >> 2) & 3) as usize;
        let vb = val_slice[a_idx];
        a_idx += 1;
        let q0 = sign_extend_i4(vb & 0xF) as i64;
        let q1 = sign_extend_i4(vb >> 4) as i64;
        if q_idx * 4 + l0 < valid {
            out_raw[q_idx * 4 + l0] = q0 as u64;
        }
        if q_idx * 4 + l1 < valid {
            out_raw[q_idx * 4 + l1] = q1 as u64;
        }
    }
    Ok(())
}

/// Encode up to 16 raw 4-bit nibbles (`NVFP4`, `NF4`, `I4`, or `U4`) into a 2-of-4 structured sparse
/// block (`[qmask: u8, sels..., val_bytes...]`) when every 4-nibble quad has at most 2 nonzero nibbles.
///
/// Used by: `encode_cascade_nvfp4_chunk` and `encode_v3_block16_path`.
/// Calls: `select_exact_2of4_pair_quad`.
fn encode_4bit_sparse_block16(nibs: &[u8; 16], valid: usize) -> Option<Vec<u8>> {
    let mut qmask = 0u8;
    let mut sels = Vec::with_capacity(4);
    let mut val_bytes = Vec::with_capacity(4);
    for q_idx in 0..4 {
        let qb = q_idx * 4;
        let active = [
            qb < valid && (nibs[qb] & 0xF) != 0,
            qb + 1 < valid && (nibs[qb + 1] & 0xF) != 0,
            qb + 2 < valid && (nibs[qb + 2] & 0xF) != 0,
            qb + 3 < valid && (nibs[qb + 3] & 0xF) != 0,
        ];
        if !active.iter().any(|&a| a) {
            continue;
        }
        let (sel, l0, l1) = select_exact_2of4_pair_quad(active)?;
        qmask |= 1u8 << q_idx;
        sels.push(sel);
        val_bytes.push((nibs[qb + l0] & 0xF) | ((nibs[qb + l1] & 0xF) << 4));
    }
    let mut out = Vec::with_capacity(1 + sels.len().div_ceil(2) + val_bytes.len());
    out.push(qmask);
    for ch in sels.chunks(2) {
        out.push((ch[0] & 0xF) | ((ch.get(1).copied().unwrap_or(0) & 0xF) << 4));
    }
    out.extend_from_slice(&val_bytes);
    Some(out)
}

/// Decode a 16-nibble 2-of-4 sparse 4-bit block written by `encode_4bit_sparse_block16`.
///
/// Used by: `decode_block16_into`.
/// Calls: None.
fn decode_4bit_sparse_block16(valid: usize, body: &[u8]) -> Result<[u8; 16], String> {
    if body.is_empty() {
        return Err("empty 4bit sparse block16".to_string());
    }
    let qmask = body[0] & 0xF;
    let n_active = qmask.count_ones() as usize;
    let sel_bytes = n_active.div_ceil(2);
    if body.len() < 1 + sel_bytes + n_active {
        return Err("corrupt 4bit sparse block16 length".to_string());
    }
    let sel_slice = &body[1..1 + sel_bytes];
    let val_slice = &body[1 + sel_bytes..];
    let mut nibs = [0u8; 16];
    let mut a_idx = 0usize;
    for q_idx in 0..4 {
        if ((qmask >> q_idx) & 1) == 0 {
            continue;
        }
        let sel = if (a_idx & 1) == 0 {
            sel_slice[a_idx / 2] & 0xF
        } else {
            sel_slice[a_idx / 2] >> 4
        };
        let l0 = (sel & 3) as usize;
        let l1 = ((sel >> 2) & 3) as usize;
        let vb = val_slice[a_idx];
        a_idx += 1;
        if q_idx * 4 + l0 < valid {
            nibs[q_idx * 4 + l0] = vb & 0xF;
        }
        if q_idx * 4 + l1 < valid {
            nibs[q_idx * 4 + l1] = vb >> 4;
        }
    }
    Ok(nibs)
}

/// Encode a chunk of floating-point elements or packed `NVFP4` bytes with the 7-tier bottom-up
/// ascending throughput cascade (`CODEC_CASCADE_V2`).
///
/// Mathematical exactness: Every tier (`Zero`, `Sparse2of4Int4`, `DenseInt4`, `Int8OrFp8`,
/// `CascadeBf16`, `CascadeFp32`, `CascadeFp64`, `Passthrough`) is checked for `0.0`-ULP bitwise
/// reconstruction (after optional `-0.0 -> +0.0` canonicalization when `!bitwise_strict`).
///
/// Used by: `crate::codec::exact_funnel_planes::pack_exact_funnel_matrix`, `encode_v3_block16_path`,
/// `crate::packaging`, `crate::baost4`, and parity tests.
/// Calls: `encode_cascade_nvfp4_chunk`, `encode_cascade_float_chunk`.
pub fn encode_cascade_chunk(
    fmt: impl Into<CascadeInputFormat>,
    raw_bytes: &[u8],
    optional_scales_e4m3: Option<&[u8]>,
    bitwise_strict: bool,
) -> CascadeEncodedChunk {
    let fmt = fmt.into();
    match fmt {
        CascadeInputFormat::Nvfp4 => {
            encode_cascade_nvfp4_chunk(raw_bytes, optional_scales_e4m3, bitwise_strict)
        }
        CascadeInputFormat::Float(ff) => encode_cascade_float_chunk(ff, raw_bytes, bitwise_strict),
    }
}

/// Internal `CODEC_CASCADE_V2` encoder for packed 4-bit `NVFP4` (`E2M1`) chunks.
///
/// Used by: `encode_cascade_chunk`.
/// Calls: `encode_4bit_sparse_block16`, `pack_cascade_payload_with_tags`, `QuantTierStats::record_block`.
fn encode_cascade_nvfp4_chunk(
    packed_u8: &[u8],
    optional_scales_e4m3: Option<&[u8]>,
    bitwise_strict: bool,
) -> CascadeEncodedChunk {
    let num_u8 = packed_u8.len();
    let num_blocks = num_u8.div_ceil(8);
    let mut stats = QuantTierStats::new(QuantTier::Zero);
    stats.native_bytes = num_u8 as u64;

    let mut block_tiers = Vec::with_capacity(num_blocks);
    let mut block_bodies: Vec<u8> = Vec::with_capacity(num_u8);
    let scales_payload = optional_scales_e4m3.map(|s| s.to_vec()).unwrap_or_default();

    for blk in 0..num_blocks {
        let base_u8 = blk * 8;
        let valid_u8 = (num_u8 - base_u8).min(8);
        let valid_nibs = valid_u8 * 2;
        let mut nibs = [0u8; 16];
        for b in 0..valid_u8 {
            let byte = packed_u8[base_u8 + b];
            let mut n0 = byte & 0xF;
            let mut n1 = byte >> 4;
            if !bitwise_strict {
                if n0 == 0x8 {
                    n0 = 0;
                }
                if n1 == 0x8 {
                    n1 = 0;
                }
            }
            nibs[2 * b] = n0;
            nibs[2 * b + 1] = n1;
        }

        if nibs[..valid_nibs].iter().all(|&n| n == 0) {
            block_tiers.push(QuantTier::Zero);
            stats.record_block(QuantTier::Zero, valid_nibs as u64, 0);
            continue;
        }

        if let Some(sp) = encode_4bit_sparse_block16(&nibs, valid_nibs) {
            if sp.len() < valid_u8 {
                let sp_len = sp.len() as u64;
                block_tiers.push(QuantTier::Sparse2of4Int4);
                block_bodies.extend_from_slice(&sp);
                stats.record_block(QuantTier::Sparse2of4Int4, valid_nibs as u64, sp_len);
                continue;
            }
        }

        block_tiers.push(QuantTier::DenseInt4);
        for b in 0..valid_u8 {
            block_bodies.push((nibs[2 * b] & 0xF) | ((nibs[2 * b + 1] & 0xF) << 4));
        }
        stats.record_block(QuantTier::DenseInt4, valid_nibs as u64, valid_u8 as u64);
    }

    let flags_base = 10u8 | (if bitwise_strict { 0x20 } else { 0 });
    let (payload, is_uniform) =
        pack_cascade_payload_with_tags(flags_base, &block_tiers, &block_bodies);

    stats.stored_bytes = payload.len() as u64;
    let passthrough_preferred = payload.len() >= num_u8;
    CascadeEncodedChunk {
        fmt: CascadeInputFormat::Nvfp4,
        num_elems: num_u8,
        bitwise_strict,
        uniform_base_tier: stats.compute_effective_uniform_tier(),
        is_uniform,
        payload,
        scales_payload,
        tier_stats: stats,
        passthrough_preferred,
    }
}

/// Internal `CODEC_CASCADE_V2` encoder for floating-point (`F8E5M2`, `F8E4M3`, `BF16`, `F16`, `F32`, `F64`) chunks.
///
/// Used by: `encode_cascade_chunk`.
/// Calls: `read_width_u64_le`, `neg_zero_float_mask`, `try_fit_exact_scaled_int16`,
/// `encode_sparse2of4_block16`, `try_pack_fp8_sign_compact_block_into`, `try_cast_block_lossless_into`,
/// `try_pack_octave_2of4_clz_block_into`, `pack_cascade_payload_with_tags`.
fn encode_cascade_float_chunk(
    fmt: FloatFormat,
    raw_bytes: &[u8],
    bitwise_strict: bool,
) -> CascadeEncodedChunk {
    let spec = fmt.spec();
    let w = spec.byte_width;
    assert_eq!(raw_bytes.len() % w, 0);
    let num_elems = raw_bytes.len() / w;
    let num_blocks = num_elems.div_ceil(16);
    let neg_zero_pat = neg_zero_float_mask(fmt);

    let mut stats = QuantTierStats::new(QuantTier::Zero);
    stats.native_bytes = raw_bytes.len() as u64;

    let mut block_tiers = Vec::with_capacity(num_blocks);
    let mut block_bodies = Vec::with_capacity(raw_bytes.len() / 2);
    let mut scratch_raw = Vec::with_capacity(16 * w);

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (num_elems - base).min(16);
        let native_blk_bytes = valid * w;
        let mut raw_u64 = [0u64; 16];
        scratch_raw.clear();
        for j in 0..valid {
            let mut r = read_width_u64_le(raw_bytes, w, base + j);
            if !bitwise_strict && r == neg_zero_pat {
                r = 0;
            }
            raw_u64[j] = r;
            match w {
                1 => scratch_raw.push(r as u8),
                2 => scratch_raw.extend_from_slice(&(r as u16).to_le_bytes()),
                4 => scratch_raw.extend_from_slice(&(r as u32).to_le_bytes()),
                8 => scratch_raw.extend_from_slice(&r.to_le_bytes()),
                _ => unreachable!(),
            }
        }

        if raw_u64[..valid].iter().all(|&r| r == 0) {
            block_tiers.push(QuantTier::Zero);
            stats.record_block(QuantTier::Zero, valid as u64, 0);
            continue;
        }

        if let Some((shift, qs)) = try_fit_exact_scaled_int16(fmt, &raw_u64, valid, -8, 7) {
            if let Some(sp) = encode_sparse2of4_block16(shift, &qs, valid) {
                if sp.len() < native_blk_bytes {
                    block_tiers.push(QuantTier::Sparse2of4Int4);
                    stats.record_block(QuantTier::Sparse2of4Int4, valid as u64, sp.len() as u64);
                    block_bodies.extend_from_slice(&sp);
                    continue;
                }
            }
            let dense_len = 2 + valid.div_ceil(2);
            if dense_len < native_blk_bytes {
                block_tiers.push(QuantTier::DenseInt4);
                block_bodies.extend_from_slice(&shift.to_le_bytes());
                for pair in 0..valid.div_ceil(2) {
                    let q0 = (qs[pair * 2] & 0xF) as u8;
                    let q1 = if pair * 2 + 1 < valid {
                        (qs[pair * 2 + 1] & 0xF) as u8
                    } else {
                        0
                    };
                    block_bodies.push(q0 | (q1 << 4));
                }
                stats.record_block(QuantTier::DenseInt4, valid as u64, dense_len as u64);
                continue;
            }
        }

        let mut chose_tier3 = false;
        if let Some((shift, qs)) = try_fit_exact_scaled_int16(fmt, &raw_u64, valid, -128, 127) {
            let body_len = 3 + valid;
            if body_len < native_blk_bytes {
                block_tiers.push(QuantTier::Int8OrFp8);
                block_bodies.push(0u8);
                block_bodies.extend_from_slice(&shift.to_le_bytes());
                for &q in qs.iter().take(valid) {
                    block_bodies.push(q as i8 as u8);
                }
                stats.record_block(QuantTier::Int8OrFp8, valid as u64, body_len as u64);
                chose_tier3 = true;
            }
        }
        if chose_tier3 {
            continue;
        }

        let mut cast_buf = [0u8; 64];
        if matches!(fmt, FloatFormat::F8E4M3 | FloatFormat::F8E5M2) {
            let mut f8_buf = [0u8; 16];
            if let Some((sub, len)) =
                try_pack_fp8_sign_compact_block_into(fmt, &raw_u64, valid, &mut f8_buf)
            {
                block_tiers.push(QuantTier::Int8OrFp8);
                block_bodies.push(sub);
                block_bodies.extend_from_slice(&f8_buf[..len]);
                stats.record_block(QuantTier::Int8OrFp8, valid as u64, (1 + len) as u64);
                continue;
            }
        }

        let mut clz_block_buf = [0u8; 128];
        if !matches!(fmt, FloatFormat::F8E4M3 | FloatFormat::F8E5M2) {
            if !matches!(fmt, FloatFormat::BF16 | FloatFormat::F16) && 1 + valid * 2 < native_blk_bytes
            {
                if let Some(len) = try_cast_block_lossless_into(
                    fmt,
                    FloatFormat::BF16,
                    &raw_u64,
                    valid,
                    &mut cast_buf,
                ) {
                    block_tiers.push(QuantTier::CascadeBf16);
                    block_bodies.push(1u8);
                    block_bodies.extend_from_slice(&cast_buf[..len]);
                    stats.record_block(QuantTier::CascadeBf16, valid as u64, (1 + len) as u64);
                    continue;
                }
                if let Some(len) = try_cast_block_lossless_into(
                    fmt,
                    FloatFormat::F16,
                    &raw_u64,
                    valid,
                    &mut cast_buf,
                ) {
                    block_tiers.push(QuantTier::CascadeBf16);
                    block_bodies.push(2u8);
                    block_bodies.extend_from_slice(&cast_buf[..len]);
                    stats.record_block(QuantTier::CascadeBf16, valid as u64, (1 + len) as u64);
                    continue;
                }
            }
            if matches!(fmt, FloatFormat::BF16 | FloatFormat::F16) {
                if let Some(len) =
                    try_pack_octave_2of4_clz_block_into(fmt, &raw_u64, valid, 1, &mut clz_block_buf)
                {
                    block_tiers.push(QuantTier::CascadeBf16);
                    block_bodies.push(0u8);
                    block_bodies.extend_from_slice(&clz_block_buf[..len]);
                    stats.record_block(QuantTier::CascadeBf16, valid as u64, (1 + len) as u64);
                    continue;
                }
            }
        }

        if matches!(fmt, FloatFormat::F32 | FloatFormat::F64) {
            if fmt == FloatFormat::F64 && 1 + valid * 4 < native_blk_bytes {
                if let Some(len) = try_cast_block_lossless_into(
                    fmt,
                    FloatFormat::F32,
                    &raw_u64,
                    valid,
                    &mut cast_buf,
                ) {
                    block_tiers.push(QuantTier::CascadeFp32);
                    block_bodies.push(1u8);
                    block_bodies.extend_from_slice(&cast_buf[..len]);
                    stats.record_block(QuantTier::CascadeFp32, valid as u64, (1 + len) as u64);
                    continue;
                }
            }
            if fmt == FloatFormat::F32 {
                if let Some(len) = try_pack_octave_2of4_clz_block_into(
                    FloatFormat::F32,
                    &raw_u64,
                    valid,
                    1,
                    &mut clz_block_buf,
                ) {
                    block_tiers.push(QuantTier::CascadeFp32);
                    block_bodies.push(0u8);
                    block_bodies.extend_from_slice(&clz_block_buf[..len]);
                    stats.record_block(QuantTier::CascadeFp32, valid as u64, (1 + len) as u64);
                    continue;
                }
            }
        }

        if fmt == FloatFormat::F64 {
            if let Some(len) =
                try_pack_octave_2of4_clz_block_into(FloatFormat::F64, &raw_u64, valid, 1, &mut clz_block_buf)
            {
                block_tiers.push(QuantTier::CascadeFp64);
                block_bodies.push(0u8);
                block_bodies.extend_from_slice(&clz_block_buf[..len]);
                stats.record_block(QuantTier::CascadeFp64, valid as u64, (1 + len) as u64);
                continue;
            }
        }

        block_tiers.push(QuantTier::Passthrough);
        block_bodies.extend_from_slice(&scratch_raw);
        stats.record_block(QuantTier::Passthrough, valid as u64, native_blk_bytes as u64);
    }

    let flags_base = fmt.spec().dtype_code | (if bitwise_strict { 0x20 } else { 0 });
    let (payload, is_uniform) =
        pack_cascade_payload_with_tags(flags_base, &block_tiers, &block_bodies);

    stats.stored_bytes = payload.len() as u64;
    let passthrough_preferred = payload.len() >= raw_bytes.len();
    CascadeEncodedChunk {
        fmt: CascadeInputFormat::Float(fmt),
        num_elems,
        bitwise_strict,
        uniform_base_tier: stats.compute_effective_uniform_tier(),
        is_uniform,
        payload,
        scales_payload: Vec::new(),
        tier_stats: stats,
        passthrough_preferred,
    }
}

/// Decode a `CODEC_CASCADE_V2` payload written by `encode_cascade_chunk` back into exact raw bytes.
///
/// Used by: `crate::codec::exact_funnel_planes::ExactFunnelMatrix::reconstruct_row_f64`,
/// `decode_bitlock_v3_inner` (`ENC_LEGACY_CASCADE_V2_COMPAT`), `crate::packaging`, `crate::baost4`, and parity tests.
/// Calls: `CascadeInputFormat::from_dtype_code`, `decode_cascade_nvfp4_payload`, `decode_cascade_float_payload`.
pub fn decode_cascade_chunk(
    fmt: impl Into<CascadeInputFormat>,
    num_elems: usize,
    payload: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    let fmt = fmt.into();
    if payload.is_empty() {
        return Err("empty TCAS payload".to_string());
    }
    let flags = payload[0];
    let payload_fmt = CascadeInputFormat::from_dtype_code(flags & 0xF)
        .ok_or_else(|| format!("unknown TCAS dtype_code {}", flags & 0xF))?;
    if payload_fmt != fmt {
        return Err(format!(
            "TCAS dtype mismatch: expected {:?}, got {:?}",
            fmt, payload_fmt
        ));
    }
    match fmt {
        CascadeInputFormat::Nvfp4 => {
            decode_cascade_nvfp4_payload(num_elems, flags, &payload[1..], out_bytes)
        }
        CascadeInputFormat::Float(ff) => {
            decode_cascade_float_payload(ff, num_elems, flags, &payload[1..], out_bytes)
        }
    }
}

/// Internal `CODEC_CASCADE_V2` decoder for packed `NVFP4` (`E2M1`) payloads.
///
/// Used by: `decode_cascade_chunk`.
/// Calls: `parse_cascade_tags`, `CascadeTagReader::tier_at`.
fn decode_cascade_nvfp4_payload(
    num_u8: usize,
    flags: u8,
    body: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    out_bytes.clear();
    out_bytes.resize(num_u8, 0u8);
    if num_u8 == 0 {
        return Ok(());
    }
    let num_blocks = num_u8.div_ceil(8);
    let (tag_reader, blk_payload) = parse_cascade_tags(flags, num_blocks, body)?;
    let mut pos_base = 0usize;

    for blk in 0..num_blocks {
        let tier = tag_reader.tier_at(blk)?;
        let base_u8 = blk * 8;
        let valid_u8 = (num_u8 - base_u8).min(8);
        match tier {
            QuantTier::Zero => {}
            QuantTier::Sparse2of4Int4 => {
                if pos_base >= blk_payload.len() {
                    return Err("truncated TCAS NVFP4 Sparse2of4 block".to_string());
                }
                let qmask = blk_payload[pos_base] & 0xF;
                pos_base += 1;
                let n_active = qmask.count_ones() as usize;
                let sel_bytes = n_active.div_ceil(2);
                if pos_base + sel_bytes + n_active > blk_payload.len() {
                    return Err("truncated TCAS NVFP4 Sparse2of4 body".to_string());
                }
                let sel_slice = &blk_payload[pos_base..pos_base + sel_bytes];
                let val_slice =
                    &blk_payload[pos_base + sel_bytes..pos_base + sel_bytes + n_active];
                pos_base += sel_bytes + n_active;

                let mut nibs = [0u8; 16];
                let mut a_idx = 0usize;
                for q_idx in 0..4 {
                    if ((qmask >> q_idx) & 1) == 0 {
                        continue;
                    }
                    let sel = if (a_idx & 1) == 0 {
                        sel_slice[a_idx / 2] & 0xF
                    } else {
                        sel_slice[a_idx / 2] >> 4
                    };
                    let l0 = (sel & 3) as usize;
                    let l1 = ((sel >> 2) & 3) as usize;
                    let vb = val_slice[a_idx];
                    a_idx += 1;
                    nibs[q_idx * 4 + l0] = vb & 0xF;
                    nibs[q_idx * 4 + l1] = vb >> 4;
                }
                for b in 0..valid_u8 {
                    out_bytes[base_u8 + b] = (nibs[2 * b] & 0xF) | ((nibs[2 * b + 1] & 0xF) << 4);
                }
            }
            QuantTier::DenseInt4 | QuantTier::Passthrough => {
                if pos_base + valid_u8 > blk_payload.len() {
                    return Err("truncated TCAS NVFP4 Dense block".to_string());
                }
                out_bytes[base_u8..base_u8 + valid_u8]
                    .copy_from_slice(&blk_payload[pos_base..pos_base + valid_u8]);
                pos_base += valid_u8;
            }
            _ => return Err(format!("unexpected NVFP4 TCAS tier {:?}", tier)),
        }
    }
    Ok(())
}

/// Stream-decode a v0.2 floating-point payload into per-16-element raw IEEE bit arrays (`[u64; 16]`),
/// stopping early when `on_block(elem_base, &blk_raw, valid)` returns `Ok(false)`.
fn stream_v2_float_blocks_raw<F>(
    fmt: FloatFormat,
    num_elems: usize,
    flags: u8,
    body: &[u8],
    mut on_block: F,
) -> Result<(), String>
where
    F: FnMut(usize, &[u64; 16], usize) -> Result<bool, String>,
{
    if num_elems == 0 {
        return Ok(());
    }
    let w = fmt.spec().byte_width;
    let num_blocks = num_elems.div_ceil(16);
    let (tag_reader, blk_payload) = parse_cascade_tags(flags, num_blocks, body)?;
    let mut pos = 0usize;

    for blk in 0..num_blocks {
        let tier = tag_reader.tier_at(blk)?;
        let base = blk * 16;
        let valid = (num_elems - base).min(16);
        let mut blk_raw = [0u64; 16];

        match tier {
            QuantTier::Zero => {}
            QuantTier::Sparse2of4Int4 => {
                decode_sparse2of4_float_block(fmt, valid, blk_payload, &mut pos, &mut blk_raw)?;
            }
            QuantTier::DenseInt4 => {
                let need = 2 + valid.div_ceil(2);
                if pos + need > blk_payload.len() {
                    return Err("truncated TCAS DenseInt4 block".to_string());
                }
                let shift = i16::from_le_bytes([blk_payload[pos], blk_payload[pos + 1]]) as i32;
                let packed = &blk_payload[pos + 2..pos + need];
                pos += need;
                for j in 0..valid {
                    let nib = if (j & 1) == 0 {
                        packed[j / 2] & 0xF
                    } else {
                        packed[j / 2] >> 4
                    };
                    let q = sign_extend_i4(nib) as i64;
                    blk_raw[j] = scaled_int_to_raw_bits(fmt, q, shift)
                        .ok_or_else(|| "invalid scaled i4 in TCAS DenseInt4".to_string())?;
                }
            }
            QuantTier::Int8OrFp8 => {
                if pos >= blk_payload.len() {
                    return Err("truncated TCAS Tier3 sub-mode".to_string());
                }
                let sub = blk_payload[pos];
                pos += 1;
                match sub {
                    0 => {
                        if pos + 2 + valid > blk_payload.len() {
                            return Err("truncated TCAS INT8 block".to_string());
                        }
                        let shift =
                            i16::from_le_bytes([blk_payload[pos], blk_payload[pos + 1]]) as i32;
                        pos += 2;
                        for j in 0..valid {
                            let q = blk_payload[pos + j] as i8 as i64;
                            blk_raw[j] = scaled_int_to_raw_bits(fmt, q, shift)
                                .ok_or_else(|| "invalid scaled i8 in TCAS Int8".to_string())?;
                        }
                        pos += valid;
                    }
                    1 | 2 => {
                        if pos + valid > blk_payload.len() {
                            return Err("truncated TCAS FP8 block".to_string());
                        }
                        let src_fmt = if sub == 1 {
                            FloatFormat::F8E4M3
                        } else {
                            FloatFormat::F8E5M2
                        };
                        for j in 0..valid {
                            let val = src_fmt.raw_bits_to_f64(blk_payload[pos + j] as u32);
                            blk_raw[j] = f64_to_raw_u64_exact(fmt, val)
                                .ok_or_else(|| "invalid FP8 cast in TCAS".to_string())?;
                        }
                        pos += valid;
                    }
                    3 | 4 => {
                        unpack_fp8_sign_compact_block(
                            fmt,
                            sub,
                            valid,
                            blk_payload,
                            &mut pos,
                            &mut blk_raw,
                        )?;
                    }
                    _ => return Err(format!("invalid TCAS Tier3 sub-mode {}", sub)),
                }
            }
            QuantTier::CascadeBf16 => {
                if pos >= blk_payload.len() {
                    return Err("truncated TCAS Tier4 sub-mode".to_string());
                }
                let sub = blk_payload[pos];
                pos += 1;
                match sub {
                    0 => {
                        unpack_octave_2of4_clz_block(fmt, valid, blk_payload, &mut pos, &mut blk_raw)?;
                    }
                    1 | 2 => {
                        if pos + valid * 2 > blk_payload.len() {
                            return Err("truncated TCAS BF16/F16 cast block".to_string());
                        }
                        let src_fmt = if sub == 1 {
                            FloatFormat::BF16
                        } else {
                            FloatFormat::F16
                        };
                        for j in 0..valid {
                            let b16 = u16::from_le_bytes([
                                blk_payload[pos + 2 * j],
                                blk_payload[pos + 2 * j + 1],
                            ]);
                            let val = src_fmt.raw_bits_to_f64(b16 as u32);
                            blk_raw[j] = f64_to_raw_u64_exact(fmt, val)
                                .ok_or_else(|| "invalid BF16/F16 cast in TCAS".to_string())?;
                        }
                        pos += valid * 2;
                    }
                    _ => return Err(format!("invalid TCAS Tier4 sub-mode {}", sub)),
                }
            }
            QuantTier::CascadeFp32 => {
                if pos >= blk_payload.len() {
                    return Err("truncated TCAS Tier5 sub-mode".to_string());
                }
                let sub = blk_payload[pos];
                pos += 1;
                match sub {
                    0 => {
                        unpack_octave_2of4_clz_block(
                            FloatFormat::F32,
                            valid,
                            blk_payload,
                            &mut pos,
                            &mut blk_raw,
                        )?;
                    }
                    1 => {
                        if pos + valid * 4 > blk_payload.len() {
                            return Err("truncated TCAS F32 cast block".to_string());
                        }
                        for j in 0..valid {
                            let b32 = u32::from_le_bytes(
                                blk_payload[pos + 4 * j..pos + 4 * j + 4].try_into().unwrap(),
                            );
                            let val = f32::from_bits(b32) as f64;
                            blk_raw[j] = f64_to_raw_u64_exact(fmt, val)
                                .ok_or_else(|| "invalid F32 cast in TCAS".to_string())?;
                        }
                        pos += valid * 4;
                    }
                    _ => return Err(format!("invalid TCAS Tier5 sub-mode {}", sub)),
                }
            }
            QuantTier::CascadeFp64 => {
                if pos >= blk_payload.len() {
                    return Err("truncated TCAS Tier6 sub-mode".to_string());
                }
                let sub = blk_payload[pos];
                pos += 1;
                if sub != 0 {
                    return Err(format!("invalid TCAS Tier6 sub-mode {}", sub));
                }
                unpack_octave_2of4_clz_block(
                    FloatFormat::F64,
                    valid,
                    blk_payload,
                    &mut pos,
                    &mut blk_raw,
                )?;
            }
            QuantTier::Passthrough => {
                let need = valid * w;
                if pos + need > blk_payload.len() {
                    return Err("truncated TCAS Passthrough block".to_string());
                }
                let sl = &blk_payload[pos..pos + need];
                for j in 0..valid {
                    blk_raw[j] = read_width_u64_le(sl, w, j);
                }
                pos += need;
            }
        }
        if !on_block(base, &blk_raw, valid)? {
            break;
        }
    }
    Ok(())
}

/// Internal `CODEC_CASCADE_V2` decoder for floating-point (`F8E5M2`, `F8E4M3`, `BF16`, `F16`, `F32`, `F64`) payloads.
///
/// Used by: `decode_cascade_chunk`.
/// Calls: `stream_v2_float_blocks_raw`, `write_width_u64_le`.
fn decode_cascade_float_payload(
    fmt: FloatFormat,
    num_elems: usize,
    flags: u8,
    body: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    let w = fmt.spec().byte_width;
    out_bytes.clear();
    out_bytes.resize(num_elems * w, 0u8);
    stream_v2_float_blocks_raw(fmt, num_elems, flags, body, |base, blk_raw, valid| {
        for j in 0..valid {
            write_width_u64_le(out_bytes, w, base + j, blk_raw[j]);
        }
        Ok(true)
    })
}

/// Stream-decode a v0.2-compatible `ENC_LEGACY_CASCADE_V2_COMPAT` (`30`) plane into stack-allocated `[f64; 16]`
/// blocks without materializing dense `[M, K]` weight buffers in host memory, stopping early when
/// `on_block(elem_base, &vals, valid)` returns `Ok(false)`.
pub(crate) fn stream_v2_compat_blocks_f64<F>(
    desc: &TensorRuntimeDesc,
    e: &V3PlaneEntry,
    pslice: &[u8],
    fallback_elems: usize,
    mut on_block: F,
) -> Result<(), String>
where
    F: FnMut(usize, &[f64; 16], usize) -> Result<bool, String>,
{
    if pslice.is_empty() {
        return Err("empty ENC_LEGACY_CASCADE_V2_COMPAT payload".to_string());
    }
    let dt_byte = if e.elem_dtype != 0 {
        e.elem_dtype
    } else {
        desc.native_dtype
    };
    let dt_code = DtypeCode::from_u8(dt_byte)
        .ok_or_else(|| format!("unsupported ENC_LEGACY_CASCADE_V2_COMPAT dtype {}", dt_byte))?;
    let tfmt = dt_code
        .to_cascade_input_format()
        .ok_or_else(|| format!("unsupported ENC_LEGACY_CASCADE_V2_COMPAT format {:?}", dt_code))?;
    let num_elems = if e.elem_count > 0 {
        e.elem_count as usize
    } else {
        fallback_elems
    };
    if num_elems == 0 {
        return Ok(());
    }
    let flags = pslice[0];
    let payload_fmt = CascadeInputFormat::from_dtype_code(flags & 0xF)
        .ok_or_else(|| format!("unknown v0.2 dtype_code {}", flags & 0xF))?;
    if payload_fmt != tfmt {
        return Err(format!(
            "v0.2 dtype mismatch: expected {:?}, got {:?}",
            tfmt, payload_fmt
        ));
    }
    match tfmt {
        CascadeInputFormat::Nvfp4 => {
            let mut raw = Vec::new();
            decode_cascade_nvfp4_payload(num_elems.div_ceil(2), flags, &pslice[1..], &mut raw)?;
            let mut base = 0usize;
            while base < num_elems {
                let valid = (num_elems - base).min(16);
                let mut blk = [0.0f64; 16];
                for j in 0..valid {
                    let nib = read_raw_elem_u64(DtypeCode::Nvfp4, &raw, base + j) as u8;
                    blk[j] = e2m1_nib_to_f32(nib) as f64;
                }
                if !on_block(base, &blk, valid)? {
                    break;
                }
                base += 16;
            }
            Ok(())
        }
        CascadeInputFormat::Float(fmt) => {
            stream_v2_float_blocks_raw(fmt, num_elems, flags, &pslice[1..], |base, blk_raw, valid| {
                let mut vals = [0.0f64; 16];
                for j in 0..valid {
                    vals[j] = fmt.raw_bits_u64_to_f64(blk_raw[j]);
                }
                on_block(base, &vals, valid)
            })
        }
    }
}

// ============================================================================
// Stage 3: Version 0.3 64-Element Block Quantizers & Decoders
// ============================================================================

/// Candidate 64-element block encoding produced by `T1..T6` natural or Walsh-Hadamard (`H_64`)
/// block quantizers inside `CODEC_BITLOCK_V3`.
///
/// Used by: `encode_v3_h64_grid` and `crate::codec::swizzled_matrix_tiles::{try_tile_h64_cascade, encode_v3_swizzled_wave32_grid}`.
/// Calls: None.
#[allow(dead_code)]
#[derive(Clone, Debug)]
pub(crate) struct QuantizedBlock64 {
    /// Assigned v0.3 hardware throughput tier (`T1..T7`).
    pub(crate) tier: QuantTierV3,
    /// Plane encoding tag (`ENC_*`).
    pub(crate) encoding: u8,
    /// Physical element data type stored inside `payload`.
    pub(crate) elem_dtype: DtypeCode,
    /// `true` if `payload` stores preconditioned `H_64` coefficients rather than natural weights.
    pub(crate) h64: bool,
    /// Serialized block bytes (`28`, `36`, `60`, `68`, `128`, `256`, or variable exponent-delta bytes).
    pub(crate) payload: Vec<u8>,
    /// Optional natural-domain Compressed Sparse Row (`CSR`) outlier entries `(elem_idx, patch_f32)`.
    pub(crate) nat_csr: Vec<(u32, f32)>,
    /// Optional rotated-domain (`H_64`) Compressed Sparse Row (`CSR`) outlier entries `(elem_idx, patch_f32)`.
    pub(crate) h64_csr: Vec<(u32, f32)>,
    /// Precomputed sum of reconstructed block weights (`sum_{j=0..63} w_j`) for static zero-point folding.
    pub(crate) w_sum: f32,
    /// Relative Euclidean (`L2`) reconstruction error (`0.0` for all lossless tiers).
    pub(crate) rel_err: f64,
}

/// Strict-bitwise block-tier Euclidean (`L2`) tolerance wrapper (`0.0`).
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `tolerance_for_block_tier_mode`.
#[inline]
fn tolerance_for_block_tier(
    native_dtype: DtypeCode,
    downstream_alpha: f32,
    l2_norm: f64,
    tier: QuantTierV3,
) -> f64 {
    tolerance_for_block_tier_mode(
        AccuracyMode::StrictBitwise,
        native_dtype,
        downstream_alpha,
        l2_norm,
        tier,
    )
}

/// Return the strictly lossless block-tier Euclidean (`L2`) reconstruction error budget (`0.0`
/// unconditionally across all lossless modes `StrictBitwise = 0` and `OutputReferred = 1`,
/// matching `ZeroDivergenceExpDeltaAndFunnel.lean`: `toleranceForBlockTier = 0`).
///
/// Mathematical exactness: Every active `AccuracyMode` is `0.0`-ULP lossless, so `0.0` is returned
/// for every data type and throughput tier (`T0..=T7`).
///
/// Used by: `tolerance_for_block_tier`, `encode_v3_h64_grid`, `crate::tops_cascade`, and parity tests.
/// Calls: None (exact zero constant).
#[inline]
pub fn tolerance_for_block_tier_mode(
    _eff_mode: AccuracyMode,
    _native_dtype: DtypeCode,
    _downstream_alpha: f32,
    _l2_norm: f64,
    _tier: QuantTierV3,
) -> f64 {
    0.0
}

/// Attempt pre-`H_64` natural 2-of-4 structured sparse 4-bit encoding (`T1Sparse2of4`, `28` bytes fixed:
/// `4`-byte `f32` scale + `8`-byte lane selectors + `16`-byte packed 4-bit values) on a 64-element block.
///
/// Mathematical exactness: Accepts only when every 4-element quad has `<= 2` nonzeros (or dropped lanes
/// lie within `tol_l2`) and kept values fit an exact power-of-two `f32` scale over `[-8, 7]` (`I4`) or
/// native `NVFP4` (`E2M1` + `UE4M3`) with `0.0`-ULP error.
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `select_exact_2of4_pair_quad`, `select_2of4_quad_top2`, `try_fit_exact_pow2_f32_scale_slice`,
/// `f32_to_ue4m3_byte_exact`, `ue4m3_to_f32`, `f32_to_e2m1_nib_fast`, `e2m1_nib_to_f32`, `f64_to_nearest_raw_elem`.
#[inline]
fn try_encode_t1_sparse2of4_block64(
    raw_u64: &[u64; 64],
    vals: &[f64; 64],
    native_dtype: DtypeCode,
    l2_norm: f64,
    tol_l2: f64,
    allow_fp4: bool,
) -> Option<QuantizedBlock64> {
    let mut sels = [0u8; 16];
    let mut raw_kept = [0u64; 32];
    let mut vals_kept = [0.0f64; 32];
    let mut drop_err_sq = 0.0f64;
    let mut max_kept = 0.0f64;

    for q_idx in 0..16 {
        let base = q_idx * 4;
        let active = [
            raw_u64[base] != 0 || vals[base] != 0.0,
            raw_u64[base + 1] != 0 || vals[base + 1] != 0.0,
            raw_u64[base + 2] != 0 || vals[base + 2] != 0.0,
            raw_u64[base + 3] != 0 || vals[base + 3] != 0.0,
        ];
        let (sel, l0, l1) = if let Some(exact_quad) = select_exact_2of4_pair_quad(active) {
            exact_quad
        } else {
            if tol_l2 == 0.0 {
                return None;
            }
            let (sel, a, b) = select_2of4_quad_top2(&[
                vals[base],
                vals[base + 1],
                vals[base + 2],
                vals[base + 3],
            ]);
            for l in 0..4 {
                if l != a && l != b {
                    drop_err_sq += vals[base + l] * vals[base + l];
                }
            }
            (sel, a, b)
        };
        sels[q_idx] = sel;
        raw_kept[q_idx * 2] = raw_u64[base + l0];
        raw_kept[q_idx * 2 + 1] = raw_u64[base + l1];
        vals_kept[q_idx * 2] = vals[base + l0];
        vals_kept[q_idx * 2 + 1] = vals[base + l1];
        max_kept = max_kept
            .max(vals[base + l0].abs())
            .max(vals[base + l1].abs());
    }

    if drop_err_sq > tol_l2 * tol_l2 {
        return None;
    }

    if drop_err_sq == 0.0 {
        if let Some((scale_hw, qs)) =
            try_fit_exact_pow2_f32_scale_slice(native_dtype, &raw_kept, &vals_kept, -8, 7)
        {
            let w_sum: f64 = vals_kept.iter().sum();
            let mut payload = Vec::with_capacity(28);
            payload.extend_from_slice(&scale_hw.to_bits().to_le_bytes());
            for ch in sels.chunks_exact(2) {
                payload.push((ch[0] & 0xF) | ((ch[1] & 0xF) << 4));
            }
            for ch in qs.chunks_exact(2) {
                payload.push(((ch[0] as u8) & 0xF) | (((ch[1] as u8) & 0xF) << 4));
            }
            debug_assert_eq!(payload.len(), 28);
            return Some(QuantizedBlock64 {
                tier: QuantTierV3::T1Sparse2of4,
                encoding: ENC_SPARSE_2OF4,
                elem_dtype: DtypeCode::I4,
                h64: false,
                payload,
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                w_sum: w_sum as f32,
                rel_err: 0.0,
            });
        }
    }

    if allow_fp4 && native_dtype == DtypeCode::Nvfp4 {
        let scale_raw = if max_kept == 0.0 {
            1.0
        } else {
            (max_kept / 6.0) as f32
        };
        let scale_byte = f32_to_ue4m3_byte_exact(scale_raw).max(1);
        let scale_hw = ue4m3_to_f32(scale_byte);
        let inv_s = 1.0 / (scale_hw as f64);
        let mut e2_nibs = [0u8; 32];
        let mut exact_ok = drop_err_sq == 0.0;
        let mut err_sq = drop_err_sq;
        let mut w_sum = 0.0f64;
        for i in 0..32 {
            let n = if vals_kept[i] == 0.0 && raw_kept[i] == 0 {
                0u8
            } else {
                f32_to_e2m1_nib_fast((vals_kept[i] * inv_s) as f32)
            };
            e2_nibs[i] = n;
            let rec = (e2m1_nib_to_f32(n) as f64) * (scale_hw as f64);
            if f64_to_nearest_raw_elem(native_dtype, rec) != raw_kept[i]
                || (rec - vals_kept[i]).abs() != 0.0
            {
                exact_ok = false;
            }
            let d = vals_kept[i] - rec;
            err_sq += d * d;
            w_sum += rec;
        }
        if exact_ok && err_sq <= tol_l2 * tol_l2 {
            let rel_err = if l2_norm > 0.0 {
                err_sq.sqrt() / l2_norm
            } else {
                0.0
            };
            let mut payload = Vec::with_capacity(28);
            payload.extend_from_slice(&scale_hw.to_bits().to_le_bytes());
            for ch in sels.chunks_exact(2) {
                payload.push((ch[0] & 0xF) | ((ch[1] & 0xF) << 4));
            }
            for ch in e2_nibs.chunks_exact(2) {
                payload.push((ch[0] & 0xF) | ((ch[1] & 0xF) << 4));
            }
            debug_assert_eq!(payload.len(), 28);
            return Some(QuantizedBlock64 {
                tier: QuantTierV3::T1Sparse2of4,
                encoding: ENC_SPARSE_2OF4,
                elem_dtype: DtypeCode::Nvfp4,
                h64: false,
                payload,
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                w_sum: w_sum as f32,
                rel_err,
            });
        }
    }

    None
}

/// Decode a `28`-byte `T1Sparse2of4` 64-element block written by `try_encode_t1_sparse2of4_block64` into `f64` values.
///
/// Used by: `decode_block64_values`.
/// Calls: `e2m1_nib_to_f32`, `sign_extend_i4`.
#[inline]
fn decode_t1_sparse2of4_block64(elem_dtype: DtypeCode, body: &[u8]) -> Result<[f64; 64], String> {
    if body.len() != 28 {
        return Err(format!("invalid T1 block64 length {}", body.len()));
    }
    let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
    let sels = &body[4..12];
    let vals = &body[12..28];
    let mut out = [0.0f64; 64];
    for q_idx in 0..16 {
        let s_byte = sels[q_idx >> 1];
        let sel = if (q_idx & 1) == 0 {
            s_byte & 0xF
        } else {
            s_byte >> 4
        };
        let l0 = (sel & 3) as usize;
        let l1 = ((sel >> 2) & 3) as usize;
        let v_byte = vals[q_idx];
        let n0 = v_byte & 0xF;
        let n1 = v_byte >> 4;
        let (v0, v1) = if elem_dtype == DtypeCode::Nvfp4 {
            (e2m1_nib_to_f32(n0) as f64, e2m1_nib_to_f32(n1) as f64)
        } else {
            (sign_extend_i4(n0) as f64, sign_extend_i4(n1) as f64)
        };
        if l0 != l1 {
            out[q_idx * 4 + l0] = v0 * scale;
            out[q_idx * 4 + l1] = v1 * scale;
        }
    }
    Ok(out)
}

/// Attempt `0.0`-ULP exact natural dense 4-bit integer (`[-8, 7] * 2^shift`, `36` bytes fixed)
/// encoding on a 64-element block without orthogonal rotation.
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `try_fit_exact_pow2_f32_scale_slice`.
#[inline]
fn try_encode_t2_natural_int4_block64(
    raw_u64: &[u64; 64],
    vals: &[f64; 64],
    native_dtype: DtypeCode,
    native_blk_bytes: usize,
) -> Option<QuantizedBlock64> {
    if 36 >= native_blk_bytes {
        return None;
    }
    let (scale_hw, qs) = try_fit_exact_pow2_f32_scale_slice(native_dtype, raw_u64, vals, -8, 7)?;
    let mut payload = Vec::with_capacity(36);
    payload.extend_from_slice(&scale_hw.to_bits().to_le_bytes());
    for ch in qs.chunks_exact(2) {
        payload.push(((ch[0] as u8) & 0xF) | (((ch[1] as u8) & 0xF) << 4));
    }
    debug_assert_eq!(payload.len(), 36);
    Some(QuantizedBlock64 {
        tier: QuantTierV3::T2H64Slice1OrFp4,
        encoding: ENC_H64_SLICE1_INT4,
        elem_dtype: DtypeCode::I4,
        h64: false,
        payload,
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        w_sum: vals.iter().sum::<f64>() as f32,
        rel_err: 0.0,
    })
}

/// Attempt single-slice dense 4-bit integer (`[-8, 7] * scale`, `36` bytes fixed) encoding in the
/// rotated Walsh-Hadamard (`H_64`) domain using either a `BF16`-rounded scale within `tol_l2` or an
/// exact power-of-two `f32` scale (`0.0` Parseval residual).
///
/// Used by: `encode_v3_h64_grid` and `crate::codec::swizzled_matrix_tiles::try_tile_h64_cascade`.
/// Calls: `f32_to_bf16_bits_rne_nan_safe`, `f64_exact_pow2_decomp`.
#[inline]
pub(crate) fn try_encode_t2_h64_slice1_block64(
    w_h64: &[f64; 64],
    l2_norm: f64,
    tol_l2: f64,
    allow_int4: bool,
) -> Option<QuantizedBlock64> {
    let mut max_abs = 0.0f64;
    for &v in w_h64 {
        max_abs = max_abs.max(v.abs());
    }
    if max_abs == 0.0 || !allow_int4 {
        return None;
    }

    let scale_raw = (max_abs / 7.0) as f32;
    let scale_hw = f32::from_bits((f32_to_bf16_bits_rne_nan_safe(scale_raw) as u32) << 16);
    if scale_hw > 0.0 && scale_hw.is_finite() {
        let inv_s = 1.0 / (scale_hw as f64);
        let mut qs = [0i8; 64];
        let mut err_sq = 0.0f64;
        let mut w_sum = 0.0f64;
        let mut exact_rot = true;
        for j in 0..64 {
            let q = (w_h64[j] * inv_s).round_ties_even().clamp(-8.0, 7.0) as i8;
            qs[j] = q;
            let rec = (q as f64) * (scale_hw as f64);
            let d = w_h64[j] - rec;
            if d != 0.0 {
                exact_rot = false;
            }
            err_sq += d * d;
            w_sum += rec;
        }
        if err_sq <= tol_l2 * tol_l2 && (tol_l2 > 0.0 || exact_rot) {
            let mut payload = Vec::with_capacity(36);
            payload.extend_from_slice(&scale_hw.to_bits().to_le_bytes());
            for ch in qs.chunks_exact(2) {
                payload.push(((ch[0] as u8) & 0xF) | (((ch[1] as u8) & 0xF) << 4));
            }
            debug_assert_eq!(payload.len(), 36);
            return Some(QuantizedBlock64 {
                tier: QuantTierV3::T2H64Slice1OrFp4,
                encoding: ENC_H64_SLICE1_INT4,
                elem_dtype: DtypeCode::I4,
                h64: true,
                payload,
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                w_sum: w_sum as f32,
                rel_err: if l2_norm > 0.0 {
                    err_sq.sqrt() / l2_norm
                } else {
                    0.0
                },
            });
        }
    }

    let mut min_p = i32::MAX;
    let mut max_hi = i32::MIN;
    let mut odd_exps = [0i32; 64];
    let mut odd_sigs = [0i64; 64];
    for j in 0..64 {
        if w_h64[j] == 0.0 {
            continue;
        }
        let (p_odd, s_odd) = f64_exact_pow2_decomp(w_h64[j])?;
        let msb = 63 - s_odd.unsigned_abs().leading_zeros() as i32;
        max_hi = max_hi.max(p_odd + msb);
        min_p = min_p.min(p_odd);
        odd_exps[j] = p_odd;
        odd_sigs[j] = s_odd;
    }
    let s_max = min_p.min(127);
    let s_min = (max_hi - 4).min(s_max).max(-126);
    for shift in (s_min..=s_max).rev() {
        let p2_scale = f32::from_bits(((shift + 127) as u32) << 23);
        let scale_f64 = p2_scale as f64;
        let mut qs = [0i8; 64];
        let mut ok = true;
        let mut w_sum = 0.0f64;
        for j in 0..64 {
            if w_h64[j] == 0.0 {
                continue;
            }
            let diff = odd_exps[j] - shift;
            if !(0..8).contains(&diff) {
                ok = false;
                break;
            }
            let Some(qv) = odd_sigs[j].checked_shl(diff as u32) else {
                ok = false;
                break;
            };
            if !(-8..=7).contains(&qv) || ((qv as f64) * scale_f64 - w_h64[j]) != 0.0 {
                ok = false;
                break;
            }
            qs[j] = qv as i8;
            w_sum += w_h64[j];
        }
        if ok {
            let mut payload = Vec::with_capacity(36);
            payload.extend_from_slice(&p2_scale.to_bits().to_le_bytes());
            for ch in qs.chunks_exact(2) {
                payload.push(((ch[0] as u8) & 0xF) | (((ch[1] as u8) & 0xF) << 4));
            }
            debug_assert_eq!(payload.len(), 36);
            return Some(QuantizedBlock64 {
                tier: QuantTierV3::T2H64Slice1OrFp4,
                encoding: ENC_H64_SLICE1_INT4,
                elem_dtype: DtypeCode::I4,
                h64: true,
                payload,
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                w_sum: w_sum as f32,
                rel_err: 0.0,
            });
        }
    }

    None
}

/// Decode a `36`-byte `T2H64Slice1OrFp4` 64-element block (`4`-byte `f32` scale + `32`-byte packed nibbles).
///
/// Used by: `decode_block64_values`.
/// Calls: `e2m1_nib_to_f32`, `sign_extend_i4`.
#[inline]
fn decode_t2_h64_slice1_block64(
    elem_dtype: DtypeCode,
    body: &[u8],
) -> Result<[f64; 64], String> {
    if body.len() != 36 {
        return Err(format!("invalid T2 block64 length {}", body.len()));
    }
    let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
    let nibs = &body[4..36];
    let mut out = [0.0f64; 64];
    for j in 0..64 {
        let b = nibs[j >> 1];
        let n = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
        let v = if elem_dtype == DtypeCode::Nvfp4 {
            e2m1_nib_to_f32(n) as f64
        } else {
            sign_extend_i4(n) as f64
        };
        out[j] = v * scale;
    }
    Ok(out)
}

/// Decode a `60`-byte `T3H64FineSlice` (`ENC_FINE_SLICE_2OF4`) 64-element block into `f64` values.
///
/// Used by: `decode_block64_values`.
/// Calls: `sign_extend_i4`.
#[inline]
fn decode_t3_fineslice_block64(body: &[u8]) -> Result<[f64; 64], String> {
    if body.len() != 60 {
        return Err(format!("invalid T3 FineSlice block64 length {}", body.len()));
    }
    let s_hi_u16 = u16::from_le_bytes([body[0], body[1]]);
    let s_lo_u16 = u16::from_le_bytes([body[2], body[3]]);
    let s_hi = f32::from_bits((s_hi_u16 as u32) << 16) as f64;
    let s_lo = f32::from_bits((s_lo_u16 as u32) << 16) as f64;
    let hi4_bytes = &body[4..36];
    let sels = &body[36..44];
    let lo24_bytes = &body[44..60];

    let mut out = [0.0f64; 64];
    for j in 0..64 {
        let b = hi4_bytes[j >> 1];
        let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
        out[j] = (sign_extend_i4(nib) as f64) * s_hi;
    }
    for q_idx in 0..16 {
        let s_byte = sels[q_idx >> 1];
        let sel = if (q_idx & 1) == 0 {
            s_byte & 0xF
        } else {
            s_byte >> 4
        };
        let l0 = (sel & 3) as usize;
        let l1 = ((sel >> 2) & 3) as usize;
        let vb = lo24_bytes[q_idx];
        let q0 = sign_extend_i4(vb & 0xF) as f64;
        let q1 = sign_extend_i4(vb >> 4) as f64;
        if l0 != l1 {
            out[q_idx * 4 + l0] += q0 * s_lo;
            out[q_idx * 4 + l1] += q1 * s_lo;
        }
    }
    Ok(out)
}

/// Pack 64 signed `i8` integers `qs` (`max_q - min_q < 128`) and an exact power-of-two `scale_f32`
/// into a compact `4..=7`-bit delta bitstream (`ENC_COMPACT_DELTA_INT8`, `< 64` bytes).
///
/// Used by: `try_encode_t4_natural_int8_block64`.
/// Calls: None.
#[inline]
fn encode_compact_delta_i8_with_pow2_scale(qs: &[i16], scale_f32: f32) -> Option<(u8, Vec<u8>)> {
    if qs.len() != 64 || !scale_f32.is_finite() || scale_f32 <= 0.0 {
        return None;
    }
    let mut min_q = i32::MAX;
    let mut max_q = i32::MIN;
    for &q in qs {
        let qi = q as i32;
        if !(-128..=127).contains(&qi) {
            return None;
        }
        min_q = min_q.min(qi);
        max_q = max_q.max(qi);
    }
    let span = max_q - min_q;
    let bits: usize = if span < 16 {
        4
    } else if span < 32 {
        5
    } else if span < 64 {
        6
    } else if span < 128 {
        7
    } else {
        return None;
    };
    let has_shift = scale_f32 != 1.0f32;
    let shift = ((scale_f32.to_bits() >> 23) as i32) - 127;
    if has_shift
        && (!(-126..=127).contains(&shift)
            || scale_f32 != f32::from_bits(((shift + 127) as u32) << 23))
    {
        return None;
    }
    let hdr_len = if has_shift { 3 } else { 2 };
    let packed_len = (64 * bits).div_ceil(8);
    let mut out = vec![0u8; hdr_len + packed_len];
    out[0] = if has_shift {
        (bits as u8) | 0x80
    } else {
        bits as u8
    };
    out[1] = (min_q as i8) as u8;
    if has_shift {
        out[2] = (shift as i8) as u8;
    }
    for j in 0..64 {
        let delta = ((qs[j] as i32) - min_q) as u32;
        let bit_pos = j * bits;
        let byte_idx = hdr_len + (bit_pos >> 3);
        let bit_off = bit_pos & 7;
        let w = delta << bit_off;
        out[byte_idx] |= (w & 0xFF) as u8;
        if bit_off + bits > 8 {
            out[byte_idx + 1] |= ((w >> 8) & 0xFF) as u8;
        }
    }
    Some((ENC_COMPACT_DELTA_INT8, out))
}

/// Attempt `0.0`-ULP exact natural 8-bit integer (`[-128, 127] * 2^shift`, `< 68` bytes
/// `ENC_COMPACT_DELTA_INT8` when `max_q - min_q < 128`, `68` bytes `Dual-INT4`
/// `ENC_BALANCED_DUAL_S4` / `ENC_MIXED_S4_U4` when `allows_dense_int4`, or `68` bytes
/// `ENC_INT8_SCALED` when `allows_int8`) encoding on a 64-element block.
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `try_fit_exact_pow2_f32_scale_slice`, `encode_compact_delta_i8_with_pow2_scale`,
/// `pack_dual_int4_block64_body`.
#[inline]
fn try_encode_t4_natural_int8_block64(
    raw_u64: &[u64; 64],
    vals: &[f64; 64],
    native_dtype: DtypeCode,
    native_blk_bytes: usize,
    allows_int8: bool,
    allows_dense_int4: bool,
) -> Option<QuantizedBlock64> {
    if !allows_int8 && !allows_dense_int4 {
        return None;
    }
    if !allows_int8 && 68 >= native_blk_bytes {
        return None;
    }
    let (scale_hw, qs) =
        try_fit_exact_pow2_f32_scale_slice(native_dtype, raw_u64, vals, -128, 127)?;
    let w_sum = vals.iter().sum::<f64>() as f32;
    if allows_int8 {
        if let Some((enc, body)) = encode_compact_delta_i8_with_pow2_scale(&qs, scale_hw) {
            if body.len() < 68.min(native_blk_bytes) {
                return Some(QuantizedBlock64 {
                    tier: QuantTierV3::T4H64DualInt4Or8Bit,
                    encoding: enc,
                    elem_dtype: DtypeCode::I8,
                    h64: false,
                    payload: body,
                    nat_csr: Vec::new(),
                    h64_csr: Vec::new(),
                    w_sum,
                    rel_err: 0.0,
                });
            }
        }
    }
    if 68 >= native_blk_bytes {
        return None;
    }
    if allows_dense_int4 {
        let mut qs_i8 = [0i8; 64];
        for j in 0..64 {
            qs_i8[j] = qs[j] as i8;
        }
        let (enc, payload) = pack_dual_int4_block64_body(&qs_i8, scale_hw);
        return Some(QuantizedBlock64 {
            tier: QuantTierV3::T4H64DualInt4Or8Bit,
            encoding: enc,
            elem_dtype: DtypeCode::I4,
            h64: false,
            payload,
            nat_csr: Vec::new(),
            h64_csr: Vec::new(),
            w_sum,
            rel_err: 0.0,
        });
    }
    if !allows_int8 {
        return None;
    }
    let mut payload = Vec::with_capacity(68);
    payload.extend_from_slice(&scale_hw.to_bits().to_le_bytes());
    for &q in &qs {
        payload.push((q as i8) as u8);
    }
    debug_assert_eq!(payload.len(), 68);
    Some(QuantizedBlock64 {
        tier: QuantTierV3::T4H64DualInt4Or8Bit,
        encoding: ENC_INT8_SCALED,
        elem_dtype: DtypeCode::I8,
        h64: false,
        payload,
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        w_sum,
        rel_err: 0.0,
    })
}

/// Decode a `68`-byte `Dual-INT4` (`ENC_MIXED_S4_U4`, `ENC_BALANCED_DUAL_S4`, or `ENC_UNSIGNED_MID_RISER`)
/// 64-element block into `f64` values.
///
/// Used by: `decode_block64_values`.
/// Calls: `sign_extend_i4`, `mixed_s4u4_combine`, `balanced_dual_s4_combine`, `unsigned_mid_riser_combine`.
#[inline]
fn decode_t4_dual_int4_block64(encoding: u8, body: &[u8]) -> Result<[f64; 64], String> {
    if body.len() != 68 {
        return Err(format!("invalid T4 Dual-INT4 block64 length {}", body.len()));
    }
    let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
    let hi_bytes = &body[4..36];
    let lo_bytes = &body[36..68];
    let mut out = [0.0f64; 64];
    for j in 0..64 {
        let hb = hi_bytes[j >> 1];
        let lb = lo_bytes[j >> 1];
        let hn = if (j & 1) == 0 { hb & 0xF } else { hb >> 4 };
        let ln = if (j & 1) == 0 { lb & 0xF } else { lb >> 4 };
        match encoding {
            ENC_MIXED_S4_U4 => {
                let q = mixed_s4u4_combine(sign_extend_i4(hn) as i8, ln);
                out[j] = (q as f64) * scale;
            }
            ENC_BALANCED_DUAL_S4 => {
                let q = balanced_dual_s4_combine(sign_extend_i4(hn) as i8, sign_extend_i4(ln) as i8);
                out[j] = (q as f64) * scale;
            }
            ENC_UNSIGNED_MID_RISER => {
                let u =
                    unsigned_mid_riser_combine(sign_extend_i4(hn) as i8, sign_extend_i4(ln) as i8);
                out[j] = (u as f64) * scale;
            }
            _ => return Err(format!("invalid T4 Dual-INT4 encoding {}", encoding)),
        }
    }
    Ok(out)
}

/// Decode a `T4H64DualInt4Or8Bit` alternate 64-element block (`ENC_NF4_LUT_Q16`, `ENC_INT8_SCALED`,
/// or `ENC_FP8_CAST`) into `f64` values.
///
/// Used by: `decode_block64_values`.
/// Calls: `FloatFormat::raw_bits_to_f64`.
#[inline]
fn decode_t4_alt_block64(encoding: u8, body: &[u8]) -> Result<[f64; 64], String> {
    let mut out = [0.0f64; 64];
    match encoding {
        ENC_NF4_LUT_Q16 => {
            if body.len() != 36 {
                return Err(format!("invalid T4 NF4 block64 len {}", body.len()));
            }
            let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
            for j in 0..64 {
                let b = body[4 + (j >> 1)];
                let c = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                out[j] = (NF4_Q16_LEVELS[c as usize] as f64) * scale;
            }
        }
        ENC_INT8_SCALED => {
            if body.len() != 68 {
                return Err(format!("invalid T4 INT8 block64 len {}", body.len()));
            }
            let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
            for j in 0..64 {
                out[j] = ((body[4 + j] as i8) as f64) * scale;
            }
        }
        ENC_FP8_CAST => {
            if body.len() != 68 {
                return Err(format!("invalid T4 FP8 block64 len {}", body.len()));
            }
            let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
            for j in 0..64 {
                out[j] = FloatFormat::F8E4M3.raw_bits_to_f64(body[4 + j] as u32) * scale;
            }
        }
        _ => return Err(format!("unknown T4 alt encoding {}", encoding)),
    }
    Ok(out)
}

/// Attempt strictly `0.0`-ULP lossless `FP64 -> FP32` narrowing (`256`-byte `ENC_F32_CAST`, strictly
/// smaller than `512`-byte `FP64` `native_blk_bytes`) on a 64-element block while honoring `DisabledDtypesMask`
/// (`ENC_BF16_CAST` and `ENC_F16_CAST` float-cast branches are pruned in favor of integer Matrix-Core limbs).
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `DisabledDtypesMask::allows_fp32`, `f64::to_bits`.
#[inline]
pub(crate) fn try_encode_t5_t6_float_cast_block64(
    raw_u64: &[u64; 64],
    vals: &[f64; 64],
    native_dtype: DtypeCode,
    native_blk_bytes: usize,
    disabled: DisabledDtypesMask,
) -> Option<QuantizedBlock64> {
    if native_dtype == DtypeCode::F64 && 256 < native_blk_bytes && disabled.allows_fp32() {
        let mut buf = Vec::with_capacity(256);
        let mut w_sum = 0.0f64;
        let mut ok = true;
        for j in 0..64 {
            let v = vals[j];
            let raw = raw_u64[j];
            if raw == 0 {
                buf.extend_from_slice(&0u32.to_le_bytes());
                continue;
            }
            if v == 0.0 {
                ok = false;
                break;
            }
            let f = v as f32;
            let rec = f as f64;
            if !rec.is_finite() || rec.to_bits() != raw {
                ok = false;
                break;
            }
            w_sum += rec;
            buf.extend_from_slice(&f.to_bits().to_le_bytes());
        }
        if ok {
            return Some(QuantizedBlock64 {
                tier: QuantTierV3::T6Fp32OrCsr,
                encoding: ENC_F32_CAST,
                elem_dtype: DtypeCode::F32,
                h64: false,
                payload: buf,
                nat_csr: Vec::new(),
                h64_csr: Vec::new(),
                w_sum: w_sum as f32,
                rel_err: 0.0,
            });
        }
    }
    None
}

/// Check in a single register pass whether all 64 raw IEEE floating-point bit patterns (`BF16`,
/// `FP16`, `FP32`, or `FP64`) are finite normal non-zero values whose biased exponent span
/// `e_max - e_min` fits within maskless `3`-bit (`<= 7`) and `4`-bit (`<= 15`) exponent-delta headers.
///
/// Used by: `encode_v3_h64_grid` and `try_encode_exp_delta_single_block64`.
/// Calls: `float_exp_delta_params`.
#[inline]
pub(crate) fn exp_delta_block64_maskless_fits(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
) -> (bool, bool) {
    let Some((e_bits, p_bits, _, max_normal_exp, _)) = float_exp_delta_params(dtype) else {
        return (false, false);
    };
    let e_mask = (1u64 << e_bits) - 1;
    let mut min_e = u32::MAX;
    let mut max_e = 0u32;
    for &raw in raw_u64 {
        if raw == 0 {
            return (false, false);
        }
        let exp = ((raw >> p_bits) & e_mask) as u32;
        if exp == 0 || exp > max_normal_exp {
            return (false, false);
        }
        min_e = min_e.min(exp);
        max_e = max_e.max(exp);
    }
    let span = max_e - min_e;
    (span <= 7, span <= 15)
}

/// Select the smaller lossless single-plane exponent-delta (`ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ`) encoding across
/// `de_bits = 3` and `de_bits = 4` for a 64-element IEEE float block.
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: `float_exp_delta_params`, `encode_exp_delta_single_with_de_bits`.
pub(crate) fn try_encode_exp_delta_single_block64(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
    vals: &[f64; 64],
) -> Option<QuantizedBlock64> {
    let (e_bits, p_bits, w_bytes, max_normal_exp, tier_u8) = float_exp_delta_params(dtype)?;
    let e_mask = (1u64 << e_bits) - 1;
    let mut max_e = 0u32;
    for &raw in raw_u64 {
        if raw == 0 {
            continue;
        }
        let exp = ((raw >> p_bits) & e_mask) as u32;
        if exp >= 1 && exp <= max_normal_exp {
            max_e = max_e.max(exp);
        }
    }
    let e_max = if max_e == 0 { 1u32 } else { max_e };

    let mut z_cnt = 0usize;
    let mut base_esc3 = 0usize;
    let mut base_esc4 = 0usize;
    for &raw in raw_u64 {
        if raw == 0 {
            z_cnt += 1;
            continue;
        }
        let exp = ((raw >> p_bits) & e_mask) as u32;
        if exp == 0 || exp > max_normal_exp {
            base_esc3 += 1;
            base_esc4 += 1;
        } else {
            let de = e_max - exp;
            if de > 7 {
                base_esc3 += 1;
                if de > 15 {
                    base_esc4 += 1;
                }
            }
        }
    }

    let single_len = |base_esc_cnt: usize, de_bits: u32| -> usize {
        let use_zero_mask = if z_cnt == 0 {
            false
        } else {
            !(base_esc_cnt > 0 && z_cnt * w_bytes < 8)
        };
        let (zero_cnt, esc_count) = if use_zero_mask {
            (z_cnt, base_esc_cnt)
        } else {
            (0, base_esc_cnt + z_cnt)
        };
        let n_coded = 64 - zero_cnt - esc_count;
        let l_bits = (1 + de_bits + p_bits) as usize;
        4 + if use_zero_mask { 8 } else { 0 }
            + if esc_count > 0 { 8 } else { 0 }
            + (n_coded * l_bits).div_ceil(8)
            + esc_count * w_bytes
    };
    let len3 = single_len(base_esc3, 3);
    let len4 = single_len(base_esc4, 4);
    let cap = 64 * w_bytes;
    let chosen_de = match (len3 < cap, len4 < cap) {
        (true, true) => {
            if len3 <= len4 {
                3
            } else {
                4
            }
        }
        (true, false) => 3,
        (false, true) => 4,
        (false, false) => return None,
    };
    let body = encode_exp_delta_single_with_de_bits(dtype, raw_u64, chosen_de, false)?;
    debug_assert_eq!(body.len(), if chosen_de == 3 { len3 } else { len4 });
    let tier = QuantTierV3::from_u8(tier_u8)?;
    let w_sum: f64 = vals.iter().copied().filter(|v| v.is_finite()).sum();
    Some(QuantizedBlock64 {
        tier,
        encoding: ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
        elem_dtype: dtype,
        h64: false,
        payload: body,
        nat_csr: Vec::new(),
        h64_csr: Vec::new(),
        w_sum: w_sum as f32,
        rel_err: 0.0,
    })
}

/// Encode a 64-element discrete `I8` or `U8` block losslessly as `min_v + delta[j]` using `4..=7`
/// bits per element (`<= 58` bytes `< 64` native bytes) whenever `max_v - min_v < 128`.
///
/// Used by: `encode_v3_h64_grid`.
/// Calls: None.
fn try_encode_compact_int8_block64(
    dtype: DtypeCode,
    raw_u64: &[u64; 64],
    allow_4bit: bool,
) -> Option<(u8, Vec<u8>)> {
    if !matches!(dtype, DtypeCode::I8 | DtypeCode::U8) {
        return None;
    }
    let mut min_v = i32::MAX;
    let mut max_v = i32::MIN;
    let mut vals = [0i32; 64];
    for j in 0..64 {
        let v = if dtype == DtypeCode::I8 {
            (raw_u64[j] as u8 as i8) as i32
        } else {
            (raw_u64[j] as u8) as i32
        };
        vals[j] = v;
        min_v = min_v.min(v);
        max_v = max_v.max(v);
    }
    let span = max_v - min_v;
    let bits: usize = if span < 16 && allow_4bit {
        4
    } else if span < 32 {
        5
    } else if span < 64 {
        6
    } else if span < 128 {
        7
    } else {
        return None;
    };
    let packed_len = (64 * bits).div_ceil(8);
    let mut out = vec![0u8; 2 + packed_len];
    out[0] = bits as u8;
    out[1] = min_v as i8 as u8;
    for j in 0..64 {
        let delta = (vals[j] - min_v) as u32;
        let bit_pos = j * bits;
        let byte_idx = 2 + (bit_pos >> 3);
        let bit_off = bit_pos & 7;
        let w = delta << bit_off;
        out[byte_idx] |= (w & 0xFF) as u8;
        if bit_off + bits > 8 {
            out[byte_idx + 1] |= ((w >> 8) & 0xFF) as u8;
        }
    }
    Some((ENC_COMPACT_DELTA_INT8, out))
}

/// Decode a `4..=7`-bit `ENC_COMPACT_DELTA_INT8` 64-element block (with optional power-of-two shift)
/// into `f64` values.
///
/// Used by: `decode_block64_values` and `decode_block64_into`.
/// Calls: `f64::powi`.
fn decode_compact_int8_values_f64(
    dtype: DtypeCode,
    edtype: DtypeCode,
    body: &[u8],
) -> Result<[f64; 64], String> {
    if body.len() < 2 {
        return Err("truncated compact int8 block64".to_string());
    }
    let has_shift = (body[0] & 0x80) != 0;
    let bits = (body[0] & 0x7F) as usize;
    if !(4..=7).contains(&bits) {
        return Err(format!("invalid compact int8 bits {}", bits));
    }
    let hdr_len = if has_shift { 3 } else { 2 };
    let packed_len = (64 * bits).div_ceil(8);
    if body.len() != hdr_len + packed_len {
        return Err("compact int8 length mismatch".to_string());
    }
    let signed_i8 = has_shift || dtype == DtypeCode::I8 || edtype == DtypeCode::I8;
    let base_v = if signed_i8 {
        (body[1] as i8) as i32
    } else {
        body[1] as i32
    };
    let scale = if has_shift {
        let sh = (body[2] as i8) as i32;
        2.0_f64.powi(sh)
    } else {
        1.0f64
    };
    let mask = (1u32 << bits) - 1;
    let mut out = [0.0f64; 64];
    for j in 0..64 {
        let bit_pos = j * bits;
        let byte_idx = hdr_len + (bit_pos >> 3);
        let bit_off = bit_pos & 7;
        let mut w = body[byte_idx] as u32;
        if bit_off + bits > 8 && byte_idx + 1 < body.len() {
            w |= (body[byte_idx + 1] as u32) << 8;
        }
        let delta = ((w >> bit_off) & mask) as i32;
        let raw_u8 = (base_v + delta) as u8;
        let q = if signed_i8 {
            (raw_u8 as i8) as f64
        } else {
            raw_u8 as f64
        };
        out[j] = q * scale;
    }
    Ok(out)
}

/// Decode an unshifted `4..=7`-bit `ENC_COMPACT_DELTA_INT8` 64-element discrete `I8`/`U8` block
/// directly into raw byte bit patterns (`[u64; 64]`).
///
/// Used by: `decode_block64_into`.
/// Calls: None.
fn decode_compact_int8_block64(dtype: DtypeCode, body: &[u8]) -> Result<[u64; 64], String> {
    if body.len() < 2 {
        return Err("truncated compact int8 block64".to_string());
    }
    if (body[0] & 0x80) != 0 {
        return Err("shifted compact int8 requires float value decode".to_string());
    }
    let bits = body[0] as usize;
    if !(4..=7).contains(&bits) {
        return Err(format!("invalid compact int8 bits {}", bits));
    }
    let packed_len = (64 * bits).div_ceil(8);
    if body.len() != 2 + packed_len {
        return Err("compact int8 length mismatch".to_string());
    }
    let base_v = if dtype == DtypeCode::I8 {
        (body[1] as i8) as i32
    } else {
        body[1] as i32
    };
    let mask = (1u32 << bits) - 1;
    let mut out = [0u64; 64];
    for j in 0..64 {
        let bit_pos = j * bits;
        let byte_idx = 2 + (bit_pos >> 3);
        let bit_off = bit_pos & 7;
        let mut w = body[byte_idx] as u32;
        if bit_off + bits > 8 && byte_idx + 1 < body.len() {
            w |= (body[byte_idx + 1] as u32) << 8;
        }
        let delta = ((w >> bit_off) & mask) as i32;
        out[j] = ((base_v + delta) as u8) as u64;
    }
    Ok(out)
}

// ============================================================================
// Stage 4: Version 0.3 `CODEC_BITLOCK_V3` Top-Level Cascade Selector & Decoders
// ============================================================================

/// Enforce the strict tensor-boundary compression gate `payload.len() < native_bytes` on `enc`:
/// whenever a non-passthrough candidate fails to shrink `native_bytes`, convert it cleanly into a
/// verbatim `Passthrough` descriptor (`passthrough_preferred = true`, selecting native `Passthrough`
/// on unscaled floating-point weights or `1.0x RawMc` on companion-scaled weights).
///
/// Mathematical exactness: Preserves bit-identical weights (`work_buf`) and companion flags while
/// guaranteeing `stored_bytes < native_bytes` for every accepted compressed tensor (`Rule #1`).
/// Return the encoded byte acceptance ceiling for `swizzled` payloads (`native_bytes + 4096`
/// when `allow_companion_preswizzle` permits `1.0x` pre-swizzling of sub-16-bit/INT8 companion-scaled
/// `LinearWeight2D` projections within shard float-headroom, otherwise strict `< native_bytes`).
#[inline]
fn companion_preswizzle_cap(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    native_bytes: usize,
) -> usize {
    if spec.allow_companion_preswizzle
        && eff_mode != AccuracyMode::StrictBitwise
        && spec.role == TensorRole::LinearWeight2D
        && (spec.companion_flags & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS)) != 0
        && matches!(
            spec.native_dtype,
            DtypeCode::U4 | DtypeCode::I4 | DtypeCode::Nvfp4 | DtypeCode::I8
        )
    {
        native_bytes.saturating_add(4096)
    } else {
        native_bytes
    }
}

///
/// Used by: `encode_bitlock_v3` and `encode_v3_h64_grid`.
/// Calls: `assemble_v3_passthrough`, `total_elems_u32`, `RuntimeIntPrecisionTier::select`,
/// `QuantTierV3Stats::to_legacy_stats`, `companion_preswizzle_cap`.
#[inline]
fn enforce_tensor_boundary_shrink_gate(
    enc: BitLockV3Encoded,
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    native_bytes: usize,
    total_elems: usize,
) -> BitLockV3Encoded {
    let cap = companion_preswizzle_cap(spec, eff_mode, native_bytes);
    if enc.passthrough_preferred || enc.payload.len() < cap {
        return enc;
    }
    let dtype = spec.native_dtype;
    let payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(total_elems));
    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;
    stats.stored_bytes = native_bytes as u64;
    stats.record_block(
        QuantTierV3::T7Fp64OrPassthrough,
        total_elems as u64,
        native_bytes as u64,
        false,
    );
    let mut desc_flags = spec.companion_flags | DESC_FLAG_IS_PASSTHROUGH;
    if dtype.is_packed_4bit() && spec.optional_scales_bytes.is_some() {
        desc_flags |= DESC_FLAG_HAS_SCALE;
    }
    if spec.bitwise_strict {
        desc_flags |= DESC_FLAG_STRICT;
    }
    if spec.tied_embed_lm_head {
        desc_flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
    }
    if (spec.post_scale_f32 - 1.0).abs() > 0.0 {
        desc_flags |= DESC_FLAG_HAS_POST_SCALE;
    }
    if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
        desc_flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
    }
    let desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: spec.role as u8,
        native_dtype: dtype as u8,
        transform_kind: TransformKind::None as u8,
        encoding_variant: EncodingVariant::Passthrough as u8,
        accuracy_mode: eff_mode as u8,
        residency_hint: ResidencyHint::Passthrough as u8,
        flags: desc_flags,
        tier_mask: 1 << 7,
        basis_flags: BasisFlags::Natural as u8,
        dispersion_mod_b: spec.dispersion_mod_b,
        m_rows: enc.desc.m_rows,
        k_cols: enc.desc.k_cols,
        num_experts: enc.desc.num_experts,
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: spec.sign_seed_u64,
        tensor_scale_secondary: spec.tensor_scale_secondary,
        post_scale_f32: spec.post_scale_f32,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred: true,
        plane_a_bytes_est: native_bytes as u64,
    }
}

/// Encode any `.safetensors` tensor or streaming chunk across all data-type families into a
/// strictly `0.0`-ULP lossless Version 0.3 multi-plane payload and `64`-byte `TensorRuntimeDesc`.
///
/// Mathematical exactness:
/// 1. Mandatory-exact tensor roles (`NormScaleBias1D`, `MetadataOrIndex`) and `bitwise_strict == true`
///    force `AccuracyMode::StrictBitwise`; all active modes are `0.0`-ULP lossless.
/// 2. `EmbedOrTiedLmHead` (`k_cols >= 64`, `k_cols % 64 == 0`) routes into `encode_v3_h64_grid`
///    (two-plane `ExactFunnel` when tied/`lm_head`, or direct `O(1)` row-indexed layout when untied).
/// 3. All `2D`/`3D` Matrix-Core projection roles (`LinearWeight2D`, `MoeExpert3D`, `MoeRouterGate`,
///    including unaligned `(m_rows, k_cols)` zero-padded offline to `[16 x 64]`) route into
///    `encode_v3_swizzled_wave32_grid` (`BF16` `subfmt 22`, `FP16` `subfmt 23`, `FP32` `subfmt 24`,
///    `FP8` `subfmt 25`, and higher-`TOPS` integer tiers), enforcing `payload.len() < native_bytes`
///    at the tensor boundary and returning `passthrough_preferred = true` (verbatim `Passthrough` or
///    `1.0x RawMc` on companion-scaled tensors) whenever bytes cannot shrink.
///
/// Used by: `crate::packaging`, `crate::tops_cascade`, `crate::runtime`, `crate::verification`, and `engine/tests/`.
/// Calls: `DtypeCode::{is_packed_4bit, elem_byte_width}`, `TensorRole::{is_mandatory_exact_keep, is_matrix_core_2d3d}`,
/// `canonical_neg_zero_flush`, `encode_v3_swizzled_wave32_grid`, `encode_v3_h64_grid`, `encode_v3_block16_path`,
/// `enforce_tensor_boundary_shrink_gate`.
pub fn encode_bitlock_v3(spec: &BitLockV3EncodeSpec, raw_bytes: &[u8]) -> Result<BitLockV3Encoded, String> {
    let native_bytes = raw_bytes.len();
    let dtype = spec.native_dtype;
    let total_elems: usize = if dtype.is_packed_4bit() {
        native_bytes * 2
    } else {
        let w = dtype.elem_byte_width();
        if native_bytes % w != 0 {
            return Err(format!(
                "raw_bytes len {} not divisible by elem width {} for {:?}",
                native_bytes, w, dtype
            ));
        }
        native_bytes / w
    };

    let single_m_rows = spec.m_rows.max(1) as usize;
    let m_rows = single_m_rows * (spec.num_experts.max(1) as usize);
    let k_cols = if spec.k_cols > 0 {
        let kc = spec.k_cols as usize;
        if dtype.is_packed_4bit() && m_rows * kc == native_bytes && native_bytes > 0 {
            kc * 2
        } else {
            kc
        }
    } else {
        total_elems / m_rows.max(1)
    };

    let eff_mode = if spec.bitwise_strict || spec.role.is_mandatory_exact_keep() {
        AccuracyMode::StrictBitwise
    } else {
        spec.accuracy_mode
    };

    let mut work_buf = raw_bytes.to_vec();
    if !spec.bitwise_strict {
        canonical_neg_zero_flush(dtype, &mut work_buf);
    }

    let can_swizzled_dtype = matches!(
        dtype,
        DtypeCode::BF16
            | DtypeCode::F16
            | DtypeCode::F32
            | DtypeCode::F64
            | DtypeCode::F8E4M3
            | DtypeCode::F8E5M2
            | DtypeCode::I8
            | DtypeCode::U8
            | DtypeCode::I4
            | DtypeCode::U4
            | DtypeCode::Nvfp4
    );
    let can_grid64 = !spec.role.is_mandatory_exact_keep()
        && can_swizzled_dtype
        && k_cols >= 64
        && k_cols % 64 == 0
        && total_elems == m_rows * k_cols
        && total_elems >= 64;

    if spec.role == TensorRole::EmbedOrTiedLmHead
        && !can_grid64
        && dtype == DtypeCode::BF16
        && ((!spec.bitwise_strict && eff_mode != AccuracyMode::StrictBitwise)
            || spec.prefer_bf16_two_plane_funnel)
        && m_rows >= 16
        && k_cols >= 1
        && total_elems == m_rows * k_cols
        && m_rows.div_ceil(16) * k_cols.div_ceil(64) >= 16
        && spec.disabled_dtypes.allows_bf16()
        && spec.disabled_dtypes.allows_int8()
    {
        let swiz_res = enforce_tensor_boundary_shrink_gate(
            encode_v3_swizzled_wave32_grid(
                spec,
                eff_mode,
                &work_buf,
                raw_bytes,
                m_rows,
                k_cols,
            )?,
            spec,
            eff_mode,
            &work_buf,
            native_bytes,
            total_elems,
        );
        if (!swiz_res.passthrough_preferred && swiz_res.payload.len() < native_bytes)
            || spec.prefer_bf16_two_plane_funnel
        {
            return Ok(swiz_res);
        }
    }

    if spec.role == TensorRole::EmbedOrTiedLmHead && can_grid64 {
        let res = enforce_tensor_boundary_shrink_gate(
            encode_v3_h64_grid(spec, eff_mode, &work_buf, raw_bytes, m_rows, k_cols, true)?,
            spec,
            eff_mode,
            &work_buf,
            native_bytes,
            total_elems,
        );
        if !res.passthrough_preferred && res.payload.len() < native_bytes {
            return Ok(res);
        }
        let allow_b16_fallback = dtype == DtypeCode::F64
            || (dtype == DtypeCode::U4
                && (spec.companion_flags & (DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_SCALE)) == 0);
        if allow_b16_fallback {
            let b16 = enforce_tensor_boundary_shrink_gate(
                encode_v3_block16_path(
                    spec,
                    AccuracyMode::StrictBitwise,
                    &work_buf,
                    raw_bytes,
                    total_elems,
                    single_m_rows,
                    k_cols,
                )?,
                spec,
                AccuracyMode::StrictBitwise,
                &work_buf,
                native_bytes,
                total_elems,
            );
            if !b16.passthrough_preferred && b16.payload.len() < native_bytes {
                return Ok(b16);
            }
        }
        return Ok(res);
    }

    let explicit_k16 = matches!(spec.transform_kind, Some(TransformKind::Kronecker16C4xC4));
    let can_linear_funnel_grid64 = !spec.prefer_bf16_two_plane_funnel
        && spec.role == TensorRole::LinearWeight2D
        && spec.enable_exact_funnel
        && eff_mode != AccuracyMode::StrictBitwise
        && ((spec.companion_flags
            & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
            == 0)
        && m_rows >= 256
        && m_rows % 16 == 0
        && can_grid64
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        )
        && (spec.disabled_dtypes.allows_dtype_code(dtype)
            || (dtype != DtypeCode::F64
                && k_cols >= 64
                && k_cols % 64 == 0
                && (spec.disabled_dtypes.allows_int8()
                    || spec.disabled_dtypes.allows_dense_int4()
                    || spec.disabled_dtypes.allows_sparse_int4())));
    let mut tried_swizzled = false;
    let mut swiz_passthrough_fallback: Option<BitLockV3Encoded> = None;
    if spec.role.is_matrix_core_2d3d()
        && can_swizzled_dtype
        && !explicit_k16
        && !can_linear_funnel_grid64
        && m_rows >= 1
        && k_cols > 1
        && total_elems == m_rows * k_cols
        && (spec.num_experts <= 1 || single_m_rows % 16 == 0)
    {
        tried_swizzled = true;
        let swiz = enforce_tensor_boundary_shrink_gate(
            encode_v3_swizzled_wave32_grid(
                spec,
                eff_mode,
                &work_buf,
                raw_bytes,
                m_rows,
                k_cols,
            )?,
            spec,
            eff_mode,
            &work_buf,
            native_bytes,
            total_elems,
        );
        let swiz_cap = companion_preswizzle_cap(spec, eff_mode, native_bytes);
        if !swiz.passthrough_preferred && swiz.payload.len() < swiz_cap {
            return Ok(swiz);
        }
        // `2D`/`3D` Matrix-Core projections on `BF16`, `FP16`, `FP32`, and `NVFP4` (`k_cols >= 64`)
        // return `swiz` (`Passthrough` for normal `hipBLASLt` execution, or `1.0x RawMc` when
        // companion-scaled) directly rather than falling through to per-block float exponent-delta,
        // while `INT8`/`FP8`/`INT4` and `< 64`-column structured-sparse boundary shapes remain
        // eligible for pure-integer (`T1`/`T2`/`ENC_COMPACT_DELTA_INT8`) block compression.
        let keep_swiz_passthrough = ((spec.companion_flags
            & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
            != 0
            && dtype != DtypeCode::F64)
            || (matches!(
                dtype,
                DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::Nvfp4
            ) && k_cols >= 64);
        if keep_swiz_passthrough {
            return Ok(swiz);
        }
        swiz_passthrough_fallback = Some(swiz);
    }

    if can_grid64 && m_rows >= 16 && m_rows % 16 == 0 && !explicit_k16 {
        let res = enforce_tensor_boundary_shrink_gate(
            encode_v3_h64_grid(
                spec,
                eff_mode,
                &work_buf,
                raw_bytes,
                m_rows,
                k_cols,
                !tried_swizzled,
            )?,
            spec,
            eff_mode,
            &work_buf,
            native_bytes,
            total_elems,
        );
        if !res.passthrough_preferred && res.payload.len() < native_bytes {
            return Ok(res);
        }
        let allow_b16_fallback = dtype == DtypeCode::F64
            || (dtype == DtypeCode::U4
                && (spec.companion_flags & (DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_SCALE)) == 0);
        if allow_b16_fallback {
            let b16 = enforce_tensor_boundary_shrink_gate(
                encode_v3_block16_path(
                    spec,
                    AccuracyMode::StrictBitwise,
                    &work_buf,
                    raw_bytes,
                    total_elems,
                    single_m_rows,
                    k_cols,
                )?,
                spec,
                AccuracyMode::StrictBitwise,
                &work_buf,
                native_bytes,
                total_elems,
            );
            if !b16.passthrough_preferred && b16.payload.len() < native_bytes {
                return Ok(b16);
            }
        }
        return Ok(swiz_passthrough_fallback.unwrap_or(res));
    }

    let b16 = enforce_tensor_boundary_shrink_gate(
        encode_v3_block16_path(
            spec,
            eff_mode,
            &work_buf,
            raw_bytes,
            total_elems,
            single_m_rows,
            k_cols,
        )?,
        spec,
        eff_mode,
        &work_buf,
        native_bytes,
        total_elems,
    );
    if can_grid64
        && !explicit_k16
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        )
        && (b16.passthrough_preferred || b16.payload.len() * 100 >= native_bytes * 97)
    {
        let b64 = enforce_tensor_boundary_shrink_gate(
            encode_v3_h64_grid(
                spec,
                eff_mode,
                &work_buf,
                raw_bytes,
                m_rows,
                k_cols,
                !tried_swizzled,
            )?,
            spec,
            eff_mode,
            &work_buf,
            native_bytes,
            total_elems,
        );
        if !b64.passthrough_preferred
            && b64.payload.len() < native_bytes
            && (b16.passthrough_preferred || b64.payload.len() < b16.payload.len())
        {
            return Ok(b64);
        }
    }
    Ok(b16)
}

/// Encode a 64-column-aligned matrix `[m_rows, k_cols]` (`k_cols % 64 == 0`) via two-plane `ExactFunnel`
/// (`EmbedOrTiedLmHead`), `[16 x 64]` Wave32 Structure-of-Arrays Matrix-Core tiles (`m_rows % 16 == 0`),
/// or indexed 64-element natural/`H_64` tier planes.
///
/// Used by: `encode_bitlock_v3` and `crate::codec::swizzled_matrix_tiles::tests`.
/// Calls: `try_encode_v3_two_plane_funnel_grid`, `encode_v3_swizzled_wave32_grid`,
/// `try_encode_t1_sparse2of4_block64`, `try_encode_compact_int8_block64`,
/// `try_encode_t2_natural_int4_block64`, `try_encode_t4_natural_int8_block64`,
/// `try_encode_t5_t6_float_cast_block64`, `forward_h64_block_exact`, `try_encode_t2_h64_slice1_block64`,
/// `try_encode_exp_delta_single_block64`, `pack_indexed_tier_plane`, `assemble_v3_payload`, `assemble_v3_passthrough`,
/// `enforce_tensor_boundary_shrink_gate`.
pub(crate) fn encode_v3_h64_grid(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    orig_raw_bytes: &[u8],
    m_rows: usize,
    k_cols: usize,
    allow_swizzled: bool,
) -> Result<BitLockV3Encoded, String> {
    let dtype = spec.native_dtype;
    let native_bytes = orig_raw_bytes.len();
    let total_elems = m_rows * k_cols;
    let w_bytes = dtype.elem_byte_width();
    let native_blk_bytes = if dtype.is_packed_4bit() {
        32
    } else {
        64 * w_bytes
    };
    let num_blocks = (m_rows * k_cols) / 64;
    let blocks_per_row = k_cols / 64;

    // Evaluate two-plane `ExactFunnel`: swizzled `LPB7` `Plane-A` (`subfmt {1, 2, 4, 5, 6, 7}`) +
    // physical-tail `Plane-B` on `>= 1,024`-row untied `lm_head`, or `block64` `ENC_SPLIT3_BF16` on
    // `< 1,024`-row and `FP64` heads (`>= 1,024`-row non-`FP64` `tied_embed_lm_head` tables skip `want_funnel`
    // and route to `[16 x 64]` swizzled Wave32 tiles below so `Lsi4Embedding` runs `100%` GPU-resident
    // `O(1)` `embed_gather` and `lm_head` runs fast Matrix-Core kernels on both locked HIP and Vulkan).
    let min_funnel_m = if spec.role == TensorRole::LinearWeight2D {
        256usize
    } else {
        1024usize
    };
    let can_int_funnel = !spec.tied_embed_lm_head
        && m_rows >= min_funnel_m
        && m_rows % 16 == 0
        && k_cols >= 64
        && k_cols % 64 == 0
        && dtype != DtypeCode::F64
        && (spec.disabled_dtypes.allows_int8()
            || spec.disabled_dtypes.allows_dense_int4()
            || spec.disabled_dtypes.allows_sparse_int4());
    let want_funnel = !spec.prefer_bf16_two_plane_funnel
        && spec.role == TensorRole::EmbedOrTiedLmHead
        && spec.enable_exact_funnel
        && m_rows >= 2
        && (!spec.tied_embed_lm_head || m_rows < 1024 || dtype == DtypeCode::F64)
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        )
        && (spec.disabled_dtypes.allows_dtype_code(dtype) || can_int_funnel);
    if want_funnel {
        if let Some(funnel_enc) =
            try_encode_v3_two_plane_funnel_grid(spec, eff_mode, work_buf, m_rows, k_cols)?
        {
            if funnel_enc.payload.len() < native_bytes
                && spec
                    .disabled_dtypes
                    .validate_v3_payload(&funnel_enc.payload, dtype as u8)
                    .is_ok()
                && (dtype == DtypeCode::F64
                    || m_rows < 1024
                    || parse_gpu_exec_meta_from_payload(&funnel_enc.payload)?.is_some())
            {
                return Ok(funnel_enc);
            }
        }
    }
    // When `enable_exact_funnel` is set on `EmbedOrTiedLmHead` (`lm_head` / `embed_out` or tied
    // embedding) and two-plane `ExactFunnel` is skipped, route GPU-executable dtypes through
    // `[16 x 64]` swizzled Matrix-Core tiles (or native `Passthrough` when bytes cannot shrink).
    let mut tried_lm_swiz = false;
    if spec.role == TensorRole::EmbedOrTiedLmHead
        && spec.enable_exact_funnel
        && dtype != DtypeCode::Nf4
    {
        tried_lm_swiz = true;
        let swiz_res = enforce_tensor_boundary_shrink_gate(
            encode_v3_swizzled_wave32_grid(
                spec,
                eff_mode,
                work_buf,
                orig_raw_bytes,
                m_rows,
                k_cols,
            )?,
            spec,
            eff_mode,
            work_buf,
            native_bytes,
            total_elems,
        );
        let num_tiles = m_rows.div_ceil(16) * k_cols.div_ceil(64);
        if !swiz_res.passthrough_preferred
            || (dtype != DtypeCode::F64 && (!spec.tied_embed_lm_head || num_tiles > 8))
        {
            return Ok(swiz_res);
        }
    }

    let want_direct_o1_embed = spec.role == TensorRole::EmbedOrTiedLmHead
        && !spec.enable_exact_funnel
        && m_rows >= 2
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        )
        && spec.disabled_dtypes.allows_dtype_code(dtype);
    if want_direct_o1_embed {
        let can_try_swiz_embed = allow_swizzled
            && dtype == DtypeCode::BF16
            && ((!spec.bitwise_strict && eff_mode != AccuracyMode::StrictBitwise)
                || spec.prefer_bf16_two_plane_funnel)
            && m_rows >= 16
            && ((m_rows % 16) == 0 || m_rows.div_ceil(16) * (k_cols / 64) >= 16)
            && (k_cols % 64) == 0
            && spec.num_experts <= 1
            && spec.disabled_dtypes.allows_bf16()
            && spec.disabled_dtypes.allows_int8()
            && (spec.companion_flags
                & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
                == 0;
        if can_try_swiz_embed {
            let cand = enforce_tensor_boundary_shrink_gate(
                encode_v3_swizzled_wave32_grid(
                    spec,
                    eff_mode,
                    work_buf,
                    orig_raw_bytes,
                    m_rows,
                    k_cols,
                )?,
                spec,
                eff_mode,
                work_buf,
                native_bytes,
                total_elems,
            );
            let cand_is_bf16_two_plane_4bit = !cand.passthrough_preferred
                && parse_v3_payload_directory(&cand.payload)
                    .ok()
                    .is_some_and(|(_, ents)| {
                        ents.iter().any(|e| {
                            (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                                && v3_plane_slice(&cand.payload, e)
                                    .ok()
                                    .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                                    .is_some_and(|sh| sh.subfmt == TILE_SUBFMT_BF16_TWO_PLANE_4BIT)
                        })
                    });
            if !cand.passthrough_preferred
                && (cand_is_bf16_two_plane_4bit
                    || cand.payload.len().saturating_mul(100) < native_bytes.saturating_mul(78))
            {
                return Ok(cand);
            }
            let direct_cand =
                try_encode_v3_direct_o1_embed_grid(spec, eff_mode, work_buf, m_rows, k_cols)?
                    .filter(|e| e.payload.len() < native_bytes);
            if !cand.passthrough_preferred && cand.payload.len() < native_bytes {
                return Ok(match direct_cand {
                    Some(dir) if dir.payload.len() < cand.payload.len() => dir,
                    _ => cand,
                });
            }
            if let Some(dir) = direct_cand {
                return Ok(dir);
            }
        } else if let Some(dir) =
            try_encode_v3_direct_o1_embed_grid(spec, eff_mode, work_buf, m_rows, k_cols)?
                .filter(|e| e.payload.len() < native_bytes)
        {
            return Ok(dir);
        }
    }

    let keep_swiz_passthrough = (spec.companion_flags
        & (DESC_FLAG_HAS_SCALE | DESC_FLAG_HAS_QZEROS | DESC_FLAG_HAS_WEIGHT_SCALE_INV))
        != 0;
    let mut f64_swiz_candidate: Option<BitLockV3Encoded> = None;
    if allow_swizzled
        && !tried_lm_swiz
        && m_rows >= 16
        && m_rows % 16 == 0
        && dtype != DtypeCode::Nf4
    {
        let swiz_res = enforce_tensor_boundary_shrink_gate(
            encode_v3_swizzled_wave32_grid(
                spec,
                eff_mode,
                work_buf,
                orig_raw_bytes,
                m_rows,
                k_cols,
            )?,
            spec,
            eff_mode,
            work_buf,
            native_bytes,
            total_elems,
        );
        if spec.role == TensorRole::LinearWeight2D
            && spec.enable_exact_funnel
            && eff_mode != AccuracyMode::StrictBitwise
            && !keep_swiz_passthrough
            && m_rows >= 256
            && m_rows % 16 == 0
            && k_cols >= 64
            && k_cols % 64 == 0
            && matches!(
                dtype,
                DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
            )
            && (spec.disabled_dtypes.allows_dtype_code(dtype) || can_int_funnel)
        {
            if let Some(funnel_enc) =
                try_encode_v3_two_plane_funnel_grid(spec, eff_mode, work_buf, m_rows, k_cols)?
            {
                if funnel_enc.payload.len() < native_bytes
                    && spec
                        .disabled_dtypes
                        .validate_v3_payload(&funnel_enc.payload, dtype as u8)
                        .is_ok()
                    && parse_gpu_exec_meta_from_payload(&funnel_enc.payload)?.is_some()
                {
                    let (_fhdr, fentries) = parse_v3_payload_directory(&funnel_enc.payload)?;
                    let pa_opt = fentries.iter().find(|e| {
                        (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                            && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                            && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                    });
                    let pb_opt = fentries
                        .iter()
                        .find(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0);
                    if let (Some(pa_e), Some(_pb_e)) = (pa_opt, pb_opt) {
                        let pa_slice = v3_plane_slice(&funnel_enc.payload, pa_e)?;
                        let (pa_subfmt, pa_slices) = parse_swizzled_tile_plane_header(pa_slice)
                            .map(|sh| (sh.subfmt, sh.weight_slice_count))
                            .unwrap_or((TILE_SUBFMT_DENSE_INT8, 4));
                        let pa_peak_tops =
                            subfmt_effective_peak_tops_rdna4(pa_subfmt, pa_slices, dtype);
                        let skippable = count_voronoi_skippable_funnel_rows(
                            &funnel_enc.payload,
                            dtype,
                            eff_mode == AccuracyMode::StrictBitwise,
                            spec.downstream_alpha,
                        );
                        let surviving_rows = m_rows.saturating_sub(skippable);
                        let (single_bytes_opt, single_tops_opt) = if swiz_res.passthrough_preferred
                        {
                            (None, None)
                        } else {
                            (
                                Some(swiz_res.payload.len()),
                                Some(swiz_res.tier_stats.weighted_effective_tops().max(1.0)),
                            )
                        };
                        let beats = estimate_funnel_vs_single_roofline(
                            dtype,
                            spec.role,
                            m_rows,
                            k_cols,
                            pa_e.byte_len_u32 as usize,
                            funnel_enc.payload.len(),
                            pa_peak_tops,
                            surviving_rows,
                            single_bytes_opt,
                            single_tops_opt,
                            native_bytes,
                        );
                        if beats {
                            return Ok(funnel_enc);
                        }
                    }
                }
            }
        }
        let keep_mc_passthrough = keep_swiz_passthrough
            || (spec.role.is_matrix_core_2d3d()
                && eff_mode != AccuracyMode::StrictBitwise
                && matches!(
                    dtype,
                    DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::Nvfp4
                )
                && k_cols >= 64);
        if dtype != DtypeCode::F64 {
            if !swiz_res.passthrough_preferred || keep_mc_passthrough {
                return Ok(swiz_res);
            }
        } else if !swiz_res.passthrough_preferred || keep_swiz_passthrough {
            f64_swiz_candidate = Some(swiz_res);
        }
    }

    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;

    #[derive(Hash, PartialEq, Eq, Clone, Copy)]
    struct BucketKey {
        tier: u8,
        encoding: u8,
        elem_dtype: u8,
        h64: bool,
        fixed_len_class: u8,
    }
    let mut bucket_order: Vec<BucketKey> = Vec::new();
    let mut bucket_ids: Vec<Vec<u32>> = Vec::new();
    let mut bucket_bodies: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut bucket_strides: Vec<usize> = Vec::new();
    let mut block_w_sums: Vec<f32> = Vec::with_capacity(num_blocks);
    let mut all_h64_csr: Vec<(u32, f32)> = Vec::new();

    let mut tier_mask: u8 = 0;
    let mut any_h64 = false;
    let mut any_nat = false;
    let mut primary_variant = EncodingVariant::AutoMixed;
    let allow_exp_delta_float = spec.disabled_dtypes.allows_dtype_code(dtype)
        && (!spec.role.is_matrix_core_2d3d() || dtype == DtypeCode::F64);

    let mut can_uniform_de3 = allow_exp_delta_float;
    let mut can_uniform_de4 = allow_exp_delta_float;

    for blk in 0..num_blocks {
        let elem_base = blk * 64;
        let mut raw_u64 = [0u64; 64];
        let mut vals = [0.0f64; 64];
        let mut blk_l2_sq = 0.0f64;
        let mut all_finite = true;
        let mut all_zero = true;

        for j in 0..64 {
            let r = read_raw_elem_u64(dtype, work_buf, elem_base + j);
            raw_u64[j] = r;
            let vf = raw_elem_to_f64(dtype, r);
            vals[j] = vf;
            if !vf.is_finite() {
                all_finite = false;
                all_zero = false;
            } else if vf != 0.0 {
                all_zero = false;
                blk_l2_sq += vf * vf;
            }
        }
        let l2_norm = blk_l2_sq.sqrt();
        let tol_t1 = tolerance_for_block_tier(
            dtype,
            spec.downstream_alpha,
            l2_norm,
            QuantTierV3::T1Sparse2of4,
        );

        if all_zero && raw_u64.iter().all(|&r| r == 0) {
            can_uniform_de3 = false;
            can_uniform_de4 = false;
            tier_mask |= 1 << (QuantTierV3::T0Zero as u8);
            any_nat = true;
            stats.record_block(QuantTierV3::T0Zero, 64, 0, false);
            block_w_sums.push(0.0);
            continue;
        }

        if !all_finite {
            can_uniform_de3 = false;
            can_uniform_de4 = false;
            let mut body = Vec::with_capacity(native_blk_bytes);
            body.extend_from_slice(&work_buf[blk * native_blk_bytes..(blk + 1) * native_blk_bytes]);
            let key = BucketKey {
                tier: QuantTierV3::T7Fp64OrPassthrough as u8,
                encoding: ENC_PASSTHROUGH,
                elem_dtype: dtype as u8,
                h64: false,
                fixed_len_class: 0,
            };
            push_bucket(
                &mut bucket_order,
                &mut bucket_ids,
                &mut bucket_bodies,
                &mut bucket_strides,
                key,
                blk as u32,
                body,
            );
            tier_mask |= 1 << 7;
            any_nat = true;
            stats.record_block(
                QuantTierV3::T7Fp64OrPassthrough,
                64,
                native_blk_bytes as u64,
                false,
            );
            block_w_sums.push(0.0);
            continue;
        }

        if spec.disabled_dtypes.allows_sparse_int4() {
            if let Some(qblk) = try_encode_t1_sparse2of4_block64(
                &raw_u64,
                &vals,
                dtype,
                l2_norm,
                tol_t1,
                spec.disabled_dtypes.allows_fp4(),
            ) {
                if roofline_tier_beats_native(
                    dtype,
                    qblk.tier,
                    qblk.payload.len(),
                    native_blk_bytes,
                    0,
                ) {
                    can_uniform_de3 = false;
                    can_uniform_de4 = false;
                    let key = BucketKey {
                        tier: qblk.tier as u8,
                        encoding: qblk.encoding,
                        elem_dtype: qblk.elem_dtype as u8,
                        h64: false,
                        fixed_len_class: 0,
                    };
                    let blen = qblk.payload.len() as u64;
                    block_w_sums.push(qblk.w_sum);
                    if primary_variant == EncodingVariant::AutoMixed {
                        primary_variant = EncodingVariant::AsymAffineInt4;
                    }
                    push_bucket(
                        &mut bucket_order,
                        &mut bucket_ids,
                        &mut bucket_bodies,
                        &mut bucket_strides,
                        key,
                        blk as u32,
                        qblk.payload,
                    );
                    tier_mask |= 1 << (QuantTierV3::T1Sparse2of4 as u8);
                    any_nat = true;
                    stats.record_block(QuantTierV3::T1Sparse2of4, 64, blen, false);
                    continue;
                }
            }
        }

        if matches!(dtype, DtypeCode::I8 | DtypeCode::U8) {
            if spec.disabled_dtypes.allows_dense_int4() && 36 < native_blk_bytes {
                let mut fits_i4 = true;
                let mut q_i4 = [0i8; 64];
                let mut w_sum = 0.0f64;
                for j in 0..64 {
                    let v = if dtype == DtypeCode::I8 {
                        (raw_u64[j] as u8 as i8) as i32
                    } else {
                        (raw_u64[j] as u8) as i32
                    };
                    if !(-8..=7).contains(&v) {
                        fits_i4 = false;
                        break;
                    }
                    q_i4[j] = v as i8;
                    w_sum += v as f64;
                }
                if fits_i4 {
                    let mut body = Vec::with_capacity(36);
                    body.extend_from_slice(&1.0f32.to_bits().to_le_bytes());
                    for ch in q_i4.chunks_exact(2) {
                        body.push(((ch[0] as u8) & 0xF) | (((ch[1] as u8) & 0xF) << 4));
                    }
                    let key = BucketKey {
                        tier: QuantTierV3::T2H64Slice1OrFp4 as u8,
                        encoding: ENC_H64_SLICE1_INT4,
                        elem_dtype: DtypeCode::I4 as u8,
                        h64: false,
                        fixed_len_class: 0,
                    };
                    block_w_sums.push(w_sum as f32);
                    push_bucket(
                        &mut bucket_order,
                        &mut bucket_ids,
                        &mut bucket_bodies,
                        &mut bucket_strides,
                        key,
                        blk as u32,
                        body,
                    );
                    tier_mask |= 1 << (QuantTierV3::T2H64Slice1OrFp4 as u8);
                    any_nat = true;
                    stats.record_block(QuantTierV3::T2H64Slice1OrFp4, 64, 36, false);
                    continue;
                }
            }
            if spec.disabled_dtypes.allows_int8() {
                if let Some((enc, body)) = try_encode_compact_int8_block64(
                    dtype,
                    &raw_u64,
                    spec.disabled_dtypes.allows_dense_int4(),
                ) {
                    if body.len() < native_blk_bytes {
                        let key = BucketKey {
                            tier: QuantTierV3::T4H64DualInt4Or8Bit as u8,
                            encoding: enc,
                            elem_dtype: dtype as u8,
                            h64: false,
                            fixed_len_class: 0,
                        };
                        let blen = body.len() as u64;
                        block_w_sums.push(vals.iter().sum::<f64>() as f32);
                        push_bucket(
                            &mut bucket_order,
                            &mut bucket_ids,
                            &mut bucket_bodies,
                            &mut bucket_strides,
                            key,
                            blk as u32,
                            body,
                        );
                        tier_mask |= 1 << 4;
                        any_nat = true;
                        stats.record_block(QuantTierV3::T4H64DualInt4Or8Bit, 64, blen, false);
                        continue;
                    }
                }
            }
            let mut body = Vec::with_capacity(native_blk_bytes);
            body.extend_from_slice(&work_buf[blk * native_blk_bytes..(blk + 1) * native_blk_bytes]);
            let key = BucketKey {
                tier: QuantTierV3::T7Fp64OrPassthrough as u8,
                encoding: ENC_PASSTHROUGH,
                elem_dtype: dtype as u8,
                h64: false,
                fixed_len_class: 0,
            };
            push_bucket(
                &mut bucket_order,
                &mut bucket_ids,
                &mut bucket_bodies,
                &mut bucket_strides,
                key,
                blk as u32,
                body,
            );
            tier_mask |= 1 << 7;
            any_nat = true;
            block_w_sums.push(vals.iter().sum::<f64>() as f32);
            stats.record_block(
                QuantTierV3::T7Fp64OrPassthrough,
                64,
                native_blk_bytes as u64,
                false,
            );
            continue;
        }

        let mut chosen: Option<QuantizedBlock64> = None;

        if chosen.is_none() && spec.disabled_dtypes.allows_dense_int4() && 36 < native_blk_bytes {
            if let Some(qblk) =
                try_encode_t2_natural_int4_block64(&raw_u64, &vals, dtype, native_blk_bytes)
            {
                if roofline_tier_beats_native(
                    dtype,
                    qblk.tier,
                    qblk.payload.len(),
                    native_blk_bytes,
                    0,
                ) {
                    chosen = Some(qblk);
                }
            }
        }

        if chosen.is_none()
            && (spec.disabled_dtypes.allows_int8() || spec.disabled_dtypes.allows_dense_int4())
        {
            if let Some(qblk) = try_encode_t4_natural_int8_block64(
                &raw_u64,
                &vals,
                dtype,
                native_blk_bytes,
                spec.disabled_dtypes.allows_int8(),
                spec.disabled_dtypes.allows_dense_int4(),
            ) {
                if qblk.payload.len() < native_blk_bytes
                    && roofline_tier_beats_native(
                        dtype,
                        qblk.tier,
                        qblk.payload.len(),
                        native_blk_bytes,
                        0,
                    )
                {
                    chosen = Some(qblk);
                }
            }
        }

        if chosen.is_none() {
            if let Some(qblk) = try_encode_t5_t6_float_cast_block64(
                &raw_u64,
                &vals,
                dtype,
                native_blk_bytes,
                spec.disabled_dtypes,
            ) {
                if roofline_tier_beats_native(
                    dtype,
                    qblk.tier,
                    qblk.payload.len(),
                    native_blk_bytes,
                    0,
                ) {
                    chosen = Some(qblk);
                }
            }
        }

        if chosen.is_none()
            && eff_mode != AccuracyMode::StrictBitwise
            && matches!(spec.transform_kind, Some(TransformKind::Wht64Dyadic))
        {
            let col_blk = (blk % blocks_per_row) as u64;
            let sign_bits = block64_rademacher_signs(spec.sign_seed_u64, col_blk);
            let w_h64 = forward_h64_block_exact(dtype, &raw_u64, &vals, sign_bits);

            let tol_t2 = tolerance_for_block_tier_mode(
                eff_mode,
                dtype,
                spec.downstream_alpha,
                l2_norm,
                QuantTierV3::T2H64Slice1OrFp4,
            );
            if spec.disabled_dtypes.allows_dense_int4() {
                if let Some(qblk) =
                    try_encode_t2_h64_slice1_block64(&w_h64, l2_norm, tol_t2, true)
                {
                    if let Ok(hdec) = decode_block64_values(
                        qblk.tier as u8,
                        qblk.encoding,
                        qblk.elem_dtype,
                        &qblk.payload,
                    ) {
                        let inv = inverse_h64_block_exact(&hdec, sign_bits);
                        if (0..64).all(|j| {
                            (hdec[j] - w_h64[j]) == 0.0
                                && f64_to_nearest_raw_elem(dtype, inv[j]) == raw_u64[j]
                        }) {
                            chosen = Some(qblk);
                        }
                    }
                }
            }

            if chosen.is_none()
                && 68 < native_blk_bytes
                && (spec.disabled_dtypes.allows_dense_int4() || spec.disabled_dtypes.allows_int8())
            {
                if let Some((sc, qs)) = try_fit_exact_dyadic_f64_row64(&w_h64, -128, 127) {
                    let mut rec_h64 = [0.0f64; 64];
                    let mut ws = 0.0f64;
                    for j in 0..64 {
                        rec_h64[j] = (qs[j] as f64) * (sc as f64);
                        ws += rec_h64[j];
                    }
                    let inv = inverse_h64_block_exact(&rec_h64, sign_bits);
                    if (0..64).all(|j| f64_to_nearest_raw_elem(dtype, inv[j]) == raw_u64[j]) {
                        if spec.disabled_dtypes.allows_dense_int4() {
                            let mut qs_i8 = [0i8; 64];
                            for j in 0..64 {
                                qs_i8[j] = qs[j] as i8;
                            }
                            let (enc, payload) = pack_dual_int4_block64_body(&qs_i8, sc);
                            chosen = Some(QuantizedBlock64 {
                                tier: QuantTierV3::T4H64DualInt4Or8Bit,
                                encoding: enc,
                                elem_dtype: DtypeCode::I4,
                                h64: true,
                                payload,
                                nat_csr: Vec::new(),
                                h64_csr: Vec::new(),
                                w_sum: ws as f32,
                                rel_err: 0.0,
                            });
                        } else {
                            let mut payload = Vec::with_capacity(68);
                            payload.extend_from_slice(&sc.to_bits().to_le_bytes());
                            for j in 0..64 {
                                payload.push((qs[j] as i8) as u8);
                            }
                            chosen = Some(QuantizedBlock64 {
                                tier: QuantTierV3::T4H64DualInt4Or8Bit,
                                encoding: ENC_INT8_SCALED,
                                elem_dtype: DtypeCode::I8,
                                h64: true,
                                payload,
                                nat_csr: Vec::new(),
                                h64_csr: Vec::new(),
                                w_sum: ws as f32,
                                rel_err: 0.0,
                            });
                        }
                    }
                }
            }
        }

        if chosen.is_none() && allow_exp_delta_float {
            if can_uniform_de3 || can_uniform_de4 {
                let (f3, f4) = exp_delta_block64_maskless_fits(dtype, &raw_u64);
                can_uniform_de3 &= f3;
                can_uniform_de4 &= f4;
            }
            chosen = try_encode_exp_delta_single_block64(dtype, &raw_u64, &vals);
        } else {
            can_uniform_de3 = false;
            can_uniform_de4 = false;
        }

        if let Some(qblk) = chosen {
            let tier_u8 = qblk.tier as u8;
            tier_mask |= 1 << tier_u8;
            if qblk.h64 {
                any_h64 = true;
            } else {
                any_nat = true;
            }
            if primary_variant == EncodingVariant::AutoMixed {
                primary_variant = match qblk.encoding {
                    ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ => EncodingVariant::BitAlignedOctave2of4Clz,
                    ENC_E2M1_PAIR_SPLIT => EncodingVariant::E2M1PairSplit,
                    ENC_FINE_SLICE_2OF4 => EncodingVariant::FineSlice2of4,
                    ENC_MIXED_S4_U4 => EncodingVariant::MixedS4U4,
                    ENC_SPARSE_2OF4 | ENC_H64_SLICE1_INT4 => EncodingVariant::AsymAffineInt4,
                    _ => EncodingVariant::AutoMixed,
                };
            }
            let csr_bytes_blk = qblk.h64_csr.len() * 8;
            all_h64_csr.extend_from_slice(&qblk.h64_csr);
            block_w_sums.push(qblk.w_sum);
            let fixed_len_class =
                if dtype == DtypeCode::F16 && qblk.encoding == ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ {
                    match qblk.payload.len() {
                        116 => 1,
                        124 => 2,
                        _ => 0,
                    }
                } else {
                    0
                };
            let key = BucketKey {
                tier: tier_u8,
                encoding: qblk.encoding,
                elem_dtype: qblk.elem_dtype as u8,
                h64: qblk.h64,
                fixed_len_class,
            };
            let blen = (qblk.payload.len() + csr_bytes_blk) as u64;
            push_bucket(
                &mut bucket_order,
                &mut bucket_ids,
                &mut bucket_bodies,
                &mut bucket_strides,
                key,
                blk as u32,
                qblk.payload,
            );
            stats.record_block(qblk.tier, 64, blen, qblk.h64);
        } else {
            let mut body = Vec::with_capacity(native_blk_bytes);
            body.extend_from_slice(&work_buf[blk * native_blk_bytes..(blk + 1) * native_blk_bytes]);
            let key = BucketKey {
                tier: QuantTierV3::T7Fp64OrPassthrough as u8,
                encoding: ENC_PASSTHROUGH,
                elem_dtype: dtype as u8,
                h64: false,
                fixed_len_class: 0,
            };
            push_bucket(
                &mut bucket_order,
                &mut bucket_ids,
                &mut bucket_bodies,
                &mut bucket_strides,
                key,
                blk as u32,
                body,
            );
            tier_mask |= 1 << 7;
            any_nat = true;
            block_w_sums.push(vals.iter().sum::<f64>() as f32);
            stats.record_block(
                QuantTierV3::T7Fp64OrPassthrough,
                64,
                native_blk_bytes as u64,
                false,
            );
        }
    }

    let mut planes = Vec::new();
    let is_uniform_single = bucket_order.len() == 1
        && bucket_ids[0].len() == num_blocks
        && (tier_mask & 1) == 0
        && bucket_strides[0] > 0
        && all_h64_csr.is_empty();
    for i in 0..bucket_order.len() {
        let k = bucket_order[i];
        let mut pflags = if k.h64 { PLANE_FLAG_H64 } else { 0 };
        if k.tier == 7 && k.encoding == ENC_PASSTHROUGH {
            pflags |= PLANE_FLAG_NATIVE_REMAINDER;
        }
        if is_uniform_single {
            let mut flat = Vec::with_capacity(bucket_bodies[i].len() * bucket_strides[i]);
            for b in &bucket_bodies[i] {
                flat.extend_from_slice(b);
            }
            planes.push(PlaneBuild {
                tier_id: k.tier,
                plane_flags: pflags,
                elem_dtype: k.elem_dtype,
                encoding: k.encoding,
                elem_count: (bucket_bodies[i].len() * 64) as u32,
                data: flat,
            });
        } else {
            planes.push(pack_indexed_tier_plane(
                k.tier,
                pflags,
                k.elem_dtype,
                k.encoding,
                &bucket_ids[i],
                &bucket_bodies[i],
                bucket_strides[i],
            ));
        }
    }

    if !all_h64_csr.is_empty() {
        let use_f32_csr = spec.disabled_dtypes.allows_fp32();
        let csr_dt = if use_f32_csr {
            DtypeCode::F32
        } else {
            DtypeCode::BF16
        };
        let rec_bytes = csr_patch_record_bytes(csr_dt as u8).max(CSR_PATCH_RECORD_BYTES_DEFAULT);
        let mut cdata = Vec::with_capacity(all_h64_csr.len() * rec_bytes);
        for &(e_idx, pv) in &all_h64_csr {
            cdata.extend_from_slice(&e_idx.to_le_bytes());
            if use_f32_csr {
                cdata.extend_from_slice(&pv.to_bits().to_le_bytes());
            } else {
                let bf = f32_to_bf16_bits_rne_nan_safe(pv);
                cdata.extend_from_slice(&bf.to_le_bytes());
                cdata.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        let csr_tier = if use_f32_csr { 6 } else { 5 };
        tier_mask |= 1 << csr_tier;
        planes.push(PlaneBuild {
            tier_id: csr_tier,
            plane_flags: PLANE_FLAG_CSR_PATCH | PLANE_FLAG_H64,
            elem_dtype: csr_dt as u8,
            encoding: ENC_BLOCK_CSR_PATCH,
            elem_count: all_h64_csr.len() as u32,
            data: cdata,
        });
    }

    let mut desc_flags = spec.companion_flags;
    if spec.bitwise_strict {
        desc_flags |= DESC_FLAG_STRICT;
    }
    if spec.tied_embed_lm_head {
        desc_flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
    }
    if (spec.post_scale_f32 - 1.0).abs() > 0.0 {
        desc_flags |= DESC_FLAG_HAS_POST_SCALE;
    }
    if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
        desc_flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
    }

    if any_h64 {
        planes.push(PlaneBuild {
            tier_id: PLANE_TIER_SIGN_MASK,
            plane_flags: PLANE_FLAG_SIDEBAND,
            elem_dtype: DtypeCode::U32 as u8,
            encoding: ENC_SIGN_MASK,
            elem_count: blocks_per_row as u32,
            data: spec.sign_seed_u64.to_le_bytes().to_vec(),
        });
        if spec.sign_seed_u64 != 0 {
            desc_flags |= DESC_FLAG_HAS_SIGN_MASK;
        }
    }

    let need_wsum = (spec.companion_flags & DESC_FLAG_HAS_QZEROS) != 0;
    let core_len_with_sig = 8
        + planes.len() * 16
        + planes
            .iter()
            .map(|p| p.data.len() + pad8(p.data.len()))
            .sum::<usize>();
    let wsum_bytes = block_w_sums.len() * 4;
    if need_wsum && core_len_with_sig + 16 + wsum_bytes < native_bytes {
        let mut data = Vec::with_capacity(wsum_bytes);
        for &ws in &block_w_sums {
            data.extend_from_slice(&ws.to_bits().to_le_bytes());
        }
        planes.push(PlaneBuild {
            tier_id: PLANE_TIER_W_SUM,
            plane_flags: PLANE_FLAG_SIDEBAND,
            elem_dtype: DtypeCode::F32 as u8,
            encoding: ENC_STATIC_W_SUM,
            elem_count: block_w_sums.len() as u32,
            data,
        });
        desc_flags |= DESC_FLAG_HAS_W_SUM;
    }

    let uniform_tag = if is_uniform_single {
        (bucket_order[0].tier as u16) << 4
    } else {
        0x0002
    };
    let mut payload = assemble_v3_payload(64, uniform_tag, planes);

    if allow_exp_delta_float && (can_uniform_de3 || can_uniform_de4) && !need_wsum && !any_h64 {
        let chosen_de = if can_uniform_de3 { 3u32 } else { 4u32 };
        if let Some((_, p_bits, _, _, float_tier_u8)) = float_exp_delta_params(dtype) {
            let fixed_stride = 4 + (64 * (1 + chosen_de + p_bits) as usize).div_ceil(8);
            let est_flat_len = 24 + num_blocks * fixed_stride + pad8(num_blocks * fixed_stride);
            if est_flat_len < payload.len() && est_flat_len < native_bytes {
                let mut flat = Vec::with_capacity(num_blocks * fixed_stride);
                let mut ok = true;
                for blk in 0..num_blocks {
                    let base = blk * 64;
                    let mut raw_u64 = [0u64; 64];
                    for j in 0..64 {
                        raw_u64[j] = read_raw_elem_u64(dtype, work_buf, base + j);
                    }
                    if let Some(b) =
                        encode_exp_delta_single_with_de_bits(dtype, &raw_u64, chosen_de, true)
                    {
                        flat.extend_from_slice(&b);
                    } else {
                        ok = false;
                        break;
                    }
                }
                if ok {
                    let flat_plane = PlaneBuild {
                        tier_id: float_tier_u8,
                        plane_flags: 0,
                        elem_dtype: dtype as u8,
                        encoding: ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ,
                        elem_count: (num_blocks * 64) as u32,
                        data: flat,
                    };
                    let flat_payload =
                        assemble_v3_payload(64, (float_tier_u8 as u16) << 4, vec![flat_plane]);
                    if flat_payload.len() < payload.len() {
                        payload = flat_payload;
                        if let Some(ft) = QuantTierV3::from_u8(float_tier_u8) {
                            stats = QuantTierV3Stats::default();
                            stats.native_bytes = native_bytes as u64;
                            for _ in 0..num_blocks {
                                stats.record_block(ft, 64, fixed_stride as u64, false);
                            }
                            tier_mask = 1 << float_tier_u8;
                            primary_variant = EncodingVariant::BitAlignedOctave2of4Clz;
                        }
                    }
                }
            }
        }
    }

    let mut passthrough_preferred = payload.len() >= native_bytes;

    if passthrough_preferred {
        payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(m_rows * k_cols));
        if payload.len() > native_bytes {
            passthrough_preferred = true;
        }
        stats = QuantTierV3Stats::default();
        stats.native_bytes = native_bytes as u64;
        stats.stored_bytes = native_bytes as u64;
        stats.record_block(
            QuantTierV3::T7Fp64OrPassthrough,
            (m_rows * k_cols) as u64,
            native_bytes as u64,
            false,
        );
        tier_mask = 1 << 7;
        desc_flags |= DESC_FLAG_IS_PASSTHROUGH;
        primary_variant = EncodingVariant::Passthrough;
    } else {
        stats.stored_bytes = payload.len() as u64;
    }

    let basis_flags = if any_h64 && any_nat {
        BasisFlags::Mixed
    } else if any_h64 {
        BasisFlags::H64
    } else {
        BasisFlags::Natural
    };
    let transform_kind = if any_h64 {
        spec.transform_kind.unwrap_or(TransformKind::Wht64Dyadic)
    } else {
        TransformKind::None
    };

    let mut desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: spec.role as u8,
        native_dtype: dtype as u8,
        transform_kind: transform_kind as u8,
        encoding_variant: primary_variant as u8,
        accuracy_mode: eff_mode as u8,
        residency_hint: if passthrough_preferred {
            ResidencyHint::Passthrough as u8
        } else {
            ResidencyHint::Auto as u8
        },
        flags: desc_flags,
        tier_mask,
        basis_flags: basis_flags as u8,
        dispersion_mod_b: spec.dispersion_mod_b,
        m_rows: spec.m_rows.max(1),
        k_cols: k_cols as u32,
        num_experts: spec.num_experts.max(1),
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: spec.sign_seed_u64,
        tensor_scale_secondary: spec.tensor_scale_secondary,
        post_scale_f32: spec.post_scale_f32,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };

    if !passthrough_preferred && dtype != DtypeCode::F64 {
        let meta_cap = if native_bytes >= 4096 {
            native_bytes.saturating_sub(320).max(native_bytes * 7 / 8)
        } else {
            native_bytes
        };
        if let Some(with_meta) = try_attach_gpu_exec_meta_to_payload(
            &payload,
            &desc,
            spec.activation_dtype,
            m_rows,
            k_cols,
            meta_cap,
            false,
            &GpuExecMetaExtraInputs::default(),
        )? {
            payload = with_meta;
            stats.stored_bytes = payload.len() as u64;
            desc.planes_byte_len = payload.len() as u64;
        }
    }

    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    let pa_est = if passthrough_preferred {
        native_bytes as u64
    } else {
        payload.len() as u64
    };
    if let Some(swiz) = f64_swiz_candidate {
        if (!swiz.passthrough_preferred
            && (passthrough_preferred || swiz.payload.len() <= payload.len()))
            || (passthrough_preferred && keep_swiz_passthrough)
        {
            return Ok(swiz);
        }
    }
    Ok(BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred,
        plane_a_bytes_est: pa_est,
    })
}

/// Plane bucket key `(tier, encoding, elem_dtype)` for 16-element `CODEC_BITLOCK_V3` encoders.
///
/// Used by: `build_block16_planes`, `encode_v3_float_block16_filtered`, `encode_v3_int_block16`.
/// Calls: None.
#[derive(Hash, PartialEq, Eq, Clone, Copy)]
struct Block16Key {
    tier: u8,
    encoding: u8,
    elem_dtype: u8,
    h64: bool,
}

impl Block16Key {
    /// Construct a natural-domain (`h64 = false`) 16-element block bucket key.
    /// Used by: `encode_v3_float_block16_filtered` and `encode_v3_int_block16`.
    /// Calls: None.
    #[inline]
    const fn nat(tier: u8, encoding: u8, elem_dtype: u8) -> Self {
        Self {
            tier,
            encoding,
            elem_dtype,
            h64: false,
        }
    }
}

/// Convert grouped 16-element block buckets into flat uniform or indexed `PlaneBuild` descriptors.
///
/// Used by: `encode_v3_float_block16_filtered` and `encode_v3_int_block16`.
/// Calls: `total_elems_u32`, `pack_indexed_tier_plane`.
fn build_block16_planes(
    keys: &[Block16Key],
    ids: &[Vec<u32>],
    bodies: &mut [Vec<Vec<u8>>],
    strides: &mut [usize],
    num_blocks: usize,
    total_elems: usize,
    tier_mask: u8,
) -> Vec<PlaneBuild> {
    let mut planes = Vec::with_capacity(keys.len());
    let is_uniform_single = keys.len() == 1 && (tier_mask & 1) == 0;
    for i in 0..keys.len() {
        let k = keys[i];
        let mut pflags = if k.h64 { PLANE_FLAG_H64 } else { 0 };
        if k.tier == 7 && k.encoding == ENC_PASSTHROUGH {
            pflags |= PLANE_FLAG_NATIVE_REMAINDER;
        }
        if k.tier == 1
            && k.encoding == ENC_SPARSE_2OF4
            && total_elems % 16 == 0
            && strides[i] == 0
        {
            for b in &mut bodies[i] {
                if b.len() < 9 {
                    b.resize(9, 0);
                }
            }
            strides[i] = 9;
        }
        if is_uniform_single
            && ids[i].len() == num_blocks
            && strides[i] > 0
            && total_elems % 16 == 0
        {
            let mut flat = Vec::with_capacity(num_blocks * strides[i]);
            for b in &bodies[i] {
                flat.extend_from_slice(b);
            }
            planes.push(PlaneBuild {
                tier_id: k.tier,
                plane_flags: pflags,
                elem_dtype: k.elem_dtype,
                encoding: k.encoding,
                elem_count: total_elems_u32(total_elems),
                data: flat,
            });
        } else {
            planes.push(pack_indexed_tier_plane(
                k.tier,
                pflags,
                k.elem_dtype,
                k.encoding,
                &ids[i],
                &bodies[i],
                strides[i],
            ));
        }
    }
    planes
}

/// Exact `16`-element block cascade for 1D/unaligned tensors, mandatory-exact roles, and packed 4-bit
/// (`NVFP4`, `NF4`, `I4`, `U4`) inputs, honoring every flag in `DisabledDtypesMask`.
///
/// Used by: `encode_bitlock_v3`.
/// Calls: `read_raw_elem_u64`, `encode_4bit_sparse_block16`, `pack_indexed_tier_plane`,
/// `assemble_v3_payload`, `assemble_v3_passthrough`, `estimate_v3_plane_a_bytes`, `encode_cascade_chunk`,
/// `encode_v3_float_block16_filtered`, `encode_v3_int_block16`.
fn encode_v3_block16_path(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    orig_raw_bytes: &[u8],
    total_elems: usize,
    m_rows: usize,
    k_cols: usize,
) -> Result<BitLockV3Encoded, String> {
    let dtype = spec.native_dtype;
    let native_bytes = orig_raw_bytes.len();
    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;

    let mut desc_flags = spec.companion_flags;
    if spec.bitwise_strict {
        desc_flags |= DESC_FLAG_STRICT;
    }
    if spec.tied_embed_lm_head {
        desc_flags |= DESC_FLAG_TIED_EMBED_LM_HEAD;
    }
    if (spec.post_scale_f32 - 1.0).abs() > 0.0 {
        desc_flags |= DESC_FLAG_HAS_POST_SCALE;
    }
    if RuntimeIntPrecisionTier::select(dtype as u8, spec.activation_dtype).uses_bfp24() {
        desc_flags |= DESC_FLAG_USE_24BIT_ACT_LOW;
    }

    if dtype.is_packed_4bit() {
        let mut planes = Vec::new();
        let num_blocks = total_elems.div_ceil(16);
        let mut tier_mask: u8 = 0;
        let mut can_emit_compressed = false;

        let mut sparse_ids = Vec::new();
        let mut sparse_bodies = Vec::new();
        let mut dense_ids = Vec::new();
        let mut dense_bodies = Vec::new();
        let mut rem_ids = Vec::new();
        let mut rem_bodies = Vec::new();

        for blk in 0..num_blocks {
            let base = blk * 16;
            let valid = (total_elems - base).min(16);
            let native_blk_u8 = valid.div_ceil(2);
            let mut nibs = [0u8; 16];
            for j in 0..valid {
                nibs[j] = read_raw_elem_u64(dtype, work_buf, base + j) as u8;
            }
            if nibs[..valid].iter().all(|&n| n == 0) {
                tier_mask |= 1 << 0;
                stats.record_block(QuantTierV3::T0Zero, valid as u64, 0, false);
                can_emit_compressed = true;
                continue;
            }
            let allow_t1 = spec.disabled_dtypes.allows_sparse_int4()
                && (!matches!(dtype, DtypeCode::Nvfp4 | DtypeCode::Nf4)
                    || spec.disabled_dtypes.allows_fp4());
            if allow_t1 {
                if let Some(sp) = encode_4bit_sparse_block16(&nibs, valid) {
                    if sp.len() < native_blk_u8 {
                        tier_mask |= 1 << 1;
                        let sp_len = sp.len() as u64;
                        sparse_ids.push(blk as u32);
                        sparse_bodies.push(sp);
                        stats.record_block(QuantTierV3::T1Sparse2of4, valid as u64, sp_len, false);
                        can_emit_compressed = true;
                        continue;
                    }
                }
            }

            let mut packed = vec![0u8; native_blk_u8];
            for j in 0..valid {
                let nib = nibs[j] & 0xF;
                if (j & 1) == 0 {
                    packed[j >> 1] |= nib;
                } else {
                    packed[j >> 1] |= nib << 4;
                }
            }
            let allow_dense_tier = match dtype {
                DtypeCode::Nvfp4 | DtypeCode::Nf4 => spec.disabled_dtypes.allows_fp4(),
                DtypeCode::I4 | DtypeCode::U4 => spec.disabled_dtypes.allows_dense_int4(),
                _ => false,
            };
            if allow_dense_tier {
                let tier = if dtype == DtypeCode::Nf4 {
                    QuantTierV3::T4H64DualInt4Or8Bit
                } else {
                    QuantTierV3::T2H64Slice1OrFp4
                };
                tier_mask |= 1 << (tier as u8);
                dense_ids.push(blk as u32);
                dense_bodies.push(packed);
                stats.record_block(tier, valid as u64, native_blk_u8 as u64, false);
            } else {
                tier_mask |= 1 << 7;
                rem_ids.push(blk as u32);
                rem_bodies.push(packed);
                stats.record_block(
                    QuantTierV3::T7Fp64OrPassthrough,
                    valid as u64,
                    native_blk_u8 as u64,
                    false,
                );
            }
        }

        if can_emit_compressed {
            if !sparse_ids.is_empty() {
                let sp_dtype = dtype as u8;
                if sparse_ids.len() == num_blocks && total_elems % 16 == 0 {
                    let mut flat = Vec::with_capacity(num_blocks * 7);
                    for b in &sparse_bodies {
                        flat.extend_from_slice(b);
                        if b.len() < 7 {
                            flat.resize(flat.len() + (7 - b.len()), 0);
                        }
                    }
                    planes.push(PlaneBuild {
                        tier_id: 1,
                        plane_flags: 0,
                        elem_dtype: sp_dtype,
                        encoding: ENC_SPARSE_2OF4,
                        elem_count: total_elems_u32(total_elems),
                        data: flat,
                    });
                } else {
                    planes.push(pack_indexed_tier_plane(
                        1,
                        0,
                        sp_dtype,
                        ENC_SPARSE_2OF4,
                        &sparse_ids,
                        &sparse_bodies,
                        0,
                    ));
                }
            }
            if !dense_ids.is_empty() {
                let tier = if dtype == DtypeCode::Nf4 { 4 } else { 2 };
                let enc = match dtype {
                    DtypeCode::Nvfp4 => ENC_DIRECT_NVFP4,
                    DtypeCode::Nf4 => ENC_NF4_LUT_Q16,
                    _ => ENC_PACKED_INT4,
                };
                planes.push(pack_indexed_tier_plane(
                    tier,
                    0,
                    dtype as u8,
                    enc,
                    &dense_ids,
                    &dense_bodies,
                    0,
                ));
            }
            if !rem_ids.is_empty() {
                planes.push(pack_indexed_tier_plane(
                    7,
                    PLANE_FLAG_NATIVE_REMAINDER,
                    dtype as u8,
                    ENC_PASSTHROUGH,
                    &rem_ids,
                    &rem_bodies,
                    0,
                ));
            }
        }
        if let Some(ref sc) = spec.optional_scales_bytes {
            planes.push(PlaneBuild {
                tier_id: PLANE_TIER_SCALE,
                plane_flags: PLANE_FLAG_SIDEBAND,
                elem_dtype: spec.optional_scales_dtype.unwrap_or(DtypeCode::F8E4M3) as u8,
                encoding: ENC_BLOCK_SCALES,
                elem_count: sc.len() as u32,
                data: sc.clone(),
            });
            desc_flags |= DESC_FLAG_HAS_SCALE;
        }

        let mut payload = if can_emit_compressed && !planes.is_empty() {
            assemble_v3_payload(16, 2, planes)
        } else {
            Vec::new()
        };
        let passthrough_preferred = payload.is_empty() || payload.len() >= native_bytes;
        if passthrough_preferred {
            payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(total_elems));
            stats = QuantTierV3Stats::default();
            stats.native_bytes = native_bytes as u64;
            stats.stored_bytes = native_bytes as u64;
            stats.record_block(
                QuantTierV3::T7Fp64OrPassthrough,
                total_elems as u64,
                native_bytes as u64,
                false,
            );
            tier_mask = 1 << 7;
            desc_flags |= DESC_FLAG_IS_PASSTHROUGH;
        } else {
            stats.stored_bytes = payload.len() as u64;
        }
        let desc = TensorRuntimeDesc {
            magic_ver: LSI4_DESC_MAGIC_V3,
            role: spec.role as u8,
            native_dtype: dtype as u8,
            transform_kind: TransformKind::None as u8,
            encoding_variant: if passthrough_preferred {
                EncodingVariant::Passthrough as u8
            } else if dtype == DtypeCode::Nvfp4 && spec.disabled_dtypes.allows_fp4() {
                EncodingVariant::DirectNvfp4 as u8
            } else {
                EncodingVariant::AsymAffineInt4 as u8
            },
            accuracy_mode: eff_mode as u8,
            residency_hint: if passthrough_preferred {
                ResidencyHint::Passthrough as u8
            } else {
                ResidencyHint::Auto as u8
            },
            flags: desc_flags,
            tier_mask,
            basis_flags: BasisFlags::Natural as u8,
            dispersion_mod_b: spec.dispersion_mod_b,
            m_rows: m_rows as u32,
            k_cols: k_cols as u32,
            num_experts: spec.num_experts.max(1),
            disabled_dtypes_mask: spec.disabled_dtypes.0,
            sign_seed_u64: spec.sign_seed_u64,
            tensor_scale_secondary: spec.tensor_scale_secondary,
            post_scale_f32: spec.post_scale_f32,
            input_scale_f32: spec.input_scale,
            downstream_alpha_f32: spec.downstream_alpha,
            planes_byte_len: payload.len() as u64,
        };
        let legacy_stats = stats.to_legacy_stats(false);
        return Ok(BitLockV3Encoded {
            desc,
            payload,
            tier_stats: stats,
            legacy_tier_stats: legacy_stats,
            passthrough_preferred,
            plane_a_bytes_est: estimate_v3_plane_a_bytes(dtype, total_elems),
        });
    }

    if let Some(ff) = dtype.to_float_format() {
        let enc_v2_if_unfiltered = spec.disabled_dtypes.0 == 0
            && !spec.role.is_matrix_core_2d3d()
            && !matches!(spec.transform_kind, Some(TransformKind::Kronecker16C4xC4));
        if enc_v2_if_unfiltered {
            let tcas = encode_cascade_chunk(ff, work_buf, None, spec.bitwise_strict);
            if !tcas.passthrough_preferred && tcas.payload.len() + 24 < native_bytes {
                let plane = PlaneBuild {
                    tier_id: QuantTierV3::T5Bf16OrFp16 as u8,
                    plane_flags: 0,
                    elem_dtype: dtype as u8,
                    encoding: ENC_LEGACY_CASCADE_V2_COMPAT,
                    elem_count: total_elems_u32(total_elems),
                    data: tcas.payload,
                };
                let payload = assemble_v3_payload(16, 0, vec![plane]);
                if payload.len() < native_bytes {
                    let mut v3_stats = QuantTierV3Stats::default();
                    v3_stats.native_bytes = native_bytes as u64;
                    v3_stats.stored_bytes = payload.len() as u64;
                    v3_stats.total_blocks = tcas.tier_stats.total_blocks;
                    v3_stats.total_elements = tcas.tier_stats.total_elements;
                    let mut tier_mask = 0u8;
                    for i in 0..8 {
                        let v3_idx = match i {
                            0 => 0,
                            1 => 1,
                            2 => 2,
                            3 => 4,
                            4 => 5,
                            5 => 6,
                            _ => 7,
                        };
                        v3_stats.tier_blocks[v3_idx] += tcas.tier_stats.tier_blocks[i];
                        v3_stats.tier_elements[v3_idx] += tcas.tier_stats.tier_elements[i];
                        v3_stats.tier_bytes[v3_idx] += tcas.tier_stats.tier_bytes[i];
                        if tcas.tier_stats.tier_blocks[i] > 0 {
                            tier_mask |= 1 << v3_idx;
                        }
                    }
                    let desc = TensorRuntimeDesc {
                        magic_ver: LSI4_DESC_MAGIC_V3,
                        role: spec.role as u8,
                        native_dtype: dtype as u8,
                        transform_kind: TransformKind::None as u8,
                        encoding_variant: EncodingVariant::BitAlignedOctave2of4Clz as u8,
                        accuracy_mode: eff_mode as u8,
                        residency_hint: ResidencyHint::Auto as u8,
                        flags: desc_flags,
                        tier_mask,
                        basis_flags: BasisFlags::Natural as u8,
                        dispersion_mod_b: spec.dispersion_mod_b,
                        m_rows: m_rows as u32,
                        k_cols: k_cols as u32,
                        num_experts: spec.num_experts.max(1),
                        disabled_dtypes_mask: spec.disabled_dtypes.0,
                        sign_seed_u64: spec.sign_seed_u64,
                        tensor_scale_secondary: spec.tensor_scale_secondary,
                        post_scale_f32: spec.post_scale_f32,
                        input_scale_f32: spec.input_scale,
                        downstream_alpha_f32: spec.downstream_alpha,
                        planes_byte_len: payload.len() as u64,
                    };
                    return Ok(BitLockV3Encoded {
                        desc,
                        payload,
                        tier_stats: v3_stats,
                        legacy_tier_stats: tcas.tier_stats,
                        passthrough_preferred: false,
                        plane_a_bytes_est: estimate_v3_plane_a_bytes(dtype, total_elems),
                    });
                }
            }
        }
        return encode_v3_float_block16_filtered(
            spec,
            eff_mode,
            ff,
            work_buf,
            total_elems,
            m_rows,
            k_cols,
            desc_flags,
        );
    }

    encode_v3_int_block16(
        spec,
        eff_mode,
        work_buf,
        total_elems,
        m_rows,
        k_cols,
        desc_flags,
    )
}

/// Attempt strictly `0.0`-ULP lossless `Stage B1` `16`-point Kronecker (`K_16 = (1/4) * (C_4 x C_4)`)
/// quantization on a full 16-element block (`k_cols % 64 != 0`, `k_cols % 16 == 0`).
///
/// Mathematical exactness: Evaluates `forward_k16_block_exact` via pure-integer barrel shifts and
/// checks dyadic `2^shift` quantization (`ENC_SPARSE_2OF4`, `ENC_H64_SLICE1_INT4`, or `ENC_INT8_SCALED`)
/// where every `q * 2^shift` rounds without bit loss in `ff` (`scaled_int_to_raw_bits`), verifying both
/// `0.0` rotated error and bit-identical `inverse_k16_block_exact` recovery.
///
/// Used by: `encode_v3_float_block16_filtered`.
/// Calls: `raw_elem_to_f64`, `forward_k16_block_exact`, `inverse_k16_block_exact`,
/// `scaled_int_to_raw_bits`, `f64_to_nearest_raw_elem`, `encode_sparse2of4_block16`.
fn try_encode_k16_rotated_block16(
    dtype: DtypeCode,
    ff: FloatFormat,
    raw_u64: &[u64; 16],
    sign_bits16: u16,
    disabled: DisabledDtypesMask,
    nat_blk_b: usize,
) -> Option<(u8, u8, DtypeCode, Vec<u8>)> {
    let mut vals16 = [0.0f64; 16];
    let mut sq = 0.0f64;
    for j in 0..16 {
        let vf = raw_elem_to_f64(dtype, raw_u64[j]);
        if !vf.is_finite() {
            return None;
        }
        vals16[j] = vf;
        sq += vf * vf;
    }
    let l2_norm = sq.sqrt();
    if l2_norm == 0.0 {
        return None;
    }
    let w_k16 = forward_k16_block_exact(dtype, raw_u64, &vals16, sign_bits16);

    let fit_exact_pow2_k16 = |min_q: i32, max_q: i32| -> Option<(i16, [i16; 16])> {
        let mut min_lsb_exp = i32::MAX;
        let mut max_top_exp = i32::MIN;
        let mut any_nz = false;
        for &v in &w_k16 {
            if v == 0.0 {
                continue;
            }
            let bits = v.to_bits();
            let exp_f64 = ((bits >> 52) & 0x7FF) as i32;
            if exp_f64 == 0 || exp_f64 == 0x7FF {
                return None;
            }
            let sig53 = (1u64 << 52) | (bits & 0x000F_FFFF_FFFF_FFFF);
            let tz = sig53.trailing_zeros() as i32;
            min_lsb_exp = min_lsb_exp.min(exp_f64 - 1075 + tz);
            max_top_exp = max_top_exp.max(exp_f64 - 1023);
            any_nz = true;
        }
        if !any_nz {
            return None;
        }
        if !(-126..=126).contains(&min_lsb_exp) || (max_top_exp - min_lsb_exp) > 14 {
            return None;
        }
        let sc = 2.0_f64.powi(min_lsb_exp);
        let inv_s = 1.0 / sc;
        let mut qs = [0i16; 16];
        let mut rec = [0.0f64; 16];
        for j in 0..16 {
            let v = w_k16[j];
            if v == 0.0 {
                continue;
            }
            let qf = v * inv_s;
            if qf != qf.trunc() || qf < (min_q as f64) || qf > (max_q as f64) {
                return None;
            }
            let qi = qf as i16;
            let rv = scaled_int_to_raw_bits(ff, qi as i64, min_lsb_exp)?;
            let r_f64 = ff.raw_bits_u64_to_f64(rv);
            if r_f64.to_bits() != v.to_bits() {
                return None;
            }
            qs[j] = qi;
            rec[j] = r_f64;
        }
        let inv = inverse_k16_block_exact(&rec, sign_bits16);
        if !(0..16).all(|j| f64_to_nearest_raw_elem(dtype, inv[j]) == raw_u64[j]) {
            return None;
        }
        Some((min_lsb_exp as i16, qs))
    };

    if let Some((shift, qs4)) = fit_exact_pow2_k16(-8, 7) {
        if disabled.allows_sparse_int4() {
            if let Some(sp) = encode_sparse2of4_block16(shift, &qs4, 16) {
                if sp.len() < nat_blk_b {
                    return Some((1, ENC_SPARSE_2OF4, DtypeCode::I4, sp));
                }
            }
        }
        if disabled.allows_dense_int4() && 10 < nat_blk_b {
            let mut body = Vec::with_capacity(10);
            body.extend_from_slice(&shift.to_le_bytes());
            for p in 0..8 {
                let q0 = (qs4[p * 2] & 0xF) as u8;
                let q1 = (qs4[p * 2 + 1] & 0xF) as u8;
                body.push(q0 | (q1 << 4));
            }
            return Some((2, ENC_H64_SLICE1_INT4, DtypeCode::I4, body));
        }
    }

    if disabled.allows_int8() && 18 < nat_blk_b {
        if let Some((shift, qs8)) = fit_exact_pow2_k16(-128, 127) {
            let mut body = Vec::with_capacity(18);
            body.extend_from_slice(&shift.to_le_bytes());
            for j in 0..16 {
                body.push(qs8[j] as i8 as u8);
            }
            return Some((4, ENC_INT8_SCALED, DtypeCode::I8, body));
        }
    }

    None
}

/// Filter-aware lossless 16-element floating-point cascade honoring `DisabledDtypesMask`.
///
/// Used by: `encode_v3_block16_path`.
/// Calls: `read_raw_elem_u64`, `try_fit_exact_scaled_int16`, `encode_sparse2of4_block16`,
/// `try_encode_k16_rotated_block16`, `try_cast_block_lossless_into`, `try_pack_octave_2of4_clz_block_into`,
/// `build_block16_planes`, `assemble_v3_payload`, `assemble_v3_passthrough`.
#[allow(clippy::too_many_arguments)]
fn encode_v3_float_block16_filtered(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    ff: FloatFormat,
    work_buf: &[u8],
    total_elems: usize,
    m_rows: usize,
    k_cols: usize,
    mut desc_flags: u16,
) -> Result<BitLockV3Encoded, String> {
    let dtype = spec.native_dtype;
    let native_bytes = work_buf.len();
    let w = ff.spec().byte_width;
    let num_blocks = total_elems.div_ceil(16);
    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;
    let can_k16 = matches!(spec.transform_kind, Some(TransformKind::Kronecker16C4xC4))
        && k_cols >= 16
        && k_cols % 16 == 0
        && k_cols % 64 != 0
        && total_elems == m_rows * k_cols
        && matches!(
            dtype,
            DtypeCode::BF16 | DtypeCode::F16 | DtypeCode::F32 | DtypeCode::F64
        );
    let blks16_per_row = (k_cols / 16).max(1);

    let mut keys: Vec<Block16Key> = Vec::new();
    let mut ids: Vec<Vec<u32>> = Vec::new();
    let mut bodies: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut strides: Vec<usize> = Vec::new();
    let mut tier_mask = 0u8;
    let mut any_k16 = false;
    let mut any_nat = false;

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (total_elems - base).min(16);
        let nat_blk_b = valid * w;
        let mut raw_u64 = [0u64; 16];
        for j in 0..valid {
            raw_u64[j] = read_raw_elem_u64(dtype, work_buf, base + j);
        }

        if raw_u64[..valid].iter().all(|&r| r == 0) {
            tier_mask |= 1 << 0;
            any_nat = true;
            stats.record_block(QuantTierV3::T0Zero, valid as u64, 0, false);
            continue;
        }

        if let Some((shift, qs)) = try_fit_exact_scaled_int16(ff, &raw_u64, valid, -8, 7) {
            if spec.disabled_dtypes.allows_sparse_int4() {
                if let Some(sp) = encode_sparse2of4_block16(shift, &qs, valid) {
                    if sp.len() < nat_blk_b {
                        let slen = sp.len() as u64;
                        push_bucket(
                            &mut keys,
                            &mut ids,
                            &mut bodies,
                            &mut strides,
                            Block16Key::nat(1, ENC_SPARSE_2OF4, DtypeCode::I4 as u8),
                            blk as u32,
                            sp,
                        );
                        tier_mask |= 1 << 1;
                        any_nat = true;
                        stats.record_block(QuantTierV3::T1Sparse2of4, valid as u64, slen, false);
                        continue;
                    }
                }
            }
            if spec.disabled_dtypes.allows_dense_int4() {
                let dlen = 2 + valid.div_ceil(2);
                if dlen < nat_blk_b {
                    let mut body = Vec::with_capacity(dlen);
                    body.extend_from_slice(&shift.to_le_bytes());
                    for p in 0..valid.div_ceil(2) {
                        let q0 = (qs[p * 2] & 0xF) as u8;
                        let q1 = if p * 2 + 1 < valid {
                            (qs[p * 2 + 1] & 0xF) as u8
                        } else {
                            0
                        };
                        body.push(q0 | (q1 << 4));
                    }
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(2, ENC_H64_SLICE1_INT4, DtypeCode::I4 as u8),
                        blk as u32,
                        body,
                    );
                    tier_mask |= 1 << 2;
                    any_nat = true;
                    stats.record_block(
                        QuantTierV3::T2H64Slice1OrFp4,
                        valid as u64,
                        dlen as u64,
                        false,
                    );
                    continue;
                }
            }
        }

        if spec.disabled_dtypes.allows_int8() && 2 + valid < nat_blk_b {
            if let Some((shift, qs)) = try_fit_exact_scaled_int16(ff, &raw_u64, valid, -128, 127) {
                let mut body = Vec::with_capacity(2 + valid);
                body.extend_from_slice(&shift.to_le_bytes());
                for &q in qs.iter().take(valid) {
                    body.push(q as i8 as u8);
                }
                let blen = body.len() as u64;
                push_bucket(
                    &mut keys,
                    &mut ids,
                    &mut bodies,
                    &mut strides,
                    Block16Key::nat(4, ENC_INT8_SCALED, DtypeCode::I8 as u8),
                    blk as u32,
                    body,
                );
                tier_mask |= 1 << 4;
                any_nat = true;
                stats.record_block(QuantTierV3::T4H64DualInt4Or8Bit, valid as u64, blen, false);
                continue;
            }
        }

        // Evaluate strictly lossless `Stage B1` `K_16` (`C_4 x C_4`) on full 16-element row-aligned blocks
        // after natural `T0/T1/T2/T4` and before dyadic exponent-delta / passthrough fallbacks.
        if can_k16 && valid == 16 {
            let col_blk16 = (blk % blks16_per_row) as u64;
            let sign_bits16 = block16_rademacher_signs(spec.sign_seed_u64, col_blk16);
            if let Some((ktier, kenc, kdt, kbody)) = try_encode_k16_rotated_block16(
                dtype,
                ff,
                &raw_u64,
                sign_bits16,
                spec.disabled_dtypes,
                nat_blk_b,
            ) {
                let blen = kbody.len() as u64;
                push_bucket(
                    &mut keys,
                    &mut ids,
                    &mut bodies,
                    &mut strides,
                    Block16Key {
                        tier: ktier,
                        encoding: kenc,
                        elem_dtype: kdt as u8,
                        h64: true,
                    },
                    blk as u32,
                    kbody,
                );
                tier_mask |= 1 << ktier;
                any_k16 = true;
                let t_enum = QuantTierV3::from_u8(ktier).unwrap_or(QuantTierV3::T4H64DualInt4Or8Bit);
                stats.record_block(t_enum, 16, blen, true);
                continue;
            }
        }

        let mut cast_buf = [0u8; 64];
        let mut clz_block_buf = [0u8; 128];
        if matches!(ff, FloatFormat::F8E4M3 | FloatFormat::F8E5M2)
            && spec.disabled_dtypes.allows_fp8()
        {
            let mut f8_compact_buf = [0u8; 16];
            if let Some((sub, len)) =
                try_pack_fp8_sign_compact_block_into(ff, &raw_u64, valid, &mut f8_compact_buf)
            {
                if len < nat_blk_b {
                    let enc = if sub == 3 {
                        ENC_FP8_POS_COMPACT_5B
                    } else {
                        ENC_FP8_POS_COMPACT_6B
                    };
                    let body = f8_compact_buf[..len].to_vec();
                    let blen = body.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(4, enc, dtype as u8),
                        blk as u32,
                        body,
                    );
                    tier_mask |= 1 << 4;
                    any_nat = true;
                    stats.record_block(QuantTierV3::T4H64DualInt4Or8Bit, valid as u64, blen, false);
                    continue;
                }
            }
        }
        let allow_b16_exp_delta = !spec.role.is_matrix_core_2d3d() || dtype == DtypeCode::F64;
        if allow_b16_exp_delta && !matches!(ff, FloatFormat::F8E4M3 | FloatFormat::F8E5M2) {
            if (ff == FloatFormat::BF16 && spec.disabled_dtypes.allows_bf16())
                || (ff == FloatFormat::F16 && spec.disabled_dtypes.allows_fp16())
            {
                if let Some(len) =
                    try_pack_octave_2of4_clz_block_into(ff, &raw_u64, valid, 0, &mut clz_block_buf)
                {
                    let clz_block = clz_block_buf[..len].to_vec();
                    let blen = clz_block.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(5, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, dtype as u8),
                        blk as u32,
                        clz_block,
                    );
                    tier_mask |= 1 << 5;
                    any_nat = true;
                    stats.record_block(QuantTierV3::T5Bf16OrFp16, valid as u64, blen, false);
                    continue;
                }
            }
        }

        if spec.disabled_dtypes.allows_fp32() {
            if ff == FloatFormat::F64 && valid * 4 < nat_blk_b {
                if let Some(len) = try_cast_block_lossless_into(
                    ff,
                    FloatFormat::F32,
                    &raw_u64,
                    valid,
                    &mut cast_buf,
                ) {
                    let cast = cast_buf[..len].to_vec();
                    let blen = cast.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(6, ENC_F32_CAST, DtypeCode::F32 as u8),
                        blk as u32,
                        cast,
                    );
                    tier_mask |= 1 << 6;
                    any_nat = true;
                    stats.record_block(QuantTierV3::T6Fp32OrCsr, valid as u64, blen, false);
                    continue;
                }
            }
            if allow_b16_exp_delta && ff == FloatFormat::F32 {
                if let Some(len) =
                    try_pack_octave_2of4_clz_block_into(ff, &raw_u64, valid, 0, &mut clz_block_buf)
                {
                    let clz_block = clz_block_buf[..len].to_vec();
                    let blen = clz_block.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(6, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, DtypeCode::F32 as u8),
                        blk as u32,
                        clz_block,
                    );
                    tier_mask |= 1 << 6;
                    any_nat = true;
                    stats.record_block(QuantTierV3::T6Fp32OrCsr, valid as u64, blen, false);
                    continue;
                }
            }
        }

        if ff == FloatFormat::F64 && spec.disabled_dtypes.allows_f64() {
            if let Some(len) =
                try_pack_octave_2of4_clz_block_into(ff, &raw_u64, valid, 0, &mut clz_block_buf)
            {
                let clz_block = clz_block_buf[..len].to_vec();
                let blen = clz_block.len() as u64;
                push_bucket(
                    &mut keys,
                    &mut ids,
                    &mut bodies,
                    &mut strides,
                    Block16Key::nat(7, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ, DtypeCode::F64 as u8),
                    blk as u32,
                    clz_block,
                );
                tier_mask |= 1 << 7;
                any_nat = true;
                stats.record_block(QuantTierV3::T7Fp64OrPassthrough, valid as u64, blen, false);
                continue;
            }
        }

        let body = work_buf[base * w..base * w + nat_blk_b].to_vec();
        push_bucket(
            &mut keys,
            &mut ids,
            &mut bodies,
            &mut strides,
            Block16Key::nat(7, ENC_PASSTHROUGH, dtype as u8),
            blk as u32,
            body,
        );
        tier_mask |= 1 << 7;
        any_nat = true;
        stats.record_block(
            QuantTierV3::T7Fp64OrPassthrough,
            valid as u64,
            nat_blk_b as u64,
            false,
        );
    }

    let mut planes = build_block16_planes(
        &keys,
        &ids,
        &mut bodies,
        &mut strides,
        num_blocks,
        total_elems,
        tier_mask,
    );
    if any_k16 {
        planes.push(PlaneBuild {
            tier_id: PLANE_TIER_SIGN_MASK,
            plane_flags: PLANE_FLAG_SIDEBAND,
            elem_dtype: DtypeCode::U32 as u8,
            encoding: ENC_SIGN_MASK,
            elem_count: blks16_per_row as u32,
            data: spec.sign_seed_u64.to_le_bytes().to_vec(),
        });
        if spec.sign_seed_u64 != 0 {
            desc_flags |= DESC_FLAG_HAS_SIGN_MASK;
        }
    }

    let mut payload = if !planes.is_empty() {
        assemble_v3_payload(16, 2, planes)
    } else if (tier_mask & 1) != 0 {
        assemble_v3_payload(16, 0, Vec::new())
    } else {
        Vec::new()
    };

    let passthrough_preferred = payload.is_empty() || payload.len() >= native_bytes;
    if passthrough_preferred {
        payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(total_elems));
        stats = QuantTierV3Stats::default();
        stats.native_bytes = native_bytes as u64;
        stats.stored_bytes = native_bytes as u64;
        stats.record_block(
            QuantTierV3::T7Fp64OrPassthrough,
            total_elems as u64,
            native_bytes as u64,
            false,
        );
        tier_mask = 1 << 7;
        desc_flags = (desc_flags & !DESC_FLAG_HAS_SIGN_MASK) | DESC_FLAG_IS_PASSTHROUGH;
        any_k16 = false;
        any_nat = true;
    } else {
        stats.stored_bytes = payload.len() as u64;
    }

    let basis_flags = if any_k16 && any_nat {
        BasisFlags::Mixed
    } else if any_k16 {
        BasisFlags::H64
    } else {
        BasisFlags::Natural
    };
    let transform_kind = if any_k16 {
        TransformKind::Kronecker16C4xC4
    } else {
        TransformKind::None
    };

    let desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: spec.role as u8,
        native_dtype: dtype as u8,
        transform_kind: transform_kind as u8,
        encoding_variant: if passthrough_preferred {
            EncodingVariant::Passthrough as u8
        } else {
            EncodingVariant::BitAlignedOctave2of4Clz as u8
        },
        accuracy_mode: eff_mode as u8,
        residency_hint: if passthrough_preferred {
            ResidencyHint::Passthrough as u8
        } else {
            ResidencyHint::Auto as u8
        },
        flags: desc_flags,
        tier_mask,
        basis_flags: basis_flags as u8,
        dispersion_mod_b: spec.dispersion_mod_b,
        m_rows: spec.m_rows.max(1),
        k_cols: k_cols as u32,
        num_experts: spec.num_experts.max(1),
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: spec.sign_seed_u64,
        tensor_scale_secondary: spec.tensor_scale_secondary,
        post_scale_f32: spec.post_scale_f32,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };
    let legacy_stats = stats.to_legacy_stats(dtype == DtypeCode::F64);
    Ok(BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred,
        plane_a_bytes_est: estimate_v3_plane_a_bytes(dtype, total_elems),
    })
}

/// Lossless 16-element block cascade for discrete integer, boolean, and opaque byte tensor types.
///
/// Used by: `encode_v3_block16_path`.
/// Calls: `read_raw_elem_u64`, `encode_sparse2of4_block16`, `build_block16_planes`,
/// `assemble_v3_payload`, `assemble_v3_passthrough`.
fn encode_v3_int_block16(
    spec: &BitLockV3EncodeSpec,
    eff_mode: AccuracyMode,
    work_buf: &[u8],
    total_elems: usize,
    _m_rows: usize,
    k_cols: usize,
    mut desc_flags: u16,
) -> Result<BitLockV3Encoded, String> {
    let dtype = spec.native_dtype;
    let native_bytes = work_buf.len();
    let w = dtype.elem_byte_width();
    let num_blocks = total_elems.div_ceil(16);
    let mut stats = QuantTierV3Stats::default();
    stats.native_bytes = native_bytes as u64;

    let mut keys: Vec<Block16Key> = Vec::new();
    let mut ids: Vec<Vec<u32>> = Vec::new();
    let mut bodies: Vec<Vec<Vec<u8>>> = Vec::new();
    let mut strides: Vec<usize> = Vec::new();
    let mut tier_mask = 0u8;

    for blk in 0..num_blocks {
        let base = blk * 16;
        let valid = (total_elems - base).min(16);
        let nat_blk_b = valid * w;
        let mut raw_u64 = [0u64; 16];
        for j in 0..valid {
            raw_u64[j] = read_raw_elem_u64(dtype, work_buf, base + j);
        }

        if raw_u64[..valid].iter().all(|&r| r == 0) {
            tier_mask |= 1 << 0;
            stats.record_block(QuantTierV3::T0Zero, valid as u64, 0, false);
            continue;
        }

        if let Some(ints) = {
            let mut arr = [0i64; 16];
            let mut ok = matches!(
                dtype,
                DtypeCode::I8
                    | DtypeCode::U8
                    | DtypeCode::I16
                    | DtypeCode::U16
                    | DtypeCode::I32
                    | DtypeCode::U32
            );
            if ok {
                for j in 0..valid {
                    arr[j] = match dtype {
                        DtypeCode::I8 => (raw_u64[j] as u8 as i8) as i64,
                        DtypeCode::U8 => (raw_u64[j] as u8) as i64,
                        DtypeCode::I16 => (raw_u64[j] as u16 as i16) as i64,
                        DtypeCode::U16 => (raw_u64[j] as u16) as i64,
                        DtypeCode::I32 => (raw_u64[j] as u32 as i32) as i64,
                        DtypeCode::U32 => (raw_u64[j] as u32) as i64,
                        _ => {
                            ok = false;
                            0
                        }
                    };
                }
            }
            if ok {
                Some(arr)
            } else {
                None
            }
        } {
            let mut qs = [0i16; 16];
            let mut fits_i4 = true;
            let mut min_v = ints[0];
            let mut max_v = ints[0];
            for j in 0..valid {
                let v = ints[j];
                min_v = min_v.min(v);
                max_v = max_v.max(v);
                if !(-8..=7).contains(&v) {
                    fits_i4 = false;
                } else {
                    qs[j] = v as i16;
                }
            }
            if fits_i4 {
                if spec.disabled_dtypes.allows_sparse_int4() {
                    if let Some(sp) = encode_sparse2of4_block16(0, &qs, valid) {
                        if sp.len() < nat_blk_b {
                            let blen = sp.len() as u64;
                            push_bucket(
                                &mut keys,
                                &mut ids,
                                &mut bodies,
                                &mut strides,
                                Block16Key::nat(1, ENC_SPARSE_2OF4, DtypeCode::I4 as u8),
                                blk as u32,
                                sp,
                            );
                            tier_mask |= 1 << 1;
                            stats.record_block(
                                QuantTierV3::T1Sparse2of4,
                                valid as u64,
                                blen,
                                false,
                            );
                            continue;
                        }
                    }
                }
                if spec.disabled_dtypes.allows_dense_int4() {
                    let dlen = 2 + valid.div_ceil(2);
                    if dlen < nat_blk_b {
                        let mut body = Vec::with_capacity(dlen);
                        body.extend_from_slice(&0i16.to_le_bytes());
                        for p in 0..valid.div_ceil(2) {
                            let q0 = (qs[p * 2] & 0xF) as u8;
                            let q1 = if p * 2 + 1 < valid {
                                (qs[p * 2 + 1] & 0xF) as u8
                            } else {
                                0
                            };
                            body.push(q0 | (q1 << 4));
                        }
                        push_bucket(
                            &mut keys,
                            &mut ids,
                            &mut bodies,
                            &mut strides,
                            Block16Key::nat(2, ENC_H64_SLICE1_INT4, DtypeCode::I4 as u8),
                            blk as u32,
                            body,
                        );
                        tier_mask |= 1 << 2;
                        stats.record_block(
                            QuantTierV3::T2H64Slice1OrFp4,
                            valid as u64,
                            dlen as u64,
                            false,
                        );
                        continue;
                    }
                }
            }

            let span = (max_v as i128) - (min_v as i128);
            let min_bytes = &(min_v as u64).to_le_bytes()[..w];
            if span <= 15
                && spec.disabled_dtypes.allows_dense_int4()
                && spec.disabled_dtypes.allows_int8()
            {
                let dlen = 1 + w + valid.div_ceil(2);
                if dlen < nat_blk_b {
                    let mut body = Vec::with_capacity(dlen);
                    body.push(4u8);
                    body.extend_from_slice(min_bytes);
                    for p in 0..valid.div_ceil(2) {
                        let d0 = ((ints[p * 2] - min_v) as u8) & 0xF;
                        let d1 = if p * 2 + 1 < valid {
                            ((ints[p * 2 + 1] - min_v) as u8) & 0xF
                        } else {
                            0
                        };
                        body.push(d0 | (d1 << 4));
                    }
                    let blen = body.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(4, ENC_COMPACT_DELTA_INT8, DtypeCode::I4 as u8),
                        blk as u32,
                        body,
                    );
                    tier_mask |= 1 << 4;
                    stats.record_block(QuantTierV3::T4H64DualInt4Or8Bit, valid as u64, blen, false);
                    continue;
                }
            }
            if span <= 255 && spec.disabled_dtypes.allows_int8() {
                let dlen = 1 + w + valid;
                if dlen < nat_blk_b {
                    let mut body = Vec::with_capacity(dlen);
                    body.push(8u8);
                    body.extend_from_slice(min_bytes);
                    for &iv in ints.iter().take(valid) {
                        body.push((iv - min_v) as u8);
                    }
                    let blen = body.len() as u64;
                    push_bucket(
                        &mut keys,
                        &mut ids,
                        &mut bodies,
                        &mut strides,
                        Block16Key::nat(4, ENC_COMPACT_DELTA_INT8, DtypeCode::U8 as u8),
                        blk as u32,
                        body,
                    );
                    tier_mask |= 1 << 4;
                    stats.record_block(QuantTierV3::T4H64DualInt4Or8Bit, valid as u64, blen, false);
                    continue;
                }
            }
        }

        let body = work_buf[base * w..base * w + nat_blk_b].to_vec();
        push_bucket(
            &mut keys,
            &mut ids,
            &mut bodies,
            &mut strides,
            Block16Key::nat(7, ENC_PASSTHROUGH, dtype as u8),
            blk as u32,
            body,
        );
        tier_mask |= 1 << 7;
        stats.record_block(
            QuantTierV3::T7Fp64OrPassthrough,
            valid as u64,
            nat_blk_b as u64,
            false,
        );
    }

    let planes = build_block16_planes(
        &keys,
        &ids,
        &mut bodies,
        &mut strides,
        num_blocks,
        total_elems,
        tier_mask,
    );

    let mut payload = if !planes.is_empty() {
        assemble_v3_payload(16, 2, planes)
    } else if (tier_mask & 1) != 0 {
        assemble_v3_payload(16, 0, Vec::new())
    } else {
        Vec::new()
    };
    let passthrough_preferred = payload.is_empty() || payload.len() >= native_bytes;
    if passthrough_preferred {
        payload = assemble_v3_passthrough(dtype, work_buf, total_elems_u32(total_elems));
        stats = QuantTierV3Stats::default();
        stats.native_bytes = native_bytes as u64;
        stats.stored_bytes = native_bytes as u64;
        stats.record_block(
            QuantTierV3::T7Fp64OrPassthrough,
            total_elems as u64,
            native_bytes as u64,
            false,
        );
        tier_mask = 1 << 7;
        desc_flags |= DESC_FLAG_IS_PASSTHROUGH;
    } else {
        stats.stored_bytes = payload.len() as u64;
    }

    let desc = TensorRuntimeDesc {
        magic_ver: LSI4_DESC_MAGIC_V3,
        role: spec.role as u8,
        native_dtype: dtype as u8,
        transform_kind: TransformKind::None as u8,
        encoding_variant: if passthrough_preferred {
            EncodingVariant::Passthrough as u8
        } else if dtype == DtypeCode::I8 {
            EncodingVariant::MixedS4U4 as u8
        } else if dtype == DtypeCode::U8 {
            EncodingVariant::UnsignedMidRiser as u8
        } else {
            EncodingVariant::Passthrough as u8
        },
        accuracy_mode: eff_mode as u8,
        residency_hint: if passthrough_preferred {
            ResidencyHint::Passthrough as u8
        } else {
            ResidencyHint::Auto as u8
        },
        flags: desc_flags,
        tier_mask,
        basis_flags: BasisFlags::Natural as u8,
        dispersion_mod_b: spec.dispersion_mod_b,
        m_rows: spec.m_rows.max(1),
        k_cols: k_cols as u32,
        num_experts: spec.num_experts.max(1),
        disabled_dtypes_mask: spec.disabled_dtypes.0,
        sign_seed_u64: spec.sign_seed_u64,
        tensor_scale_secondary: spec.tensor_scale_secondary,
        post_scale_f32: spec.post_scale_f32,
        input_scale_f32: spec.input_scale,
        downstream_alpha_f32: spec.downstream_alpha,
        planes_byte_len: payload.len() as u64,
    };
    let legacy_stats = stats.to_legacy_stats(false);
    Ok(BitLockV3Encoded {
        desc,
        payload,
        tier_stats: stats,
        legacy_tier_stats: legacy_stats,
        passthrough_preferred,
        plane_a_bytes_est: estimate_v3_plane_a_bytes(dtype, total_elems),
    })
}

/// Decode a `CODEC_BITLOCK_V3` payload (`payload` or raw passthrough bytes when `DESC_FLAG_IS_PASSTHROUGH`
/// is set and `payload.len() == out_byte_len`) back into exact native-dtype little-endian bytes (`out_bytes`).
///
/// Used by: `crate::packaging`, `crate::runtime`, `crate::tops_cascade`, and integration tests in `engine/tests/`.
/// Calls: `DtypeCode::{from_u8, is_packed_4bit, elem_byte_width}`, `decode_bitlock_v3_inner`.
pub fn decode_bitlock_v3(
    desc: &TensorRuntimeDesc,
    payload: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    let dtype = DtypeCode::from_u8(desc.native_dtype)
        .ok_or_else(|| format!("unknown TensorRuntimeDesc native_dtype {}", desc.native_dtype))?;
    let total_elems = (desc.num_experts.max(1) as usize)
        * (desc.m_rows.max(1) as usize)
        * (desc.k_cols as usize);
    let out_byte_len = if dtype.is_packed_4bit() {
        total_elems.div_ceil(2)
    } else {
        total_elems * dtype.elem_byte_width()
    };
    if (desc.flags & DESC_FLAG_IS_PASSTHROUGH) != 0 && payload.len() == out_byte_len {
        out_bytes.resize(out_byte_len, 0);
        out_bytes.copy_from_slice(payload);
        return Ok(());
    }
    decode_bitlock_v3_inner(
        dtype,
        total_elems,
        desc.sign_seed_u64,
        Some(desc.k_cols as usize),
        payload,
        out_bytes,
    )
}

/// Decode a `CODEC_BITLOCK_V3` payload when only `(native_dtype, num_elems, sign_seed_u64)` are provided
/// (for example, standalone `.lsi4` container chunk readers).
///
/// Used by: `crate::packaging` (`stream.rs`), `crate::tops_cascade`, and parity tests.
/// Calls: `decode_bitlock_v3_inner`.
pub fn decode_bitlock_v3_with_dtype(
    native_dtype: DtypeCode,
    num_elems: usize,
    sign_seed_u64: u64,
    payload: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    decode_bitlock_v3_inner(
        native_dtype,
        num_elems,
        sign_seed_u64,
        None,
        payload,
        out_bytes,
    )
}

/// Core multi-plane `CODEC_BITLOCK_V3` decoder handling `block_size == 64` (two-plane `ExactFunnel`,
/// Wave32 swizzled tiles, natural/`H_64` indexed blocks, and `CSR` outlier/negative-zero patches)
/// and `block_size == 16` planes.
///
/// Used by: `decode_bitlock_v3` and `decode_bitlock_v3_with_dtype`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `decode_cascade_chunk`,
/// `collect_plane_block64_slices`, `decode_exp_delta_two_plane_block64`,
/// `decode_swizzled_tile_plane_blocks`, `decode_block64_into`, `inverse_h64_block_exact`,
/// `f64_to_nearest_raw_elem`, `write_raw_elem_u64`, `unpack_indexed_tier_plane`, `decode_block16_into`.
fn decode_bitlock_v3_inner(
    dtype: DtypeCode,
    total_elems: usize,
    sign_seed_u64: u64,
    k_cols_opt: Option<usize>,
    payload: &[u8],
    out_bytes: &mut Vec<u8>,
) -> Result<(), String> {
    let out_byte_len = if dtype.is_packed_4bit() {
        total_elems.div_ceil(2)
    } else {
        total_elems * dtype.elem_byte_width()
    };
    out_bytes.clear();
    out_bytes.resize(out_byte_len, 0u8);
    if total_elems == 0 {
        return Ok(());
    }

    let (hdr, entries) = parse_v3_payload_directory(payload)?;
    if entries.is_empty() {
        return Ok(());
    }

    if entries.len() == 1 && entries[0].encoding == ENC_LEGACY_CASCADE_V2_COMPAT {
        let pslice = v3_plane_slice(payload, &entries[0])?;
        let tfmt = dtype
            .to_cascade_input_format()
            .ok_or_else(|| format!("invalid TCAS v2 compat dtype {:?}", dtype))?;
        return decode_cascade_chunk(tfmt, total_elems, pslice, out_bytes);
    }
    if entries.len() == 1
        && entries[0].encoding == ENC_PASSTHROUGH
        && (entries[0].plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0
    {
        let pslice = v3_plane_slice(payload, &entries[0])?;
        if pslice.len() != out_byte_len {
            return Err(format!(
                "V3 passthrough length mismatch: got {}, expected {}",
                pslice.len(),
                out_byte_len
            ));
        }
        out_bytes.copy_from_slice(pslice);
        return Ok(());
    }

    let blk_sz = hdr.block_size as usize;
    if blk_sz == 64 {
        let swiz_info = entries
            .iter()
            .find(|e| {
                (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                    && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
            })
            .and_then(|e| {
                let pslice = v3_plane_slice(payload, e).ok()?;
                let shdr = parse_swizzled_tile_plane_header(pslice).ok()?;
                let ldim = read_swizzled_plane_logical_dims(pslice, shdr.weight_slice_offset);
                Some((shdr, ldim))
            });

        let (grid_blocks, m_rows_logical, k_cols_logical, pre_swiz_bpr, is_padded_swiz) =
            if let Some((ref shdr, ldim)) = swiz_info {
                let kc = ldim
                    .map(|(_, k)| k)
                    .or(k_cols_opt)
                    .unwrap_or_else(|| (shdr.blocks_per_row as usize).max(1) * 64)
                    .max(1);
                let mr = ldim
                    .map(|(m, _)| m)
                    .unwrap_or_else(|| total_elems.checked_div(kc).unwrap_or(1))
                    .max(1);
                let bpr = kc.div_ceil(64).max(shdr.blocks_per_row as usize).max(1);
                let m_pad = mr.div_ceil(16) * 16;
                let gb = (m_pad * bpr).max(total_elems / 64);
                let padded = mr != m_pad || kc != bpr * 64 || total_elems != gb * 64;
                (gb, mr, kc, Some(bpr), padded)
            } else {
                let nb = total_elems / 64;
                let kc = k_cols_opt.unwrap_or(64).max(1);
                let mr = total_elems.checked_div(kc).unwrap_or(1).max(1);
                (nb, mr, kc, None, false)
            };

        let num_blocks = grid_blocks;
        let sub7_pa = entries.iter().find(|e| {
            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
                && (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0
                && v3_plane_slice(payload, e)
                    .ok()
                    .and_then(|s| parse_swizzled_tile_plane_header(s).ok())
                    .map(|sh| is_supported_funnel_plane_a_subfmt(sh.subfmt))
                    .unwrap_or(false)
        });
        let split3_pb = entries.iter().find(|e| {
            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && e.encoding == ENC_SPLIT3_BF16
                && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0
        });
        if let (Some(pa), Some(pb)) = (sub7_pa, split3_pb) {
            if (pb.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0 {
                let pa_slice = v3_plane_slice(payload, pa)?;
                let pb_slice = v3_plane_slice(payload, pb)?;
                if is_split3_plane_b(pb_slice) {
                    decode_funnel_plane_b_into_bytes(
                        dtype,
                        pa_slice,
                        pb_slice,
                        m_rows_logical,
                        k_cols_logical,
                        total_elems,
                        out_bytes,
                    )?;
                    return Ok(());
                }
            }
        }

        let mut h64_buf = vec![[0.0f64; 64]; num_blocks];
        let mut h64_used = vec![false; num_blocks];
        let mut nat_f64 = vec![0.0f64; num_blocks * 64];
        let mut nat_f64_written = vec![false; num_blocks];

        let split3_pa = entries.iter().find(|e| {
            (e.plane_flags & PLANE_FLAG_SIDEBAND) == 0
                && e.encoding == ENC_SPLIT3_BF16
                && (e.plane_flags & PLANE_FLAG_PLANE_B) == 0
        });
        let paired_split3 = if let (Some(pa), Some(pb)) = (split3_pa, split3_pb) {
            let slices_a = collect_plane_block64_slices(payload, pa, num_blocks)?;
            let slices_b = collect_plane_block64_slices(payload, pb, num_blocks)?;
            if slices_a.len() != slices_b.len() {
                return Err(format!(
                    "ENC_SPLIT3_BF16 Plane-A/Plane-B block count mismatch: {} vs {}",
                    slices_a.len(),
                    slices_b.len()
                ));
            }
            for ((blk_a, body_a), (blk_b, body_b)) in slices_a.into_iter().zip(slices_b) {
                if blk_a != blk_b {
                    return Err(format!(
                        "ENC_SPLIT3_BF16 Plane-A/Plane-B blk_id mismatch: {} vs {}",
                        blk_a, blk_b
                    ));
                }
                let raw_arr = decode_exp_delta_two_plane_block64(dtype, body_a, body_b)?;
                let base = blk_a * 64;
                for j in 0..64 {
                    write_raw_elem_u64(dtype, out_bytes, base + j, raw_arr[j]);
                }
            }
            true
        } else {
            false
        };

        let mut neg_zero_fix: Vec<usize> = Vec::new();
        let mut swizzled_bpr: Option<usize> = pre_swiz_bpr;

        for e in &entries {
            if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
                continue;
            }
            if paired_split3 && e.encoding == ENC_SPLIT3_BF16 {
                continue;
            }
            if !paired_split3 && (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
                continue;
            }
            let pslice = v3_plane_slice(payload, e)?;

            if (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
                let n_recs = csr_patch_record_count(pslice, e.elem_dtype)?;
                let bpr_csr = pre_swiz_bpr.unwrap_or(1).max(1);
                for rec_idx in 0..n_recs {
                    let (elem_idx, val, is_neg_zero_rec) =
                        decode_csr_patch_record_f64(pslice, rec_idx, e.elem_dtype);
                    if elem_idx >= total_elems {
                        return Err("CSR element index out of bounds".to_string());
                    }
                    let (b_idx, lane_j) = if is_padded_swiz {
                        let row = elem_idx / k_cols_logical;
                        let col = elem_idx % k_cols_logical;
                        (row * bpr_csr + (col / 64), col % 64)
                    } else {
                        (elem_idx / 64, elem_idx % 64)
                    };
                    if b_idx >= num_blocks {
                        return Err("CSR block index out of bounds".to_string());
                    }
                    if (e.plane_flags & PLANE_FLAG_H64) != 0 {
                        h64_buf[b_idx][lane_j] += val;
                        h64_used[b_idx] = true;
                    } else if is_neg_zero_rec {
                        neg_zero_fix.push(elem_idx);
                    } else {
                        nat_f64[b_idx * 64 + lane_j] += val;
                        nat_f64_written[b_idx] = true;
                    }
                }
                continue;
            }

            let is_h64 = (e.plane_flags & PLANE_FLAG_H64) != 0;
            let edtype = DtypeCode::from_u8(e.elem_dtype).unwrap_or(dtype);

            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EVEN_ODD) != 0 {
                let bpr = decode_swizzled_tile_plane_blocks(
                    pslice,
                    e,
                    dtype,
                    edtype,
                    is_h64,
                    num_blocks,
                    &mut h64_buf,
                    &mut h64_used,
                    &mut nat_f64,
                    &mut nat_f64_written,
                    out_bytes,
                )?;
                if bpr > 0 {
                    swizzled_bpr = Some(bpr);
                }
                continue;
            }

            let slices = collect_plane_block64_slices(payload, e, num_blocks)?;
            for (blk_id, body) in slices {
                decode_block64_into(
                    e.tier_id,
                    e.encoding,
                    edtype,
                    dtype,
                    is_h64,
                    blk_id,
                    body,
                    &mut h64_buf,
                    &mut h64_used,
                    &mut nat_f64,
                    &mut nat_f64_written,
                    out_bytes,
                )?;
            }
        }

        let blocks_per_row = pre_swiz_bpr
            .or_else(|| k_cols_opt.filter(|&k| k >= 64).map(|k| k.div_ceil(64)))
            .or(swizzled_bpr)
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.tier_id == PLANE_TIER_SIGN_MASK && e.elem_count > 0)
                    .map(|e| e.elem_count as usize)
            })
            .or_else(|| {
                entries
                    .iter()
                    .find(|e| e.tier_id == PLANE_TIER_ROW_ENVELOPE && e.elem_count > 0)
                    .and_then(|e| {
                        let mr = e.elem_count as usize;
                        if mr > 0 && num_blocks % mr == 0 {
                            Some((num_blocks / mr).max(1))
                        } else {
                            None
                        }
                    })
            })
            .unwrap_or_else(|| num_blocks.max(1))
            .max(1);

        if let Some((_moff, meta, mslice)) = parse_gpu_exec_meta_from_payload(payload)? {
            visit_dyadic_outliers_in_meta(&meta, mslice, |row, col, vf, is_nz| {
                if row < m_rows_logical && col < k_cols_logical {
                    let cb = col / 64;
                    let c_in_t = col % 64;
                    let blk_id = row * blocks_per_row + cb;
                    if blk_id < num_blocks {
                        if is_nz {
                            let elem_idx = if is_padded_swiz {
                                row * k_cols_logical + col
                            } else {
                                blk_id * 64 + c_in_t
                            };
                            neg_zero_fix.push(elem_idx);
                        } else {
                            nat_f64[blk_id * 64 + c_in_t] += vf;
                            nat_f64_written[blk_id] = true;
                        }
                    }
                }
            })?;
        }

        let eff_sign_seed = if sign_seed_u64 != 0 {
            sign_seed_u64
        } else {
            entries
                .iter()
                .find(|e| e.tier_id == PLANE_TIER_SIGN_MASK && e.byte_len_u32 == 8)
                .and_then(|e| v3_plane_slice(payload, e).ok())
                .map(|s| u64::from_le_bytes(s[0..8].try_into().unwrap()))
                .unwrap_or(0)
        };

        for blk_id in 0..num_blocks {
            if is_padded_swiz {
                let row = blk_id / blocks_per_row;
                if row >= m_rows_logical {
                    continue;
                }
                let col_base = (blk_id % blocks_per_row) * 64;
                if h64_used[blk_id] {
                    let col_blk = (blk_id % blocks_per_row) as u64;
                    let sign_bits = block64_rademacher_signs(eff_sign_seed, col_blk);
                    let inv = inverse_h64_block_exact(&h64_buf[blk_id], sign_bits);
                    for j in 0..64 {
                        let col = col_base + j;
                        if col >= k_cols_logical {
                            break;
                        }
                        let val = inv[j] + nat_f64[blk_id * 64 + j];
                        let raw = f64_to_nearest_raw_elem(dtype, val);
                        write_raw_elem_u64(dtype, out_bytes, row * k_cols_logical + col, raw);
                    }
                } else if nat_f64_written[blk_id] {
                    for j in 0..64 {
                        let col = col_base + j;
                        if col >= k_cols_logical {
                            break;
                        }
                        let raw = f64_to_nearest_raw_elem(dtype, nat_f64[blk_id * 64 + j]);
                        write_raw_elem_u64(dtype, out_bytes, row * k_cols_logical + col, raw);
                    }
                }
            } else if h64_used[blk_id] {
                let col_blk = (blk_id % blocks_per_row) as u64;
                let sign_bits = block64_rademacher_signs(eff_sign_seed, col_blk);
                let inv = inverse_h64_block_exact(&h64_buf[blk_id], sign_bits);
                for j in 0..64 {
                    let val = inv[j] + nat_f64[blk_id * 64 + j];
                    let raw = f64_to_nearest_raw_elem(dtype, val);
                    write_raw_elem_u64(dtype, out_bytes, blk_id * 64 + j, raw);
                }
            } else if nat_f64_written[blk_id] {
                for j in 0..64 {
                    let raw = f64_to_nearest_raw_elem(dtype, nat_f64[blk_id * 64 + j]);
                    write_raw_elem_u64(dtype, out_bytes, blk_id * 64 + j, raw);
                }
            }
        }
        if let Some(nz_pat) = neg_zero_dtype_pattern(dtype) {
            for idx in neg_zero_fix {
                if idx < total_elems && read_raw_elem_u64(dtype, out_bytes, idx) == 0 {
                    write_raw_elem_u64(dtype, out_bytes, idx, nz_pat);
                }
            }
        }
        return Ok(());
    }

    let num_blocks = total_elems.div_ceil(16);
    let blks16_per_row = k_cols_opt
        .filter(|&k| k >= 16)
        .map(|k| k / 16)
        .or_else(|| {
            entries
                .iter()
                .find(|e| e.tier_id == PLANE_TIER_SIGN_MASK && e.elem_count > 0)
                .map(|e| e.elem_count as usize)
        })
        .unwrap_or(1)
        .max(1);
    let eff_sign_seed16 = if sign_seed_u64 != 0 {
        sign_seed_u64
    } else {
        entries
            .iter()
            .find(|e| e.tier_id == PLANE_TIER_SIGN_MASK && e.byte_len_u32 == 8)
            .and_then(|e| v3_plane_slice(payload, e).ok())
            .map(|s| u64::from_le_bytes(s[0..8].try_into().unwrap()))
            .unwrap_or(0)
    };
    let mut decode_one_blk16 =
        |e: &V3PlaneEntry, blk_id: usize, valid: usize, base: usize, body: &[u8]| -> Result<(), String> {
            if (e.plane_flags & PLANE_FLAG_H64) != 0 && valid == 16 && !dtype.is_packed_4bit() {
                let ew = dtype.elem_byte_width();
                let mut rot_bytes = vec![0u8; 16 * ew];
                decode_block16_into(dtype, e, 16, 0, body, &mut rot_bytes)?;
                let mut rot_vals = [0.0f64; 16];
                for j in 0..16 {
                    let r = read_raw_elem_u64(dtype, &rot_bytes, j);
                    rot_vals[j] = raw_elem_to_f64(dtype, r);
                }
                let col_blk16 = (blk_id % blks16_per_row) as u64;
                let sign_bits16 = block16_rademacher_signs(eff_sign_seed16, col_blk16);
                let nat_vals = inverse_k16_block_exact(&rot_vals, sign_bits16);
                for j in 0..16 {
                    let raw = f64_to_nearest_raw_elem(dtype, nat_vals[j]);
                    write_raw_elem_u64(dtype, out_bytes, base + j, raw);
                }
                Ok(())
            } else {
                decode_block16_into(dtype, e, valid, base, body, out_bytes)
            }
        };

    for e in &entries {
        if (e.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
            continue;
        }
        let pslice = v3_plane_slice(payload, e)?;
        if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
            let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
                unpack_indexed_tier_plane(pslice)?;
            for i in 0..count {
                let blk_id =
                    u32::from_le_bytes(idx_slice[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                if blk_id >= num_blocks {
                    return Err("V3 block16 blk_id out of bounds".to_string());
                }
                let base = blk_id * 16;
                let valid = (total_elems - base).min(16);
                let body = if fixed_stride > 0 {
                    &bodies[i * fixed_stride..(i + 1) * fixed_stride]
                } else {
                    let offs = offsets_opt.unwrap();
                    let s = u32::from_le_bytes(offs[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                    let en = u32::from_le_bytes(offs[(i + 1) * 4..(i + 2) * 4].try_into().unwrap())
                        as usize;
                    &bodies[s..en]
                };
                decode_one_blk16(e, blk_id, valid, base, body)?;
            }
        } else {
            if num_blocks == 0 {
                continue;
            }
            if pslice.len() % num_blocks != 0 {
                return Err("corrupt flat V3 block16 plane len".to_string());
            }
            let stride = pslice.len() / num_blocks;
            for blk_id in 0..num_blocks {
                let base = blk_id * 16;
                let valid = (total_elems - base).min(16);
                let body = &pslice[blk_id * stride..(blk_id + 1) * stride];
                decode_one_blk16(e, blk_id, valid, base, body)?;
            }
        }
    }
    Ok(())
}

/// Extract `(block_id, block_body_slice)` pairs from either an indexed (`PLANE_FLAG_INDEXED_BLOCKS`)
/// or flat uniform `block_size == 64` plane entry.
///
/// Used by: `decode_bitlock_v3_inner`.
/// Calls: `v3_plane_slice`, `unpack_indexed_tier_plane`.
fn collect_plane_block64_slices<'a>(
    payload: &'a [u8],
    e: &V3PlaneEntry,
    num_blocks: usize,
) -> Result<Vec<(usize, &'a [u8])>, String> {
    let pslice = v3_plane_slice(payload, e)?;
    if (e.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
        let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
            unpack_indexed_tier_plane(pslice)?;
        let mut out = Vec::with_capacity(count);
        for i in 0..count {
            let blk_id =
                u32::from_le_bytes(idx_slice[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
            if blk_id >= num_blocks {
                return Err("V3 indexed blk_id out of bounds".to_string());
            }
            let body = if fixed_stride > 0 {
                let s = i * fixed_stride;
                let en = s + fixed_stride;
                if en > bodies.len() {
                    return Err("V3 fixed_stride block64 slice out of bounds".to_string());
                }
                &bodies[s..en]
            } else {
                let offs = offsets_opt.ok_or_else(|| "missing V3 offsets".to_string())?;
                let s = u32::from_le_bytes(offs[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                let en =
                    u32::from_le_bytes(offs[(i + 1) * 4..(i + 2) * 4].try_into().unwrap()) as usize;
                if s > en || en > bodies.len() {
                    return Err("V3 variable-stride block64 offset out of bounds".to_string());
                }
                &bodies[s..en]
            };
            out.push((blk_id, body));
        }
        Ok(out)
    } else {
        if num_blocks == 0 {
            return Ok(Vec::new());
        }
        if pslice.len() % num_blocks != 0 {
            return Err(format!(
                "corrupt flat V3 block64 plane length {} for {} blocks",
                pslice.len(),
                num_blocks
            ));
        }
        let stride = pslice.len() / num_blocks;
        let mut out = Vec::with_capacity(num_blocks);
        for blk_id in 0..num_blocks {
            out.push((blk_id, &pslice[blk_id * stride..(blk_id + 1) * stride]));
        }
        Ok(out)
    }
}

/// Decode any non-passthrough `block_size == 64` block body `(tier_id, encoding, edtype)` into `[f64; 64]`.
///
/// Used by: `encode_v3_h64_grid` (self-verification on `H_64` integer blocks) and `decode_block64_into`.
/// Calls: `decode_block64_values_with_native`.
fn decode_block64_values(
    tier_id: u8,
    encoding: u8,
    edtype: DtypeCode,
    body: &[u8],
) -> Result<[f64; 64], String> {
    decode_block64_values_with_native(tier_id, encoding, edtype, edtype, body, None)
}

/// Decode any non-passthrough `block_size == 64` block body `(tier_id, encoding, edtype)` for a tensor
/// of `native_dtype`, splicing optional `body_b` on two-plane `ENC_SPLIT3_BF16` blocks.
fn decode_block64_values_with_native(
    tier_id: u8,
    encoding: u8,
    edtype: DtypeCode,
    native_dtype: DtypeCode,
    body: &[u8],
    body_b: Option<&[u8]>,
) -> Result<[f64; 64], String> {
    let vals = match (tier_id, encoding) {
        (1, ENC_SPARSE_2OF4) => decode_t1_sparse2of4_block64(edtype, body)?,
        (2, ENC_H64_SLICE1_INT4) | (2, ENC_E2M1_PAIR_SPLIT) => {
            decode_t2_h64_slice1_block64(edtype, body)?
        }
        (3, ENC_FINE_SLICE_2OF4) => decode_t3_fineslice_block64(body)?,
        (4, ENC_MIXED_S4_U4) | (4, ENC_BALANCED_DUAL_S4) | (4, ENC_UNSIGNED_MID_RISER) => {
            decode_t4_dual_int4_block64(encoding, body)?
        }
        (4, ENC_NF4_LUT_Q16) | (4, ENC_INT8_SCALED) | (4, ENC_FP8_CAST) => {
            decode_t4_alt_block64(encoding, body)?
        }
        (4, ENC_COMPACT_DELTA_INT8) => decode_compact_int8_values_f64(native_dtype, edtype, body)?,
        (2, ENC_ASYM_AFFINE_INT4) => {
            if body.len() != 40 {
                return Err("invalid T2 AsymAffineInt4 block64 len".to_string());
            }
            let scale = f32::from_bits(u32::from_le_bytes(body[0..4].try_into().unwrap())) as f64;
            let zp = f32::from_bits(u32::from_le_bytes(body[4..8].try_into().unwrap())) as f64;
            let mut arr = [0.0f64; 64];
            for j in 0..64 {
                let b = body[8 + (j >> 1)];
                let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                arr[j] = (nib as f64) * scale + zp;
            }
            arr
        }
        (5, ENC_F16_CAST) => {
            if body.len() != 128 {
                return Err("invalid T5 F16 block64 len".to_string());
            }
            let mut arr = [0.0f64; 64];
            for j in 0..64 {
                let u = u16::from_le_bytes([body[j * 2], body[j * 2 + 1]]);
                arr[j] = FloatFormat::F16.raw_bits_to_f64(u as u32);
            }
            arr
        }
        (5, ENC_BF16_CAST) => {
            if body.len() != 128 {
                return Err("invalid T5 BF16 block64 len".to_string());
            }
            let mut arr = [0.0f64; 64];
            for j in 0..64 {
                let u = u16::from_le_bytes([body[j * 2], body[j * 2 + 1]]);
                arr[j] = FloatFormat::BF16.raw_bits_to_f64(u as u32);
            }
            arr
        }
        (6, ENC_F32_CAST) => {
            if body.len() != 256 {
                return Err("invalid T6 F32 block64 len".to_string());
            }
            let mut arr = [0.0f64; 64];
            for j in 0..64 {
                let u = u32::from_le_bytes(body[j * 4..j * 4 + 4].try_into().unwrap());
                arr[j] = f32::from_bits(u) as f64;
            }
            arr
        }
        (5..=7, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) => {
            let raw_arr = decode_exp_delta_single_block64(edtype, body)?;
            let mut arr = [0.0f64; 64];
            for j in 0..64 {
                arr[j] = raw_elem_to_f64(edtype, raw_arr[j]);
            }
            arr
        }
        (5..=7, ENC_SPLIT3_BF16) => {
            let mut arr = [0.0f64; 64];
            decode_exp_delta_split_block64_f64(edtype, body, body_b, &mut arr)?;
            arr
        }
        _ => {
            return Err(format!(
                "unsupported V3 block64 (tier={}, encoding={})",
                tier_id, encoding
            ))
        }
    };
    Ok(vals)
}

#[inline]
fn decode_raw_elem_runtime_f64(dt: DtypeCode, raw_bytes: &[u8], idx: usize) -> f64 {
    let raw = read_raw_elem_u64(dt, raw_bytes, idx);
    if matches!(
        dt,
        DtypeCode::F8E5M2
            | DtypeCode::F8E4M3
            | DtypeCode::BF16
            | DtypeCode::F16
            | DtypeCode::F32
            | DtypeCode::F64
    ) {
        raw_elem_to_f64(dt, raw)
    } else {
        (raw_elem_to_f64(dt, raw) as f32) as f64
    }
}

/// Decode a single `block16` or `block64` V3 plane block (`body`) into `out[..valid]` in exact `f64`.
pub(crate) fn decode_v3_single_block_to_f64(
    native_dtype: u8,
    e: &V3PlaneEntry,
    blk_size: usize,
    valid: usize,
    body: &[u8],
    out: &mut [f64],
) -> Result<(), String> {
    let native_dt = DtypeCode::from_u8(native_dtype).unwrap_or(DtypeCode::BF16);
    if e.tier_id == 7 && e.encoding == ENC_PASSTHROUGH {
        for j in 0..valid {
            out[j] = decode_raw_elem_runtime_f64(native_dt, body, j);
        }
        return Ok(());
    }
    if blk_size == 16 {
        const INDEXED_HEADER_BYTES: usize = 24;
        let mut pl = Vec::with_capacity(24 + INDEXED_HEADER_BYTES + body.len());
        pl.extend_from_slice(&1u32.to_le_bytes());
        pl.extend_from_slice(&(blk_size as u16).to_le_bytes());
        pl.extend_from_slice(&0u16.to_le_bytes());
        let mut ent = *e;
        ent.plane_flags = PLANE_FLAG_INDEXED_BLOCKS;
        ent.offset_u32 = 24;
        ent.byte_len_u32 = (INDEXED_HEADER_BYTES + body.len()) as u32;
        pl.extend_from_slice(bytemuck::bytes_of(&ent));
        pl.extend_from_slice(&1u32.to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes());
        pl.extend_from_slice(&0u32.to_le_bytes());
        pl.extend_from_slice(&(body.len() as u32).to_le_bytes());
        pl.extend_from_slice(body);
        let mut raw = Vec::new();
        decode_bitlock_v3_with_dtype(native_dt, valid, 0, &pl, &mut raw)?;
        for j in 0..valid {
            out[j] = decode_raw_elem_runtime_f64(native_dt, &raw, j);
        }
        return Ok(());
    }
    let edtype = if e.elem_dtype != 0 {
        DtypeCode::from_u8(e.elem_dtype).unwrap_or(native_dt)
    } else {
        native_dt
    };
    let full = decode_block64_values_with_native(e.tier_id, e.encoding, edtype, native_dt, body, None)?;
    out[..valid].copy_from_slice(&full[..valid]);
    Ok(())
}

/// Decode a single 64-element block (`blk_id`) into `out_bytes` (for bit-exact raw formats) or
/// accumulate into `h64_buf` / `nat_f64` (for rotated or composite blocks).
///
/// Used by: `decode_bitlock_v3_inner`.
/// Calls: `decode_compact_int8_block64`, `decode_compact_int8_values_f64`,
/// `decode_exp_delta_single_block64`, `decode_block64_values`, `f64_to_nearest_raw_elem`, `write_raw_elem_u64`.
#[allow(clippy::too_many_arguments)]
fn decode_block64_into(
    tier_id: u8,
    encoding: u8,
    edtype: DtypeCode,
    native_dtype: DtypeCode,
    is_h64: bool,
    blk_id: usize,
    body: &[u8],
    h64_buf: &mut [[f64; 64]],
    h64_used: &mut [bool],
    nat_f64: &mut [f64],
    nat_f64_written: &mut [bool],
    out_bytes: &mut [u8],
) -> Result<(), String> {
    let base = blk_id * 64;
    if tier_id == 7 && encoding == ENC_PASSTHROUGH {
        let blk_b = if native_dtype.is_packed_4bit() {
            32
        } else {
            64 * native_dtype.elem_byte_width()
        };
        if body.len() != blk_b {
            return Err("invalid block64 passthrough length".to_string());
        }
        out_bytes[blk_id * blk_b..(blk_id + 1) * blk_b].copy_from_slice(body);
        return Ok(());
    }
    if encoding == ENC_COMPACT_DELTA_INT8 {
        if matches!(native_dtype, DtypeCode::I8 | DtypeCode::U8)
            && body.first().is_some_and(|&b| (b & 0x80) == 0)
        {
            let raw_arr = decode_compact_int8_block64(native_dtype, body)?;
            for j in 0..64 {
                write_raw_elem_u64(native_dtype, out_bytes, base + j, raw_arr[j]);
            }
        } else {
            let vals = decode_compact_int8_values_f64(native_dtype, edtype, body)?;
            for j in 0..64 {
                let raw = f64_to_nearest_raw_elem(native_dtype, vals[j]);
                write_raw_elem_u64(native_dtype, out_bytes, base + j, raw);
            }
        }
        return Ok(());
    }
    if encoding == ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ && !is_h64 {
        let raw_arr = decode_exp_delta_single_block64(native_dtype, body)?;
        for j in 0..64 {
            write_raw_elem_u64(native_dtype, out_bytes, base + j, raw_arr[j]);
        }
        return Ok(());
    }
    let vals = decode_block64_values(tier_id, encoding, edtype, body)?;
    if is_h64 {
        for j in 0..64 {
            h64_buf[blk_id][j] += vals[j];
        }
        h64_used[blk_id] = true;
    } else {
        for j in 0..64 {
            nat_f64[base + j] += vals[j];
        }
        nat_f64_written[blk_id] = true;
    }
    Ok(())
}

/// Decode a single `block_size == 16` block body (`valid <= 16` elements starting at `base`)
/// directly into `out_bytes`.
///
/// Used by: `decode_bitlock_v3_inner`.
/// Calls: `decode_4bit_sparse_block16`, `decode_sparse2of4_int16`, `decode_sparse2of4_float_block`,
/// `scaled_int_to_raw_bits`, `f64_to_raw_u64_exact`, `unpack_fp8_sign_compact_block`,
/// `unpack_octave_2of4_clz_block`, `write_raw_elem_u64`.
fn decode_block16_into(
    native_dtype: DtypeCode,
    e: &V3PlaneEntry,
    valid: usize,
    base: usize,
    body: &[u8],
    out_bytes: &mut [u8],
) -> Result<(), String> {
    if native_dtype.is_packed_4bit() {
        if e.tier_id == 1 && e.encoding == ENC_SPARSE_2OF4 {
            let nibs = decode_4bit_sparse_block16(valid, body)?;
            for j in 0..valid {
                write_raw_elem_u64(native_dtype, out_bytes, base + j, nibs[j] as u64);
            }
            return Ok(());
        }
        let need = valid.div_ceil(2);
        if body.len() != need {
            return Err("invalid 4bit dense/rem block16 len".to_string());
        }
        for j in 0..valid {
            let b = body[j >> 1];
            let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
            write_raw_elem_u64(native_dtype, out_bytes, base + j, nib as u64);
        }
        return Ok(());
    }

    if e.tier_id == 7 && e.encoding == ENC_PASSTHROUGH {
        let w = native_dtype.elem_byte_width();
        if body.len() != valid * w {
            return Err("invalid block16 passthrough len".to_string());
        }
        out_bytes[base * w..base * w + valid * w].copy_from_slice(body);
        return Ok(());
    }

    if matches!(
        native_dtype,
        DtypeCode::I8
            | DtypeCode::U8
            | DtypeCode::I16
            | DtypeCode::U16
            | DtypeCode::I32
            | DtypeCode::U32
    ) {
        let w = native_dtype.elem_byte_width();
        match (e.tier_id, e.encoding) {
            (1, ENC_SPARSE_2OF4) => {
                let mut raw = [0u64; 16];
                decode_sparse2of4_int16(valid, body, &mut raw)?;
                for j in 0..valid {
                    write_raw_elem_u64(native_dtype, out_bytes, base + j, raw[j]);
                }
                return Ok(());
            }
            (2, ENC_H64_SLICE1_INT4) => {
                let need = 2 + valid.div_ceil(2);
                if body.len() != need {
                    return Err("invalid int dense-int4 block16 len".to_string());
                }
                for j in 0..valid {
                    let b = body[2 + (j >> 1)];
                    let nib = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                    let q = sign_extend_i4(nib) as i64;
                    write_raw_elem_u64(native_dtype, out_bytes, base + j, q as u64);
                }
                return Ok(());
            }
            (4, ENC_COMPACT_DELTA_INT8) => {
                if body.len() < 1 + w {
                    return Err("truncated V3 compact delta int block16".to_string());
                }
                let bw = body[0];
                let mut raw_min = 0u64;
                for k in 0..w {
                    raw_min |= (body[1 + k] as u64) << (k * 8);
                }
                let min_v: i64 = match native_dtype {
                    DtypeCode::I8 => (raw_min as u8 as i8) as i64,
                    DtypeCode::U8 => (raw_min as u8) as i64,
                    DtypeCode::I16 => (raw_min as u16 as i16) as i64,
                    DtypeCode::U16 => (raw_min as u16) as i64,
                    DtypeCode::I32 => (raw_min as u32 as i32) as i64,
                    DtypeCode::U32 => (raw_min as u32) as i64,
                    _ => return Err("unsupported compact delta int dtype".to_string()),
                };
                let deltas = &body[1 + w..];
                if bw == 4 {
                    if deltas.len() != valid.div_ceil(2) {
                        return Err("invalid 4b compact delta int len".to_string());
                    }
                    for j in 0..valid {
                        let b = deltas[j >> 1];
                        let d = if (j & 1) == 0 { b & 0xF } else { b >> 4 };
                        write_raw_elem_u64(
                            native_dtype,
                            out_bytes,
                            base + j,
                            (min_v + d as i64) as u64,
                        );
                    }
                } else if bw == 8 {
                    if deltas.len() != valid {
                        return Err("invalid 8b compact delta int len".to_string());
                    }
                    for j in 0..valid {
                        write_raw_elem_u64(
                            native_dtype,
                            out_bytes,
                            base + j,
                            (min_v + deltas[j] as i64) as u64,
                        );
                    }
                } else {
                    return Err(format!("invalid compact delta bit width {}", bw));
                }
                return Ok(());
            }
            _ => return Err("unsupported V3 int block16".to_string()),
        }
    }

    let ff = native_dtype
        .to_float_format()
        .ok_or_else(|| format!("non-float dtype in float block16 decode: {:?}", native_dtype))?;
    let mut raw_blk = [0u64; 16];
    match (e.tier_id, e.encoding) {
        (1, ENC_SPARSE_2OF4) => {
            let mut pos = 0usize;
            decode_sparse2of4_float_block(ff, valid, body, &mut pos, &mut raw_blk)?;
        }
        (2, ENC_H64_SLICE1_INT4) => {
            let need = 2 + valid.div_ceil(2);
            if body.len() != need {
                return Err("truncated V3 DenseInt4 block16".to_string());
            }
            let shift = i16::from_le_bytes([body[0], body[1]]) as i32;
            let packed = &body[2..];
            for j in 0..valid {
                let nib = if (j & 1) == 0 {
                    packed[j >> 1] & 0xF
                } else {
                    packed[j >> 1] >> 4
                };
                let q = sign_extend_i4(nib) as i64;
                raw_blk[j] = scaled_int_to_raw_bits(ff, q, shift)
                    .ok_or_else(|| "invalid scaled i4 in V3 DenseInt4".to_string())?;
            }
        }
        (4, ENC_INT8_SCALED) => {
            if body.len() != 2 + valid {
                return Err("truncated V3 Int8 block16".to_string());
            }
            let shift = i16::from_le_bytes([body[0], body[1]]) as i32;
            for j in 0..valid {
                let q = body[2 + j] as i8 as i64;
                raw_blk[j] = scaled_int_to_raw_bits(ff, q, shift)
                    .ok_or_else(|| "invalid scaled i8 in V3 Int8".to_string())?;
            }
        }
        (4, ENC_FP8_CAST) => {
            if body.len() != valid {
                return Err("truncated V3 FP8 block16".to_string());
            }
            let src_fmt = if e.elem_dtype == DtypeCode::F8E4M3 as u8 {
                FloatFormat::F8E4M3
            } else {
                FloatFormat::F8E5M2
            };
            for j in 0..valid {
                let val = src_fmt.raw_bits_to_f64(body[j] as u32);
                raw_blk[j] = f64_to_raw_u64_exact(ff, val)
                    .ok_or_else(|| "invalid FP8 cast in V3".to_string())?;
            }
        }
        (4, ENC_FP8_POS_COMPACT_5B) | (4, ENC_FP8_POS_COMPACT_6B) => {
            let sub = if e.encoding == ENC_FP8_POS_COMPACT_5B {
                3u8
            } else {
                4u8
            };
            let bits = if sub == 3 { 5usize } else { 6usize };
            if body.len() != 1 + (valid * bits).div_ceil(8) {
                return Err("truncated V3 F8 compact block".to_string());
            }
            let mut pos = 0usize;
            unpack_fp8_sign_compact_block(ff, sub, valid, body, &mut pos, &mut raw_blk)?;
        }
        (5, ENC_BF16_CAST) | (5, ENC_F16_CAST) => {
            if body.len() != valid * 2 {
                return Err("truncated V3 BF16/F16 block16".to_string());
            }
            let src_fmt = if e.encoding == ENC_BF16_CAST {
                FloatFormat::BF16
            } else {
                FloatFormat::F16
            };
            for j in 0..valid {
                let b16 = u16::from_le_bytes([body[2 * j], body[2 * j + 1]]);
                let val = src_fmt.raw_bits_to_f64(b16 as u32);
                raw_blk[j] = f64_to_raw_u64_exact(ff, val)
                    .ok_or_else(|| "invalid BF16/F16 cast in V3".to_string())?;
            }
        }
        (6, ENC_F32_CAST) => {
            if body.len() != valid * 4 {
                return Err("truncated V3 F32 block16".to_string());
            }
            for j in 0..valid {
                let b32 = u32::from_le_bytes(body[4 * j..4 * j + 4].try_into().unwrap());
                raw_blk[j] = f64_to_raw_u64_exact(ff, f32::from_bits(b32) as f64)
                    .ok_or_else(|| "invalid F32 cast in V3".to_string())?;
            }
        }
        (5..=7, ENC_BIT_ALIGNED_OCTAVE_2OF4_CLZ) => {
            let spec = ff.spec();
            let e_bytes = if ff == FloatFormat::F64 { 2usize } else { 1usize };
            let plane_bytes = valid.div_ceil(2);
            if body.len() != e_bytes + spec.n_slices * plane_bytes {
                return Err("truncated V3 Kb=1 BAOST-4 block".to_string());
            }
            let mut pos = 0usize;
            unpack_octave_2of4_clz_block(ff, valid, body, &mut pos, &mut raw_blk)?;
        }
        _ => {
            return Err(format!(
                "unsupported V3 float block16 (tier={}, encoding={})",
                e.tier_id, e.encoding
            ))
        }
    }
    for j in 0..valid {
        write_raw_elem_u64(native_dtype, out_bytes, base + j, raw_blk[j]);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::codec::orthogonal_transforms::derive_sibling_sign_seed_u64;

    #[test]
    fn test_octave_2of4_clz_cascade_and_v3_swizzled_roundtrip_exact() {
        // Build a 16x64 BF16 matrix exercising +/-0.0, sparse octaves, and normal spread.
        let mut raw_bf16 = Vec::with_capacity(16 * 64 * 2);
        for r in 0..16u32 {
            for c in 0..64u32 {
                let bits: u16 = if (r + c) % 7 == 0 {
                    0x0000
                } else if r == 3 && c == 5 {
                    0x8000 // -0.0
                } else {
                    let sign = if (r ^ c) & 1 != 0 { 0x8000u16 } else { 0u16 };
                    let exp = ((120 + ((r * 3 + c) % 6)) as u16) << 7;
                    let mant = ((r * 17 + c * 5) & 0x7F) as u16;
                    sign | exp | mant
                };
                raw_bf16.extend_from_slice(&bits.to_le_bytes());
            }
        }

        // 1. v0.1 BAOST-4 7-substream roundtrip (`0`-bit strict including `-0.0`).
        let enc_v1 = encode_float_chunk(FloatFormat::BF16, &raw_bf16);
        let mut dec_v1 = Vec::new();
        decode_float_chunk(FloatFormat::BF16, 16 * 64, &enc_v1.substreams, &mut dec_v1).unwrap();
        assert_eq!(dec_v1, raw_bf16);

        // 2. v0.2 CODEC_CASCADE_V2 roundtrip (`bitwise_strict = true`).
        let enc_v2 = encode_cascade_chunk(FloatFormat::BF16, &raw_bf16, None, true);
        let mut dec_v2 = Vec::new();
        decode_cascade_chunk(FloatFormat::BF16, 16 * 64, &enc_v2.payload, &mut dec_v2).unwrap();
        assert_eq!(dec_v2, raw_bf16);

        // 3. v0.3 CODEC_BITLOCK_V3 Wave32 swizzled Matrix-Core tile roundtrip (`bitwise_strict = true`).
        let spec = BitLockV3EncodeSpec {
            role: TensorRole::LinearWeight2D,
            native_dtype: DtypeCode::BF16,
            m_rows: 16,
            k_cols: 64,
            bitwise_strict: true,
            sign_seed_u64: derive_sibling_sign_seed_u64(
                "model.layers.0.self_attn.q_proj.weight",
                TensorRole::LinearWeight2D,
                64,
            ),
            ..BitLockV3EncodeSpec::default()
        };
        let enc_v3 = encode_bitlock_v3(&spec, &raw_bf16).unwrap();
        assert!(enc_v3.tier_stats.stored_bytes <= enc_v3.tier_stats.native_bytes);
        let mut dec_v3 = Vec::new();
        decode_bitlock_v3(&enc_v3.desc, &enc_v3.payload, &mut dec_v3).unwrap();
        assert_eq!(dec_v3, raw_bf16);
    }

    #[test]
    fn test_nvfp4_and_exact_funnel_v3_roundtrip() {
        let packed_nvfp4: Vec<u8> = (0..64u8).map(|i| (i & 0xF) | (((i + 3) & 0xF) << 4)).collect();
        let scales: Vec<u8> = vec![0x38; 8];
        let enc_nv = encode_nvfp4_chunk(&packed_nvfp4, Some(&scales));
        let mut dec_nv = Vec::new();
        let mut dec_sc = Vec::new();
        decode_nvfp4_chunk(
            packed_nvfp4.len(),
            &enc_nv.substreams,
            &mut dec_nv,
            Some(&mut dec_sc),
        )
        .unwrap();
        assert_eq!(dec_nv, packed_nvfp4);
        assert_eq!(dec_sc, scales);

        // Two-plane ExactFunnel F32 roundtrip (`4 x 64`).
        let mut raw_f32 = Vec::with_capacity(4 * 64 * 4);
        for i in 0..(4 * 64) {
            let v = ((i as f32) - 100.0) * 0.03125;
            raw_f32.extend_from_slice(&v.to_bits().to_le_bytes());
        }
        let fspec = BitLockV3EncodeSpec {
            role: TensorRole::EmbedOrTiedLmHead,
            native_dtype: DtypeCode::F32,
            m_rows: 4,
            k_cols: 64,
            enable_exact_funnel: true,
            bitwise_strict: true,
            ..BitLockV3EncodeSpec::default()
        };
        let fenc = encode_bitlock_v3(&fspec, &raw_f32).unwrap();
        let mut fdec = Vec::new();
        decode_bitlock_v3(&fenc.desc, &fenc.payload, &mut fdec).unwrap();
        assert_eq!(fdec, raw_f32);
    }

    #[test]
    fn test_wave1a_balanced_dual_s4_fp8_pos_compact_and_compact_delta_i8() {
        // 1. `Dual-INT4` (`ENC_BALANCED_DUAL_S4` when `max_q <= 119` vs `ENC_MIXED_S4_U4` when `120..=127`)
        // and `ENC_COMPACT_DELTA_INT8` (`< 68 B` narrow span) on `block64` (`[16 x 64]` `BF16`, `allow_swizzled = false`).
        let mut raw_bal = Vec::with_capacity(16 * 64 * 2);
        let mut raw_mix = Vec::with_capacity(16 * 64 * 2);
        let mut raw_cd8 = Vec::with_capacity(16 * 64 * 2);
        for _r in 0..16usize {
            for j in 0..64i32 {
                let q_bal = if j == 0 {
                    -128
                } else if j == 1 {
                    119
                } else {
                    (j * 3) - 96
                };
                let q_mix = if j == 0 {
                    -128
                } else if j == 1 {
                    125
                } else {
                    (j * 3) - 96
                };
                let q_cd8 = 20 + (j % 29);
                for (q, dst) in [
                    (q_bal, &mut raw_bal),
                    (q_mix, &mut raw_mix),
                    (q_cd8, &mut raw_cd8),
                ] {
                    let bits = f32_to_bf16_bits_rne_nan_safe((q as f32) * 0.0625f32);
                    dst.extend_from_slice(&bits.to_le_bytes());
                }
            }
        }
        let spec_b64 = BitLockV3EncodeSpec {
            role: TensorRole::GenericNd,
            native_dtype: DtypeCode::BF16,
            m_rows: 16,
            k_cols: 64,
            bitwise_strict: true,
            ..Default::default()
        };
        for (expected_enc, raw_buf) in [
            (ENC_BALANCED_DUAL_S4, &raw_bal),
            (ENC_MIXED_S4_U4, &raw_mix),
            (ENC_COMPACT_DELTA_INT8, &raw_cd8),
        ] {
            let enc = encode_v3_h64_grid(
                &spec_b64,
                AccuracyMode::StrictBitwise,
                raw_buf,
                raw_buf,
                16,
                64,
                false,
            )
            .unwrap();
            assert!(!enc.passthrough_preferred && enc.payload.len() < raw_buf.len());
            let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
            assert!(
                ents.iter().any(|e| e.encoding == expected_enc),
                "expected encoding {} in {:?}",
                expected_enc,
                ents
            );
            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
            assert_eq!(&dec, raw_buf);
        }

        // 2. `ENC_FP8_POS_COMPACT_5B` (`span <= 1`) and `ENC_FP8_POS_COMPACT_6B` (`span == 2`) on `256`-elem `F8E4M3`.
        let mut fp8_5b = [0u8; 256];
        let mut fp8_6b = [0u8; 256];
        for j in 0..256usize {
            let exp5 = 7u8 + ((j & 1) as u8); // span == 1 -> 5-bit compact (`11 B < 16 B`)
            let exp6 = 6u8 + ((j % 3) as u8); // span == 2 -> 6-bit compact (`13 B < 16 B`)
            let mant = (((j * 3 + 1) & 7) as u8).max(5); // > 4-bit signed range so `T2` `INT4` does not intercept
            fp8_5b[j] = (exp5 << 3) | mant;
            fp8_6b[j] = (exp6 << 3) | mant;
        }
        let spec_fp8_16 = BitLockV3EncodeSpec {
            role: TensorRole::NormScaleBias1D,
            native_dtype: DtypeCode::F8E4M3,
            m_rows: 1,
            k_cols: 256,
            bitwise_strict: true,
            disabled_dtypes: DisabledDtypesMask(DisabledDtypesMask::FP4),
            ..Default::default()
        };
        for (expected_enc, raw_slice) in [
            (ENC_FP8_POS_COMPACT_5B, &fp8_5b[..]),
            (ENC_FP8_POS_COMPACT_6B, &fp8_6b[..]),
        ] {
            let enc = encode_bitlock_v3(&spec_fp8_16, raw_slice).unwrap();
            let (_, ents) = parse_v3_payload_directory(&enc.payload).unwrap();
            assert!(ents.iter().any(|e| e.encoding == expected_enc));
            let mut dec = Vec::new();
            decode_bitlock_v3(&enc.desc, &enc.payload, &mut dec).unwrap();
            assert_eq!(dec.as_slice(), raw_slice);
        }
    }
}
