// SPDX-License-Identifier: Apache-2.0
// Copyright (c) 2026 BitLock Maintainers & Contributors
//! GPU-ready `32`-bit aligned weight, activation, and metadata buffer packers for AMD HIP and Vulkan.
//!
//! Pre-packs `BF16` and `F32` octave-decomposed dequantization streams, multi-pass `BAOST-4` sparse
//! `INT4` Matrix-Core general matrix-matrix multiplication (`GEMM`) tile words, column-major `i8`
//! activation words, direct in-register `NVFP4` (`E2M1` + `UE4M3`) matrices, centered `q_hi8 + u_lo4`
//! full-`BF16` Matrix-Core buffers, and native even/odd `BF16` 32-bit pairs with non-empty storage
//! buffer guarantees for headless Vulkan (`wgpu`) binding validation.
//!
//! Used by: `crate::baost4`, `crate::codec`, `crate::backends::{hip, vulkan, cpu}`, `crate::runtime`,
//! `crate::verification`, and `engine/tests/`.
//! Calls: `crate::common::{binary_io, checksum, dtypes, float_formats, gpu_abi_layout}`,
//! `crate::codec::descriptor_types`, and `crate::codec::dyadic_bijections`.

pub use crate::common::gpu_abi_layout::{
    LSI4_EXEC_META_MC_ANY_T0_TILE, LSI4_EXEC_META_MC_ROW_ERR_NONZERO,
};
use crate::common::gpu_abi_layout::{
    BLK_META_DTYPE_MASK, BLK_META_DTYPE_SHIFT, BLK_META_ENC_MASK, BLK_META_H64_BIT,
    BLK_META_ZERO_SENTINEL, LSI4_OUTLIER_WORD_ACTIVE_BIT, LSI4_OUTLIER_WORD_COL_MASK,
    LSI4_OUTLIER_WORD_COL_SHIFT, LSI4_OUTLIER_WORD_EXP8_MASK, LSI4_OUTLIER_WORD_EXP8_SHIFT,
    LSI4_OUTLIER_WORD_MANT12_MASK, LSI4_OUTLIER_WORD_ROW_MASK, LSI4_OUTLIER_WORD_ROW_SHIFT,
    LSI4_OUTLIER_WORD_SIGN_SHIFT, LSI4_POST_SCALE_RT_FLAG_INF, LSI4_POST_SCALE_RT_FLAG_NAN,
    TILE_DIR_FALLBACK_BLOCK64,
};
use crate::codec::descriptor_types::{
    assemble_v3_payload, parse_swizzled_tile_plane_header, parse_v3_payload_directory,
    tile_scale_stride_bytes, unpack_indexed_tier_plane, v3_plane_slice, Bf16WordSlice, DtypeCode,
    FloatFormat, PlaneBuild, RuntimeIntPrecisionTier, TensorRuntimeDesc, V3PlaneEntry,
    ENC_GPU_EXEC_META, ENC_PASSTHROUGH, ENC_TCAS_V2_COMPAT, LSI4_DYADIC_OUTLIER_STRIP_BYTES,
    LSI4_DYADIC_OUTLIER_STRIP_LANES, LSI4_EXEC_META_FLAG_HAS_BLK_DIR_A,
    LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B, LSI4_EXEC_META_FLAG_HAS_CANON_COMP,
    LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS, LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8,
    LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS, LSI4_EXEC_META_FLAG_HAS_MC_BUCKETS,
    LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP,
    LSI4_EXEC_META_FLAG_HAS_SIGN_MASK, LSI4_EXEC_META_FLAG_HAS_TILE_DIR,
    LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR, LSI4_EXEC_META_MC_ALL_SWIZZLED,
    LSI4_EXEC_META_MC_NEEDS_H64, LSI4_EXEC_META_MC_NEEDS_NAT, LSI4_EXEC_META_MC_NEEDS_X_H64_F32,
    LSI4_GPU_EXEC_META_HEADER_BYTES, LSI4_GPU_EXEC_META_MAGIC, LSI4_GPU_EXEC_META_VERSION,
    LSI4_POST_SCALE_FLAG_NEGATIVE, LSI4_POST_SCALE_FLAG_POW2, LSI4_POST_SCALE_FLAG_ZERO,
    Lsi4DyadicOutlierStrip32, Lsi4GpuExecMeta, Lsi4IntPostScale, Lsi4OutlierTileEntry,
    PLANE_FLAG_CSR_PATCH, PLANE_FLAG_H64, PLANE_FLAG_INDEXED_BLOCKS, PLANE_FLAG_PLANE_B,
    PLANE_FLAG_SIDEBAND, PLANE_FLAG_SWIZZLED_EV_OD, PLANE_ID_GPU_EXEC_META,
    PLANE_TIER_ROW_ENVELOPE, PLANE_TIER_SIGN_MASK, TILE_SCALE_BF16_16, TILE_SCALE_EXP8_16,
    TILE_SCALE_F32_16, TILE_SCALE_NONE, TILE_SUBFMT_BF16_SPLIT15_6P6, TILE_SUBFMT_BF16_SPLIT8_6P5,
    TILE_SUBFMT_BF16_TAPERED10, TILE_SUBFMT_BF16_TAPERED9, TILE_SUBFMT_BF16_SH2_SPLIT,
    TILE_SUBFMT_BF16_INT_PEEL,
    TILE_SUBFMT_PRELIM1_BF16_11B,
    TILE_SUBFMT_PRELIM1_FP16_14B, TILE_SUBFMT_PRELIM1_FP32_27B, TILE_SUBFMT_PRELIM1_FP8_7B,
    TILE_SUBFMT_T1_SWMMAC_IU4_2OF4,
    TILE_SUBFMT_T2_ASYM_AFFINE_IU4, TILE_SUBFMT_T2_NVFP4_WMMA_IU8, TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE,
    TILE_SUBFMT_T2_WMMA_IU4_DENSE, TILE_SUBFMT_T3_SPARSE_FINE_IU4, TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC,
    TILE_SUBFMT_T4_SWMMAC_IU8_2OF4, TILE_SUBFMT_T4_WMMA_IU8_DENSE,
    TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4, TILE_SUBFMT_T5_DUAL_16B_IU8,
    TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8, TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4,
    TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4, TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8,
    TILE_SUBFMT_T5_MEMSAVER_SM8_SH4, TILE_SUBFMT_T6_SPLIT3_24B_IU8,
    TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4, TILE_SUBFMT_T6_SPLIT4_32B_IU8,
};
use crate::codec::dyadic_bijections::{
    decompose_block_16, encode_quad_3mode, split_q_to_nibbles, OctavePass,
};
use crate::common::binary_io::{pad256, pad8};
use crate::common::checksum::crc32c;
use std::mem::size_of;

/// `32`-bit aligned GPU storage buffers for bit-exact `BF16` count-leading-zeros (`clz`) octave dequantization
/// (`lsi4_dequant_bf16` on AMD HIP and `Pipeline 1` in Vulkan `WGSL`).
///
/// Used by: `pack_bf16_for_gpu_dequant`, `crate::backends::{hip, vulkan}`, and `crate::verification`.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct GpuDequantBuffersBf16 {
    /// Number of packed `BF16` element pairs (`num_elems / 2`).
    pub num_pairs: u32,
    /// Per-16-element-block pass start/end indices (`len == num_blocks + 1`) into `pass_headers` pairs.
    pub block_pass_offsets: Vec<u32>,
    /// Interleaved `[e_max, modes_and_selectors]` `u32` pairs (`2 * total_passes` words).
    pub pass_headers: Vec<u32>,
    /// Packed 4-bit nibble slices (`6` `u32` words = `3` slices x `2` words per pass).
    pub pass_slices: Vec<u32>,
    /// Per-block escape start/end indices (`len == num_blocks + 1`) into `esc_entries`.
    pub block_esc_offsets: Vec<u32>,
    /// Packed `(lane_idx_4b | (raw_bf16_16b << 16))` escape words.
    pub esc_entries: Vec<u32>,
}

/// `32`-bit aligned GPU storage buffers for bit-exact `F32` count-leading-zeros (`clz`) octave dequantization
/// (`lsi4_dequant_f32` on AMD HIP and `Pipeline 2` in Vulkan `WGSL`).
///
/// Used by: `pack_f32_for_gpu_dequant`, `crate::backends::{hip, vulkan}`, and `crate::verification`.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct GpuDequantBuffersF32 {
    /// Total scalar `F32` elements (`multiple of 16`).
    pub num_elems: u32,
    /// Per-16-element-block pass start/end indices (`len == num_blocks + 1`) into `pass_headers` pairs.
    pub block_pass_offsets: Vec<u32>,
    /// Interleaved `[e_max, modes_and_selectors]` `u32` pairs (`2 * total_passes` words).
    pub pass_headers: Vec<u32>,
    /// Packed 4-bit nibble slices (`14` `u32` words = `7` slices x `2` words per pass).
    pub pass_slices: Vec<u32>,
    /// Per-block escape start/end indices (`len == num_blocks + 1`) into `esc_indices` / `esc_raw_bits`.
    pub block_esc_offsets: Vec<u32>,
    /// Intra-block lane indices (`0..15`) of escaped elements.
    pub esc_indices: Vec<u32>,
    /// Verbatim 32-bit IEEE-754 `F32` bit patterns of escaped elements.
    pub esc_raw_bits: Vec<u32>,
}

/// `32`-bit aligned GPU storage buffers for tiled `BAOST-4` 2-of-4 sparse `INT4` Matrix-Core `GEMM`.
///
/// Used by: `pack_matrix_for_gpu_gemm`, `crate::backends::{hip, vulkan, cpu}`, and `crate::verification`.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct GpuGemmBuffers {
    /// Matrix row count (`M`, multiple of `16`).
    pub m: u32,
    /// Matrix reduction column count (`K`, multiple of `16`).
    pub k: u32,
    /// Number of 4-bit mantissa slices per pass (`2`, `3`, `4`, or `7`).
    pub n_slices: u32,
    /// Power-of-two exponent applied to quantized `i8` activations (`x_real = x_i8 * 2^act_scale_exp`).
    pub act_scale_exp: i32,
    /// Source floating-point format (`FloatFormat`).
    pub fmt: FloatFormat,
    /// Offsets (`len == (M/16)*(K/16) + 1`) into `16`-row tile passes.
    pub tile_pass_offsets: Vec<u32>,
    /// Per-row packed `(quad_modes_8b | (quad_sels_16b << 8))` words (`16` per tile-pass).
    pub tp_modes_sels: Vec<u32>,
    /// Per-row combined dyadic exponent shift `(e_max - bias - p_bits - 3 + act_scale_exp)` (`16` per tile-pass).
    pub tp_exp_shifts: Vec<i32>,
    /// Coalesced nibble slice words (`n_slices * 32` `u32` words per tile-pass).
    pub tp_slices: Vec<u32>,
    /// Per-row Compressed Sparse Row (`CSR`) escape offsets (`len == M + 1`).
    pub row_esc_offsets: Vec<u32>,
    /// Column `k` indices of escaped non-normal weights.
    pub esc_k_indices: Vec<u32>,
    /// Decoded `f32` values of escaped non-normal weights.
    pub esc_w_f32: Vec<f32>,
}

/// Pack a single 16-element `OctavePass` into `(modes_and_selectors_u32, slice_words_u32[2 * n_slices])`.
///
/// Mathematical exactness: Bits `0..7` store the four 2-bit quad modes (`0`, `1`, `2`), bits `8..23`
/// store the 4-bit 2-of-4 selector nibbles at `8 + 4 * q_idx`, and `words[r * 2 + w_idx]` packs active
/// lane nibbles densely (`<= 16` nibbles = `2` `u32` words per slice `r`).
///
/// Used by: `pack_bf16_for_gpu_dequant`, `pack_f32_for_gpu_dequant`, and `pack_matrix_for_gpu_gemm`.
/// Calls: `encode_quad_3mode`, `split_q_to_nibbles`.
fn pack_pass_words_for_gpu(pass: &OctavePass, n_slices: usize) -> (u32, Vec<u32>) {
    let mut modes_sels = 0u32;
    let mut words = vec![0u32; n_slices * 2];
    let mut nib_cursor = 0usize;

    for q_idx in 0..4 {
        let quad = [
            pass.q[q_idx * 4],
            pass.q[q_idx * 4 + 1],
            pass.q[q_idx * 4 + 2],
            pass.q[q_idx * 4 + 3],
        ];
        let enc = encode_quad_3mode(&quad);
        modes_sels |= (enc.mode as u32) << (2 * q_idx);
        if let Some(sel) = enc.selector {
            modes_sels |= (sel as u32) << (8 + 4 * q_idx);
        }
        let mut nibs = [0u8; 7];
        for i in 0..enc.active_len {
            split_q_to_nibbles(enc.active_vals[i], n_slices, &mut nibs);
            let w_idx = nib_cursor / 8;
            let shift = (nib_cursor % 8) * 4;
            for r in 0..n_slices {
                words[r * 2 + w_idx] |= ((nibs[r] & 0xF) as u32) << shift;
            }
            nib_cursor += 1;
        }
    }
    (modes_sels, words)
}

/// Decompose and pack `raw_bf16` (`len % 16 == 0`) into `GpuDequantBuffersBf16` for GPU `clz` dequantization.
///
/// Used by: `crate::verification::gpu_verify_suite` and GPU dequantization tests.
/// Calls: `FloatFormat::spec`, `decompose_block_16`, `pack_pass_words_for_gpu`.
pub fn pack_bf16_for_gpu_dequant(raw_bf16: &[u16]) -> GpuDequantBuffersBf16 {
    assert_eq!(
        raw_bf16.len() % 16,
        0,
        "GPU BF16 dequant expects multiple of 16 elements"
    );
    let spec = FloatFormat::BF16.spec();
    let num_blocks = raw_bf16.len() / 16;

    let mut block_pass_offsets = Vec::with_capacity(num_blocks + 1);
    let mut pass_headers = Vec::new();
    let mut pass_slices = Vec::new();
    let mut block_esc_offsets = Vec::with_capacity(num_blocks + 1);
    let mut esc_entries = Vec::new();
    let mut escapes = Vec::new();

    for blk in 0..num_blocks {
        block_pass_offsets.push((pass_headers.len() / 2) as u32);
        block_esc_offsets.push(esc_entries.len() as u32);

        let mut raw_blk = [0u32; 16];
        for j in 0..16 {
            raw_blk[j] = raw_bf16[blk * 16 + j] as u32;
        }
        escapes.clear();
        let passes = decompose_block_16(&spec, &raw_blk, &mut escapes);
        for pass in &passes {
            let (modes_sels, words) = pack_pass_words_for_gpu(pass, 3);
            pass_headers.push(pass.e_max as u32);
            pass_headers.push(modes_sels);
            pass_slices.extend_from_slice(&words);
        }
        for &(j, raw16) in &escapes {
            esc_entries.push((j as u32 & 0xF) | ((raw16 & 0xFFFF) << 16));
        }
    }
    block_pass_offsets.push((pass_headers.len() / 2) as u32);
    block_esc_offsets.push(esc_entries.len() as u32);

    if pass_headers.is_empty() {
        pass_headers.extend_from_slice(&[0, 0]);
        pass_slices.resize(6, 0);
    }
    if esc_entries.is_empty() {
        esc_entries.push(0);
    }

    GpuDequantBuffersBf16 {
        num_pairs: (raw_bf16.len() / 2) as u32,
        block_pass_offsets,
        pass_headers,
        pass_slices,
        block_esc_offsets,
        esc_entries,
    }
}

/// Decompose and pack `raw_f32_bits` (`len % 16 == 0`) into `GpuDequantBuffersF32` for GPU `clz` dequantization.
///
/// Used by: `crate::verification::gpu_verify_suite` and GPU dequantization tests.
/// Calls: `FloatFormat::spec`, `decompose_block_16`, `pack_pass_words_for_gpu`.
pub fn pack_f32_for_gpu_dequant(raw_f32_bits: &[u32]) -> GpuDequantBuffersF32 {
    assert_eq!(
        raw_f32_bits.len() % 16,
        0,
        "GPU F32 dequant expects multiple of 16 elements"
    );
    let spec = FloatFormat::F32.spec();
    let num_blocks = raw_f32_bits.len() / 16;

    let mut block_pass_offsets = Vec::with_capacity(num_blocks + 1);
    let mut pass_headers = Vec::new();
    let mut pass_slices = Vec::new();
    let mut block_esc_offsets = Vec::with_capacity(num_blocks + 1);
    let mut esc_indices = Vec::new();
    let mut esc_raw_bits = Vec::new();
    let mut escapes = Vec::new();

    for blk in 0..num_blocks {
        block_pass_offsets.push((pass_headers.len() / 2) as u32);
        block_esc_offsets.push(esc_indices.len() as u32);

        let mut raw_blk = [0u32; 16];
        raw_blk.copy_from_slice(&raw_f32_bits[blk * 16..(blk + 1) * 16]);
        escapes.clear();
        let passes = decompose_block_16(&spec, &raw_blk, &mut escapes);
        for pass in &passes {
            let (modes_sels, words) = pack_pass_words_for_gpu(pass, 7);
            pass_headers.push(pass.e_max as u32);
            pass_headers.push(modes_sels);
            pass_slices.extend_from_slice(&words);
        }
        for &(j, raw32) in &escapes {
            esc_indices.push(j as u32);
            esc_raw_bits.push(raw32);
        }
    }
    block_pass_offsets.push((pass_headers.len() / 2) as u32);
    block_esc_offsets.push(esc_indices.len() as u32);

    if pass_headers.is_empty() {
        pass_headers.extend_from_slice(&[0, 0]);
        pass_slices.resize(14, 0);
    }
    if esc_indices.is_empty() {
        esc_indices.push(0);
        esc_raw_bits.push(0);
    }

    GpuDequantBuffersF32 {
        num_elems: raw_f32_bits.len() as u32,
        block_pass_offsets,
        pass_headers,
        pass_slices,
        block_esc_offsets,
        esc_indices,
        esc_raw_bits,
    }
}

/// Decompose and pack an `[m, k]` (`m % 16 == 0`, `k % 16 == 0`) weight matrix `raw_w_elements`
/// of format `fmt` (`<= 32` bits) into `GpuGemmBuffers` with pre-folded `act_scale_exp`.
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `FloatFormat::spec`, `decompose_block_16`, `FloatFormat::raw_bits_to_f32`, `pack_pass_words_for_gpu`.
pub fn pack_matrix_for_gpu_gemm(
    fmt: FloatFormat,
    raw_w_elements: &[u32],
    m: usize,
    k: usize,
    act_scale_exp: i32,
) -> GpuGemmBuffers {
    assert!(
        m % 16 == 0 && k % 16 == 0,
        "M and K must be multiples of 16"
    );
    assert_eq!(raw_w_elements.len(), m * k);
    let spec = fmt.spec();
    let num_tiles_m = m / 16;
    let num_k_blocks = k / 16;

    let mut tile_pass_offsets = Vec::with_capacity(num_tiles_m * num_k_blocks + 1);
    let mut tp_modes_sels = Vec::new();
    let mut tp_exp_shifts = Vec::new();
    let mut tp_slices = Vec::new();

    let mut row_escapes: Vec<Vec<(u32, f32)>> = vec![Vec::new(); m];
    let mut blk_escapes = Vec::new();

    for tile_m in 0..num_tiles_m {
        for blk in 0..num_k_blocks {
            tile_pass_offsets.push((tp_modes_sels.len() / 16) as u32);

            let mut row_passes: Vec<Vec<OctavePass>> = Vec::with_capacity(16);
            let mut max_p = 0usize;
            for r_local in 0..16 {
                let row = tile_m * 16 + r_local;
                let base = row * k + blk * 16;
                let mut raw_blk = [0u32; 16];
                raw_blk.copy_from_slice(&raw_w_elements[base..base + 16]);
                blk_escapes.clear();
                let passes = decompose_block_16(&spec, &raw_blk, &mut blk_escapes);
                for &(j, raw_val) in &blk_escapes {
                    row_escapes[row].push(((blk * 16 + j) as u32, fmt.raw_bits_to_f32(raw_val)));
                }
                if passes.len() > max_p {
                    max_p = passes.len();
                }
                row_passes.push(passes);
            }

            for p_idx in 0..max_p {
                let tp_idx = tp_modes_sels.len() / 16;
                let slice_base = tp_idx * spec.n_slices * 32;
                tp_slices.resize(slice_base + spec.n_slices * 32, 0u32);

                for r_local in 0..16 {
                    if p_idx < row_passes[r_local].len() {
                        let pass = &row_passes[r_local][p_idx];
                        let (ms, words) = pack_pass_words_for_gpu(pass, spec.n_slices);
                        tp_modes_sels.push(ms);
                        let exp_shift = (pass.e_max as i32)
                            - spec.bias
                            - (spec.p_bits as i32)
                            - 3
                            + act_scale_exp;
                        tp_exp_shifts.push(exp_shift);
                        for s_r in 0..spec.n_slices {
                            let dst = slice_base + s_r * 32 + r_local * 2;
                            tp_slices[dst] = words[s_r * 2];
                            tp_slices[dst + 1] = words[s_r * 2 + 1];
                        }
                    } else {
                        tp_modes_sels.push(0u32);
                        tp_exp_shifts.push(0i32);
                    }
                }
            }
        }
    }
    tile_pass_offsets.push((tp_modes_sels.len() / 16) as u32);

    let mut row_esc_offsets = Vec::with_capacity(m + 1);
    let mut esc_k_indices = Vec::new();
    let mut esc_w_f32 = Vec::new();
    for row in 0..m {
        row_esc_offsets.push(esc_k_indices.len() as u32);
        for &(k_idx, w_val) in &row_escapes[row] {
            esc_k_indices.push(k_idx);
            esc_w_f32.push(w_val);
        }
    }
    row_esc_offsets.push(esc_k_indices.len() as u32);

    if tp_modes_sels.is_empty() {
        tp_modes_sels.resize(16, 0);
        tp_exp_shifts.resize(16, 0);
        tp_slices.resize(spec.n_slices * 32, 0);
    }
    if esc_k_indices.is_empty() {
        esc_k_indices.push(0);
        esc_w_f32.push(0.0);
    }

    GpuGemmBuffers {
        m: m as u32,
        k: k as u32,
        n_slices: spec.n_slices as u32,
        act_scale_exp,
        fmt,
        tile_pass_offsets,
        tp_modes_sels,
        tp_exp_shifts,
        tp_slices,
        row_esc_offsets,
        esc_k_indices,
        esc_w_f32,
    }
}

/// Transpose and pack row-major `x_rowmajor_i8` (`[k, n]`, `k % 4 == 0`) into column-major `u32`
/// words (`[n, k / 4]`, four consecutive `k` rows per little-endian `u32`).
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: None.
pub fn pack_activations_i8_colmajor(x_rowmajor_i8: &[i8], k: usize, n: usize) -> Vec<u32> {
    assert_eq!(x_rowmajor_i8.len(), k * n);
    assert_eq!(k % 4, 0);
    let k_words = k / 4;
    let mut out = vec![0u32; n * k_words];
    for col in 0..n {
        for kw in 0..k_words {
            let b0 = x_rowmajor_i8[(kw * 4) * n + col] as u8 as u32;
            let b1 = x_rowmajor_i8[(kw * 4 + 1) * n + col] as u8 as u32;
            let b2 = x_rowmajor_i8[(kw * 4 + 2) * n + col] as u8 as u32;
            let b3 = x_rowmajor_i8[(kw * 4 + 3) * n + col] as u8 as u32;
            out[col * k_words + kw] = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        }
    }
    out
}

/// `32`-bit coalesced GPU buffers for direct in-register `NVFP4` (`E2M1` + `UE4M3` + `tensor_scale_s2`)
/// `GEMV` and `GEMM` kernels (`lsi4_nvfp4_inreg_gemv_f32` / `lsi4_swmmac_nvfp4_inreg_gemm_f32`).
///
/// Used by: `pack_direct_nvfp4_matrix`, `crate::backends::cpu`, `crate::verification`, and `engine/tests/exhaustive_parity.rs`.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct DirectNvfp4Matrix {
    /// Matrix row count (`M`).
    pub m: u32,
    /// Matrix reduction column count (`K`, multiple of `16`).
    pub k: u32,
    /// Packed `E2M1` nibbles (`8` weights per `u32`, length `M * (K / 8)`).
    pub w_nvfp4_u32: Vec<u32>,
    /// Packed `UE4M3` micro-scales (`4` 16-weight block scales per `u32`).
    pub w_scale_e4m3_pk: Vec<u32>,
    /// Global `f32` second-level tensor scale `s2`.
    pub tensor_scale_s2: f32,
}

/// Pack `packed_u8` (`M * (K / 2)` `E2M1` bytes) and `scales_e4m3` (`M * (K / 16)` `UE4M3` bytes)
/// into `32`-bit aligned `DirectNvfp4Matrix` buffers.
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `u32::from_le_bytes`.
pub fn pack_direct_nvfp4_matrix(
    packed_u8: &[u8],
    scales_e4m3: &[u8],
    tensor_scale_s2: f32,
    m: usize,
    k: usize,
) -> DirectNvfp4Matrix {
    assert_eq!(k % 16, 0, "DirectNvfp4Matrix requires K % 16 == 0");
    assert_eq!(packed_u8.len(), m * (k / 2), "packed_u8 length mismatch");
    assert_eq!(
        scales_e4m3.len(),
        m * (k / 16),
        "scales_e4m3 length mismatch"
    );

    let mut w_nvfp4_u32 = Vec::with_capacity(packed_u8.len() / 4);
    for ch in packed_u8.chunks_exact(4) {
        w_nvfp4_u32.push(u32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]));
    }

    let mut w_scale_e4m3_pk = Vec::with_capacity(scales_e4m3.len().div_ceil(4));
    for ch in scales_e4m3.chunks(4) {
        let mut word = 0u32;
        for (i, &b) in ch.iter().enumerate() {
            word |= (b as u32) << (8 * i);
        }
        w_scale_e4m3_pk.push(word);
    }
    if w_scale_e4m3_pk.is_empty() {
        w_scale_e4m3_pk.push(0);
    }

    DirectNvfp4Matrix {
        m: m as u32,
        k: k as u32,
        w_nvfp4_u32,
        w_scale_e4m3_pk,
        tensor_scale_s2,
    }
}

/// `32`-bit aligned GPU buffers for lossless centered `q_hi8 + u_lo4` full-`BF16` Matrix-Core `GEMM`
/// (`lsi4_swmmac_tcas_full_bf16_gemm_f32`).
///
/// Mathematical exactness: Splits each 4-octave shifted normal significand `q` via
/// `q_hi8 = (q + 7).div_euclid(16)` in `[-128, +127]` and `u_lo4 = (q - 16 * q_hi8) + 7` in `[0, 15]`
/// (`16 * q_hi8 + (u_lo4 - 7) == q` for `q != 0`, and `(0, 0)` for `q == 0`), routing `delta > 3`
/// normal weights to `tail_*` and non-normals (`exp == 0 | 255`) to `esc_*`.
///
/// Used by: `pack_tcas_full_bf16_for_gpu_gemm`, `crate::backends::cpu`, `crate::verification`,
/// and `engine/tests/exhaustive_parity.rs`.
/// Calls: None.
#[derive(Debug, Clone)]
pub struct TcasFullBf16GpuBuffers {
    /// Matrix row count (`M`).
    pub m: u32,
    /// Matrix reduction column count (`K`, multiple of `16`).
    pub k: u32,
    /// Activation power-of-two exponent offset (`0` default).
    pub act_scale_exp: i32,
    /// Packed `q_hi8` signed bytes (`4` per `u32`, length `M * (K / 4)`).
    pub w_qhi8_u32: Vec<u32>,
    /// Packed `u_lo4` unsigned nibbles (`8` per `u32`, length `M * (K / 8)`).
    pub w_ulo4_u32: Vec<u32>,
    /// Packed per-16-element `e_max` bytes (`4` per `u32`).
    pub w_emax_pk: Vec<u32>,
    /// Per-row `delta > 3` normal tail offsets (`len == M + 1`).
    pub row_tail_offsets: Vec<u32>,
    /// Column `k` indices of `delta > 3` normal tail weights.
    pub tail_k_indices: Vec<u32>,
    /// Packed `((exp << 8) | (sign << 7) | mant)` metadata of `delta > 3` normal tail weights.
    pub tail_sm8_meta: Vec<u32>,
    /// Per-row non-normal escape offsets (`len == M + 1`).
    pub row_esc_offsets: Vec<u32>,
    /// Column `k` indices of non-normal escape weights.
    pub esc_k_indices: Vec<u32>,
    /// Verbatim `BF16` bits shifted into bits `16..31` (`(raw16 as u32) << 16`).
    pub esc_raw_hi16: Vec<u32>,
}

/// Pack `[m, k]` (`k % 16 == 0`) `BF16` weights (`&[u16]` or `&[u32]` via `Bf16WordSlice`) into
/// `TcasFullBf16GpuBuffers`.
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `Bf16WordSlice::bf16_len`, `Bf16WordSlice::bf16_at`, `i32::div_euclid`, `u32::from_le_bytes`.
pub fn pack_tcas_full_bf16_for_gpu_gemm<W: Bf16WordSlice + ?Sized>(
    raw_bf16: &W,
    m: usize,
    k: usize,
) -> TcasFullBf16GpuBuffers {
    assert_eq!(k % 16, 0, "TcasFullBf16GpuBuffers requires K % 16 == 0");
    assert_eq!(raw_bf16.bf16_len(), m * k, "raw_bf16 element count mismatch");

    let num_blks = k / 16;
    let qwords_per_row = k / 4;
    let u4words_per_row = k / 8;

    let mut w_qhi8_u32 = vec![0u32; m * qwords_per_row];
    let mut w_ulo4_u32 = vec![0u32; m * u4words_per_row];
    let mut emax_bytes = vec![0u8; m * num_blks];

    let mut row_tail_offsets = Vec::with_capacity(m + 1);
    let mut tail_k_indices = Vec::new();
    let mut tail_sm8_meta = Vec::new();

    let mut row_esc_offsets = Vec::with_capacity(m + 1);
    let mut esc_k_indices = Vec::new();
    let mut esc_raw_hi16 = Vec::new();

    for row in 0..m {
        row_tail_offsets.push(tail_k_indices.len() as u32);
        row_esc_offsets.push(esc_k_indices.len() as u32);

        for blk in 0..num_blks {
            let mut emax = 0u8;
            let mut blk_raw = [0u16; 16];
            for j in 0..16 {
                let raw16 = raw_bf16.bf16_at(row * k + blk * 16 + j);
                blk_raw[j] = raw16;
                if raw16 != 0 {
                    let exp = ((raw16 >> 7) & 0xFF) as u8;
                    if (1..=254).contains(&exp) && exp > emax {
                        emax = exp;
                    }
                }
            }
            emax_bytes[row * num_blks + blk] = emax;

            let mut q_hi8 = [0i8; 16];
            let mut u_lo4 = [0u8; 16];

            for j in 0..16 {
                let raw16 = blk_raw[j];
                if raw16 == 0 {
                    continue;
                }
                let k_idx = (blk * 16 + j) as u32;
                let sign = (raw16 >> 15) & 1;
                let exp = ((raw16 >> 7) & 0xFF) as u8;
                let mant = (raw16 & 0x7F) as i32;

                if exp == 0 || exp == 255 {
                    esc_k_indices.push(k_idx);
                    esc_raw_hi16.push((raw16 as u32) << 16);
                } else {
                    let delta = emax - exp;
                    if delta <= 3 {
                        let m_signed = if sign != 0 { -(128 | mant) } else { 128 | mant };
                        let q = m_signed << (3 - delta);
                        let qh = (q + 7).div_euclid(16);
                        debug_assert!(
                            (-128..=-8).contains(&qh) || (8..=127).contains(&qh),
                            "top-4 centered split {} fell inside [-7, +7] or overflowed i8 for Q={}",
                            qh,
                            q
                        );
                        let ul = (q - 16 * qh) + 7;
                        debug_assert!((0..=15).contains(&ul), "u_lo4 {} out of 0..=15", ul);
                        q_hi8[j] = qh as i8;
                        u_lo4[j] = ul as u8;
                    } else {
                        tail_k_indices.push(k_idx);
                        let meta = ((exp as u32) << 8) | ((sign as u32) << 7) | (mant as u32);
                        tail_sm8_meta.push(meta);
                    }
                }
            }

            let qw_base = row * qwords_per_row + blk * 4;
            for w_idx in 0..4 {
                w_qhi8_u32[qw_base + w_idx] = u32::from_le_bytes([
                    q_hi8[w_idx * 4] as u8,
                    q_hi8[w_idx * 4 + 1] as u8,
                    q_hi8[w_idx * 4 + 2] as u8,
                    q_hi8[w_idx * 4 + 3] as u8,
                ]);
            }

            let uw_base = row * u4words_per_row + blk * 2;
            let mut u0 = 0u32;
            let mut u1 = 0u32;
            for j in 0..8 {
                u0 |= ((u_lo4[j] & 0xF) as u32) << (4 * j);
                u1 |= ((u_lo4[8 + j] & 0xF) as u32) << (4 * j);
            }
            w_ulo4_u32[uw_base] = u0;
            w_ulo4_u32[uw_base + 1] = u1;
        }
    }
    row_tail_offsets.push(tail_k_indices.len() as u32);
    row_esc_offsets.push(esc_k_indices.len() as u32);

    let mut w_emax_pk = Vec::with_capacity(emax_bytes.len().div_ceil(4));
    for ch in emax_bytes.chunks(4) {
        let mut word = 0u32;
        for (i, &b) in ch.iter().enumerate() {
            word |= (b as u32) << (8 * i);
        }
        w_emax_pk.push(word);
    }
    if w_emax_pk.is_empty() {
        w_emax_pk.push(0);
    }
    if tail_k_indices.is_empty() {
        tail_k_indices.push(0);
        tail_sm8_meta.push(0);
    }
    if esc_k_indices.is_empty() {
        esc_k_indices.push(0);
        esc_raw_hi16.push(0);
    }

    TcasFullBf16GpuBuffers {
        m: m as u32,
        k: k as u32,
        act_scale_exp: 0,
        w_qhi8_u32,
        w_ulo4_u32,
        w_emax_pk,
        row_tail_offsets,
        tail_k_indices,
        tail_sm8_meta,
        row_esc_offsets,
        esc_k_indices,
        esc_raw_hi16,
    }
}

/// Pack an even number of `BF16` elements into `32`-bit pairs (`low 16 = w[2*i]`, `high 16 = w[2*i + 1]`)
/// for native `BF16` reference `GEMV` and `GEMM` kernels (`lsi4_native_bf16_gemv_f32` / `lsi4_native_bf16_gemm_f32`).
///
/// Used by: `crate::verification::gpu_verify_suite` and `engine/tests/exhaustive_parity.rs`.
/// Calls: `Bf16WordSlice::bf16_len`, `Bf16WordSlice::bf16_at`.
pub fn pack_native_bf16_pairs<W: Bf16WordSlice + ?Sized>(raw_bf16: &W) -> Vec<u32> {
    let n = raw_bf16.bf16_len();
    assert_eq!(
        n % 2,
        0,
        "pack_native_bf16_pairs requires even number of elements"
    );
    let mut out = Vec::with_capacity(n / 2);
    for i in 0..(n / 2) {
        let w_lo = raw_bf16.bf16_at(2 * i) as u32;
        let w_hi = raw_bf16.bf16_at(2 * i + 1) as u32;
        out.push(w_lo | (w_hi << 16));
    }
    out
}

// ============================================================================
// Stage 2: Offline 256-Byte `PLANE_ID_GPU_EXEC_META`, Exact `(sig24, exp2)`
// Post-Scales, 32-Lane 4-Byte Dyadic Integer Outlier Strips & Scale-Folded
// `next_up` `ExactFunnel` Bounds
// ============================================================================

/// Pack a `V3PlaneEntry` `(encoding, elem_dtype, PLANE_FLAG_H64)` into a 32-bit GPU block-64 directory metadata word.
#[inline]
pub const fn pack_v3_block64_meta_word(e: &V3PlaneEntry) -> u32 {
    ((e.encoding as u32) & BLK_META_ENC_MASK)
        | (((e.elem_dtype as u32) & BLK_META_DTYPE_MASK) << BLK_META_DTYPE_SHIFT)
        | (if (e.plane_flags & PLANE_FLAG_H64) != 0 {
            BLK_META_H64_BIT
        } else {
            0
        })
}

/// Build a `[offset_u32, meta_u32]` (`2 * total_b64` words) block-64 directory table across `planes_with_slices`,
/// initializing unpopulated blocks to `BLK_META_ZERO_SENTINEL`.
pub fn build_v3_block64_dir_words(
    planes_with_slices: &[(V3PlaneEntry, &[u8])],
    total_b64: usize,
) -> Result<Vec<u32>, String> {
    let mut dir = vec![0u32; total_b64 * 2];
    for b in 0..total_b64 {
        dir[b * 2 + 1] = BLK_META_ZERO_SENTINEL;
    }
    for &(fe, sl) in planes_with_slices {
        let bmeta = pack_v3_block64_meta_word(&fe);
        if (fe.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
            let (count, fixed_stride, idx_slice, bodies, offsets_opt) =
                unpack_indexed_tier_plane(sl)?;
            let bodies_rel = (bodies.as_ptr() as usize - sl.as_ptr() as usize) as u32;
            let bodies_base = fe.offset_u32 + bodies_rel;
            for i in 0..count {
                let blk_id =
                    u32::from_le_bytes(idx_slice[i * 4..i * 4 + 4].try_into().unwrap()) as usize;
                if blk_id < total_b64 {
                    let rel = if fixed_stride > 0 {
                        (i * fixed_stride) as u32
                    } else {
                        let offs = offsets_opt.unwrap();
                        u32::from_le_bytes(offs[i * 4..i * 4 + 4].try_into().unwrap())
                    };
                    dir[blk_id * 2] = bodies_base + rel;
                    dir[blk_id * 2 + 1] = bmeta;
                }
            }
        } else {
            let stride = (sl.len() / total_b64) as u32;
            for blk_id in 0..total_b64 {
                dir[blk_id * 2] = fe.offset_u32 + (blk_id as u32) * stride;
                dir[blk_id * 2 + 1] = bmeta;
            }
        }
    }
    Ok(dir)
}

/// Encode `(s2, post_scale)` into a normalized 32-bit integer significand `ps_sig32` (`[2^31, 2^32)`)
/// and packed `(exp2_i16, flags_u16)` word (`val = (-1)^neg * ps_sig32 * 2^(exp2_i16 - 32)`),
/// preserving exact 24-bit single-scale bit patterns (`0` double rounding) and sticky LSB on
/// 48-bit two-scale products, plus `+-0.0`, `+-Inf`, and `NaN` (`0 * Inf = NaN`) runtime flags.
#[inline]
pub fn encode_runtime_int_post_scale_sig32(s2: f32, post_scale: f32) -> (u32, u32) {
    let neg_flag = if (((s2.to_bits() ^ post_scale.to_bits()) >> 31) & 1u32) != 0 {
        u32::from(LSI4_POST_SCALE_FLAG_NEGATIVE)
    } else {
        0u32
    };
    let prod = (s2 as f64) * (post_scale as f64);
    if prod.is_nan() {
        return (0u32, LSI4_POST_SCALE_RT_FLAG_NAN << 16);
    }
    if prod.is_infinite() {
        return (0u32, (neg_flag | LSI4_POST_SCALE_RT_FLAG_INF) << 16);
    }
    let bits64 = prod.to_bits();
    let mag64 = bits64 & 0x7FFF_FFFF_FFFF_FFFFu64;
    if mag64 == 0 {
        return (0u32, (neg_flag | u32::from(LSI4_POST_SCALE_FLAG_ZERO)) << 16);
    }
    let eraw = ((mag64 >> 52) & 0x7FF) as i32;
    let frac = mag64 & 0x000F_FFFF_FFFF_FFFFu64;
    let (sig53, exp2_top) = if eraw == 0 {
        let lz = frac.leading_zeros() as i32 - 11;
        (frac << lz, -1021 - lz)
    } else {
        ((1u64 << 52) | frac, eraw - 1022)
    };
    let rem21 = sig53 & ((1u64 << 21) - 1);
    let sig32 = ((sig53 >> 21) as u32) | u32::from(rem21 != 0);
    let pow2_flag = if sig32 == 0x8000_0000u32 {
        u32::from(LSI4_POST_SCALE_FLAG_POW2)
    } else {
        0u32
    };
    let exp16 = (exp2_top.clamp(-32768, 32767) as i16 as u16) as u32;
    (sig32, exp16 | ((neg_flag | pow2_flag) << 16))
}

/// Decompose a single IEEE-754 `f32` scalar `scale` into an exact `(sig24_u32, exp2_i16, flags_u16)`
/// integer post-scale (`Lsi4IntPostScale`) matching Lean `sticky_i64_dtype_matched_rne_exact`:
/// `|scale| == (sig24_u32 / 2^24) * 2^exp2_i16` with `0 <= sig24_u32 < 2^24` (`0` approximation error
/// across all normal, subnormal, and signed-zero `f32` inputs).
///
/// Used by: `combine_scales_to_int_post_scale`, `crate::backends::cpu::{avx512_kernels, swizzled_tile_cpu}`,
/// `crate::backends::vulkan::pipelines`, and `crate::runtime::{plan_binder, moe_executor}`.
/// Calls: `f32::to_bits`, `u32::leading_zeros`.
#[inline]
pub fn decompose_f32_to_int_post_scale(scale: f32) -> Lsi4IntPostScale {
    let bits = scale.to_bits();
    let sign = (bits >> 31) != 0;
    let exp8 = (bits >> 23) & 0xFF;
    let mant23 = bits & 0x7F_FFFF;
    let neg_flag = if sign { LSI4_POST_SCALE_FLAG_NEGATIVE } else { 0 };

    if exp8 == 0xFF || (exp8 == 0 && mant23 == 0) {
        return Lsi4IntPostScale {
            sig24_u32: 0,
            exp2_i16: 0,
            flags_u16: LSI4_POST_SCALE_FLAG_ZERO | neg_flag,
        };
    }
    if exp8 == 0 {
        let shift = mant23.leading_zeros() - 8;
        let sig24 = mant23 << shift;
        let pow2_flag = if sig24 == (1u32 << 23) {
            LSI4_POST_SCALE_FLAG_POW2
        } else {
            0
        };
        return Lsi4IntPostScale {
            sig24_u32: sig24,
            exp2_i16: -125i16 - (shift as i16),
            flags_u16: neg_flag | pow2_flag,
        };
    }
    let sig24 = (1u32 << 23) | mant23;
    let pow2_flag = if mant23 == 0 {
        LSI4_POST_SCALE_FLAG_POW2
    } else {
        0
    };
    Lsi4IntPostScale {
        sig24_u32: sig24,
        exp2_i16: (exp8 as i16) - 126,
        flags_u16: neg_flag | pow2_flag,
    }
}

/// Decompose a finite `f64` scalar `scale` directly into a `24`-bit `Lsi4IntPostScale` (`sig24_u32 < 2^24`)
/// with a single Round-to-Nearest-Even (`RNE`) step from `53` bits to `24` bits and full `i16` exponent range.
///
/// Used by: `combine_scales_to_int_post_scale`, `try_attach_gpu_exec_meta_to_payload`,
/// `crate::backends::cpu::avx512_kernels`, and `crate::runtime::{plan_binder, moe_executor}`.
/// Calls: `f64::to_bits`, `u64::leading_zeros`.
#[inline]
pub fn decompose_f64_to_int_post_scale(scale: f64) -> Lsi4IntPostScale {
    let bits = scale.to_bits();
    let sign = (bits >> 63) != 0;
    let exp11 = ((bits >> 52) & 0x7FF) as i32;
    let mant52 = bits & 0x000F_FFFF_FFFF_FFFF;
    let neg_flag = if sign { LSI4_POST_SCALE_FLAG_NEGATIVE } else { 0 };

    if exp11 == 0x7FF || (exp11 == 0 && mant52 == 0) {
        return Lsi4IntPostScale {
            sig24_u32: 0,
            exp2_i16: 0,
            flags_u16: LSI4_POST_SCALE_FLAG_ZERO | neg_flag,
        };
    }
    let (sig53, exp_unbiased) = if exp11 == 0 {
        let shift = mant52.leading_zeros() - 11;
        (mant52 << shift, -1022 - (shift as i32))
    } else {
        ((1u64 << 52) | mant52, exp11 - 1023)
    };
    // Round 53-bit significand `sig53` (`[2^52, 2^53)`) to 24 bits via exact integer RNE (`shr = 29`).
    let half = 1u64 << 28;
    let rem = sig53 & ((1u64 << 29) - 1);
    let q = sig53 >> 29;
    let mut sig24 = q + u64::from(rem > half || (rem == half && (q & 1) != 0));
    let mut exp2 = exp_unbiased + 1;
    if sig24 == (1u64 << 24) {
        sig24 >>= 1;
        exp2 += 1;
    }
    let pow2_flag = if sig24 == (1u64 << 23) {
        LSI4_POST_SCALE_FLAG_POW2
    } else {
        0
    };
    Lsi4IntPostScale {
        sig24_u32: sig24 as u32,
        exp2_i16: exp2.clamp(i16::MIN as i32, i16::MAX as i32) as i16,
        flags_u16: neg_flag | pow2_flag,
    }
}

/// Fold `tensor_scale_s2`, `post_scale_f32`, and `1 / input_scale_f32` offline into one exact `Lsi4IntPostScale`.
///
/// Used by: `try_attach_gpu_exec_meta_to_payload`, `crate::backends::cpu::{avx512_kernels, swizzled_tile_cpu}`,
/// `crate::backends::vulkan::pipelines`, and `crate::runtime::{plan_binder, moe_executor}`.
/// Calls: `decompose_f32_to_int_post_scale`, `decompose_f64_to_int_post_scale`.
#[inline]
pub fn combine_scales_to_int_post_scale(
    tensor_scale_s2: f32,
    post_scale_f32: f32,
    input_scale_f32: f32,
) -> Lsi4IntPostScale {
    if post_scale_f32 == 1.0 && (input_scale_f32 == 1.0 || input_scale_f32 == 0.0) {
        return decompose_f32_to_int_post_scale(tensor_scale_s2);
    }
    let denom = if input_scale_f32 != 0.0 && input_scale_f32.is_finite() {
        input_scale_f32 as f64
    } else {
        1.0
    };
    let prod = (tensor_scale_s2 as f64) * (post_scale_f32 as f64) / denom;
    decompose_f64_to_int_post_scale(prod)
}

/// Hardware-equivalent signed sticky right shift `(y >> shift) | ((y & ((1 << shift) - 1)) != 0)`
/// matching Lean `stickyShr` (`DirectMatrixCoreAndSuperacc.lean`) across all signed integers `y`.
///
/// Used by: `apply_int_post_scale_sticky_i64` and sticky accumulator parity tests.
/// Calls: None (pure integer bit manipulation).
#[inline]
pub const fn sticky_shr_i128(shift: u32, y: i128) -> i128 {
    if shift == 0 {
        return y;
    }
    if shift >= 127 {
        return if y == 0 {
            0
        } else if y > 0 {
            1
        } else {
            -1
        };
    }
    let mask = (1i128 << shift) - 1;
    let sticky = if (y & mask) != 0 { 1i128 } else { 0i128 };
    (y >> shift) | sticky
}

/// Apply an `Lsi4IntPostScale` (`sig24_u32 < 2^24`) to a dynamic `62`-bit sticky integer accumulator
/// `(acc, acc_exp2)` using Lean's exact `stickyShr 24 (acc_norm * sig24)` window compaction, returning
/// `(acc62_out, exp2_out)` strictly inside `(-2^62, 2^62)` with `>= 35` guard bits above `BF16`/`FP16`/`FP32`.
///
/// Used by: `rne_sticky_i64_to_dtype_bits` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `sticky_shr_i128`, `i128::unsigned_abs`, `u128::leading_zeros`.
#[inline]
pub fn apply_int_post_scale_sticky_i64(
    acc: i64,
    acc_exp2: i32,
    post: Lsi4IntPostScale,
) -> (i64, i32) {
    if acc == 0 || (post.flags_u16 & LSI4_POST_SCALE_FLAG_ZERO) != 0 || post.sig24_u32 == 0 {
        return (0, 0);
    }
    let signed_acc: i128 = if (post.flags_u16 & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0 {
        -(acc as i128)
    } else {
        acc as i128
    };
    let mag = signed_acc.unsigned_abs();
    let msb = 127 - mag.leading_zeros();
    let (norm_acc, norm_exp) = if msb > 61 {
        let shr = msb - 61;
        (sticky_shr_i128(shr, signed_acc), acc_exp2 + (shr as i32))
    } else if msb < 60 {
        let shl = 60 - msb;
        (signed_acc << shl, acc_exp2 - (shl as i32))
    } else {
        (signed_acc, acc_exp2)
    };
    let prod = norm_acc * (post.sig24_u32 as i128);
    let acc62 = sticky_shr_i128(24, prod) as i64;
    debug_assert!(acc62.unsigned_abs() < (1u64 << 62));
    (acc62, norm_exp + (post.exp2_i16 as i32))
}

/// Round `(acc, acc_exp2)` scaled by `post` (`Lsi4IntPostScale`) directly to IEEE-754 `target_dtype`
/// (`DtypeCode::BF16`, `DtypeCode::F16`, or `DtypeCode::F32`) in a single integer `RNE` step (`0` double rounding).
///
/// Used by: Codec sticky-epilogue verification and `engine/tests/{tcas_v3_codec_parity, cdna_wave64_semantic_audit}.rs`.
/// Calls: `apply_int_post_scale_sticky_i64`, `i64::unsigned_abs`, `u64::leading_zeros`.
pub fn rne_sticky_i64_to_dtype_bits(
    acc: i64,
    acc_exp2: i32,
    post: Lsi4IntPostScale,
    target_dtype: DtypeCode,
) -> u32 {
    let (acc62, exp2) = apply_int_post_scale_sticky_i64(acc, acc_exp2, post);
    let (e_bits, p_bits, bias, max_norm_exp): (u32, u32, i32, i32) = match target_dtype {
        DtypeCode::BF16 => (8, 7, 127, 254),
        DtypeCode::F16 => (5, 10, 15, 30),
        _ => (8, 23, 127, 254),
    };
    if acc62 == 0 {
        return 0;
    }
    let sign_bit = u32::from(acc62 < 0) << (e_bits + p_bits);
    let mag = acc62.unsigned_abs();
    let msb = 63 - mag.leading_zeros();
    let e_unbiased = exp2 + (msb as i32);
    let mut e_biased = e_unbiased + bias;

    if e_biased >= 1 {
        let shr = (msb as i32) - (p_bits as i32);
        let mut q_rne = if shr <= 0 {
            mag << ((-shr) as u32)
        } else {
            let s = shr as u32;
            let half = 1u64 << (s - 1);
            let rem = mag & ((1u64 << s) - 1);
            let q = mag >> s;
            q + u64::from(rem > half || (rem == half && (q & 1) != 0))
        };
        if q_rne == (1u64 << (p_bits + 1)) {
            q_rne >>= 1;
            e_biased += 1;
        }
        if e_biased > max_norm_exp {
            let inf_exp = ((1u32 << e_bits) - 1) << p_bits;
            return sign_bit | inf_exp;
        }
        let frac = (q_rne as u32) & ((1u32 << p_bits) - 1);
        return sign_bit | ((e_biased as u32) << p_bits) | frac;
    }

    let shr_sub = (1 - bias - (p_bits as i32)) - exp2;
    if shr_sub <= 0 {
        let frac = (mag << ((-shr_sub) as u32)) as u32;
        return sign_bit | (frac & ((1u32 << p_bits) - 1));
    }
    if shr_sub >= 64 {
        if shr_sub == 64 {
            let half = 1u64 << 63;
            let rne_up = mag > half;
            return sign_bit | u32::from(rne_up);
        }
        return sign_bit;
    }
    let s = shr_sub as u32;
    let half = 1u64 << (s - 1);
    let rem = mag & ((1u64 << s) - 1);
    let q = mag >> s;
    let q_rne = q + u64::from(rem > half || (rem == half && (q & 1) != 0));
    if q_rne == (1u64 << p_bits) {
        return sign_bit | (1u32 << p_bits);
    }
    sign_bit | ((q_rne as u32) & ((1u32 << p_bits) - 1))
}

/// Pack one `32`-bit dyadic integer outlier lane word (`bit 31 = active`).
///
/// Used by: `encode_dyadic_outlier_lanes_for_elem`.
/// Calls: None (pure bitwise packing).
#[inline]
pub const fn pack_dyadic_outlier_lane_word(
    sign: u32,
    row_in_tile: usize,
    col_in_tile: usize,
    exp_biased_u8: u32,
    mant12_u16: u32,
) -> u32 {
    LSI4_OUTLIER_WORD_ACTIVE_BIT
        | ((sign & 1) << LSI4_OUTLIER_WORD_SIGN_SHIFT)
        | (((row_in_tile as u32) & LSI4_OUTLIER_WORD_ROW_MASK) << LSI4_OUTLIER_WORD_ROW_SHIFT)
        | (((col_in_tile as u32) & LSI4_OUTLIER_WORD_COL_MASK) << LSI4_OUTLIER_WORD_COL_SHIFT)
        | ((exp_biased_u8 & LSI4_OUTLIER_WORD_EXP8_MASK) << LSI4_OUTLIER_WORD_EXP8_SHIFT)
        | (mant12_u16 & LSI4_OUTLIER_WORD_MANT12_MASK)
}

/// Decode one `32`-bit dyadic integer outlier lane word into `(row_in_tile, col_in_tile, val_f64, is_neg_zero)`,
/// returning `None` when `bit 31 == 0` (`inactive` lane `0x0000_0000`).
///
/// Used by: `visit_dyadic_outliers_in_meta` and `engine/tests/tcas_v3_codec_parity.rs`.
/// Calls: `f64::powi`.
#[inline]
pub fn decode_dyadic_outlier_lane_word(word: u32) -> Option<(usize, usize, f64, bool)> {
    if (word & LSI4_OUTLIER_WORD_ACTIVE_BIT) == 0 {
        return None;
    }
    let sign = (word >> LSI4_OUTLIER_WORD_SIGN_SHIFT) & 1;
    let row = ((word >> LSI4_OUTLIER_WORD_ROW_SHIFT) & LSI4_OUTLIER_WORD_ROW_MASK) as usize;
    let col = ((word >> LSI4_OUTLIER_WORD_COL_SHIFT) & LSI4_OUTLIER_WORD_COL_MASK) as usize;
    let eb = ((word >> LSI4_OUTLIER_WORD_EXP8_SHIFT) & LSI4_OUTLIER_WORD_EXP8_MASK) as i32;
    let mant12 = word & LSI4_OUTLIER_WORD_MANT12_MASK;
    if mant12 == 0 {
        let val = if sign != 0 { -0.0f64 } else { 0.0f64 };
        return Some((row, col, val, sign != 0));
    }
    let mag = (mant12 as f64) * 2.0f64.powi(eb - 138);
    let val = if sign != 0 { -mag } else { mag };
    Some((row, col, val, false))
}

/// Encode a single finite outlier element `(row_in_tile, col_in_tile, raw_bits)` of `dtype` (`BF16`, `F16`,
/// `F8E4M3`, `F8E5M2`, or `F32`) into `1` or `2` exact `4`-byte dyadic integer outlier lane words appended
/// to `out_lanes` (`0` `F64` GPU CSR metadata), returning `false` if non-finite, non-dyadic, or exceeding
/// the `32`-lane `Lsi4DyadicOutlierStrip32` cap (signaling normal `hipBLASLt` native fallback).
///
/// Used by: `crate::codec::swizzled_matrix_tiles::encode_v3_swizzled_wave32_grid` and parity tests.
/// Calls: `pack_dyadic_outlier_lane_word`, `u32::trailing_zeros`.
pub fn encode_dyadic_outlier_lanes_for_elem(
    dtype: DtypeCode,
    row_in_tile: usize,
    col_in_tile: usize,
    raw_bits: u64,
    out_lanes: &mut Vec<u32>,
) -> bool {
    encode_dyadic_outlier_lanes_for_elem_capped(
        dtype,
        row_in_tile,
        col_in_tile,
        raw_bits,
        out_lanes,
        LSI4_DYADIC_OUTLIER_STRIP_LANES,
    )
}

/// Encode a single finite outlier element `(row_in_tile, col_in_tile, raw_bits)` of `dtype`
/// into `1` or `2` exact `4`-byte dyadic integer outlier words bounded by `max_lanes`.
///
/// Used by: `encode_dyadic_outlier_lanes_for_elem` and `Preliminary #1` flat dyadic outlier tables.
/// Calls: `pack_dyadic_outlier_lane_word`.
pub fn encode_dyadic_outlier_lanes_for_elem_capped(
    dtype: DtypeCode,
    row_in_tile: usize,
    col_in_tile: usize,
    raw_bits: u64,
    out_lanes: &mut Vec<u32>,
    max_lanes: usize,
) -> bool {
    if row_in_tile >= 16 || col_in_tile >= 64 || out_lanes.len() >= max_lanes {
        return false;
    }
    match dtype {
        DtypeCode::BF16 => {
            let r16 = (raw_bits as u32) & 0xFFFF;
            let sign = (r16 >> 15) & 1;
            let eb = (r16 >> 7) & 0xFF;
            let frac7 = r16 & 0x7F;
            if eb == 255 {
                return false;
            }
            if eb == 0 && frac7 == 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    0,
                    0,
                ));
                return true;
            }
            if eb == 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    0,
                    frac7 << 5,
                ));
                return true;
            }
            out_lanes.push(pack_dyadic_outlier_lane_word(
                sign,
                row_in_tile,
                col_in_tile,
                eb,
                (128 | frac7) << 4,
            ));
            true
        }
        DtypeCode::F16 => {
            let r16 = (raw_bits as u32) & 0xFFFF;
            let sign = (r16 >> 15) & 1;
            let eh = (r16 >> 10) & 0x1F;
            let frac10 = r16 & 0x3FF;
            if eh == 31 {
                return false;
            }
            if eh == 0 && frac10 == 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    0,
                    0,
                ));
                return true;
            }
            if eh == 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    112,
                    frac10 << 2,
                ));
                return true;
            }
            out_lanes.push(pack_dyadic_outlier_lane_word(
                sign,
                row_in_tile,
                col_in_tile,
                eh + 112,
                (1024 | frac10) << 1,
            ));
            true
        }
        DtypeCode::F8E4M3 | DtypeCode::F8E5M2 => {
            let Some(ff) = dtype.to_float_format() else {
                return false;
            };
            let vf = ff.raw_bits_to_f32((raw_bits as u32) & 0xFF);
            if !vf.is_finite() {
                return false;
            }
            encode_dyadic_outlier_lanes_for_elem_capped(
                DtypeCode::F32,
                row_in_tile,
                col_in_tile,
                vf.to_bits() as u64,
                out_lanes,
                max_lanes,
            )
        }
        DtypeCode::F32 => {
            let r32 = raw_bits as u32;
            let sign = (r32 >> 31) & 1;
            let ef = (r32 >> 23) & 0xFF;
            let frac23 = r32 & 0x7F_FFFF;
            if ef == 255 {
                return false;
            }
            if ef == 0 && frac23 == 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    0,
                    0,
                ));
                return true;
            }
            if ef == 0 {
                return false;
            }
            let sig24 = (1u32 << 23) | frac23;
            let hi12 = sig24 >> 12;
            let lo12 = sig24 & 0xFFF;
            if lo12 != 0 && (ef < 12 || out_lanes.len() + 2 > max_lanes) {
                return false;
            }
            out_lanes.push(pack_dyadic_outlier_lane_word(
                sign,
                row_in_tile,
                col_in_tile,
                ef,
                hi12,
            ));
            if lo12 != 0 {
                out_lanes.push(pack_dyadic_outlier_lane_word(
                    sign,
                    row_in_tile,
                    col_in_tile,
                    ef - 12,
                    lo12,
                ));
            }
            true
        }
        _ => false,
    }
}

/// Pre-compute scale-folded upward-rounded (`f32::next_up`) `ExactFunnel` row L2 residual bounds offline:
/// `row_err[r] >= ||residual[r]||_2 * |tensor_scale_s2| * max_col |row_scale[r]|`, eliminating runtime `.sqrt()`
/// and companion scale downloads.
///
/// Used by: `crate::codec::exact_funnel_planes::encode_v3_exact_funnel_grid` and parity tests.
/// Calls: `f32::next_up`.
pub fn compute_scale_folded_row_err_next_up(
    row_l2_err: &[f64],
    tensor_scale_s2: f32,
    row_max_scales: Option<&[f64]>,
) -> Vec<f32> {
    let s2_abs = if tensor_scale_s2.is_finite() {
        (tensor_scale_s2 as f64).abs()
    } else {
        1.0
    };
    let mut out = Vec::with_capacity(row_l2_err.len());
    for (r, &l2) in row_l2_err.iter().enumerate() {
        let sc = row_max_scales
            .and_then(|s| s.get(r).copied())
            .map(|v| v.abs())
            .unwrap_or(1.0);
        let prod = l2.abs() * s2_abs * sc;
        if prod == 0.0 {
            out.push(0.0f32);
        } else if !prod.is_finite() {
            out.push(f32::INFINITY);
        } else {
            out.push(((prod as f32).max(0.0)).next_up());
        }
    }
    out
}

/// Extract `1`-byte `e_max[16]` (`u8` IEEE-754 biased exponent per row, `0` = exact zero row) from a
/// swizzled plane's scale region whenever row scales are power-of-two or `TILE_SCALE_EXP8_16` / `TILE_SCALE_NONE`.
///
/// Used by: `try_attach_gpu_exec_meta_to_payload`.
/// Calls: `usize::checked_mul`, `u32::from_le_bytes`, `u16::from_le_bytes`.
pub fn extract_swizzled_plane_emax_exp8(
    scale_fmt: u8,
    scale_region: &[u8],
    tile_count: usize,
) -> Option<Vec<u8>> {
    match scale_fmt {
        TILE_SCALE_NONE => None,
        TILE_SCALE_EXP8_16 => {
            let need = tile_count.checked_mul(16)?;
            if scale_region.len() < need {
                return None;
            }
            Some(scale_region[..need].to_vec())
        }
        TILE_SCALE_F32_16 => {
            let need = tile_count.checked_mul(64)?;
            if scale_region.len() < need {
                return None;
            }
            let mut out = Vec::with_capacity(tile_count * 16);
            for c in scale_region[..need].chunks_exact(4) {
                let bits = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
                let sign = bits >> 31;
                let exp8 = ((bits >> 23) & 0xFF) as u8;
                let mant = bits & 0x7F_FFFF;
                if (bits & 0x7FFF_FFFF) == 0 {
                    out.push(0u8);
                } else if sign == 0 && (1..=254).contains(&exp8) && mant == 0 {
                    out.push(exp8);
                } else {
                    return None;
                }
            }
            Some(out)
        }
        TILE_SCALE_BF16_16 => {
            let need = tile_count.checked_mul(32)?;
            if scale_region.len() < need {
                return None;
            }
            let mut out = Vec::with_capacity(tile_count * 16);
            for c in scale_region[..need].chunks_exact(2) {
                let bf = u16::from_le_bytes([c[0], c[1]]);
                let sign = bf >> 15;
                let exp8 = ((bf >> 7) & 0xFF) as u8;
                let mant = bf & 0x7F;
                if (bf & 0x7FFF) == 0 {
                    out.push(0u8);
                } else if sign == 0 && (1..=254).contains(&exp8) && mant == 0 {
                    out.push(exp8);
                } else {
                    return None;
                }
            }
            Some(out)
        }
        _ => None,
    }
}

/// Unpack packed `4`-bit `GPTQ`/`AWQ` `qzeros` nibbles and fold the `AutoGPTQ` `+1` offset offline into
/// `1`-byte `(qz_nibble + 1)` unsigned zero-points (`add_plus1 = true` for `GPTQ`, `false` for `AWQ`).
///
/// Used by: `crate::codec::swizzled_matrix_tiles::encode_canonical_gptq_awq_matrix_core` and parity tests.
/// Calls: `u8::wrapping_add`.
pub fn unpack_int4_qzeros_with_offset(packed_qzeros: &[u8], add_plus1: bool) -> Vec<u8> {
    let delta = u8::from(add_plus1);
    let mut out = Vec::with_capacity(packed_qzeros.len() * 2);
    for &b in packed_qzeros {
        out.push((b & 0x0F).wrapping_add(delta));
        out.push((b >> 4).wrapping_add(delta));
    }
    out
}

/// Map persisted `SwizzledTilePlaneHeader.subfmt` + `(va_slices, elem_dtype)` to the runtime dispatch subformat code
/// (`18` for `FP32` `14`-slice dyadic `subfmt 16`, `19` for `FP16` `7`-slice dyadic `subfmt 16`, verbatim otherwise).
///
/// Used by: `try_attach_gpu_exec_meta_to_payload`, `crate::backends::cpu::swizzled_tile_cpu`,
/// `crate::backends::vulkan::pipelines`, and `crate::runtime::plan_binder`.
/// Calls: None.
#[inline]
pub const fn runtime_dispatch_subfmt(subfmt: u8, va_slices: u8, elem_dtype: u8) -> u8 {
    if subfmt == TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8 {
        if va_slices == 14 {
            18
        } else if va_slices == 7 && elem_dtype == DtypeCode::F16 as u8 {
            19
        } else {
            16
        }
    } else {
        subfmt
    }
}

/// Return `true` when `subfmt` is supported by the GPU Matrix-Core tile dispatcher.
///
/// Used by: `try_attach_gpu_exec_meta_to_payload` and `crate::runtime::plan_binder`.
/// Calls: None.
#[inline]
pub const fn is_supported_gpu_mc_subfmt(subfmt: u8) -> bool {
    matches!(
        subfmt,
        TILE_SUBFMT_T1_SWMMAC_IU4_2OF4
            | TILE_SUBFMT_T2_WMMA_IU4_DENSE
            | TILE_SUBFMT_T2_SWMMAC_EVOD_DENSE
            | TILE_SUBFMT_T3_SPARSE_FINE_IU4
            | TILE_SUBFMT_T4_SWMMAC_IU8_2OF4
            | TILE_SUBFMT_T4_DUAL_S4U4_SWMMAC
            | TILE_SUBFMT_T4_WMMA_IU8_DENSE
            | TILE_SUBFMT_T2_NVFP4_WMMA_IU8
            | TILE_SUBFMT_T5_HYBRID_12B_IU8_SP4
            | TILE_SUBFMT_T5_HYBRID_12B_IU8_DN4
            | TILE_SUBFMT_T5_HYBRID_16B_IU8_SP8
            | TILE_SUBFMT_T5_DUAL_16B_IU8
            | TILE_SUBFMT_T6_SPLIT3_24B_IU8
            | TILE_SUBFMT_T2_ASYM_AFFINE_IU4
            | TILE_SUBFMT_T6_SPLIT4_28B_IU8_IU4
            | TILE_SUBFMT_T5_DYADIC_EXPDELTA_IU8
            | TILE_SUBFMT_T6_SPLIT4_32B_IU8
            | 18
            | 19
            | TILE_SUBFMT_T5_DIRECT_8OCT_IU8_IU4_SP4
            | TILE_SUBFMT_T5_MEMSAVER_SM8_SH4
            | TILE_SUBFMT_PRELIM1_BF16_11B
            | TILE_SUBFMT_BF16_SPLIT15_6P6
            | TILE_SUBFMT_BF16_SPLIT8_6P5
            | TILE_SUBFMT_BF16_TAPERED10
            | TILE_SUBFMT_BF16_TAPERED9
            | TILE_SUBFMT_BF16_SH2_SPLIT
            | TILE_SUBFMT_BF16_INT_PEEL
            | TILE_SUBFMT_PRELIM1_FP16_14B
            | TILE_SUBFMT_PRELIM1_FP32_27B
            | TILE_SUBFMT_PRELIM1_FP8_7B
    )
}

/// Optional offline sideband inputs embedded into `PLANE_ID_GPU_EXEC_META` during `try_attach_gpu_exec_meta_to_payload`.
#[derive(Debug, Default, Clone)]
pub struct GpuExecMetaExtraInputs<'a> {
    /// Pre-computed scale-folded upward-rounded (`next_up`) `ExactFunnel` row L2 bounds (`len == m_rows`).
    pub row_err_next_up: Option<&'a [f32]>,
    /// Per-tile dyadic outlier directory (`Lsi4OutlierTileEntry`).
    pub outlier_dir: Option<&'a [Lsi4OutlierTileEntry]>,
    /// `128`-byte `32`-lane `4`-byte dyadic integer inline outlier strips (`0` `F64` GPU CSR metadata).
    pub outlier_strips: Option<&'a [Lsi4DyadicOutlierStrip32]>,
    /// Prefix-sum tile offsets (`len == total_tiles + 1`) into `flat_outlier_words` (`Preliminary #1`).
    pub flat_tile_out_offs: Option<&'a [u32]>,
    /// Tight-packed `u32` dyadic outlier words without `128`-byte strip padding (`Preliminary #1`).
    pub flat_outlier_words: Option<&'a [u32]>,
    /// Pre-unpacked `(qzeros + 1)` byte table for canonical `0..K` `GPTQ`/`AWQ` execution.
    pub canon_qzeros_p1: Option<&'a [u8]>,
    /// Uniform canonical `0..K` reduction group size (`0` when not applicable).
    pub canon_group_size: u32,
}

/// Parse and `CRC32C`-verify `PLANE_ID_GPU_EXEC_META` (`0x8B`) inside a Version 0.3 multi-plane
/// `payload` (or a `V3TailPartition` `[..b_off]` VRAM/host prefix split immediately before
/// physical-tail `PLANE_FLAG_PLANE_B` planes), returning
/// `Ok(Some((plane_byte_offset_in_payload, meta_header, full_meta_plane_slice)))` when present.
///
/// Mathematical exactness: Validates the header, full directory table, and in-bounds byte ranges
/// of every non-`Plane-B` plane (`Plane-A`, `RowEnvelope`, `W_SUM`, `PLANE_ID_GPU_EXEC_META`),
/// permitting `PLANE_FLAG_PLANE_B` tail entries either in-bounds (full payload) or starting at
/// `>= payload.len()` (`[..b_off]` prefix) while rejecting any mid-plane truncation.
///
/// Used by: `crate::codec::cascade_selector::decode_tcas_v3_inner`, `crate::backends::cpu::swizzled_tile_cpu`,
/// `crate::backends::vulkan::pipelines`, `crate::runtime::plan_binder`, and integration tests.
/// Calls: `bytemuck::from_bytes`, `v3_plane_slice`, `parse_gpu_exec_meta_slice`.
pub fn parse_gpu_exec_meta_from_payload(
    payload: &[u8],
) -> Result<Option<(usize, Lsi4GpuExecMeta, &[u8])>, String> {
    use crate::common::gpu_abi_layout::V3PayloadHeader;
    if payload.len() < size_of::<V3PayloadHeader>() {
        return Err("truncated Version 0.3 payload header".to_string());
    }
    let hdr: V3PayloadHeader = *bytemuck::from_bytes(&payload[..8]);
    let n = hdr.num_planes as usize;
    if !matches!(hdr.block_size, 16 | 64) {
        return Err(format!("invalid Version 0.3 block_size {}", hdr.block_size));
    }
    if n == 0 {
        if payload.len() != 8 || hdr.tag_fmt != 0 {
            return Err(format!(
                "invalid zero-plane Version 0.3 header (len={}, tag_fmt={})",
                payload.len(),
                hdr.tag_fmt
            ));
        }
        return Ok(None);
    }
    let dir_end = 8usize
        .checked_add(
            n.checked_mul(size_of::<V3PlaneEntry>())
                .ok_or("Version 0.3 plane count overflow")?,
        )
        .ok_or("Version 0.3 directory offset overflow")?;
    if payload.len() < dir_end {
        return Err(format!(
            "truncated Version 0.3 directory: need {} bytes for {} planes, got {}",
            dir_end,
            n,
            payload.len()
        ));
    }
    let mut meta_entry: Option<V3PlaneEntry> = None;
    for i in 0..n {
        let off = 8 + i * size_of::<V3PlaneEntry>();
        let e: V3PlaneEntry = *bytemuck::from_bytes(&payload[off..off + 16]);
        let start = e.offset_u32 as usize;
        let end = start.saturating_add(e.byte_len_u32 as usize);
        let is_split_tail_plane_b =
            (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 && start >= payload.len();
        if end > payload.len() && !is_split_tail_plane_b {
            return Err(format!(
                "V3PlaneEntry[{}] out of bounds: {}..{} > {}",
                i,
                e.offset_u32,
                end,
                payload.len()
            ));
        }
        if e.tier_id == PLANE_ID_GPU_EXEC_META && meta_entry.is_none() {
            meta_entry = Some(e);
        }
    }
    let Some(entry) = meta_entry else {
        return Ok(None);
    };
    if (entry.offset_u32 as usize) % 256 != 0 {
        return Err(format!(
            "PLANE_ID_GPU_EXEC_META offset {} is not 256-byte aligned",
            entry.offset_u32
        ));
    }
    let slice = v3_plane_slice(payload, &entry)?;
    parse_gpu_exec_meta_slice(entry.offset_u32 as usize, slice).map(Some)
}

/// Parse and `CRC32C`-verify a standalone `PLANE_ID_GPU_EXEC_META` byte slice `slice` located at `plane_offset`.
///
/// Used by: `parse_gpu_exec_meta_from_payload` and `crate::runtime::plan_binder`.
/// Calls: `bytemuck::pod_read_unaligned`, `crc32c`.
pub fn parse_gpu_exec_meta_slice(
    plane_offset: usize,
    slice: &[u8],
) -> Result<(usize, Lsi4GpuExecMeta, &[u8]), String> {
    if slice.len() < LSI4_GPU_EXEC_META_HEADER_BYTES {
        return Err(format!(
            "truncated PLANE_ID_GPU_EXEC_META: {} < 256 bytes",
            slice.len()
        ));
    }
    let meta: Lsi4GpuExecMeta =
        bytemuck::pod_read_unaligned(&slice[..LSI4_GPU_EXEC_META_HEADER_BYTES]);
    if meta.magic_u32 != LSI4_GPU_EXEC_META_MAGIC {
        return Err(format!(
            "invalid Lsi4GpuExecMeta magic 0x{:08x}",
            meta.magic_u32
        ));
    }
    if meta.version_u16 != LSI4_GPU_EXEC_META_VERSION || meta.header_bytes_u16 != 256 {
        return Err(format!(
            "unsupported Lsi4GpuExecMeta version={} header_bytes={}",
            meta.version_u16, meta.header_bytes_u16
        ));
    }
    let tot = meta.total_meta_bytes_u32 as usize;
    if tot < LSI4_GPU_EXEC_META_HEADER_BYTES || tot > slice.len() {
        return Err(format!(
            "Lsi4GpuExecMeta total_meta_bytes {} out of bounds (slice={})",
            tot,
            slice.len()
        ));
    }
    let expected_crc = crc32c(&slice[LSI4_GPU_EXEC_META_HEADER_BYTES..tot]);
    if meta.crc32c_u32 != expected_crc {
        return Err(format!(
            "Lsi4GpuExecMeta CRC32C mismatch: header=0x{:08x}, computed=0x{:08x}",
            meta.crc32c_u32, expected_crc
        ));
    }
    Ok((plane_offset, meta, &slice[..tot]))
}

/// Visit every decoded `(row, col, val_f64, is_neg_zero)` natural-domain dyadic outlier lane inside
/// a validated `PLANE_ID_GPU_EXEC_META` slice (`meta`, `mslice`).
///
/// Used by: `crate::codec::cascade_selector::decode_tcas_v3_inner` and
/// `crate::backends::cpu::swizzled_tile_cpu`.
/// Calls: `bytemuck::pod_read_unaligned`, `decode_dyadic_outlier_lane_word`.
pub fn visit_dyadic_outliers_in_meta<F>(
    meta: &Lsi4GpuExecMeta,
    mslice: &[u8],
    mut f: F,
) -> Result<(), String>
where
    F: FnMut(usize, usize, f64, bool),
{
    let has_flat = (meta.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS) != 0;
    let has_strips = (meta.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS) != 0;
    if !has_flat && !has_strips {
        return Ok(());
    }
    let tiles_k = (meta.tiles_k_u32 as usize).max(1);
    let d_off = meta.outlier_dir_off_u32 as usize;
    let d_cnt = meta.outlier_dir_count_u32 as usize;
    let s_off = meta.outlier_strips_off_u32 as usize;
    let s_cnt = meta.outlier_strips_count_u32 as usize;
    if has_flat {
        let d_end = d_off.saturating_add(d_cnt * 4);
        let s_end = s_off.saturating_add(s_cnt * 4);
        if d_cnt == 0 || d_end > mslice.len() || s_end > mslice.len() {
            return Err("out-of-bounds flat dyadic outlier table in Lsi4GpuExecMeta".to_string());
        }
        let num_tiles = d_cnt - 1;
        for tid in 0..num_tiles {
            let b_off = d_off + tid * 4;
            let beg = u32::from_le_bytes(mslice[b_off..b_off + 4].try_into().unwrap()) as usize;
            let end = u32::from_le_bytes(mslice[b_off + 4..b_off + 8].try_into().unwrap()) as usize;
            if beg > end || end > s_cnt {
                return Err("flat dyadic outlier slice range out of bounds".to_string());
            }
            let tm = tid / tiles_k;
            let cb = tid % tiles_k;
            for wi in beg..end {
                let wo = s_off + wi * 4;
                let lane_w = u32::from_le_bytes(mslice[wo..wo + 4].try_into().unwrap());
                if let Some((r_in_t, c_in_t, vf, is_nz)) = decode_dyadic_outlier_lane_word(lane_w) {
                    f(tm * 16 + r_in_t, cb * 64 + c_in_t, vf, is_nz);
                }
            }
        }
        return Ok(());
    }
    let d_end = d_off.saturating_add(d_cnt * size_of::<Lsi4OutlierTileEntry>());
    let s_end = s_off.saturating_add(s_cnt * size_of::<Lsi4DyadicOutlierStrip32>());
    if d_end > mslice.len() || s_end > mslice.len() {
        return Err("out-of-bounds dyadic outlier strip table in Lsi4GpuExecMeta".to_string());
    }
    let oent_sz = size_of::<Lsi4OutlierTileEntry>();
    let strip_sz = size_of::<Lsi4DyadicOutlierStrip32>();
    for di in 0..d_cnt {
        let eo = d_off + di * oent_sz;
        let oent: Lsi4OutlierTileEntry = bytemuck::pod_read_unaligned(&mslice[eo..eo + oent_sz]);
        let sidx = oent.strip_idx_u16 as usize;
        if sidx >= s_cnt {
            return Err("dyadic outlier strip_idx out of bounds".to_string());
        }
        let tid = oent.tile_linear_idx_u32 as usize;
        let tm = tid / tiles_k;
        let cb = tid % tiles_k;
        let so = s_off + sidx * strip_sz;
        let lcnt = (oent.lane_count_u16 as usize).min(32);
        for li in 0..lcnt {
            let loff = so + li * 4;
            let lane_w = u32::from_le_bytes([
                mslice[loff],
                mslice[loff + 1],
                mslice[loff + 2],
                mslice[loff + 3],
            ]);
            if let Some((r_in_t, c_in_t, vf, is_nz)) = decode_dyadic_outlier_lane_word(lane_w) {
                f(tm * 16 + r_in_t, cb * 64 + c_in_t, vf, is_nz);
            }
        }
    }
    Ok(())
}

/// Strip `PLANE_ID_GPU_EXEC_META` from `payload` (used when legacy compatibility transcoding rewrites plane offsets).
///
/// Used by: `crate::runtime::plan_binder::transcode_v3_payload_subfmt20_21_compat` and codec tests.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `assemble_v3_payload`.
pub fn strip_gpu_exec_meta_from_payload(payload: &[u8]) -> Result<Vec<u8>, String> {
    let (hdr, entries) = parse_v3_payload_directory(payload)?;
    if !entries.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META) {
        return Ok(payload.to_vec());
    }
    let mut planes = Vec::with_capacity(entries.len().saturating_sub(1));
    for e in &entries {
        if e.tier_id == PLANE_ID_GPU_EXEC_META {
            continue;
        }
        planes.push(PlaneBuild {
            tier_id: e.tier_id,
            plane_flags: e.plane_flags,
            elem_dtype: e.elem_dtype,
            encoding: e.encoding,
            elem_count: e.elem_count,
            data: v3_plane_slice(payload, e)?.to_vec(),
        });
    }
    Ok(assemble_v3_payload(hdr.block_size, hdr.tag_fmt, planes))
}

/// Build and attach a `256`-byte-aligned `PLANE_ID_GPU_EXEC_META` (`0x8B`) plane to `payload` if and only if
/// the resulting payload stays strictly below `max_payload_bytes` (`stored_bytes < native_bytes`),
/// placing every `PLANE_FLAG_PLANE_B` plane strictly at the physical tail *after* `PLANE_ID_GPU_EXEC_META`
/// (`[Directory | Plane-A | RowEnvelope | W_SUM | PLANE_ID_GPU_EXEC_META | Plane-B]`) and computing all
/// `mc_buckets` and `blk_dir_{a,b}` byte offsets against the exact final `N + 1`-plane layout.
///
/// Mathematical exactness: Ordering all non-`Plane-B` planes and `PLANE_ID_GPU_EXEC_META` strictly before
/// `Plane-B` (`b_off`) satisfies the `V3TailPartition` invariant (`Rdna4SubformatsAndFunnel.lean`), ensuring
/// `planes_u8[..b_off]` in GPU VRAM retains `100%` of `Directory`, `Plane-A`, `RowEnvelope`, `W_SUM`, and
/// `PLANE_ID_GPU_EXEC_META` with zero device-to-host copies while `planes_u8[b_off..]` holds only `Plane-B`.
///
/// Used by: `crate::codec::{swizzled_matrix_tiles, exact_funnel_planes, cascade_selector}` and
/// `crate::packaging::safetensors_io`.
/// Calls: `parse_v3_payload_directory`, `v3_plane_slice`, `parse_swizzled_tile_plane_header`,
/// `runtime_dispatch_subfmt`, `extract_swizzled_plane_emax_exp8`, `combine_scales_to_int_post_scale`,
/// `crc32c`, `assemble_v3_payload`.
#[allow(clippy::too_many_arguments)]
pub fn try_attach_gpu_exec_meta_to_payload(
    payload: &[u8],
    desc: &TensorRuntimeDesc,
    act_dtype_u8: u8,
    m_rows: usize,
    k_cols: usize,
    max_payload_bytes: usize,
    require_meta: bool,
    extra: &GpuExecMetaExtraInputs<'_>,
) -> Result<Option<Vec<u8>>, String> {
    if payload.is_empty() {
        return Ok(None);
    }
    let (hdr, old_entries) = parse_v3_payload_directory(payload)?;
    if hdr.block_size != 64 || old_entries.is_empty() {
        return Ok(None);
    }
    if old_entries.iter().any(|e| e.tier_id == PLANE_ID_GPU_EXEC_META) {
        return Ok(Some(payload.to_vec()));
    }
    if old_entries.len() == 1
        && (old_entries[0].encoding == ENC_PASSTHROUGH
            || old_entries[0].encoding == ENC_TCAS_V2_COMPAT)
    {
        return Ok(None);
    }
    // Reject attaching zero-F64-CSR GPU metadata if any F64 CSR patch plane is present.
    if old_entries.iter().any(|e| {
        (e.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 && e.elem_dtype == DtypeCode::F64 as u8
    }) {
        return Ok(None);
    }

    let n_existing = old_entries.len();
    let n_total_planes = n_existing + 1;
    let dir_bytes = size_of::<crate::common::gpu_abi_layout::V3PayloadHeader>()
        + n_total_planes * size_of::<V3PlaneEntry>();
    let data_start = dir_bytes + pad8(dir_bytes);

    let mut running_off = data_start;
    let mut final_entries: Vec<V3PlaneEntry> = Vec::with_capacity(n_existing);
    let mut plane_slices: Vec<&[u8]> = Vec::with_capacity(n_existing);
    let mut tail_b_entries: Vec<V3PlaneEntry> = Vec::new();
    let mut tail_b_slices: Vec<&[u8]> = Vec::new();
    let mut min_tail_b_bytes = 0usize;

    for e in &old_entries {
        let sl = v3_plane_slice(payload, e)?;
        if (e.plane_flags & PLANE_FLAG_PLANE_B) != 0 {
            min_tail_b_bytes = min_tail_b_bytes.saturating_add(sl.len() + pad8(sl.len()));
            tail_b_entries.push(*e);
            tail_b_slices.push(sl);
        } else {
            if (e.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                running_off += pad256(running_off);
            }
            let mut fe = *e;
            fe.offset_u32 = running_off as u32;
            final_entries.push(fe);
            plane_slices.push(sl);
            running_off += sl.len() + pad8(sl.len());
        }
    }
    let meta_plane_off = running_off + pad256(running_off);
    if !require_meta
        && meta_plane_off
            .saturating_add(LSI4_GPU_EXEC_META_HEADER_BYTES)
            .saturating_add(min_tail_b_bytes)
            >= max_payload_bytes
    {
        return Ok(None);
    }

    let compute_total_with_tail_b = |meta_unpadded_len: usize| -> usize {
        let mut off = meta_plane_off + meta_unpadded_len + pad8(meta_unpadded_len);
        for (be, bsl) in tail_b_entries.iter().zip(tail_b_slices.iter()) {
            if (be.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                off += pad256(off);
            }
            off += bsl.len() + pad8(bsl.len());
        }
        off
    };

    let m = m_rows.max(1);
    let k = k_cols.max(1);
    let tiles_m = m.div_ceil(16);
    let tiles_k = k.div_ceil(64);
    let total_tiles = tiles_m * tiles_k;
    let total_b64 = (m * k).div_ceil(64).max(1);

    let mut plane_a_mask = 0u32;
    let mut plane_b_mask = 0u32;
    let mut swizzled_a: Vec<(usize, V3PlaneEntry, &[u8])> = Vec::new();
    let mut block64_a: Vec<(V3PlaneEntry, &[u8])> = Vec::new();
    let mut block64_b: Vec<(usize, V3PlaneEntry, &[u8])> = Vec::new();
    let mut any_plane_h64 = false;
    let mut has_nat_csr = false;
    let mut has_h64_csr = false;

    for (idx, (&fe, &sl)) in final_entries.iter().zip(plane_slices.iter()).enumerate() {
        if (fe.plane_flags & PLANE_FLAG_H64) != 0 {
            any_plane_h64 = true;
        }
        if (fe.plane_flags & PLANE_FLAG_SIDEBAND) != 0 {
            continue;
        }
        if (fe.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
            if (fe.plane_flags & PLANE_FLAG_H64) != 0 {
                has_h64_csr = true;
            } else {
                has_nat_csr = true;
            }
            continue;
        }
        if fe.tier_id > 0 && fe.tier_id < 0x80 {
            if idx < 32 {
                plane_a_mask |= 1u32 << idx;
            }
            if (fe.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
                swizzled_a.push((idx, fe, sl));
            } else {
                block64_a.push((fe, sl));
            }
        }
    }

    let tail_b_dir_base_idx = final_entries.len() + 1;
    for (b_i, (&be, &bsl)) in tail_b_entries.iter().zip(tail_b_slices.iter()).enumerate() {
        if (be.plane_flags & PLANE_FLAG_H64) != 0 {
            any_plane_h64 = true;
        }
        if (be.plane_flags & PLANE_FLAG_SIDEBAND) != 0 || (be.plane_flags & PLANE_FLAG_CSR_PATCH) != 0 {
            continue;
        }
        if be.tier_id < 0x80 {
            let final_idx = tail_b_dir_base_idx + b_i;
            if final_idx < 32 {
                plane_b_mask |= 1u32 << final_idx;
            }
            block64_b.push((b_i, be, bsl));
        }
    }

    // 1. Build `blk_dir_a` using exact final offsets; determine whether `blk_dir_b` is required
    //    (filled once `meta_buf`'s exact final byte length fixes `tail_b_entries` offsets).
    let blk_dir_a_words: Option<Vec<u32>> = if block64_a.is_empty()
        || (block64_a.len() == 1
            && swizzled_a.is_empty()
            && (block64_a[0].0.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0)
    {
        None
    } else {
        Some(build_v3_block64_dir_words(&block64_a, total_b64)?)
    };

    let need_blk_dir_b = !(block64_b.is_empty()
        || (block64_b.len() == 1 && (block64_b[0].1.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) == 0));

    // 2. Build `mc_buckets`, `tile_dir`, and `1`-byte `emax_exp8` across all swizzled Plane-A buckets.
    let mut mc_bucket_words: Vec<u32> = Vec::new();
    let mut tile_dir_words: Option<Vec<u32>> = None;
    let mut emax_exp8_bytes: Vec<u8> = Vec::new();
    let mut all_emax_ok = !swizzled_a.is_empty();
    let mut mc_call_flags = 0u32;

    if !swizzled_a.is_empty() && swizzled_a.len() <= 254 && !has_nat_csr && !has_h64_csr {
        let mut tdir = vec![0u32; total_tiles * 2];
        let mut needs_nat = false;
        let mut needs_h64 = false;
        let mut ok_mc = true;
        let mut first_hdr_uniform = false;

        if !block64_a.is_empty() && k % 64 == 0 {
            let bpr = k / 64;
            let mark_blk = |blk_id: usize, td: &mut [u32]| {
                let rg = blk_id / bpr;
                let cb = blk_id % bpr;
                let tid = (rg / 16) * tiles_k + cb;
                if tid < total_tiles {
                    td[tid * 2] = 0;
                    td[tid * 2 + 1] = TILE_DIR_FALLBACK_BLOCK64;
                }
            };
            for &(fe, sl) in &block64_a {
                if (fe.plane_flags & PLANE_FLAG_H64) != 0 {
                    mc_call_flags |= LSI4_EXEC_META_MC_NEEDS_X_H64_F32;
                }
                if (fe.plane_flags & PLANE_FLAG_INDEXED_BLOCKS) != 0 {
                    let (count, _, idx_slice, _, _) = unpack_indexed_tier_plane(sl)?;
                    for i in 0..count {
                        let bid = u32::from_le_bytes(
                            idx_slice[i * 4..i * 4 + 4].try_into().unwrap(),
                        ) as usize;
                        mark_blk(bid, &mut tdir);
                    }
                } else {
                    for bid in 0..total_b64 {
                        mark_blk(bid, &mut tdir);
                    }
                }
            }
        } else if !block64_a.is_empty() {
            ok_mc = false;
        }

        for (b_idx, &(_eidx, fe, sl)) in swizzled_a.iter().enumerate() {
            if !ok_mc {
                break;
            }
            let Ok(shdr) = parse_swizzled_tile_plane_header(sl) else {
                ok_mc = false;
                break;
            };
            let subfmt_rt = runtime_dispatch_subfmt(shdr.subfmt, shdr.va_slices, fe.elem_dtype);
            if !is_supported_gpu_mc_subfmt(subfmt_rt) {
                ok_mc = false;
                break;
            }
            let is_h64 = (fe.plane_flags & PLANE_FLAG_H64) != 0;
            if is_h64 {
                needs_h64 = true;
            } else {
                needs_nat = true;
            }
            let tcount = shdr.tile_count as usize;
            if b_idx == 0
                && swizzled_a.len() == 1
                && block64_a.is_empty()
                && shdr.idx_offset == 0
                && tcount == total_tiles
            {
                first_hdr_uniform = true;
            }
            if shdr.idx_offset > 0 {
                let ioff = shdr.idx_offset as usize;
                if ioff + tcount * 4 > sl.len() {
                    ok_mc = false;
                    break;
                }
                let idx_bytes = &sl[ioff..ioff + tcount * 4];
                for local_t in 0..tcount {
                    let tid = u32::from_le_bytes(
                        idx_bytes[local_t * 4..local_t * 4 + 4].try_into().unwrap(),
                    ) as usize;
                    if tid < total_tiles {
                        tdir[tid * 2] = local_t as u32;
                        tdir[tid * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                    }
                }
            } else if !first_hdr_uniform {
                for local_t in 0..tcount.min(total_tiles) {
                    tdir[local_t * 2] = local_t as u32;
                    tdir[local_t * 2 + 1] = (b_idx as u32) | ((shdr.subfmt as u32) << 8);
                }
            }

            if all_emax_ok {
                let sc_off = shdr.scale_offset as usize;
                let sc_len = tcount * tile_scale_stride_bytes(shdr.scale_fmt);
                if sc_off + sc_len <= sl.len() {
                    if let Some(em) = extract_swizzled_plane_emax_exp8(
                        shdr.scale_fmt,
                        &sl[sc_off..sc_off + sc_len],
                        tcount,
                    ) {
                        emax_exp8_bytes.extend_from_slice(&em);
                    } else {
                        all_emax_ok = false;
                    }
                } else {
                    all_emax_ok = false;
                }
            }

            mc_bucket_words.push(fe.offset_u32);
            mc_bucket_words.push(shdr.va_offset);
            mc_bucket_words.push(shdr.scale_offset);
            mc_bucket_words.push(shdr.aux_offset);
            mc_bucket_words.push(
                (shdr.subfmt as u32)
                    | ((shdr.scale_fmt as u32) << 8)
                    | ((shdr.va_slices as u32) << 16)
                    | ((shdr.aux_stride_64 as u32) << 24),
            );
            mc_bucket_words.push((fe.elem_dtype as u32) | (if is_h64 { 1u32 << 8 } else { 0 }));
            mc_bucket_words.push(shdr.tile_count);
            mc_bucket_words.push(0);
        }

        if ok_mc {
            if needs_nat {
                mc_call_flags |= LSI4_EXEC_META_MC_NEEDS_NAT;
            }
            if needs_h64 {
                mc_call_flags |= LSI4_EXEC_META_MC_NEEDS_H64;
            }
            if block64_a.is_empty() && block64_b.is_empty() {
                mc_call_flags |= LSI4_EXEC_META_MC_ALL_SWIZZLED;
            }
            if !first_hdr_uniform {
                if (0..total_tiles).any(|tid| ((tdir[tid * 2 + 1] >> 8) & 0xFF) == 0) {
                    mc_call_flags |= LSI4_EXEC_META_MC_ANY_T0_TILE;
                }
                tile_dir_words = Some(tdir);
            }
        } else {
            mc_bucket_words.clear();
            emax_exp8_bytes.clear();
            all_emax_ok = false;
        }
    } else {
        if swizzled_a.is_empty() && block64_a.is_empty() && block64_b.is_empty() && !has_nat_csr && !has_h64_csr {
            mc_call_flags |= LSI4_EXEC_META_MC_ALL_SWIZZLED | LSI4_EXEC_META_MC_ANY_T0_TILE;
        }
        all_emax_ok = false;
    }

    // 3. Explicit sign-mask words if `PLANE_TIER_SIGN_MASK` carries > 8 bytes.
    let sign_mask_words: Option<Vec<u8>> = if any_plane_h64 && k >= 64 && k % 64 == 0 {
        final_entries
            .iter()
            .zip(plane_slices.iter())
            .find(|(e, _)| e.tier_id == PLANE_TIER_SIGN_MASK && e.byte_len_u32 > 8)
            .map(|(_, sl)| {
                let need = (k / 64) * 8;
                let mut v = vec![0u8; need];
                let cp = sl.len().min(need);
                v[..cp].copy_from_slice(&sl[..cp]);
                v
            })
    } else {
        None
    };

    // 4. Scale-folded upward-rounded (`next_up`) `row_err[row]` bounds.
    let row_err_f32: Option<Vec<f32>> = if let Some(re) = extra.row_err_next_up {
        Some(re.to_vec())
    } else {
        final_entries
            .iter()
            .zip(plane_slices.iter())
            .find(|(e, _)| e.tier_id == PLANE_TIER_ROW_ENVELOPE)
            .and_then(|(_, sl)| {
                if sl.len() < m * 16 {
                    return None;
                }
                let s2_abs = if desc.tensor_scale_s2.is_finite() {
                    (desc.tensor_scale_s2 as f64).abs()
                } else {
                    1.0
                };
                let mut v = Vec::with_capacity(m);
                for r in 0..m {
                    let off = r * 16 + 12;
                    let res_sq = f32::from_bits(u32::from_le_bytes([
                        sl[off],
                        sl[off + 1],
                        sl[off + 2],
                        sl[off + 3],
                    ]))
                    .max(0.0);
                    if res_sq == 0.0 {
                        v.push(0.0f32);
                    } else {
                        let l2 = (res_sq as f64).sqrt() * s2_abs;
                        v.push(((l2 as f32).max(0.0)).next_up());
                    }
                }
                Some(v)
            })
    };
    if row_err_f32
        .as_ref()
        .is_some_and(|v| v.iter().any(|&x| x > 0.0))
    {
        mc_call_flags |= LSI4_EXEC_META_MC_ROW_ERR_NONZERO;
    }

    // 5. Assemble the `256`-byte `Lsi4GpuExecMeta` header + `8`/`128`-byte-aligned sub-tables.
    let prec_tier = RuntimeIntPrecisionTier::select(desc.native_dtype, act_dtype_u8);
    let eff_act = if act_dtype_u8 != 0 {
        act_dtype_u8
    } else if matches!(desc.native_dtype, 4 | 5 | 6) {
        desc.native_dtype
    } else {
        DtypeCode::BF16 as u8
    };
    let eff_sign_seed = if desc.sign_seed_u64 != 0 {
        desc.sign_seed_u64
    } else {
        final_entries
            .iter()
            .zip(plane_slices.iter())
            .find(|(e, _)| e.tier_id == PLANE_TIER_SIGN_MASK && e.byte_len_u32 == 8)
            .map(|(_, sl)| u64::from_le_bytes(sl[0..8].try_into().unwrap()))
            .unwrap_or(0)
    };

    let mut meta = Lsi4GpuExecMeta::default();
    meta.meta_flags_u32 = LSI4_EXEC_META_FLAG_ZERO_F64_GPU_CSR;
    meta.m_rows_u32 = m as u32;
    meta.k_cols_u32 = k as u32;
    meta.tiles_m_u32 = tiles_m as u32;
    meta.tiles_k_u32 = tiles_k as u32;
    meta.native_dtype_u8 = desc.native_dtype;
    meta.act_dtype_u8 = eff_act;
    meta.precision_tier_u8 = prec_tier as u8;
    meta.transform_kind_u8 = desc.transform_kind;
    meta.sign_seed_u64 = eff_sign_seed;
    meta.tensor_post_scale = combine_scales_to_int_post_scale(
        desc.tensor_scale_s2,
        desc.post_scale_f32,
        desc.input_scale_f32,
    );
    meta.tensor_scale_s2_f32 = desc.tensor_scale_s2;
    meta.downstream_alpha_f32 = desc.downstream_alpha_f32;
    meta.mc_call_flags_u32 = mc_call_flags;
    meta.plane_a_entries_mask_u32 = plane_a_mask;
    meta.plane_b_entries_mask_u32 = plane_b_mask;

    let mut meta_buf = vec![0u8; LSI4_GPU_EXEC_META_HEADER_BYTES];
    let append_aligned = |buf: &mut Vec<u8>, bytes: &[u8], align: usize| -> u32 {
        let rem = buf.len() % align;
        if rem != 0 {
            buf.resize(buf.len() + (align - rem), 0u8);
        }
        let off = buf.len() as u32;
        buf.extend_from_slice(bytes);
        let p8 = pad8(buf.len());
        if p8 > 0 {
            buf.resize(buf.len() + p8, 0u8);
        }
        off
    };

    if !mc_bucket_words.is_empty() {
        meta.mc_buckets_off_u32 =
            append_aligned(&mut meta_buf, bytemuck::cast_slice(&mc_bucket_words), 8);
        meta.mc_num_buckets_u32 = (mc_bucket_words.len() / 8) as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_MC_BUCKETS;
    }
    if let Some(ref td) = tile_dir_words {
        meta.tile_dir_off_u32 = append_aligned(&mut meta_buf, bytemuck::cast_slice(td), 8);
        meta.tile_dir_count_u32 = td.len() as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_TILE_DIR;
    }
    if let Some(ref da) = blk_dir_a_words {
        meta.blk_dir_a_off_u32 = append_aligned(&mut meta_buf, bytemuck::cast_slice(da), 8);
        meta.blk_dir_count_u32 = total_b64 as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_BLK_DIR_A;
    }
    if need_blk_dir_b {
        let placeholder_dir_b = vec![0u32; total_b64 * 2];
        meta.blk_dir_b_off_u32 =
            append_aligned(&mut meta_buf, bytemuck::cast_slice(&placeholder_dir_b), 8);
        meta.blk_dir_count_u32 = total_b64 as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B;
    }
    if let Some(ref sm) = sign_mask_words {
        meta.sign_mask_off_u32 = append_aligned(&mut meta_buf, sm, 8);
        meta.sign_mask_bytes_u32 = sm.len() as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_SIGN_MASK;
    }
    if let Some(ref re) = row_err_f32 {
        meta.row_err_off_u32 = append_aligned(&mut meta_buf, bytemuck::cast_slice(re), 8);
        meta.row_err_count_u32 = re.len() as u32;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_ROW_ERR_NEXTUP;
    }
    if let (Some(flat_offs), Some(flat_words)) =
        (extra.flat_tile_out_offs, extra.flat_outlier_words)
    {
        if !flat_offs.is_empty() && !flat_words.is_empty() {
            meta.outlier_dir_off_u32 =
                append_aligned(&mut meta_buf, bytemuck::cast_slice(flat_offs), 8);
            meta.outlier_dir_count_u32 = flat_offs.len() as u32;
            meta.outlier_strips_off_u32 =
                append_aligned(&mut meta_buf, bytemuck::cast_slice(flat_words), 8);
            meta.outlier_strips_count_u32 = flat_words.len() as u32;
            meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS;
        }
    } else if let (Some(odir), Some(ostrips)) = (extra.outlier_dir, extra.outlier_strips) {
        if !odir.is_empty() && !ostrips.is_empty() {
            meta.outlier_dir_off_u32 =
                append_aligned(&mut meta_buf, bytemuck::cast_slice(odir), 8);
            meta.outlier_dir_count_u32 = odir.len() as u32;
            meta.outlier_strips_off_u32 = append_aligned(
                &mut meta_buf,
                bytemuck::cast_slice(ostrips),
                LSI4_DYADIC_OUTLIER_STRIP_BYTES,
            );
            meta.outlier_strips_count_u32 = ostrips.len() as u32;
            meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_DYADIC_STRIPS;
        }
    }
    if all_emax_ok && !emax_exp8_bytes.is_empty() {
        let aligned_before_emax = {
            let rem = meta_buf.len() % 16;
            if rem == 0 {
                meta_buf.len()
            } else {
                meta_buf.len() + (16 - rem)
            }
        };
        let qz_extra_est = extra
            .canon_qzeros_p1
            .filter(|q| !q.is_empty())
            .map_or(0usize, |q| q.len() + 8);
        let cand_meta_len_emax = {
            let raw_end = aligned_before_emax + emax_exp8_bytes.len() + qz_extra_est;
            raw_end + pad8(raw_end)
        };
        let can_fit_with_emax =
            require_meta || compute_total_with_tail_b(cand_meta_len_emax) < max_payload_bytes;
        let has_flat_self_emax = (meta.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_FLAT_OUTLIERS) != 0;
        if can_fit_with_emax && !has_flat_self_emax {
            meta.emax_exp8_off_u32 = append_aligned(&mut meta_buf, &emax_exp8_bytes, 16);
            meta.emax_exp8_bytes_u32 = emax_exp8_bytes.len() as u32;
            meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_EMAX_EXP8;
        }
    }
    if let Some(qzp1) = extra.canon_qzeros_p1 {
        if !qzp1.is_empty() {
            meta.canon_qzeros_p1_off_u32 = append_aligned(&mut meta_buf, qzp1, 8);
            meta.canon_qzeros_p1_bytes_u32 = qzp1.len() as u32;
            meta.canon_group_size_u32 = extra.canon_group_size;
            meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_CANON_COMP;
        }
    } else if extra.canon_group_size > 0 {
        meta.canon_group_size_u32 = extra.canon_group_size;
        meta.meta_flags_u32 |= LSI4_EXEC_META_FLAG_HAS_CANON_COMP;
    }

    let mut b_running_off = meta_plane_off + meta_buf.len() + pad8(meta_buf.len());
    for (be, bsl) in tail_b_entries.iter_mut().zip(tail_b_slices.iter()) {
        if (be.plane_flags & PLANE_FLAG_SWIZZLED_EV_OD) != 0 {
            b_running_off += pad256(b_running_off);
        }
        be.offset_u32 = b_running_off as u32;
        b_running_off += bsl.len() + pad8(bsl.len());
    }
    let total_with_meta = b_running_off;
    if !require_meta && total_with_meta >= max_payload_bytes {
        return Ok(None);
    }

    if need_blk_dir_b {
        let resolved_b: Vec<(V3PlaneEntry, &[u8])> = block64_b
            .iter()
            .map(|&(b_i, _, sl)| (tail_b_entries[b_i], sl))
            .collect();
        let dir_b = build_v3_block64_dir_words(&resolved_b, total_b64)?;
        let db_off = meta.blk_dir_b_off_u32 as usize;
        let db_bytes: &[u8] = bytemuck::cast_slice(&dir_b);
        meta_buf[db_off..db_off + db_bytes.len()].copy_from_slice(db_bytes);
    }

    meta.total_meta_bytes_u32 = meta_buf.len() as u32;
    meta.crc32c_u32 = crc32c(&meta_buf[LSI4_GPU_EXEC_META_HEADER_BYTES..]);
    meta_buf[..LSI4_GPU_EXEC_META_HEADER_BYTES].copy_from_slice(bytemuck::bytes_of(&meta));

    let mut planes: Vec<PlaneBuild> = Vec::with_capacity(n_total_planes);
    for (&fe, &sl) in final_entries.iter().zip(plane_slices.iter()) {
        planes.push(PlaneBuild {
            tier_id: fe.tier_id,
            plane_flags: fe.plane_flags,
            elem_dtype: fe.elem_dtype,
            encoding: fe.encoding,
            elem_count: fe.elem_count,
            data: sl.to_vec(),
        });
    }
    planes.push(PlaneBuild {
        tier_id: PLANE_ID_GPU_EXEC_META,
        plane_flags: PLANE_FLAG_SIDEBAND,
        elem_dtype: DtypeCode::U8 as u8,
        encoding: ENC_GPU_EXEC_META,
        elem_count: meta.total_meta_bytes_u32,
        data: meta_buf,
    });
    for (&be, &bsl) in tail_b_entries.iter().zip(tail_b_slices.iter()) {
        planes.push(PlaneBuild {
            tier_id: be.tier_id,
            plane_flags: be.plane_flags,
            elem_dtype: be.elem_dtype,
            encoding: be.encoding,
            elem_count: be.elem_count,
            data: bsl.to_vec(),
        });
    }
    let out = assemble_v3_payload(hdr.block_size, hdr.tag_fmt, planes);
    debug_assert_eq!(out.len(), total_with_meta);
    Ok(Some(out))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_int_post_scale_sig24_and_sticky_rne_no_double_rounding() {
        // Verify exact decomposition for normal, power-of-two, negative, zero, and subnormal f32 scales.
        for &s in &[
            0.0f32,
            -0.0f32,
            1.0f32,
            -1.0f32,
            0.125f32,
            1.5f32,
            -3.1415927f32,
            f32::from_bits(0x0040_0000),
            f32::from_bits(0x0000_0001),
        ] {
            let ps = decompose_f32_to_int_post_scale(s);
            assert!(ps.sig24_u32 < (1u32 << 24));
            if s == 0.0 {
                assert_ne!(ps.flags_u16 & LSI4_POST_SCALE_FLAG_ZERO, 0);
            } else {
                let rec = (ps.sig24_u32 as f64 / 16_777_216.0) * 2.0f64.powi(ps.exp2_i16 as i32);
                let signed_rec = if (ps.flags_u16 & LSI4_POST_SCALE_FLAG_NEGATIVE) != 0 {
                    -rec
                } else {
                    rec
                };
                assert_eq!((signed_rec as f32).to_bits(), s.to_bits());
            }
        }

        // Verify Lean `sticky_i64_dtype_matched_rne_exact` concrete double-rounding witness:
        // `z = 16_973_823` (`2^24 + 2^17 + 2^16 - 1`) at `2^-17` has exact value `129 + (2^16 - 1)/2^17 < 129.5`.
        // Naive `FP32 -> BF16` double-rounds `16_973_823 -> 16_973_824 -> 130` (`0x4302`), whereas
        // single-step sticky integer RNE produces `129` (`0x4301`, `129.0f32` -> `0x4301`).
        let z_witness: i64 = 16_973_823;
        let unit_ps = decompose_f32_to_int_post_scale(1.0);
        let bf16_exact = rne_sticky_i64_to_dtype_bits(z_witness, -17, unit_ps, DtypeCode::BF16);
        let expected_129_bf16 = (129.0f32.to_bits() >> 16) & 0xFFFF;
        let wrong_130_bf16 = (130.0f32.to_bits() >> 16) & 0xFFFF;
        assert_eq!(bf16_exact, expected_129_bf16);
        assert_ne!(bf16_exact, wrong_130_bf16);
    }

    #[test]
    fn test_dyadic_outlier_strip_32lane_4byte_roundtrip_bf16_f16_f32() {
        let mut lanes = Vec::new();
        // BF16 normal, BF16 subnormal, BF16 -0.0, F16 normal, F16 subnormal, F32 24-bit 2-lane
        let bf_norm: u16 = 0x3F81;
        let bf_sub: u16 = 0x8005;
        let bf_neg0: u16 = 0x8000;
        let f16_norm: u16 = 0x3C05;
        let f16_sub: u16 = 0x0013;
        let f32_full: u32 = 0xC123_4567;

        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::BF16,
            0,
            3,
            bf_norm as u64,
            &mut lanes
        ));
        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::BF16,
            2,
            17,
            bf_sub as u64,
            &mut lanes
        ));
        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::BF16,
            4,
            63,
            bf_neg0 as u64,
            &mut lanes
        ));
        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::F16,
            7,
            12,
            f16_norm as u64,
            &mut lanes
        ));
        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::F16,
            9,
            44,
            f16_sub as u64,
            &mut lanes
        ));
        assert!(encode_dyadic_outlier_lanes_for_elem(
            DtypeCode::F32,
            15,
            60,
            f32_full as u64,
            &mut lanes
        ));
        assert_eq!(lanes.len(), 7);

        let mut strip = Lsi4DyadicOutlierStrip32::default();
        for (i, &w) in lanes.iter().enumerate() {
            strip.lanes[i] = w;
        }
        assert_eq!(size_of::<Lsi4DyadicOutlierStrip32>(), 128);

        let (r0, c0, v0, nz0) = decode_dyadic_outlier_lane_word(strip.lanes[0]).unwrap();
        assert_eq!(
            (r0, c0, ((v0 as f32).to_bits() >> 16) as u16, nz0),
            (0, 3, bf_norm, false)
        );
        let (r1, c1, v1, _) = decode_dyadic_outlier_lane_word(strip.lanes[1]).unwrap();
        assert_eq!(
            (r1, c1, ((v1 as f32).to_bits() >> 16) as u16),
            (2, 17, bf_sub)
        );
        let (r2, c2, v2, nz2) = decode_dyadic_outlier_lane_word(strip.lanes[2]).unwrap();
        assert_eq!((r2, c2, v2, nz2), (4, 63, -0.0, true));

        let (_, _, v5a, _) = decode_dyadic_outlier_lane_word(strip.lanes[5]).unwrap();
        let (_, _, v5b, _) = decode_dyadic_outlier_lane_word(strip.lanes[6]).unwrap();
        assert_eq!(((v5a + v5b) as f32).to_bits(), f32_full);
        assert!(decode_dyadic_outlier_lane_word(strip.lanes[7]).is_none());
    }

    #[test]
    fn test_scale_folded_row_err_next_up_conservatism() {
        let errs = [0.0f64, 1e-6, std::f64::consts::SQRT_2];
        let scales = [1.0f64, 0.3333333333333333, 7.5];
        let folded = compute_scale_folded_row_err_next_up(&errs, -0.5f32, Some(&scales));
        assert_eq!(folded[0], 0.0f32);
        assert!((folded[1] as f64) >= errs[1] * 0.5 * scales[1]);
        assert!((folded[2] as f64) >= errs[2] * 0.5 * scales[2]);
    }

    #[test]
    fn test_try_attach_gpu_exec_meta_reorders_plane_b_to_physical_tail() {
        use crate::codec::descriptor_types::{
            ENC_ROW_ENVELOPE, ENC_SPLIT3_BF16, ENC_STATIC_W_SUM,
        };
        use crate::common::gpu_abi_layout::{
            DESC_FLAG_HAS_SIMHASH_FUNNEL, DESC_FLAG_HAS_W_SUM, PLANE_FLAG_NATIVE_REMAINDER,
            PLANE_TIER_W_SUM,
        };
        let (m_rows, k_cols) = (16usize, 64usize);
        let total_b64 = m_rows * (k_cols / 64);
        let pa_data = vec![0x11u8; total_b64 * 68];
        let pb_ids: Vec<u32> = (0..total_b64 as u32).collect();
        let pb_bodies: Vec<Vec<u8>> = (0..total_b64)
            .map(|b| vec![0x20 + b as u8; 48])
            .collect();
        let pb_plane = crate::codec::descriptor_types::pack_indexed_tier_plane(
            5,
            PLANE_FLAG_PLANE_B | PLANE_FLAG_NATIVE_REMAINDER,
            DtypeCode::BF16 as u8,
            ENC_SPLIT3_BF16,
            &pb_ids,
            &pb_bodies,
            48,
        );
        let pb_data = pb_plane.data.clone();
        let env_data = vec![0x00u8; m_rows * 16];
        let ws_data = vec![0x00u8; total_b64 * 4];
        // Build an un-reordered input payload where `Plane-B` sits before `RowEnvelope` and `W_SUM`.
        let pre_payload = assemble_v3_payload(
            64,
            0x0002,
            vec![
                PlaneBuild {
                    tier_id: 5,
                    plane_flags: 0,
                    elem_dtype: DtypeCode::BF16 as u8,
                    encoding: ENC_SPLIT3_BF16,
                    elem_count: (total_b64 * 64) as u32,
                    data: pa_data.clone(),
                },
                pb_plane,
                PlaneBuild {
                    tier_id: PLANE_TIER_ROW_ENVELOPE,
                    plane_flags: PLANE_FLAG_SIDEBAND,
                    elem_dtype: DtypeCode::F32 as u8,
                    encoding: ENC_ROW_ENVELOPE,
                    elem_count: m_rows as u32,
                    data: env_data,
                },
                PlaneBuild {
                    tier_id: PLANE_TIER_W_SUM,
                    plane_flags: PLANE_FLAG_SIDEBAND,
                    elem_dtype: DtypeCode::F32 as u8,
                    encoding: ENC_STATIC_W_SUM,
                    elem_count: total_b64 as u32,
                    data: ws_data,
                },
            ],
        );
        let desc = TensorRuntimeDesc {
            magic_ver: crate::codec::descriptor_types::LSI4_DESC_MAGIC_V3,
            role: crate::codec::descriptor_types::TensorRole::EmbedOrTiedLmHead as u8,
            native_dtype: DtypeCode::BF16 as u8,
            flags: DESC_FLAG_HAS_SIMHASH_FUNNEL | DESC_FLAG_HAS_W_SUM,
            tier_mask: 1 << 5,
            m_rows: m_rows as u32,
            k_cols: k_cols as u32,
            num_experts: 1,
            tensor_scale_s2: 1.0,
            post_scale_f32: 1.0,
            input_scale_f32: 1.0,
            downstream_alpha_f32: 1.0,
            planes_byte_len: pre_payload.len() as u64,
            ..Default::default()
        };
        let row_err = vec![0.0625f32; m_rows];
        let extra = GpuExecMetaExtraInputs {
            row_err_next_up: Some(&row_err),
            ..Default::default()
        };
        let attached = try_attach_gpu_exec_meta_to_payload(
            &pre_payload,
            &desc,
            DtypeCode::BF16 as u8,
            m_rows,
            k_cols,
            usize::MAX,
            true,
            &extra,
        )
        .unwrap()
        .expect("expected GPU execution metadata attached");

        let (_hdr, entries) = parse_v3_payload_directory(&attached).unwrap();
        assert_eq!(entries.len(), 5);
        let pb_idx = entries
            .iter()
            .position(|e| (e.plane_flags & PLANE_FLAG_PLANE_B) != 0)
            .unwrap();
        assert_eq!(pb_idx, entries.len() - 1, "Plane-B must be strictly last");
        let b_off = entries[pb_idx].offset_u32 as usize;
        assert_eq!(b_off % 4, 0);
        assert_eq!(v3_plane_slice(&attached, &entries[pb_idx]).unwrap(), &pb_data[..]);

        for e in &entries[..pb_idx] {
            assert_eq!(e.plane_flags & PLANE_FLAG_PLANE_B, 0);
            assert!((e.offset_u32 as usize) + (e.byte_len_u32 as usize) <= b_off);
        }

        // Verify VRAM prefix `attached[..b_off]` parses `PLANE_ID_GPU_EXEC_META` cleanly and `blk_dir_b`
        // points at the reordered physical-tail `Plane-B`.
        let (meta_off, meta_hdr, meta_slice) =
            parse_gpu_exec_meta_from_payload(&attached[..b_off])
                .unwrap()
                .expect("metadata must reside completely inside [..b_off]");
        assert!(meta_off + meta_slice.len() <= b_off);
        assert_eq!(meta_hdr.plane_b_entries_mask_u32, 1u32 << pb_idx);
        assert_ne!(meta_hdr.meta_flags_u32 & LSI4_EXEC_META_FLAG_HAS_BLK_DIR_B, 0);
        let dir_b_off = meta_hdr.blk_dir_b_off_u32 as usize;
        let b_end = b_off + pb_data.len();
        for blk_id in 0..total_b64 {
            let word_off = dir_b_off + blk_id * 8;
            let blk_pb_off =
                u32::from_le_bytes(meta_slice[word_off..word_off + 4].try_into().unwrap()) as usize;
            assert!(blk_pb_off > b_off && blk_pb_off + 48 <= b_end);
            assert_eq!(&attached[blk_pb_off..blk_pb_off + 48], &pb_bodies[blk_id][..]);
        }
    }
}
